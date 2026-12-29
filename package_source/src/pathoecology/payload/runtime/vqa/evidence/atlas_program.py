"""Query gene sets, pathway scores and regions in a case atlas."""

import json
import math
import re
from functools import lru_cache
from pathlib import Path

from vqa.answers.grounded_dialogue import KB, fingerprint, source_file

DATA = Path(__file__).with_name("atlas_data.json")


@lru_cache(maxsize=1)
def registry():
    return json.loads(DATA.read_text())


@lru_cache(maxsize=2)
def members(path, stamp):
    import pyarrow.parquet as pq

    result = {}
    for r in pq.read_table(
        path, filters=[("term_id", "in", list(registry()["terms"]))]
    ).to_pylist():
        result.setdefault(r["gene_symbol"], set()).add(r["term_id"])
    return result


def panel():
    p = KB / "term_gene_set.parquet"
    return members(p, p.stat().st_mtime_ns)


def resolve(symbol):
    if not isinstance(symbol, str):
        raise ValueError("Expected a gene symbol")
    x = symbol.upper()
    if x in panel() or x in registry()["approved"]:
        return x
    hits = registry()["aliases"].get(re.sub("[- ]", "", x), [])
    if len(hits) > 1:
        raise ValueError("Ambiguous alias " + symbol + " → " + ", ".join(hits))
    if not hits:
        raise ValueError("Unknown gene " + symbol)
    return hits[0]


def walk(start, end=None):
    """Return direct or two-step paths, preserving direction and source records."""
    import pyarrow.parquet as pq

    path = KB / "omnipath_edges.parquet"
    columns = ["u", "v", "row_id", "is_directed", "edge_class", "effect", "sources", "pmids"]
    keys = [start] + ([end] if end else [])
    table = pq.read_table(path, columns=columns, filters=[[("u", "in", keys)], [("v", "in", keys)]])
    (first, second) = ({}, {})
    for edge in table.to_pylist():
        (u, v) = (edge["u"], edge["v"])
        if u == v:
            continue
        for a, b in [(u, v)] if edge["is_directed"] else [(u, v), (v, u)]:
            if a == start:
                first.setdefault(b, []).append(edge)
            if b == end:
                second.setdefault(a, []).append(edge)
    if not end:
        return [dict(nodes=[start, k], edges=[first[k]]) for k in sorted(first) if k in panel()]
    paths = [dict(nodes=[start, end], edges=[first[end]])] if end in first else []
    return paths + [
        dict(nodes=[start, k, end], edges=[first[k], second[k]])
        for k in sorted(first.keys() & second.keys())
    ]


def fields(source):
    import numpy as np
    import pandas as pd

    field = Path(source["field_path"])
    canonical = source.get("kind") == "canonical_pathway_patch_scores"
    key = "term_scores"
    if canonical:
        matrix = field
        geometry = Path(source["geometry_path"])
        files = [field, geometry]
    else:
        graph = Path(source["graph_path"])
        with np.load(graph, allow_pickle=False) as pointer:
            matrix = Path(str(pointer["patch_term_source_path"].item()))
            key = str(pointer["patch_term_value_key"].item())
        files = [field, graph, matrix]
    with np.load(matrix, allow_pickle=False) as z:
        ids = z["patch_index"]
        terms = z["term_ids"].astype(str).tolist()
        if canonical or "st_term_scores" in z:
            from predictor.pathway_order import validated_fields

            validated_fields(z)
        arr = z[key]
        if "st_term_scores" in z:
            support = z["st_support"].astype(bool)
            if len(support) != len(terms):
                raise ValueError("Invalid ST pathway mask")
            arr = z["st_term_scores"][:, support]
            terms = [term for (term, ok) in zip(terms, support) if ok]
        if not canonical:
            xy = np.column_stack((z["x"], z["y"]))
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or len(ids) < 2
        or (len(set(ids)) != len(ids))
        or (arr.shape != (len(ids), len(terms)))
        or (len(set(terms)) != len(terms))
    ):
        raise ValueError("Invalid patch or term identities")
    if canonical:
        names = ["patch_index", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]
        boxes = pd.read_parquet(geometry, columns=names).drop_duplicates().set_index("patch_index")
        if not boxes.index.is_unique:
            raise ValueError("Conflicting patch geometry")
        xy = boxes.loc[ids].to_numpy(dtype=float)
        if (xy[:, 2:] <= xy[:, :2]).any():
            raise ValueError("Invalid patch bounds")
    else:
        with np.load(field, allow_pickle=False) as f:
            ref = pd.Index(f["patch_index"])
            order = ref.get_indexer(ids)
            if (
                len(ref) != len(ids)
                or (order < 0).any()
                or (
                    not np.allclose(
                        xy, np.column_stack((f["x"], f["y"]))[order], rtol=0, atol=1e-05
                    )
                )
            ):
                raise ValueError("Patch coordinates disagree")
    if not np.isfinite(xy).all():
        raise ValueError("Nonfinite coordinates")
    return (ids, terms, arr, xy, files)


def score_map(arr, labels, weights):
    import numpy as np

    keys = list(weights)
    if not keys or not set(keys) <= set(labels):
        raise ValueError("Incomplete spatial panel")
    pos = {t: i for (i, t) in enumerate(labels)}
    z = arr[:, [pos[t] for t in keys]].astype(float)
    if not np.isfinite(z).all():
        raise ValueError("Invalid score")
    z -= z.mean(axis=0)
    z /= np.maximum(z.std(axis=0), 1e-10)
    value = z @ np.array(list(weights.values()))
    if not np.isfinite(value).all() or np.ptp(value) < 1e-10:
        raise ValueError("No spatial variation")
    return value


def composition(spec, records, trace, previous):
    if spec == "previous":
        if not previous:
            raise ValueError("No previous program")
        trace["previous_program"] = previous["digest"]
        if previous.get("st_reference"):
            trace["st_reference"] = previous["st_reference"]
        return previous["weights"]
    if not isinstance(spec, dict) or set(spec) - {"genes", "terms", "weights", "via", "st"}:
        raise ValueError("Invalid program operands")
    if "st" in spec:
        if len(spec) != 1 or not isinstance(spec["st"], str):
            raise ValueError("Specify one ST reference")
        gene = resolve(spec["st"])
        if gene not in registry()["reference"]:
            raise ValueError("No ST reference for " + gene)
        trace["st_reference"] = gene
        weights = registry()["reference"][gene]
    elif "weights" in spec:
        weights = spec["weights"]
        if (
            len(spec) != 1
            or not isinstance(weights, dict)
            or any((type(w) not in (float, int) or not math.isfinite(w) for w in weights.values()))
        ):
            raise ValueError("Invalid weights")
    else:
        for k in ("genes", "terms", "via"):
            a = spec.get(k, [])
            if not isinstance(a, list) or not all((isinstance(v, str) for v in a)):
                raise ValueError("Expected a list of identifiers")
        genes = [resolve(s) for s in spec.get("genes", [])]
        if "via" in spec:
            route = [resolve(s) for s in spec["via"]]
            if len(route) not in (1, 2) or len(route) != len(set(route)):
                raise ValueError("Expected one or two graph endpoints")
            paths = walk(*route)
            if not paths:
                raise ValueError("No supported path")
            trace["paths"] = paths
            genes.extend((p["nodes"][-1] for p in paths))
        allowed = set(records)
        terms = set(spec.get("terms", []))
        trace.setdefault("membership", {})
        for g in sorted(set(genes)):
            hits = panel().get(g, set()) & allowed
            if not hits:
                raise ValueError("No case-panel membership " + g)
            trace["membership"][g] = sorted(hits)
            terms.update(hits)
        weights = {k: 1.0 for k in sorted(terms)}
    if not weights or not set(weights) <= set(records):
        raise ValueError("Unknown or missing case term")
    norm = sum((abs(w) for w in weights.values()))
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("Zero or invalid weight norm")
    return {k: v / norm for (k, v) in weights.items() if v}


def execute(plan, report, previous=None, selection=None):
    import numpy as np

    if not isinstance(plan, dict) or set(plan) - {
        "op",
        "left",
        "right",
        "percent",
        "export",
        "plot",
    }:
        raise ValueError("Unknown plan fields")
    op = plan.get("op", "map")
    if op not in (
        "lookup",
        "map",
        "compare",
        "intersection",
        "difference",
        "union",
        "contrast",
        "path",
    ):
        raise ValueError("Unknown operation")
    if any((not isinstance(plan.get(k, False), bool) for k in ("plot", "export"))):
        raise ValueError("Invalid export flags")
    records = {r["term_id"]: r for r in report["mechanism"]["formal_terms"]}
    trace = {
        "op": op,
        "case": report.get("case_id"),
        "plan": plan,
        "sources": [source_file(DATA), source_file(KB / "term_gene_set.parquet")],
    }
    if op == "path":
        spec = plan["left"]
        if (
            not isinstance(spec, dict)
            or set(spec) != {"via"}
            or len(spec["via"]) != 2
            or (set(plan) != {"op", "left"})
        ):
            raise ValueError("Two endpoints required")
        genes = [resolve(g) for g in spec["via"]]
        if genes[0] == genes[1]:
            raise ValueError("Distinct endpoints required")
        trace["paths"] = walk(*genes)
        trace["sources"].append(source_file(KB / "omnipath_edges.parquet"))
        return (trace, [], None)
    if op != "lookup":
        src = report["spatial_evidence"]
        (ids, terms, arr, xy, files) = fields(src)
        if src.get("kind") == "canonical_pathway_patch_scores":
            records = {t: records.get(t, {}) for t in terms}
    weights = composition(plan["left"], records, trace, previous)
    if not set(weights) <= set(records):
        raise ValueError("Case panel changed")
    trace["weights"] = weights
    trace["scores"] = {k: float(records[k]["score"]) for k in weights if "score" in records[k]}
    if len(trace["scores"]) != len(weights):
        trace["without_bulk_support"] = sorted(set(weights) - set(trace["scores"]))
    if not all(map(math.isfinite, trace["scores"].values())):
        raise ValueError("Invalid case score")
    if op == "lookup" and set(plan) - {"op", "left"}:
        raise ValueError("Lookup only accepts one operand")
    if op in ("map", "lookup") and "right" in plan:
        raise ValueError("Unexpected second operand")
    if op not in ("map", "lookup"):
        if "right" not in plan:
            raise ValueError("Two groups required")
        right = {}
        trace["right"] = right
        right["weights"] = composition(plan["right"], records, right, previous)
    if "paths" in trace or "paths" in trace.get("right", {}):
        trace["sources"].append(source_file(KB / "omnipath_edges.parquet"))
    if op == "lookup":
        return (trace, [], None)
    pct = plan.get("percent", 10)
    if type(pct) not in (int, float) or not 0 < pct < 100:
        raise ValueError("Expected 0 < % < 100")
    stamps = [source_file(p) for p in files]
    trace["sources"] += stamps
    matrix_id = fingerprint(stamps)
    n = len(ids)
    k = math.ceil(n * pct / 100)

    def highest(score):
        mask = np.zeros(n, bool)
        mask[np.lexsort((ids, -score))[:k]] = True
        return mask

    left = score_map(arr, terms, weights)
    mask = highest(left)
    if plan["left"] == "previous" and previous.get("matrix_id"):
        if previous["matrix_id"] != matrix_id:
            raise ValueError("Spatial evidence changed")
        mask = np.isin(ids, previous["ids"])
        trace["previous_selection"] = previous["digest"]
    selected = selection or {}
    if selected:
        pid = selected.get("selected_patch_index")
        if pid is None or not (ids == int(pid)).any():
            raise ValueError("Select a valid patch")
        mask = ids == int(pid)
        trace["selected_patch_index"] = int(pid)
    value = left
    if op not in ("map", "lookup"):
        rhs = score_map(arr, terms, right["weights"])
        b = highest(rhs)
        both = mask & b
        union = mask | b
        trace["comparison"] = dict(
            left=int(mask.sum()),
            right=int(b.sum()),
            shared=int(both.sum()),
            jaccard=float(both.sum() / union.sum()),
            correlation=float(np.corrcoef(left, rhs)[0, 1]),
        )
        if op == "contrast":
            if not mask.any() or mask.all():
                raise ValueError("Need both inside and outside regions")
            trace["comparison"].update(
                inside=float(rhs[mask].mean()),
                outside=float(rhs[~mask].mean()),
                delta=float(rhs[mask].mean() - rhs[~mask].mean()),
            )
            value = rhs
        mask = {"intersection": both, "difference": mask & ~b, "union": union}.get(op, mask)
    unit = src.get("coordinate_unit", "source")
    trace.update(
        n=n,
        selected=int(mask.sum()),
        percent=pct,
        matrix_id=matrix_id,
        unit=unit,
        rule="whole-slide z, L1 normalized weights, ceil top percent, patch ID ascending breaks ties",
        region_scope="selected patch or previous selection overrides left cutoff"
        if selected or "previous_selection" in trace
        else "top percent",
    )

    def row(i):
        p = int(ids[i])
        (x, y) = map(float, xy[i, :2])
        r = dict(
            region_id=f"patch_{p:06d}",
            patch_index=p,
            source_x=x,
            source_y=y,
            term="atlas_composite",
            coordinate_unit=unit,
            score=float(value[i]),
            selected=bool(mask[i]),
            source=str(files[-1]),
            score_definition="right composite" if op == "contrast" else "left composite",
        )
        if "right" in trace:
            r.update(left_score=float(left[i]), right_score=float(rhs[i]), right_hot=bool(b[i]))
        if xy.shape[1] == 4:
            r.update(
                x=x,
                y=y,
                w=float(xy[i, 2] - x),
                h=float(xy[i, 3] - y),
                WSI_level0_transform_verified=True,
                image_overlay_available=True,
            )
        return r

    order = np.lexsort((ids, -value))
    rows = [row(i) for i in order[mask[order]][:5]]
    if plan.get("export") or plan.get("plot"):
        from vqa.spatial.spatial_queries import write_artifacts

        trace["artifact_manifest"] = write_artifacts(
            [row(i) for i in order],
            dict(
                case=trace["case"],
                trace=fingerprint(trace),
                plan=plan,
                weights=weights,
                unit=unit,
                score="derived atlas composite",
            ),
            plot=plan.get("plot", False),
            prefix="atlas",
        )
    cursor = dict(
        weights=weights, ids=ids[mask].tolist(), matrix_id=matrix_id, digest=fingerprint(trace)
    )
    return (trace, rows, cursor)


def make_plan(q, previous, report, use_llm):
    explicit = q.lower().startswith("/atlas ")
    text = q[7:].strip() if explicit else q
    if explicit and text.startswith("{"):
        return json.loads(text)
    if re.search("drug|treat|diagnos|dose|therap|survival|prognos", text, re.I):
        return None
    follow = bool(previous and re.search("those|these|previous", text, re.I))
    spatial = bool(re.search("spatial|hotspot|regions?|locat|plot|export|overlap", text, re.I))
    graph = bool(re.search("interact|multi.hop|molecular path", text, re.I))
    st = bool(re.search("(?<![a-z])ST\\s*[- ]?(?:weighted|reference)", text, re.I))
    if not (
        explicit or follow or graph or st or spatial or re.search("pathway|gene set", text, re.I)
    ):
        return None
    if explicit and text.startswith("?"):
        if not use_llm:
            raise ValueError("Semantic planning disabled")
        from vqa.evidence.compound_evidence import array, ask_json, object_schema
        from vqa.qwen_planner_backend import call_semantic_planner

        candidates = sorted({t["term_id"] for t in report["mechanism"]["formal_terms"]})
        literal = (
            make_plan("/atlas " + text[1:].lstrip(" ?"), previous, report, False)
            if re.search("HALLMARK_|KEGG_|GO:", text)
            else None
        )
        if literal:
            named = {
                v
                for key in ["left", "right"]
                if isinstance(literal.get(key), dict)
                for v in literal[key].get("terms", [])
            }
            if len(named) >= 2 and named <= set(candidates):
                candidates = sorted(named)
        if literal and len(candidates) == 2 and ("right" in literal):
            if re.search("compare", text, re.I) and literal["op"] == "intersection":
                literal["op"] = "compare"
            return literal
        options = {f"P{i:04d}": t for (i, t) in enumerate(candidates)}
        menu = {k: registry()["terms"].get(v, v) for (k, v) in options.items()}
        item = {"type": "string", "enum": list(options)}
        paired = re.search(
            "compare|versus|overlap|union|contrast|intersection|difference|colocal", text, re.I
        )
        if spatial and (not paired) and (not follow):
            match = ask_json(
                call_semantic_planner,
                (
                    "Select the single closest pathway for this tissue activity from the menu. "
                    "Return its exact P code or NONE if unrelated or unsupported. Use the user's "
                    "actual theme, not a related process. Never infer a clinical outcome."
                ),
                {"menu": menu, "question": text[1:]},
                object_schema(best={"type": "string", "enum": [*options, "NONE"]}),
                64,
            )
            if match["best"] == "NONE":
                raise ValueError("No matching pathway")
            return dict(
                op="map", left={"terms": [options[match["best"]]]}, **options_from_text(text)
            )
        schema = object_schema(
            op={
                "enum": [
                    "map",
                    "compare",
                    "contrast",
                    "intersection",
                    "union",
                    "difference",
                    "lookup",
                ]
            },
            left=array(item, 0, 12),
            right=array(item, 0, 12),
            reuse={"type": "boolean"},
        )
        chosen = ask_json(
            call_semantic_planner,
            (
                "Return JSON. Select only the P codes in the provided menu. Do not copy gene or "
                "GO numbers. Put codes for the first theme in left, codes for the second theme in "
                "right. Prefer the single closest match for each. Use compare for overlap "
                "comparisons. Reuse is false unless explicitly referring to a previous selection. "
                "Do not infer outcomes. Leave unmatched groups empty."
            ),
            dict(question=text[1:], previous_available=bool(previous), terms=menu),
            schema,
            256,
        )
        plan = dict(
            op=chosen["op"],
            left="previous" if chosen["reuse"] else {"terms": [options[t] for t in chosen["left"]]},
        )
        if chosen["reuse"] and (not previous or chosen["left"]):
            raise ValueError("Invalid reference to prior turn")
        if set(chosen["left"]) & set(chosen["right"]):
            raise ValueError("Repeated operands")
        if chosen["right"]:
            plan["right"] = {"terms": [options[t] for t in chosen["right"]]}
        if len(candidates) == 2 and set(chosen["left"] + chosen["right"]) != set(options):
            raise ValueError("Incomplete semantic plan")
        if paired and plan["op"] in ("map", "lookup"):
            raise ValueError("Missing comparison")
        if plan["op"] != "lookup":
            plan.update(options_from_text(text))
        return plan
    if re.search("except|exclude|threshold|[><≥≤]", text, re.I):
        return None
    cues = {
        "hypoxia": "HALLMARK_HYPOXIA",
        "low oxygen": "HALLMARK_HYPOXIA",
        "angiogenesis": "HALLMARK_ANGIOGENESIS",
        "cell cycle": "KEGG_CELL_CYCLE",
        "endothelial cell migration": "GO:0043542",
        "immune suppression": "GO:0050777",
        "inflammatory response": "HALLMARK_INFLAMMATORY_RESPONSE",
    }
    hits = []
    names = registry()["terms"]
    for t, label in names.items():
        for word in {t, label}:
            if len(word) < 4:
                continue
            i = text.casefold().find(word.casefold())
            if i >= 0:
                hits.append((i, i + len(word), {"terms": [t]}))
    for word, t in cues.items():
        i = text.casefold().find(word)
        if i >= 0:
            hits.append((i, i + len(word), {"terms": [t]}))
    unknown = []
    for m in re.finditer(
        "(?<![A-Za-z0-9_])(?:HGNC:\\d+|GO:\\d+|[A-Za-z][A-Za-z0-9_.-]*)(?![A-Za-z0-9_])", text
    ):
        tok = m.group().rstrip(".")
        if not tok or tok.upper() in {
            "ST",
            "IHC",
            "HE",
            "RNA",
            "GO",
            "AND",
            "OR",
            "THE",
            "TOP",
            "IN",
            "OF",
            "DAB",
            "HCC",
            "DNA",
            "FOR",
            "ARE",
            "WITH",
            "IS",
            "TO",
            "ON",
            "FROM",
            "SHOW",
            "GENE",
            "AT",
            "IT",
        }:
            continue
        if not (
            tok.isupper()
            or any((c.isdigit() for c in tok))
            or (explicit and tok.upper() in panel())
        ):
            continue
        if any((a <= m.start() and m.start() + len(tok) <= b for (a, b, _) in hits)):
            continue
        key = re.sub("[- ]", "", tok.upper())
        if (
            key in registry()["aliases"]
            or tok.upper() in panel()
            or tok.upper() in registry()["approved"]
        ):
            hits.append((m.start(), m.end(), {"genes": [tok]}))
        elif any((c.isdigit() for c in tok)) or "_" in tok:
            unknown.append(tok)
    groups = []
    last = -1
    for start, end, obj in sorted(hits, key=lambda x: (x[0], -x[1])):
        if start >= last and obj not in groups:
            groups.append(obj)
            last = end
    genes = [g["genes"][0] for g in groups if "genes" in g]
    combine = bool(re.search("combin|composite|weighted", text, re.I))
    if not (explicit or follow or genes or (combine and groups)):
        return None
    if (
        not explicit
        and (not (graph or st or combine))
        and re.search("literature|study|reference paper|drug", text, re.I)
    ):
        return None
    if unknown:
        raise ValueError("Unresolved identifier " + ", ".join(unknown))
    if graph and (not follow):
        if len(genes) != len(groups) or len(genes) not in (1, 2):
            raise ValueError("Specify one or two HGNC symbols")
        if len(genes) == 2 and (not spatial):
            return dict(op="path", left=dict(via=genes))
        groups = [dict(via=genes)]
    if st:
        if len(genes) != 1:
            raise ValueError("Specify one ST marker")
        groups = [{"st": genes[0]} if "genes" in g else g for g in groups]
    if re.search("weight", text, re.I) and (not st) and (not re.search("equal", text, re.I)):
        raise ValueError("Use /atlas JSON weights or specify ST reference")
    if follow and previous:
        groups.insert(0, "previous")
    if not groups:
        raise ValueError("Specify a gene or pathway ID")
    op = "map" if spatial or st or combine or follow else "lookup"
    for name, pattern in [
        ("difference", "difference"),
        ("union", "union"),
        ("intersection", "intersect|colocal|overlap"),
        ("contrast", "contrast|inside|outside"),
        ("compare", "compare|versus"),
    ]:
        if re.search(pattern, text, re.I) and len(groups) > 1:
            op = name
            break
    if follow and len(groups) > 1 and (op == "map"):
        op = "contrast"
    if op in ("lookup", "map") and len(groups) > 1:
        if "previous" in groups or any((set(v) - {"terms", "genes"} for v in groups)):
            raise ValueError("Specify comparison")
        groups = [{key: [s for g in groups for s in g.get(key, [])] for key in ("genes", "terms")}]
    if len(groups) > 2:
        raise ValueError("Use /atlas JSON with left and right groups")
    if (
        op == "map"
        and follow
        and (len(groups) == 1)
        and (not re.search("plot|export|map|hotspot|region|patch", text, re.I))
    ):
        return None
    plan = dict(op=op, left=groups[0])
    if len(groups) == 2:
        plan["right"] = groups[1]
    if op != "lookup":
        plan.update(options_from_text(text))
    return plan


def options_from_text(text):
    pct = re.findall("(-?\\d+(?:\\.\\d+)?)\\s*[%\N{FULLWIDTH PERCENT SIGN}]", text)
    if len(pct) > 1:
        raise ValueError("Specify one percentage")
    if not pct and re.search("(?:top)\\s*\\d", text, re.I):
        raise ValueError("Specify percentage")
    return dict(
        percent=float(pct[0]) if pct else 10,
        export=bool(re.search("export", text, re.I)),
        plot=bool(re.search("plot", text, re.I)),
    )


def describe(trace, rows):
    lines = []
    for branch in [trace, trace.get("right", {})]:
        if len(branch.get("membership", {})) > 5:
            lines.append("First five genes shown.")
        for g, ts in list(branch.get("membership", {}).items())[:5]:
            lines.append(f"{g} belongs to {len(ts)} panel gene sets.")
        if "paths" in branch:
            paths = branch["paths"]
            lines.append(f"{len(paths)} reference paths. Regulation in this case is unverified.")
            for p in paths[:4]:
                path = p["nodes"][0]
                for node, edges in zip(p["nodes"][1:], p["edges"]):
                    path += (" → " if all((e["is_directed"] for e in edges)) else " — ") + node
                lines.append(path)
        if branch.get("weights") and trace["op"] != "lookup":
            items = sorted(branch["weights"].items(), key=lambda rec: -abs(rec[1]))
            lines.append(
                "Terms and weights "
                + ", ".join((f"{t} ({w:+.4g})" for (t, w) in items[:5]))
                + (" …" if len(items) > 5 else "")
            )
        if "st_reference" in branch:
            lines.append(
                branch["st_reference"] + " uses exploratory centered cross-tissue ST correlations."
            )
    if trace["op"] == "lookup":
        pairs = list(trace["scores"].items())
        lines.append("Case pathway predictions")
        lines.extend((f"{registry()['terms'].get(t, t)} ({t})  {v:.4f}" for (t, v) in pairs[:15]))
        if len(pairs) > 15:
            lines.append(f"Displaying 15 of {len(pairs)}.")
    if "n" in trace:
        (k, n, p) = (trace["selected"], trace["n"], trace["percent"])
        lines.append(
            f"Combined {len(trace['weights'])} standardized pathways. Selected {k}/{n} patches."
        )
        lines.append(
            "Using the selected left region."
            if trace.get("previous_selection") or "selected_patch_index" in trace
            else f"Left top {p:g}%."
        )
        if "comparison" in trace:
            c = trace["comparison"]
            lines.append(
                f"Right top {p:g}%. Shared {c['shared']} patches, Jaccard {c['jaccard']:.3f}."
            )
            if "delta" in c:
                lines.append(
                    (
                        f"Right mean inside {c['inside']:.3f}, outside {c['outside']:.3f}, "
                        f"difference {c['delta']:.3f}."
                    )
                )
        if rows:
            lines.append(
                str(trace["unit"])
                + "  "
                + ", ".join(
                    (
                        f"#{r['patch_index']} ({r['source_x']:g}, {r['source_y']:g})"
                        for r in rows[:3]
                    )
                )
            )
    lines.append("Graph evidence and inferred scores cannot establish IHC positivity.")
    return "\n".join(lines)


def try_program(question, memory, report, selection, use_llm):
    q = question.strip()
    prev = memory.last_evidence_record or {}
    previous = (
        prev.get("atlas_cursor")
        if prev.get("case_key") == memory.case_key and prev.get("case_id") == memory.case_id
        else None
    )
    try:
        try:
            plan = make_plan(q, previous, report, use_llm)
        except Exception as e:
            if not q.lower().startswith("/atlas ?"):
                raise
            raise ValueError("Semantic planning unavailable " + type(e).__name__) from e
        if plan is None:
            return None
        if not isinstance(plan, dict):
            raise ValueError("Expected a JSON object")
        plan.setdefault("op", "map")
        (trace, rows, cursor) = execute(plan, report, previous, selection)
        if cursor is not None:
            cursor["st_reference"] = trace.get("st_reference")
        text = describe(trace, rows)
        if trace.get("artifact_manifest"):
            text += (
                "\nComplete export " + Path(trace["artifact_manifest"]["manifest_path"]).parent.name
            )
    except (
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
        OSError,
        OverflowError,
    ) as exc:
        detail = str(exc)[:160] if isinstance(exc, ValueError) else type(exc).__name__
        return dict(
            question=q,
            case_id=memory.case_id,
            answer_type="atlas_unavailable",
            answerability="insufficient_evidence",
            answer="Check identifiers, operands or spatial evidence. " + detail,
            routing={"mode": "semantic_dialogue"},
            answer_generation={"status": "source_status_only"},
            claims=[],
            region_grounding=[],
            citations=[],
            requests=[],
            coverage={"error": detail},
        )
    digest = fingerprint(trace)
    if cursor is None and trace["op"] == "lookup":
        cursor = {
            "weights": trace["weights"],
            "digest": digest,
            "st_reference": trace.get("st_reference"),
        }
    result = dict(
        case_id=memory.case_id,
        sample_id=report.get("sample_id"),
        question=q,
        answer=text,
        answer_type="atlas_program",
        answerability="answerable" if trace.get("paths") != [] else "insufficient_evidence",
        routing={"mode": "semantic_dialogue"},
        planner={"planner": "atlas_program", "intents": [plan["op"]]},
        requests=[{"operation": "atlas_program", "program": plan}],
        coverage={"atlas": trace, "sha256": digest},
        answer_generation={"status": "source_status_only"},
        claims=[{"source": "atlas_program", "value": {"sha256": digest, "op": plan["op"]}}],
        citations=trace["sources"],
        region_grounding=rows,
        guardrail={"protein_measurement": False},
    )
    memory.update(q, result)
    memory.last_evidence_record.update(atlas_cursor=cursor, question=q, answer_text=text)
    return result
