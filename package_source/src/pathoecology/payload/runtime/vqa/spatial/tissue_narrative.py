import re
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from jsonschema import ValidationError

from vqa.evidence.compound_evidence import ask_json, object_schema

ROLE = {"til_rich": "lymphocyte-rich tissue", "tumor": "tumor", "stroma": "stroma"}


def tissue_role(label):
    return "til_rich" if label in {"immune", "til"} else label


def canonical_role_grid(source, sample_id):
    import pandas as pd

    with np.load(source["field_path"], allow_pickle=False) as field:
        ids, rows, cols, samples = (field[k] for k in ("patch_index", "x", "y", "sample_ids"))
    if (
        ids.ndim != 1
        or not ids.size
        or ids.dtype.kind not in "iu"
        or len(np.unique(ids)) != len(ids)
        or samples.shape != ids.shape
        or not np.all(samples.astype(str) == sample_id)
    ):
        raise ValueError("Invalid case or patch identifiers in pathway scores")
    table = pd.read_parquet(
        source["geometry_path"], columns=["case_id", "patch_index", "grid_row", "grid_col", "role"]
    ).drop_duplicates()
    if (
        len(table) != len(ids)
        or table.isna().any().any()
        or not table["case_id"].astype(str).eq(sample_id).all()
        or any(table[col].dtype.kind not in "iu" for col in ("patch_index", "grid_row", "grid_col"))
        or table.duplicated(["grid_row", "grid_col"]).any()
    ):
        raise ValueError("Incomplete or conflicting tissue geometry for this case")
    table = table.set_index("patch_index", verify_integrity=True).reindex(ids)
    if not np.array_equal(table["grid_row"], rows) or not np.array_equal(table["grid_col"], cols):
        raise ValueError("Patch identifiers or grid coordinates disagree with pathway scores")
    return {
        (int(r), int(c)): (int(i), tissue_role(label))
        for i, r, c, label in zip(ids, rows, cols, table["role"])
    }


def read_role_grid(path, sample_id):
    try:
        with np.load(path, allow_pickle=False) as field:
            if field["sample_id"].item() != sample_id:
                return {}
            (rows, cols, ids, codes) = (
                field[k] for k in ("rows", "cols", "patch_index", "role_index")
            )
            if not all(
                (
                    a.ndim == 1 and a.dtype.kind in "iu" and (a.shape == ids.shape)
                    for a in (rows, cols, ids, codes)
                )
            ):
                return {}
            roles = field["role_names"].tolist()
            grid = {
                (int(r), int(c)): (int(i), str(roles[k]) if 0 <= k < len(roles) else "")
                for (r, c, i, k) in zip(rows, cols, ids, codes)
            }
            if len(grid) != len(ids) or len(np.unique(ids)) != len(ids):
                return {}
            return grid
    except (OSError, KeyError, ValueError, TypeError, EOFError, BadZipFile):
        return {}


def site_facts(result, ledger, rejected, spatial=None):
    ignored = {(s["term"], s["patch_index"]) for s in rejected}
    (facts, grids) = ({}, {})
    spatial = spatial or {}
    canonical = spatial.get("kind") == "canonical_pathway_patch_scores"
    positions = {}
    for eid, entry in list(ledger.items()):
        record = entry.get("record", {})
        kind = record.get("source_kind")
        val = record.get("value")
        if kind == "mechanism_context.formal_terms":
            facts[eid] = dict(
                kind="inferred whole-slide score",
                pathway=val.get("term_name") or val["term_id"],
                term=val["term_id"],
                score=round(float(val["score"]), 3),
            )
        elif kind == "same_pathway_reference_band":
            facts[eid] = {k: val[k] for k in ("term_id", "band", "site", "reference_n")}
        elif kind == "within_slide_pathway_rank":
            facts[eid] = {k: val[k] for k in ("term_id", "rank", "n_finite_pathways")}
        elif (
            kind == "region_grounding"
            and "patch_index" in val
            and ((val.get("term"), val["patch_index"]) not in ignored)
        ):
            role = tissue_role(val.get("role"))
            facts[eid] = dict(
                kind="retrieved site",
                term=val["term"],
                patch=val["patch_index"],
                predicted_role=ROLE.get(role, "unassigned"),
            )
            path = val.get("source")
            if not path or Path(path).suffix != ".npz":
                continue
            if canonical:
                if str(path) != str(spatial.get("field_path")):
                    continue
                if path not in grids:
                    try:
                        grids[path] = canonical_role_grid(spatial, result.get("sample_id"))
                    except (KeyError, OSError, TypeError, ValueError):
                        grids[path] = {}
                    positions = {pid: xy for xy, (pid, _) in grids[path].items()}
                grid = grids[path]
                r, c = positions.get(val["patch_index"], (None, None))
                path = spatial.get("geometry_path")
            else:
                if path not in grids:
                    grids[path] = read_role_grid(path, result.get("sample_id"))
                grid = grids[path]
                (r, c) = (val.get("source_x"), val.get("source_y"))
            if role not in ROLE or grid.get((r, c)) != (val["patch_index"], role):
                continue
            for dr, dc in ((-1, 0), (0, -1), (0, 1), (1, 0)):
                neighbor = grid.get((r + dr, c + dc))
                if not neighbor or neighbor[1] not in ROLE or neighbor[1] == role:
                    continue
                key = f"EDGE{eid}_{neighbor[0]}"
                fact = dict(
                    kind="shared patch-grid edge",
                    term=val["term"],
                    retrieved_patch=val["patch_index"],
                    predicted_role=ROLE[role],
                    neighboring_patch=neighbor[0],
                    neighboring_predicted_role=ROLE[neighbor[1]],
                )
                ledger[key] = dict(
                    scope="retrieved_case_evidence",
                    record=dict(source_kind="tissue_role_adjacency", value=fact),
                    source=dict(
                        field=path,
                        sample_id=result["sample_id"],
                        anchor=eid,
                        row_col=[int(r), int(c)],
                        neighbor_row_col=[int(r + dr), int(c + dc)],
                    ),
                )
                facts[key] = fact
    return facts


def local_pathway_rank(entry, sample_id):
    value = entry["record"]["value"]
    try:
        with np.load(value["source"], allow_pickle=False) as field:
            indexes = field["patch_index"]
            if "sample_ids" in field:
                samples = field["sample_ids"]
                if samples.shape != indexes.shape or not np.all(samples.astype(str) == sample_id):
                    return None
            elif field["sample_id"].item() != sample_id:
                return None
            term = np.flatnonzero(field["term_ids"] == value["term"]).item()
            patch = np.flatnonzero(indexes == value["patch_index"]).item()
            scores = field["term_scores"][:, term]
            if len(scores) != len(indexes) or len(np.unique(indexes)) != len(indexes):
                return None
            local = scores[patch]
            if not np.isfinite(local) or not np.isclose(local, value["score"]):
                return None
            other = scores[np.isfinite(scores)]
            return dict(
                term_id=value["term"],
                patch=value["patch_index"],
                local_rank=1 + int(np.count_nonzero(other > local)),
                n_sites=len(other),
            )
    except (OSError, KeyError, IndexError, TypeError, ValueError, EOFError, BadZipFile):
        return None


def compose_tissue_narrative(
    question, language, discovery, result, ledger, rejected, generator, writer=None, spatial=None
):
    facts = site_facts(result, ledger, rejected, spatial)
    locations = {
        k: f
        for (k, f) in facts.items()
        if f.get("kind") in {"shared patch-grid edge", "retrieved site"}
    }
    scores = {
        f["term"]: (k, f)
        for (k, f) in facts.items()
        if f.get("kind") == "inferred whole-slide score"
    }
    locations = {k: f for (k, f) in locations.items() if f["term"] in scores}
    if not locations:
        return None
    functional = {
        k: v
        for (k, v) in facts.items()
        if k not in locations
        and (v.get("kind") == "inferred whole-slide score" or "band" in v or "rank" in v)
    }
    attempts = []
    try:
        tissue_roles = sorted(
            {
                f[k]
                for f in locations.values()
                for k in ("predicted_role", "neighboring_predicted_role")
                if k in f and f[k] != "unassigned"
            }
        )
        term_ids = list(dict.fromkeys((f["term"] for f in locations.values())))
        plan = ask_json(
            generator,
            (
                "Choose a focal pathway and a tissue role for illustrating the question. Choose "
                "the best supported relevant pathway using the same-pathway reference bands. When "
                "asked for evidence of a process, prefer a higher band over a lower one for "
                "equally relevant pathways. Independently choose the most relevant available "
                "tissue role for orienting the reader at the returned site or an immediately "
                "adjacent patch. Use 'any' if no specific role is implied. This is a choice of "
                "illustration, not a restriction on retrieval. For the paragraph order choose "
                "whether the tissue relationship or the slide-level finding should lead. In "
                "detail_quote copy the exact request for a list, rankings, or individual high and "
                "low scores for each theme if explicitly requested. Otherwise return an empty "
                "string. Asking for evidence, where it is located or how observations differ from "
                "hypotheses calls for a concise answer."
            ),
            dict(question=question, functional=functional, available_roles=tissue_roles),
            object_schema(
                pathway={"enum": term_ids},
                role={"enum": ["any", *tissue_roles]},
                first={"enum": ["tissue", "whole_slide"]},
                detail_quote={"type": "string"},
            ),
            180,
        )
        candidates = [k for (k, v) in locations.items() if v["term"] == plan["pathway"]]

        def relevance(key):
            f = locations[key]
            has_edge = f["kind"] == "shared patch-grid edge"
            matches = plan["role"] in (f["predicted_role"], f.get("neighboring_predicted_role"))
            anchor = ledger[key].get("source", {}).get("anchor", key)
            local_score = ledger[anchor]["record"]["value"].get("score")
            return (
                matches,
                has_edge,
                float(local_score) if local_score is not None else float("-inf"),
            )

        location_id = max(candidates, key=relevance)
        focus = locations[location_id]
        (score_id, score) = scores[focus["term"]]
        band = next(
            (
                (k, f)
                for (k, f) in functional.items()
                if f.get("term_id") == focus["term"] and "band" in f
            ),
            None,
        )
        sources = {score_id: score}
        if band:
            sources[band[0]] = band[1]
        rank = next(
            (
                (k, f)
                for (k, f) in functional.items()
                if f.get("term_id") == focus["term"] and "rank" in f
            ),
            None,
        )
        if rank:
            sources[rank[0]] = rank[1]
        anchor_id = ledger[location_id].get("source", {}).get("anchor", location_id)
        site_records = {location_id: focus}
        local = local_pathway_rank(ledger[anchor_id], result.get("sample_id"))
        if local:
            key = "LOCALRANK" + anchor_id
            ledger[key] = dict(
                scope="retrieved_case_evidence",
                record=dict(source_kind="local_pathway_rank", value=local),
                source=dict(anchor=anchor_id, field=ledger[anchor_id]["record"]["value"]["source"]),
            )
            site_records[key] = local
        attempts.append(dict(plan=plan, chosen_location=location_id))
        instruction = (
            "Answer the user's question directly in the requested language, in at most two short "
            "sentences. Explain which finding supports or weakens the interpretation and where it "
            "occurs. Write for a pathologist. Describe the tissue classification as an image "
            "finding and the functional signal as inferred. Name the relevant biological process "
            "in plain language. Use the location records to say which tissue contains the scored "
            "site and which tissue borders it. Include the patch IDs in parentheses for "
            "inspection. Only the scored site has the local pathway rank. If available, use that "
            "rank to explain why this site is informative. A nearby tissue label alone does not "
            "establish localized pathway activity. If available, briefly interpret the "
            "same-pathway cohort band in words. Within-slide pathway rank answers a different "
            "question from the cohort comparison. Use absolute numbers only when useful or "
            "explicitly requested. Do not report unmeasured cell activation, inflammation or cell "
            "of origin as a finding. Treat adjacency as a spatial observation. It provides no "
            "evidence of cellular infiltration, communication, migration, or interaction by "
            "itself. Describe a molecular hypothesis only to the extent supported by the actual "
            "pathway score. Here the molecular hypothesis is the inferred activity of the named "
            "pathway at the scored site. That interpretation itself answers the molecular part. "
            "Do not propose an additional cell mechanism. Put 'inferred' next to the pathway "
            "signal once. Avoid repeating the conclusion or naming the same tissue twice. No "
            "discussion of the retrieval process, general caveats, or recommendations."
        )
        scored_site = dict(
            patch=focus.get("retrieved_patch", focus.get("patch")),
            predicted_tissue=focus["predicted_role"],
        )
        if local:
            scored_site.update(
                rank_for_inferred_pathway=local["local_rank"], sites_on_slide=local["n_sites"]
            )
        data = dict(
            question=question,
            language=language,
            selected_order=plan["first"],
            inferred_pathway=score["pathway"],
            scored_site=scored_site,
            inferred_whole_slide_score=score["score"],
        )
        if "neighboring_patch" in focus:
            data["adjacent_site"] = dict(
                patch=focus["neighboring_patch"],
                predicted_tissue=focus["neighboring_predicted_role"],
            )
        if band:
            data["same_pathway_reference"] = {
                k: band[1][k] for k in ("site", "reference_n", "band")
            }
        if rank:
            data["within_slide_pathway_rank"] = {
                k: rank[1][k] for k in ("rank", "n_finite_pathways")
            }
        answer_schema = object_schema(text={"type": "string", "minLength": 1})
        for _ in range(2):
            draft = ask_json(writer or generator, instruction, data, answer_schema, 300)[
                "text"
            ].strip()
            patch_ids = [focus.get("retrieved_patch", focus.get("patch"))]
            if "neighboring_patch" in focus:
                patch_ids.append(focus["neighboring_patch"])
            numbers = {float(score["score"]), *patch_ids}
            if local:
                numbers.update([local["local_rank"], local["n_sites"]])
            if rank:
                numbers.update([rank[1]["rank"], rank[1]["n_finite_pathways"]])
            if band:
                numbers.add(band[1]["reference_n"])
                numbers.update(map(float, re.findall("\\d+", band[1]["band"])))
            clean = (
                draft.replace("−", "-")
                .replace("–", " ")
                .replace("—", " ")
                .replace(score["pathway"], "")
            )
            clean = re.sub("(?<=\\d),(?=\\d{3}\\b)", "", clean)
            used = {float(x) for x in re.findall("(?<![A-Za-z0-9_.])[-+]?\\d+(?:\\.\\d+)?", clean)}
            if not set(patch_ids) <= used or used - numbers:
                issue = (
                    "Include the supplied patch IDs and use only quantities in the cited records."
                )
            elif not re.search("\\binfer\\w*\\b|\\bpredict\\w*\\b|\\bestimat\\w*\\b", draft, re.I):
                issue = (
                    "Qualify the pathway signal once as inferred. Use the tissue map only to "
                    "locate that signal."
                )
            elif re.search(
                "\\b(?:interact(?:s|ed|ing|ion|ions)?|infiltrat(?:e|es|ed|ing|ion)|crosstalk)\\b",
                clean,
                re.I,
            ):
                issue = (
                    "Remove the claim about a cellular mechanism. Describe which tissue the local "
                    "pathway prediction maps to and which tissue lies next to it. The score "
                    "supports an inference about the named pathway only."
                )
            else:
                verdict = ask_json(
                    generator,
                    (
                        "Check this answer against the user's question and the attached evidence. "
                        "Require an explicit explanation of what supports or weakens the "
                        "requested interpretation, and a usable location. Check the scored tissue "
                        "and neighboring tissue separately. High local scores must apply to the "
                        "correct site. Check that inferred activity is distinguished from tissue "
                        "labels and not reported as direct observation. Two adjoining tissue "
                        "labels alone cannot support claims about cell migration, infiltration, "
                        "interaction, or communication, even when phrased as potential "
                        "mechanisms. Reject comparisons with unsupported direction, measurement, "
                        "or cell identity. Return an empty problem string if the answer is "
                        "grounded and addresses the question."
                    ),
                    dict(question=question, text=draft, records={**site_records, **sources}),
                    object_schema(problem={"type": "string"}),
                    180,
                )
                issue = verdict["problem"].strip()
            attempts.append(dict(draft=draft, problem=issue))
            if not issue:
                ids = list(dict.fromkeys([location_id, anchor_id, *site_records, *sources]))
                detail = plan["detail_quote"].strip()
                contrasts = (
                    discovery["understanding"].get("selection_goal") == "weigh_case_evidence"
                    and len(scores) > 1
                )
                return dict(
                    paragraph=dict(kind="observation", text=draft, evidence_ids=ids),
                    supporting_details=contrasts
                    or bool(
                        detail
                        and detail.casefold() in question.casefold()
                        and re.search(
                            "\\b(each|all|list|rank\\w*|high|low|exact|raw|every|compare|both pathways)\\b",
                            detail,
                            re.I,
                        )
                    ),
                    attempts=attempts,
                )
            data.update(previous_draft=draft, revision=issue)
    except (ValueError, ValidationError, KeyError, RuntimeError, OSError, TypeError) as err:
        attempts.append(dict(problem=str(err)))
    return dict(paragraph=None, attempts=attempts)
