"""Filter and export stored patch measurements and coordinates."""

import csv
import hashlib
import json
import os
import re
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path

WEB_ARTIFACT_ROOT = ContextVar("web_artifact_root", default=None)
ROLE_GROUPS = {
    "tumor": {"tumor", "tumour"},
    "stroma": {"stroma", "til_rich_stroma", "til_poor_stroma"},
    "immune": {"immune", "til_rich", "til_poor", "til_rich_stroma", "til_poor_stroma"},
}
ROLE_ALIASES = {
    "tumor": "tumou?r",
    "stroma": "stroma",
    "immune": "\\bimmune\\b|\\blymphocyte[- ]rich\\b|\\bTIL\\b",
}


@lru_cache(maxsize=8)
def _roles(path, size, mtime):
    import numpy as np

    with np.load(path, allow_pickle=False) as f:
        return tuple(f["role_names"].astype(str).tolist())


def spatial_parameters(packet, report):
    """Parse the spatial filters specified in the question."""
    text = packet["text"]
    source = report.get("spatial_evidence") or {}
    path = source.get("field_path")
    available = []
    if source.get("kind") == "canonical_pathway_patch_scores":
        available = ["tumor", "stroma", "immune"]
    elif path and Path(path).is_file():
        stat = Path(path).stat()
        available = list(_roles(path, stat.st_size, stat.st_mtime_ns))
    roles = set()
    excluded = set()
    bindings = []
    errors = []
    role_text = packet.get("_role_clause", text)
    for group, pattern in ROLE_ALIASES.items():
        for m in re.finditer(pattern, role_text, re.I):
            prefix = role_text[max(0, m.start() - 8) : m.start()]
            negative = bool(re.search("excluding|without", prefix, re.I))
            members = set(available) & ROLE_GROUPS[group]
            (excluded if negative else roles).update(members)
            bindings.append(
                {
                    "surface": m.group(),
                    "span": list(m.span()),
                    "canonical_roles": sorted(members),
                    "binding_source": "versioned_role_aliases_intersect_case_role_registry",
                    "excluded": negative,
                }
            )
            if not members:
                errors.append(
                    {
                        "code": "ROLE_NOT_AVAILABLE",
                        "surface": m.group(),
                        "available_roles": available,
                    }
                )
    spatial = bool(re.search("patch|\\bhotspots?\\b|\\bregions?\\b", text, re.I))
    operator = "none"
    if spatial:
        if re.search("overlap.*differ", text, re.I):
            operator = "compare_sets"
        elif re.search("intersection|overlap", text, re.I):
            operator = "intersection"
        elif re.search("difference", text, re.I):
            operator = "difference"
        elif re.search("union", text, re.I):
            operator = "union"
    export = bool(spatial and re.search("export", text, re.I))
    plot_text = re.sub("(?:no|without|do not).{0,6}(?:plot|draw|render|visualiz)", "", text)
    plot = bool(
        spatial and re.search("\\bplot\\b|\\brender\\b|\\bdraw\\b|scatter", plot_text, re.I)
    )
    complete = bool(
        operator != "none" or export or plot or (spatial and re.search("\\ball\\b", text, re.I))
    )
    cutoff = re.search("(?:score)\\s*(>=|≥|>)\\s*(-?\\d+(?:\\.\\d+)?)", text, re.I)
    high = bool(spatial and re.search("high.score|strong.*correlat", text, re.I))
    threshold = None
    strict = False
    if cutoff:
        threshold = float(cutoff[2])
        strict = cutoff[1] in {">"}
        bindings.append(
            {
                "surface": cutoff.group(),
                "span": list(cutoff.span()),
                "binding_source": "explicit_user_numeric_score_predicate",
            }
        )
    elif high or (spatial and re.search("selection criteria|predefined cutoff", text)):
        errors.append(
            {
                "code": "MISSING_SELECTION_RULE",
                "detail": "Specify a score and threshold. There is no default high-score/correlation cutoff.",
            }
        )
    if spatial and re.search("correlation coefficient|\\br\\s*[>≥]", text, re.I):
        errors.append(
            {
                "code": "UNAVAILABLE_CORRELATION_MEASUREMENT",
                "detail": "Spatial weights do not measure correlation.",
            }
        )
    return {
        "roles": sorted(roles),
        "exclude_roles": sorted(excluded),
        "role_bindings": bindings,
        "scope": "all_stored_matches" if complete else "examples",
        "export": export,
        "plot": plot,
        "set_operation": operator,
        "minimum_score": threshold,
        "strict_minimum": strict,
        "errors": errors,
        "high_support_requested": high,
        "parameter_source": "original_anchored_user_text",
        "selection_rule": (
            "all finite existing support records after explicit role/score predicates; no "
            "invented high-score cutoff"
        ),
    }


def _digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _artifact_root():
    root = Path(
        WEB_ARTIFACT_ROOT.get()
        or os.environ.get(
            "PATHOECO_VQA_ARTIFACT_DIR",
            str(Path(__file__).resolve().parents[3] / "spatial_artifacts"),
        )
    )
    root.mkdir(parents=True, exist_ok=True)
    return root


def write_artifacts(rows, metadata, *, plot=False, prefix="query"):
    """Export all matching rows, including those beyond the preview."""
    signature = hashlib.sha256(
        json.dumps(
            {"metadata": metadata, "rows": rows}, sort_keys=True, ensure_ascii=False, default=str
        ).encode()
    ).hexdigest()
    folder = _artifact_root() / (prefix + "_" + signature[:20])
    folder.mkdir(parents=True, exist_ok=True)
    existing = folder / "manifest.json"
    if existing.exists():
        manifest = json.loads(existing.read_text())
        if manifest.get("content_sha256") != signature:
            raise ValueError("Artifact identity collision")
        if any((_digest(r["path"]) != r["sha256"] for r in manifest["artifacts"])):
            raise ValueError("Existing spatial artifact changed")
        return {**manifest, "manifest_path": str(existing), "manifest_sha256": _digest(existing)}
    table = folder / "patches.csv"
    columns = sorted({k for row in rows for k in row}) or [
        "patch_index",
        "source_x",
        "source_y",
        "score",
        "role",
    ]
    temp = table.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: json.dumps(v, ensure_ascii=False, sort_keys=True)
                    if isinstance(v, (dict, list))
                    else v
                    for (k, v) in row.items()
                }
            )
    temp.replace(table)
    artifacts = [
        {
            "kind": "complete_patch_table",
            "path": str(table),
            "sha256": _digest(table),
            "row_count": len(rows),
        }
    ]
    if plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        x = np.array([r["source_x"] for r in rows], float)
        y = np.array([r["source_y"] for r in rows], float)
        (fig, ax) = plt.subplots(figsize=(8, 6), layout="constrained")
        if rows:
            if any(("set_membership" in r for r in rows)):
                for label, color in [
                    ("intersection", "#009E73"),
                    ("left_only", "#0072B2"),
                    ("right_only", "#D55E00"),
                ]:
                    indexes = [i for (i, r) in enumerate(rows) if r.get("set_membership") == label]
                    if indexes:
                        ax.scatter(
                            x[indexes],
                            y[indexes],
                            s=7,
                            c=color,
                            label=f"{label} (n={len(indexes)})",
                            rasterized=True,
                        )
                ax.legend(frameon=False)
            else:
                v = np.array([r.get("score", 0) for r in rows], float)
                points = ax.scatter(x, y, c=v, s=7, cmap="viridis", rasterized=True)
                fig.colorbar(
                    points,
                    ax=ax,
                    label="Derived pathway composite"
                    if prefix == "atlas"
                    else "Stored source score / support weight",
                )
        else:
            ax.text(
                0.5, 0.5, "No matching stored patch records", transform=ax.transAxes, ha="center"
            )
        ax.set(
            xlabel="Source x",
            ylabel="Source y",
            title="Derived pathway composite"
            if prefix == "atlas"
            else "Stored spatial evidence · no WSI underlay",
        )
        ax.set_aspect("equal", adjustable="datalim")
        for ext in ("png", "svg"):
            target = folder / ("spatial." + ext)
            fig.savefig(target, dpi=180)
            artifacts.append(
                {
                    "kind": "source_coordinate_plot",
                    "path": str(target),
                    "sha256": _digest(target),
                    "plotted_row_count": len(rows),
                }
            )
        plt.close(fig)
    manifest = {
        "schema": "source_spatial_artifact_v1",
        "content_sha256": signature,
        "metadata": metadata,
        "row_count": len(rows),
        "unique_patch_count": len({int(r["patch_index"]) for r in rows}),
        "artifacts": artifacts,
        "complete_within_declared_source_query": True,
        "WSI_level0_transform_verified": False,
        "protein_measurement": False,
        "drug_localization": False,
    }
    target = folder / "manifest.json"
    target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str))
    return {**manifest, "manifest_path": str(target), "manifest_sha256": _digest(target)}


def query_spatial(report, state, parameters, *, selected_patch_index=None):
    from vqa.evidence.links import formal_links
    from vqa.spatial.spatial_region_resolver import resolve_current_spatial_evidence

    parameters = dict(parameters or {})
    if parameters.get("errors"):
        return {
            "records": [],
            "query_receipt": {
                "status": "missing_parameter",
                "errors": parameters["errors"],
                "entity": next(
                    (e["value"] for e in state.get("resolved_entities", []) if e["type"] != "role"),
                    "",
                ),
                "returned_count": 0,
                "matched_count": None,
                "request_parameters": parameters,
            },
        }
    entities = state.get("resolved_entities", [])
    subjects = [e for e in entities if e["type"] in {"term", "pcep", "target", "drug"}]
    if len(subjects) != 1:
        raise ValueError("Spatial component requires exactly one typed subject")
    subject = subjects[0]
    queries = [subject]
    link_receipt = None
    if subject["type"] in {"target", "drug"}:
        extra = parameters.get("chain_constraints", [])
        link_receipt = formal_links(report, [subject] + extra)
        queries = list(
            {
                r["term_name"]: {"type": "term", "value": r["term_name"]}
                for r in link_receipt["links"]
            }.values()
        )
        if not queries:
            return {
                "records": [],
                "query_receipt": {
                    "status": "insufficient_chain_evidence",
                    "entity": subject["value"],
                    "returned_count": 0,
                    "matched_count": None,
                    "link_receipt": link_receipt,
                    "request_parameters": parameters,
                },
            }
    full = parameters.get("scope") == "all_stored_matches"
    rows = []
    receipts = []
    for entity in queries:
        query = resolve_current_spatial_evidence(
            report,
            {"resolved_entities": [entity]},
            selected_patch_index=selected_patch_index,
            limit=None if full else 3,
            with_receipt=True,
            roles=parameters.get("roles"),
            exclude_roles=parameters.get("exclude_roles"),
            min_score=parameters.get("minimum_score"),
            strict_min=parameters.get("strict_minimum", False),
        )
        if query["query_receipt"]["status"] not in {"completed", "completed_no_match"}:
            return query
        receipts.append(query["query_receipt"])
        for row in query["records"]:
            if link_receipt:
                row = {
                    **row,
                    "chain_subject": subject["value"],
                    "chain_evidence": [
                        r for r in link_receipt["links"] if r["term_name"] == entity["value"]
                    ],
                }
            rows.append(row)
    manifests = {r["patch_manifest_id"] for r in receipts}
    units = {r["coordinate_unit"] for r in receipts}
    if len(manifests) != 1 or len(units) != 1:
        raise ValueError("Spatial chains do not share the same patch manifest/coordinate system")
    receipt = {
        **receipts[0],
        "entity": subject["value"],
        "status": "completed" if rows else "completed_no_match",
        "matched_count": sum((r["matched_count"] for r in receipts)),
        "returned_count": len(rows),
        "truncated": any((r["truncated"] for r in receipts)),
        "request_parameters": parameters,
        "full_high_support_selection_executed": parameters.get("minimum_score") is not None
        and full,
        "complete_stored_record_query": full,
        "source_queries": receipts,
    }
    if link_receipt:
        receipt["link_receipt"] = link_receipt
    if full:
        receipt["artifact_manifest"] = write_artifacts(
            rows,
            {
                "case_id": report.get("case_id") or report.get("sample_id"),
                "subject": subject,
                "patch_manifest_id": receipt["patch_manifest_id"],
                "coordinate_unit": receipt["coordinate_unit"],
                "parameters": parameters,
                "source_queries": receipts,
            },
            plot=parameters.get("plot", False),
        )
    return {"records": rows[:3], "query_receipt": receipt}


def _artifact_rows(receipt):
    manifest = receipt.get("artifact_manifest") or {}
    entry = next(
        (r for r in manifest.get("artifacts", []) if r["kind"] == "complete_patch_table"), None
    )
    if not entry or not receipt.get("complete_stored_record_query") or receipt.get("truncated"):
        raise ValueError("Complete operand table is missing or truncated")
    p = Path(entry["path"])
    if _digest(p) != entry["sha256"]:
        raise ValueError("Operand table checksum changed")
    with p.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != entry["row_count"] or len(rows) != receipt["matched_count"]:
        raise ValueError("Operand row count mismatch")
    return rows


def validate_spatial_receipt(receipt, parameters, preview):
    """Check the requested filters and completeness of exported files."""
    errors = []
    if parameters.get("errors"):
        errors.extend(parameters["errors"])
    if receipt.get("status") not in {"completed", "completed_no_match"}:
        errors.append({"code": "SPATIAL_QUERY_NOT_COMPLETED"})
    expected = set(parameters.get("roles", []))
    excluded = set(parameters.get("exclude_roles", []))
    if (
        set(receipt.get("role_filter", [])) != expected
        or set(receipt.get("excluded_roles", [])) != excluded
    ):
        errors.append({"code": "ROLE_PREDICATE_NOT_EXECUTED"})
    if receipt.get("minimum_score") != parameters.get("minimum_score") or bool(
        receipt.get("strict_minimum", False)
    ) != bool(parameters.get("strict_minimum", False)):
        errors.append({"code": "SCORE_PREDICATE_NOT_EXECUTED"})
    rows = list(preview)
    if parameters.get("scope") == "all_stored_matches":
        try:
            rows = _artifact_rows(receipt)
        except (ValueError, KeyError, OSError) as exc:
            errors.append({"code": "INCOMPLETE_SPATIAL_EXPORT", "detail": str(exc)})
    for row in rows:
        if expected and row.get("role") not in expected or row.get("role") in excluded:
            errors.append({"code": "RETURNED_ROLE_MISMATCH", "patch_index": row.get("patch_index")})
            break
        threshold = parameters.get("minimum_score")
        if threshold is not None and (
            not (
                float(row["score"]) > threshold
                if parameters.get("strict_minimum")
                else float(row["score"]) >= threshold
            )
        ):
            errors.append(
                {"code": "RETURNED_SCORE_PREDICATE_MISMATCH", "patch_index": row.get("patch_index")}
            )
            break
    if parameters.get("plot"):
        plots = [
            r
            for r in receipt.get("artifact_manifest", {}).get("artifacts", [])
            if r["kind"] == "source_coordinate_plot"
        ]
        if len(plots) < 2 or any(
            (
                not Path(r["path"]).is_file()
                or _digest(r["path"]) != r["sha256"]
                or r["plotted_row_count"] != receipt.get("matched_count")
                for r in plots
            )
        ):
            errors.append({"code": "SPATIAL_PLOT_NOT_VERIFIED"})
    return {
        "complete": not errors,
        "errors": errors,
        "role_filter": sorted(expected),
        "excluded_roles": sorted(excluded),
        "requested_scope": parameters.get("scope"),
        "checked_row_count": len(rows),
    }


def spatial_set_result(packet, parameters, query_results):
    op = parameters.get("set_operation", "none")
    if op == "none":
        return {"required": False, "complete": True}
    entities = list(
        dict.fromkeys(
            (
                a["canonical"]
                for a in packet["anchors"]
                if a["type"] == "term" and (not a.get("excluded"))
            )
        )
    )
    if len(entities) != 2:
        return {
            "required": True,
            "complete": False,
            "error": "Set operation requires exactly two explicit pathway operands",
        }
    receipts = {}
    for result in query_results:
        for part in result.get("components", []):
            r = (part.get("coverage") or {}).get("spatial_query_receipt") or {}
            if r.get("entity") in entities and r.get("status") in {
                "completed",
                "completed_no_match",
            }:
                receipts[r["entity"]] = r
    if set(receipts) != set(entities):
        return {
            "required": True,
            "complete": False,
            "error": "Both spatial operands were not executed",
        }
    (first, second) = [receipts[k] for k in entities]
    if (
        not first.get("patch_manifest_id")
        or first.get("patch_manifest_id") != second.get("patch_manifest_id")
        or first.get("coordinate_unit") != second.get("coordinate_unit")
    ):
        return {
            "required": True,
            "complete": False,
            "error": "Operand patch manifest or coordinate units differ",
        }
    try:

        def index(receipt):
            result = {}
            for row in _artifact_rows(receipt):
                key = int(row["patch_index"])
                if key in result:
                    raise ValueError("Duplicate patch identity in a pathway operand")
                result[key] = row
            return result

        (left, right) = (index(first), index(second))
        common = set(left) & set(right)
        only_left = set(left) - set(right)
        only_right = set(right) - set(left)
        selected = (
            common
            if op == "intersection"
            else only_left
            if op == "difference"
            else set(left) | set(right)
        )
        rows = []
        for key in sorted(selected):
            (a, b) = (left.get(key), right.get(key))
            row = a or b
            if (
                a
                and b
                and (
                    float(a["source_x"]) != float(b["source_x"])
                    or float(a["source_y"]) != float(b["source_y"])
                    or a["role"] != b["role"]
                )
            ):
                raise ValueError("Shared patch has inconsistent coordinates or role")
            rows.append(
                {
                    "patch_index": key,
                    "source_x": float(row["source_x"]),
                    "source_y": float(row["source_y"]),
                    "role": row["role"],
                    "left_score": float(a["score"]) if a else None,
                    "right_score": float(b["score"]) if b else None,
                    "set_membership": "intersection"
                    if a and b
                    else "left_only"
                    if a
                    else "right_only",
                }
            )
        metadata = {
            "operation": op,
            "left_entity": entities[0],
            "right_entity": entities[1],
            "patch_manifest_id": first["patch_manifest_id"],
            "coordinate_unit": first["coordinate_unit"],
            "operand_table_sha256": [
                r["artifact_manifest"]["artifacts"][0]["sha256"] for r in (first, second)
            ],
        }
        artifact = write_artifacts(
            rows, metadata, plot=parameters.get("plot", False), prefix="sets"
        )
        return {
            "required": True,
            "complete": True,
            **metadata,
            "left_count": len(left),
            "right_count": len(right),
            "intersection_count": len(common),
            "left_only_count": len(only_left),
            "right_only_count": len(only_right),
            "returned_count": len(rows),
            "artifact_manifest": artifact,
        }
    except (ValueError, KeyError, OSError) as exc:
        return {"required": True, "complete": False, "error": str(exc)}
