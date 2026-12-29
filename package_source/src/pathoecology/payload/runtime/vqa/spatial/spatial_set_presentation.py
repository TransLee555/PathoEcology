from __future__ import annotations

import csv
import hashlib
import math
from pathlib import Path


class SpatialSetIntegrityError(ValueError):
    pass


def _receipts(value):
    if isinstance(value, dict):
        receipt = value.get("spatial_query_receipt")
        if isinstance(receipt, dict):
            yield receipt
        for k, v in value.items():
            if k != "spatial_query_receipt":
                yield from _receipts(v)
    elif isinstance(value, list):
        for v in value:
            yield from _receipts(v)


def _table(manifest):
    artifacts = [
        a for a in manifest.get("artifacts", []) if a.get("kind") == "complete_patch_table"
    ]
    if len(artifacts) != 1:
        raise SpatialSetIntegrityError("One complete patch CSV is required")
    artifact = artifacts[0]
    path = Path(artifact["path"])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != artifact.get("sha256"):
        raise SpatialSetIntegrityError("Patch CSV hash mismatch")
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != int(artifact["row_count"]):
        raise SpatialSetIntegrityError("Patch CSV row count mismatch")
    indexed = {}
    for row in rows:
        pid = int(row["patch_index"])
        if pid in indexed:
            raise SpatialSetIntegrityError("Duplicate patch identity")
        for key in ["source_x", "source_y"]:
            if not math.isfinite(float(row[key])):
                raise SpatialSetIntegrityError("Nonfinite source coordinate")
        indexed[pid] = row
    return (indexed, artifact)


def _same(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-07, abs_tol=1e-07)


def verify_set_claim(value, query_results):
    if not value.get("complete"):
        raise SpatialSetIntegrityError("Set calculation is incomplete")
    names = [value["left_entity"], value["right_entity"]]
    candidates = list(_receipts(query_results))
    operands = []
    for name, digest in zip(names, value["operand_table_sha256"]):
        matching = []
        for receipt in candidates:
            if receipt.get("entity") != name:
                continue
            artifacts = receipt.get("artifact_manifest", {}).get("artifacts", [])
            if any(
                (
                    a.get("sha256") == digest and a.get("kind") == "complete_patch_table"
                    for a in artifacts
                )
            ):
                matching.append(receipt)
        if not matching:
            raise SpatialSetIntegrityError("Complete operand receipt is unavailable")
        receipt = matching[0]
        if receipt.get("patch_manifest_id") != value.get("patch_manifest_id") or receipt.get(
            "coordinate_unit"
        ) != value.get("coordinate_unit"):
            raise SpatialSetIntegrityError("Operand manifest/coordinate units differ")
        (rows, artifact) = _table(receipt["artifact_manifest"])
        if len(rows) != int(receipt["matched_count"]):
            raise SpatialSetIntegrityError("Incomplete operand CSV")
        operands.append(rows)
    if len(operands) != 2:
        raise SpatialSetIntegrityError("Two operands are required")
    (left, right) = operands
    groups = {
        "intersection": set(left) & set(right),
        "left_only": set(left) - set(right),
        "right_only": set(right) - set(left),
    }
    expected = {
        "left_count": len(left),
        "right_count": len(right),
        "intersection_count": len(groups["intersection"]),
        "left_only_count": len(groups["left_only"]),
        "right_only_count": len(groups["right_only"]),
    }
    for name, number in expected.items():
        if int(value[name]) != number:
            raise SpatialSetIntegrityError("Set count differs from operands: " + name)
    operation = value["operation"]
    if operation == "intersection":
        selected = groups["intersection"]
    elif operation == "difference":
        selected = groups["left_only"]
    elif operation in ["union", "compare_sets"]:
        selected = set(left) | set(right)
    else:
        raise SpatialSetIntegrityError("Unknown set operator")
    (joined, artifact) = _table(value["artifact_manifest"])
    if set(joined) != selected or len(joined) != int(value["returned_count"]):
        raise SpatialSetIntegrityError("Exported set differs from complete operands")
    for pid, row in joined.items():
        label = next((k for (k, v) in groups.items() if pid in v))
        if row["set_membership"] != label:
            raise SpatialSetIntegrityError("Incorrect exported membership")
        for side, operand in [("left", left), ("right", right)]:
            if pid in operand:
                original = operand[pid]
                if not _same(row[side + "_score"], original["score"]):
                    raise SpatialSetIntegrityError("Export score differs from operand")
                if row["role"] != original["role"] or not all(
                    (_same(row[k], original[k]) for k in ["source_x", "source_y"])
                ):
                    raise SpatialSetIntegrityError(
                        "Export identity/coordinates differ from operand"
                    )
            elif row.get(side + "_score") not in [None, ""]:
                raise SpatialSetIntegrityError("Absent operand has a score")
    return {
        "counts": expected,
        "groups": groups,
        "left": left,
        "right": right,
        "export": artifact,
        "operation": operation,
    }


def present_set_claims(result, language="en", examples=3):
    blocks = []
    sources = {}
    verifications = []
    for index, claim in enumerate(result.get("claims", [])):
        if claim.get("source") != "spatial_set_result":
            continue
        value = claim["value"]
        verified = verify_set_claim(value, result.get("query_results", []))
        counts = verified["counts"]
        cid = "C" + str(index)
        left = value["left_entity"]
        right = value["right_entity"]
        unit = value["coordinate_unit"]
        lines = [
            (
                f'For the complete source-record scope executed here, the first set is "{left}" '
                f'and the second is "{right}".'
            ),
            (
                f"The first set contains {counts['left_count']} patches and the second "
                f"{counts['right_count']}. They share {counts['intersection_count']} patches; "
                f"{counts['left_only_count']} are exclusive to the first and "
                f"{counts['right_only_count']} to the second. [{cid}]"
            ),
        ]
        if counts["left_only_count"] == counts["right_only_count"] == 0:
            lines.append("The patch-identity sets are identical; neither has exclusive patches.")
        for kind, label in [
            ("intersection", "Shared examples"),
            ("left_only", "First-set-only examples"),
            ("right_only", "Second-set-only examples"),
        ]:
            ids = sorted(verified["groups"][kind])[:examples]
            if not ids:
                continue
            snippets = []
            for pid in ids:
                row = verified["left"].get(pid) or verified["right"][pid]
                snippets.append(
                    (
                        f"patch_{pid} ({float(row['source_x']):g}, {float(row['source_y']):g}; "
                        f"{row['role']})"
                    )
                )
            lines.append(label + ": " + "; ".join(snippets) + f". [{cid}]")
        lines.append("Coordinate unit: " + str(unit) + ".")
        lines.append("Complete operation export: " + verified["export"]["path"])
        lines.append(
            (
                "Sets are compared by patch identity. Different ranked previews do not imply "
                "differences between the complete sets."
            )
        )
        blocks.append("\n".join(lines))
        sources[cid] = {
            "id": cid,
            "scope": "retrieved_case_evidence",
            "record": {"source_kind": "spatial_set_result", "value": value},
        }
        verifications.append(
            {
                "source_id": cid,
                "checked_operand_rows": counts["left_count"] + counts["right_count"],
                "checked_export_rows": int(value["returned_count"]),
                "verification": "counts_membership_scores_and_coordinates_recomputed_from_complete_operand_CSVs",
            }
        )
    if not blocks:
        raise SpatialSetIntegrityError("No complete spatial set claim was returned")
    return {"answer": "\n\n".join(blocks), "sources": sources, "verifications": verifications}
