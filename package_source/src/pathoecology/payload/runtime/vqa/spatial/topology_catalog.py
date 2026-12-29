from __future__ import annotations

import math
from collections import Counter


def topology_catalog_result(report):
    from vqa.evidence.evidence_retriever import current_sec_records

    rows = current_sec_records(report)
    if not rows:
        return (
            [],
            {"complete": False, "status": "source_unavailable"},
            "No computed case SEC table is available.",
        )
    expected = str(report.get("sample_id") or "")
    mismatched = [row for row in rows if str(row.get("source_sample_id") or "") != expected]
    if mismatched:
        raise ValueError("The SEC table is not bound to the current sample")
    preview = []
    for family in sorted({row["family"] for row in rows}):
        available = [
            row
            for row in rows
            if row["family"] == family
            and row["value"] is not None
            and math.isfinite(float(row["value"]))
        ]
        if available:
            preview.append(min(available, key=lambda row: row["dictionary_index"]))
    counts = dict(Counter((row["family"] for row in rows)))
    missing = sum((row["value"] is None for row in rows))
    receipt = {
        "status": "completed",
        "sample_id": expected,
        "stored_feature_count": len(rows),
        "families": counts,
        "missing_value_count": missing,
        "preview_feature_count": len(preview),
        "preview_rule": (
            "first finite feature in dictionary order per family; examples, not strongest or most "
            "abnormal features"
        ),
        "scope": (
            "topology of image-predicted PCEP contribution maps, not topology of every raw "
            "pathway or measured cell populations"
        ),
        "source_path": rows[0].get("source_path"),
        "dictionary_uri": rows[0].get("dictionary_uri"),
    }
    claims = [{"source": "sec_records", "value": row} for row in preview]
    claims.append({"source": "sec_catalog_receipt", "value": receipt})
    text = (
        f"The stored case table contains {len(rows)} SEC features ({counts}). These describe PCEP "
        "contribution maps. The following are examples in dictionary order, not a ranking of "
        "biological importance.\n"
    )
    text += "\n".join(
        (
            (
                f"{row['feature']}: value={row['value']}; "
                f"definition={row['semantic_definition']}; h={row['h']} {row['h_unit'] or ''}; "
                f"source={row['source_path']}"
            )
            for row in preview
        )
    )
    result = {
        "claims": claims,
        "sec_records": rows,
        "topology_query_receipt": receipt,
        "answer": text,
        "citations": list(
            dict.fromkeys(
                (
                    path
                    for row in rows
                    for path in (row.get("source_path"), row.get("dictionary_uri"))
                    if path
                )
            )
        ),
    }
    return (
        [{"coverage": {"complete": True, "status": "complete"}, "result": result}],
        {"complete": True, "status": "complete"},
        text,
    )
