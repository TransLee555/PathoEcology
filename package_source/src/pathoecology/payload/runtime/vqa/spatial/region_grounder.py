from __future__ import annotations

from typing import Any


def _norm(value: Any) -> str:
    return str(value or "").strip()


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except Exception:
        return default
    if out != out:
        return default
    return out


def _bbox_payload(row: dict[str, Any]) -> dict[str, float] | None:
    coords = {}
    for key in ["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]:
        value = row.get(key)
        if value is None:
            return None
        coords[key] = _safe_float(value)
    return coords


def _crop_reference(row: dict[str, Any]) -> str:
    bbox = _bbox_payload(row)
    if not bbox:
        return _norm(row.get("region_id"))
    return f"{_norm(row.get('region_id'))}@({bbox['bbox_x1']:.0f},{bbox['bbox_y1']:.0f})-({bbox['bbox_x2']:.0f},{bbox['bbox_y2']:.0f})"


def _patch_coord(row: dict[str, Any]) -> dict[str, int] | None:
    bbox = _bbox_payload(row)
    if not bbox:
        return None
    if bbox["bbox_x1"] == bbox["bbox_x2"] and bbox["bbox_y1"] == bbox["bbox_y2"]:
        return {"x": int(round(bbox["bbox_x1"])), "y": int(round(bbox["bbox_y1"]))}
    return None


def build_region_grounding(retrieval: dict[str, Any], *, top_k: int = 3) -> list[dict[str, Any]]:
    regions = retrieval.get("supporting_regions", []) or []
    axes = retrieval.get("supporting_axes", []) or []
    motifs = retrieval.get("supporting_motifs", []) or []
    focus_entities = retrieval.get("routed_question", {}).get("focus_entities", []) or []
    axis_labels = [
        _norm(row.get("axis_label") or row.get("axis_id"))
        for row in axes[:3]
        if _norm(row.get("axis_label") or row.get("axis_id"))
    ]
    motif_labels = [
        _norm(row.get("motif_label") or row.get("motif_id"))
        for row in motifs[:3]
        if _norm(row.get("motif_label") or row.get("motif_id"))
    ]
    grounded: list[dict[str, Any]] = []
    for rank, row in enumerate(regions[:top_k], start=1):
        region_terms = [str(x) for x in (row.get("matched_terms") or [])[:5]]
        focus_match = sum(
            (
                1
                for token in focus_entities
                if token and token.lower() in " ".join(region_terms).lower()
            )
        )
        saliency = _safe_float(row.get("saliency"))
        q_bh = _safe_float(row.get("saliency_q_bh"), default=1.0)
        grounding_score = max(0.0, saliency) + 0.5 * focus_match + max(0.0, 1.0 - q_bh)
        grounded.append(
            {
                "rank": rank,
                "region_id": _norm(row.get("region_id")),
                "role": _norm(row.get("role")),
                "role_status": _norm(row.get("role_status") or "unassigned"),
                "saliency": saliency,
                "saliency_q_bh": q_bh,
                "matched_terms": region_terms,
                "matched_axes": axis_labels,
                "matched_motifs": motif_labels,
                "patch_coord": _patch_coord(row),
                "pixel_bbox": None,
                "bbox": _bbox_payload(row),
                "crop_reference": _crop_reference(row),
                "grounding_score": grounding_score,
                "citation_id": _norm(row.get("citation_id")),
                "source": _norm(row.get("source")),
            }
        )
    return grounded
