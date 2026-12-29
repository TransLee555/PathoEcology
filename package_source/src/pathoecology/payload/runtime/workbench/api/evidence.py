from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from workbench.config import get_settings
from workbench.services.case_bundle_service import CaseBundleService

router = APIRouter()


@router.get("/{case_id}/regions")
def list_regions(case_id: str, limit: int = Query(200, ge=1, le=5000)) -> dict[str, object]:
    rows = CaseBundleService().get_regions(case_id, limit=limit)
    if rows is None:
        raise HTTPException(status_code=404, detail=f"Regions not found: {case_id}")
    if get_settings().public_mode:
        rows = [_public_region(row) for row in rows]
    return {"case_id": case_id, "regions": rows}


@router.get("/{case_id}/evidence")
def list_evidence(case_id: str, limit: int = Query(200, ge=1, le=5000)) -> dict[str, object]:
    rows = CaseBundleService().get_evidence(case_id, limit=limit)
    if rows is None:
        raise HTTPException(status_code=404, detail=f"Evidence not found: {case_id}")
    if get_settings().public_mode:
        rows = [_public_evidence(row) for row in rows]
    return {"case_id": case_id, "evidence": rows}


@router.get("/{case_id}/overlays")
def list_overlays(
    case_id: str,
    layer: str = Query("saliency"),
    term: str | None = Query(None),
    axis: str | None = Query(None),
    limit: int = Query(5000, ge=1, le=20000),
) -> dict[str, object]:
    rows = CaseBundleService().get_overlays(case_id, layer=layer, term=term, axis=axis, limit=limit)
    if rows is None:
        raise HTTPException(status_code=404, detail=f"Overlays not found: {case_id}")
    return {"case_id": case_id, "layer": layer, "term": term, "axis": axis, "overlays": rows}


@router.get("/{case_id}/terms")
def list_terms(case_id: str) -> dict[str, object]:
    rows = CaseBundleService().get_terms(case_id)
    if rows is None:
        raise HTTPException(status_code=404, detail=f"Mechanism vocabulary not found: {case_id}")
    from vqa.evidence.evidence_retriever import AXIS_META
    from vqa.evidence.term_names import term_name

    return {
        "case_id": case_id,
        **rows,
        "term_options": [
            {"id": term, "label": term_name(term)} for term in rows.get("term_ids", [])
        ],
        "axis_options": [
            {"id": axis, "label": AXIS_META.get(axis, {}).get("axis_label_human") or axis}
            for axis in rows.get("axis_ids", [])
        ],
    }


@router.get("/{case_id}/pceps")
def list_pceps(case_id: str) -> dict[str, object]:
    return {"case_id": case_id, "profiles": CaseBundleService().get_pcep_profiles(case_id)}


@router.get("/{case_id}/regions/{region_id}")
def get_region(
    case_id: str, region_id: str, top_n: int = Query(12, ge=1, le=50)
) -> dict[str, object]:
    row = CaseBundleService().get_region_detail(case_id, region_id, top_n=top_n)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Region not found: {case_id}/{region_id}")
    return row


def _public_region(row: dict[str, object]) -> dict[str, object]:
    keep = {
        "sample_id",
        "region_id",
        "region_index",
        "saliency",
        "saliency_q_bh",
        "hotspot_significant",
        "attention_score",
        "axis_margin",
        "routing_priority",
        "routing_bucket",
        "centroid_x",
        "centroid_y",
        "bbox_x1",
        "bbox_y1",
        "bbox_x2",
        "bbox_y2",
        "top_terms",
        "top_axes",
        "top_morphologies",
    }
    return {key: value for (key, value) in row.items() if key in keep}


def _public_evidence(row: dict[str, object]) -> dict[str, object]:
    blocked = {"source_file", "source_npz", "path", "uri", "absolute_path"}
    return {
        key: value
        for (key, value) in row.items()
        if key not in blocked and (not str(key).endswith("_path"))
    }


@router.get("/{case_id}/hotspots")
def hotspots(
    case_id: str,
    term_a: str,
    term_b: str,
    term_c: str,
    percent: int = Query(10, ge=1, le=100),
    mode: str = "all",
):
    from pathlib import Path

    import numpy as np
    import pandas as pd

    service = CaseBundleService()
    scores = service._read_patch_scores(case_id)
    bundle = service.get_case_bundle(case_id) or {}
    path = Path(bundle.get("patch_evidence_uri") or "")
    if scores is None or not path.is_file():
        raise HTTPException(404, "Spatial scores or slide coordinates unavailable")
    terms = [term_a, term_b, term_c]
    ids = scores["term_ids"].tolist()
    if len(set(terms)) != 3 or any(t not in ids for t in terms):
        raise HTTPException(422, "Choose three different supported pathways")
    indices = scores["patch_index"]
    n = len(indices)
    values = scores["term_scores"][:, [ids.index(t) for t in terms]]
    if not n or len(np.unique(indices)) != n or not np.isfinite(values).all():
        raise HTTPException(409, "Incomplete or ambiguous patch scores")
    k = (n * percent + 99) // 100
    ranks = np.empty((3, n), dtype=int)
    for rank, column in zip(ranks, values.T):
        rank[np.lexsort((indices, -column))] = np.arange(1, n + 1)
    a, b, c = ranks <= k
    one = (ranks <= k).sum(axis=0) == 1
    selections = {
        "all": a & b & c,
        "bc": b & c,
        "one": one,
        "a": a & one,
        "b": b & one,
        "c": c & one,
    }
    if mode not in selections:
        raise HTTPException(422, "Unknown selection")
    selected = selections[mode]
    cols = ["patch_index", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]
    boxes = pd.read_parquet(path, columns=cols).drop_duplicates().set_index("patch_index")
    if not boxes.index.is_unique or not np.isin(indices, boxes.index).all():
        raise HTTPException(409, "Coordinates do not match the patch identifiers")
    xy = boxes.loc[indices[selected]].to_numpy()
    if not np.isfinite(xy).all() or (xy[:, 2:] <= xy[:, :2]).any() or (xy != np.floor(xy)).any():
        raise HTTPException(409, "Invalid slide coordinates")
    rows = np.column_stack((indices[selected], xy, ranks[:, selected].T)).astype(int)
    return dict(
        n=n, k=k, terms=terms, rows=rows.tolist(), columns=cols + ["rank_A", "rank_B", "rank_C"]
    )
