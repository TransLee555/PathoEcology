from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import numpy.core.records as np_records
import pandas as pd
import torch
import torch.nn.functional as F
from spatial.regions import derive_spatial_ecology_tables
from torch.utils.data import DataLoader

from predictor.pathway_network import JointPathwayModel
from predictor.utils import _flatten_sample_batch

sys.modules.setdefault("numpy.rec", np_records)

LOGGER = logging.getLogger("pathway_network")


def build_model(
    args: argparse.Namespace, axis_proj, term_ids: Sequence[str], cancer_vocab_size: int
) -> JointPathwayModel:
    mamba_options = {
        "layers": args.bulk_mamba_layers,
        "state_dim": args.bulk_mamba_state_dim,
        "scan_backend": args.bulk_mamba_scan_backend,
        "patch_size": args.bulk_mamba_patch_size,
        "max_width": args.bulk_mamba_max_width,
        "max_height": args.bulk_mamba_max_height,
        "st_max_grid_cells": args.st_spatial_mamba_max_grid_cells,
        "bulk_max_grid_cells": args.bulk_spatial_mamba_max_grid_cells,
        "dropout": args.bulk_mamba_dropout,
        "inner_layernorms": args.bulk_mamba_inner_layernorms,
    }
    model = JointPathwayModel(
        input_dim=args.input_dim,
        hidden_dim=args.hidden_dim,
        axis_projection=axis_proj,
        term_ids=term_ids,
        mechanism_context_dim=args.mechanism_dim,
        shared_dim=args.shared_dim,
        mechanism_heads=args.mechanism_heads,
        mechanism_layers=args.mechanism_layers,
        bulk_mamba_backend=args.bulk_mamba_backend,
        bulk_mamba_options=mamba_options,
        cancer_type_vocab_size=cancer_vocab_size,
    )
    return model


def _topk_named_scores_1d(
    vector: torch.Tensor, labels: Sequence[str], k: int
) -> List[Dict[str, float]]:
    if vector.numel() == 0:
        return []
    k_eff = min(max(1, int(k)), int(vector.shape[-1]))
    (values, indices) = torch.topk(vector, k_eff)
    named: List[Dict[str, float]] = []
    for rank, (idx, score) in enumerate(zip(indices.tolist(), values.tolist())):
        label = labels[idx] if idx < len(labels) else f"IDX_{idx}"
        named.append({"rank": rank, "id": label, "score": float(score)})
    return named


def _stable_seed_from_sample_id(sample_id: str) -> int:
    digest = hashlib.md5(str(sample_id).encode("utf-8")).hexdigest()[:8]
    return int(digest, 16)


def _bh_fdr(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=np.float64).copy()
    if p.size == 0:
        return p
    p = np.clip(p, 0.0, 1.0)
    m = p.size
    order = np.argsort(p)
    ranked = p[order]
    q_ranked = ranked * (m / np.arange(1, m + 1, dtype=np.float64))
    q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0.0, 1.0)
    q = np.empty_like(q_ranked)
    q[order] = q_ranked
    return q


def _permutation_hotspot_pvalues(
    axis_logits_np: np.ndarray, n_resamples: int, seed: int
) -> np.ndarray:
    axis_logits_np = np.asarray(axis_logits_np, dtype=np.float64)
    if axis_logits_np.ndim != 2:
        raise ValueError(f"Expected 2D axis logits, got shape={axis_logits_np.shape}")
    (n_patches, n_axes) = axis_logits_np.shape
    if n_patches <= 1 or n_axes <= 1 or n_resamples <= 0:
        return np.ones(n_patches, dtype=np.float64)
    observed = np.linalg.norm(axis_logits_np, axis=1)
    observed = np.nan_to_num(observed, nan=0.0, posinf=0.0, neginf=0.0)
    rng = np.random.default_rng(int(seed))
    exceed_counts = np.zeros(n_patches, dtype=np.int64)
    null_total = int(n_resamples) * int(n_patches)
    null_axes = np.empty_like(axis_logits_np)
    for _ in range(int(n_resamples)):
        for axis_idx in range(n_axes):
            perm = rng.permutation(n_patches)
            null_axes[:, axis_idx] = axis_logits_np[perm, axis_idx]
        null_saliency = np.linalg.norm(null_axes, axis=1)
        null_saliency = np.nan_to_num(null_saliency, nan=0.0, posinf=0.0, neginf=0.0)
        null_sorted = np.sort(null_saliency)
        left_idx = np.searchsorted(null_sorted, observed, side="left")
        exceed_counts += n_patches - left_idx
    p_values = (exceed_counts.astype(np.float64) + 1.0) / (float(null_total) + 1.0)
    return np.clip(p_values, 0.0, 1.0)


def _patch_knn_edges(
    sample_id: str,
    coords: torch.Tensor,
    axis_logits: Optional[torch.Tensor] = None,
    saliency: Optional[np.ndarray] = None,
    edge_k: int = 8,
    cosine_threshold: float = 0.25,
    high_saliency_quantile: float = 0.75,
) -> List[Dict[str, object]]:
    if coords.numel() == 0 or coords.shape[0] <= 1 or edge_k <= 0:
        return []
    coord_cpu = coords.detach().cpu().to(torch.float32)
    count = int(coord_cpu.shape[0])
    k_eff = min(int(edge_k), count - 1)
    dists = torch.cdist(coord_cpu, coord_cpu)
    dists.fill_diagonal_(float("inf"))
    (values, indices) = torch.topk(dists, k=k_eff, largest=False, dim=1)
    finite_vals = values[torch.isfinite(values)]
    scale = float(finite_vals.mean().item()) if finite_vals.numel() > 0 else 1.0
    scale = max(scale, 1e-06)
    weights = torch.exp(-values / scale)
    axis_norm = None
    saliency_arr = None
    high_cut = 0.0
    if axis_logits is not None and axis_logits.numel() > 0:
        axis_norm = F.normalize(axis_logits.detach().cpu().to(torch.float32), dim=-1)
    if saliency is not None:
        saliency_arr = np.asarray(saliency, dtype=np.float64)
        saliency_arr = np.nan_to_num(saliency_arr, nan=0.0, posinf=0.0, neginf=0.0)
        if saliency_arr.size > 0:
            q = float(min(max(high_saliency_quantile, 0.0), 1.0))
            high_cut = float(np.quantile(saliency_arr, q))
    edges: List[Dict[str, object]] = []
    for src_idx in range(count):
        src_id = f"patch_{src_idx:06d}"
        for rank in range(k_eff):
            dst_idx = int(indices[src_idx, rank].item())
            dst_id = f"patch_{dst_idx:06d}"
            weight = float(weights[src_idx, rank].item())
            axis_cosine = 0.0
            relation = "diffuse"
            signed_weight = weight
            if axis_norm is not None:
                axis_cosine = float(torch.sum(axis_norm[src_idx] * axis_norm[dst_idx]).item())
                signed_weight = weight * axis_cosine
                src_high = bool(saliency_arr is not None and saliency_arr[src_idx] >= high_cut)
                dst_high = bool(saliency_arr is not None and saliency_arr[dst_idx] >= high_cut)
                both_high = src_high and dst_high
                if axis_cosine >= cosine_threshold and both_high:
                    relation = "co_localized"
                elif axis_cosine <= -cosine_threshold and both_high:
                    relation = "excluded"
                elif abs(axis_cosine) < cosine_threshold and both_high:
                    relation = "compartmentalized"
                else:
                    relation = "diffuse"
            edges.append(
                {
                    "sample_id": sample_id,
                    "src_region_id": src_id,
                    "dst_region_id": dst_id,
                    "edge_rank": rank,
                    "edge_weight": weight,
                    "axis_cosine": axis_cosine,
                    "signed_edge_weight": float(signed_weight),
                    "interaction_type": relation,
                }
            )
    return edges


class MorphologyPatchLookup:
    def __init__(
        self, npz_paths: Sequence[Path], allowed_sample_ids: Optional[set[str]] = None
    ) -> None:
        self.lookup: Dict[str, Dict[tuple[int, int], List[Dict[str, float]]]] = {}
        self.allowed_sample_ids = (
            None
            if allowed_sample_ids is None
            else {str(sample_id) for sample_id in allowed_sample_ids}
        )
        for path in npz_paths:
            path = Path(path).expanduser().resolve()
            if not path.exists():
                LOGGER.warning("Morphology NPZ not found, skip: %s", path)
                continue
            with np.load(path, allow_pickle=True) as payload:
                if "records" not in payload.files:
                    LOGGER.warning("Morphology NPZ missing records, skip: %s", path)
                    continue
                records = payload["records"]
            names = set(records.dtype.names or [])
            if not {"slide_id", "row", "col", "pred_class", "top1_score"}.issubset(names):
                LOGGER.warning("Morphology NPZ missing required fields, skip: %s", path)
                continue
            has_top2 = {"top2_class", "top2_score"}.issubset(names)
            loaded = 0
            kept = 0
            for rec in records:
                sample_id = str(rec["slide_id"])
                loaded += 1
                if self.allowed_sample_ids is not None and sample_id not in self.allowed_sample_ids:
                    continue
                row = int(round(float(rec["row"])))
                col = int(round(float(rec["col"])))
                pred_class = str(rec["pred_class"])
                top1 = float(rec["top1_score"])
                top_morph = [{"id": pred_class, "score": top1}]
                if has_top2:
                    top2_class = str(rec["top2_class"])
                    top2_score = float(rec["top2_score"])
                    if top2_class and top2_class != "nan":
                        top_morph.append({"id": top2_class, "score": top2_score})
                sample_map = self.lookup.setdefault(sample_id, {})
                prev = sample_map.get((row, col))
                if prev is None or (prev and float(prev[0].get("score", 0.0)) < top1):
                    sample_map[row, col] = top_morph
                kept += 1
            if self.allowed_sample_ids is None:
                LOGGER.info("Loaded morphology patches from %s: %d entries", path, kept)
            else:
                LOGGER.info(
                    "Loaded morphology patches from %s: kept %d/%d entries for %d export samples",
                    path,
                    kept,
                    loaded,
                    len(self.allowed_sample_ids),
                )

    def query(self, sample_id: str, row: float, col: float) -> List[Dict[str, float]]:
        sample_map = self.lookup.get(str(sample_id))
        if not sample_map:
            return []
        key = (int(round(float(row))), int(round(float(col))))
        return list(sample_map.get(key, []))


def export_patch_spatial_evidence(
    model: JointPathwayModel,
    loader: DataLoader,
    device: torch.device,
    term_ids: Sequence[str],
    axis_ids: Sequence[str],
    spatial_region_path: Path,
    spatial_edge_path: Path,
    spatial_support_path: Path,
    spatial_jsonl_path: Path,
    max_samples: int = 0,
    top_terms: int = 5,
    top_axes: int = 3,
    edge_k: int = 8,
    morphology_lookup: Optional[MorphologyPatchLookup] = None,
    bulk_coord_scale: float = 1.0,
    hotspot_perm_resamples: int = 1000,
    hotspot_fdr_alpha: float = 0.05,
    signed_edge_cosine_threshold: float = 0.25,
    signed_edge_high_saliency_quantile: float = 0.75,
    patch_score_npz_path: Optional[Path] = None,
) -> Dict[str, int]:
    spatial_region_path = spatial_region_path.expanduser().resolve()
    spatial_edge_path = spatial_edge_path.expanduser().resolve()
    spatial_support_path = spatial_support_path.expanduser().resolve()
    spatial_jsonl_path = spatial_jsonl_path.expanduser().resolve()
    axis_field_path = Path(
        str(spatial_region_path).replace(
            "sample_mechanism_spatial_regions", "sample_mechanism_axis_fields"
        )
    )
    ecology_motif_path = Path(
        str(spatial_region_path).replace(
            "sample_mechanism_spatial_regions", "sample_mechanism_ecology_motifs"
        )
    )
    ecology_summary_path = Path(
        str(spatial_region_path).replace(
            "sample_mechanism_spatial_regions", "sample_mechanism_ecology_summary"
        )
    )
    spatial_region_path.parent.mkdir(parents=True, exist_ok=True)
    spatial_edge_path.parent.mkdir(parents=True, exist_ok=True)
    spatial_support_path.parent.mkdir(parents=True, exist_ok=True)
    spatial_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    axis_field_path.parent.mkdir(parents=True, exist_ok=True)
    ecology_motif_path.parent.mkdir(parents=True, exist_ok=True)
    ecology_summary_path.parent.mkdir(parents=True, exist_ok=True)
    if patch_score_npz_path is not None:
        patch_score_npz_path = patch_score_npz_path.expanduser().resolve()
        patch_score_npz_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    region_rows: List[Dict[str, object]] = []
    edge_rows: List[Dict[str, object]] = []
    support_rows: List[Dict[str, object]] = []
    json_rows: List[Dict[str, object]] = []
    score_sample_ids: List[str] = []
    score_patch_index: List[np.ndarray] = []
    score_x: List[np.ndarray] = []
    score_y: List[np.ndarray] = []
    spatial_terms = []
    score_terms: List[np.ndarray] = []
    score_axes: List[np.ndarray] = []
    sample_count = 0
    with torch.no_grad():
        for batch in loader:
            samples = _flatten_sample_batch(batch)
            if not samples:
                continue
            for sample in samples:
                patches = sample.get("patches")
                if patches is None:
                    continue
                sample_id = sample.get("sample_id", f"sample_{sample_count:06d}")
                coords = sample.get("coords")
                patches = torch.nan_to_num(patches.to(device), nan=0.0, posinf=0.0, neginf=0.0)
                coord_tensor = None
                if coords is not None:
                    coord_tensor = torch.nan_to_num(
                        coords.to(device), nan=0.0, posinf=0.0, neginf=0.0
                    )
                else:
                    coord_tensor = torch.zeros(
                        patches.shape[0], 2, device=device, dtype=patches.dtype
                    )
                if "target" in sample:
                    is_bulk = True
                    from predictor import predict

                    out, active = predict.bulk(
                        model, sample["patches"], sample["coords"], sample["cancer_type"]
                    )
                    patch_term_logits = out["patch_term_logits"].masked_fill(~active, 0.0)
                    patch_axis_logits = patch_term_logits @ model.axis_projection_matrix
                    grid = predict.geometry(sample["coords"].cpu().numpy())
                    st_map, st_active = predict.spatial(
                        model, sample["patches"], grid, sample["cancer_type"]
                    )
                    st_map = st_map.masked_fill(~st_active, 0.0)
                    spatial_terms.append(st_map.cpu().numpy())
                    attn_scores = out.get("attention_scores")
                else:
                    is_bulk = False
                    out = model.forward_st_sample(
                        patches, coord_tensor, cancer_type_id=sample.get("cancer_type_id")
                    )
                    patch_term_logits = out.term_logits
                    patch_axis_logits = out.axis_logits
                    attn_scores = getattr(out, "attention_scores", None)
                coords_cpu = coord_tensor.detach().cpu().to(torch.float32)
                term_cpu = patch_term_logits.detach().cpu().to(torch.float32)
                axis_cpu = patch_axis_logits.detach().cpu().to(torch.float32)
                axis_np = axis_cpu.numpy()
                attn_cpu = None
                if attn_scores is not None:
                    attn_cpu = attn_scores.detach().cpu().to(torch.float32).view(-1)
                patch_count = int(term_cpu.shape[0])
                patch_x_grid = np.zeros(patch_count, dtype=np.float32)
                patch_y_grid = np.zeros(patch_count, dtype=np.float32)
                saliency_values = np.linalg.norm(axis_np, axis=1).astype(np.float64)
                saliency_values = np.nan_to_num(saliency_values, nan=0.0, posinf=0.0, neginf=0.0)
                p_values = _permutation_hotspot_pvalues(
                    axis_np,
                    n_resamples=int(hotspot_perm_resamples),
                    seed=_stable_seed_from_sample_id(sample_id),
                )
                q_values = _bh_fdr(p_values)
                sig_flags = q_values <= float(hotspot_fdr_alpha)
                for patch_idx in range(patch_count):
                    region_id = f"patch_{patch_idx:06d}"
                    px_raw = float(coords_cpu[patch_idx, 0].item())
                    py_raw = float(coords_cpu[patch_idx, 1].item())
                    if is_bulk and bulk_coord_scale not in (0.0, 1.0):
                        px = px_raw / float(bulk_coord_scale)
                        py = py_raw / float(bulk_coord_scale)
                    else:
                        px = px_raw
                        py = py_raw
                    patch_x_grid[patch_idx] = np.float32(px)
                    patch_y_grid[patch_idx] = np.float32(py)
                    top_map = term_cpu[patch_idx] if not is_bulk else spatial_terms[-1][patch_idx]
                    if is_bulk:
                        top_map = torch.from_numpy(top_map).masked_fill(
                            ~model.st_support, float("-inf")
                        )
                    top_term_list = _topk_named_scores_1d(top_map, term_ids, top_terms)
                    top_axis_list = _topk_named_scores_1d(axis_cpu[patch_idx], axis_ids, top_axes)
                    top_morph_list: List[Dict[str, float]] = []
                    if morphology_lookup is not None:
                        top_morph_list = morphology_lookup.query(sample_id, px, py)
                    saliency = float(saliency_values[patch_idx])
                    saliency_p = float(p_values[patch_idx]) if patch_idx < len(p_values) else 1.0
                    saliency_q = float(q_values[patch_idx]) if patch_idx < len(q_values) else 1.0
                    hotspot_significant = (
                        int(bool(sig_flags[patch_idx])) if patch_idx < len(sig_flags) else 0
                    )
                    attention_score = (
                        float(attn_cpu[patch_idx].item())
                        if attn_cpu is not None and patch_idx < int(attn_cpu.numel())
                        else 0.0
                    )
                    top1_axis = float(top_axis_list[0]["score"]) if top_axis_list else 0.0
                    top2_axis = float(top_axis_list[1]["score"]) if len(top_axis_list) > 1 else 0.0
                    axis_margin = top1_axis - top2_axis
                    routing_priority = (
                        max(saliency, 0.0)
                        * (1.0 + max(attention_score, 0.0))
                        * (1.0 + max(axis_margin, 0.0))
                    )
                    if hotspot_significant and routing_priority > 0:
                        routing_bucket = "primary"
                    elif routing_priority > 0:
                        routing_bucket = "support"
                    else:
                        routing_bucket = "appendix"
                    region_rows.append(
                        {
                            "sample_id": sample_id,
                            "region_id": region_id,
                            "region_index": patch_idx,
                            "saliency": saliency,
                            "saliency_p_perm": saliency_p,
                            "saliency_q_bh": saliency_q,
                            "hotspot_significant": hotspot_significant,
                            "hotspot_perm_resamples": int(hotspot_perm_resamples),
                            "hotspot_fdr_alpha": float(hotspot_fdr_alpha),
                            "attention_score": attention_score,
                            "axis_margin": float(axis_margin),
                            "routing_priority": float(routing_priority),
                            "routing_bucket": routing_bucket,
                            "centroid_x": px,
                            "centroid_y": py,
                            "bbox_x1": px,
                            "bbox_y1": py,
                            "bbox_x2": px,
                            "bbox_y2": py,
                            "support_patch_count": 1,
                            "top_terms": json.dumps(top_term_list, ensure_ascii=False),
                            "top_axes": json.dumps(top_axis_list, ensure_ascii=False),
                            "top_morphologies": json.dumps(top_morph_list, ensure_ascii=False),
                        }
                    )
                    support_rows.append(
                        {
                            "sample_id": sample_id,
                            "region_id": region_id,
                            "region_index": patch_idx,
                            "patch_index": patch_idx,
                            "patch_rank": 0,
                            "support_weight": 1.0,
                            "routing_priority": float(routing_priority),
                            "routing_bucket": routing_bucket,
                            "patch_x": px,
                            "patch_y": py,
                        }
                    )
                if patch_score_npz_path is not None:
                    score_sample_ids.extend([str(sample_id)] * patch_count)
                    score_patch_index.append(np.arange(patch_count, dtype=np.int32))
                    score_x.append(patch_x_grid)
                    score_y.append(patch_y_grid)
                    score_terms.append(term_cpu.numpy().astype(np.float32, copy=False))
                    score_axes.append(axis_cpu.numpy().astype(np.float32, copy=False))
                edge_rows.extend(
                    _patch_knn_edges(
                        sample_id,
                        coords_cpu,
                        axis_logits=axis_cpu,
                        saliency=saliency_values,
                        edge_k=edge_k,
                        cosine_threshold=float(signed_edge_cosine_threshold),
                        high_saliency_quantile=float(signed_edge_high_saliency_quantile),
                    )
                )
                json_rows.append(
                    {
                        "sample_id": sample_id,
                        "patch_count": patch_count,
                        "edge_count": sum(
                            (1 for row in edge_rows if row["sample_id"] == sample_id)
                        ),
                    }
                )
                sample_count += 1
                if max_samples > 0 and sample_count >= max_samples:
                    break
            if max_samples > 0 and sample_count >= max_samples:
                break
    region_df = pd.DataFrame(region_rows)
    edge_df = pd.DataFrame(edge_rows)
    support_df = pd.DataFrame(support_rows)
    region_df.to_parquet(spatial_region_path, index=False)
    edge_df.to_parquet(spatial_edge_path, index=False)
    support_df.to_parquet(spatial_support_path, index=False)
    region_df_ecology = region_df.copy()
    for column in ("top_axes", "top_morphologies"):
        if column in region_df_ecology.columns:
            region_df_ecology[column] = region_df_ecology[column].apply(
                lambda value: json.loads(value) if isinstance(value, str) and value else []
            )
    (axis_field_df, ecology_motif_df, ecology_summary_df) = derive_spatial_ecology_tables(
        region_df_ecology,
        edge_df,
        top_k_axes=max(top_axes * 4, 12),
        max_neighbors=max(edge_k, 1),
        top_k_motifs=16,
    )
    ecology_motif_df = _jsonify_nested_object_columns(ecology_motif_df)
    ecology_summary_df = _jsonify_nested_object_columns(ecology_summary_df)
    if not axis_field_df.empty:
        axis_field_df.to_parquet(axis_field_path, index=False)
    if not ecology_motif_df.empty:
        ecology_motif_df.to_parquet(ecology_motif_path, index=False)
    if not ecology_summary_df.empty:
        ecology_summary_df.to_parquet(ecology_summary_path, index=False)
    with spatial_jsonl_path.open("w", encoding="utf-8") as handle:
        for row in json_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    patch_score_rows = 0
    if patch_score_npz_path is not None and score_terms:
        term_matrix = np.concatenate(score_terms, axis=0)
        axis_matrix = np.concatenate(score_axes, axis=0)
        patch_index_arr = np.concatenate(score_patch_index, axis=0)
        x_arr = np.concatenate(score_x, axis=0)
        y_arr = np.concatenate(score_y, axis=0)
        sample_ids_arr = np.asarray(score_sample_ids, dtype=str)
        np.savez_compressed(
            patch_score_npz_path,
            sample_ids=sample_ids_arr,
            patch_index=patch_index_arr,
            x=x_arr,
            y=y_arr,
            term_ids=np.asarray(list(term_ids), dtype=str),
            axis_ids=np.asarray(list(axis_ids), dtype=str),
            term_scores=term_matrix,
            axis_scores=axis_matrix,
            **(
                dict(
                    st_term_scores=np.concatenate(spatial_terms),
                    st_support=model.st_support.numpy(),
                    bulk_support=model.bulk_support.numpy(),
                )
                if spatial_terms
                else {}
            ),
            coord_unit=np.asarray(["patch_grid"], dtype=str),
            patch_size=np.asarray([512.0], dtype=np.float32),
        )
        patch_score_rows = int(term_matrix.shape[0])
    LOGGER.info(
        (
            "Exported patch spatial evidence: samples=%d regions=%d edges=%d supports=%d "
            "axis_fields=%d motifs=%d ecology_summaries=%d patch_score_rows=%d"
        ),
        sample_count,
        len(region_rows),
        len(edge_rows),
        len(support_rows),
        int(len(axis_field_df)),
        int(len(ecology_motif_df)),
        int(len(ecology_summary_df)),
        patch_score_rows,
    )
    return {
        "sample_count": sample_count,
        "region_rows": len(region_rows),
        "edge_rows": len(edge_rows),
        "support_rows": len(support_rows),
        "axis_field_rows": int(len(axis_field_df)),
        "ecology_motif_rows": int(len(ecology_motif_df)),
        "ecology_summary_rows": int(len(ecology_summary_df)),
        "patch_score_rows": patch_score_rows,
    }


def _jsonify_nested_object_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    for col in out.columns:
        series = out[col]
        if series.dtype != "object":
            continue
        sample = None
        for value in series:
            if value is None:
                continue
            if isinstance(value, float) and pd.isna(value):
                continue
            sample = value
            break
        if sample is None:
            continue
        if not isinstance(sample, (dict, list, tuple, set)):
            continue
        out[col] = series.apply(
            lambda value: None
            if value is None or (isinstance(value, float) and pd.isna(value))
            else json.dumps(value, ensure_ascii=False, sort_keys=True)
        )
    return out
