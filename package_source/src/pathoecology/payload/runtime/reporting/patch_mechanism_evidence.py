from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from spatial.regions import region_role

from reporting.role_pathway_encoder import PLAYER_ROLES

TERM_COUNT = 728
AXIS_COUNT = 17
ROLE_TO_PLAYER = {role: index for (index, role) in enumerate(PLAYER_ROLES)}


def _parse_nested(value: Any) -> Any:
    if isinstance(value, str):
        text = value.strip()
        if text:
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return value
    return value


def _sample_dense_arrays(sidecar_path: Path, sample_id: str) -> dict[str, np.ndarray]:
    with np.load(Path(sidecar_path), allow_pickle=False) as payload:
        required = {
            "sample_ids",
            "patch_index",
            "x",
            "y",
            "term_ids",
            "axis_ids",
            "term_scores",
            "axis_scores",
        }
        missing = required.difference(payload.files)
        if missing:
            raise ValueError(f"Patch-score sidecar missing fields: {sorted(missing)}")
        sample_ids = np.asarray(payload["sample_ids"]).astype(str)
        selected = sample_ids == str(sample_id)
        if not bool(selected.any()):
            raise KeyError(f"Sample {sample_id!r} is absent from {sidecar_path}")
        result = {
            "patch_index": np.asarray(payload["patch_index"])[selected].astype(np.int64),
            "x": np.asarray(payload["x"])[selected].astype(np.float32),
            "y": np.asarray(payload["y"])[selected].astype(np.float32),
            "term_ids": np.asarray(payload["term_ids"]).astype(str),
            "axis_ids": np.asarray(payload["axis_ids"]).astype(str),
            "term_scores": np.asarray(payload["term_scores"])[selected].astype(np.float32),
            "axis_scores": np.asarray(payload["axis_scores"])[selected].astype(np.float32),
        }
    if result["term_scores"].ndim != 2 or result["term_scores"].shape[1] != TERM_COUNT:
        raise ValueError(f"Canonical patch term tensor must be [P,{TERM_COUNT}]")
    if result["axis_scores"].ndim != 2 or result["axis_scores"].shape[1] != AXIS_COUNT:
        raise ValueError(f"Canonical patch axis tensor must be [P,{AXIS_COUNT}]")
    if len(set(result["term_ids"].tolist())) != TERM_COUNT:
        raise ValueError("Canonical sidecar requires 728 unique term IDs")
    if not np.isfinite(result["term_scores"]).all() or not np.isfinite(result["axis_scores"]).all():
        raise ValueError("Patch mechanism scores contain NaN/Inf")
    return result


def load_patch_evidence(
    sidecar_path: Path,
    patch_metadata: pd.DataFrame | Path,
    sample_id: str,
    *,
    device: torch.device | str | None = None,
    coordinate_tolerance: float = 0.0001,
) -> dict[str, Any]:
    dense = _sample_dense_arrays(Path(sidecar_path), sample_id)
    metadata = (
        pd.read_parquet(patch_metadata)
        if isinstance(patch_metadata, (str, Path))
        else patch_metadata.copy()
    )
    metadata = metadata[metadata["sample_id"].astype(str) == str(sample_id)].copy()
    if metadata.empty:
        raise KeyError(f"Sample {sample_id!r} has no patch metadata")
    required = {
        "region_id",
        "region_index",
        "centroid_x",
        "centroid_y",
        "saliency",
        "hotspot_significant",
        "support_patch_count",
    }
    missing = required.difference(metadata.columns)
    if missing:
        raise ValueError(f"Patch metadata missing fields: {sorted(missing)}")
    metadata["region_index"] = pd.to_numeric(metadata["region_index"], errors="raise").astype(int)
    metadata = metadata.sort_values("region_index", kind="stable").reset_index(drop=True)
    expected_ids = metadata["region_index"].map(lambda index: f"patch_{index:06d}")
    if not metadata["region_id"].astype(str).reset_index(drop=True).equals(expected_ids):
        raise ValueError("Canonical region_id must map one-to-one to patch_index")
    if not bool((pd.to_numeric(metadata["support_patch_count"]) == 1).all()):
        raise ValueError("Canonical patch evidence requires support_patch_count==1")
    if metadata["region_index"].duplicated().any():
        raise ValueError("Patch metadata contains duplicate region_index")
    order = np.argsort(dense["patch_index"], kind="stable")
    for key in ("patch_index", "x", "y", "term_scores", "axis_scores"):
        dense[key] = dense[key][order]
    if not np.array_equal(metadata["region_index"].to_numpy(), dense["patch_index"]):
        raise ValueError("Dense sidecar and metadata patch indices do not match one-to-one")
    meta_x = pd.to_numeric(metadata["centroid_x"], errors="raise").to_numpy(np.float32)
    meta_y = pd.to_numeric(metadata["centroid_y"], errors="raise").to_numpy(np.float32)
    if not np.allclose(meta_x, dense["x"], atol=coordinate_tolerance, rtol=0.0):
        raise ValueError("Dense sidecar x coordinates disagree with metadata")
    if not np.allclose(meta_y, dense["y"], atol=coordinate_tolerance, rtol=0.0):
        raise ValueError("Dense sidecar y coordinates disagree with metadata")
    roles: list[str] = []
    original_morphology: list[Any] = []
    for row in metadata.to_dict("records"):
        row["top_morphologies"] = _parse_nested(row.get("top_morphologies"))
        roles.append(region_role(row))
        original_morphology.append(row.get("top_morphologies"))
    saliency = np.maximum(
        pd.to_numeric(metadata["saliency"], errors="coerce").fillna(0.0).to_numpy(np.float32), 0.0
    )
    hotspot = (
        pd.to_numeric(metadata["hotspot_significant"], errors="coerce")
        .fillna(0.0)
        .to_numpy(np.float32)
        > 0
    )
    weight = saliency * np.where(hotspot, 1.25, 1.0).astype(np.float32)
    return {
        "sample_id": str(sample_id),
        "patch_index": torch.as_tensor(dense["patch_index"], dtype=torch.long, device=device),
        "x": torch.as_tensor(dense["x"], dtype=torch.float32, device=device),
        "y": torch.as_tensor(dense["y"], dtype=torch.float32, device=device),
        "term_ids": dense["term_ids"].tolist(),
        "axis_ids": dense["axis_ids"].tolist(),
        "term_scores": torch.as_tensor(dense["term_scores"], dtype=torch.float32, device=device),
        "axis_scores": torch.as_tensor(dense["axis_scores"], dtype=torch.float32, device=device),
        "patch_weight": torch.as_tensor(weight, dtype=torch.float32, device=device),
        "roles": tuple(roles),
        "original_morphology": tuple(original_morphology),
    }


def aggregate_full_pathway_evidence(
    patch: dict[str, Any], *, global_evidence: torch.Tensor
) -> dict[str, torch.Tensor]:
    scores = patch["term_scores"]
    weights = patch["patch_weight"].to(dtype=scores.dtype, device=scores.device)
    if scores.ndim != 2 or scores.shape[1] != TERM_COUNT:
        raise ValueError(f"term_scores must have shape [P,{TERM_COUNT}]")
    if weights.shape != (scores.shape[0],):
        raise ValueError("patch_weight must have shape [P]")
    global_evidence = torch.as_tensor(global_evidence, dtype=scores.dtype, device=scores.device)
    if global_evidence.shape != (TERM_COUNT,):
        raise ValueError(f"global_evidence must have shape [{TERM_COUNT}]")
    if not torch.isfinite(global_evidence).all():
        raise ValueError("global_evidence contains NaN/Inf")
    localized: list[torch.Tensor] = []
    role_weight_mass: list[torch.Tensor] = []
    for role in PLAYER_ROLES:
        role_mask = torch.tensor(
            [observed == role for observed in patch["roles"]],
            dtype=scores.dtype,
            device=scores.device,
        )
        role_weights = weights * role_mask
        mass = role_weights.sum()
        localized.append((role_weights[:, None] * scores).sum(dim=0) / mass.clamp_min(1e-12))
        role_weight_mass.append(mass)
    absolute = torch.stack(localized, dim=-1)
    role_weight_mass_tensor = torch.stack(role_weight_mass)
    role_observed = role_weight_mass_tensor > 1e-12
    allocation = torch.zeros_like(absolute)
    if bool(role_observed.any()):
        masked_logits = absolute.masked_fill(~role_observed.unsqueeze(0), float("-inf"))
        allocation = torch.softmax(masked_logits, dim=-1)
        allocation = torch.where(
            role_observed.unsqueeze(0), allocation, torch.zeros_like(allocation)
        )
    absolute_scores = scores.abs()
    total_weight = weights.sum()
    weighted_magnitude = (weights[:, None] * absolute_scores).sum(dim=0)
    extent = weighted_magnitude / (total_weight * absolute_scores.amax(dim=0) + 1e-12)
    extent = extent.clamp(0.0, 1.0)
    contribution = weights[:, None] * absolute_scores
    effective_support = contribution.sum(dim=0).square() / (
        contribution.square().sum(dim=0) + 1e-12
    )
    support_reliability = 1.0 - torch.exp(-effective_support)
    evidence_values = torch.stack(
        [
            global_evidence[:, None].expand(-1, len(PLAYER_ROLES)),
            absolute,
            allocation,
            extent[:, None].expand(-1, len(PLAYER_ROLES)),
        ],
        dim=-1,
    )
    g_mask = torch.ones_like(absolute)
    aq_mask = role_observed.unsqueeze(0).expand_as(absolute).to(scores.dtype)
    e_mask = torch.full_like(absolute, float(bool((total_weight > 1e-12).item())))
    evidence_mask = torch.stack([g_mask, aq_mask, aq_mask, e_mask], dim=-1)
    q_baseline = torch.zeros(len(PLAYER_ROLES), dtype=scores.dtype, device=scores.device)
    n_observed = role_observed.sum()
    if bool(n_observed > 0):
        q_baseline = role_observed.to(scores.dtype) / n_observed.to(scores.dtype)
    return {
        "G": global_evidence,
        "A": absolute,
        "Q": allocation,
        "E": extent,
        "evidence_values": evidence_values,
        "evidence_mask": evidence_mask,
        "support_reliability": support_reliability,
        "role_weight_mass": role_weight_mass_tensor,
        "role_observed": role_observed,
        "q_baseline": q_baseline,
    }
