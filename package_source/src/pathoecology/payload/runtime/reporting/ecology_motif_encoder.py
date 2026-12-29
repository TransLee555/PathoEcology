from __future__ import annotations

import json
import math
from typing import Any, Iterable

import torch
from torch import nn

ROLE_VOCAB = ("unknown", "tumor", "til_rich", "stroma", "necrosis", "adipose", "other")
ROLE_TO_INDEX = {role: idx for (idx, role) in enumerate(ROLE_VOCAB)}
ROLE_ALIASES = {"immune": "til_rich", "til": "til_rich", "tumour": "tumor"}
MOTIF_RELATION_FEATURES = (
    "concordant_fraction",
    "opposing_fraction",
    "boundary_fraction",
    "signed_edge_signal",
    "structured_interaction_coverage",
)
MOTIF_STRENGTH_FEATURES = ("log1p_motif_score", "log1p_instance_count")
MOTIF_RELIABILITY_FEATURES = ("instance_support_reliability", "structured_interaction_coverage")


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _clip01(value: Any) -> float:
    return min(max(_safe_float(value), 0.0), 1.0)


def normalize_role(value: Any) -> str:
    role = str(value or "").strip().lower()
    role = ROLE_ALIASES.get(role, role)
    return role if role in ROLE_TO_INDEX else "unknown"


def parse_neighbor_roles(value: Any) -> tuple[str, ...]:
    if value is None:
        raw: Iterable[Any] = ()
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raw = ()
        else:
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                parsed = [part for part in text.replace("+", ",").split(",") if part.strip()]
            raw = parsed if isinstance(parsed, (list, tuple)) else [parsed]
    elif isinstance(value, (list, tuple, set)):
        raw = value
    elif hasattr(value, "tolist"):
        converted = value.tolist()
        raw = converted if isinstance(converted, list) else [converted]
    else:
        raw = [value]
    return tuple(sorted((normalize_role(item) for item in raw)))


def motif_semantic_key(row: dict[str, Any]) -> tuple[str, tuple[str, ...], str]:
    return (
        normalize_role(row.get("center_role")),
        parse_neighbor_roles(row.get("neighbor_roles")),
        str(row.get("dominant_axis_id") or "axis_unknown").strip() or "axis_unknown",
    )


def build_axis_vocabulary(axis_ids: Iterable[Any]) -> dict[str, int]:
    values = sorted({str(axis).strip() for axis in axis_ids if str(axis).strip()})
    return {axis: idx + 1 for (idx, axis) in enumerate(values)}


def _interaction_counts(value: Any) -> dict[str, float]:
    if isinstance(value, dict):
        payload = value
    elif isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            parsed = {}
        payload = parsed if isinstance(parsed, dict) else {}
    else:
        payload = {}
    return {
        name: max(_safe_float(payload.get(name)), 0.0)
        for name in ("co_localized", "excluded", "compartmentalized", "diffuse")
    }


def structured_interaction_coverage(value: Any) -> float:
    counts = _interaction_counts(value)
    structured = counts["co_localized"] + counts["excluded"] + counts["compartmentalized"]
    total = structured + counts["diffuse"]
    return float(structured / total) if total > 0.0 else 0.0


def tensorize_motifs(
    motifs: list[dict[str, Any]],
    axis_to_index: dict[str, int],
    *,
    device: torch.device | str | None = None,
) -> dict[str, torch.Tensor]:
    retained = list(motifs[:16])
    if not retained:
        retained = [{}]
    center_roles: list[int] = []
    neighbor_composition: list[list[float]] = []
    axes: list[int] = []
    relation_features: list[list[float]] = []
    strength_features: list[list[float]] = []
    reliability_features: list[list[float]] = []
    valid_mask: list[bool] = []
    for row in retained:
        (center_role, neighbor_roles, axis_id) = motif_semantic_key(row)
        counts = [0.0] * len(ROLE_VOCAB)
        for role in neighbor_roles:
            counts[ROLE_TO_INDEX[role]] += 1.0
        total_neighbors = sum(counts)
        if total_neighbors > 0.0:
            counts = [count / total_neighbors for count in counts]
        coverage = structured_interaction_coverage(row.get("interaction_type_counts"))
        instance_count = max(_safe_float(row.get("instance_count")), 0.0)
        instance_reliability = 1.0 - math.exp(-instance_count)
        signed_edge = _safe_float(row.get("mean_signed_edge"))
        signed_signal = math.copysign(math.log1p(abs(signed_edge)), signed_edge)
        center_roles.append(ROLE_TO_INDEX[center_role])
        neighbor_composition.append(counts)
        axes.append(axis_to_index.get(axis_id, 0))
        relation_features.append(
            [
                _clip01(row.get("co_localized_fraction")),
                _clip01(row.get("excluded_fraction")),
                _clip01(row.get("compartmentalized_fraction")),
                float(signed_signal),
                float(coverage),
            ]
        )
        strength_features.append(
            [math.log1p(max(_safe_float(row.get("motif_score")), 0.0)), math.log1p(instance_count)]
        )
        reliability_features.append([float(instance_reliability), float(coverage)])
        valid_mask.append(bool(row))
    reliability_tensor = torch.tensor(reliability_features, dtype=torch.float32, device=device)
    scalar_reliability = torch.sqrt(
        reliability_tensor[:, 0].clamp_min(0.0) * reliability_tensor[:, 1].clamp_min(0.0)
    )
    return {
        "center_role_index": torch.tensor(center_roles, dtype=torch.long, device=device),
        "neighbor_role_composition": torch.tensor(
            neighbor_composition, dtype=torch.float32, device=device
        ),
        "axis_index": torch.tensor(axes, dtype=torch.long, device=device),
        "relation_features": torch.tensor(relation_features, dtype=torch.float32, device=device),
        "strength_features": torch.tensor(strength_features, dtype=torch.float32, device=device),
        "motif_reliability_features": reliability_tensor,
        "motif_reliability": scalar_reliability,
        "mask": torch.tensor(valid_mask, dtype=torch.bool, device=device),
    }


class StructuredEcologyMotifEncoder(nn.Module):
    def __init__(self, *, axis_embedding: nn.Embedding, d_model: int = 64) -> None:
        super().__init__()
        role_dim = 8
        self.d_model = int(d_model)
        self.axis_embedding = axis_embedding
        self.center_role_embedding = nn.Embedding(len(ROLE_VOCAB), role_dim)
        self.neighbor_role_embedding = nn.Embedding(len(ROLE_VOCAB), role_dim)
        input_dim = (
            role_dim
            + role_dim
            + axis_embedding.embedding_dim
            + len(MOTIF_RELATION_FEATURES)
            + len(MOTIF_STRENGTH_FEATURES)
        )
        self.token_projection = nn.Sequential(
            nn.Linear(input_dim, d_model), nn.GELU(), nn.LayerNorm(d_model)
        )

    def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        center = self.center_role_embedding(inputs["center_role_index"])
        neighbors = inputs["neighbor_role_composition"] @ self.neighbor_role_embedding.weight
        axis = self.axis_embedding(inputs["axis_index"])
        token = self.token_projection(
            torch.cat(
                [center, neighbors, axis, inputs["relation_features"], inputs["strength_features"]],
                dim=-1,
            )
        )
        return {
            "tokens": token,
            "mask": inputs["mask"],
            "motif_reliability": inputs["motif_reliability"],
            "motif_reliability_features": inputs["motif_reliability_features"],
            "axis_embedding": axis,
        }
