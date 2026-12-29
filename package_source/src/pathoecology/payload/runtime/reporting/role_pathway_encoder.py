from __future__ import annotations

import math
from typing import Any

import pandas as pd
import torch
from torch import nn

from reporting.ecology_motif_encoder import build_axis_vocabulary

PLAYER_ROLES = ("tumor", "til_rich", "stroma")
PRIOR_ROLE_VOCAB = ("unknown", "tumor", "til_rich", "stroma", "multi")
PRIOR_ROLE_TO_INDEX = {role: idx for (idx, role) in enumerate(PRIOR_ROLE_VOCAB)}
BIOLOGICAL_PRIOR_FEATURES = (
    "direction_confidence",
    "compartment_confidence",
    "cancer_context_confidence",
    "pathway_response_confidence",
    "common_essential_penalty",
)
PATHWAY_RELIABILITY_FEATURES = (
    "overall_prior_confidence",
    "spatial_ecology_confidence",
    "compartment_confidence",
    "direction_confidence",
    "support_reliability",
)
ROLE_EVIDENCE_FEATURES = (
    "global_mechanism_evidence",
    "current_role_absolute_evidence",
    "current_role_relative_allocation",
    "spatial_support_extent",
)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        output = float(value)
    except (TypeError, ValueError):
        return default
    return output if math.isfinite(output) else default


def _clip01(value: Any) -> float:
    return min(max(_safe_float(value), 0.0), 1.0)


def _normal_prior_role(value: Any) -> str:
    role = str(value or "").strip().lower()
    role = {"immune": "til_rich", "til": "til_rich", "tumour": "tumor"}.get(role, role)
    return role if role in PRIOR_ROLE_TO_INDEX else "unknown"


def _canonical_preferred_role(base: dict[str, Any]) -> str:
    roles = {
        _normal_prior_role(base.get(field))
        for field in ("target_role", "utility_target", "preferred_role")
    }
    roles.discard("unknown")
    if len(roles) > 1:
        raise ValueError("Canonical preferred-role provenance fields disagree")
    return next(iter(roles), "unknown")


def build_pathway_vocabulary(prior: pd.DataFrame) -> dict[str, Any]:
    if prior["term_id"].astype(str).nunique() != 728:
        raise ValueError("Pathway vocabulary requires the canonical 728-term prior")
    term_ids = sorted(prior["term_id"].astype(str).unique())
    axis_to_index = build_axis_vocabulary(prior.get("axis_id", pd.Series(dtype=str)).fillna(""))
    categories = sorted(
        {
            str(value).strip().lower()
            for value in prior.get("category_refined", pd.Series(dtype=str)).fillna("")
            if str(value).strip()
        }
    )
    modes = sorted(
        {
            str(value).strip().lower()
            for column in ("role_directed_interaction_mode", "interaction_mode")
            for value in prior.get(column, pd.Series(dtype=str)).fillna("")
            if str(value).strip()
        }
    )
    return {
        "term_ids": term_ids,
        "term_to_index": {term_id: index + 1 for (index, term_id) in enumerate(term_ids)},
        "axis_to_index": axis_to_index,
        "category_to_index": {value: index + 1 for (index, value) in enumerate(categories)},
        "mode_to_index": {value: index + 1 for (index, value) in enumerate(modes)},
    }


def tensorize_pathways(
    evidence: dict[str, torch.Tensor],
    prior: pd.DataFrame,
    vocabulary: dict[str, Any],
    *,
    device: torch.device | str | None = None,
) -> dict[str, torch.Tensor]:
    term_ids = list(vocabulary["term_ids"])
    if len(term_ids) != 728:
        raise ValueError("Canonical core requires all 728 pathway IDs")
    prior_rows = (
        prior.assign(term_id=prior["term_id"].astype(str))
        .set_index("term_id", drop=False)
        .to_dict("index")
    )
    required_evidence = {
        "G",
        "A",
        "Q",
        "E",
        "evidence_values",
        "evidence_mask",
        "support_reliability",
        "q_baseline",
        "role_observed",
    }
    missing = required_evidence.difference(evidence)
    if missing:
        raise ValueError(f"Dense evidence missing fields: {sorted(missing)}")
    values = evidence["evidence_values"].to(device=device, dtype=torch.float32)
    observed = evidence["evidence_mask"].to(device=device, dtype=torch.float32)
    if values.shape != (728, len(PLAYER_ROLES), len(ROLE_EVIDENCE_FEATURES)):
        raise ValueError("evidence_values must have shape [728,3,4]")
    if observed.shape != values.shape:
        raise ValueError("evidence_mask must match evidence_values")
    q_baseline = evidence["q_baseline"].to(device=device, dtype=torch.float32)
    role_observed = evidence["role_observed"].to(device=device, dtype=torch.bool)
    if q_baseline.shape != (len(PLAYER_ROLES),):
        raise ValueError("q_baseline must have shape [3]")
    if role_observed.shape != (len(PLAYER_ROLES),):
        raise ValueError("role_observed must have shape [3]")
    if bool(role_observed.any()):
        expected = role_observed.to(torch.float32) / role_observed.sum().to(torch.float32)
    else:
        expected = torch.zeros_like(q_baseline)
    if not torch.allclose(q_baseline, expected, atol=1e-06, rtol=0.0):
        raise ValueError("q_baseline must be uniform over observed ecological roles")
    term_index: list[int] = []
    axis_index: list[int] = []
    category_index: list[int] = []
    preferred_role_index: list[int] = []
    directed_mode_index: list[int] = []
    interaction_mode_index: list[int] = []
    biological_prior: list[list[float]] = []
    static_reliability: list[list[float]] = []
    reportability_mask: list[bool] = []
    for term_id in term_ids:
        base = dict(prior_rows[term_id])
        term_index.append(vocabulary["term_to_index"][term_id])
        axis_index.append(
            vocabulary["axis_to_index"].get(str(base.get("axis_id") or "").strip(), 0)
        )
        category = str(base.get("category_refined") or "").strip().lower()
        category_index.append(vocabulary["category_to_index"].get(category, 0))
        preferred = _canonical_preferred_role(base)
        preferred_role_index.append(PRIOR_ROLE_TO_INDEX[preferred])
        directed_mode_index.append(
            vocabulary["mode_to_index"].get(
                str(base.get("role_directed_interaction_mode") or "").strip().lower(), 0
            )
        )
        interaction_mode_index.append(
            vocabulary["mode_to_index"].get(
                str(base.get("interaction_mode") or "").strip().lower(), 0
            )
        )
        biological_prior.append([_clip01(base.get(name)) for name in BIOLOGICAL_PRIOR_FEATURES])
        static_reliability.append(
            [
                _clip01(base.get("overall_prior_confidence")),
                _clip01(base.get("spatial_ecology_confidence")),
                _clip01(base.get("compartment_confidence")),
                _clip01(base.get("direction_confidence")),
            ]
        )
        reportability = str(base.get("final_report_tier") or "").strip().lower()
        suitability = str(base.get("semantic_suitability") or "").strip().lower()
        reportability_mask.append(
            reportability not in {"appendix", "exclude"} and suitability != "exclude"
        )
    static_tensor = torch.tensor(static_reliability, dtype=torch.float32, device=device)
    support = evidence["support_reliability"].to(device=device, dtype=torch.float32)
    if support.shape != (728,):
        raise ValueError("support_reliability must have shape [728]")
    reliability = torch.cat([static_tensor, support[:, None]], dim=-1)
    reliability = reliability[:, None, :].expand(-1, len(PLAYER_ROLES), -1).clone()
    reliability_mask = torch.ones_like(reliability)
    return {
        "term_index": torch.tensor(term_index, dtype=torch.long, device=device),
        "axis_index": torch.tensor(axis_index, dtype=torch.long, device=device),
        "category_index": torch.tensor(category_index, dtype=torch.long, device=device),
        "preferred_role_index": torch.tensor(preferred_role_index, dtype=torch.long, device=device),
        "directed_mode_index": torch.tensor(directed_mode_index, dtype=torch.long, device=device),
        "interaction_mode_index": torch.tensor(
            interaction_mode_index, dtype=torch.long, device=device
        ),
        "biological_prior": torch.tensor(biological_prior, dtype=torch.float32, device=device),
        "evidence_values": values,
        "evidence_mask": observed,
        "pathway_reliability": reliability,
        "pathway_reliability_mask": reliability_mask,
        "G": evidence["G"].to(device=device, dtype=torch.float32),
        "A": evidence["A"].to(device=device, dtype=torch.float32),
        "Q": evidence["Q"].to(device=device, dtype=torch.float32),
        "E": evidence["E"].to(device=device, dtype=torch.float32),
        "q_baseline": q_baseline,
        "role_observed": role_observed,
        "reportability_mask": torch.tensor(reportability_mask, dtype=torch.bool, device=device),
    }


class RolePathwayEncoder(nn.Module):
    def __init__(
        self,
        *,
        n_terms: int,
        n_categories: int,
        n_modes: int,
        axis_embedding: nn.Embedding,
        d_model: int = 64,
        term_dim: int = 16,
    ) -> None:
        super().__init__()
        if int(n_terms) != 728:
            raise ValueError("Canonical role-pathway encoder requires 728 terms")
        compact_dim = 8
        self.d_model = int(d_model)
        self.axis_embedding = axis_embedding
        self.term_embedding = nn.Embedding(int(n_terms) + 1, int(term_dim))
        self.category_embedding = nn.Embedding(int(n_categories) + 1, compact_dim)
        self.preferred_role_embedding = nn.Embedding(len(PRIOR_ROLE_VOCAB), compact_dim)
        self.player_role_embedding = nn.Embedding(len(PLAYER_ROLES), compact_dim)
        self.directed_mode_embedding = nn.Embedding(int(n_modes) + 1, compact_dim)
        self.interaction_mode_embedding = nn.Embedding(int(n_modes) + 1, compact_dim)
        identity_dim = int(term_dim) + axis_embedding.embedding_dim + compact_dim
        self.identity_projection = nn.Linear(identity_dim, d_model)
        self.biological_prior_projection = nn.Sequential(
            nn.Linear(len(BIOLOGICAL_PRIOR_FEATURES), d_model), nn.GELU()
        )
        self.role_prior_projection = nn.Sequential(
            nn.Linear(4 * compact_dim + 1, d_model), nn.GELU()
        )
        self.mechanism_projection = nn.Sequential(
            nn.Linear(2 * len(ROLE_EVIDENCE_FEATURES), d_model), nn.GELU()
        )
        self.output_norm = nn.LayerNorm(d_model)

    def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        term = self.term_embedding(inputs["term_index"])
        axis = self.axis_embedding(inputs["axis_index"])
        category = self.category_embedding(inputs["category_index"])
        identity = self.identity_projection(torch.cat([term, axis, category], dim=-1))
        biological_prior = self.biological_prior_projection(inputs["biological_prior"])
        role_ids = torch.arange(len(PLAYER_ROLES), device=term.device)
        current_role = (
            self.player_role_embedding(role_ids).unsqueeze(0).expand(term.shape[0], -1, -1)
        )
        preferred = self.preferred_role_embedding(inputs["preferred_role_index"])
        preferred = preferred.unsqueeze(1).expand(-1, len(PLAYER_ROLES), -1)
        role_match = (
            (
                inputs["preferred_role_index"].unsqueeze(1)
                == (role_ids + PRIOR_ROLE_TO_INDEX["tumor"]).unsqueeze(0)
            )
            .to(term.dtype)
            .unsqueeze(-1)
        )
        directed = self.directed_mode_embedding(inputs["directed_mode_index"])
        directed = directed.unsqueeze(1).expand(-1, len(PLAYER_ROLES), -1)
        interaction = self.interaction_mode_embedding(inputs["interaction_mode_index"])
        interaction = interaction.unsqueeze(1).expand(-1, len(PLAYER_ROLES), -1)
        role_prior = self.role_prior_projection(
            torch.cat([current_role, preferred, role_match, directed, interaction], dim=-1)
        )
        mechanism_input = torch.cat(
            [inputs["evidence_values"] * inputs["evidence_mask"], inputs["evidence_mask"]], dim=-1
        )
        mechanism = self.mechanism_projection(mechanism_input)
        state = self.output_norm(
            identity.unsqueeze(1) + biological_prior.unsqueeze(1) + role_prior + mechanism
        )
        return {
            "state": state,
            "identity_state": identity,
            "biological_prior_state": biological_prior,
            "role_conditioned_prior_state": role_prior,
            "sample_mechanism_state": mechanism,
            "pathway_reliability": inputs["pathway_reliability"],
            "pathway_reliability_mask": inputs["pathway_reliability_mask"],
            "role_match": role_match.squeeze(-1),
            "axis_embedding": axis,
        }
