from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from reporting.role_pathway_encoder import PLAYER_ROLES


class RoleConditionedEcologyCrossAttention(nn.Module):
    def __init__(self, *, d_model: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.query = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)
        self.context_projection = nn.Linear(d_model, d_model, bias=False)
        self.axis_bias = nn.Parameter(torch.zeros(n_heads))
        self.reliability_bias_raw = nn.Parameter(torch.zeros(n_heads))
        self.pathway_gate_weight_raw = nn.Parameter(torch.zeros(5))
        self.context_gate_weight_raw = nn.Parameter(torch.zeros(()))
        self.gate_bias = nn.Parameter(torch.zeros(()))
        self.output_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        pathway_state: torch.Tensor,
        pathway_axis: torch.Tensor,
        pathway_reliability: torch.Tensor,
        motif_tokens: torch.Tensor,
        motif_axis: torch.Tensor,
        motif_reliability: torch.Tensor,
        motif_mask: torch.Tensor,
        *,
        enabled: bool = True,
        use_gate: bool = True,
    ) -> dict[str, torch.Tensor]:
        if pathway_state.ndim != 4 or motif_tokens.ndim != 3:
            raise ValueError("Expected pathway_state [B,K,R,D] and motif_tokens [B,M,D]")
        (batch, n_terms, n_roles, _) = pathway_state.shape
        n_motifs = motif_tokens.shape[1]
        attention_shape = (batch, self.n_heads, n_terms, n_roles, n_motifs)
        if not enabled or n_motifs == 0:
            zeros = pathway_state.new_zeros((batch, n_terms, n_roles))
            return {
                "state": pathway_state,
                "context": torch.zeros_like(pathway_state),
                "attention": pathway_state.new_zeros(attention_shape),
                "attention_entropy": zeros,
                "context_reliability": zeros,
                "ecology_gate": zeros,
            }
        if pathway_axis.ndim == 2:
            pathway_axis = pathway_axis.unsqueeze(0).expand(batch, -1, -1)
        query = self.query(pathway_state).view(batch, n_terms, n_roles, self.n_heads, self.head_dim)
        key = self.key(motif_tokens).view(batch, n_motifs, self.n_heads, self.head_dim)
        value = self.value(motif_tokens).view(batch, n_motifs, self.n_heads, self.head_dim)
        logits = torch.einsum("bkrhd,bmhd->bhkrm", query, key) / math.sqrt(self.head_dim)
        pathway_axis_unit = F.normalize(pathway_axis, dim=-1, eps=1e-12)
        motif_axis_unit = F.normalize(motif_axis, dim=-1, eps=1e-12)
        axis_compatibility = torch.einsum("bka,bma->bkm", pathway_axis_unit, motif_axis_unit)
        logits = (
            logits + self.axis_bias.view(1, -1, 1, 1, 1) * axis_compatibility[:, None, :, None, :]
        )
        reliability_coefficient = F.softplus(self.reliability_bias_raw)
        logits = (
            logits
            + reliability_coefficient.view(1, -1, 1, 1, 1)
            * torch.log(motif_reliability.clamp_min(1e-08))[:, None, None, None, :]
        )
        valid = motif_mask[:, None, None, None, :]
        floor = torch.finfo(logits.dtype).min
        masked_logits = torch.where(valid, logits, torch.full_like(logits, floor))
        maximum = masked_logits.amax(dim=-1, keepdim=True)
        unnormalized = torch.exp(masked_logits - maximum) * valid.to(logits.dtype)
        attention = unnormalized / unnormalized.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        context_heads = torch.einsum("bhkrm,bmhd->bkrhd", attention, value)
        context = context_heads.reshape(batch, n_terms, n_roles, self.d_model)
        mean_attention = attention.mean(dim=1)
        context_reliability = torch.sum(
            mean_attention * motif_reliability[:, None, None, :], dim=-1
        )
        attention_entropy = -torch.sum(
            attention * torch.log(attention.clamp_min(1e-12)), dim=-1
        ).mean(dim=1)
        valid_sample = motif_mask.any(dim=-1)
        if use_gate:
            pathway_gate_weights = F.softplus(self.pathway_gate_weight_raw)
            context_gate_weight = F.softplus(self.context_gate_weight_raw)
            gate_logit = (
                self.gate_bias
                + torch.sum(
                    pathway_reliability.clamp(0.0, 1.0) * pathway_gate_weights.view(1, 1, 1, -1),
                    dim=-1,
                )
                + context_gate_weight * context_reliability
            )
            gate = torch.sigmoid(gate_logit)
        else:
            gate = torch.ones_like(context_reliability)
        gate = gate * valid_sample[:, None, None].to(gate.dtype)
        contextualized = self.output_norm(
            pathway_state + gate.unsqueeze(-1) * self.context_projection(context)
        )
        state = torch.where(valid_sample[:, None, None, None], contextualized, pathway_state)
        return {
            "state": state,
            "context": context,
            "attention": attention,
            "attention_entropy": attention_entropy,
            "context_reliability": context_reliability,
            "ecology_gate": gate,
        }


def top_motif_attention_entries(
    attention: torch.Tensor,
    pathway_ids: list[str],
    motif_rows: list[dict[str, Any]],
    *,
    top_n: int = 3,
) -> list[dict[str, Any]]:
    if attention.shape[0] != 1:
        raise ValueError("Diagnostic export currently requires one sample")
    mean_attention = attention[0].mean(dim=0)
    rows: list[dict[str, Any]] = []
    for term_idx, term_id in enumerate(pathway_ids):
        for role_idx, role in enumerate(PLAYER_ROLES):
            values = mean_attention[term_idx, role_idx]
            count = min(int(top_n), int(values.numel()))
            if count == 0:
                continue
            (top_values, top_indices) = torch.topk(values, count)
            for value, motif_idx in zip(top_values.tolist(), top_indices.tolist()):
                motif = motif_rows[motif_idx] if motif_idx < len(motif_rows) else {}
                rows.append(
                    {
                        "term_id": str(term_id),
                        "role": role,
                        "motif_index": int(motif_idx),
                        "motif_id": str(motif.get("motif_id") or ""),
                        "contextual_attention": float(value),
                    }
                )
    return rows
