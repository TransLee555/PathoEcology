from __future__ import annotations

import importlib
import logging
import math
import sys
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import AxisProjection
from .pathway_attention import PathwayPatchAttention

LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
VENDOR_ROOT = PROJECT_ROOT / "vendor"
VENDOR_2DMAMBA_ROOT = VENDOR_ROOT / "2DMamba" / "2DMambaMIL"


@contextmanager
def _temporary_import_root(path: Path, package_hint: str) -> Any:
    path = path.resolve()
    path_str = str(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing vendor path: {path}")
    preserved = {
        name: sys.modules[name]
        for name in list(sys.modules.keys())
        if name == package_hint or name.startswith(f"{package_hint}.")
    }
    sys.path.insert(0, path_str)
    try:
        yield
    finally:
        if path_str in sys.path:
            sys.path.remove(path_str)
        current = [
            name
            for name in list(sys.modules.keys())
            if name == package_hint or name.startswith(f"{package_hint}.")
        ]
        for name in current:
            if name not in preserved:
                sys.modules.pop(name, None)
        for name, module in preserved.items():
            sys.modules[name] = module


def _load_vendor_mamba() -> Tuple[Any, Any]:
    with _temporary_import_root(VENDOR_2DMAMBA_ROOT, "models"):
        mamba_simple = importlib.import_module("models.mamba_simple")
        mamba_mil = importlib.import_module("models.MambaMIL_2D")
    return (mamba_simple, mamba_mil)


VENDOR_MAMBA_SIMPLE = None
VENDOR_MAMBA_MIL = None
VENDOR_MAMBA_IMPORT_ERROR: Optional[Exception] = None
if VENDOR_2DMAMBA_ROOT.exists():
    try:
        (VENDOR_MAMBA_SIMPLE, VENDOR_MAMBA_MIL) = _load_vendor_mamba()
    except Exception as exc:
        VENDOR_MAMBA_IMPORT_ERROR = exc


@dataclass
class LocalForwardOutput:
    term_logits: torch.Tensor
    axis_logits: torch.Tensor
    pre_term_logits: torch.Tensor
    spatial_output: Optional["SpatialCompositionOutput"] = None
    patch_output: Optional["PatchMechanismOutput"] = None


@dataclass
class PatchMechanismOutput:
    patch_features: torch.Tensor
    term_logits: torch.Tensor
    axis_logits: torch.Tensor
    hotspot_score: torch.Tensor
    mechanism_saliency: torch.Tensor
    coords: Optional[torch.Tensor] = None


@dataclass
class SpatialCompositionOutput:
    patch_to_region_prob: torch.Tensor
    region_tokens: torch.Tensor
    region_centroids: torch.Tensor
    region_morph_mix: torch.Tensor
    region_term_logits: torch.Tensor
    region_axis_logits: torch.Tensor
    region_saliency: torch.Tensor
    region_edges: torch.Tensor
    region_edge_scores: torch.Tensor
    support_patch_indices: torch.Tensor
    support_patch_weights: torch.Tensor
    region_prototypes: torch.Tensor
    prototype_contrast_loss: torch.Tensor
    axis_consistency_loss: torch.Tensor
    morph_consistency_loss: torch.Tensor
    composer_loss_dict: Dict[str, float]
    evidence: List[Dict[str, Any]]


class LocalVisualEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.adapter = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.morphology_norm = nn.LayerNorm(input_dim)

    def forward(self, patches: torch.Tensor) -> Dict[str, torch.Tensor]:
        local_tokens = self.adapter(patches)
        morphology_tokens = self.morphology_norm(patches)
        return {"local_tokens": local_tokens, "morphology_tokens": morphology_tokens}


class CancerTermInteraction(nn.Module):
    def __init__(self, hidden_dim: int, heads: int = 4) -> None:
        super().__init__()
        self.term_from_cancer = nn.MultiheadAttention(hidden_dim, heads, batch_first=True)
        self.cancer_from_term = nn.MultiheadAttention(hidden_dim, heads, batch_first=True)
        self.term_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.cancer_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.term_gate = nn.Parameter(torch.tensor(-0.5))
        self.cancer_gate = nn.Parameter(torch.tensor(-0.5))

    def forward(
        self, term_tokens: torch.Tensor, cancer_token: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if cancer_token is None:
            return (term_tokens, None)
        term_gate = torch.sigmoid(self.term_gate)
        cancer_gate = torch.sigmoid(self.cancer_gate)
        (term_update, _) = self.term_from_cancer(term_tokens, cancer_token, cancer_token)
        term_tokens = term_tokens + term_gate * term_update
        term_tokens = term_tokens + self.term_mlp(term_tokens)
        (cancer_update, _) = self.cancer_from_term(cancer_token, term_tokens, term_tokens)
        cancer_token = cancer_token + cancer_gate * cancer_update
        cancer_token = cancer_token + self.cancer_mlp(cancer_token)
        return (term_tokens, cancer_token)


class TermPatchInteraction(nn.Module):
    def __init__(
        self, hidden_dim: int, term_count: int, heads: int = 8, attention_dim: Optional[int] = None
    ) -> None:
        super().__init__()
        self.term_count = term_count
        self.hidden_dim = hidden_dim
        self.attention_dim = attention_dim or hidden_dim
        self.cross_attender = PathwayPatchAttention(self.attention_dim, heads)
        if self.attention_dim != hidden_dim:
            self.attention_in = nn.Linear(hidden_dim, self.attention_dim)
            self.attention_out = nn.Linear(self.attention_dim, hidden_dim)
        else:
            self.attention_in = None
            self.attention_out = None
        self.term_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.image_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.term_proj = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim))

    def forward(
        self, patch_tokens: torch.Tensor, term_tokens: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if term_tokens.size(1) != self.term_count:
            raise ValueError(
                f"Expected {self.term_count} pathway tokens, got {term_tokens.size(1)}"
            )
        proj_terms = term_tokens if self.attention_in is None else self.attention_in(term_tokens)
        proj_patches = (
            patch_tokens if self.attention_in is None else self.attention_in(patch_tokens)
        )
        fused_terms, fused_images = self.cross_attender(proj_terms, proj_patches)
        if self.attention_out is not None:
            fused_terms = self.attention_out(fused_terms)
            fused_images = self.attention_out(fused_images)
        term_context = fused_terms + term_tokens
        image_context = fused_images + patch_tokens
        if not torch.isfinite(term_context).all() or not torch.isfinite(image_context).all():
            term_context = torch.nan_to_num(
                term_context, nan=0.0, posinf=10000.0, neginf=-10000.0
            ).clamp_(-10000.0, 10000.0)
            image_context = torch.nan_to_num(
                image_context, nan=0.0, posinf=10000.0, neginf=-10000.0
            ).clamp_(-10000.0, 10000.0)
        term_context = term_context + self.term_mlp(term_context)
        image_context = image_context + self.image_mlp(image_context)
        term_basis = self.term_proj(term_context)
        return (image_context, term_context, term_basis)

    def describe_bidirectional_attention(self) -> str:
        return "enabled"


class NormalizedTermDecoder(nn.Module):
    def __init__(self, term_count: int, eps: float = 1e-06) -> None:
        super().__init__()
        self.eps = float(eps)
        self.log_inverse_temperature = nn.Parameter(torch.zeros(term_count))
        self.bias = nn.Parameter(torch.zeros(term_count))

    def forward(self, patch_features: torch.Tensor, term_basis: torch.Tensor) -> torch.Tensor:
        if patch_features.dim() == 2:
            patch_features = patch_features.unsqueeze(0)
        if term_basis.dim() == 2:
            term_basis = term_basis.unsqueeze(0)
        patch_unit = F.normalize(patch_features, p=2, dim=-1, eps=self.eps)
        term_unit = F.normalize(term_basis, p=2, dim=-1, eps=self.eps)
        cosine = torch.einsum("bnd,btd->bnt", patch_unit, term_unit)
        inverse_temperature = torch.exp(self.log_inverse_temperature).clamp(0.05, 20.0)
        logits = cosine * inverse_temperature.view(1, 1, -1)
        return logits + self.bias.view(1, 1, -1)


class MechanismBlock(nn.Module):
    def __init__(
        self, hidden_dim: int, term_count: int, heads: int = 8, attention_dim: Optional[int] = None
    ) -> None:
        super().__init__()
        self.cancer_term = CancerTermInteraction(hidden_dim, heads=max(1, heads // 2))
        self.term_patch = TermPatchInteraction(
            hidden_dim, term_count, heads=heads, attention_dim=attention_dim
        )

    def forward(
        self,
        patch_tokens: torch.Tensor,
        term_tokens: torch.Tensor,
        cancer_token: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        updated_cancer = cancer_token
        if cancer_token is not None:
            (term_tokens, updated_cancer) = self.cancer_term(term_tokens, cancer_token)
        (patch_tokens, term_tokens, term_basis) = self.term_patch(patch_tokens, term_tokens)
        return (patch_tokens, term_tokens, updated_cancer, term_basis)


def _normalize_spatial_coords(coords: torch.Tensor, eps: float = 1e-06) -> torch.Tensor:
    if coords.dim() == 1:
        coords = coords.unsqueeze(-1)
    if coords.shape[-1] < 2:
        coords = F.pad(coords, (0, 2 - coords.shape[-1]))
    xy = torch.nan_to_num(coords[..., :2].float(), nan=0.0, posinf=0.0, neginf=0.0)
    if xy.numel() == 0:
        return xy
    lo = xy.amin(dim=-2, keepdim=True)
    hi = xy.amax(dim=-2, keepdim=True)
    center = 0.5 * (lo + hi)
    scale = (hi - lo).amax(dim=-1, keepdim=True).clamp_min(eps)
    return (xy - center) / scale


def _estimate_axis_step(values: torch.Tensor, eps: float = 1e-06) -> float:
    unique = torch.unique(values.detach().float()).sort().values
    if unique.numel() < 2:
        return 1.0
    diffs = torch.diff(unique)
    positive = diffs[diffs > eps]
    if positive.numel() == 0:
        return 1.0
    return max(float(positive.median().item()), eps)


class TermWiseAttentionPool(nn.Module):
    def __init__(self, term_count: int) -> None:
        super().__init__()
        self.log_sharpness = nn.Parameter(torch.full((term_count,), -2.0))
        self.log_scale = nn.Parameter(torch.zeros(term_count))
        self.bias = nn.Parameter(torch.zeros(term_count))

    def forward(self, patch_term_logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if patch_term_logits.dim() != 2:
            raise ValueError("patch_term_logits must have shape (patches, terms)")
        if patch_term_logits.shape[0] == 0:
            term_count = patch_term_logits.shape[1]
            profile = patch_term_logits.new_zeros(1, term_count)
            attention = patch_term_logits.new_zeros(term_count, 0)
            return (profile, attention)
        values = torch.nan_to_num(patch_term_logits, nan=0.0, posinf=10000.0, neginf=-10000.0)
        sharpness = F.softplus(self.log_sharpness).clamp(0.001, 20.0)
        attention_logits = values.transpose(0, 1) * sharpness.unsqueeze(-1)
        attention = F.softmax(attention_logits, dim=-1)
        pooled = (attention * values.transpose(0, 1)).sum(dim=-1)
        profile = pooled * torch.exp(self.log_scale).clamp(0.05, 20.0) + self.bias
        return (profile.unsqueeze(0), attention)


class SpatialMechanismComposer(nn.Module):
    def __init__(
        self,
        patch_dim: int,
        morph_dim: int,
        term_count: int,
        term_ids: Sequence[str],
        axis_ids: Sequence[str],
        region_slots: int = 8,
        region_dim: Optional[int] = None,
        morphology_labels: Optional[Sequence[str]] = None,
        evidence_top_terms: int = 4,
        evidence_top_morph: int = 3,
        edge_top_k: int = 4,
        include_coords: bool = True,
        support_top_k: int = 16,
        prototype_alpha: float = 0.5,
        contrast_temperature: float = 0.1,
    ) -> None:
        super().__init__()
        region_slots = max(1, int(region_slots))
        self.region_slots = region_slots
        self.region_dim = int(region_dim or patch_dim)
        self.evidence_top_terms = max(1, int(evidence_top_terms))
        self.evidence_top_morph = max(1, int(evidence_top_morph))
        self.edge_top_k = max(0, int(edge_top_k))
        self.include_coords = include_coords
        self.support_top_k = max(0, int(support_top_k))
        self.prototype_alpha = float(prototype_alpha)
        self.contrast_temperature = max(1e-06, float(contrast_temperature))
        self.term_ids = list(term_ids)
        self.axis_ids = list(axis_ids)
        default_morph = [
            "tumor_epithelium",
            "stroma",
            "lymphocyte_rich",
            "necrosis",
            "adipose",
            "normal_epithelium",
        ]
        labels = list(morphology_labels) if morphology_labels else default_morph
        self.morphology_labels = labels
        self.region_queries = nn.Parameter(torch.randn(region_slots, self.region_dim) * 0.02)
        self.patch_proj = nn.Linear(patch_dim, self.region_dim)
        self.morphology_adapter = nn.Linear(morph_dim, self.region_dim)
        self.term_adapter = nn.Linear(term_count, self.region_dim)
        self.coord_proj = nn.Sequential(
            nn.Linear(2, self.region_dim), nn.GELU(), nn.Linear(self.region_dim, self.region_dim)
        )
        self.token_norm = nn.LayerNorm(self.region_dim)
        self.region_norm = nn.LayerNorm(self.region_dim)
        self.region_mlp = nn.Sequential(
            nn.Linear(self.region_dim, self.region_dim * 2),
            nn.GELU(),
            nn.Linear(self.region_dim * 2, self.region_dim),
        )
        self.morph_head = nn.Linear(self.region_dim, len(self.morphology_labels))
        self.saliency_proj = nn.Linear(self.region_dim, 1)

    def _fuse_patches(
        self,
        patch_tokens: torch.Tensor,
        morph_tokens: torch.Tensor,
        term_logits: torch.Tensor,
        coords: Optional[torch.Tensor],
    ) -> torch.Tensor:
        fused = self.patch_proj(patch_tokens)
        fused = fused + self.morphology_adapter(morph_tokens)
        fused = fused + self.term_adapter(term_logits)
        if coords is not None and self.include_coords:
            fused = fused + self.coord_proj(_normalize_spatial_coords(coords))
        return self.token_norm(fused)

    def _normalize_regions(self, weights: torch.Tensor, eps: float = 1e-06) -> torch.Tensor:
        denom = torch.clamp(weights.sum(dim=0, keepdim=True), min=eps)
        return weights / denom

    def _build_region_graph(
        self, region_tokens: torch.Tensor, region_centroids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        slots = region_tokens.shape[0]
        device = region_tokens.device
        if slots <= 1 or self.edge_top_k <= 0:
            empty = torch.zeros(slots, 0, dtype=torch.long, device=device)
            return (empty, empty.to(region_tokens.dtype))
        k = min(self.edge_top_k, slots - 1)
        dist = torch.cdist(region_centroids, region_centroids)
        if not torch.isfinite(dist).all():
            dist = torch.nan_to_num(dist, nan=0.0, posinf=10000.0, neginf=-10000.0)
        (values, indices) = dist.topk(k + 1, largest=False)
        edges = indices[:, 1:]
        scores = torch.exp(-values[:, 1:])
        return (edges, scores)

    def _topk_support(
        self, patch_to_region_prob: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = patch_to_region_prob.device
        slots = self.region_slots
        top_k = min(self.support_top_k, patch_to_region_prob.shape[0])
        if slots == 0 or top_k == 0:
            empty_idx = torch.zeros(slots, 0, dtype=torch.long, device=device)
            empty_val = torch.zeros(slots, 0, dtype=patch_to_region_prob.dtype, device=device)
            return (empty_idx, empty_val)
        (values, indices) = torch.topk(patch_to_region_prob.transpose(0, 1), k=top_k, dim=-1)
        return (indices, values)

    def _build_region_prototypes(
        self,
        region_tokens: torch.Tensor,
        fused_tokens: torch.Tensor,
        support_idx: torch.Tensor,
        support_weights: torch.Tensor,
    ) -> torch.Tensor:
        if support_idx.numel() == 0 or fused_tokens.numel() == 0:
            return F.normalize(region_tokens, dim=-1)
        support_idx = support_idx.clamp(min=0, max=max(0, fused_tokens.shape[0] - 1))
        support_feats = fused_tokens[support_idx]
        weights = support_weights.clamp_min(1e-06)
        norm = weights.sum(dim=-1, keepdim=True)
        weights = weights / norm
        support_mean = (support_feats * weights.unsqueeze(-1)).sum(dim=1)
        proto = self.prototype_alpha * region_tokens + (1.0 - self.prototype_alpha) * support_mean
        return F.normalize(proto, dim=-1)

    def _region_prototype_contrast_loss(
        self, region_prototypes: torch.Tensor, fused_tokens: torch.Tensor, support_idx: torch.Tensor
    ) -> torch.Tensor:
        if region_prototypes.numel() == 0 or fused_tokens.numel() == 0 or support_idx.numel() == 0:
            return torch.zeros(1, device=region_prototypes.device, dtype=region_prototypes.dtype)
        temp = self.contrast_temperature
        loss_accum = torch.zeros(1, device=region_prototypes.device, dtype=region_prototypes.dtype)
        count = 0
        protos_norm = F.normalize(region_prototypes, dim=-1)
        fused_norm = F.normalize(fused_tokens, dim=-1)
        for ridx in range(protos_norm.shape[0]):
            anchor = protos_norm[ridx]
            pos_idx = support_idx[ridx].clamp(min=0, max=max(0, fused_norm.shape[0] - 1))
            pos_feats = fused_norm[pos_idx]
            if pos_feats.numel() == 0:
                continue
            pos_sim = torch.matmul(pos_feats, anchor)
            pos_term = torch.logsumexp(pos_sim / temp, dim=0)
            if protos_norm.shape[0] <= 1:
                continue
            mask = torch.ones(protos_norm.shape[0], dtype=torch.bool, device=anchor.device)
            mask[ridx] = False
            neg = protos_norm[mask]
            neg_sim = torch.matmul(neg, anchor)
            neg_term = torch.logsumexp(neg_sim / temp, dim=0)
            loss = -pos_term + torch.logsumexp(torch.stack([pos_term, neg_term]), dim=0)
            loss_accum = loss_accum + loss
            count += 1
        if count == 0:
            return torch.zeros(1, device=region_prototypes.device, dtype=region_prototypes.dtype)
        return loss_accum / count

    def _axis_consistency_loss(
        self,
        region_axis_logits: torch.Tensor,
        patch_term_logits: torch.Tensor,
        support_idx: torch.Tensor,
        support_weights: torch.Tensor,
        axis_projection: torch.Tensor,
    ) -> torch.Tensor:
        if support_idx.numel() == 0 or patch_term_logits.numel() == 0:
            return torch.zeros(1, device=region_axis_logits.device, dtype=region_axis_logits.dtype)
        support_idx = support_idx.clamp(min=0, max=max(0, patch_term_logits.shape[0] - 1))
        support_logits = patch_term_logits[support_idx]
        weights = support_weights.clamp_min(1e-06)
        norm = weights.sum(dim=-1, keepdim=True)
        weights = weights / norm
        support_mean = (support_logits * weights.unsqueeze(-1)).sum(dim=1)
        axis_projection = axis_projection.to(support_mean.dtype)
        support_axis_mean = support_mean @ axis_projection
        return F.mse_loss(region_axis_logits, support_axis_mean)

    def _topk_tensor(
        self, scores: torch.Tensor, labels: Sequence[str], k: int
    ) -> List[Dict[str, Any]]:
        if scores.numel() == 0:
            return []
        (values, indices) = torch.topk(scores, min(k, scores.shape[-1]))
        named = []
        for rank, (idx, val) in enumerate(zip(indices.tolist(), values.tolist())):
            label = labels[idx] if idx < len(labels) else str(idx)
            named.append({"rank": rank, "id": label, "score": float(val)})
        return named

    def _region_payload(
        self,
        region_term_logits: torch.Tensor,
        region_axis_logits: torch.Tensor,
        region_morph_mix: torch.Tensor,
        region_saliency: torch.Tensor,
        support_idx: torch.Tensor,
        support_weights: torch.Tensor,
    ) -> List[Dict[str, Any]]:
        payload: List[Dict[str, Any]] = []
        term_labels = self.term_ids or [
            f"TERM_{idx}" for idx in range(region_term_logits.shape[-1])
        ]
        for idx in range(region_term_logits.shape[0]):
            morph = region_morph_mix[idx]
            axis_scores = region_axis_logits[idx]
            term_scores = region_term_logits[idx]
            supports: List[Dict[str, float]] = []
            if idx < support_idx.shape[0]:
                idx_list = support_idx[idx].detach().cpu().tolist()
                weight_list = support_weights[idx].detach().cpu().tolist()
                supports = [
                    {"patch_index": int(p_idx), "weight": float(w)}
                    for (p_idx, w) in zip(idx_list, weight_list)
                ]
            payload.append(
                {
                    "region_id": f"region_{idx:02d}",
                    "saliency": float(region_saliency[idx].item()),
                    "top_morphologies": self._topk_tensor(
                        morph, self.morphology_labels, self.evidence_top_morph
                    ),
                    "top_terms": self._topk_tensor(
                        term_scores, term_labels, self.evidence_top_terms
                    ),
                    "top_axes": self._topk_tensor(
                        axis_scores, self.axis_ids, self.evidence_top_terms
                    ),
                    "support_patches": supports,
                }
            )
        return payload

    def forward(
        self,
        patch_tokens: torch.Tensor,
        morph_tokens: torch.Tensor,
        term_logits: torch.Tensor,
        coords: Optional[torch.Tensor],
        axis_projection: torch.Tensor,
    ) -> SpatialCompositionOutput:
        if patch_tokens.dim() != 2:
            raise ValueError("patch_tokens must be (patches, dim)")
        fused_tokens = self._fuse_patches(patch_tokens, morph_tokens, term_logits, coords)
        if fused_tokens.numel() == 0:
            empty = torch.zeros(self.region_slots, self.region_dim, device=fused_tokens.device)
            zero_edges = torch.zeros(
                self.region_slots, 0, dtype=torch.long, device=fused_tokens.device
            )
            zero_scores = torch.zeros(self.region_slots, 0, device=fused_tokens.device)
            zero_support = torch.zeros(
                self.region_slots, 0, dtype=torch.long, device=fused_tokens.device
            )
            zero_weights = torch.zeros(self.region_slots, 0, device=fused_tokens.device)
            zero_proto = torch.zeros(self.region_slots, self.region_dim, device=fused_tokens.device)
            zero_loss = torch.zeros(1, device=fused_tokens.device)
            return SpatialCompositionOutput(
                patch_to_region_prob=torch.zeros(0, self.region_slots, device=fused_tokens.device),
                region_tokens=empty,
                region_centroids=torch.zeros(self.region_slots, 2, device=fused_tokens.device),
                region_morph_mix=torch.zeros(
                    self.region_slots, len(self.morphology_labels), device=fused_tokens.device
                ),
                region_term_logits=torch.zeros(
                    self.region_slots, term_logits.shape[-1], device=fused_tokens.device
                ),
                region_axis_logits=torch.zeros(
                    self.region_slots, axis_projection.shape[-1], device=fused_tokens.device
                ),
                region_saliency=torch.zeros(self.region_slots, device=fused_tokens.device),
                region_edges=zero_edges,
                region_edge_scores=zero_scores,
                support_patch_indices=zero_support,
                support_patch_weights=zero_weights,
                region_prototypes=zero_proto,
                prototype_contrast_loss=zero_loss,
                axis_consistency_loss=zero_loss,
                morph_consistency_loss=zero_loss,
                composer_loss_dict={
                    "prototype_contrast": 0.0,
                    "term_consistency": 0.0,
                    "morph_consistency": 0.0,
                },
                evidence=[],
            )
        proto = self.region_queries
        logits = fused_tokens @ proto.t()
        patch_to_region_prob = F.softmax(logits / math.sqrt(self.region_dim), dim=-1)
        weights = patch_to_region_prob
        mass = torch.clamp(weights.sum(dim=0, keepdim=True), min=1e-06)
        mass_t = mass.transpose(0, 1)
        region_tokens = weights.t() @ fused_tokens
        region_tokens = region_tokens / mass_t
        region_tokens = self.region_norm(region_tokens)
        region_tokens = region_tokens + self.region_mlp(region_tokens)
        if coords is None:
            normalized_coords = torch.zeros(
                patch_tokens.shape[0], 2, device=patch_tokens.device, dtype=patch_tokens.dtype
            )
        else:
            normalized_coords = _normalize_spatial_coords(coords).to(dtype=patch_tokens.dtype)
        region_centroids = weights.t() @ normalized_coords
        region_centroids = region_centroids / mass_t
        morph_emb = self.morphology_adapter(morph_tokens)
        region_morph_features = weights.t() @ morph_emb
        region_morph_features = region_morph_features / mass_t
        region_morph_mix = torch.softmax(self.morph_head(region_morph_features), dim=-1)
        patch_morph_logits = self.morph_head(morph_emb)
        patch_morph_probs = torch.softmax(patch_morph_logits, dim=-1)
        region_term_logits = weights.t() @ term_logits
        region_term_logits = region_term_logits / mass_t
        axis_projection = axis_projection.to(region_term_logits.dtype)
        region_axis_logits = region_term_logits @ axis_projection
        patch_saliency = term_logits.norm(dim=-1, keepdim=True)
        region_saliency = (weights * patch_saliency).sum(dim=0) / mass.squeeze(0)
        (edges, edge_scores) = self._build_region_graph(region_tokens, region_centroids)
        (support_idx, support_weights) = self._topk_support(patch_to_region_prob)
        region_prototypes = self._build_region_prototypes(
            region_tokens, fused_tokens, support_idx, support_weights
        )
        proto_contrast = self._region_prototype_contrast_loss(
            region_prototypes, fused_tokens, support_idx
        )
        term_consistency = self._axis_consistency_loss(
            region_axis_logits, term_logits, support_idx, support_weights, axis_projection
        )
        region_patch_morph = weights.t() @ patch_morph_probs
        region_patch_morph = region_patch_morph / mass_t
        eps = 1e-06
        region_morph_safe = torch.clamp(region_morph_mix, min=eps)
        region_patch_safe = torch.clamp(region_patch_morph, min=eps)
        log_region = torch.log(region_morph_safe)
        log_patch = torch.log(region_patch_safe)
        kl_forward = F.kl_div(log_region, region_patch_safe, reduction="batchmean")
        kl_backward = F.kl_div(log_patch, region_morph_safe, reduction="batchmean")
        morph_consistency = 0.5 * (kl_forward + kl_backward)
        evidence = self._region_payload(
            region_term_logits.detach(),
            region_axis_logits.detach(),
            region_morph_mix.detach(),
            region_saliency.detach(),
            support_idx.detach(),
            support_weights.detach(),
        )
        composer_loss_dict = {
            "prototype_contrast": float(proto_contrast.detach().item()),
            "axis_consistency": float(term_consistency.detach().item()),
            "morph_consistency": float(morph_consistency.detach().item()),
        }
        return SpatialCompositionOutput(
            patch_to_region_prob=patch_to_region_prob,
            region_tokens=region_tokens,
            region_centroids=region_centroids,
            region_morph_mix=region_morph_mix,
            region_term_logits=region_term_logits,
            region_axis_logits=region_axis_logits,
            region_saliency=region_saliency,
            region_edges=edges,
            region_edge_scores=edge_scores,
            support_patch_indices=support_idx,
            support_patch_weights=support_weights,
            region_prototypes=region_prototypes,
            prototype_contrast_loss=proto_contrast,
            axis_consistency_loss=term_consistency,
            morph_consistency_loss=morph_consistency,
            composer_loss_dict=composer_loss_dict,
            evidence=evidence,
        )

    def describe(self) -> Dict[str, Any]:
        return {
            "region_slots": self.region_slots,
            "region_dim": self.region_dim,
            "morphology_labels": self.morphology_labels,
            "evidence_top_terms": self.evidence_top_terms,
            "evidence_top_morph": self.evidence_top_morph,
            "edge_top_k": self.edge_top_k,
        }


class MechanismStack(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        term_count: int,
        depth: int,
        heads: int = 8,
        attention_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        depth = max(1, int(depth))
        self.blocks = nn.ModuleList(
            [
                MechanismBlock(hidden_dim, term_count, heads=heads, attention_dim=attention_dim)
                for _ in range(depth)
            ]
        )
        self.base_term_tokens = nn.Parameter(torch.randn(term_count, hidden_dim) * 0.02)

    def forward(
        self, patch_tokens: torch.Tensor, cancer_embed: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        tokens = patch_tokens
        batch = tokens.shape[0]
        base_terms = self.base_term_tokens.unsqueeze(0).expand(batch, -1, -1)
        base_terms = base_terms.to(device=tokens.device, dtype=tokens.dtype)
        term_tokens = base_terms
        cancer_state: Optional[torch.Tensor] = None
        if cancer_embed is not None:
            cancer_state = cancer_embed
            if cancer_state.dim() == 1:
                cancer_state = cancer_state.unsqueeze(0)
            if cancer_state.dim() == 2:
                cancer_state = cancer_state.unsqueeze(1)
            if cancer_state.dim() == 3 and cancer_state.shape[1] != 1:
                cancer_state = cancer_state.mean(dim=1, keepdim=True)
            cancer_state = cancer_state.to(device=tokens.device, dtype=tokens.dtype)
        last_term_basis: Optional[torch.Tensor] = None
        for block in self.blocks:
            (tokens, term_tokens, cancer_state, term_basis) = block(
                tokens, term_tokens, cancer_state
            )
            last_term_basis = term_basis
        if last_term_basis is None:
            raise RuntimeError("MechanismStack produced no term basis")
        output: Dict[str, torch.Tensor] = {"patch_features": tokens, "term_basis": last_term_basis}
        if cancer_state is not None:
            output["cancer_token"] = cancer_state.squeeze(1)
        return output

    def describe_bidirectional_attention(self) -> str:
        if not self.blocks:
            return "unavailable"
        return self.blocks[-1].term_patch.describe_bidirectional_attention()


class SelectiveStateSpace2D(nn.Module):
    def __init__(self, dim: int, state_dim: int = 64) -> None:
        super().__init__()
        self.pre_norm = nn.LayerNorm(dim)
        self.state_proj = nn.Linear(dim, state_dim)
        self.decay_proj = nn.Linear(dim, state_dim)
        self.gate_proj = nn.Linear(dim, dim)
        self.logit_decay = nn.Parameter(torch.zeros(state_dim))
        self.mix_proj = nn.Linear(state_dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def _scan_axis(
        self, candidate: torch.Tensor, decay: torch.Tensor, axis: int, reverse: bool
    ) -> torch.Tensor:
        length = candidate.shape[axis]
        order = range(length - 1, -1, -1) if reverse else range(length)
        state_shape = list(candidate.shape)
        del state_shape[axis]
        state = candidate.new_zeros(state_shape)
        outputs: List[torch.Tensor] = [state] * length
        for idx in order:
            cand_i = candidate.select(axis, idx)
            decay_i = decay.select(axis, idx)
            state = decay_i * state + (1.0 - decay_i) * cand_i
            outputs[idx] = state
        return torch.stack(outputs, dim=axis)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = self.pre_norm(x)
        candidate = torch.tanh(self.state_proj(normed))
        decay = torch.sigmoid(self.decay_proj(normed) + self.logit_decay)
        directional = torch.stack(
            [
                self._scan_axis(candidate, decay, axis=1, reverse=False),
                self._scan_axis(candidate, decay, axis=1, reverse=True),
                self._scan_axis(candidate, decay, axis=2, reverse=False),
                self._scan_axis(candidate, decay, axis=2, reverse=True),
            ],
            dim=0,
        ).mean(dim=0)
        gate = torch.sigmoid(self.gate_proj(normed))
        mixed = self.mix_proj(directional) * gate
        return self.out_proj(mixed)


class TwoDMambaLayer(nn.Module):
    def __init__(self, hidden_dim: int, state_dim: int = 64, drop: float = 0.1) -> None:
        super().__init__()
        self.pre_norm = nn.LayerNorm(hidden_dim)
        self.depthwise = nn.Conv2d(
            hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim
        )
        self.ssm2d = SelectiveStateSpace2D(hidden_dim, state_dim=state_dim)
        self.post_norm = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        residual = grid
        x = self.pre_norm(grid)
        x = x.permute(0, 3, 1, 2)
        x = self.depthwise(x)
        x = x.permute(0, 2, 3, 1)
        x = self.ssm2d(x)
        grid = residual + x
        grid = grid + self.mlp(self.post_norm(grid))
        return grid


class TwoDMambaAdapter(nn.Module):
    def __init__(
        self, hidden_dim: int, layers: int = 2, state_dim: int = 64, max_grid_tokens: int = 4096
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [TwoDMambaLayer(hidden_dim, state_dim=state_dim) for _ in range(layers)]
        )
        self.coord_embed = nn.Sequential(
            nn.Linear(2, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.attention = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 128), nn.Tanh(), nn.Linear(128, 1)
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.max_grid_tokens = max(1, max_grid_tokens)

    def _coords_to_grid(
        self, tokens: torch.Tensor, coords: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        (batch, length, dim) = tokens.shape
        if length == 0:
            raise ValueError("2D SSM received an empty patch sequence")
        if coords is None:
            side = max(1, int(math.ceil(length**0.5)))
            grid = tokens.new_zeros(batch, side, side, dim)
            mask = tokens.new_zeros(batch, side, side)
            idx = torch.arange(length, device=tokens.device)
            gy = torch.div(idx, side, rounding_mode="floor")
            gx = idx.remainder(side)
            flat = grid.view(batch, side * side, dim)
            flat[:, :length] = tokens
            mask.view(batch, -1)[:, :length] = 1.0
            grid_idx = torch.stack([gy, gx], dim=-1).unsqueeze(0).expand(batch, -1, -1)
            return (grid, mask, grid_idx.contiguous())
        if coords.dim() == 2:
            coords = coords.unsqueeze(0)
        if coords.shape[:2] != tokens.shape[:2] or coords.shape[-1] < 2:
            raise ValueError(
                f"Coordinate shape {tuple(coords.shape)} does not match tokens {tuple(tokens.shape)}"
            )
        coords = torch.nan_to_num(coords[..., :2].float(), nan=0.0, posinf=0.0, neginf=0.0)
        grid_indices: List[torch.Tensor] = []
        max_height = 1
        max_width = 1
        for b in range(batch):
            xy = coords[b] - coords[b].amin(dim=0, keepdim=True)
            step_x = _estimate_axis_step(xy[:, 0])
            step_y = _estimate_axis_step(xy[:, 1])
            gx = torch.round(xy[:, 0] / step_x).long()
            gy = torch.round(xy[:, 1] / step_y).long()
            height = int(gy.max().item()) + 1
            width = int(gx.max().item()) + 1
            area = height * width
            if area > self.max_grid_tokens:
                shrink = math.sqrt(area / self.max_grid_tokens)
                gx = torch.round(gx.float() / shrink).long()
                gy = torch.round(gy.float() / shrink).long()
                height = int(gy.max().item()) + 1
                width = int(gx.max().item()) + 1
            while height * width > self.max_grid_tokens:
                gx = torch.div(gx, 2, rounding_mode="floor")
                gy = torch.div(gy, 2, rounding_mode="floor")
                height = int(gy.max().item()) + 1
                width = int(gx.max().item()) + 1
            idx = torch.stack([gy, gx], dim=-1)
            grid_indices.append(idx)
            max_height = max(max_height, height)
            max_width = max(max_width, width)
        grid = tokens.new_zeros(batch, max_height, max_width, dim)
        mask = tokens.new_zeros(batch, max_height, max_width)
        position = self.coord_embed(_normalize_spatial_coords(coords).to(dtype=tokens.dtype))
        enriched = tokens + position
        for b, idx in enumerate(grid_indices):
            linear = idx[:, 0] * max_width + idx[:, 1]
            flat = grid[b].view(-1, dim)
            counts = tokens.new_zeros(max_height * max_width, 1)
            flat.index_add_(0, linear, enriched[b])
            counts.index_add_(0, linear, tokens.new_ones(length, 1))
            flat.div_(counts.clamp_min(1.0))
            mask[b].view(-1).copy_((counts.squeeze(-1) > 0).to(mask.dtype))
        return (grid, mask, torch.stack(grid_indices, dim=0))

    def _gather_patch_states(self, grid: torch.Tensor, grid_idx: torch.Tensor) -> torch.Tensor:
        patches = []
        for b in range(grid.shape[0]):
            idx = grid_idx[b]
            y = idx[:, 0].clamp(min=0, max=grid.shape[1] - 1)
            x = idx[:, 1].clamp(min=0, max=grid.shape[2] - 1)
            patches.append(grid[b, y, x, :])
        return torch.stack(patches, dim=0)

    def forward(
        self,
        tokens: torch.Tensor,
        coords: Optional[torch.Tensor] = None,
        return_states: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        (grid, mask, grid_idx) = self._coords_to_grid(tokens, coords)
        for layer in self.layers:
            grid = layer(grid)
            grid = grid * mask.unsqueeze(-1)
        flat = self.norm(grid.view(grid.shape[0], -1, grid.shape[-1]))
        mask_flat = mask.view(mask.shape[0], -1)
        attn = self.attention(flat).squeeze(-1)
        attn = attn.masked_fill(mask_flat == 0, -1000000000.0)
        attn = F.softmax(attn, dim=-1)
        pooled = torch.bmm(attn.unsqueeze(1), flat).squeeze(1)
        if return_states:
            patch_states = self._gather_patch_states(grid, grid_idx)
            return (pooled, patch_states)
        return pooled


class VendorTwoDMambaBulkAdapter(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        layers: int = 4,
        state_dim: int = 64,
        patch_size: int = 256,
        max_width: int = 110000,
        max_height: int = 110000,
        dropout: float = 0.1,
        inner_layernorms: bool = False,
        scan_backend: str = "python",
    ) -> None:
        super().__init__()
        if VENDOR_MAMBA_MIL is None:
            raise RuntimeError("vendor/2DMamba is unavailable; cannot instantiate vendor encoder")
        scan_backend = str(scan_backend).lower()
        if scan_backend not in {"auto", "cuda", "python"}:
            raise ValueError(f"Unknown vendor 2DMamba scan backend: {scan_backend}")
        cuda_extension = VENDOR_2DMAMBA_ROOT / "models" / "pscan_cuda" / "pscan.so"
        cuda_available = bool(torch.cuda.is_available() and cuda_extension.is_file())
        if scan_backend == "cuda" and (not cuda_available):
            raise RuntimeError(
                (
                    "CUDA 2D scan was requested but pscan.so or a CUDA device is unavailable. "
                    "Build vendor/2DMamba/cuda_kernel first, or select --bulk-mamba-scan-backend "
                    "python."
                )
            )
        use_cuda_scan = scan_backend == "cuda" or (scan_backend == "auto" and cuda_available)
        if scan_backend == "auto" and (not use_cuda_scan):
            LOGGER.warning(
                "Fused CUDA 2D scan unavailable; falling back to the high-memory Python pscan backend"
            )
        args = SimpleNamespace(
            in_dim=hidden_dim,
            mambamil_dim=hidden_dim,
            drop_out=dropout,
            mambamil_layer=layers,
            mambamil_state_dim=state_dim,
            mambamil_inner_layernorms=inner_layernorms,
            pscan=True,
            cuda_pscan=use_cuda_scan,
            model_type="2DMambaMIL",
            mamba_2d_max_w=max_width,
            mamba_2d_max_h=max_height,
            mamba_2d_pad_token="zero",
            mamba_2d_patch_size=patch_size,
            patch_encoder_batch_size=1024,
            n_classes=hidden_dim,
            survival=False,
            pos_emb_type="linear",
            pos_emb_dropout=dropout,
        )
        if use_cuda_scan:
            with _temporary_import_root(VENDOR_2DMAMBA_ROOT, "models"):
                self.core = VENDOR_MAMBA_MIL.MambaMIL_2D(args)
        else:
            self.core = VENDOR_MAMBA_MIL.MambaMIL_2D(args)
        self.cuda_scan = bool(getattr(self.core.config, "use_cuda", False))
        if use_cuda_scan and (not self.cuda_scan):
            raise RuntimeError(
                "The fused 2D CUDA scan failed to load; refusing a silent Python fallback"
            )
        self.scan_backend = "cuda" if self.cuda_scan else "python"
        self.output_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim)
        )
        self.patch_size = patch_size
        self.max_width = max_width
        self.max_height = max_height
        self.patch_encoder_batch_size = int(getattr(args, "patch_encoder_batch_size", 1024))
        self.preferred_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self._autocast_enabled = torch.cuda.is_available() and self.preferred_dtype in {
            torch.float16,
            torch.bfloat16,
        }

    def _set_canvas(
        self, width: float, height: float
    ) -> Tuple[int, int, Optional[int], Optional[int]]:
        width_px = int(math.ceil(max(self.patch_size, min(width, self.max_width))))
        height_px = int(math.ceil(max(self.patch_size, min(height, self.max_height))))
        config = getattr(self.core.layers, "config", None)
        if config is None:
            return (width_px, height_px, None, None)
        prev = (
            int(getattr(config, "mamba_2d_max_w", width_px)),
            int(getattr(config, "mamba_2d_max_h", height_px)),
            getattr(config, "WW", None),
            getattr(config, "HH", None),
        )
        config.mamba_2d_max_w = width_px
        config.mamba_2d_max_h = height_px
        grid_w = int(width_px // self.patch_size) + 1
        grid_h = int(height_px // self.patch_size) + 1
        config.WW = grid_w
        config.HH = grid_h
        return prev

    def _restore_canvas(self, state: Tuple[int, int, Optional[int], Optional[int]]) -> None:
        (width, height, grid_w, grid_h) = state
        config = getattr(self.core.layers, "config", None)
        if config is None:
            return
        config.mamba_2d_max_w = width
        config.mamba_2d_max_h = height
        if grid_w is not None:
            config.WW = grid_w
        if grid_h is not None:
            config.HH = grid_h

    def _resolve_canvas(self, coords: torch.Tensor) -> Tuple[float, float]:
        if coords.numel() == 0:
            return (float(self.patch_size), float(self.patch_size))
        width = float(coords[:, 0].amax().item()) + self.patch_size
        height = float(coords[:, 1].amax().item()) + self.patch_size
        return (width, height)

    def _default_coords(self, length: int, device: torch.device) -> torch.Tensor:
        side = int(math.ceil(length**0.5))
        (grid_y, grid_x) = torch.meshgrid(
            torch.arange(side, device=device), torch.arange(side, device=device), indexing="ij"
        )
        coords = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=1)
        coords = coords[:length] * float(self.patch_size)
        return coords

    def _prepare_coords(
        self, coords: Optional[torch.Tensor], length: int, device: torch.device
    ) -> torch.Tensor:
        if coords is None:
            return self._default_coords(length, device)
        if coords.dim() == 3:
            coords = coords.squeeze(0)
        coords = coords.to(device=device, dtype=torch.float32)
        coords = torch.nan_to_num(coords, nan=0.0, posinf=0.0, neginf=0.0)
        if coords.shape[0] != length or coords.shape[1] < 2:
            LOGGER.warning(
                "Spatial sample coords mismatch (got %s), falling back to default grid",
                coords.shape,
            )
            return self._default_coords(length, device)
        coords = coords[:, :2] - coords[:, :2].amin(dim=0, keepdim=True)
        step_x = _estimate_axis_step(coords[:, 0])
        step_y = _estimate_axis_step(coords[:, 1])
        coords = torch.stack([coords[:, 0] / step_x, coords[:, 1] / step_y], dim=-1) * float(
            self.patch_size
        )
        return torch.clamp(coords, min=0.0)

    def _sanitize(self, tensor: torch.Tensor, clamp: float = 10000.0) -> torch.Tensor:
        tensor = torch.nan_to_num(tensor, nan=0.0, posinf=clamp, neginf=-clamp)
        return tensor.clamp_(-clamp, clamp)

    def _normalized_positional_coords(self, coords: torch.Tensor) -> torch.Tensor:
        scale = max(float(self.patch_size), 1.0)
        scaled = coords / scale
        return torch.nan_to_num(scaled, nan=0.0, posinf=10000.0, neginf=-10000.0)

    def _project_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.shape[1] <= self.patch_encoder_batch_size:
            return self.core._fc1(tokens)
        chunks = []
        for chunk in tokens.split(self.patch_encoder_batch_size, dim=1):
            chunks.append(self.core._fc1(chunk))
        return torch.cat(chunks, dim=1)

    def _gather_patch_states(self, grid: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        if grid.dim() == 3:
            config = getattr(self.core.layers, "config", None)
            grid_width = int(getattr(config, "WW", 0))
            if grid_width <= 0:
                raise ValueError("Missing CUDA 2D Mamba grid width")
            grid_y = torch.div(coords[:, 1], float(self.patch_size), rounding_mode="floor").long()
            grid_x = torch.div(coords[:, 0], float(self.patch_size), rounding_mode="floor").long()
            flat_indices = grid_y * grid_width + grid_x
            flat_indices = flat_indices.clamp(0, grid.shape[1] - 1)
            return grid.index_select(1, flat_indices)
        if grid.dim() != 4:
            raise ValueError(f"Unexpected vendor 2DMamba grid shape: {grid.shape}")
        grid_y = torch.div(coords[:, 1], float(self.patch_size), rounding_mode="floor").long()
        grid_x = torch.div(coords[:, 0], float(self.patch_size), rounding_mode="floor").long()
        grid_y = grid_y.clamp(0, grid.shape[1] - 1)
        grid_x = grid_x.clamp(0, grid.shape[2] - 1)
        patches = grid[0, grid_y, grid_x, :].unsqueeze(0)
        return patches

    def _encode_single(
        self, tokens: torch.Tensor, coords: torch.Tensor, return_states: bool = False
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        canvas_state = self._set_canvas(*self._resolve_canvas(coords))
        use_autocast = self._autocast_enabled and tokens.is_cuda
        target_dtype = self.preferred_dtype if use_autocast else tokens.dtype
        tokens = tokens.to(dtype=target_dtype)
        tokens = self._sanitize(tokens)
        try:
            with torch.amp.autocast("cuda", enabled=use_autocast, dtype=self.preferred_dtype):
                h = self._project_tokens(tokens)
            h = self._sanitize(h)
            if getattr(self.core, "pos_embs", None) is not None:
                pos_coords = self._normalized_positional_coords(coords)
                pos_dtype = self.core.pos_embs.weight.dtype
                with torch.amp.autocast("cuda", enabled=False):
                    pos = self.core.pos_embs(pos_coords.to(dtype=pos_dtype))
                    pos = self.core.pos_emb_dropout(pos.unsqueeze(0))
                pos = self._sanitize(pos)
                h = self._sanitize(h + pos.to(dtype=h.dtype))
            with torch.amp.autocast("cuda", enabled=False):
                mamba_tokens = h.to(dtype=torch.float32)
                mamba_coords = coords.to(dtype=torch.float32)
                h = self.core.layers(mamba_tokens, mamba_coords, None)
                h = self.core.norm(h)
                patch_states = None
                if return_states:
                    patch_states = self._sanitize(
                        self._gather_patch_states(h, coords).to(dtype=torch.float32)
                    )
                attn = self.core.attention(h)
                if attn.dim() == 3:
                    attn = attn.transpose(1, 2)
                else:
                    attn = attn.permute(0, 3, 1, 2)
                    attn = attn.reshape(attn.shape[0], 1, -1)
                    h = h.view(h.shape[0], -1, h.shape[-1])
                attn = self._sanitize(attn)
                attn = torch.softmax(attn, dim=-1)
                slide = torch.bmm(attn, h).squeeze(0)
                slide = self.output_proj(slide)
            slide = self._sanitize(slide)
            if use_autocast:
                slide = slide.to(torch.float32)
            if return_states:
                return (slide, patch_states)
            return slide
        finally:
            self._restore_canvas(canvas_state)

    def forward(
        self, tokens: torch.Tensor, coords: Optional[torch.Tensor], return_states: bool = False
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        if tokens.dim() != 3:
            raise ValueError("Expected tokens with shape (B, N, D)")
        slide_outputs = []
        patch_outputs: List[torch.Tensor] = [] if return_states else []
        for b in range(tokens.shape[0]):
            sample_tokens = tokens[b : b + 1]
            sample_coords = None if coords is None else coords[b : b + 1]
            coord_tensor = self._prepare_coords(
                sample_coords, sample_tokens.shape[1], sample_tokens.device
            )
            result = self._encode_single(sample_tokens, coord_tensor, return_states=return_states)
            if return_states:
                (slide, patch_states) = result
                slide_outputs.append(slide)
                patch_outputs.append(patch_states)
            else:
                slide_outputs.append(result)
        slides = torch.cat(slide_outputs, dim=0)
        if return_states:
            return (slides, torch.cat(patch_outputs, dim=0))
        return slides


class TwoDMambaInterface(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        backend: str = "vendor",
        layers: int = 2,
        state_dim: int = 64,
        vendor_options: Optional[Dict[str, Any]] = None,
        max_grid_tokens: int = 4096,
    ) -> None:
        super().__init__()
        vendor_options = vendor_options or {}
        backend = backend.lower()
        if backend not in {"vendor", "stub"}:
            raise ValueError(f"Unknown 2DMamba backend: {backend}")
        self.backend = backend
        self.modality_tokens = nn.Parameter(torch.randn(2, hidden_dim) * 0.02)
        self.input_norm = nn.LayerNorm(hidden_dim)
        if backend == "vendor" and VENDOR_MAMBA_MIL is not None:
            opts = {
                "layers": vendor_options.get("layers", 4),
                "state_dim": vendor_options.get("state_dim", 64),
                "patch_size": vendor_options.get("patch_size", 256),
                "max_width": vendor_options.get("max_width", 110000),
                "max_height": vendor_options.get("max_height", 110000),
                "dropout": vendor_options.get("dropout", 0.1),
                "inner_layernorms": vendor_options.get("inner_layernorms", False),
                "scan_backend": vendor_options.get("scan_backend", "python"),
            }
            self.encoder = VendorTwoDMambaBulkAdapter(hidden_dim, **opts)
        elif backend == "vendor":
            raise RuntimeError(
                (
                    "Requested vendor 2DMamba backend but import failed. Please ensure vendor "
                    "dependencies are available or explicitly set --bulk-mamba-backend stub if "
                    "you want the lightweight adapter."
                )
            )
        else:
            self.encoder = TwoDMambaAdapter(
                hidden_dim,
                layers=int(vendor_options.get("layers", layers)),
                state_dim=int(vendor_options.get("state_dim", state_dim)),
                max_grid_tokens=int(vendor_options.get("max_grid_tokens", max_grid_tokens)),
            )

    def forward(
        self,
        tokens: torch.Tensor,
        coords: Optional[torch.Tensor] = None,
        return_states: bool = False,
        modality: str = "bulk",
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        if modality not in {"st", "bulk"}:
            raise ValueError(f"Unknown spatial modality: {modality}")
        modality_index = 0 if modality == "st" else 1
        bias = self.modality_tokens[modality_index].to(device=tokens.device, dtype=tokens.dtype)
        tokens = self.input_norm(tokens + bias.view(1, 1, -1))
        if return_states:
            return self.encoder(tokens, coords, return_states=True)
        return self.encoder(tokens, coords)

    def describe(self) -> str:
        if isinstance(self.encoder, VendorTwoDMambaBulkAdapter):
            return f"SharedLocal2DMambaMIL(vendor-{self.encoder.scan_backend}, modality-token)"
        if isinstance(self.encoder, TwoDMambaAdapter):
            return "SharedLocalSelectiveSSM2D(lightweight, modality-token)"
        return "2DMamba(unknown)"

    @property
    def uses_power_of_two_padding(self) -> bool:
        return not (isinstance(self.encoder, VendorTwoDMambaBulkAdapter) and self.encoder.cuda_scan)


class BasePathwayModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        axis_projection: AxisProjection,
        term_ids: List[str],
        mechanism_context_dim: int = 64,
        shared_dim: Optional[int] = None,
        mechanism_heads: int = 8,
        mechanism_layers: int = 1,
        bulk_mamba_backend: str = "vendor",
        bulk_mamba_options: Optional[Dict[str, Any]] = None,
        term_table_path: Optional[Path] = None,
        axis_kb_path: Optional[Path] = None,
        axis_reliability_path: Optional[Path] = None,
        axis_direction_edges_path: Optional[Path] = None,
        spatial_composer_cfg: Optional[Dict[str, Any]] = None,
        cancer_type_vocab_size: int = 0,
    ) -> None:
        super().__init__()
        self.visual_encoder = LocalVisualEncoder(input_dim, hidden_dim)
        self.shared_dim = shared_dim or hidden_dim
        self.cancer_type_vocab_size = max(0, int(cancer_type_vocab_size))
        self.cancer_type_embeddings: Optional[nn.Embedding]
        if self.cancer_type_vocab_size > 0:
            self.cancer_type_embeddings = nn.Embedding(self.cancer_type_vocab_size, self.shared_dim)
            nn.init.normal_(self.cancer_type_embeddings.weight, std=0.02)
        else:
            self.cancer_type_embeddings = None
        self.patch_to_shared: Optional[nn.Module]
        if self.shared_dim != hidden_dim:
            self.patch_to_shared = nn.Linear(hidden_dim, self.shared_dim)
        else:
            self.patch_to_shared = None
        term_count = axis_projection.matrix.shape[0]
        stack_depth = max(1, min(int(mechanism_layers), 2))
        self.mech_stack = MechanismStack(
            self.shared_dim, term_count, depth=stack_depth, heads=mechanism_heads
        )
        self.term_decoder = NormalizedTermDecoder(term_count)
        self.axis_projection = axis_projection
        self.register_buffer("axis_projection_matrix", axis_projection.matrix)
        spatial_cfg = dict(spatial_composer_cfg or {})
        if "region_dim" not in spatial_cfg or not spatial_cfg.get("region_dim"):
            spatial_cfg["region_dim"] = self.shared_dim
        self.spatial_composer = SpatialMechanismComposer(
            patch_dim=self.shared_dim,
            morph_dim=input_dim,
            term_count=term_count,
            term_ids=term_ids,
            axis_ids=axis_projection.axis_ids,
            **spatial_cfg,
        )
        self.shared_spatial_encoder = TwoDMambaInterface(
            self.shared_dim, backend=bulk_mamba_backend, vendor_options=bulk_mamba_options
        )
        self.bulk_term_pool = TermWiseAttentionPool(term_count)

    @property
    def bulk_encoder(self) -> TwoDMambaInterface:
        return self.shared_spatial_encoder

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        mapped = OrderedDict()
        has_shared = any((key.startswith("shared_spatial_encoder.") for key in state_dict))
        for key, value in state_dict.items():
            if key.startswith(
                ("bulk_token_norm.", "bulk_token_scale", "bulk_token_bias", "bulk_head.")
            ):
                continue
            if key.startswith("bulk_encoder.") and (not has_shared):
                key = "shared_spatial_encoder." + key[len("bulk_encoder.") :]
            mapped[key] = value
        try:
            return super().load_state_dict(mapped, strict=strict, assign=assign)
        except TypeError:
            return super().load_state_dict(mapped, strict=strict)

    def _resolve_cancer_embedding(
        self, cancer_type_id: Optional[torch.Tensor | int]
    ) -> Optional[torch.Tensor]:
        if self.cancer_type_embeddings is None or cancer_type_id is None:
            return None
        device = self.axis_projection_matrix.device
        if isinstance(cancer_type_id, torch.Tensor):
            idx = cancer_type_id.to(device=device, dtype=torch.long).view(-1)
            if idx.numel() == 0:
                return None
            idx = idx[0]
        else:
            idx = torch.tensor(int(cancer_type_id), device=device, dtype=torch.long)
        idx = idx.clamp(0, self.cancer_type_embeddings.num_embeddings - 1)
        embed = self.cancer_type_embeddings(idx)
        if embed.dim() == 1:
            embed = embed.unsqueeze(0)
        return embed

    def _shared_patch_mechanism_mapping(
        self,
        patches: torch.Tensor,
        coords: Optional[torch.Tensor] = None,
        cancer_type_id: Optional[torch.Tensor | int] = None,
        modality: str = "st",
    ) -> Dict[str, torch.Tensor]:
        device = self.axis_projection_matrix.device
        patches = patches.to(device)
        coords = None if coords is None else coords.to(device)
        if not torch.isfinite(patches).all():
            raise RuntimeError("patch input contains NaN/Inf")
        enc = self.visual_encoder(patches)
        cancer_embed = self._resolve_cancer_embedding(cancer_type_id)
        local_tokens = enc["local_tokens"].unsqueeze(0)
        if self.patch_to_shared is None:
            shared_tokens = local_tokens
        else:
            shared_tokens = self.patch_to_shared(local_tokens)
        morph_tokens = enc["morphology_tokens"]
        batch_coords = None if coords is None else coords.unsqueeze(0)
        (spatial_repr, spatial_tokens) = self.shared_spatial_encoder(
            shared_tokens, batch_coords, return_states=True, modality=modality
        )
        spatial_tokens = torch.nan_to_num(
            spatial_tokens, nan=0.0, posinf=10000.0, neginf=-10000.0
        ).clamp_(-10000.0, 10000.0)
        mech_state = self.mech_stack(spatial_tokens, cancer_embed=cancer_embed)
        patch_features = mech_state["patch_features"].squeeze(0)
        term_basis = mech_state["term_basis"].squeeze(0)
        cancer_token = mech_state.get("cancer_token")
        if cancer_token is not None and cancer_token.dim() >= 2:
            cancer_token = cancer_token.squeeze(0)
        patch_term_logits = self.term_decoder(patch_features, term_basis).squeeze(0)
        patch_term_logits = torch.nan_to_num(
            patch_term_logits, nan=0.0, posinf=10000.0, neginf=-10000.0
        ).clamp_(-10000.0, 10000.0)
        patch_axis_logits = patch_term_logits @ self.axis_projection_matrix
        patch_axis_logits = torch.nan_to_num(
            patch_axis_logits, nan=0.0, posinf=10000.0, neginf=-10000.0
        ).clamp_(-10000.0, 10000.0)
        return {
            "enc": enc,
            "local_tokens": enc["local_tokens"],
            "shared_tokens": shared_tokens.squeeze(0),
            "spatial_tokens": spatial_tokens.squeeze(0),
            "spatial_repr": spatial_repr,
            "morph_tokens": morph_tokens,
            "patch_features": patch_features,
            "term_basis": term_basis,
            "patch_term_logits": patch_term_logits,
            "patch_axis_logits": patch_axis_logits,
            "coords": coords,
            "cancer_token": cancer_token,
        }

    def forward_st_sample(
        self,
        patches: torch.Tensor,
        coords: torch.Tensor,
        cancer_type_id: Optional[torch.Tensor | int] = None,
    ) -> LocalForwardOutput:
        device = self.axis_projection_matrix.device
        coords = coords.to(device)
        shared = self._shared_patch_mechanism_mapping(
            patches, coords, cancer_type_id=cancer_type_id, modality="st"
        )
        morph_tokens = shared["morph_tokens"]
        patch_features = shared["patch_features"]
        pre_term_logits = shared["patch_term_logits"]
        if not torch.isfinite(pre_term_logits).all():
            raise RuntimeError("pre_term_logits contain NaN/Inf")
        fused = patch_features
        term_logits = pre_term_logits
        axis_logits = term_logits @ self.axis_projection_matrix
        axis_logits = torch.nan_to_num(
            axis_logits, nan=0.0, posinf=10000.0, neginf=-10000.0
        ).clamp_(-10000.0, 10000.0)
        hotspot_score = torch.norm(term_logits, dim=-1)
        mechanism_saliency = torch.norm(axis_logits, dim=-1)
        patch_output = PatchMechanismOutput(
            patch_features=fused.detach(),
            term_logits=term_logits.detach(),
            axis_logits=axis_logits.detach(),
            hotspot_score=hotspot_score.detach(),
            mechanism_saliency=mechanism_saliency.detach(),
            coords=coords.detach(),
        )
        spatial_output = self.spatial_composer(
            fused, morph_tokens, term_logits, coords, self.axis_projection_matrix
        )
        return LocalForwardOutput(
            term_logits=term_logits,
            axis_logits=axis_logits,
            pre_term_logits=pre_term_logits,
            spatial_output=spatial_output,
            patch_output=patch_output,
        )

    def forward_bulk_sample(
        self,
        patches: torch.Tensor,
        coords: Optional[torch.Tensor] = None,
        cancer_type_id: Optional[torch.Tensor | int] = None,
        return_context_patches: bool = False,
    ) -> Dict[str, torch.Tensor]:
        device = self.axis_projection_matrix.device
        coords = None if coords is None else coords.to(device)
        shared = self._shared_patch_mechanism_mapping(
            patches, coords, cancer_type_id=cancer_type_id, modality="bulk"
        )
        patch_features = shared["patch_features"]
        patch_term_logits = shared["patch_term_logits"]
        patch_axis_logits = shared["patch_axis_logits"]
        term_basis = shared["term_basis"]
        (term_profile, term_attention) = self.bulk_term_pool(patch_term_logits)
        term_profile = torch.nan_to_num(
            term_profile, nan=0.0, posinf=10000.0, neginf=-10000.0
        ).clamp_(-10000.0, 10000.0)
        slide_repr = torch.nan_to_num(
            shared["spatial_repr"], nan=0.0, posinf=10000.0, neginf=-10000.0
        ).clamp_(-10000.0, 10000.0)
        contextual_tokens = shared["spatial_tokens"].unsqueeze(0)
        pseudo_spatial_output = self.spatial_composer(
            patch_features,
            shared["morph_tokens"],
            patch_term_logits,
            coords,
            self.axis_projection_matrix,
        )
        axis_profile = term_profile @ self.axis_projection_matrix
        axis_profile = torch.nan_to_num(
            axis_profile, nan=0.0, posinf=10000.0, neginf=-10000.0
        ).clamp_(-10000.0, 10000.0)
        patch_output = PatchMechanismOutput(
            patch_features=patch_features.detach(),
            term_logits=patch_term_logits.detach(),
            axis_logits=patch_axis_logits.detach(),
            hotspot_score=torch.norm(patch_term_logits, dim=-1).detach(),
            mechanism_saliency=torch.norm(patch_axis_logits, dim=-1).detach(),
            coords=None if coords is None else coords.detach(),
        )
        result: Dict[str, torch.Tensor] = {
            "term_profile": term_profile,
            "axis_profile": axis_profile,
            "slide_repr": slide_repr,
            "patch_term_logits": patch_term_logits,
            "patch_axis_logits": patch_axis_logits,
            "term_attention": term_attention,
            "patch_output": patch_output,
            "pseudo_spatial_output": pseudo_spatial_output,
        }
        if return_context_patches and contextual_tokens is not None:
            contextual_tokens = contextual_tokens.squeeze(0)
            contextual_term_logits = self.term_decoder(contextual_tokens, term_basis).squeeze(0)
            contextual_term_logits = torch.nan_to_num(
                contextual_term_logits, nan=0.0, posinf=10000.0, neginf=-10000.0
            ).clamp_(-10000.0, 10000.0)
            contextual_axis_logits = contextual_term_logits @ self.axis_projection_matrix
            contextual_axis_logits = torch.nan_to_num(
                contextual_axis_logits, nan=0.0, posinf=10000.0, neginf=-10000.0
            ).clamp_(-10000.0, 10000.0)
            result["contextual_patch_term_logits"] = contextual_term_logits.detach()
            result["contextual_patch_axis_logits"] = contextual_axis_logits.detach()
        return result


__all__ = [
    "LocalVisualEncoder",
    "CancerTermInteraction",
    "TermPatchInteraction",
    "TermWiseAttentionPool",
    "NormalizedTermDecoder",
    "MechanismBlock",
    "SpatialMechanismComposer",
    "SpatialCompositionOutput",
    "PatchMechanismOutput",
    "TwoDMambaInterface",
    "BasePathwayModel",
]
