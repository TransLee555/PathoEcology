from __future__ import annotations

import logging
import math
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .model import AxisProjection
from .network_components import (
    LocalForwardOutput,
    LocalVisualEncoder,
    MechanismStack,
    NormalizedTermDecoder,
    PatchMechanismOutput,
    TermWiseAttentionPool,
    TwoDMambaInterface,
)

LOGGER = logging.getLogger(__name__)


def _coalesce_spatial_lattice(
    tokens: torch.Tensor,
    coords: torch.Tensor,
    patch_size: float,
    coordinate_scale: float | torch.Tensor = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if tokens.dim() != 2:
        raise ValueError(f"Expected tokens with shape (N, D), got {tuple(tokens.shape)}")
    if coords.dim() != 2 or coords.shape[1] < 2:
        raise ValueError(f"Expected coords with shape (N, >=2), got {tuple(coords.shape)}")
    if coords.shape[0] != tokens.shape[0]:
        raise ValueError(
            f"Token/coordinate count mismatch: {tokens.shape[0]} tokens vs {coords.shape[0]} coords"
        )
    if patch_size <= 0:
        raise ValueError(f"Mamba patch_size must be positive, got {patch_size}")
    xy = coords[:, :2].to(device=tokens.device, dtype=torch.float32)
    if not torch.isfinite(xy).all():
        raise ValueError("Spatial coordinates contain NaN/Inf")
    if tokens.shape[0] == 0:
        empty_cells = torch.empty((0, 2), dtype=torch.long, device=tokens.device)
        empty_inverse = torch.empty((0,), dtype=torch.long, device=tokens.device)
        return (tokens, xy, empty_cells, empty_inverse)
    xy = xy - xy.amin(dim=0, keepdim=True)
    scale = torch.as_tensor(coordinate_scale, dtype=xy.dtype, device=xy.device)
    if scale.numel() != 1 or not torch.isfinite(scale).all() or scale.item() <= 0:
        raise ValueError(
            f"coordinate_scale must be a finite positive scalar, got {coordinate_scale}"
        )
    xy = xy * scale
    cell_indices = torch.floor(xy / float(patch_size)).to(dtype=torch.long)
    (unique_cells, original_to_cell) = torch.unique(
        cell_indices, dim=0, sorted=True, return_inverse=True
    )
    cell_count = unique_cells.shape[0]
    token_sums = tokens.new_zeros((cell_count, tokens.shape[1])).index_add(
        0, original_to_cell, tokens
    )
    counts = tokens.new_zeros((cell_count, 1)).index_add(
        0, original_to_cell, tokens.new_ones((tokens.shape[0], 1))
    )
    cell_tokens = token_sums / counts.clamp_min(1.0)
    cell_coords = unique_cells.to(dtype=torch.float32) * float(patch_size)
    return (cell_tokens, cell_coords, unique_cells, original_to_cell)


def _estimate_coordinate_scale(
    coords: torch.Tensor,
    target_neighbor_distance: float,
    max_queries: int = 128,
    neighbor_quantile: float = 0.2,
) -> torch.Tensor:
    if coords.dim() != 2 or coords.shape[1] < 2:
        raise ValueError(f"Expected coords with shape (N, >=2), got {tuple(coords.shape)}")
    if coords.shape[0] < 2:
        return torch.ones((), dtype=torch.float32, device=coords.device)
    xy = coords[:, :2].to(dtype=torch.float32)
    if not torch.isfinite(xy).all():
        raise ValueError("Spatial coordinates contain NaN/Inf")
    query_count = min(max(1, int(max_queries)), xy.shape[0])
    query_indices = (
        torch.linspace(0, xy.shape[0] - 1, steps=query_count, device=xy.device)
        .round()
        .to(dtype=torch.long)
    )
    query_indices = torch.unique(query_indices, sorted=True)
    with torch.no_grad():
        distances = torch.cdist(xy.index_select(0, query_indices), xy)
        row_indices = torch.arange(query_indices.shape[0], device=xy.device)
        distances[row_indices, query_indices] = torch.inf
        nearest = distances.amin(dim=1)
        nearest = nearest[torch.isfinite(nearest) & (nearest > 1e-06)]
        if nearest.numel() == 0:
            return torch.ones((), dtype=torch.float32, device=xy.device)
        spacing = torch.quantile(nearest, float(neighbor_quantile)).clamp_min(1e-06)
        return torch.as_tensor(target_neighbor_distance, device=xy.device) / spacing


def _fit_coordinate_scale_to_canvas(
    coords: torch.Tensor,
    coordinate_scale: float | torch.Tensor,
    patch_size: float,
    max_width: float,
    max_height: float,
    max_grid_cells: int,
    power_of_two_padding: bool = True,
) -> torch.Tensor:
    xy = coords[:, :2].to(dtype=torch.float32)
    scale = torch.as_tensor(coordinate_scale, dtype=xy.dtype, device=xy.device).reshape(())
    if xy.shape[0] == 0:
        return scale
    spans = xy.amax(dim=0) - xy.amin(dim=0)
    usable_width = max(float(max_width) - float(patch_size), float(patch_size))
    usable_height = max(float(max_height) - float(patch_size), float(patch_size))
    axis_limits = torch.stack(
        [
            torch.as_tensor(usable_width, device=xy.device) / spans[0].clamp_min(1e-06),
            torch.as_tensor(usable_height, device=xy.device) / spans[1].clamp_min(1e-06),
        ]
    )
    fitted = torch.minimum(scale, axis_limits.amin())
    if max_grid_cells > 0:
        a = spans[0] / float(patch_size)
        b = spans[1] / float(patch_size)
        budget = torch.as_tensor(float(max_grid_cells), device=xy.device)
        ab = a * b
        linear = a + b
        quadratic_limit = (
            -linear + torch.sqrt(linear.square() + 4.0 * ab * (budget - 1.0).clamp_min(0.0))
        ) / (2.0 * ab).clamp_min(1e-06)
        linear_limit = (budget - 1.0).clamp_min(0.0) / linear.clamp_min(1e-06)
        grid_limit = torch.where(ab > 1e-06, quadratic_limit, linear_limit)
        fitted = torch.minimum(fitted, grid_limit * 0.99)
        if not power_of_two_padding:
            return fitted.clamp_min(1e-06)
        for _ in range(16):
            grid_shape = torch.floor(spans * fitted / float(patch_size)) + 1.0
            padded_shape = torch.pow(
                torch.as_tensor(2.0, device=xy.device),
                torch.ceil(torch.log2(grid_shape.clamp_min(1.0))),
            )
            padded_cells = padded_shape.prod()
            shrink = torch.sqrt(budget / padded_cells.clamp_min(1.0)) * 0.99
            one = torch.ones((), dtype=fitted.dtype, device=xy.device)
            fitted = fitted * torch.where(padded_cells <= budget, one, torch.minimum(one, shrink))
    return fitted.clamp_min(1e-06)


class JointPathwayModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        axis_projection: AxisProjection,
        term_ids: Sequence[str],
        mechanism_context_dim: int = 64,
        shared_dim: Optional[int] = None,
        mechanism_heads: int = 8,
        mechanism_layers: int = 1,
        bulk_mamba_backend: str = "vendor",
        bulk_mamba_options: Optional[Dict[str, Any]] = None,
        cancer_type_vocab_size: int = 0,
    ) -> None:
        super().__init__()
        self.visual_encoder = LocalVisualEncoder(input_dim, hidden_dim)
        self.shared_dim = shared_dim or hidden_dim
        self.cancer_type_vocab_size = max(0, int(cancer_type_vocab_size))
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
        mamba_options = dict(bulk_mamba_options or {})
        self.mamba_patch_size = float(mamba_options.get("patch_size", 256))
        self.st_neighbor_distance = float(
            mamba_options.get("st_neighbor_distance", self.mamba_patch_size * 2.0)
        )
        self.mamba_max_width = float(mamba_options.get("max_width", 110000))
        self.mamba_max_height = float(mamba_options.get("max_height", 110000))
        self.st_mamba_max_grid_cells = int(mamba_options["st_max_grid_cells"])
        self.bulk_mamba_max_grid_cells = int(mamba_options["bulk_max_grid_cells"])
        self._logged_spatial_modalities: set[str] = set()
        self.shared_spatial_encoder = TwoDMambaInterface(
            self.shared_dim, backend=bulk_mamba_backend, vendor_options=mamba_options
        )
        self.context_input_norm = nn.LayerNorm(self.shared_dim)
        self.context_post_norm = nn.LayerNorm(self.shared_dim)
        self.context_fusion_norm = nn.LayerNorm(self.shared_dim)
        self.context_adapter = nn.Sequential(
            nn.LayerNorm(self.shared_dim),
            nn.Linear(self.shared_dim, self.shared_dim),
            nn.GELU(),
            nn.Linear(self.shared_dim, self.shared_dim),
        )
        self.context_gate = nn.Parameter(torch.tensor(math.log(0.1 / 0.9)))
        self.bulk_term_pool = TermWiseAttentionPool(term_count)

    @property
    def bulk_encoder(self) -> TwoDMambaInterface:
        return self.shared_spatial_encoder

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        migrated = {}
        has_shared = any((key.startswith("shared_spatial_encoder.") for key in state_dict))
        obsolete = (
            "term_pool_proj.",
            "term_aware_attn.",
            "pool_gate",
            "sample_proj.",
            "modality_embeddings.",
        )
        for key, value in state_dict.items():
            if key.startswith(obsolete):
                continue
            if key.startswith("bulk_encoder.") and (not has_shared):
                key = "shared_spatial_encoder." + key[len("bulk_encoder.") :]
            migrated[key] = value
        try:
            return super().load_state_dict(migrated, strict=strict, assign=assign)
        except TypeError:
            return super().load_state_dict(migrated, strict=strict)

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
        return embed.unsqueeze(0) if embed.dim() == 1 else embed

    def _compute_contextual_mechanism(
        self,
        patches: torch.Tensor,
        coords: Optional[torch.Tensor],
        modality: str,
        cancer_type_id: Optional[torch.Tensor | int] = None,
    ) -> Dict[str, torch.Tensor]:
        device = self.axis_projection_matrix.device
        patches = patches.to(device)
        coord_tensor = None if coords is None else coords.to(device)
        enc = self.visual_encoder(patches)
        local_tokens = enc["local_tokens"]
        shared_tokens = (
            local_tokens if self.patch_to_shared is None else self.patch_to_shared(local_tokens)
        )
        (slide_repr, contextual_tokens, spatial_distribution) = self._contextualize_tokens(
            shared_tokens, coord_tensor, modality=modality
        )
        contextual_tokens = self.context_post_norm(contextual_tokens)
        contextual_tokens = torch.nan_to_num(
            contextual_tokens, nan=0.0, posinf=10000.0, neginf=-10000.0
        ).clamp_(-10000.0, 10000.0)
        cancer_embed = self._resolve_cancer_embedding(cancer_type_id)
        resid_tokens = self.context_adapter(contextual_tokens)
        gate = torch.sigmoid(self.context_gate)
        fused = shared_tokens + gate * resid_tokens
        fused = self.context_fusion_norm(fused)
        fused = torch.nan_to_num(fused, nan=0.0, posinf=10000.0, neginf=-10000.0).clamp_(
            -10000.0, 10000.0
        )
        mech_input = fused.unsqueeze(0)
        mech = self.mech_stack(mech_input, cancer_embed=cancer_embed)
        patch_features = mech["patch_features"].squeeze(0)
        term_basis = mech["term_basis"].squeeze(0)
        cancer_token = mech.get("cancer_token")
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
            "coords": coord_tensor,
            "patch_features": patch_features,
            "term_basis": term_basis,
            "patch_term_logits": patch_term_logits,
            "patch_axis_logits": patch_axis_logits,
            "slide_repr": slide_repr,
            "spatial_distribution": spatial_distribution,
            "cancer_token": cancer_token,
        }

    def _contextualize_tokens(
        self, patch_features: torch.Tensor, coords: Optional[torch.Tensor], modality: str
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tokens = self.context_input_norm(patch_features)
        if modality not in {"st", "bulk"}:
            raise ValueError(f"Unknown spatial modality: {modality!r}")
        (prepared_tokens, compact_coords, _, inverse) = self._prepare_mamba_inputs(
            tokens, coords, modality=modality
        )
        batch_tokens = prepared_tokens.unsqueeze(0)
        batch_coords = None if compact_coords is None else compact_coords.unsqueeze(0)
        (slide_repr, contextual_tokens) = self.shared_spatial_encoder(
            batch_tokens, batch_coords, return_states=True, modality=modality
        )
        compact_distribution = contextual_tokens.squeeze(0)
        expanded_tokens = compact_distribution
        if inverse is not None:
            expanded_tokens = compact_distribution.index_select(0, inverse)
        return (slide_repr.squeeze(0), expanded_tokens, compact_distribution)

    def _pool_terms(
        self, term_logits: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        (term_profile, term_attention) = self.bulk_term_pool(term_logits)
        if term_attention.numel() == 0:
            patch_attention = term_logits.new_zeros(term_logits.shape[0])
        else:
            patch_attention = term_attention.amax(dim=0)
        return (term_profile, term_attention, patch_attention)

    def forward_st_sample(
        self,
        patches: torch.Tensor,
        coords: torch.Tensor,
        cancer_type_id: Optional[torch.Tensor | int] = None,
    ) -> LocalForwardOutput:
        context = self._compute_contextual_mechanism(
            patches, coords, modality="st", cancer_type_id=cancer_type_id
        )
        term_logits = context["patch_term_logits"]
        axis_logits = context["patch_axis_logits"]
        (pooled_terms, term_attention, attn_scores) = self._pool_terms(term_logits)
        sample_repr = context["slide_repr"].unsqueeze(0)
        hotspot = torch.norm(term_logits, dim=-1)
        saliency = torch.norm(axis_logits, dim=-1)
        patch_output = PatchMechanismOutput(
            patch_features=context["patch_features"].detach(),
            term_logits=term_logits.detach(),
            axis_logits=axis_logits.detach(),
            hotspot_score=hotspot.detach(),
            mechanism_saliency=saliency.detach(),
            coords=context["coords"].detach() if context["coords"] is not None else None,
        )
        out = LocalForwardOutput(
            term_logits=term_logits,
            axis_logits=axis_logits,
            pre_term_logits=term_logits,
            spatial_output=None,
            patch_output=patch_output,
        )
        out.slide_repr = context["slide_repr"].detach()
        out.sample_repr = sample_repr.detach()
        out.attention_scores = attn_scores.detach()
        out.term_attention = term_attention.detach()
        out.spatial_distribution = context["spatial_distribution"]
        out.sample_term_profile = pooled_terms
        return out

    def _prepare_mamba_inputs(
        self, tokens: torch.Tensor, coords: Optional[torch.Tensor], modality: str
    ) -> Tuple[
        torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]
    ]:
        count = tokens.shape[0]
        if coords is None or count == 0:
            return (tokens, coords, None, None)
        if modality == "st":
            coordinate_scale = _estimate_coordinate_scale(
                coords, target_neighbor_distance=self.st_neighbor_distance
            )
        elif modality == "bulk":
            coordinate_scale = 1.0
        else:
            raise ValueError(f"Unknown spatial modality: {modality!r}")
        max_grid_cells = (
            self.st_mamba_max_grid_cells if modality == "st" else self.bulk_mamba_max_grid_cells
        )
        coordinate_scale = _fit_coordinate_scale_to_canvas(
            coords,
            coordinate_scale,
            patch_size=self.mamba_patch_size,
            max_width=self.mamba_max_width,
            max_height=self.mamba_max_height,
            max_grid_cells=max_grid_cells,
            power_of_two_padding=self.shared_spatial_encoder.uses_power_of_two_padding,
        )
        prepared = _coalesce_spatial_lattice(
            tokens, coords, self.mamba_patch_size, coordinate_scale=coordinate_scale
        )
        if modality not in self._logged_spatial_modalities:
            (cell_tokens, _, cell_indices, _) = prepared
            grid_shape = cell_indices.amax(dim=0) + 1
            padded_shape = torch.pow(
                torch.as_tensor(2.0, device=grid_shape.device),
                torch.ceil(torch.log2(grid_shape.to(dtype=torch.float32).clamp_min(1.0))),
            ).to(dtype=torch.long)
            scan_shape = (
                padded_shape
                if self.shared_spatial_encoder.uses_power_of_two_padding
                else grid_shape
            )
            LOGGER.info(
                (
                    "Spatial lattice modality=%s spots=%d cells=%d collision=%.4f scale=%.4f "
                    "grid=%dx%d scan=%dx%d scan_cells=%d budget=%d"
                ),
                modality,
                count,
                cell_tokens.shape[0],
                1.0 - cell_tokens.shape[0] / max(count, 1),
                float(coordinate_scale.item()),
                int(grid_shape[0].item()),
                int(grid_shape[1].item()),
                int(scan_shape[0].item()),
                int(scan_shape[1].item()),
                int(scan_shape.prod().item()),
                max_grid_cells,
            )
            self._logged_spatial_modalities.add(modality)
        return prepared

    def forward_bulk_sample(
        self,
        patches: torch.Tensor,
        coords: Optional[torch.Tensor] = None,
        cancer_type_id: Optional[torch.Tensor | int] = None,
        return_context_patches: bool = False,
    ) -> Dict[str, torch.Tensor]:
        context = self._compute_contextual_mechanism(
            patches, coords, modality="bulk", cancer_type_id=cancer_type_id
        )
        term_logits = context["patch_term_logits"]
        axis_logits = context["patch_axis_logits"]
        (pooled_terms, term_attention, attn_scores) = self._pool_terms(term_logits)
        sample_repr = context["slide_repr"].unsqueeze(0)
        axis_profile = pooled_terms @ self.axis_projection_matrix
        result: Dict[str, torch.Tensor] = {
            "term_profile": pooled_terms,
            "axis_profile": axis_profile,
            "slide_repr": context["slide_repr"],
            "sample_repr": sample_repr,
            "patch_term_logits": term_logits,
            "patch_axis_logits": axis_logits,
            "attention_scores": attn_scores,
            "term_attention": term_attention,
            "spatial_distribution": context["spatial_distribution"],
        }
        if return_context_patches:
            result["contextual_patch_term_logits"] = term_logits.detach()
            result["contextual_patch_axis_logits"] = axis_logits.detach()
            result["contextual_patch_tokens"] = context["patch_features"].detach()
        return result


__all__ = ["JointPathwayModel"]
