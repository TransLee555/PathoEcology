from __future__ import annotations

from typing import Any, Literal

import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from reporting.ecology_pathway_core import EcologyPathwayCore
from reporting.role_pathway_encoder import PLAYER_ROLES

MASK_RATE = 0.15
PATHWAY_BATCH_FRACTION = 0.5


def _ensure_nonempty(mask: torch.Tensor) -> torch.Tensor:
    if mask.numel() and (not bool(mask.any())):
        mask = mask.clone()
        mask.reshape(-1)[0] = True
    return mask


def _clone_tensor_dict(inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        key: value.clone() if torch.is_tensor(value) else value for (key, value) in inputs.items()
    }


def _refresh_evidence_values(inputs: dict[str, torch.Tensor]) -> None:
    roles = len(PLAYER_ROLES)
    inputs["evidence_values"] = torch.stack(
        [
            inputs["G"][:, None].expand(-1, roles),
            inputs["A"],
            inputs["Q"],
            inputs["E"][:, None].expand(-1, roles),
        ],
        dim=-1,
    )


def pathway_mask_corruption(
    inputs: dict[str, torch.Tensor], pathway_mask: torch.Tensor
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    pathway_mask = pathway_mask.to(device=inputs["G"].device, dtype=torch.bool)
    if pathway_mask.shape != inputs["G"].shape:
        raise ValueError("pathway_mask must have shape [K]")
    g_observed = inputs["evidence_mask"][..., 0].to(torch.bool).any(dim=-1)
    a_observed = inputs["evidence_mask"][..., 1].to(torch.bool)
    targets = {
        "G": inputs["G"].clone(),
        "A": inputs["A"].clone(),
        "G_mask": pathway_mask & g_observed,
        "A_mask": pathway_mask[:, None].expand_as(inputs["A"]) & a_observed,
    }
    masked = _clone_tensor_dict(inputs)
    masked["G"][pathway_mask] = 0.0
    masked["A"][pathway_mask] = 0.0
    masked["Q"][pathway_mask] = 0.0
    masked["E"][pathway_mask] = 0.0
    masked["evidence_mask"][pathway_mask] = 0.0
    masked["pathway_reliability"][pathway_mask, :, -1] = 0.0
    masked["pathway_reliability_mask"][pathway_mask, :, -1] = 0.0
    _refresh_evidence_values(masked)
    masked["evidence_values"] = masked["evidence_values"] * masked["evidence_mask"]
    return (masked, targets)


def role_mask_corruption(
    inputs: dict[str, torch.Tensor], role_mask: torch.Tensor
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    role_mask = role_mask.to(device=inputs["A"].device, dtype=torch.bool)
    if role_mask.shape != inputs["A"].shape:
        raise ValueError("role_mask must have shape [K,3]")
    affected_pathway = role_mask.any(dim=-1)
    targets = {
        "G": inputs["G"].clone(),
        "A": inputs["A"].clone(),
        "G_mask": torch.zeros_like(inputs["G"], dtype=torch.bool),
        "A_mask": role_mask.clone(),
    }
    masked = _clone_tensor_dict(inputs)
    masked["A"][role_mask] = 0.0
    masked["Q"][affected_pathway] = 0.0
    masked["E"][affected_pathway] = 0.0
    masked["evidence_mask"][..., 1][role_mask] = 0.0
    masked["evidence_mask"][affected_pathway, :, 2] = 0.0
    masked["evidence_mask"][affected_pathway, :, 3] = 0.0
    masked["pathway_reliability"][affected_pathway, :, -1] = 0.0
    masked["pathway_reliability_mask"][affected_pathway, :, -1] = 0.0
    _refresh_evidence_values(masked)
    masked["evidence_values"] = masked["evidence_values"] * masked["evidence_mask"]
    return (masked, targets)


def sample_pathway_mask(
    k_count: int,
    *,
    rate: float = MASK_RATE,
    device: torch.device | str | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    return _ensure_nonempty(torch.rand(k_count, device=device, generator=generator) < float(rate))


def sample_role_mask(
    k_count: int,
    *,
    rate: float = MASK_RATE,
    device: torch.device | str | None = None,
    generator: torch.Generator | None = None,
    eligible_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    sampled = torch.rand(k_count, len(PLAYER_ROLES), device=device, generator=generator) < float(
        rate
    )
    if eligible_mask is None:
        return _ensure_nonempty(sampled)
    eligible = eligible_mask.to(device=sampled.device, dtype=torch.bool)
    if eligible.shape != sampled.shape:
        raise ValueError("eligible_mask must have shape [K,3]")
    sampled = sampled & eligible
    if bool(eligible.any()) and (not bool(sampled.any())):
        sampled = sampled.clone()
        first = torch.nonzero(eligible.reshape(-1), as_tuple=False)[0, 0]
        sampled.reshape(-1)[first] = True
    return sampled


def _masked_smooth_l1(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    per_value = F.smooth_l1_loss(prediction, target, reduction="none")
    weight = mask.to(per_value.dtype)
    return (per_value * weight).sum() / weight.sum().clamp_min(1.0)


def equilibrium_reconstruction_loss(
    equilibrium: torch.Tensor, true_A: torch.Tensor, role_mask: torch.Tensor
) -> torch.Tensor:
    terms: list[torch.Tensor] = []
    for role in range(len(PLAYER_ROLES)):
        selected = role_mask[:, role]
        if int(selected.sum()) < 2:
            continue
        target = torch.softmax(true_A[selected, role], dim=0)
        predicted = equilibrium[role, selected]
        predicted = predicted / predicted.sum().clamp_min(1e-12)
        terms.append(F.kl_div(torch.log(predicted.clamp_min(1e-12)), target, reduction="sum"))
    if terms:
        return torch.stack(terms).mean()
    return equilibrium.sum() * 0.0


class MaskedEcologyConditionedMechanismModeling(nn.Module):
    def __init__(self, core: EcologyPathwayCore) -> None:
        super().__init__()
        self.core = core
        self.global_decoder = nn.Linear(core.d_model, 1)
        self.role_decoder = nn.Linear(core.d_model, 1)

    def forward(
        self,
        pathway_inputs: dict[str, torch.Tensor],
        motif_inputs: dict[str, torch.Tensor],
        graph_inputs: dict[str, torch.Tensor],
        *,
        mode: Literal["pathway", "role"] | None = None,
        mask_rate: float = MASK_RATE,
        generator: torch.Generator | None = None,
    ) -> dict[str, Any]:
        if mode is None:
            choose = torch.rand((), device=pathway_inputs["G"].device, generator=generator)
            mode = "pathway" if bool(choose < PATHWAY_BATCH_FRACTION) else "role"
        if mode == "pathway":
            selected = sample_pathway_mask(
                pathway_inputs["G"].shape[0],
                rate=mask_rate,
                device=pathway_inputs["G"].device,
                generator=generator,
            )
            (masked, targets) = pathway_mask_corruption(pathway_inputs, selected)
            role_mask = torch.zeros_like(pathway_inputs["A"], dtype=torch.bool)
        elif mode == "role":
            eligible_role_mask = pathway_inputs["evidence_mask"][..., 1] > 0
            role_mask = sample_role_mask(
                pathway_inputs["G"].shape[0],
                rate=mask_rate,
                device=pathway_inputs["G"].device,
                generator=generator,
                eligible_mask=eligible_role_mask,
            )
            (masked, targets) = role_mask_corruption(pathway_inputs, role_mask)
            selected = role_mask.any(dim=-1)
        else:
            raise ValueError("mode must be 'pathway' or 'role'")
        output = self.core(masked, motif_inputs, graph_inputs)
        state = output["post_graph_state"]
        G_hat = self.global_decoder(state.mean(dim=1)).squeeze(-1)
        A_hat = self.role_decoder(state).squeeze(-1)
        value_loss = _masked_smooth_l1(G_hat, targets["G"], targets["G_mask"]) + _masked_smooth_l1(
            A_hat, targets["A"], targets["A_mask"]
        )
        equilibrium_loss = (
            equilibrium_reconstruction_loss(
                output["equilibrium_probabilities"], targets["A"], role_mask
            )
            if mode == "role"
            else output["equilibrium_probabilities"].sum() * 0.0
        )
        total = value_loss + equilibrium_loss
        return {
            "loss": total,
            "L_value": value_loss,
            "L_eq": equilibrium_loss,
            "G_hat": G_hat,
            "A_hat": A_hat,
            "masked_inputs": masked,
            "targets": targets,
            "mask_mode": mode,
            "pathway_mask": selected,
            "role_mask": role_mask,
            "core_output": output,
        }

    def parameter_summary(self) -> dict[str, int]:
        ssl_heads = sum(
            (
                parameter.numel()
                for module in (self.global_decoder, self.role_decoder)
                for parameter in module.parameters()
                if parameter.requires_grad
            )
        )
        return {
            "inference_core_trainable_parameters": self.core.architecture_summary()[
                "inference_core_trainable_parameters"
            ],
            "ssl_prediction_head_parameters": ssl_heads,
            "training_candidate_parameters": sum(
                (parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
            ),
        }


def validate_patient_grouped_split(
    frame: pd.DataFrame, *, patient_column: str = "patient_id", split_column: str = "split"
) -> None:
    if patient_column not in frame or split_column not in frame:
        raise ValueError("SSL split audit requires patient_id and split columns")
    counts = frame.groupby(patient_column, dropna=False)[split_column].nunique()
    if bool((counts > 1).any()):
        raise ValueError("Patient leakage: one patient appears in multiple SSL splits")
