from __future__ import annotations

from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F

from reporting.role_pathway_encoder import PLAYER_ROLES


class UtilityDecomposition(nn.Module):
    def __init__(self, d_model: int = 64) -> None:
        super().__init__()
        self.evidence_weight_raw = nn.Parameter(torch.zeros(4))
        self.prior_projection = nn.Linear(d_model, 1, bias=False)
        self.ecology_projection = nn.Linear(d_model, 1, bias=False)
        self.graph_projection = nn.Linear(d_model, 1, bias=False)

    def forward(
        self,
        *,
        evidence_values: torch.Tensor,
        evidence_mask: torch.Tensor,
        q_baseline: torch.Tensor,
        biological_prior_state: torch.Tensor,
        role_conditioned_prior_state: torch.Tensor,
        pathway_reliability: torch.Tensor,
        pre_ecology_state: torch.Tensor,
        post_ecology_state: torch.Tensor,
        post_graph_state: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if q_baseline.shape != (len(PLAYER_ROLES),):
            raise ValueError("q_baseline must have shape [3]")
        q_baseline = q_baseline.to(device=evidence_values.device, dtype=evidence_values.dtype)
        calibrated = evidence_values.clone()
        calibrated[..., 2] = calibrated[..., 2] - q_baseline.view(1, -1)
        evidence_linear = (
            calibrated * evidence_mask * F.softplus(self.evidence_weight_raw).view(1, 1, -1)
        ).sum(dim=-1)
        evidence = torch.tanh(evidence_linear)
        prior_reliability = pathway_reliability[..., 0].clamp(0.0, 1.0)
        prior_content = biological_prior_state.unsqueeze(1) + role_conditioned_prior_state
        prior = prior_reliability * torch.tanh(self.prior_projection(prior_content).squeeze(-1))
        ecology_delta = post_ecology_state - pre_ecology_state
        ecology = torch.tanh(self.ecology_projection(ecology_delta).squeeze(-1))
        graph_delta = post_graph_state - post_ecology_state
        graph = torch.tanh(self.graph_projection(graph_delta).squeeze(-1))
        base = evidence + prior + ecology + graph
        return {
            "U_evidence": evidence,
            "U_prior": prior,
            "U_ecology": ecology,
            "U_graph": graph,
            "U_base": base,
            "ecology_delta": ecology_delta,
            "graph_delta": graph_delta,
        }


class DirectedRoleCoupling(nn.Module):
    def __init__(self, d_model: int = 64, pair_dim: int = 8, hidden_dim: int = 32) -> None:
        super().__init__()
        self.role_pair_embedding = nn.Embedding(len(PLAYER_ROLES) ** 2, pair_dim)
        self.pair_head = nn.Sequential(
            nn.Linear(4 * d_model + pair_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1, bias=False),
        )

    def forward(
        self,
        contextual_state: torch.Tensor,
        identity_state: torch.Tensor,
        pathway_reliability: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if contextual_state.ndim != 3:
            raise ValueError("contextual_state must have shape [K,3,D]")
        (k_count, role_count, _) = contextual_state.shape
        if role_count != len(PLAYER_ROLES):
            raise ValueError("The ecological game requires exactly three roles")
        identity_removed = contextual_state - identity_state.unsqueeze(1)
        reliability = pathway_reliability.clamp(0.0, 1.0).mean(dim=-1)
        coupling = contextual_state.new_zeros((k_count, role_count, role_count))
        game_reliability = contextual_state.new_zeros((k_count, role_count, role_count))
        for focal in range(role_count):
            for opponent in range(role_count):
                if focal == opponent:
                    continue
                focal_state = identity_removed[:, focal]
                opponent_state = identity_removed[:, opponent]
                pair_index = focal * role_count + opponent
                pair = self.role_pair_embedding.weight[pair_index].unsqueeze(0).expand(k_count, -1)
                features = torch.cat(
                    [
                        focal_state,
                        opponent_state,
                        focal_state * opponent_state,
                        (focal_state - opponent_state).abs(),
                        pair,
                    ],
                    dim=-1,
                )
                trust = torch.sqrt(reliability[:, focal] * reliability[:, opponent])
                coupling[:, focal, opponent] = (
                    torch.tanh(self.pair_head(features).squeeze(-1)) * trust
                )
                game_reliability[:, focal, opponent] = trust
        return {
            "coupling": coupling,
            "game_reliability": game_reliability,
            "identity_removed_state": identity_removed,
        }


class DifferentiableEcologicalFixedPointGame(nn.Module):
    def __init__(self, *, tolerance: float = 1e-06) -> None:
        super().__init__()
        self.temperature = 1.0
        self.damping = 0.5
        self.max_iter = 64
        self.tolerance = float(tolerance)

    @staticmethod
    def interaction_utility(
        strategies: torch.Tensor, coupling: torch.Tensor, *, enabled: bool = True
    ) -> torch.Tensor:
        if not enabled:
            return torch.zeros_like(strategies)
        k_count = strategies.shape[-1]
        eta = torch.tanh(torch.log(k_count * strategies + 1e-12))
        return 0.5 * torch.einsum("kro,ok->rk", coupling, eta)

    def _initial_strategy(
        self,
        base_role_first: torch.Tensor,
        initialization: Literal["base", "uniform", "random"],
        random_simplex: torch.Tensor | None,
    ) -> torch.Tensor:
        if initialization == "base":
            return torch.softmax(base_role_first, dim=-1)
        if initialization == "uniform":
            return torch.full_like(base_role_first, 1.0 / base_role_first.shape[-1])
        if initialization == "random":
            if random_simplex is None:
                raise ValueError("random initialization requires random_simplex")
            if random_simplex.shape != base_role_first.shape:
                raise ValueError("random_simplex must have shape [3,K]")
            positive = random_simplex.clamp_min(0.0)
            return positive / positive.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        raise ValueError(f"Unknown initialization: {initialization}")

    def forward(
        self,
        base_utility: torch.Tensor,
        coupling: torch.Tensor,
        *,
        interaction_enabled: bool = True,
        initialization: Literal["base", "uniform", "random"] = "base",
        random_simplex: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if base_utility.ndim != 2 or base_utility.shape[1] != len(PLAYER_ROLES):
            raise ValueError("base_utility must have shape [K,3]")
        if coupling.shape != (base_utility.shape[0], len(PLAYER_ROLES), len(PLAYER_ROLES)):
            raise ValueError("coupling must have shape [K,3,3]")
        base_role_first = base_utility.transpose(0, 1)
        strategies = self._initial_strategy(base_role_first, initialization, random_simplex)
        delta = torch.zeros((), device=strategies.device, dtype=strategies.dtype)
        for _ in range(self.max_iter):
            interaction = self.interaction_utility(
                strategies, coupling, enabled=interaction_enabled
            )
            total = base_role_first + interaction
            centered = total - total.mean(dim=-1, keepdim=True)
            best_response = torch.softmax(centered / self.temperature, dim=-1)
            updated = (1.0 - self.damping) * strategies + self.damping * best_response
            delta = (updated - strategies).abs().amax()
            strategies = updated
        final_interaction = self.interaction_utility(
            strategies, coupling, enabled=interaction_enabled
        )
        final_total = base_role_first + final_interaction
        final_centered = final_total - final_total.mean(dim=-1, keepdim=True)
        final_best_response = torch.softmax(final_centered / self.temperature, dim=-1)
        residual = (strategies - final_best_response).abs().amax()
        return {
            "equilibrium_probabilities": strategies,
            "U_interaction": final_interaction.transpose(0, 1),
            "U_total": final_total.transpose(0, 1),
            "iterations": torch.tensor(self.max_iter, device=strategies.device),
            "final_delta": delta,
            "best_response_residual": residual,
            "converged": delta <= self.tolerance,
        }
