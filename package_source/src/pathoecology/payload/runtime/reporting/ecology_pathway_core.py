from __future__ import annotations

from typing import Any, Literal

import torch
from torch import nn

from reporting.differentiable_ecology_game import (
    DifferentiableEcologicalFixedPointGame,
    DirectedRoleCoupling,
    UtilityDecomposition,
)
from reporting.ecology_cross_attention import RoleConditionedEcologyCrossAttention
from reporting.ecology_motif_encoder import StructuredEcologyMotifEncoder
from reporting.relational_pathway_transformer import SignedRelationalPathwayTransformer
from reporting.role_pathway_encoder import RolePathwayEncoder


def _top_incoming_graph_diagnostics(
    attention: list[torch.Tensor],
    graph_inputs: dict[str, torch.Tensor],
    *,
    n_nodes: int,
    top_n: int = 5,
) -> dict[str, torch.Tensor]:
    roles = 3
    device = graph_inputs["edge_index"].device
    edge_ids = torch.full((roles, n_nodes, top_n), -1, dtype=torch.long, device=device)
    weights = torch.zeros((roles, n_nodes, top_n), dtype=torch.float32, device=device)
    if not attention or graph_inputs["edge_index"].shape[1] == 0:
        return {"edge_index": edge_ids, "contextual_attention": weights}
    contextual = attention[-1].mean(dim=-1)
    destination = graph_inputs["edge_index"][1]
    for role in range(roles):
        for node in range(n_nodes):
            incoming = torch.nonzero(destination == node, as_tuple=False).flatten()
            if incoming.numel() == 0:
                continue
            count = min(top_n, int(incoming.numel()))
            (values, order) = torch.topk(contextual[role, incoming], count)
            chosen = incoming[order]
            edge_ids[role, node, :count] = chosen
            weights[role, node, :count] = values
    safe = edge_ids.clamp_min(0)
    content = graph_inputs["edge_content"]
    reliability = graph_inputs["edge_reliability"]
    valid = edge_ids >= 0
    return {
        "edge_index": edge_ids,
        "contextual_attention": weights,
        "edge_reliability": torch.where(valid, reliability[safe], torch.zeros_like(weights)),
        "sign_balance": torch.where(valid, content[safe, 3], torch.zeros_like(weights)),
        "conflict_strength": torch.where(valid, content[safe, 4], torch.zeros_like(weights)),
        "relation_index": torch.where(
            valid, graph_inputs["relation_index"][safe], torch.full_like(edge_ids, -1)
        ),
        "src_node_index": torch.where(
            valid, graph_inputs["edge_index"][0, safe], torch.full_like(edge_ids, -1)
        ),
        "dst_node_index": torch.where(
            valid, graph_inputs["edge_index"][1, safe], torch.full_like(edge_ids, -1)
        ),
    }


class EcologyPathwayCore(nn.Module):
    def __init__(
        self,
        *,
        n_terms: int,
        n_axes: int,
        n_categories: int,
        n_modes: int,
        d_model: int = 64,
        n_heads: int = 4,
    ) -> None:
        super().__init__()
        if int(n_terms) != 728:
            raise ValueError("Canonical core requires K=728")
        if d_model != 64 or n_heads != 4:
            raise ValueError("Frozen core requires d_model=64 and n_heads=4")
        self.d_model = int(d_model)
        self.shared_axis_embedding = nn.Embedding(int(n_axes) + 1, 8)
        self.pathway_encoder = RolePathwayEncoder(
            n_terms=n_terms,
            n_categories=n_categories,
            n_modes=n_modes,
            axis_embedding=self.shared_axis_embedding,
            d_model=d_model,
        )
        self.motif_encoder = StructuredEcologyMotifEncoder(
            axis_embedding=self.shared_axis_embedding, d_model=d_model
        )
        self.ecology_cross_attention = RoleConditionedEcologyCrossAttention(
            d_model=d_model, n_heads=n_heads
        )
        self.graph_transformer = SignedRelationalPathwayTransformer(
            d_model=d_model, n_heads=n_heads, n_relations=4, n_layers=2
        )
        self.utility = UtilityDecomposition(d_model=d_model)
        self.role_coupling = DirectedRoleCoupling(d_model=d_model)
        self.game = DifferentiableEcologicalFixedPointGame()

    def forward(
        self,
        pathway_inputs: dict[str, torch.Tensor],
        motif_inputs: dict[str, torch.Tensor],
        graph_inputs: dict[str, torch.Tensor],
        *,
        use_ecology: bool = True,
        use_confidence_gate: bool = True,
        use_graph: bool = True,
        unsigned_graph: bool = False,
        use_game: bool = True,
        initialization: Literal["base", "uniform", "random"] = "base",
        random_simplex: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        if pathway_inputs["evidence_values"].shape[0] != 728:
            raise ValueError("Canonical forward requires all 728 pathway nodes")
        pathway = self.pathway_encoder(pathway_inputs)
        motif = self.motif_encoder(motif_inputs)
        ecology = self.ecology_cross_attention(
            pathway["state"].unsqueeze(0),
            pathway["axis_embedding"],
            pathway["pathway_reliability"].unsqueeze(0),
            motif["tokens"].unsqueeze(0),
            motif["axis_embedding"].unsqueeze(0),
            motif["motif_reliability"].unsqueeze(0),
            motif["mask"].unsqueeze(0),
            enabled=use_ecology,
            use_gate=use_confidence_gate,
        )
        post_ecology = ecology["state"][0]
        graph = self.graph_transformer(
            post_ecology.permute(1, 0, 2), graph_inputs, enabled=use_graph, unsigned=unsigned_graph
        )
        post_graph = graph["state"].permute(1, 0, 2)
        utility = self.utility(
            evidence_values=pathway_inputs["evidence_values"],
            evidence_mask=pathway_inputs["evidence_mask"],
            q_baseline=pathway_inputs["q_baseline"],
            biological_prior_state=pathway["biological_prior_state"],
            role_conditioned_prior_state=pathway["role_conditioned_prior_state"],
            pathway_reliability=pathway["pathway_reliability"],
            pre_ecology_state=pathway["state"],
            post_ecology_state=post_ecology,
            post_graph_state=post_graph,
        )
        coupling = self.role_coupling(
            post_graph, pathway["identity_state"], pathway["pathway_reliability"]
        )
        game = self.game(
            utility["U_base"],
            coupling["coupling"],
            interaction_enabled=use_game,
            initialization=initialization,
            random_simplex=random_simplex,
        )
        graph_delta_norm = utility["graph_delta"].norm(dim=-1)
        edge_diagnostics = {
            "edge_index": graph_inputs["edge_index"],
            "relation_index": graph_inputs["relation_index"],
            "edge_reliability": graph_inputs["edge_reliability"],
            "sign_mass": graph_inputs["sign_mass"],
            "edge_content": graph_inputs["edge_content"],
        }
        top_incoming = _top_incoming_graph_diagnostics(
            graph["attention"], graph_inputs, n_nodes=post_graph.shape[0]
        )
        return {
            "G": pathway_inputs["G"],
            "A": pathway_inputs["A"],
            "Q": pathway_inputs["Q"],
            "E": pathway_inputs["E"],
            "q_baseline": pathway_inputs["q_baseline"],
            "role_observed": pathway_inputs["role_observed"],
            "evidence_values": pathway_inputs["evidence_values"],
            "evidence_mask": pathway_inputs["evidence_mask"],
            "pathway_reliability": pathway["pathway_reliability"],
            "pathway_reliability_mask": pathway["pathway_reliability_mask"],
            "reportability_mask": pathway_inputs["reportability_mask"],
            "pre_ecology_state": pathway["state"],
            "post_ecology_state": post_ecology,
            "post_graph_state": post_graph,
            "identity_state": pathway["identity_state"],
            "motif_tokens": motif["tokens"],
            "motif_mask": motif["mask"],
            "motif_attention": ecology["attention"],
            "attention_entropy": ecology["attention_entropy"][0],
            "context_reliability": ecology["context_reliability"][0],
            "ecology_gate": ecology["ecology_gate"][0],
            "ecology_delta": utility["ecology_delta"],
            "graph_attention": graph["attention"],
            "graph_delta": utility["graph_delta"],
            "graph_delta_norm": graph_delta_norm,
            "graph_edge_diagnostics": edge_diagnostics,
            "top_incoming_graph_diagnostics": top_incoming,
            "U_evidence": utility["U_evidence"],
            "U_prior": utility["U_prior"],
            "U_ecology": utility["U_ecology"],
            "U_graph": utility["U_graph"],
            "U_base": utility["U_base"],
            "U_interaction": game["U_interaction"],
            "U_total": game["U_total"],
            "coupling": coupling["coupling"],
            "game_reliability": coupling["game_reliability"],
            "equilibrium_probabilities": game["equilibrium_probabilities"],
            "iterations": game["iterations"],
            "final_delta": game["final_delta"],
            "best_response_residual": game["best_response_residual"],
            "converged": game["converged"],
        }

    def architecture_summary(self) -> dict[str, int]:
        first_five = (
            self.shared_axis_embedding,
            self.pathway_encoder,
            self.motif_encoder,
            self.ecology_cross_attention,
            self.graph_transformer,
        )
        first_five_ids = {
            id(parameter): parameter
            for module in first_five
            for parameter in module.parameters()
            if parameter.requires_grad
        }
        inference_ids = {
            id(parameter): parameter for parameter in self.parameters() if parameter.requires_grad
        }
        first_five_count = sum((parameter.numel() for parameter in first_five_ids.values()))
        total = sum((parameter.numel() for parameter in inference_ids.values()))
        return {
            "d_model": 64,
            "motif_token_dimension": 64,
            "pathway_node_dimension": 64,
            "axis_embedding_dimension": 8,
            "pathway_count": 728,
            "role_count": 3,
            "graph_layers": 2,
            "attention_heads": 4,
            "first_five_trainable_parameters": first_five_count,
            "utility_game_trainable_parameters": total - first_five_count,
            "inference_core_trainable_parameters": total,
        }
