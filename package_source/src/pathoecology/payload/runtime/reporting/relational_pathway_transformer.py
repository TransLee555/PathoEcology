from __future__ import annotations

import math
from typing import Any

import pandas as pd
import torch
from torch import nn

RELATION_TYPES = (
    "directed_signaling",
    "transcriptional_regulation",
    "ligand_receptor",
    "ligand_target",
)
SIGN_VOCAB = ("unknown", "activation", "inhibition", "mixed")
SIGN_TO_INDEX = {value: idx for (idx, value) in enumerate(SIGN_VOCAB)}
EDGE_CONTENT_FEATURES = (
    "curated_evidence_strength",
    "support_evidence_strength",
    "predictive_evidence_strength",
    "sign_balance",
    "conflict_strength",
    "unknown_sign_fraction",
    "log1p_supporting_gene_edges",
    "log1p_independent_sources",
)


def build_relation_vocabulary(graph: pd.DataFrame) -> dict[str, int]:
    observed = set(graph["relation_type"].astype(str).unique())
    unknown = observed.difference(RELATION_TYPES)
    if unknown:
        raise ValueError(f"Non-canonical relation types in graph: {sorted(unknown)}")
    return {relation: index for (index, relation) in enumerate(RELATION_TYPES)}


def tensorize_sample_graph(
    graph: pd.DataFrame,
    pathway_ids: list[str],
    relation_to_index: dict[str, int],
    *,
    device: torch.device | str | None = None,
) -> dict[str, torch.Tensor]:
    local_index = {str(term_id): idx for (idx, term_id) in enumerate(pathway_ids)}
    sub = graph[
        graph["src_term_id"].astype(str).isin(local_index)
        & graph["dst_term_id"].astype(str).isin(local_index)
        & graph["src_term_id"].astype(str).ne(graph["dst_term_id"].astype(str))
    ].copy()
    sub = sub.sort_values(["src_term_id", "dst_term_id", "relation_type"], kind="stable")
    src = [local_index[str(value)] for value in sub.get("src_term_id", [])]
    dst = [local_index[str(value)] for value in sub.get("dst_term_id", [])]
    relation = [relation_to_index[str(value)] for value in sub.get("relation_type", [])]
    reliability = [float(value) for value in sub.get("edge_reliability", [])]
    sign_index = [SIGN_TO_INDEX.get(str(value), 0) for value in sub.get("sign", [])]
    positive = torch.tensor(
        [float(value) for value in sub.get("positive_evidence_mass", [])],
        dtype=torch.float32,
        device=device,
    )
    negative = torch.tensor(
        [float(value) for value in sub.get("negative_evidence_mass", [])],
        dtype=torch.float32,
        device=device,
    )
    unknown = torch.tensor(
        [float(value) for value in sub.get("unknown_evidence_mass", [])],
        dtype=torch.float32,
        device=device,
    )
    sign_mass = (
        torch.stack([positive, negative, unknown], dim=-1)
        if len(sub)
        else torch.empty((0, 3), dtype=torch.float32, device=device)
    )
    sign_mass = sign_mass / sign_mass.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    edge_content = [
        [
            float(row.curated_evidence_strength),
            float(row.support_evidence_strength),
            float(row.predictive_evidence_strength),
            float(row.sign_balance),
            float(row.conflict_strength),
            float(row.unknown_sign_fraction),
            math.log1p(max(float(row.n_supporting_gene_edges), 0.0)),
            math.log1p(max(float(row.n_independent_sources), 0.0)),
        ]
        for row in sub.itertuples(index=False)
    ]
    return {
        "edge_index": torch.tensor([src, dst], dtype=torch.long, device=device),
        "relation_index": torch.tensor(relation, dtype=torch.long, device=device),
        "edge_reliability": torch.tensor(reliability, dtype=torch.float32, device=device),
        "sign_mass": sign_mass,
        "edge_content": torch.tensor(edge_content, dtype=torch.float32, device=device)
        if edge_content
        else torch.empty((0, len(EDGE_CONTENT_FEATURES)), dtype=torch.float32, device=device),
        "sign_index": torch.tensor(sign_index, dtype=torch.long, device=device),
    }


class SignedRelationalGraphLayer(nn.Module):
    def __init__(
        self, *, d_model: int = 64, n_heads: int = 4, n_relations: int = 4, dropout: float = 0.0
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if n_relations != len(RELATION_TYPES):
            raise ValueError("Frozen core requires exactly four relation types")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.input_norm = nn.LayerNorm(d_model)
        self.query = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.relation_key = nn.Embedding(n_relations, d_model)
        self.edge_key = nn.Linear(len(EDGE_CONTENT_FEATURES), d_model, bias=False)
        self.relation_message = nn.Parameter(torch.empty(n_relations, d_model, d_model))
        self.sign_message = nn.Parameter(torch.empty(3, d_model, d_model))
        self.unsigned_message = nn.Parameter(torch.empty(d_model, d_model))
        self.edge_message = nn.Linear(len(EDGE_CONTENT_FEATURES), d_model, bias=False)
        self.relation_bias = nn.Embedding(n_relations, n_heads)
        self.output = nn.Linear(d_model, d_model, bias=False)
        self.output_dropout = nn.Dropout(dropout)
        self.ff_norm = nn.LayerNorm(d_model)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
        )
        nn.init.xavier_uniform_(self.relation_message)
        nn.init.xavier_uniform_(self.sign_message)
        nn.init.xavier_uniform_(self.unsigned_message)

    def forward(
        self, x: torch.Tensor, graph: dict[str, torch.Tensor], *, unsigned: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        edge_index = graph["edge_index"]
        reliability = graph["edge_reliability"].clamp(0.0, 1.0)
        real_edge = (
            (reliability > 0.0) & edge_index[0].ne(edge_index[1])
            if edge_index.shape[1]
            else reliability.bool()
        )
        full_attention = x.new_zeros((x.shape[0], edge_index.shape[1], self.n_heads))
        if edge_index.shape[1] == 0 or not bool(real_edge.any()):
            return (x, full_attention)
        src = edge_index[0, real_edge]
        dst = edge_index[1, real_edge]
        relation = graph["relation_index"][real_edge]
        edge_reliability = reliability[real_edge]
        sign_mass = graph["sign_mass"][real_edge]
        edge_content = graph["edge_content"][real_edge].clone()
        if unsigned:
            sign_mass = torch.zeros_like(sign_mass)
            edge_content[:, 3:6] = 0.0
        normalized = self.input_norm(x)
        (batch, n_nodes, _) = normalized.shape
        query = self.query(normalized).view(batch, n_nodes, self.n_heads, self.head_dim)
        key = self.key(normalized).view(batch, n_nodes, self.n_heads, self.head_dim)
        relation_key = self.relation_key(relation).view(-1, self.n_heads, self.head_dim)
        edge_key = self.edge_key(edge_content).view(-1, self.n_heads, self.head_dim)
        source_key = key[:, src] + relation_key.unsqueeze(0) + edge_key.unsqueeze(0)
        logits = (query[:, dst] * source_key).sum(dim=-1) / math.sqrt(self.head_dim)
        logits = logits + self.relation_bias(relation).unsqueeze(0)
        destination = dst.view(1, -1, 1).expand(batch, -1, self.n_heads)
        max_by_destination = x.new_full((batch, n_nodes, self.n_heads), -torch.inf)
        max_by_destination.scatter_reduce_(1, destination, logits, reduce="amax", include_self=True)
        exponent = torch.exp(logits - max_by_destination.gather(1, destination))
        denominator = x.new_zeros((batch, n_nodes, self.n_heads))
        denominator.index_add_(1, dst, exponent)
        attention = exponent / denominator.gather(1, destination).clamp_min(1e-12)
        full_attention[:, real_edge] = attention
        source_state = normalized[:, src]
        relation_weight = self.relation_message[relation]
        relation_value = torch.einsum("bed,edf->bef", source_state, relation_weight)
        if unsigned:
            sign_value = torch.einsum("bed,df->bef", source_state, self.unsigned_message)
        else:
            sign_basis = torch.einsum("bed,sdf->besf", source_state, self.sign_message)
            sign_value = torch.sum(sign_basis * sign_mass[None, :, :, None], dim=2)
        message = relation_value + sign_value + self.edge_message(edge_content).unsqueeze(0)
        message = message.view(batch, -1, self.n_heads, self.head_dim)
        weighted = (edge_reliability.view(1, -1, 1, 1) * attention.unsqueeze(-1) * message).reshape(
            batch, -1, self.d_model
        )
        aggregate = x.new_zeros((batch, n_nodes, self.d_model))
        aggregate.index_add_(1, dst, weighted)
        hidden = x + self.output_dropout(self.output(aggregate))
        out = hidden + self.output_dropout(self.feed_forward(self.ff_norm(hidden)))
        return (out, full_attention)


class SignedRelationalPathwayTransformer(nn.Module):
    def __init__(
        self,
        *,
        d_model: int = 64,
        n_heads: int = 4,
        n_relations: int = 4,
        n_layers: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if n_layers != 2:
            raise ValueError("Frozen core requires two graph layers")
        self.layers = nn.ModuleList(
            [
                SignedRelationalGraphLayer(
                    d_model=d_model, n_heads=n_heads, n_relations=n_relations, dropout=dropout
                )
                for _ in range(n_layers)
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        graph: dict[str, torch.Tensor],
        *,
        enabled: bool = True,
        unsigned: bool = False,
    ) -> dict[str, Any]:
        if not enabled:
            return {"state": x, "attention": [], "graph_delta": torch.zeros_like(x)}
        out = x
        attention: list[torch.Tensor] = []
        for layer in self.layers:
            (out, weights) = layer(out, graph, unsigned=unsigned)
            attention.append(weights)
        return {"state": out, "attention": attention, "graph_delta": out - x}


def top_graph_attention_entries(
    attention: torch.Tensor, graph: pd.DataFrame, pathway_ids: list[str], *, top_n: int = 5
) -> list[dict[str, Any]]:
    if attention.shape[0] != 1:
        raise ValueError("Diagnostic export currently requires one batch item")
    values = attention[0].mean(dim=-1)
    rows: list[dict[str, Any]] = []
    for dst_idx, dst_term in enumerate(pathway_ids):
        local_edges = [
            edge_idx
            for (edge_idx, edge_dst) in enumerate(graph["dst_term_id"].astype(str))
            if edge_dst == str(dst_term)
        ]
        local_edges.sort(key=lambda index: (-float(values[index]), index))
        for edge_idx in local_edges[:top_n]:
            edge = graph.iloc[edge_idx]
            rows.append(
                {
                    "src_term": str(edge.src_term_id),
                    "dst_term": str(edge.dst_term_id),
                    "relation_type": str(edge.relation_type),
                    "contextual_attention": float(values[edge_idx]),
                    "edge_reliability": float(edge.edge_reliability),
                    "sign_balance": float(edge.sign_balance),
                    "conflict_strength": float(edge.conflict_strength),
                }
            )
    return rows
