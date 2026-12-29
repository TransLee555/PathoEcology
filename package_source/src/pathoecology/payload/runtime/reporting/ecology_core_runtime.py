from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import torch

from reporting.ecology_motif_encoder import tensorize_motifs
from reporting.ecology_pathway_core import EcologyPathwayCore
from reporting.patch_mechanism_evidence import aggregate_full_pathway_evidence, load_patch_evidence
from reporting.relational_pathway_transformer import (
    build_relation_vocabulary,
    tensorize_sample_graph,
)
from reporting.role_pathway_encoder import build_pathway_vocabulary, tensorize_pathways

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRIOR_PATH = PROJECT_ROOT / "configs" / "pathway_interaction_prior_v2_scored.csv"
GRAPH_PATH = PROJECT_ROOT / "configs" / "pathway_interaction_graph_v1_1.parquet"
CURATED_AXIS_MAP_PATH = (
    PROJECT_ROOT / "configs" / "datasets" / "panel_pancancer_curated_axis_map.parquet"
)


def load_core_resources(
    prior_path: Path = PRIOR_PATH, graph_path: Path = GRAPH_PATH
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, int]]:
    prior = pd.read_csv(prior_path)
    graph = pd.read_parquet(graph_path)
    axis_map = pd.read_parquet(CURATED_AXIS_MAP_PATH)
    required_axis_columns = {"term_id", "curated_axis_id"}
    missing = required_axis_columns.difference(axis_map.columns)
    if missing:
        raise ValueError(f"Curated axis map missing columns: {sorted(missing)}")
    prior = prior.copy()
    axis_map = axis_map[["term_id", "curated_axis_id"]].copy()
    prior["term_id"] = prior["term_id"].astype(str).str.strip()
    axis_map["term_id"] = axis_map["term_id"].astype(str).str.strip()
    axis_map["curated_axis_id"] = axis_map["curated_axis_id"].astype(str).str.strip()
    if prior["term_id"].duplicated().any():
        raise ValueError("Prior contains duplicate term_id values")
    if axis_map["term_id"].duplicated().any():
        raise ValueError("Curated axis map contains duplicate term_id values")
    prior_terms = set(prior["term_id"])
    axis_terms = set(axis_map["term_id"])
    if prior_terms != axis_terms:
        missing_in_axis = sorted(prior_terms - axis_terms)
        extra_in_axis = sorted(axis_terms - prior_terms)
        raise ValueError(
            (
                "Prior/curated-axis term universe mismatch: "
                f"missing_in_axis={missing_in_axis[:5]} extra_in_axis={extra_in_axis[:5]}"
            )
        )
    if len(prior_terms) != 728:
        raise ValueError(
            f"Canonical term universe must contain 728 terms; found {len(prior_terms)}"
        )
    curated_axes = sorted(set(axis_map["curated_axis_id"]))
    if len(curated_axes) != 17:
        raise ValueError(
            f"Canonical curated-axis vocabulary must contain 17 axes; found {len(curated_axes)}"
        )
    if not all((axis.startswith("CUR_AXIS_") for axis in curated_axes)):
        raise ValueError("Canonical axis namespace must use CUR_AXIS_* IDs")
    if "axis_id" in prior.columns:
        prior["prior_axis_id_legacy"] = prior["axis_id"].astype(str).str.strip()
    prior = prior.merge(axis_map, on="term_id", how="left", validate="one_to_one")
    if prior["curated_axis_id"].isna().any():
        raise ValueError("Missing curated axis assignment after term join")
    prior["axis_id"] = prior["curated_axis_id"]
    vocabulary = build_pathway_vocabulary(prior)
    relations = build_relation_vocabulary(graph)
    if len(vocabulary["axis_to_index"]) != 17:
        raise ValueError(
            (
                "Ecology-Core axis vocabulary must contain 17 axes; found "
                f"{len(vocabulary['axis_to_index'])}"
            )
        )
    return (prior, graph, vocabulary, relations)


def build_core_model(vocabulary: dict[str, Any]) -> EcologyPathwayCore:
    return EcologyPathwayCore(
        n_terms=len(vocabulary["term_ids"]),
        n_axes=len(vocabulary["axis_to_index"]),
        n_categories=len(vocabulary["category_to_index"]),
        n_modes=len(vocabulary["mode_to_index"]),
    )


def tensorize_core_sample(
    *,
    sample_id: str,
    patch_score_sidecar: Path,
    patch_metadata: pd.DataFrame | Path,
    ecology_motifs: list[dict[str, Any]],
    prior: pd.DataFrame,
    graph: pd.DataFrame,
    vocabulary: dict[str, Any],
    relation_vocabulary: dict[str, int],
    global_term_scores: dict[str, float],
    device: torch.device | str | None = None,
) -> tuple[
    dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]
]:
    patch = load_patch_evidence(patch_score_sidecar, patch_metadata, sample_id, device=device)
    sidecar_order = {term_id: index for (index, term_id) in enumerate(patch["term_ids"])}
    missing = set(vocabulary["term_ids"]).difference(sidecar_order)
    if missing:
        raise ValueError(f"Sidecar missing canonical terms: {sorted(missing)[:5]}")
    reorder = torch.tensor(
        [sidecar_order[term_id] for term_id in vocabulary["term_ids"]],
        dtype=torch.long,
        device=patch["term_scores"].device,
    )
    patch["term_scores"] = patch["term_scores"].index_select(1, reorder)
    patch["term_ids"] = list(vocabulary["term_ids"])
    missing_global = [
        term_id for term_id in vocabulary["term_ids"] if term_id not in global_term_scores
    ]
    if missing_global:
        raise ValueError(f"Canonical global term_scores missing terms: {missing_global[:5]}")
    global_evidence = torch.tensor(
        [float(global_term_scores[term_id]) for term_id in vocabulary["term_ids"]],
        dtype=patch["term_scores"].dtype,
        device=patch["term_scores"].device,
    )
    evidence = aggregate_full_pathway_evidence(patch, global_evidence=global_evidence)
    pathway_inputs = tensorize_pathways(evidence, prior, vocabulary, device=device)
    motif_inputs = tensorize_motifs(ecology_motifs, vocabulary["axis_to_index"], device=device)
    graph_inputs = tensorize_sample_graph(
        graph, list(vocabulary["term_ids"]), relation_vocabulary, device=device
    )
    provenance = {
        "sample_id": str(sample_id),
        "patch_index": patch["patch_index"],
        "x": patch["x"],
        "y": patch["y"],
        "roles": patch["roles"],
        "original_morphology": patch["original_morphology"],
        "term_ids": tuple(patch["term_ids"]),
        "axis_ids": tuple(patch["axis_ids"]),
        "patch_score_sidecar": str(Path(patch_score_sidecar)),
        "global_evidence_source": "canonical_term_profile",
        "role_observed": evidence["role_observed"],
        "role_weight_mass": evidence["role_weight_mass"],
    }
    return (pathway_inputs, motif_inputs, graph_inputs, provenance)
