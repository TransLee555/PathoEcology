from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from therapeutics.config import TherapeuticsConfig
    from therapeutics.dgidb_loader import load_dgidb_tables
    from therapeutics.drug_lookup import attach_drug_candidates
    from therapeutics.fda_loader import load_fda_approved_drug_names
    from therapeutics.omnipath_lr import load_or_build_omnipath_lr_pairs
    from therapeutics.opentargets_loader import (
        load_ot_biomarker_context_evidence,
        load_ot_biomarker_drug_candidates,
        load_ot_biomarker_evidence,
        load_ot_cgc_evidence,
        load_ot_clinical_drug_candidates,
        load_ot_clinical_precedence_context_evidence,
        load_ot_clinical_precedence_evidence,
        load_ot_datasource_associations,
        load_ot_drug_moa_candidates,
        load_ot_overall_associations,
        load_ot_target_table,
    )
    from therapeutics.reactome_mapper import (
        build_reactome_term_gene_map,
        expand_terms_to_genes_for_samples,
    )
    from therapeutics.target_scorer import (
        compute_axis_support,
        compute_clinical_proxy,
        compute_lr_support,
        compute_ot_support,
        compute_spatial_target_metrics,
        compute_term_support,
        expand_terms_to_genes_for_regions,
        filter_housekeeping_targets,
        score_targets,
        select_top_targets,
    )
else:
    from .config import TherapeuticsConfig
    from .dgidb_loader import load_dgidb_tables
    from .drug_lookup import attach_drug_candidates
    from .fda_loader import load_fda_approved_drug_names
    from .omnipath_lr import load_or_build_omnipath_lr_pairs
    from .opentargets_loader import (
        load_ot_biomarker_context_evidence,
        load_ot_biomarker_drug_candidates,
        load_ot_biomarker_evidence,
        load_ot_cgc_evidence,
        load_ot_clinical_drug_candidates,
        load_ot_clinical_precedence_context_evidence,
        load_ot_clinical_precedence_evidence,
        load_ot_datasource_associations,
        load_ot_drug_moa_candidates,
        load_ot_overall_associations,
        load_ot_target_table,
    )
    from .reactome_mapper import build_reactome_term_gene_map, expand_terms_to_genes_for_samples
    from .target_scorer import (
        compute_axis_support,
        compute_clinical_proxy,
        compute_lr_support,
        compute_ot_support,
        compute_spatial_target_metrics,
        compute_term_support,
        expand_terms_to_genes_for_regions,
        filter_housekeeping_targets,
        score_targets,
        select_top_targets,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Nominate therapeutic targets from PathoEcology outputs"
    )
    ap.add_argument(
        "--scoring-context",
        type=Path,
        help="Verified pathway scoring protocol and patient identity",
    )
    ap.add_argument(
        "--mechanism-path", type=Path, default=None, help="Mechanism summary parquet path"
    )
    ap.add_argument(
        "--spatial-region-path", type=Path, default=None, help="Spatial region parquet path"
    )
    ap.add_argument(
        "--spatial-edge-path", type=Path, default=None, help="Spatial edge parquet path"
    )
    ap.add_argument(
        "--spatial-support-path", type=Path, default=None, help="Spatial patch support parquet path"
    )
    ap.add_argument(
        "--output-dir", type=Path, default=None, help="Directory for therapeutics outputs"
    )
    ap.add_argument(
        "--term-gene-path",
        type=Path,
        default=None,
        help="Optional override for term->gene expansion parquet",
    )
    ap.add_argument(
        "--candidate-targets-path",
        type=Path,
        default=None,
        help="Optional override for scored target parquet",
    )
    ap.add_argument(
        "--candidate-drugs-path",
        type=Path,
        default=None,
        help="Optional override for candidate drug parquet",
    )
    ap.add_argument(
        "--evidence-chains-path",
        type=Path,
        default=None,
        help="Optional override for evidence-chain parquet output",
    )
    ap.add_argument(
        "--hypothesis-jsonl",
        type=Path,
        default=None,
        help="Optional override for hypothesis JSONL output",
    )
    ap.add_argument(
        "--drug-link-only",
        action="store_true",
        help=(
            "Reuse existing term-gene and candidate-target parquet files, then rebuild only "
            "context-aware candidate drug links, evidence chains and hypothesis JSONL."
        ),
    )
    ap.add_argument(
        "--omnipath-intercell-path", type=Path, default=None, help="Optional OmniPath intercell TSV"
    )
    ap.add_argument(
        "--omnipath-interactions-path",
        type=Path,
        default=None,
        help="Optional OmniPath interactions TSV",
    )
    ap.add_argument(
        "--omnipath-lr-cache-path",
        type=Path,
        default=None,
        help="Optional cache parquet for OmniPath LR pairs",
    )
    return ap.parse_args()


def log(message: str) -> None:
    print(message, flush=True)


def load_sample_mechanism_outputs(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    json_cols = [
        "top_terms",
        "term_scores",
        "top_axes",
        "axis_scores",
        "region_summaries",
        "region_term_support",
        "region_axis_support",
        "region_gene_support",
    ]
    for col in json_cols:
        if col in df.columns:
            df[col] = df[col].apply(_maybe_parse_json)
    return df


def _maybe_parse_json(x: Any) -> Any:
    if isinstance(x, (dict, list)):
        return x
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return {}
    if isinstance(x, str):
        x = x.strip()
        if not x:
            return {}
        try:
            return json.loads(x)
        except Exception:
            return {}
    return x


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.generic,)):
        return obj.item()
    if isinstance(obj, set):
        return list(obj)
    raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")


def _load_optional_parquet(path: Path | None) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame()
    path = Path(path)
    if not path.exists():
        print(f"Warning: missing spatial evidence parquet at {path}")
        return pd.DataFrame()
    return pd.read_parquet(path)


def load_spatial_evidence(
    region_path: Path | None, edge_path: Path | None, support_path: Path | None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    region_df = _load_optional_parquet(region_path)
    if not region_df.empty:
        for column in ["top_terms", "top_axes", "top_morphologies"]:
            if column in region_df.columns:
                region_df[column] = region_df[column].apply(_maybe_parse_json)
    edge_df = _load_optional_parquet(edge_path)
    support_df = _load_optional_parquet(support_path)
    return (region_df, edge_df, support_df)


def enrich_sample_context(sample_df: pd.DataFrame, cfg: TherapeuticsConfig) -> pd.DataFrame:
    sample_df = sample_df.copy()
    if "cancer_type" not in sample_df.columns:
        sample_df["cancer_type"] = ""
    if "disease_name" not in sample_df.columns:
        sample_df["disease_name"] = ""
    sample_df["disease_name"] = sample_df.apply(
        lambda row: _infer_default_disease_name(
            row.get("cancer_type"), row.get("disease_name"), cfg
        ),
        axis=1,
    )
    return sample_df


def _infer_default_disease_name(
    cancer_type: Any, disease_name: Any, cfg: TherapeuticsConfig
) -> str:
    existing = str(disease_name or "").strip()
    if existing and existing.lower() not in {"nan", "none", "null"}:
        return existing
    text = str(cancer_type or "").strip().lower()
    if not text or text in {"nan", "none", "null"}:
        return ""
    if (
        "breast" in text
        or "her2" in text
        or "tnbc" in text
        or ("triple negative" in text)
        or ("triple-negative" in text)
    ):
        return "breast cancer"
    if "lung" in text or "nsclc" in text or "sclc" in text:
        return "lung cancer"
    if "kidney" in text or "renal" in text or "rcc" in text:
        return "kidney cancer"
    if "bowel" in text or "colon" in text or "colorectal" in text or (text == "crc"):
        return "colorectal cancer"
    if "gastric" in text or "stomach" in text:
        return "gastric cancer"
    if "pancrea" in text:
        return "pancreatic cancer"
    return ""


def _nonnull_text(value: Any) -> str:
    text = str(value or "").strip()
    return "" if text.lower() in {"", "nan", "none", "null"} else text


def _build_primary_term_bridge(
    expanded_term_gene_df: pd.DataFrame, term2axis_df: pd.DataFrame
) -> pd.DataFrame:
    columns = [
        "sample_id",
        "gene_symbol",
        "term_id",
        "term_name",
        "term_score",
        "mechanism_edge_score",
        "pathway_support_weight",
        "term_gene_source",
        "term_gene_confidence",
        "term_gene_evidence_count",
        "axis_id",
        "axis_name",
    ]
    if expanded_term_gene_df is None or expanded_term_gene_df.empty:
        return pd.DataFrame(columns=columns)
    axis_map = term2axis_df.copy()
    rename_map: dict[str, str] = {}
    if "curated_axis_id" in axis_map.columns:
        rename_map["curated_axis_id"] = "axis_id"
    elif "axis_id" not in axis_map.columns:
        axis_map["axis_id"] = ""
    if "curated_axis_label" in axis_map.columns:
        rename_map["curated_axis_label"] = "axis_name"
    elif "axis_name" not in axis_map.columns:
        axis_map["axis_name"] = ""
    axis_map = axis_map.rename(columns=rename_map)
    axis_map = axis_map[["term_id", "axis_id", "axis_name"]].drop_duplicates()
    bridge = expanded_term_gene_df.copy()
    for col, default in [
        ("term_name", ""),
        ("source", ""),
        ("evidence_count", 0.0),
        ("pathway_support_weight", 0.0),
        ("term_gene_support", 0.0),
    ]:
        if col not in bridge.columns:
            bridge[col] = default
    bridge = bridge.merge(axis_map, on="term_id", how="left")
    bridge["term_gene_confidence"] = (
        pd.to_numeric(bridge["pathway_support_weight"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    )
    bridge["term_gene_evidence_count"] = pd.to_numeric(
        bridge["evidence_count"], errors="coerce"
    ).fillna(0.0)
    bridge["mechanism_edge_score"] = pd.to_numeric(
        bridge["term_gene_support"], errors="coerce"
    ).fillna(0.0)
    bridge.sort_values(
        ["sample_id", "gene_symbol", "mechanism_edge_score", "term_score"],
        ascending=[True, True, False, False],
        inplace=True,
    )
    bridge = bridge.drop_duplicates(subset=["sample_id", "gene_symbol"], keep="first")
    bridge = bridge.rename(columns={"source": "term_gene_source"})
    return bridge[columns]


def _build_spatial_bridge(
    region_term_gene_df: pd.DataFrame, region_support_df: pd.DataFrame
) -> pd.DataFrame:
    columns = [
        "sample_id",
        "gene_symbol",
        "spatial_region_ids",
        "spatial_region_count",
        "spatial_edge_score",
        "spatial_support_score",
        "local_target_support",
        "adjacency_conditioned_support",
        "spatial_confidence",
    ]
    if region_term_gene_df is not None and (not region_term_gene_df.empty):
        region_ids = (
            region_term_gene_df[["sample_id", "gene_symbol", "region_id"]]
            .dropna(subset=["region_id"])
            .assign(region_id=lambda df: df["region_id"].astype(str))
            .groupby(["sample_id", "gene_symbol"], as_index=False)
            .agg(
                spatial_region_ids=(
                    "region_id",
                    lambda x: sorted(dict.fromkeys((v for v in x if str(v)))),
                ),
                spatial_region_count=("region_id", lambda x: len(set((v for v in x if str(v))))),
            )
        )
    elif region_support_df is not None and (not region_support_df.empty):
        region_ids = region_support_df[["sample_id", "gene_symbol"]].drop_duplicates().copy()
        region_ids["spatial_region_ids"] = [[] for _ in range(len(region_ids))]
        region_ids["spatial_region_count"] = 0
    else:
        return pd.DataFrame(columns=columns)
    bridge = region_ids
    if region_support_df is not None and (not region_support_df.empty):
        cols = [
            c
            for c in [
                "sample_id",
                "gene_symbol",
                "region_support",
                "local_target_support",
                "adjacency_conditioned_support",
                "spatial_confidence",
            ]
            if c in region_support_df.columns
        ]
        if cols:
            support = region_support_df[cols].drop_duplicates()
            bridge = bridge.merge(support, on=["sample_id", "gene_symbol"], how="left")
    for col in [
        "region_support",
        "local_target_support",
        "adjacency_conditioned_support",
        "spatial_confidence",
    ]:
        if col not in bridge.columns:
            bridge[col] = 0.0
        bridge[col] = pd.to_numeric(bridge[col], errors="coerce").fillna(0.0)
    if "spatial_confidence" in bridge.columns and "region_support" in bridge.columns:
        empty_conf = (bridge["spatial_confidence"] <= 0.0) & (bridge["region_support"] > 0.0)
        bridge.loc[empty_conf, "spatial_confidence"] = bridge.loc[
            empty_conf, "region_support"
        ].clip(0.0, 1.0)
    bridge["spatial_edge_score"] = bridge["region_support"]
    bridge["spatial_support_score"] = bridge["region_support"]
    return bridge[columns]


def _build_cached_region_term_gene_bridge(
    region_df: pd.DataFrame,
    expanded_term_gene_df: pd.DataFrame,
    scored_targets_df: pd.DataFrame,
    top_k_regions_per_gene: int = 12,
) -> pd.DataFrame:
    columns = [
        "sample_id",
        "region_id",
        "term_id",
        "term_score",
        "gene_symbol",
        "term_gene_support",
    ]
    if region_df is None or region_df.empty:
        return pd.DataFrame(columns=columns)
    if expanded_term_gene_df is None or expanded_term_gene_df.empty:
        return pd.DataFrame(columns=columns)
    if scored_targets_df is None or scored_targets_df.empty:
        return pd.DataFrame(columns=columns)
    required_region = {"sample_id", "region_id", "top_terms"}
    required_term = {"sample_id", "term_id", "gene_symbol"}
    required_target = {"sample_id", "gene_symbol"}
    if not required_region.issubset(region_df.columns):
        return pd.DataFrame(columns=columns)
    if not required_term.issubset(expanded_term_gene_df.columns):
        return pd.DataFrame(columns=columns)
    if not required_target.issubset(scored_targets_df.columns):
        return pd.DataFrame(columns=columns)
    target_pairs = scored_targets_df[["sample_id", "gene_symbol"]].drop_duplicates().copy()
    target_pairs["gene_symbol"] = target_pairs["gene_symbol"].astype(str).str.upper()
    term_gene = expanded_term_gene_df.copy()
    term_gene["gene_symbol"] = term_gene["gene_symbol"].astype(str).str.upper()
    term_gene = term_gene.merge(target_pairs, on=["sample_id", "gene_symbol"], how="inner")
    if term_gene.empty:
        return pd.DataFrame(columns=columns)
    if "pathway_support_weight" not in term_gene.columns:
        term_gene["pathway_support_weight"] = 1.0
    term_gene["pathway_support_weight"] = pd.to_numeric(
        term_gene["pathway_support_weight"], errors="coerce"
    ).fillna(1.0)
    records: list[dict[str, Any]] = []
    grouped_terms = {
        sample_id: {
            str(term_id): sub_term[["gene_symbol", "pathway_support_weight"]].to_dict("records")
            for (term_id, sub_term) in sub.groupby("term_id", sort=False)
        }
        for (sample_id, sub) in term_gene.groupby("sample_id", sort=False)
    }
    use_region_cols = ["sample_id", "region_id", "top_terms"]
    if "routing_priority" in region_df.columns:
        use_region_cols.append("routing_priority")
    for sample_id, sub_region in region_df[use_region_cols].groupby("sample_id", sort=False):
        term_map = grouped_terms.get(sample_id)
        if not term_map:
            continue
        for row in sub_region.itertuples(index=False):
            row_dict = row._asdict()
            region_id = row_dict.get("region_id")
            entries = row_dict.get("top_terms")
            if not isinstance(entries, list):
                continue
            routing_priority = float(row_dict.get("routing_priority") or 0.0)
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                term_id = entry.get("id") or entry.get("term_id")
                if term_id is None:
                    continue
                targets = term_map.get(str(term_id))
                if not targets:
                    continue
                try:
                    term_score = float(entry.get("score", 0.0))
                except Exception:
                    term_score = 0.0
                if term_score <= 0.0:
                    continue
                for target in targets:
                    records.append(
                        {
                            "sample_id": sample_id,
                            "region_id": str(region_id),
                            "term_id": str(term_id),
                            "term_score": term_score,
                            "gene_symbol": target["gene_symbol"],
                            "term_gene_support": term_score
                            * float(target.get("pathway_support_weight") or 1.0),
                            "_routing_priority": routing_priority,
                        }
                    )
    if not records:
        return pd.DataFrame(columns=columns)
    out = pd.DataFrame(records)
    out.sort_values(
        ["sample_id", "gene_symbol", "term_gene_support", "_routing_priority"],
        ascending=[True, True, False, False],
        inplace=True,
    )
    out = out.groupby(["sample_id", "gene_symbol"], as_index=False, sort=False).head(
        top_k_regions_per_gene
    )
    return out[columns].reset_index(drop=True)


def _chain_status(reportable_status: Any) -> str:
    status = str(reportable_status or "").strip()
    if status == "reportable_high_priority":
        return "complete_reportable"
    if status == "reportable_exploratory":
        return "exploratory_supported"
    if status == "contextual_only":
        return "contextual"
    if status == "excluded":
        return "broken_chain"
    return "target_only"


def _downgrade_reason(row: pd.Series) -> str:
    status = str(row.get("reportable_status") or "").strip()
    compatibility = str(row.get("indication_compatible") or "").strip()
    tier = str(row.get("evidence_tier") or "").strip()
    has_drug = bool(_nonnull_text(row.get("drug_name")))
    if not has_drug:
        return "missing_target_drug_edge"
    if status == "excluded" and compatibility == "contradictory":
        return "contradictory_cancer_context"
    if compatibility == "unknown":
        return "missing_cancer_context"
    if status == "contextual_only" and tier == "Tier 5":
        return "database_only_association"
    if status == "reportable_exploratory":
        return "lower_clinical_maturity"
    return ""


def _evidence_state(row: pd.Series) -> tuple[str, str, str, str]:
    status = str(row.get("reportable_status") or "").strip()
    reason = str(row.get("downgrade_reason") or "").strip()
    compatibility = str(row.get("indication_compatible") or "").strip()
    has_drug = bool(_nonnull_text(row.get("drug_name")))
    broad_context = bool(_nonnull_text(row.get("cancer_type"))) or bool(
        _nonnull_text(row.get("normalized_cancer_type"))
    )
    has_context = bool(row.get("cancer_context_edge_present")) or bool(
        _nonnull_text(row.get("disease_context"))
    )
    mechanism_edge = (
        bool(row.get("mechanism_edge_present"))
        or float(row.get("mechanism_confidence") or 0.0) > 0.0
    )
    spatial_edge = (
        bool(row.get("spatial_edge_present")) or float(row.get("spatial_confidence") or 0.0) > 0.0
    )
    if (
        status == "excluded"
        or compatibility == "contradictory"
        or reason == "contradictory_cancer_context"
    ):
        return (
            "excluded_by_confirmed_context",
            "hard_gate",
            "candidate conflicts with the supplied cancer context",
            "supplied_or_curated_cancer_context",
        )
    if not has_drug:
        return (
            "missing_required_evidence",
            "warning_only",
            "target-drug edge is absent",
            "missing_or_unmatched_context",
        )
    if not has_context or compatibility in {"", "unknown"} or reason == "missing_cancer_context":
        if broad_context:
            return (
                "broad_cancer_context_present",
                "soft_gate",
                "sample cancer type is available, but drug indication or molecular gate is missing",
                "sample_level_cancer_type",
            )
        return (
            "missing_context",
            "warning_only",
            "cancer context is missing or not matched",
            "missing_or_unmatched_context",
        )
    if status in {"reportable_high_priority", "reportable_exploratory"}:
        return (
            "confirmed_context_evidence",
            "hard_gate",
            "candidate passed the supplied cancer-context gate",
            "supplied_or_curated_cancer_context",
        )
    if mechanism_edge:
        return (
            "inferred_mechanism_evidence",
            "soft_gate",
            (
                "candidate is retained by global morphology-derived mechanism evidence; spatial "
                "evidence is localization-only"
            ),
            "supplied_or_curated_cancer_context" if has_context else "missing_or_unmatched_context",
        )
    if spatial_edge:
        return (
            "spatial_localization_only",
            "warning_only",
            (
                "spatial evidence is present but cannot create or rescue a target without global "
                "mechanism evidence"
            ),
            "supplied_or_curated_cancer_context" if has_context else "missing_or_unmatched_context",
        )
    return (
        "low_support_contextual_evidence",
        "warning_only",
        "candidate is retained only as a low-support contextual link",
        "supplied_or_curated_cancer_context" if has_context else "missing_or_unmatched_context",
    )


def build_sample_tx_evidence_chains(
    sample_df: pd.DataFrame,
    top_targets_df: pd.DataFrame,
    target_drugs_df: pd.DataFrame,
    expanded_term_gene_df: pd.DataFrame,
    region_term_gene_df: pd.DataFrame,
    region_support_df: pd.DataFrame,
    term2axis_df: pd.DataFrame,
) -> pd.DataFrame:
    columns = [
        "sample_id",
        "candidate_id",
        "cancer_type",
        "disease_name",
        "normalized_cancer_type",
        "axis_id",
        "axis_name",
        "axis_score",
        "term_id",
        "term_name",
        "term_score",
        "gene_symbol",
        "drug_name",
        "mechanism_edge_present",
        "mechanism_edge_score",
        "spatial_edge_present",
        "spatial_support_score",
        "spatial_region_ids",
        "spatial_region_count",
        "compartment_edge_present",
        "dominant_compartment",
        "compartment_consistency",
        "term_gene_edge_present",
        "term_gene_source",
        "term_gene_confidence",
        "term_gene_evidence_count",
        "target_drug_edge_present",
        "target_drug_source",
        "target_drug_confidence",
        "disease_context",
        "cancer_context_edge_present",
        "indication_compatible",
        "cancer_context_match_type",
        "matched_disease_name",
        "matched_disease_family",
        "cancer_context_score",
        "cancer_context_gate",
        "tier_edge_present",
        "evidence_tier",
        "clinical_maturity",
        "chain_status",
        "chain_score",
        "reportable_status",
        "downgrade_reason",
        "evidence_state",
        "gate_type",
        "gate_decision",
        "ranking_eligible",
        "evidence_state_reason",
        "context_provenance",
        "recommendation_status",
        "final_target_score",
        "drug_score",
        "mechanism_confidence",
        "spatial_confidence",
        "clinical_confidence",
        "overall_confidence",
    ]
    if top_targets_df is None or top_targets_df.empty:
        return pd.DataFrame(columns=columns)
    sample_context = (
        sample_df[["sample_id", "axis_scores"]]
        .drop_duplicates(subset=["sample_id"], keep="first")
        .copy()
    )
    primary_term_bridge = _build_primary_term_bridge(expanded_term_gene_df, term2axis_df)
    spatial_bridge = _build_spatial_bridge(region_term_gene_df, region_support_df)
    base = top_targets_df.copy()
    base = base.merge(sample_context, on="sample_id", how="left")
    base = base.merge(primary_term_bridge, on=["sample_id", "gene_symbol"], how="left")
    base = base.merge(spatial_bridge, on=["sample_id", "gene_symbol"], how="left")
    if "spatial_support_score" not in base.columns and "region_support" in base.columns:
        base["spatial_support_score"] = pd.to_numeric(
            base["region_support"], errors="coerce"
        ).fillna(0.0)
    if "spatial_confidence" not in base.columns and "region_support" in base.columns:
        base["spatial_confidence"] = (
            pd.to_numeric(base["region_support"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
        )
    drug_cols = [
        "sample_id",
        "gene_symbol",
        "drug_name",
        "interaction_type",
        "source_db",
        "disease_context",
        "normalized_cancer_type",
        "matched_disease_name",
        "matched_disease_family",
        "cancer_context_score",
        "cancer_context_gate",
        "interaction_score",
        "approved",
        "anti_neoplastic",
        "indication_compatible",
        "evidence_tier",
        "clinical_maturity",
        "reportable_status",
        "indication_approved",
        "approval_scope",
        "ranking_eligible",
        "gate_decision",
        "drug_score",
    ]
    drug_cols = [c for c in drug_cols if c in target_drugs_df.columns]
    if target_drugs_df is not None and (not target_drugs_df.empty) and drug_cols:
        base = base.merge(target_drugs_df[drug_cols], on=["sample_id", "gene_symbol"], how="left")
    else:
        for col in [
            "drug_name",
            "interaction_type",
            "source_db",
            "disease_context",
            "normalized_cancer_type",
            "matched_disease_name",
            "matched_disease_family",
            "cancer_context_score",
            "cancer_context_gate",
            "interaction_score",
            "approved",
            "anti_neoplastic",
            "indication_compatible",
            "evidence_tier",
            "clinical_maturity",
            "reportable_status",
            "drug_score",
        ]:
            if col not in base.columns:
                base[col] = np.nan if col not in {"approved", "anti_neoplastic"} else False
    for col in [
        "term_id",
        "term_name",
        "axis_id",
        "axis_name",
        "drug_name",
        "source_db",
        "disease_context",
        "normalized_cancer_type",
        "matched_disease_name",
        "matched_disease_family",
        "cancer_context_gate",
        "indication_compatible",
        "evidence_tier",
        "clinical_maturity",
        "reportable_status",
    ]:
        if col not in base.columns:
            base[col] = ""
    for col in [
        "term_score",
        "mechanism_edge_score",
        "term_gene_confidence",
        "term_gene_evidence_count",
        "spatial_support_score",
        "spatial_region_count",
        "local_target_support",
        "adjacency_conditioned_support",
        "spatial_confidence",
        "cancer_context_score",
        "interaction_score",
        "drug_score",
    ]:
        if col not in base.columns:
            base[col] = 0.0
        base[col] = pd.to_numeric(base[col], errors="coerce").fillna(0.0)
    if "spatial_region_ids" not in base.columns:
        base["spatial_region_ids"] = [[] for _ in range(len(base))]
    base["spatial_region_ids"] = base["spatial_region_ids"].apply(
        lambda x: x if isinstance(x, list) else []
    )

    def _axis_score(row: pd.Series) -> float:
        scores = row.get("axis_scores", {})
        axis_id = row.get("axis_id", "")
        if isinstance(scores, dict) and axis_id:
            try:
                return float(scores.get(axis_id, 0.0))
            except Exception:
                return 0.0
        return 0.0

    if "ranking_eligible" in base.columns:

        def _strict_bool(value):
            if isinstance(value, (bool, np.bool_)):
                return bool(value)
            if value is None:
                return False
            if isinstance(value, (int, float)):
                if pd.isna(value):
                    return False
                return bool(value)
            return str(value).strip().lower() in {"1", "true", "yes", "y"}

        base["drug_ranking_eligible"] = base["ranking_eligible"].map(_strict_bool)
    else:
        base["drug_ranking_eligible"] = False
    if "gate_decision" in base.columns:
        base["drug_gate_decision"] = base["gate_decision"].fillna("").astype(str)
    else:
        base["drug_gate_decision"] = ""
    base["axis_score"] = base.apply(_axis_score, axis=1)
    base["mechanism_edge_present"] = base["term_id"].astype(str).str.len() > 0
    base["spatial_edge_present"] = base["spatial_support_score"] > 0.0
    base["compartment_edge_present"] = False
    base["dominant_compartment"] = ""
    base["compartment_consistency"] = np.nan
    base["term_gene_edge_present"] = base["mechanism_edge_present"]
    base["target_drug_edge_present"] = base["drug_name"].apply(
        lambda value: bool(_nonnull_text(value))
    )
    base["target_drug_source"] = base["source_db"].fillna("").astype(str)
    base["target_drug_confidence"] = (
        pd.to_numeric(base.get("interaction_score"), errors="coerce").fillna(0.0).clip(0.0, 1.0)
    )
    base["cancer_context_match_type"] = base["indication_compatible"].fillna("").astype(str)
    base["cancer_context_edge_present"] = base["cancer_context_match_type"].isin(
        ["exact", "related", "partial", "broad", "contradictory"]
    )
    base["tier_edge_present"] = base["evidence_tier"].fillna("").astype(str).str.len() > 0
    base["chain_status"] = base["reportable_status"].apply(_chain_status)
    base["downgrade_reason"] = base.apply(_downgrade_reason, axis=1)
    state_cols = base.apply(_evidence_state, axis=1, result_type="expand")
    state_cols.columns = [
        "evidence_state",
        "gate_type",
        "evidence_state_reason",
        "context_provenance",
    ]
    base = pd.concat([base, state_cols], axis=1)
    base["chain_gate_decision"] = np.select(
        [
            base["evidence_state"].eq("excluded_by_confirmed_context"),
            base["evidence_state"].eq("confirmed_context_evidence"),
        ],
        ["exclude", "pass"],
        default="soft_pass",
    )
    has_drug = base["drug_name"].fillna("").astype(str).str.strip().ne("")
    base["ranking_eligible"] = np.where(
        has_drug, base["drug_ranking_eligible"], base["chain_gate_decision"].ne("exclude")
    )
    base["gate_decision"] = np.where(
        has_drug,
        np.where(base["drug_ranking_eligible"], "retain", "exclude"),
        base["chain_gate_decision"],
    )
    base["recommendation_status"] = "not_a_treatment_recommendation"
    mech = base["mechanism_confidence"].clip(0.0, 1.0)
    spat = base["spatial_confidence"].clip(0.0, 1.0)
    clin = base["clinical_confidence"].clip(0.0, 1.0)
    know = base["overall_confidence"].clip(0.0, 1.0)
    base["chain_score"] = ((mech + spat + clin + know) / 4.0).clip(0.0, 1.0)
    base["candidate_id"] = base.apply(
        lambda row: f"{row['sample_id']}::{row['gene_symbol']}::{_nonnull_text(row.get('drug_name')) or 'NO_DRUG'}",
        axis=1,
    )
    return (
        base[columns]
        .sort_values(
            ["sample_id", "final_target_score", "drug_score", "gene_symbol", "drug_name"],
            ascending=[True, False, False, True, True],
        )
        .reset_index(drop=True)
    )


def export_therapeutic_hypotheses(
    sample_df: pd.DataFrame,
    top_targets_df: pd.DataFrame,
    target_drugs_df: pd.DataFrame,
    out_path: Path,
    cfg: TherapeuticsConfig,
) -> None:
    with out_path.open("w", encoding="utf-8") as handle:
        for _, row in sample_df.iterrows():
            sample_id = row["sample_id"]
            sub_targets = top_targets_df[top_targets_df["sample_id"] == sample_id].copy()
            sub_drugs = target_drugs_df[target_drugs_df["sample_id"] == sample_id].copy()
            if "reportable_status" in sub_drugs.columns:
                sub_drugs = sub_drugs[
                    sub_drugs["reportable_status"].astype(str) != "excluded"
                ].copy()
            if sub_targets.empty:
                report_level = "mechanism_only"
            elif sub_targets["final_target_score"].max() >= cfg.TARGET_SCORE_HIGH and (
                not sub_drugs.empty
            ):
                report_level = "mechanism_plus_targets_and_drugs"
            else:
                report_level = "mechanism_plus_targets"
            payload = {
                "sample_id": sample_id,
                "cancer_type": row.get("cancer_type", cfg.DEFAULT_CANCER_TYPE),
                "disease_name": row.get("disease_name", cfg.DEFAULT_DISEASE_NAME),
                "top_terms": row.get("top_terms", []),
                "top_axes": row.get("top_axes", []),
                "report_level": report_level,
                "top_targets": sub_targets[
                    [
                        "gene_symbol",
                        "term_support",
                        "axis_support",
                        "region_support",
                        "lr_support",
                        "ot_overall_score",
                        "ot_datasource_score",
                        *[
                            key
                            for key in (
                                "ot_overall_direct_score",
                                "ot_overall_disease_id",
                                "ot_overall_disease_name",
                                "ot_datasource_disease_id",
                                "ot_datasource_disease_name",
                            )
                            if key in sub_targets
                        ],
                        "clinical_proxy",
                        "mechanism_confidence",
                        "spatial_confidence",
                        "lr_confidence",
                        "knowledge_confidence",
                        "clinical_confidence",
                        "overall_confidence",
                        "final_target_score",
                    ]
                ].to_dict("records")
                if not sub_targets.empty
                else [],
                "optional_drugs": sub_drugs.to_dict("records") if not sub_drugs.empty else [],
            }
            handle.write(json.dumps(payload, ensure_ascii=False, default=_json_default) + "\n")


def main() -> None:
    args = parse_args()
    cfg = TherapeuticsConfig()
    cfg.ensure_output_dirs()
    mechanism_path = args.mechanism_path or cfg.SAMPLE_MECHANISM_OUTPUTS_PATH
    spatial_region_path = args.spatial_region_path or cfg.SPATIAL_REGION_OUTPUTS_PATH
    spatial_edge_path = args.spatial_edge_path or cfg.SPATIAL_EDGE_OUTPUTS_PATH
    spatial_support_path = args.spatial_support_path or cfg.SPATIAL_SUPPORT_OUTPUTS_PATH
    output_dir = args.output_dir or cfg.OUTPUT_DIR
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    omnipath_intercell_path = args.omnipath_intercell_path or cfg.OMNIPATH_INTERCELL_PATH
    omnipath_interactions_path = args.omnipath_interactions_path or cfg.OMNIPATH_INTERACTIONS_PATH
    omnipath_lr_cache_path = args.omnipath_lr_cache_path or cfg.OMNIPATH_LR_CACHE_PATH
    term_gene_expansion_path = args.term_gene_path or output_dir / cfg.TERM_GENE_EXPANSION_PATH.name
    candidate_features_path = (
        args.candidate_targets_path or output_dir / cfg.CANDIDATE_TARGET_FEATURES_PATH.name
    )
    candidate_drugs_path = (
        args.candidate_drugs_path or output_dir / cfg.CANDIDATE_TARGET_DRUGS_PATH.name
    )
    evidence_chains_path = (
        args.evidence_chains_path or output_dir / cfg.THERAPEUTIC_EVIDENCE_CHAINS_PATH.name
    )
    hypothesis_jsonl_path = (
        args.hypothesis_jsonl or output_dir / cfg.THERAPEUTIC_HYPOTHESIS_JSONL_PATH.name
    )
    log("[1/9] Loading sample mechanism outputs...")
    sample_df = load_sample_mechanism_outputs(mechanism_path)
    sample_df = enrich_sample_context(sample_df, cfg)
    cancer_type_map = {
        sample_id: row.get("cancer_type", cfg.DEFAULT_CANCER_TYPE)
        for (sample_id, row) in sample_df.set_index("sample_id").iterrows()
    }
    log("[1b/9] Loading spatial evidence tables...")
    (spatial_region_df, spatial_edge_df, spatial_support_df) = load_spatial_evidence(
        spatial_region_path, spatial_edge_path, spatial_support_path
    )
    log("[2/9] Loading term/axis knowledge...")
    term2axis_df = pd.read_parquet(cfg.TERM2AXIS_PATH)
    if args.drug_link_only:
        log("[3-7/9] Drug-link-only mode: reusing cached term-gene and candidate-target tables...")
        if not term_gene_expansion_path.exists():
            raise FileNotFoundError(
                f"--drug-link-only requires existing term-gene cache: {term_gene_expansion_path}"
            )
        if not candidate_features_path.exists():
            raise FileNotFoundError(
                f"--drug-link-only requires existing candidate targets: {candidate_features_path}"
            )
        expanded_term_gene_df = pd.read_parquet(term_gene_expansion_path)
        scored_targets_df = pd.read_parquet(candidate_features_path)
        region_term_gene_df = _build_cached_region_term_gene_bridge(
            region_df=spatial_region_df,
            expanded_term_gene_df=expanded_term_gene_df,
            scored_targets_df=scored_targets_df,
        )
        region_support_cols = [
            c
            for c in [
                "sample_id",
                "gene_symbol",
                "region_support",
                "local_target_support",
                "adjacency_conditioned_support",
                "spatial_confidence",
            ]
            if c in scored_targets_df.columns
        ]
        region_support_df = (
            scored_targets_df[region_support_cols].drop_duplicates()
            if region_support_cols
            else pd.DataFrame()
        )
        log(
            (
                f"[3-7/9] Loaded {len(expanded_term_gene_df)} term-gene rows and "
                f"{len(scored_targets_df)} target rows from cache."
            )
        )
        log(
            (
                f"[3-7/9] Rebuilt {len(region_term_gene_df)} cached region-term-gene rows for "
                "spatial chain export."
            )
        )
    else:
        term_table_df = pd.read_parquet(cfg.TERM_TABLE_PATH)
        target_table_df = load_ot_target_table(cfg.OT_TARGET_DIR)
        log("[3/9] Building Reactome term->gene map...")
        reactome_map_df = build_reactome_term_gene_map(
            term_table_df=term_table_df,
            ot_evidence_reactome_dir=cfg.OT_EVIDENCE_REACTOME_DIR,
            target_table_df=target_table_df,
        )
        log("[4/9] Expanding top terms to genes...")
        from therapeutics.reference_nomination import online_reference, reference_expansion

        scoring_context = (
            json.loads(args.scoring_context.read_text()) if args.scoring_context else {}
        )
        reference = None
        if len(sample_df) == 1 and scoring_context:
            first = sample_df.iloc[0]
            reference = online_reference(scoring_context, first.sample_id, first.term_scores)
        if reference is not None:
            expanded_term_gene_df = reference_expansion(
                first.sample_id, first.term_scores, reference
            )
        else:
            expanded_term_gene_df = expand_terms_to_genes_for_samples(
                sample_df=sample_df,
                reactome_map_df=reactome_map_df,
                top_k_terms=cfg.TOP_K_TERMS,
                min_term_score=cfg.MIN_TERM_SCORE,
            )
        expanded_term_gene_df.to_parquet(term_gene_expansion_path, index=False)
        region_term_gene_df = expand_terms_to_genes_for_regions(
            region_df=spatial_region_df,
            reactome_map_df=reactome_map_df,
            min_term_score=cfg.MIN_TERM_SCORE,
        )
        log("[5/9] Loading OmniPath LR references...")
        lr_pairs_df = load_or_build_omnipath_lr_pairs(
            intercell_path=omnipath_intercell_path,
            interactions_path=omnipath_interactions_path,
            cache_path=omnipath_lr_cache_path,
        )
        log(f"[5b/9] Loaded {len(lr_pairs_df)} ligand-receptor pairs")
        log("[6/9] Loading Open Targets tables...")
        genes = set(expanded_term_gene_df["gene_symbol"])
        ot_overall_df = load_ot_overall_associations(cfg.OT_ASSOC_OVERALL_DIR, genes)
        ot_datasource_df = load_ot_datasource_associations(cfg.OT_ASSOC_DATASOURCE_DIR, genes)
        ot_cgc_df = load_ot_cgc_evidence(cfg.OT_EVIDENCE_CGC_DIR)
        ot_clinical_df = load_ot_clinical_precedence_evidence(cfg.OT_EVIDENCE_CLINICAL_DIR)
        ot_biomarker_df = load_ot_biomarker_evidence(cfg.OT_EVIDENCE_BIOMARKER_DIR)
        ot_clinical_context_df = load_ot_clinical_precedence_context_evidence(
            cfg.OT_EVIDENCE_CLINICAL_DIR
        )
        ot_biomarker_context_df = load_ot_biomarker_context_evidence(cfg.OT_EVIDENCE_BIOMARKER_DIR)
        log("[7/9] Computing target score components...")
        term_support_df = compute_term_support(expanded_term_gene_df)
        axis_support_df = compute_axis_support(sample_df, expanded_term_gene_df, term2axis_df, cfg)
        region_support_df = compute_spatial_target_metrics(
            region_term_gene_df=region_term_gene_df,
            region_df=spatial_region_df,
            edge_df=spatial_edge_df,
            cfg=cfg,
        )
        lr_support_df = compute_lr_support(
            region_term_gene_df=region_term_gene_df,
            edge_df=spatial_edge_df,
            lr_pairs_df=lr_pairs_df,
            cfg=cfg,
        )
        candidate_gene_df = expanded_term_gene_df[["sample_id", "gene_symbol"]].drop_duplicates()
        candidate_gene_df["cancer_type"] = candidate_gene_df["sample_id"].map(cancer_type_map)
        ot_support_df = compute_ot_support(
            candidate_gene_df=candidate_gene_df,
            ot_overall_df=ot_overall_df,
            ot_datasource_df=ot_datasource_df,
            sample_df=sample_df,
            cfg=cfg,
        )
        clinical_proxy_df = compute_clinical_proxy(
            candidate_gene_df=candidate_gene_df,
            cgc_df=ot_cgc_df,
            clinical_df=ot_clinical_df,
            biomarker_df=ot_biomarker_df,
            cfg=cfg,
            sample_df=sample_df,
            clinical_context_df=ot_clinical_context_df,
            biomarker_context_df=ot_biomarker_context_df,
        )
        scored_targets_df = score_targets(
            term_support_df=term_support_df,
            axis_support_df=axis_support_df,
            region_support_df=region_support_df,
            lr_support_df=lr_support_df,
            ot_support_df=ot_support_df,
            clinical_proxy_df=clinical_proxy_df,
            cfg=cfg,
        )
        before_filter = len(scored_targets_df)
        scored_targets_df = filter_housekeeping_targets(scored_targets_df, cfg)
        removed = before_filter - len(scored_targets_df)
        if removed > 0:
            log(
                f"[7b/9] Filtered {removed} housekeeping-like targets from {before_filter} candidates"
            )
        scored_targets_df.to_parquet(candidate_features_path, index=False)
    top_targets_df = select_top_targets(scored_targets_df, cfg)
    sample_context_cols = sample_df[["sample_id", "cancer_type", "disease_name"]].drop_duplicates(
        subset=["sample_id"], keep="first"
    )
    top_targets_df = top_targets_df.merge(sample_context_cols, on="sample_id", how="left")
    log("[8/9] Loading DGIdb/OpenTargets and attaching optional drug candidates...")
    dgidb_tables = load_dgidb_tables(
        genes_path=cfg.DGIDB_GENES_PATH,
        drugs_path=cfg.DGIDB_DRUGS_PATH,
        interactions_path=cfg.DGIDB_INTERACTIONS_PATH,
        categories_path=cfg.DGIDB_CATEGORIES_PATH,
    )
    ot_drug_candidates = pd.concat(
        [
            load_ot_drug_moa_candidates(cfg.OT_DRUG_MOA_DIR),
            load_ot_clinical_drug_candidates(cfg.OT_EVIDENCE_CLINICAL_DIR),
            load_ot_biomarker_drug_candidates(cfg.OT_EVIDENCE_BIOMARKER_DIR),
        ],
        axis=0,
        ignore_index=True,
        sort=False,
    )
    log(
        (
            f"[8/9] Loaded {len(ot_drug_candidates)} OpenTargets drug candidate rows before "
            "target filtering."
        )
    )
    fda_approved_drug_names = load_fda_approved_drug_names(cfg.DRUG_FDA_DIR)
    target_drugs_df = attach_drug_candidates(
        top_targets_df=top_targets_df,
        dgidb_tables=dgidb_tables,
        min_target_score=cfg.MIN_TARGET_SCORE_FOR_DRUG_LOOKUP,
        top_k_drugs_per_target=cfg.TOP_K_DRUGS_PER_TARGET,
        ot_drug_candidates=ot_drug_candidates,
        fda_approved_drug_names=fda_approved_drug_names,
    )
    target_drugs_df.to_parquet(candidate_drugs_path, index=False)
    log(f"[8/9] Saved {len(target_drugs_df)} context-aware drug candidate rows.")
    log("[8b/9] Building explicit sample-level evidence chains...")
    evidence_chains_df = build_sample_tx_evidence_chains(
        sample_df=sample_df,
        top_targets_df=top_targets_df,
        target_drugs_df=target_drugs_df,
        expanded_term_gene_df=expanded_term_gene_df,
        region_term_gene_df=region_term_gene_df,
        region_support_df=region_support_df,
        term2axis_df=term2axis_df,
    )
    evidence_chains_df.to_parquet(evidence_chains_path, index=False)
    log(f"[8b/9] Saved {len(evidence_chains_df)} evidence-chain rows.")
    log("[9/9] Exporting lightweight therapeutic hypotheses...")
    export_therapeutic_hypotheses(
        sample_df=sample_df,
        top_targets_df=top_targets_df,
        target_drugs_df=target_drugs_df,
        out_path=hypothesis_jsonl_path,
        cfg=cfg,
    )
    log("Done.")
    log(f"Targets saved to: {candidate_features_path}")
    log(f"Drug lookup saved to: {candidate_drugs_path}")
    log(f"Evidence chains saved to: {evidence_chains_path}")
    log(f"Hypotheses saved to: {hypothesis_jsonl_path}")


if __name__ == "__main__":
    main()
