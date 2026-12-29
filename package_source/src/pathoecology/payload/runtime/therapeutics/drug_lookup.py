from __future__ import annotations

import re
from typing import Any, Optional

import numpy as np
import pandas as pd

from .config import TherapeuticsConfig
from .dgidb_loader import DGIdbTables
from .fda_loader import normalize_drug_key
from .report_contract import (
    clinical_maturity_from_tier,
    evidence_tier_rank,
    infer_cancer_context_details,
    infer_evidence_tier,
    infer_reportable_status,
    reportable_status_rank,
)

_NON_DISPLAY_DRUG_RE = re.compile(
    "(compound|pmid|probe|research|toxin)|(^\\s*chembl[:\\s-]*\\d+\\s*$)", flags=re.I
)


def _is_displayable_drug_name(value: object) -> bool:
    name = str(value or "").strip()
    if not name or name.lower() == "nan":
        return False
    return _NON_DISPLAY_DRUG_RE.search(name) is None


def _compute_drug_score(
    final_target_score: float, interaction_score: float, approved: bool, anti_neoplastic: bool
) -> float:
    bonus = 0.1 if approved else 0.0
    bonus += 0.05 if anti_neoplastic else 0.0
    inter = interaction_score if np.isfinite(interaction_score) else 0.0
    return float(final_target_score + 0.2 * inter + bonus)


def attach_drug_candidates(
    top_targets_df: pd.DataFrame,
    dgidb_tables: DGIdbTables,
    min_target_score: float,
    top_k_drugs_per_target: int,
    ot_drug_candidates: Optional[pd.DataFrame] = None,
    fda_approved_drug_names: Optional[set[str]] = None,
    cfg: Optional[TherapeuticsConfig] = None,
) -> pd.DataFrame:
    columns = [
        "sample_id",
        "gene_symbol",
        "cancer_type",
        "disease_name",
        "drug_name",
        "interaction_type",
        "source_db",
        "disease_context",
        "normalized_cancer_type",
        "sample_molecular_context",
        "matched_disease_name",
        "matched_disease_family",
        "matched_molecular_context",
        "cancer_context_score",
        "cancer_context_gate",
        "interaction_score",
        "approved",
        "drug_approved",
        "indication_approved",
        "approval_scope",
        "anti_neoplastic",
        "final_target_score",
        "mechanism_confidence",
        "spatial_confidence",
        "clinical_confidence",
        "overall_confidence",
        "indication_compatible",
        "evidence_tier",
        "clinical_maturity",
        "reportable_status",
        "gate_decision",
        "ranking_eligible",
        "evidence_row_count",
        "compatible_evidence_count",
        "contradictory_evidence_count",
        "drug_score",
    ]
    if top_targets_df.empty:
        return pd.DataFrame(columns=columns)
    candidates = top_targets_df.copy()
    for col, default in {
        "cancer_type": "",
        "disease_name": "",
        "mechanism_confidence": 0.0,
        "spatial_confidence": 0.0,
        "clinical_confidence": 0.0,
        "overall_confidence": 0.0,
    }.items():
        if col not in candidates.columns:
            candidates[col] = default
    candidates = candidates[candidates["final_target_score"] >= min_target_score].copy()
    if candidates.empty:
        return pd.DataFrame(columns=columns)
    frames = []
    if not dgidb_tables.interactions.empty:
        frames.append(dgidb_tables.interactions.copy())
    if ot_drug_candidates is not None and (not ot_drug_candidates.empty):
        frames.append(ot_drug_candidates.copy())
    if not frames:
        return pd.DataFrame(columns=columns)
    interactions = pd.concat(frames, axis=0, ignore_index=True, sort=False)
    if "approval_scope" not in interactions.columns:
        interactions["approval_scope"] = ""
    for col in [
        "drug_name",
        "interaction_type",
        "source_db",
        "disease_context",
        "interaction_score",
        "approved",
        "anti_neoplastic",
    ]:
        if col not in interactions.columns:
            interactions[col] = False if col in {"approved", "anti_neoplastic"} else ""

    def as_bool(v: Any) -> bool:
        if isinstance(v, (bool, np.bool_)):
            return bool(v)
        if pd.isna(v):
            return False
        if isinstance(v, (int, float, np.integer, np.floating)):
            return bool(v)
        return str(v).strip().lower() in {"1", "true", "yes", "y", "approved"}

    interactions["gene_symbol"] = interactions["gene_symbol"].astype(str).str.upper()
    candidates["gene_symbol"] = candidates["gene_symbol"].astype(str).str.upper()
    interactions["_disease_context_list"] = (
        interactions["disease_context"]
        .fillna("")
        .astype(str)
        .map(lambda x: [z.strip() for z in x.split(";") if z.strip()] or [""])
    )
    interactions = interactions.explode("_disease_context_list", ignore_index=True)
    interactions["disease_context"] = (
        interactions["_disease_context_list"].fillna("").astype(str).str.strip()
    )
    interactions.drop(columns=["_disease_context_list"], inplace=True)
    dedup_cols = [
        c
        for c in [
            "gene_symbol",
            "drug_name",
            "interaction_type",
            "source_db",
            "disease_context",
            "approved",
            "anti_neoplastic",
            "approval_scope",
        ]
        if c in interactions.columns
    ]
    interactions = (
        interactions.sort_values("interaction_score", ascending=False)
        .drop_duplicates(subset=dedup_cols, keep="first")
        .reset_index(drop=True)
    )
    merged = candidates.merge(
        interactions, on="gene_symbol", how="left", suffixes=("_target", "_drug")
    )
    merged.dropna(subset=["drug_name"], inplace=True)
    if merged.empty:
        return pd.DataFrame(columns=columns)
    merged["interaction_score"] = pd.to_numeric(
        merged["interaction_score"], errors="coerce"
    ).fillna(0.0)
    merged["approved"] = merged["approved"].map(as_bool)
    merged["anti_neoplastic"] = merged["anti_neoplastic"].map(as_bool)
    for col in ["approval_scope", "interaction_type", "source_db", "disease_context"]:
        merged[col] = merged[col].fillna("").astype(str)
    merged = merged[merged["drug_name"].map(_is_displayable_drug_name)].copy()
    if merged.empty:
        return pd.DataFrame(columns=columns)
    source_approved = merged["approved"].copy()
    merged["_source_indication_approved"] = source_approved & merged["approval_scope"].eq(
        "indication_specific"
    )
    merged["drug_approved"] = source_approved
    if fda_approved_drug_names:
        fda_hits = merged["drug_name"].map(normalize_drug_key).isin(fda_approved_drug_names)
        merged.loc[fda_hits, "drug_approved"] = True
        merged.loc[fda_hits, "approved"] = True
        merged.loc[fda_hits, "source_db"] = merged.loc[fda_hits, "source_db"].map(
            lambda x: x
            if "Drugs@FDA" in str(x)
            else str(x) + "; Drugs@FDA"
            if str(x)
            else "Drugs@FDA"
        )
    details = merged.apply(
        lambda row: infer_cancer_context_details(
            row.get("cancer_type"),
            row.get("disease_name"),
            row.get("disease_context"),
            row.get("anti_neoplastic"),
            row.get("drug_approved"),
        ),
        axis=1,
    )
    context_df = pd.DataFrame(list(details))
    overlap = [c for c in context_df.columns if c in merged.columns]
    if overlap:
        merged = merged.drop(columns=overlap, errors="ignore")
    merged = pd.concat([merged.reset_index(drop=True), context_df.reset_index(drop=True)], axis=1)
    merged["indication_compatible"] = merged["match_level"].astype(str)
    merged["indication_approved"] = merged["_source_indication_approved"] & merged[
        "indication_compatible"
    ].isin(["exact", "related", "partial"])
    merged["evidence_tier"] = merged.apply(
        lambda row: infer_evidence_tier(
            row.get("indication_approved"),
            row.get("anti_neoplastic"),
            row.get("source_db"),
            row.get("interaction_type"),
            row.get("indication_compatible"),
        ),
        axis=1,
    )
    merged["clinical_maturity"] = merged["evidence_tier"].map(clinical_maturity_from_tier)
    merged["reportable_status"] = merged.apply(
        lambda row: infer_reportable_status(
            evidence_tier=row.get("evidence_tier"),
            indication_compatible=row.get("indication_compatible"),
            final_target_score=row.get("final_target_score", 0.0),
            overall_confidence=row.get("overall_confidence", 0.0),
            mechanism_confidence=row.get("mechanism_confidence", 0.0),
            spatial_confidence=row.get("spatial_confidence", 0.0),
            clinical_confidence=row.get("clinical_confidence", 0.0),
        ),
        axis=1,
    )
    merged["reportable_status_rank"] = merged["reportable_status"].map(reportable_status_rank)
    merged["evidence_tier_rank"] = merged["evidence_tier"].map(evidence_tier_rank)
    merged["drug_score"] = merged.apply(
        lambda row: _compute_drug_score(
            row.get("final_target_score", 0.0),
            row.get("interaction_score", 0.0),
            bool(row.get("drug_approved", False)),
            bool(row.get("anti_neoplastic", False)),
        ),
        axis=1,
    )

    def choose_representative(group: pd.DataFrame) -> pd.Series:
        g = group.copy()
        n_rows = len(g)
        compatibility = g["indication_compatible"].fillna("").astype(str)
        n_contradictory = int(compatibility.eq("contradictory").sum())
        n_compatible = int(compatibility.isin(["exact", "related", "partial"]).sum())
        sample_ctx = g["sample_molecular_context"].fillna("").astype(str).iloc[0].strip()
        specific = g[
            g["matched_molecular_context"].fillna("").astype(str).str.strip().ne("")
        ].copy()
        force_exclude = False
        pool = g
        if sample_ctx and (not specific.empty):
            approved_specific = specific[
                specific["_source_indication_approved"].astype(bool)
            ].copy()
            if not approved_specific.empty:
                approved_compatible = approved_specific[
                    approved_specific["indication_compatible"].isin(["exact", "related", "partial"])
                ]
                approved_contradictory = approved_specific[
                    approved_specific["indication_compatible"].eq("contradictory")
                ]
                if not approved_compatible.empty:
                    pool = approved_compatible
                elif not approved_contradictory.empty:
                    pool = approved_contradictory
                    force_exclude = True
                else:
                    pool = approved_specific
            else:
                specific_compatible = specific[
                    specific["indication_compatible"].isin(["exact", "related", "partial"])
                ]
                if not specific_compatible.empty:
                    pool = specific_compatible
                elif specific["indication_compatible"].eq("contradictory").any():
                    pool = specific[specific["indication_compatible"].eq("contradictory")]
                    force_exclude = True
                else:
                    pool = specific
        pool = pool.copy()
        pool.sort_values(
            [
                "reportable_status_rank",
                "evidence_tier_rank",
                "indication_approved",
                "cancer_context_score",
                "interaction_score",
                "drug_score",
            ],
            ascending=[False, False, False, False, False, False],
            inplace=True,
        )
        rep = pool.iloc[0].copy()
        if force_exclude:
            rep["indication_compatible"] = "contradictory"
            rep["cancer_context_score"] = 0.0
            rep["cancer_context_gate"] = (
                "molecular_context_mismatch" if sample_ctx else "context_mismatch"
            )
            rep["indication_approved"] = False
            rep["reportable_status"] = "excluded"
        rep["evidence_row_count"] = int(n_rows)
        rep["compatible_evidence_count"] = int(n_compatible)
        rep["contradictory_evidence_count"] = int(n_contradictory)
        compatibility = str(rep["indication_compatible"]).strip().lower()
        eligible_levels = {"exact", "related", "partial"}
        explicit_indication_approval = (
            bool(rep.get("indication_approved", False))
            and str(rep.get("approval_scope", "")).strip().lower() == "indication_specific"
        )
        rep["ranking_eligible"] = (
            compatibility in eligible_levels
            and explicit_indication_approval
            and (str(rep["reportable_status"]).strip().lower() != "excluded")
        )
        rep["gate_decision"] = "retain" if rep["ranking_eligible"] else "exclude"
        return rep

    reps = []
    for (sample_id, gene_symbol, drug_name), group in merged.groupby(
        ["sample_id", "gene_symbol", "drug_name"], sort=False, dropna=False
    ):
        reps.append(choose_representative(group))
    if not reps:
        return pd.DataFrame(columns=columns)
    merged = pd.DataFrame(reps).reset_index(drop=True)
    grouped = []
    for _, group in merged.groupby(["sample_id", "gene_symbol"], sort=False):
        group = group.sort_values(
            [
                "ranking_eligible",
                "reportable_status_rank",
                "evidence_tier_rank",
                "indication_approved",
                "drug_approved",
                "drug_score",
            ],
            ascending=[False, False, False, False, False, False],
        )
        grouped.append(group.head(top_k_drugs_per_target))
    result = pd.concat(grouped, axis=0, ignore_index=True)
    for col in columns:
        if col not in result.columns:
            result[col] = np.nan
    return result[columns]
