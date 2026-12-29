import numpy as np
import pandas as pd

SOURCE_SHA256 = {
    "build_pcep_txgame_evidence_chains.py": "765ee4e6e5e35f86315f3b64d9e3f4a089ba83b73c18f056c02707819d61270f",
    "rank_ecology_therapeutic_hypotheses.py": "1f7f3249800c97983910c325dd9a0a14ef8dd4c35cf9c6c9fa0574c2e4e7f54d",
}
STABLE_PCEPS = [
    "PC1",
    "PC2",
    "PC3",
    "PC4",
    "PC5",
    "PC6",
    "PC7",
    "PC8",
    "PC9",
    "PC11",
    "PC13",
    "PC14",
    "PC15",
    "PC16",
    "PC17",
    "PC18",
    "PC19",
]
ZCOLS = [f"{x}_z" for x in STABLE_PCEPS]
PAIR = ["cancer_type", "disease_name", "gene_symbol", "drug_name"]


def prospective_target_retrieval(state, identity, term_gene_pairs):
    from therapeutics.target_scorer import compute_term_support

    ident = identity.copy()
    ident["identity_pole"] = np.where(
        ident.signed_loading_sum > 0,
        "positive",
        np.where(ident.signed_loading_sum < 0, "negative", "neutral"),
    )
    rows = []
    dominant = sorted(state["stable_pcep_z"].items(), key=lambda kv: abs(kv[1]), reverse=True)[:3]
    for pcep, z in dominant:
        pole = "positive" if z > 0 else "negative" if z < 0 else "neutral"
        if pole == "neutral":
            continue
        subset = ident[(ident.formal_pcep_id == pcep) & (ident.identity_pole == pole)]
        subset = subset.sort_values("term_loading_energy", ascending=False).head(5)
        for _, t in subset.iterrows():
            rows.append(
                {
                    "sample_id": state["sample_id"],
                    "term_id": t.term_id,
                    "dominant_pcep_id": pcep,
                    "dominant_ecological_role": t.dominant_role,
                    "ecological_state_support": abs(z) * float(t.term_loading_energy),
                }
            )
    local = pd.DataFrame(rows)
    if local.empty:
        raise ValueError("No nonzero prospective ecological retrieval seed")
    seed = local.groupby(["sample_id", "term_id"], as_index=False, sort=False).agg(
        ecology_retrieval_support=("ecological_state_support", "sum")
    )
    mx = seed.groupby("sample_id").ecology_retrieval_support.transform("max")
    seed["ecology_retrieval_score"] = np.where(mx > 0, seed.ecology_retrieval_support / mx, 0.0)
    seed = seed.sort_values(
        ["sample_id", "ecology_retrieval_score", "ecology_retrieval_support", "term_id"],
        ascending=[True, False, False, True],
    ).head(15)
    pairs = term_gene_pairs[["term_id", "gene_symbol"]].drop_duplicates()
    exp = seed.merge(pairs, on="term_id", how="inner", validate="many_to_many")
    exp = exp.sort_values(["sample_id", "term_id", "gene_symbol"]).drop_duplicates(
        ["sample_id", "term_id", "gene_symbol"]
    )
    exp["term_score"] = exp["ecology_retrieval_score"]
    exp["term_gene_support"] = exp["ecology_retrieval_score"]
    targets = compute_term_support(exp)
    mx = targets.groupby("sample_id").term_support.transform("max")
    targets["ecology_target_retrieval_score"] = np.where(mx > 0, targets.term_support / mx, 0.0)
    return (seed, exp, targets)


def normalize_term_id(x):
    if pd.isna(x):
        return None
    return str(x).strip()


def normalize_axis(x):
    if pd.isna(x):
        return None
    s = str(x).strip()
    return s if s else None


def build_distributed_alignment(
    ecology, identity, matched_patients, chain_terms, chain_axes, score_columns=None
):
    columns = ZCOLS if score_columns is None else list(score_columns)
    eco = ecology[ecology["patient_id"].isin(matched_patients)][["patient_id"] + columns].copy()
    zlong = eco.melt(
        id_vars=["patient_id"], value_vars=columns, var_name="feature", value_name="pcep_z"
    )
    zlong["candidate_program"] = zlong["feature"].str.replace("_z", "", regex=False)
    ident = identity.copy()
    ident["term_id"] = ident["term_id"].map(normalize_term_id)
    ident["axis_name"] = ident["axis_name"].map(normalize_axis)
    ident["signed_loading_sum"] = pd.to_numeric(
        ident["signed_loading_sum"], errors="coerce"
    ).fillna(0.0)
    ident["term_loading_energy"] = pd.to_numeric(
        ident["term_loading_energy"], errors="coerce"
    ).fillna(0.0)
    term_ident = ident[ident["term_id"].isin(chain_terms)][
        [
            "candidate_program",
            "formal_pcep_id",
            "term_id",
            "dominant_role",
            "signed_loading_sum",
            "term_loading_energy",
        ]
    ].copy()
    term = zlong.merge(term_ident, on="candidate_program", how="inner")
    term["signed_component"] = term["pcep_z"] * term["signed_loading_sum"]
    term["abs_signed_component"] = term["signed_component"].abs()
    term["energy_component"] = term["pcep_z"].abs() * term["term_loading_energy"]
    term_group = term.groupby(["patient_id", "term_id"], as_index=False).agg(
        pcep_term_alignment_signed=("signed_component", "sum"),
        pcep_term_alignment_abs=("abs_signed_component", "sum"),
        pcep_term_support_energy=("energy_component", "sum"),
        pcep_term_contributing_programs=("candidate_program", "nunique"),
    )
    term_group["pcep_term_alignment_fraction"] = term_group["pcep_term_alignment_signed"] / (
        term_group["pcep_term_alignment_abs"] + 1e-12
    )
    top_term = (
        term.sort_values("abs_signed_component", ascending=False)
        .drop_duplicates(["patient_id", "term_id"], keep="first")[
            [
                "patient_id",
                "term_id",
                "candidate_program",
                "formal_pcep_id",
                "dominant_role",
                "signed_component",
                "abs_signed_component",
            ]
        ]
        .rename(
            columns={
                "candidate_program": "pcep_term_top_program",
                "formal_pcep_id": "pcep_term_top_id",
                "dominant_role": "pcep_term_top_role",
                "signed_component": "pcep_term_top_signed_component",
                "abs_signed_component": "pcep_term_top_abs_component",
            }
        )
    )
    term_group = term_group.merge(
        top_term, on=["patient_id", "term_id"], how="left", validate="one_to_one"
    )
    axis_ident = (
        ident[ident["axis_name"].isin(chain_axes)]
        .groupby(["candidate_program", "formal_pcep_id", "axis_name"], as_index=False)
        .agg(
            axis_signed_loading_mean=("signed_loading_sum", "mean"),
            axis_energy_mean=("term_loading_energy", "mean"),
        )
    )
    axis = zlong.merge(axis_ident, on="candidate_program", how="inner")
    axis["signed_component"] = axis["pcep_z"] * axis["axis_signed_loading_mean"]
    axis["abs_signed_component"] = axis["signed_component"].abs()
    axis["energy_component"] = axis["pcep_z"].abs() * axis["axis_energy_mean"]
    axis_group = axis.groupby(["patient_id", "axis_name"], as_index=False).agg(
        pcep_axis_alignment_signed=("signed_component", "sum"),
        pcep_axis_alignment_abs=("abs_signed_component", "sum"),
        pcep_axis_support_energy=("energy_component", "sum"),
        pcep_axis_contributing_programs=("candidate_program", "nunique"),
    )
    axis_group["pcep_axis_alignment_fraction"] = axis_group["pcep_axis_alignment_signed"] / (
        axis_group["pcep_axis_alignment_abs"] + 1e-12
    )
    top_axis = (
        axis.sort_values("abs_signed_component", ascending=False)
        .drop_duplicates(["patient_id", "axis_name"], keep="first")[
            [
                "patient_id",
                "axis_name",
                "candidate_program",
                "formal_pcep_id",
                "signed_component",
                "abs_signed_component",
            ]
        ]
        .rename(
            columns={
                "candidate_program": "pcep_axis_top_program",
                "formal_pcep_id": "pcep_axis_top_id",
                "signed_component": "pcep_axis_top_signed_component",
                "abs_signed_component": "pcep_axis_top_abs_component",
            }
        )
    )
    axis_group = axis_group.merge(
        top_axis, on=["patient_id", "axis_name"], how="left", validate="one_to_one"
    )
    return (term_group, axis_group)


def source_ablation_state(ev):
    ev = ev[ev["context_compatible"].fillna(False).astype(bool)].copy()
    for c in [
        "cancer_type",
        "disease_name",
        "gene_symbol",
        "drug_name",
        "knowledge_source",
        "evidence_tier",
    ]:
        ev[c] = ev[c].fillna("").astype(str).str.strip()
    ev["gene_symbol"] = ev["gene_symbol"].str.upper()
    ev["indication_approved"] = ev["indication_approved"].fillna(False).astype(bool)
    TIER_RANK = {"Tier 1A": 5, "Tier 2": 4, "Tier 3": 3, "Tier 4": 2, "Tier 5": 1}
    RANK_TIER = {v: k for (k, v) in TIER_RANK.items()}
    ev["tier_rank"] = ev["evidence_tier"].map(TIER_RANK).fillna(0).astype(int)
    PAIR = ["cancer_type", "disease_name", "gene_symbol", "drug_name"]
    source_state = ev.groupby(PAIR + ["knowledge_source"], as_index=False).agg(
        source_max_tier_rank=("tier_rank", "max"),
        source_has_explicit_approval=("indication_approved", "max"),
        source_evidence_row_count=("evidence_tier", "size"),
    )
    pair_stats = source_state.groupby(PAIR, as_index=False).agg(
        evidence_source_count=("knowledge_source", "nunique"),
        explicit_approval_source_count=("source_has_explicit_approval", "sum"),
        baseline_best_tier_rank=("source_max_tier_rank", "max"),
        compatible_evidence_row_count=("source_evidence_row_count", "sum"),
    )
    tmp = source_state.sort_values(
        PAIR + ["source_max_tier_rank", "knowledge_source"],
        ascending=[True, True, True, True, False, True],
    ).copy()
    tmp["_source_order"] = tmp.groupby(PAIR).cumcount()
    second = tmp[tmp["_source_order"] == 1][PAIR + ["source_max_tier_rank"]].rename(
        columns={"source_max_tier_rank": "counterfactual_worst_tier_rank"}
    )
    pair_stats = pair_stats.merge(second, on=PAIR, how="left", validate="one_to_one")
    pair_stats["counterfactual_worst_tier_rank"] = (
        pair_stats["counterfactual_worst_tier_rank"].fillna(0).astype(int)
    )
    pair_stats["evidence_source_loo_survival"] = np.where(
        pair_stats["evidence_source_count"] >= 2, 1.0, 0.0
    )
    n_src = pair_stats["evidence_source_count"].astype(float)
    n_app = pair_stats["explicit_approval_source_count"].astype(float)
    pair_stats["approval_source_loo_survival"] = np.where(
        n_app <= 0,
        0.0,
        np.where(n_app >= 2, 1.0, np.maximum(n_src - 1.0, 0.0) / np.maximum(n_src, 1.0)),
    )
    pair_stats["baseline_best_evidence_tier"] = (
        pair_stats["baseline_best_tier_rank"].map(RANK_TIER).fillna("UNRESOLVED")
    )
    pair_stats["counterfactual_worst_evidence_tier"] = (
        pair_stats["counterfactual_worst_tier_rank"]
        .map(RANK_TIER)
        .fillna("NO_EVIDENCE_AFTER_SOURCE_REMOVAL")
    )

    def robustness_class(row):
        n = int(row.evidence_source_count)
        a = int(row.explicit_approval_source_count)
        if a >= 2:
            return "multisource_explicit_approval_robust"
        if a == 1 and n >= 2:
            return "explicit_approval_source_fragile"
        if a == 1:
            return "single_source_explicit_approval"
        if n >= 2:
            return "multisource_evidence_no_explicit_approval"
        return "single_source_evidence_no_explicit_approval"

    pair_stats["counterfactual_robustness_class"] = [
        robustness_class(r) for r in pair_stats.itertuples(index=False)
    ]
    return pair_stats


def rank_frozen_chains(chains, pair_stats):
    ranked = chains.merge(pair_stats, on=PAIR, how="left", validate="many_to_one")
    if ranked["baseline_best_tier_rank"].isna().any():
        raise RuntimeError("Counterfactual pair state missing for one or more patient candidates.")
    ranked["explicit_approval_ranking_gate"] = (
        ranked["has_explicit_context_approval"].fillna(False).astype(bool)
    )
    derived_gate = ranked["explicit_approval_source_count"] > 0
    gate_mismatch = int((ranked["explicit_approval_ranking_gate"] != derived_gate).sum())
    if gate_mismatch:
        raise RuntimeError("Explicit approval semantics mismatch.")
    ranked["therapeutic_hypothesis_status"] = np.where(
        ranked["explicit_approval_ranking_gate"],
        "explicit_indication_approved_hypothesis",
        "evidence_supported_exploratory_hypothesis",
    )
    ranked["final_reportability_status"] = "DEFERRED_TO_CASE_BUNDLE_REPORTABILITY"
    ranked["is_treatment_recommendation"] = False
    ranked["recommendation_status"] = "not_a_treatment_recommendation"
    ranked = ranked.sort_values(
        [
            "sample_id",
            "explicit_approval_ranking_gate",
            "baseline_best_tier_rank",
            "counterfactual_worst_tier_rank",
            "approval_source_loo_survival",
            "ecology_target_retrieval_score",
            "evidence_source_count",
            "gene_symbol",
            "drug_name",
        ],
        ascending=[True, False, False, False, False, False, False, True, True],
    ).reset_index(drop=True)
    ranked["ecology_therapeutic_rank"] = ranked.groupby("sample_id").cumcount() + 1
    ranked["ranking_rule"] = (
        "EXPLICIT_APPROVAL>EVIDENCE_TIER>LOO_WORST_TIER>APPROVAL_LOO_SURVIVAL>ECOLOGY_TARGET_RELEVANCE>EVIDENCE_SOURCE_COUNT"
    )
    ranked["explicit_approved_rank"] = pd.Series(pd.NA, index=ranked.index, dtype="Int64")
    mask = ranked["explicit_approval_ranking_gate"]
    ranked.loc[mask, "explicit_approved_rank"] = (
        ranked.loc[mask].groupby("sample_id").cumcount() + 1
    )
    return ranked
