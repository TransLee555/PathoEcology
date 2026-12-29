from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from therapeutics.evidence_rules import (
    SOURCE_SHA256,
    build_distributed_alignment,
    prospective_target_retrieval,
    rank_frozen_chains,
    source_ablation_state,
)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def records(frame):
    return json.loads(frame.to_json(orient="records", double_precision=15))


def open_targets_association(scored):
    code = scored.get("ot_overall_disease_id")
    name = scored.get("ot_overall_disease_name")
    score = scored.get("ot_overall_score")
    if code and name and isinstance(score, (float, int)) and 0 < score <= 1:
        record = {"disease_id": code, "disease_name": name, "context_score": score}
        raw = scored.get("ot_overall_direct_score")
        if isinstance(raw, (int, float)) and 0 < raw <= 1:
            record["direct_score"] = raw
        return record
    return None


def build_payload(
    *, formal_dir: Path, base_dir: Path, formal_root: Path, sample_id: str, cancer_type: str
) -> dict:
    out = formal_dir / "therapeutics"
    out.mkdir(exist_ok=True)
    state_path = formal_dir / "online_pcep_state.json"
    state = json.loads(state_path.read_text())
    if (
        state.get("pcep_status") != "ok"
        or state["sample_id"] != sample_id
        or state["cancer_type"] != cancer_type
    ):
        raise ValueError("Prospective PCEP identity/context/status mismatch")
    paths = {
        n: base_dir / f"{n}.parquet"
        for n in (
            "candidate_target_features",
            "candidate_target_drugs",
            "sample_tx_evidence_chains",
            "term_gene_expansion",
        )
    }
    tables = {k: pd.read_parquet(p) for (k, p) in paths.items()}
    for name, table in tables.items():
        if not table.empty and set(table.sample_id.astype(str)) != {sample_id}:
            raise ValueError(f"Unexpected case in base evidence: {name}")
    chains = tables["sample_tx_evidence_chains"]
    if not chains.empty:
        if set(chains.cancer_type.dropna().astype(str)) != {cancer_type}:
            raise ValueError("Base chain cancer context mismatch")
        if not chains.recommendation_status.eq("not_a_treatment_recommendation").all():
            raise ValueError("Base chain recommendation safety violation")
    if state.get("canonical_pcep_input") in {"A_pre", "B_attention_role_pathway"}:
        from therapeutics.program_alignment import canonical_alignment_inputs

        (eco, identity, score_columns, alignment_provenance) = canonical_alignment_inputs(state)
        identity_path = out / "canonical_PCEP_term_identity.csv"
        identity.to_csv(identity_path, index=False)
    else:
        identity_path = (
            formal_root
            / "training/pcep_program_identity/01_locked_identity_atlas/stable_PCEP_term_level_identity.csv"
        )
        identity = pd.read_csv(identity_path)
        eco = pd.DataFrame(
            [
                {
                    "patient_id": state["patient_id"],
                    **{
                        k.replace("PCEP-", "PC") + "_z": v
                        for (k, v) in state["stable_pcep_z"].items()
                    },
                }
            ]
        )
        score_columns = None
        alignment_provenance = {"mode": "legacy_frozen_alignment", "legacy_identity_used": True}
    (terms, axes) = build_distributed_alignment(
        eco,
        identity,
        {state["patient_id"]},
        set(chains.term_id),
        set(chains.axis_name),
        score_columns=score_columns,
    )
    annotated = (
        chains.assign(patient_id=state["patient_id"])
        .merge(terms, on=["patient_id", "term_id"], how="left", validate="many_to_one")
        .merge(axes, on=["patient_id", "axis_name"], how="left", validate="many_to_one")
    )
    pd.testing.assert_frame_equal(
        annotated[chains.columns].reset_index(drop=True), chains.reset_index(drop=True)
    )
    annotated.to_parquet(out / "pcep_annotated_base_evidence_chains.parquet", index=False)
    terms.to_parquet(out / "pcep_term_alignment.parquet", index=False)
    axes.to_parquet(out / "pcep_axis_alignment.parquet", index=False)
    drugs = tables["candidate_target_drugs"]
    ranked_drugs = pd.DataFrame()
    if not drugs.empty:
        required = {
            "ranking_eligible",
            "indication_compatible",
            "reportable_status",
            "gate_decision",
            "indication_approved",
        }
        missing = required - set(drugs.columns)
        if missing:
            raise ValueError(
                "Frozen prospective drug retrieval contract missing fields: "
                + ", ".join(sorted(missing))
            )
        eligible = drugs[
            drugs.ranking_eligible.eq(True)
            & drugs.indication_compatible.eq(True)
            & ~drugs.gate_decision.astype(str).str.contains("exclude|block|fail", case=False)
        ].copy()
        from therapeutics.report_contract import is_reportable_drug

        eligible = eligible.loc[
            pd.Series(
                [is_reportable_drug(r) for r in records(eligible)], index=eligible.index, dtype=bool
            )
        ].copy()
        repo = Path(__file__).resolve().parents[1]
        static_paths = [
            repo / "vendor/PLM/pathways/term_gene_set.parquet",
            formal_root
            / "training/pcep_downstream/06_ecology_target_retrieval/canonical_reactome_term_gene_map.parquet",
        ]
        pairs = pd.concat(
            [pd.read_parquet(p)[["term_id", "gene_symbol"]] for p in static_paths],
            ignore_index=True,
        )
        pairs["term_id"] = pairs.term_id.fillna("").astype(str).str.strip()
        pairs["gene_symbol"] = pairs.gene_symbol.fillna("").astype(str).str.strip().str.upper()
        pairs = pairs[pairs.gene_symbol.ne("")].drop_duplicates()
        (seed, expansion, relevance) = prospective_target_retrieval(state, identity, pairs)
        seed.to_parquet(out / "ecology_retrieval_seed.parquet", index=False)
        expansion.to_parquet(out / "ecology_term_gene_expansion.parquet", index=False)
        relevance.to_parquet(out / "ecology_target_retrieval.parquet", index=False)
        eligible = eligible.merge(
            relevance[["sample_id", "gene_symbol", "ecology_target_retrieval_score"]],
            on=["sample_id", "gene_symbol"],
            how="inner",
            validate="many_to_one",
        )
        eligible["has_explicit_context_approval"] = eligible.indication_approved.eq(True)
        evidence_path = (
            formal_root
            / "training/pcep_downstream/08_contextual_target_drug_evidence/broad_context_target_drug_evidence_rows.parquet"
        )
        ev = pd.read_parquet(evidence_path)
        ev = ev[ev.cancer_type.eq(cancer_type)]
        if not eligible.empty:
            ranked_drugs = rank_frozen_chains(eligible, source_ablation_state(ev))
        ranked_drugs.to_parquet(out / "ecology_ranked_drug_evidence.parquet", index=False)
    targets = tables["candidate_target_features"]
    if not targets.empty:
        targets = targets.sort_values("final_target_score", ascending=False, kind="stable")
    hypothesis_path = base_dir / "therapeutic_hypothesis.jsonl"
    base_hypotheses = [json.loads(s) for s in hypothesis_path.read_text().splitlines() if s.strip()]
    if len(base_hypotheses) != 1 or base_hypotheses[0].get("sample_id") != sample_id:
        raise ValueError("Expected exactly one prospective base hypothesis")
    displayed = base_hypotheses[0].get("top_targets", [])
    target_evidence = []
    for rank, target in enumerate(displayed, 1):
        gene = target.get("gene_symbol")
        if gene not in set(targets.gene_symbol):
            raise ValueError("Base hypothesis target missing from candidate table")
        support = annotated[annotated.gene_symbol.eq(gene)]
        row = records(support.head(1))[0] if len(support) else {}
        global_support = tables["term_gene_expansion"]
        global_support = global_support[global_support.gene_symbol.eq(gene)]
        reference_evidence = {}
        if not global_support.empty:
            anchor_sort = (
                "term_gene_support" if "reference_event" in global_support else "term_score"
            )
            global_support = global_support.sort_values(anchor_sort, ascending=False, kind="stable")
            anchor = records(global_support.head(1))[0]
            reference_evidence = {
                k: v
                for (k, v) in anchor.items()
                if k.startswith("reference_") or k == "within_slide_rank"
            }
            anchored = support[support.term_id.eq(anchor["term_id"])]
            row = (
                records(anchored.head(1))[0]
                if len(anchored)
                else {
                    **row,
                    "term_id": anchor["term_id"],
                    "term_name": anchor.get("term_name") or anchor["term_id"],
                }
            )
        source = row.get("term_gene_source")
        scored = records(targets[targets.gene_symbol.eq(gene)].head(1))[0]
        target_evidence.append(
            {
                "rank": rank,
                "rank_scope": "base_target_hypotheses",
                "target": gene,
                "drug": None,
                "hypothesis_status": "target_only",
                "evidence_tier": row.get("evidence_tier"),
                "clinical_maturity": row.get("clinical_maturity"),
                "final_target_score": target.get("final_target_score"),
                "ranking_evidence": {
                    k: scored.get(k)
                    for k in (
                        "term_support",
                        "axis_support",
                        "final_target_score",
                        "global_term_anchor",
                        "spatial_ranking_contribution",
                        "external_ranking_contribution",
                        "target_nomination_contract",
                    )
                },
                "ecology_target_relevance": None,
                "explicit_indication_approval": False,
                "indication_compatibility": "not_applicable_no_drug",
                "reportable_status": None,
                "gate_decision": "global_term_anchored"
                if scored.get("global_term_anchor")
                else "anchor_unverified",
                "ranking_eligible": bool(scored.get("global_term_anchor", False)),
                "downstream_chain_qualification": {
                    k: row.get(k)
                    for k in ("reportable_status", "gate_decision", "ranking_eligible", "drug_name")
                },
                "mechanistic_provenance": {
                    **reference_evidence,
                    "pcep": row.get("pcep_term_top_id"),
                    "term_id": row.get("term_id"),
                    "term_name": row.get("term_name"),
                    "ecological_role": row.get("pcep_term_top_role"),
                    "alignment_signed": row.get("pcep_term_alignment_signed"),
                },
                "therapeutic_evidence": {
                    "best_knowledge_source": source,
                    "open_targets_association": open_targets_association(scored),
                    "drug_evidence_available": False,
                },
                "counterfactual_evidence_audit": {
                    "fragility_class": "single_source_target_evidence"
                    if source and "|" not in source
                    else "target_source_audit_unresolved",
                    "evidence_source_count": 1 if source and "|" not in source else None,
                    "worst_surviving_evidence_tier": None,
                    "approval_source_loo_survival": None,
                    "audit_scope": "target_evidence; no eligible drug",
                },
                "recommendation_status": "not_a_treatment_recommendation",
            }
        )
    drug_hypotheses = []
    for r in records(ranked_drugs):
        support = annotated[annotated.gene_symbol.eq(r["gene_symbol"])]
        m = records(support.head(1))[0] if len(support) else {}
        drug_hypotheses.append(
            {
                "rank": r["ecology_therapeutic_rank"],
                "rank_scope": "ecology_therapeutic_drugs",
                "target": r["gene_symbol"],
                "drug": r["drug_name"],
                "hypothesis_status": r["therapeutic_hypothesis_status"],
                "evidence_tier": r["baseline_best_evidence_tier"],
                "clinical_maturity": r.get("clinical_maturity"),
                "ecology_target_relevance": r["ecology_target_retrieval_score"],
                "explicit_indication_approval": r["explicit_approval_ranking_gate"],
                "indication_compatibility": r["indication_compatible"],
                "reportable_status": r["reportable_status"],
                "gate_decision": r["gate_decision"],
                "mechanistic_provenance": {
                    "pcep": m.get("pcep_term_top_id"),
                    "term_id": m.get("term_id"),
                    "term_name": m.get("term_name"),
                    "ecological_role": m.get("pcep_term_top_role"),
                },
                "therapeutic_evidence": {
                    "best_knowledge_source": r.get("source_db"),
                    "drug_evidence_available": True,
                },
                "counterfactual_evidence_audit": {
                    "fragility_class": r["counterfactual_robustness_class"],
                    "evidence_source_count": r["evidence_source_count"],
                    "worst_surviving_evidence_tier": r["counterfactual_worst_evidence_tier"],
                    "approval_source_loo_survival": r["approval_source_loo_survival"],
                },
                "recommendation_status": r["recommendation_status"],
            }
        )
    if state.get("canonical_pcep_input") in {"A_pre", "B_attention_role_pathway"}:
        mechanism_path = formal_dir / "canonical_upstream/sample_mechanism_outputs_online.parquet"
        mechanism = pd.read_parquet(mechanism_path)
        if len(mechanism) != 1 or str(mechanism.iloc[0].sample_id) != sample_id:
            raise ValueError("Canonical pathway score case mismatch")
        from predictor.pathway_order import validated_fields

        with np.load(
            mechanism_path.with_name("sample_mechanism_patch_scores_online.npz"), allow_pickle=False
        ) as field:
            terms, masks = validated_fields(field)
            if set(field["sample_ids"].astype(str)) != {sample_id} or not np.array_equal(
                masks["bulk"], mechanism.iloc[0].bulk_supported
            ):
                raise ValueError("Case or Bulk support mismatch")
        score_map = mechanism.iloc[0].term_scores
        if set(score_map) != set(terms):
            raise ValueError("Bulk term IDs differ from predictor")
        global_scores = {
            term: float(score_map[term]) for term, ok in zip(terms, masks["bulk"]) if ok
        }
        if not all(np.isfinite(v) for v in global_scores.values()):
            raise ValueError("Non-finite supported Bulk output")
        score_source = {
            "kind": "canonical_upstream.term_scores",
            "path": str(mechanism_path.resolve()),
            "sha256": sha256(mechanism_path),
            "semantics": "H&E-inferred slide-level pathway activities",
        }
    else:
        with np.load(formal_dir / "formal_core_output.npz", allow_pickle=False) as core:
            global_scores = {
                str(t): float(v) for (t, v) in zip(core["term_ids"], core["G"]) if np.isfinite(v)
            }
        score_source = {"kind": "formal_core.G", "path": str(formal_dir / "formal_core_output.npz")}
    payload = {
        "schema": "pathoecology_prospective_ecology_therapeutic_payload_v1",
        "sample_id": sample_id,
        "patient_id": state["patient_id"],
        "cancer_type": cancer_type,
        "inference_mode": "prospective_frozen_out_of_sample",
        "reference_cohort_member": False,
        "ecological_state": {
            "pcep_state": state,
            "validated_contexts": [],
            "validated_context_available": False,
        },
        "formal_terms": sorted(global_scores, key=lambda t: -global_scores[t]),
        "formal_term_scores": global_scores,
        "formal_term_score_source": score_source,
        "therapeutic_hypotheses": {
            "target_hypotheses": target_evidence,
            "top_hypotheses": target_evidence if ranked_drugs.empty else drug_hypotheses,
            "eligible_drug_hypotheses": drug_hypotheses,
            "eligible_drug_count": len(ranked_drugs),
            "candidate_target_count": len(targets),
            "base_evidence_chain_count": len(chains),
            "ranking_method": "frozen_base_target_order; " + alignment_provenance["mode"]
            if ranked_drugs.empty
            else ranked_drugs.iloc[0]["ranking_rule"],
            "empty_drug_reason": "No eligible drug hypotheses in locked base output"
            if ranked_drugs.empty
            else None,
        },
        "audit": {
            "excluded_candidate_promoted": 0,
            "explicit_approval_mismatches": 0,
            "pcep_override_of_exclusion": False,
            "pcep_override_of_reportability": False,
            "base_chain_fields_preserved": True,
            "clinical_outcomes_used": False,
            "true_phenotype_labels_used": False,
            "recommendation_status": "not_a_treatment_recommendation",
        },
        "provenance": {
            "base_files": {str(p.resolve()): sha256(p) for p in paths.values()},
            "formal_core_sha256": sha256(formal_dir / "formal_core_output.npz"),
            "pcep_state_sha256": sha256(state_path),
            "identity_path": str(identity_path),
            "identity_sha256": sha256(identity_path),
            "frozen_rule_sources": SOURCE_SHA256,
            "alignment": alignment_provenance,
        },
        "recommendation_status": "not_a_treatment_recommendation",
    }
    (out / "ecology_therapeutic_payload.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    )
    return payload
