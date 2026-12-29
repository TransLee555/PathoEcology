from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _dict(v: Any) -> dict[str, Any]:
    return v if isinstance(v, dict) else {}


def _list(v: Any) -> list[Any]:
    return v if isinstance(v, list) else []


def _text(v: Any) -> str:
    return str(v or "").strip()


def _float(v: Any, default: float = 0.0) -> float:
    try:
        x = float(v)
    except Exception:
        return default
    return x if x == x else default


def _resolve_uri(bundle_path: Path, value: Any) -> Path:
    p = Path(_text(value))
    if not p.is_absolute():
        p = bundle_path.parent / p
    return p.expanduser().resolve()


def adapt_formal_ecology_bundle(bundle: dict[str, Any], *, bundle_path: Path) -> dict[str, Any]:
    tx_uri = _text(bundle.get("txgame_uri"))
    if not tx_uri:
        raise ValueError("Formal ecology bundle is missing txgame_uri.")
    tx_path = _resolve_uri(bundle_path, tx_uri)
    if not tx_path.exists():
        raise FileNotFoundError(tx_path)
    payload = json.loads(tx_path.read_text(encoding="utf-8"))
    sample_id = _text(payload.get("sample_id") or bundle.get("slide_id") or bundle.get("case_id"))
    patient_id = _text(payload.get("patient_id"))
    cancer_type = _text(payload.get("cancer_type"))
    ecological_state = _dict(payload.get("ecological_state"))
    therapeutic = _dict(payload.get("therapeutic_hypotheses"))
    hypotheses = _list(therapeutic.get("top_hypotheses"))
    ecology_motifs = []
    for ctx in _list(ecological_state.get("validated_contexts")):
        ctx = _dict(ctx)
        endpoint = _text(ctx.get("endpoint"))
        if not endpoint:
            continue
        pred = ctx.get("predicted_class")
        prob = _float(ctx.get("ecology_probability"))
        threshold = _float(ctx.get("train_oof_threshold"))
        margin = _float(ctx.get("threshold_margin"), default=abs(prob - threshold))
        ecology_motifs.append(
            {
                "motif": f"{endpoint}::model_derived_ecology_class_{pred}",
                "ecology_state": endpoint,
                "predicted_class": pred,
                "score": margin,
                "ecology_probability": prob,
                "threshold": threshold,
                "interpretation": "validated_model_derived_ecology_context_not_clinical_label",
            }
        )
    targets = []
    drugs = []
    chains = []
    counterfactual_checks = []
    seen_targets: set[str] = set()
    for h in hypotheses:
        h = _dict(h)
        rank = int(h.get("rank") or 0)
        gene = _text(h.get("target"))
        drug = _text(h.get("drug"))
        status = _text(h.get("hypothesis_status"))
        tier = _text(h.get("evidence_tier"))
        maturity = _text(h.get("clinical_maturity"))
        relevance = _float(h.get("ecology_target_relevance"))
        explicit_approval = bool(h.get("explicit_indication_approval", False))
        mech = _dict(h.get("mechanistic_provenance"))
        tev = _dict(h.get("therapeutic_evidence"))
        cf = _dict(h.get("counterfactual_evidence_audit"))
        pcep = _text(mech.get("pcep"))
        term = _text(mech.get("term_name"))
        role = _text(mech.get("ecological_role"))
        if gene and gene not in seen_targets:
            targets.append(
                {
                    "gene_symbol": gene,
                    "overall_confidence": relevance,
                    "clinical_confidence": 0.0,
                    "ecology_target_relevance": relevance,
                    "ranking_semantics": "patient_specific_ecology_target_relevance",
                }
            )
            seen_targets.add(gene)
        if drug:
            drugs.append(
                {
                    "drug_name": drug,
                    "gene_symbol": gene,
                    "drug_score": 0.0,
                    "formal_rank": rank,
                    "approved": explicit_approval,
                    "indication_compatibility": h.get("indication_compatibility"),
                    "gate_decision": h.get("gate_decision"),
                    "source_db": _text(tev.get("best_knowledge_source")),
                    "evidence_tier": tier,
                    "hypothesis_status": status,
                    "recommendation_status": "not_a_treatment_recommendation",
                }
            )
        support = [x for x in [pcep, term] if x]
        inference_reason = (
            f"formal_rank={rank}; hypothesis_status={status}; evidence_tier={tier}; "
            f"clinical_maturity={maturity}; explicit_indication_approval={explicit_approval}; "
            f"ecology_target_relevance={relevance:.6g}; PCEP={pcep}; ecological_role={role}; "
            f"term={term}; not_a_treatment_recommendation"
        )
        chains.append(
            {
                "drug_name": drug,
                "target_gene": gene,
                "gene_symbol": gene,
                "verdict": status,
                "adjusted_drug_score_final": 0.0,
                "formal_rank": rank,
                "supporting_pathways": support,
                "pathway_link_type": "PCEP_TERM_ROLE_PROVENANCE",
                "inference_reason": inference_reason,
            }
        )
        fragility = _text(cf.get("fragility_class"))
        source_count = int(cf.get("evidence_source_count") or 0)
        worst_tier = _text(cf.get("worst_surviving_evidence_tier"))
        approval_survival = cf.get("approval_source_loo_survival")
        counterfactual_checks.append(
            {
                "drug_name": drug,
                "gene_symbol": gene,
                "counterfactual_verdict": fragility,
                "reason": (
                    f"leave_one_knowledge_source_out; evidence_source_count={source_count}; "
                    f"worst_surviving_evidence_tier={worst_tier}; "
                    f"approval_source_loo_survival={approval_survival}; this is a "
                    "source-fragility audit, not treatment-response simulation"
                ),
                "adjusted_drug_score_final": 0.0,
                "formal_rank": rank,
            }
        )
    formal_terms = payload.get("formal_terms", [])
    core_uri = bundle.get("formal_core_uri")
    score_source = payload.get("formal_term_score_source", {})
    if score_source.get("kind") == "canonical_upstream.term_scores":
        formal_terms = sorted(
            [
                {
                    "term_id": t,
                    "term_name": t,
                    "score": float(v),
                    "source": "canonical_upstream.term_scores",
                    "citation": score_source["path"] + "#" + t,
                }
                for (t, v) in payload["formal_term_scores"].items()
            ],
            key=lambda r: (-r["score"], r["term_id"]),
        )
    elif core_uri:
        import numpy as np

        with np.load(_resolve_uri(bundle_path, core_uri), allow_pickle=False) as core:
            ids = core["term_ids"].astype(str).tolist()
            scores = core["G"].reshape(-1).tolist()
            if len(ids) != len(scores):
                raise ValueError("Frozen global term identity/score shape mismatch")
            formal_terms = sorted(
                [
                    {
                        "term_id": t,
                        "term_name": t,
                        "score": float(v),
                        "source": "formal_core.G",
                        "citation": f"formal_core:G:{t}",
                    }
                    for (t, v) in zip(ids, scores)
                    if np.isfinite(v)
                ],
                key=lambda r: (-r["score"], r["term_id"]),
            )
    pcep_state = ecological_state.get("pcep_state", {})
    if bundle.get("pcep_state_uri"):
        pcep_state = json.loads(_resolve_uri(bundle_path, bundle["pcep_state_uri"]).read_text())
    region_ids = []
    if bundle.get("regions_uri"):
        import pandas as pd

        region_ids = (
            pd.read_parquet(
                _resolve_uri(bundle_path, bundle["regions_uri"]), columns=["region_id"]
            )["region_id"]
            .astype(str)
            .tolist()
        )
    pcep_semantics = {}
    identity_uri = (payload.get("provenance") or {}).get("identity_path")
    if identity_uri and Path(identity_uri).is_file():
        import pandas as pd

        identity = pd.read_csv(identity_uri)
        pcep_semantics = {"columns": identity.columns.tolist(), "rows": identity.to_dict("records")}
    spatial_evidence = {}
    if (
        score_source.get("kind") == "canonical_upstream.term_scores"
        and bundle.get("patch_scores_npz_uri")
        and bundle.get("patch_evidence_uri")
    ):
        spatial_evidence = {
            "kind": "canonical_pathway_patch_scores",
            "field_path": str(_resolve_uri(bundle_path, bundle["patch_scores_npz_uri"])),
            "geometry_path": str(_resolve_uri(bundle_path, bundle["patch_evidence_uri"])),
            "coordinate_unit": "level0_pixels",
        }
    sec_state = (
        json.loads(_resolve_uri(bundle_path, bundle["sec_state_uri"]).read_text())
        if bundle.get("sec_state_uri")
        else {}
    )
    cfg_dir = Path(__file__).resolve().parents[2] / "configs"
    if sec_state:
        from hashlib import sha256

        dictionary = cfg_dir / "locked_SEC330_feature_manifest.csv"
        if (
            sec_state.get("schema") != "pathoecology_case_SEC330_v1"
            or sec_state.get("source_sample_id") != sample_id
            or sec_state.get("dictionary_sha256") != sha256(dictionary.read_bytes()).hexdigest()
            or sec_state.get("method_sha256")
            != "2acbf4d43dc13bc5506bd414002b484f9f3ca2e245c39b277c7c4d3be0ae0754"
        ):
            raise ValueError(
                (
                    "Case identity or SEC version mismatch. Regenerate the case using the current "
                    "SEC resources."
                )
            )
        sec_state["dictionary_uri"] = str(dictionary)
    if (
        pcep_state
        and pcep_state.get("projector_sha256")
        != "ef76434a4691ddf62021fb9757c3fbeaea14c2cb0929fed984151384abb235ce"
    ):
        raise ValueError(
            "Case uses a different PCEP projection. Regenerate using the current SEC resources."
        )
    import csv

    with (cfg_dir / "cohort_pathways.csv").open(encoding="utf-8") as stream:
        supported = {r["term_id"] for r in csv.DictReader(stream)}
    formal_terms = [r for r in formal_terms if r["term_id"] in supported]
    with (cfg_dir / "PCEP_names.csv").open(encoding="utf-8") as stream:
        pcep_state["descriptive_names"] = {r["pcep"]: r["name_en"] for r in csv.DictReader(stream)}
    associations = dict(
        path=str(cfg_dir / "cohort_associations.csv"),
        cancer_filter=cancer_type,
        native_query_route_connected=True,
    )
    return {
        "cohort_association_source": associations,
        "sec_state": sec_state,
        "spatial_evidence": spatial_evidence,
        "pathway_scoring_context": payload.get("pathway_scoring_context"),
        "_formal_ecology_bundle": True,
        "sample_id": sample_id,
        "case_id": _text(bundle.get("case_id")) or sample_id,
        "patient_id": patient_id,
        "cancer_type": cancer_type,
        "histology_subtype": bundle.get("histology_subtype") or payload.get("histology_subtype"),
        "clinical_context": bundle.get("clinical_context") or payload.get("clinical_context") or {},
        "mechanism": {
            "formal_terms": formal_terms,
            "pcep_semantics": pcep_semantics,
            "formal_region_ids": region_ids,
            "pcep_state": pcep_state,
            "top_axes": [],
            "spatial_regions": [],
            "ecology_motifs": ecology_motifs,
            "conflict_synergy": [],
        },
        "therapeutics": {
            "formal_target_hypotheses": therapeutic.get("target_hypotheses", []),
            "eligible_drug_count": therapeutic.get("eligible_drug_count", len(drugs)),
            "targets": targets,
            "drugs": drugs,
            "evidence_chains": chains,
            "counterfactual_checks": counterfactual_checks,
            "ranking_method": therapeutic.get("ranking_method"),
            "recommendation_status": "not_a_treatment_recommendation",
        },
        "retrieval": {},
        "formal_ecology_metadata": {
            "validated_context_available": bool(
                ecological_state.get("validated_context_available", False)
            ),
            "validated_contexts": _list(ecological_state.get("validated_contexts")),
            "clinical_label_used_downstream": False,
            "ecology_used_as_indication": False,
            "treatment_recommendation": False,
        },
    }
