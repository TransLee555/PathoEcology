from __future__ import annotations

import re
from typing import Any

INDICATION_EXACT = "exact"
INDICATION_RELATED = "related"
INDICATION_PARTIAL = "partial"
INDICATION_BROAD = "broad"
INDICATION_UNKNOWN = "unknown"
INDICATION_CONTRADICTORY = "contradictory"
TIER_1A = "Tier 1A"
TIER_1B = "Tier 1B"
TIER_2 = "Tier 2"
TIER_3 = "Tier 3"
TIER_4 = "Tier 4"
TIER_5 = "Tier 5"
REPORTABLE_HIGH_PRIORITY = "reportable_high_priority"
REPORTABLE_EXPLORATORY = "reportable_exploratory"
CONTEXTUAL_ONLY = "contextual_only"
EXCLUDED = "excluded"
_CANCER_FAMILY_RULES: list[tuple[str, tuple[str, ...]]] = [
    (
        "breast",
        (
            "breast",
            "her2",
            "tnbc",
            "triple negative",
            "triple-negative",
            "hr+",
            "hr positive",
            "hormone receptor positive",
        ),
    ),
    ("lung", ("lung", "nsclc", "sclc", "pulmonary", "non-small cell", "small cell lung")),
    ("colorectal", ("colorectal", "colon", "rectal", "rectum")),
    ("gastric", ("gastric", "stomach", "gastroesophageal")),
    ("pancreatic", ("pancreatic", "pancreas")),
    ("liver", ("hepatocellular", "liver", "hepatic", "cholangiocarcinoma", "biliary")),
    ("ovarian", ("ovarian", "ovary", "fallopian")),
    ("endometrial", ("endometrial", "uterine", "endometrium")),
    ("cervical", ("cervical", "cervix")),
    ("renal", ("renal", "kidney", "rcc")),
    ("prostate", ("prostate",)),
    ("bladder", ("bladder", "urothelial")),
    ("melanoma", ("melanoma",)),
    ("glioma", ("glioma", "glioblastoma", "brain")),
    (
        "head_neck",
        ("head and neck", "head-neck", "hnscc", "oral", "oropharyngeal", "nasopharyngeal"),
    ),
    ("sarcoma", ("sarcoma",)),
    ("hematologic", ("leukemia", "lymphoma", "myeloma", "hematologic", "haematologic")),
]
_TIER_RANK = {TIER_1A: 6, TIER_1B: 5, TIER_2: 4, TIER_3: 3, TIER_4: 2, TIER_5: 1}
_STATUS_RANK = {
    REPORTABLE_HIGH_PRIORITY: 4,
    REPORTABLE_EXPLORATORY: 3,
    CONTEXTUAL_ONLY: 2,
    EXCLUDED: 1,
}


def _norm_text(value: Any) -> str:
    return str(value or "").strip()


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except Exception:
        return default
    if out != out:
        return default
    return out


def _as_bool(value: Any) -> bool:
    text = _norm_text(value).lower()
    return text in {"1", "true", "yes", "y", "approved"}


def infer_cancer_family(*texts: Any) -> str:
    joined = " ".join((_norm_text(x).lower() for x in texts if _norm_text(x)))
    if not joined:
        return ""
    for family, keywords in _CANCER_FAMILY_RULES:
        if any((token in joined for token in keywords)):
            return family
    return ""


def _split_context_candidates(value: Any) -> list[str]:
    text = _norm_text(value)
    if not text:
        return []
    parts = re.split("[;|]+", text)
    return [_norm_text(x) for x in parts if _norm_text(x)]


def infer_breast_subtype(*texts: Any) -> str:
    joined = " ".join((_norm_text(x).lower() for x in texts if _norm_text(x)))
    if not joined:
        return ""
    joined = joined.replace("_", " ")
    if "her2 incompatible" in joined:
        return "her2_negative"
    if "her2 compatible" in joined:
        return "her2_positive"
    if "breast context uncertain" in joined:
        return ""
    if any((token in joined for token in ["tnbc", "triple negative", "triple-negative"])):
        return "tnbc"
    if any(
        (token in joined for token in ["her2-low", "her2 low", "her2 ultralow", "her2-ultralow"])
    ):
        return "her2_low"
    if any((token in joined for token in ["her2 negative", "her2-negative", "her2 neg"])):
        return "her2_negative"
    if any(
        (
            token in joined
            for token in [
                "her2 positive",
                "her2-positive",
                "her2+",
                "her2 amplified",
                "her2 amplification",
                "her2 amp",
                "her-2 positive",
                "her-2-positive",
                "her-2+",
            ]
        )
    ):
        return "her2_positive"
    compact = joined.strip()
    if compact in {"her2", "her2+", "her2 positive", "her2-positive"}:
        return "her2_positive"
    return ""


def _breast_subtypes_contradict(sample_subtype: str, candidate_subtype: str) -> bool:
    pair = {str(sample_subtype or ""), str(candidate_subtype or "")}
    return pair in [{"tnbc", "her2_positive"}, {"her2_negative", "her2_positive"}]


def infer_cancer_context_details(
    cancer_type: Any, disease_name: Any, disease_context: Any, anti_neoplastic: Any, approved: Any
) -> dict[str, Any]:
    sample_text = " ".join([_norm_text(cancer_type), _norm_text(disease_name)]).strip()
    sample_family = infer_cancer_family(sample_text)
    sample_subtype = infer_breast_subtype(sample_text) if sample_family == "breast" else ""
    sample_norm = sample_family or _norm_text(cancer_type) or _norm_text(disease_name)
    candidates = _split_context_candidates(disease_context)
    base = {"normalized_cancer_type": sample_norm, "sample_molecular_context": sample_subtype}
    if not candidates:
        return {
            **base,
            "matched_disease_name": "",
            "matched_disease_family": "",
            "matched_molecular_context": "",
            "match_level": INDICATION_UNKNOWN,
            "context_evidence_source": "missing_context",
            "cancer_context_score": 0.0,
            "cancer_context_gate": "insufficient_context",
        }
    evaluations = []
    for cand in candidates:
        cand_lower = cand.lower()
        cand_family = infer_cancer_family(cand)
        cand_subtype = infer_breast_subtype(cand) if cand_family == "breast" else ""
        if sample_family and cand_family:
            if sample_family != cand_family:
                level = INDICATION_CONTRADICTORY
                score = 0.0
                gate = "context_mismatch"
            elif (
                sample_family == "breast"
                and sample_subtype
                and cand_subtype
                and _breast_subtypes_contradict(sample_subtype, cand_subtype)
            ):
                level = INDICATION_CONTRADICTORY
                score = 0.0
                gate = "molecular_context_mismatch"
            elif (
                sample_family == "breast"
                and sample_subtype
                and cand_subtype
                and (sample_subtype == cand_subtype)
            ):
                level = INDICATION_EXACT
                score = 1.0
                gate = "context_matched"
            elif sample_family == "breast" and sample_subtype and cand_subtype:
                level = INDICATION_RELATED
                score = 0.75
                gate = "context_matched"
            elif sample_family == "breast" and sample_subtype and (not cand_subtype):
                level = INDICATION_UNKNOWN
                score = 0.0
                gate = "insufficient_context"
            elif sample_family == "breast" and (not sample_subtype) and cand_subtype:
                level = INDICATION_UNKNOWN
                score = 0.0
                gate = "insufficient_context"
            else:
                sample_context_text = _norm_text(cancer_type).lower().replace("_", " ")
                if "context uncertain" in sample_context_text:
                    level = INDICATION_UNKNOWN
                    score = 0.0
                    gate = "insufficient_context"
                else:
                    level = INDICATION_EXACT
                    score = 1.0
                    gate = "context_matched"
        elif sample_family and (not cand_family):
            if sample_family in cand_lower:
                level = INDICATION_RELATED
                score = 0.75
                gate = "context_matched"
            else:
                level = INDICATION_UNKNOWN
                score = 0.0
                gate = "insufficient_context"
        elif not sample_family and cand_family:
            level = INDICATION_UNKNOWN
            score = 0.2
            gate = "insufficient_context"
        else:
            level = INDICATION_UNKNOWN
            score = 0.0
            gate = "insufficient_context"
        evaluations.append(
            {
                **base,
                "matched_disease_name": cand,
                "matched_disease_family": cand_family,
                "matched_molecular_context": cand_subtype,
                "match_level": level,
                "context_evidence_source": "disease_context",
                "cancer_context_score": score,
                "cancer_context_gate": gate,
            }
        )
    if sample_family == "breast" and sample_subtype:
        subtype_rows = [x for x in evaluations if x["matched_molecular_context"]]
        if subtype_rows:
            compatible_specific = [
                x for x in subtype_rows if x["match_level"] != INDICATION_CONTRADICTORY
            ]
            if compatible_specific:
                evaluations = compatible_specific
            else:
                evaluations = subtype_rows
    rank_map = {
        INDICATION_EXACT: 6,
        INDICATION_RELATED: 5,
        INDICATION_PARTIAL: 4,
        INDICATION_BROAD: 3,
        INDICATION_UNKNOWN: 2,
        INDICATION_CONTRADICTORY: 1,
    }
    if evaluations and all((x["match_level"] == INDICATION_CONTRADICTORY for x in evaluations)):
        return sorted(
            evaluations,
            key=lambda x: (x["cancer_context_score"], x["matched_disease_name"]),
            reverse=True,
        )[0]
    return sorted(
        evaluations,
        key=lambda x: (rank_map.get(x["match_level"], 0), float(x["cancer_context_score"])),
        reverse=True,
    )[0]


def infer_indication_compatibility(
    cancer_type: Any, disease_name: Any, disease_context: Any, anti_neoplastic: Any, approved: Any
) -> str:
    return str(
        infer_cancer_context_details(
            cancer_type=cancer_type,
            disease_name=disease_name,
            disease_context=disease_context,
            anti_neoplastic=anti_neoplastic,
            approved=approved,
        )["match_level"]
    )


def infer_evidence_tier(
    approved: Any,
    anti_neoplastic: Any,
    source_db: Any,
    interaction_type: Any,
    indication_compatible: Any,
) -> str:
    approved_flag = _as_bool(approved)
    anti_flag = _as_bool(anti_neoplastic)
    source = _norm_text(source_db).lower()
    interaction = _norm_text(interaction_type).lower()
    compatibility = _norm_text(indication_compatible).lower()
    if approved_flag:
        return TIER_1A if compatibility == INDICATION_EXACT else TIER_1B
    if "guideline" in source or "guideline" in interaction:
        return TIER_2
    if "clinical_precedence" in source:
        if re.search("(phase\\s*[1-4]|phase[_:\\s-]*[1-4]|trial)", interaction):
            return TIER_3
        return TIER_2
    if "biomarker" in source or "biomarker" in interaction:
        return TIER_3
    if anti_flag:
        return TIER_4
    if any(
        (
            token in source
            for token in [
                "chembl",
                "guidetopharmacology",
                "dtc",
                "ttd",
                "pharmgkb",
                "jax",
                "civic",
                "mycancergenome",
                "drug_moa",
            ]
        )
    ):
        return TIER_4
    return TIER_5


def clinical_maturity_from_tier(evidence_tier: Any) -> str:
    tier = _norm_text(evidence_tier)
    return {
        TIER_1A: "approved_exact_indication",
        TIER_1B: "approved_related_or_partial_indication",
        TIER_2: "guideline_or_strong_clinical_precedence",
        TIER_3: "clinical_trial_supported",
        TIER_4: "preclinical_or_translational",
        TIER_5: "database_only",
    }.get(tier, "database_only")


def infer_reportable_status(
    evidence_tier: Any,
    indication_compatible: Any,
    final_target_score: Any,
    overall_confidence: Any,
    mechanism_confidence: Any,
    spatial_confidence: Any,
    clinical_confidence: Any,
    safety_flag: Any = False,
) -> str:
    if _as_bool(safety_flag):
        return EXCLUDED
    tier = _norm_text(evidence_tier)
    compatibility = _norm_text(indication_compatible).lower()
    target_score = _safe_float(final_target_score)
    overall = _safe_float(overall_confidence)
    mechanism = _safe_float(mechanism_confidence)
    spatial = _safe_float(spatial_confidence)
    clinical = _safe_float(clinical_confidence)
    if compatibility == INDICATION_CONTRADICTORY:
        return EXCLUDED
    mechanism_ready = target_score >= 0.1 and overall >= 0.25 and (mechanism >= 0.25)
    spatial_ready = spatial >= 0.25
    clinical_ready = clinical >= 0.25
    if (
        tier in {TIER_1A, TIER_1B, TIER_2}
        and compatibility in {INDICATION_EXACT, INDICATION_RELATED, INDICATION_PARTIAL}
        and mechanism_ready
        and spatial_ready
        and clinical_ready
    ):
        return REPORTABLE_HIGH_PRIORITY
    if tier in {TIER_3, TIER_4} and compatibility != INDICATION_CONTRADICTORY and mechanism_ready:
        return REPORTABLE_EXPLORATORY
    if (
        tier == TIER_5
        or compatibility in {INDICATION_UNKNOWN, INDICATION_BROAD}
        or (not mechanism_ready)
        or (not spatial_ready)
    ):
        return CONTEXTUAL_ONLY
    return CONTEXTUAL_ONLY


def reportable_status_rank(value: Any) -> int:
    return _STATUS_RANK.get(_norm_text(value), 0)


def evidence_tier_rank(value: Any) -> int:
    return _TIER_RANK.get(_norm_text(value), 0)


def is_reportable_drug(entry: dict[str, Any]) -> bool:
    if not isinstance(entry, dict):
        return False
    return _norm_text(entry.get("reportable_status")) in {
        REPORTABLE_HIGH_PRIORITY,
        REPORTABLE_EXPLORATORY,
    }
