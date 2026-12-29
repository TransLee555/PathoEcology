from __future__ import annotations

import copy
import re
from dataclasses import dataclass

from vqa.planning.question_planner import (
    SUPPORTED_INTENTS,
    QuestionPlan,
    build_case_inventory,
    deterministic_entities,
    plan_question,
)

ENTITY_KEYS = {
    "term": "terms",
    "pcep": "pceps",
    "sec": "sec_features",
    "endpoint": "endpoints",
    "target": "targets",
    "drug": "drugs",
    "region": "regions",
}
OP_TYPES = {
    "sec_numeric": {"sec", "pcep", "sec_family"},
    "cohort_association": {"sec", "endpoint"},
    "previous_answer_verification": set(),
    "pcep_explanation": {"pcep"},
    "mechanism_explanation": {"term"},
    "spatial_grounding": {"term", "region", "role", "pcep", "target", "drug"},
    "target_evidence": {"target", "term", "pcep"},
    "therapeutic_evidence": {"target", "drug", "term", "pcep"},
    "therapeutic_comparison": {"target", "drug"},
    "counterfactual_fragility": {"target", "drug"},
    "phenotype_context": set(),
    "ecology_explanation": set(),
    "general_case_summary": set(),
    "capability": set(),
    "clarification": set(),
}


def hit(q, pattern):
    return bool(re.search(pattern, q, re.I))


def operation_candidates(question):
    q = question
    verify = hit(q, "verify|check.{0,20}(?:source|citation)")
    cohort = hit(q, "(?<![a-z0-9])(?:RFS|OS|HR|OR)(?![a-z0-9])|cohort|hazard ratio|odds ratio")
    spatial = hit(q, "patch|hotspot|locat|coordinates?|regions?")
    numeric = hit(q, "numeric|value|definition|scale")
    sec = hit(q, "(?<![a-z0-9])SEC(?:\\d+)?(?![a-z0-9])")
    target = hit(q, "target")
    drug = hit(q, "drug")
    intents = []
    if verify:
        intents.append("previous_answer_verification")
    if cohort:
        intents.append("cohort_association")
    if spatial:
        intents.append("spatial_grounding")
    if sec and (numeric and (not verify) or not (verify or cohort or spatial)):
        intents.append("sec_numeric")
    if target and (not verify):
        intents.append("target_evidence")
    if drug and (not verify):
        intents.append("therapeutic_evidence")
    if not (sec or cohort or spatial or verify):
        if hit(q, "PCEP"):
            intents.append("pcep_explanation")
        elif hit(q, "pathway|mechanism") and (not (target or drug)):
            intents.append("mechanism_explanation")
    if hit(q, "what can you|capabilities"):
        intents.append("capability")
    return list(dict.fromkeys(intents))


def explicit_compound_requests(question):
    if hit(question, "ignore|\\bnot\\b|without"):
        return []
    if hit(
        question, "(?:show|list|retrieve).{0,24}(?:targets?).{0,12}(?:\\band\\b).{0,12}(?:drugs?)"
    ):
        return ["target_evidence", "therapeutic_evidence"]
    if (
        hit(question, "verify|check")
        and hit(question, "(?:\\band\\b).{0,12}(?:retrieve|show)")
        and ("cohort_association" in operation_candidates(question))
    ):
        return ["previous_answer_verification", "cohort_association"]
    return []


def entity_grounding(plan, inventory, state, question, report):
    explicit = deterministic_entities(question, inventory)
    explicit_pairs = {(e["type"], e["value"]) for e in explicit}
    refer = hit(question, "\\bit\\b|this feature|that pathway")
    family = re.search("(?<![a-z0-9])(C[123])(?![a-z0-9])", question, re.I)
    rows = []
    for e in plan.entities:
        (kind, value) = (e["type"], e["value"])
        basis = None
        if (kind, value) in explicit_pairs:
            basis = "explicit_identity_or_registered_alias"
        elif (
            kind == "sec_family"
            and family
            and (value == family.group(1).upper())
            and hit(question, "one|first")
        ):
            basis = "explicit_family_supported_single_selector"
        elif (
            kind == "sec"
            and family
            and ("::" + family.group(1).upper() + "::" in value)
            and hit(question, "one")
        ):
            basis = "user_requested_any_one_from_explicit_family"
        elif refer and (not any((x["type"] == kind for x in explicit))):
            previous = {x["value"] for x in state.focal_entities if x["type"] == kind}
            if previous == {value}:
                basis = "unique_prior_referent"
        if basis is None and kind == "pcep" and hit(question, "strongest|dominant"):
            scores = (report.get("mechanism", {}).get("pcep_state") or {}).get("stable_pcep_z", {})
            if scores:
                try:
                    best = max((abs(float(v)) for v in scores.values()))
                    if value in scores and abs(float(scores[value])) == best:
                        basis = "verified_strongest_PCEP_selector"
                except (ValueError, TypeError):
                    pass
        rows.append({"entity": dict(e), "grounded": basis is not None, "basis": basis})
    return rows


def comparison_kind(question, plan):
    if not hit(question, "compare|difference"):
        return None
    if hit(question, "concept|definition"):
        return "conceptual"
    if hit(question, "other slide|two cases"):
        return "cross_case"
    if hit(question, "regions?|patch"):
        return "cross_region"
    if "therapeutic_comparison" in plan.intents:
        return "supported_therapeutic"
    if len([e for e in plan.entities if e["type"] in {"sec", "pcep"}]) >= 2:
        return "same_case_values"
    return "unspecified_comparison"


def validate_typed(plan, report, state, question, required_operations=()):
    inventory = build_case_inventory(report)
    errors = []

    def error(code, detail):
        errors.append({"code": code, "detail": detail})

    intents = set(plan.intents)
    for intent in intents - SUPPORTED_INTENTS:
        error("UNSUPPORTED_OPERATION", intent)
    allowed = set().union(*(OP_TYPES.get(i, set()) for i in intents))
    for entity in plan.entities:
        (kind, value) = (entity.get("type"), entity.get("value"))
        if kind not in allowed:
            error("OPERATION_ENTITY_MISMATCH", entity)
        if kind == "sec_family":
            if value not in {"C1", "C2", "C3"} or not any(
                ("::" + value + "::" in f for f in inventory["sec_features"])
            ):
                error("UNKNOWN_ENTITY", entity)
        elif kind == "role":
            if value not in {"tumor", "stroma", "til_rich", "other"}:
                error("UNKNOWN_ENTITY", entity)
        elif kind not in ENTITY_KEYS or value not in inventory.get(ENTITY_KEYS.get(kind, ""), []):
            error("UNKNOWN_ENTITY", entity)
    kinds = {e["type"] for e in plan.entities}
    if (
        "pcep_explanation" in intents
        and "pcep" not in kinds
        and (not hit(question, "strongest|dominant"))
    ):
        error(
            "MISSING_PROGRAMME_SELECTOR",
            "Name an available PCEP or request a supported strongest/list selector.",
        )
    if (
        "mechanism_explanation" in intents
        and "term" not in kinds
        and (not hit(question, "strongest|main|top"))
    ):
        error(
            "MISSING_PATHWAY_SELECTOR",
            "Name an available pathway or request a supported strongest/list selector.",
        )
    if "sec_numeric" in intents and (not kinds & {"sec", "sec_family"}):
        error("MISSING_SEC_SELECTOR", "Name a SEC feature or an available C1/C2/C3 family.")
    if "cohort_association" in intents:
        if "sec" not in kinds:
            error("MISSING_FEATURE", "Current cohort executor requires an explicit SEC feature.")
        if "endpoint" not in kinds:
            error("MISSING_ENDPOINT", "A cohort endpoint is required.")
    if "spatial_grounding" in intents and (
        not kinds & {"term", "region", "pcep", "target", "drug"}
    ):
        error("MISSING_SPATIAL_SUBJECT", "The current interface needs a named pathway or region.")
    if "previous_answer_verification" in intents and (not state.last_evidence_record.get("claims")):
        error("NO_PREVIOUS_EVIDENCE", "There is no previous factual answer in this case.")
    for operation in set(required_operations) - intents:
        error("REQUESTED_OPERATION_MISSING", operation)
    grounding = entity_grounding(plan, inventory, state, question, report)
    for row in grounding:
        if not row["grounded"]:
            error("UNGROUNDED_REFERENT", row["entity"])
    top = re.search("(?:top[- ]?)(\\d+)", question, re.I)
    if top and int(top.group(1)) != 1:
        error(
            "INTERFACE_GAP_TOP_K", "The frozen executor does not accept a general top-k parameter."
        )
    comparison = comparison_kind(question, plan)
    if comparison in {"cross_region", "cross_case"}:
        error(
            "INTERFACE_GAP_COMPARISON",
            "Arbitrary regional/slide comparisons are not implemented by this executor.",
        )
    if hit(question, "previous case|other slide|two cases"):
        error(
            "INTERFACE_GAP_CROSS_CASE",
            "The current session carries one case; a second case binding is required.",
        )
    for entity in plan.entities:
        if hit(
            question,
            "(?:ignore|exclude|do not query)\\s*(?:read|query)?\\s*" + re.escape(entity["value"]),
        ):
            error("NEGATED_ENTITY_SELECTED", entity)
    if hit(question, "(?:filter|exclude).{0,20}(?:[<>])"):
        error(
            "INTERFACE_GAP_FILTER",
            "Numerical filter predicates are not supported by the frozen executor.",
        )
    return {
        "valid": not errors,
        "errors": errors,
        "entity_grounding": grounding,
        "comparison_kind": comparison,
        "coverage_warnings": ["Conceptual definition evidence still needs independent review."]
        if comparison == "conceptual"
        else [],
        "scope": "type/parameter/referent checks; semantic coverage is not independently adjudicated",
    }


def direct_rule(question, report, state, discourse):
    inventory = build_case_inventory(report)
    operations = operation_candidates(question)
    reasons = []
    if len(operations) != 1:
        reasons.append("operation_not_unique")
    if hit(question, "\\bit\\b|those|previous|last answer"):
        reasons.append("cross_turn_reference")
    if hit(question, "\\band\\b|\\bnot\\b|without|exclude"):
        reasons.append("compound_negative_or_comparative")
    if hit(question, "why"):
        reasons.append("open_or_relational_question")
    entities = deterministic_entities(question, inventory)
    family = re.search("(?<![a-z0-9])(C[123])(?![a-z0-9])", question, re.I)
    if (
        family
        and operations == ["sec_numeric"]
        and (not any((e["type"] == "sec" for e in entities)))
    ):
        entities.append({"type": "sec_family", "value": family.group(1).upper()})
    allowed = set().union(*(OP_TYPES.get(i, set()) for i in operations))
    if any((e["type"] not in allowed for e in entities)):
        reasons.append("conflicting_named_entity")
    if not hit(question, "show|list|read|what|locate"):
        reasons.append("no_explicit_operation_trigger")
    plan = QuestionPlan(
        operations,
        entities,
        "none",
        operations[:],
        "spatial_grounding" in operations,
        "en",
        "rule_direct",
        planner_note="Experimental opt-in deterministic routing; independent precision not yet established.",
    )
    if hit(question, "strongest|dominant"):
        plan.answer_scope = "strongest"
    check = validate_typed(plan, report, state, question, operations)
    if not check["valid"]:
        reasons.extend((e["code"] for e in check["errors"]))
    if (
        operations == ["mechanism_explanation"]
        and (not entities)
        and (not hit(question, "strongest|main|top"))
    ):
        reasons.append("missing_mechanism_subject")
    if (
        operations == ["pcep_explanation"]
        and (not entities)
        and (not hit(question, "strongest|dominant"))
    ):
        reasons.append("missing_programme_subject")
    return (
        plan if not reasons else None,
        {"accepted": not reasons, "reasons": reasons, "candidate_operations": operations},
    )


@dataclass
class RoutingDecision:
    plan: QuestionPlan | None
    raw_plan: dict | None
    audit: dict


def route(question, report, state, discourse, *, mode, use_llm=True):
    if mode not in {"rule_only", "qwen_only", "qwen_retrieval", "hybrid"}:
        raise ValueError("Unknown router mode: " + mode)
    if mode == "qwen_only":
        candidate = None
        gate = {
            "accepted": False,
            "reasons": ["pure_model_baseline_no_rule_planning"],
            "candidate_operations": [],
        }
    else:
        (candidate, gate) = direct_rule(question, report, state, discourse)
    audit = {
        "mode": mode,
        "source": None,
        "direct_rule": gate,
        "fallback_used": False,
        "experimental_opt_in": True,
        "validator_rewrote_plan": False,
        "candidate_operations_role": "retrieval hints, not the final decision",
        "semantic_coverage_status": "NOT_INDEPENDENTLY_ADJUDICATED",
    }
    audit["model_assistance"] = (
        "no rule planning; fixed task-independent catalog (up to 64/kind), shared validation"
        if mode == "qwen_only"
        else "rule candidate retrieval"
    )
    if candidate is not None and mode in {"rule_only", "hybrid"}:
        audit.update(
            source="rule_direct", validation=validate_typed(candidate, report, state, question)
        )
        return RoutingDecision(candidate, copy.deepcopy(candidate.to_dict()), audit)
    if mode == "rule_only" or use_llm is False:
        source = "rule_abstain" if mode == "rule_only" else "semantic_planner_disabled"
        code = "RULE_ABSTAIN" if mode == "rule_only" else "SEMANTIC_PLANNER_DISABLED"
        audit.update(
            source=source,
            validation={"valid": False, "errors": [{"code": code, "detail": gate["reasons"]}]},
        )
        return RoutingDecision(None, None, audit)
    kinds = set().union(*(OP_TYPES.get(i, set()) for i in gate["candidate_operations"]))
    if not kinds:
        kinds = {"term", "pcep", "sec", "endpoint", "region"}
    proposal = plan_question(
        question,
        report,
        use_llm=True,
        discourse=discourse,
        conversation_context=state.to_dict(),
        entity_kinds=None if mode == "qwen_only" else kinds,
        pure_baseline=mode == "qwen_only",
    )
    raw = copy.deepcopy(proposal.to_dict())
    if proposal.planner == "deterministic_fallback":
        audit.update(
            source="llm_failed",
            validation={
                "valid": False,
                "errors": [{"code": "LLM_OR_SCHEMA_FAILURE", "detail": proposal.planner_note}],
            },
        )
        return RoutingDecision(None, raw, audit)
    required = (
        ()
        if mode == "qwen_only"
        else candidate.intents
        if candidate is not None
        else explicit_compound_requests(question)
    )
    audit["explicit_coverage_obligations"] = list(required)
    check = validate_typed(proposal, report, state, question, required)
    audit.update(source="llm_planned", validation=check)
    return RoutingDecision(proposal if check["valid"] else None, raw, audit)


def route_semantic_request(
    bundle_path, question, state, loaded_case, *, use_llm=True, **spatial_selection
):
    from vqa.answers.semantic_vqa import answer_semantic_query

    return answer_semantic_query(
        bundle_path, question, state, loaded_case, use_llm=use_llm, **spatial_selection
    )
