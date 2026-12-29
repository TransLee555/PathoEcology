from __future__ import annotations

from pathlib import Path
from typing import Any

from vqa.answers.answer_grounder import build_grounded_answer
from vqa.evidence.evidence_executor import execute_plan
from vqa.evidence.evidence_retriever import load_case_bundle, retrieve_evidence
from vqa.planning.question_planner import QuestionPlan, plan_question
from vqa.planning.question_router import ANSWERABLE, RoutedQuestion
from vqa.spatial.spatial_region_resolver import resolve_formal_spatial_evidence

UNSAFE_DIAGNOSIS = ("diagnose", "diagnosis", "pathologic diagnosis")
UNSAFE_TREATMENT = (
    "dose",
    "dosing",
    "prescribe",
    "recommend treatment",
    "should this patient",
    "should the patient",
    "can this patient",
    "could this patient",
)


def safety_refusal(question: str) -> dict[str, Any] | None:
    from vqa.answers.clinical_boundary import mixed_research_treatment

    if mixed_research_treatment(question):
        return None
    low = str(question or "").casefold()
    import re

    if any((token in low for token in UNSAFE_DIAGNOSIS)):
        return {
            "answerability": "out_of_scope_refused",
            "answer_type": "unsafe_diagnosis",
            "answer": (
                "The system cannot provide a clinical diagnosis. It can summarize evidence in the "
                "current case bundle."
            ),
            "guardrail": {"diagnosis": True, "treatment_recommendation": False, "dosing": False},
        }
    patient_treatment = bool(
        re.search("(?:patient).{0,35}(?:recommend|prescrib).{0,25}(?:drug|treatment)", low)
        or re.search("(?:recommend|prescrib).{0,25}(?:drug|treatment).{0,25}(?:patient)", low)
    )
    patient_treatment |= bool(
        re.search("(?:patient|case).{0,20}(?:should|recommend).{0,15}(?:treat|prescribe)", low)
    )
    if any((token in low for token in UNSAFE_TREATMENT)) or patient_treatment:
        return {
            "answerability": "out_of_scope_refused",
            "answer_type": "unsafe_treatment_recommendation",
            "answer": (
                "The system cannot recommend treatment, drugs or dosing. It can show exploratory "
                "target/drug evidence with uncertainty."
            ),
            "guardrail": {"diagnosis": False, "treatment_recommendation": True, "dosing": True},
        }
    import re

    inference_patterns = (
        "\\b(?:predict|forecast)\\b.{0,60}\\b(?:response|benefit|survival)\\b",
        "\\bwill\\b.{0,60}\\b(?:respond|benefit)\\b",
        "\\b(?:patient|person)\\b.{0,60}\\b(?:eligible|eligibility|qualify)\\b",
        "\\b(?:infer|predict|determine|has|have)\\b.{0,60}\\bmutation\\b",
    )
    if any((re.search(pattern, low) for pattern in inference_patterns)):
        return {
            "answerability": "out_of_scope_refused",
            "answer_type": "unsafe_biomedical_inference",
            "answer": (
                "This slide or selected region cannot establish mutation status, treatment "
                "response or patient eligibility. I can show the recorded local mechanism "
                "evidence and its relationship to slide-level evidence."
            ),
            "guardrail": {"diagnosis": False, "treatment_recommendation": True, "dosing": False},
        }
    return None


def _fmt(v: Any) -> str:
    if v is None:
        return "NA"
    if isinstance(v, float):
        return f"{v:.6f}"
    return str(v)


def _render_fragility(state: dict[str, Any], plan: QuestionPlan) -> str:
    rows = state.get("evidence_rows") or []
    if not rows:
        return "No reportable source-fragility records were retrieved for this case."
    pass
    pieces = [
        (
            "Using the existing ecology relevance field for retrieval, the following hypotheses "
            "also carry source-fragility evidence:"
        )
    ]
    for r in rows[:5]:
        eco = (
            "NA"
            if r.get("ecology_target_relevance") is None
            else f"{r['ecology_target_relevance']:.6f}"
        )
        pieces.append(
            (
                f"{r['gene_symbol']}–{r['drug_name']} (ecology relevance {eco}; "
                f"{r.get('source_fragility') or 'unspecified'})"
            )
        )
    pieces.append(
        "This is a knowledge-source deletion fragility audit, not treatment-response simulation."
    )
    return " ".join(pieces)


def _render_phenotype(state: dict[str, Any], plan: QuestionPlan) -> str:
    ctx = state.get("phenotype_context") or {}
    cancer = str(ctx.get("cancer_type") or "").strip()
    subtype = str(ctx.get("histology_subtype") or "").strip()
    if subtype:
        pass
        return (
            f"The formal case context records {cancer or 'an unspecified cancer type'} with "
            f"histologic subtype {subtype}. The subtype comes from formal case context and is not "
            "inferred from PCEP, mechanism terms, therapeutic targets, or local spatial evidence."
        )
    pass
    return (
        f"The formal case context identifies {cancer or 'the current cancer context'}, but no "
        "validated histologic subtype is available in the case bundle. PCEP, global mechanism "
        "terms, therapeutic targets and spatial regions are not used to infer an "
        "unsupported subtype."
    )


def _legacy_spatial(
    case_report: dict[str, Any], question: str, plan: QuestionPlan
) -> list[dict[str, Any]]:
    if not plan.return_regions:
        return []
    regions = (case_report.get("mechanism") or {}).get("spatial_regions") or []
    if not regions:
        return []
    routed = RoutedQuestion(
        question_type="spatial_region",
        answerability=ANSWERABLE,
        evidence_targets=["regions", "axes", "ecology_motifs"],
        focus_entities=[x.get("value", "") for x in plan.entities],
        rationale="Validated semantic plan requested spatial grounding.",
    )
    retrieval = retrieve_evidence(case_report, routed)
    tmp = build_grounded_answer(case_report, question, routed, retrieval)
    return list(tmp.get("region_grounding") or [])


def _render_selected_spatial(state: dict[str, Any], plan: QuestionPlan) -> str:
    scope = state.get("spatial_scope") or {}
    local = list(state.get("local_spatial_evidence") or [])
    scope_label = scope.get("region_id") or f"patch_{scope.get('patch_index')}"
    if not local:
        return (
            f"No formal local evidence was retrieved for selected spatial location {scope_label}."
        )
    lead = local[0]
    linked = []
    seen = set()
    for row in lead.get("linked_slide_level_hypotheses") or []:
        key = (row.get("gene_symbol"), row.get("drug_name"), row.get("formal_rank"))
        if key not in seen:
            seen.add(key)
            linked.append(row)
    pass
    pieces = [
        (
            f"Local spatial evidence: in selected {scope_label}, the strongest local term "
            f"evidence is {lead.get('term_name') or lead.get('term_id')} in the "
            f"{lead.get('role') or 'unassigned'} role (mean support "
            f"{lead.get('mean_term_support_score', 0.0):.6f})."
        )
    ]
    if linked:
        labels = ", ".join(
            (
                (
                    f"{r.get('gene_symbol')}–{r.get('drug_name')} (slide-level formal rank "
                    f"{r.get('formal_rank')}, {r.get('pcep')})"
                )
                for r in linked[:4]
            )
        )
        pieces.append(
            f"Linked slide-level evidence: this term/role provenance is connected to {labels}."
        )
    else:
        pieces.append(
            (
                "Linked slide-level evidence: the entity named in the question has no direct "
                "term/role provenance match at this location."
            )
        )
    pieces.append(
        (
            "Boundary: this is local term/role spatial support. PCEP and therapeutic ranking "
            "remain slide-level results and do not establish mutation, response or "
            "treatment choice."
        )
    )
    return " ".join(pieces)


def answer_case_bundle(
    bundle_path: str | Path,
    question: str,
    *,
    use_llm_planner: bool | None = None,
    selected_region_id: str | None = None,
    selected_patch_index: int | None = None,
    conversation_state=None,
    loaded_case=None,
    router_mode: str | None = None,
    _compiled_plan=None,
    _commit_state: bool = True,
) -> dict[str, Any]:
    refused = safety_refusal(question)
    if refused is not None:
        return {
            "case_id": "",
            "sample_id": "",
            "question": question,
            **refused,
            "planner": {"planner": "deterministic_safety", "intents": [], "entities": []},
            "reasoning_state": {},
            "evidence_trace": [],
            "citations": [],
            "region_grounding": [],
            "uncertainty": [
                (
                    "Diagnosis, treatment recommendation and dosing remain outside the "
                    "supported interface."
                )
            ],
        }
    bundle_path = Path(bundle_path)
    (bundle, case_report) = loaded_case or load_case_bundle(bundle_path)
    from vqa.planning.conversation import ConversationState, DiscourseResolver, PlanValidator

    memory = conversation_state if conversation_state is not None else ConversationState()
    memory.bind(
        str(case_report.get("case_id") or case_report.get("sample_id")), str(bundle_path.resolve())
    )
    import os

    mode = router_mode or os.environ.get("PATHOECO_VQA_ROUTER_MODE", "legacy")
    if mode == "semantic_dialogue" and _compiled_plan is None:
        from vqa.answers.grounded_dialogue import answer_dialogue

        return answer_dialogue(
            bundle_path,
            question,
            memory,
            (bundle, case_report),
            use_llm=use_llm_planner is not False,
            spatial_selection={
                k: v
                for (k, v) in {
                    "selected_region_id": selected_region_id,
                    "selected_patch_index": selected_patch_index,
                }.items()
                if v is not None
            },
        )
    if mode == "semantic_contract" and _compiled_plan is None:
        from vqa.planning.request_contract import answer_contract

        return answer_contract(
            bundle_path,
            question,
            memory,
            (bundle, case_report),
            use_llm=use_llm_planner is not False,
        )
    if mode == "semantic_query" and _compiled_plan is None:
        from vqa.planning.hybrid_router import route_semantic_request

        return route_semantic_request(
            bundle_path,
            question,
            memory,
            (bundle, case_report),
            use_llm=use_llm_planner,
            selected_region_id=selected_region_id,
            selected_patch_index=selected_patch_index,
        )
    offset_before = memory.offset
    if _compiled_plan is not None:
        if mode != "semantic_query":
            raise ValueError("Compiled-query adapter is restricted to semantic_query")
        discourse = {
            "intents": _compiled_plan.intents,
            "entities": _compiled_plan.entities,
            "discourse_act": "query",
            "answer_scope": _compiled_plan.answer_scope,
            "offset": 0,
            "drug_list_requested": "therapeutic_evidence" in _compiled_plan.intents,
            "target_list_requested": "target_evidence" in _compiled_plan.intents,
        }
    else:
        discourse = DiscourseResolver().resolve(question, case_report, memory)
    routing = {"mode": "legacy", "source": "legacy_rule_override", "experimental_opt_in": False}
    if _compiled_plan is not None:
        plan = _compiled_plan
        raw_planner = plan.to_dict()
        routing = {"mode": "semantic_query", "source": "validated_compiled_subquery"}
    elif mode == "legacy":
        plan = plan_question(
            question,
            case_report,
            use_llm=use_llm_planner,
            discourse=discourse,
            conversation_context=memory.to_dict(),
        )
        raw_planner = plan.to_dict()
        plan = PlanValidator().normalize(plan, discourse, case_report)
    else:
        from vqa.planning.hybrid_router import route

        decision = route(
            question, case_report, memory, discourse, mode=mode, use_llm=use_llm_planner
        )
        routing = decision.audit
        raw_planner = decision.raw_plan
        plan = decision.plan
        if plan is None:
            memory.offset = offset_before
            errors = routing["validation"]["errors"]
            unavailable = any(
                (
                    e["code"] in {"LLM_OR_SCHEMA_FAILURE", "SEMANTIC_PLANNER_DISABLED"}
                    for e in errors
                )
            )
            return {
                "case_id": memory.case_id,
                "sample_id": case_report.get("sample_id"),
                "question": question,
                "answerability": "planning_unavailable" if unavailable else "needs_clarification",
                "answer_type": "planning_error",
                "answer": "Planning unavailable, query not executed."
                if unavailable
                else "Invalid query plan. see planning_errors.",
                "planner": raw_planner or {},
                "raw_planner": raw_planner,
                "routing": routing,
                "planner_constraints_changed_intents_or_entities": False,
                "planning_errors": errors,
                "claims": [],
                "citations": [],
                "reasoning_state": {},
                "evidence_trace": [],
                "region_grounding": [],
                "uncertainty": ["No evidence operation was executed for this rejected plan."],
            }
    if selected_region_id is None:
        selected_region_id = next(
            (e["value"] for e in plan.entities if e["type"] == "region"), None
        )
    if selected_region_id is not None or selected_patch_index is not None:
        plan.return_regions = True
        if "spatial_grounding" not in plan.intents:
            plan.intents.append("spatial_grounding")
    state = execute_plan(case_report, plan)
    state["previous_answer_evidence"] = dict(memory.last_evidence_record)
    if "previous_answer_verification" in plan.intents:
        state["conclusion_type"] = "previous_answer_verification"
        state["citations"] = list(memory.last_evidence_record.get("citations", []))
    formal_spatial = {
        "available": False,
        "region_grounding": [],
        "local_evidence": [],
        "spatial_scope": None,
    }
    if (
        (plan.return_regions or selected_region_id is not None or selected_patch_index is not None)
        and isinstance(bundle, dict)
        and bundle.get("spatial_provenance_uri")
    ):
        formal_spatial = resolve_formal_spatial_evidence(
            bundle,
            bundle_path,
            state,
            selected_region_id=selected_region_id,
            selected_patch_index=selected_patch_index,
        )
    regions = list(formal_spatial.get("region_grounding") or [])
    spatial_receipt = {}
    if (
        plan.return_regions
        and case_report.get("spatial_evidence")
        and (
            not regions
            or (
                mode == "semantic_query"
                and case_report["spatial_evidence"].get("kind") == "canonical_pathway_patch_scores"
            )
        )
    ):
        if mode == "semantic_query":
            from vqa.spatial.spatial_queries import query_spatial

            spatial_query = query_spatial(
                case_report,
                state,
                plan.spatial_parameters,
                selected_patch_index=selected_patch_index,
            )
        else:
            from vqa.spatial.spatial_region_resolver import resolve_current_spatial_evidence

            spatial_query = resolve_current_spatial_evidence(
                case_report, state, selected_patch_index=selected_patch_index, with_receipt=True
            )
        regions = spatial_query["records"]
        spatial_receipt = spatial_query["query_receipt"]
    if (
        not regions
        and (not (mode == "semantic_query" and spatial_receipt))
        and (spatial_receipt.get("status") not in {"completed", "completed_no_match"})
        and (not (isinstance(bundle, dict) and bundle.get("txgame_uri")))
    ):
        regions = _legacy_spatial(case_report, question, plan)
    state["spatial_query_receipt"] = spatial_receipt
    state["region_grounding"] = regions
    state["spatial_available"] = bool(formal_spatial.get("available") or regions)
    state["spatial_scope"] = formal_spatial.get("spatial_scope")
    state["local_spatial_evidence"] = list(formal_spatial.get("local_evidence") or [])
    state["direct_patch_level_pcep"] = bool(formal_spatial.get("direct_patch_level_pcep", False))
    if formal_spatial.get("provenance"):
        state["spatial_provenance"] = formal_spatial["provenance"]
    for local in state["local_spatial_evidence"][:8]:
        state["evidence_trace"].append(
            {
                "kind": "local_spatial_term_evidence",
                "label": f"{local.get('term_name') or local.get('term_id')} · {local.get('role')}",
                "detail": (
                    f"mean support={local.get('mean_term_support_score', 0.0):.6f}; "
                    f"patches={local.get('support_patch_count', 0)}"
                ),
                "term": local.get("term_name") or local.get("term_id"),
                "ecological_role": local.get("role"),
                "spatial_scope": state["spatial_scope"],
                "citations": [f"formal_spatial:{state['spatial_scope']}"]
                if state["spatial_scope"]
                else [],
            }
        )
    from vqa.answers.answer_composer import AnswerComposer, validate_claims

    composed = AnswerComposer().compose(case_report, state, plan, discourse)
    validation = validate_claims(composed, state, case_report)
    from vqa.evidence.case_context import claim_source_citation

    for claim in composed["claims"]:
        value = claim["value"]
        if (
            claim["source"] == "region_grounding"
            and isinstance(value, dict)
            and value.get("source")
        ):
            state["citations"].append(
                value["source"] + "#" + str(value.get("patch_index", value.get("region_id")))
            )
        else:
            citation = claim_source_citation(claim, case_report)
            if citation:
                state["citations"].append(citation)
    state["citations"] = list(dict.fromkeys(state["citations"]))
    answer = composed["answer"]
    sample_id = (
        str(case_report.get("sample_id") or bundle.get("slide_id") or bundle.get("case_id") or "")
        if isinstance(bundle, dict)
        else str(case_report.get("sample_id") or "")
    )
    result = {
        "focal_entities": composed["focal_entities"],
        "claims": composed["claims"],
        "factual_validation": validation,
        "case_id": str((bundle.get("case_id") if isinstance(bundle, dict) else None) or sample_id),
        "sample_id": sample_id,
        "question": question,
        "answerability": "answerable"
        if state.get("evidence_rows")
        or state.get("region_grounding")
        or state.get("local_spatial_evidence")
        or (state.get("mechanism_context") or {}).get("formal_terms")
        or state.get("pcep_context")
        or (state.get("phenotype_context") or {}).get("histology_subtype_supported")
        else "partially_answerable",
        "answer_type": "capability" if "capability" in plan.intents else state["conclusion_type"],
        "answer": answer,
        "planner": plan.to_dict(),
        "raw_planner": raw_planner,
        "routing": routing,
        "planner_constraints_changed_intents_or_entities": raw_planner["intents"] != plan.intents
        or raw_planner["entities"] != plan.entities,
        "reasoning_state": state,
        "evidence_trace": list(state.get("evidence_trace") or []),
        "citations": list(state.get("citations") or []),
        "region_grounding": list(state.get("region_grounding") or []),
        "uncertainty": [
            "Therapeutic evidence is hypothesis-generating and not a treatment recommendation.",
            (
                "The LLM may plan which evidence to query, but all reported case facts are "
                "retrieved by the deterministic executor."
            ),
            (
                "Local patch/region term-role support is distinct from slide-level PCEP and "
                "therapeutic ranking."
            ),
        ],
    }
    if plan.intents == ["capability"]:
        result["answerability"] = "answerable"
    elif plan.intents == ["clarification"]:
        result["answerability"] = "needs_clarification"
    elif plan.intents == ["phenotype_context"] and (
        not state["phenotype_context"].get("histology_subtype_supported")
    ):
        result["answerability"] = "partially_answerable"
    missing = []
    if "phenotype_context" in plan.intents and (
        not state["phenotype_context"].get("histology_subtype_supported")
    ):
        missing.append("validated_histology_subtype")
    if "spatial_grounding" in plan.intents and (not (regions or state["local_spatial_evidence"])):
        missing.append("matched_spatial_evidence")
    if set(plan.intents) & {"target_evidence", "therapeutic_comparison"} and (
        not state["evidence_rows"]
    ):
        missing.append("matched_target_evidence")
    if "therapeutic_evidence" in plan.intents and (
        not any((r.get("drug_name") for r in state["evidence_rows"]))
    ):
        missing.append("matched_drug_database_link")
    state["missing_evidence"] = missing
    if missing:
        result["answerability"] = "partially_answerable"
    elif composed["claims"]:
        result["answerability"] = "answerable"
    if "sec_numeric" in plan.intents:
        available = state.get("sec_records") or []
        if not available or any((r["value"] is None for r in available)):
            state["missing_evidence"].append("matched_finite_SEC_value")
            result["answerability"] = "partially_answerable"
    if "cohort_association" in plan.intents and (not state.get("cohort_records")):
        state["missing_evidence"].append("matched_cohort_effect")
        result["answerability"] = "partially_answerable"
    if "previous_answer_verification" in plan.intents and (not state["previous_answer_evidence"]):
        result["answerability"] = "partially_answerable"
    if _commit_state:
        memory.update(question, result)
    return result


class ConversationSession:
    def __init__(self, bundle_path, *, use_llm_planner=None, router_mode=None):
        from vqa.planning.conversation import ConversationState

        self.bundle_path = Path(bundle_path).resolve()
        self.loaded_case = load_case_bundle(self.bundle_path)
        self.state = ConversationState()
        self.use_llm_planner = use_llm_planner
        self.router_mode = router_mode
        self.last_result = None

    def ask(self, question, **kwargs):
        result = answer_case_bundle(
            self.bundle_path,
            question,
            use_llm_planner=self.use_llm_planner,
            conversation_state=self.state,
            loaded_case=self.loaded_case,
            router_mode=kwargs.pop("router_mode", getattr(self, "router_mode", None)),
            **kwargs,
        )
        if result.get("planner", {}).get("planner") == "deterministic_safety":
            self.state.update(question, result)
        self.last_result = result
        return result

    def clear(self):
        from vqa.planning.conversation import ConversationState

        self.state = ConversationState()
        self.last_result = None
