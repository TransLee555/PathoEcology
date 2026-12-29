from __future__ import annotations

import re

from workbench.config import get_settings
from workbench.schemas.qa import Citation, Guardrail, QARequest, QAResponse, RegionGrounding
from workbench.services.case_bundle_service import CaseBundleService
from workbench.services.private_case_evidence_service import PrivateCaseEvidenceService

UNSAFE_DIAGNOSIS = ("diagnose", "diagnosis")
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
TXGAME_EVIDENCE_TERMS = (
    "txgame",
    "drug evidence",
    "candidate drug",
    "candidate target",
    "target evidence",
    "evidence chain",
)
CONTEXT_TERMS = ("hcc", "hepatocellular", "liver cancer", "liver")
USER_EVIDENCE_TERMS = ("if we know", "assuming", "suppose")
BIOMARKER_EVIDENCE_TERMS = ("ihc", "fish", "ngs", "marker", "biomarker")
HARD_RECOMPUTE_TERMS = ("recompute", "rerun")
RECOMPUTE_TERMS = ("counterfactual", "recompute", "rerun", "update", "mechanism summary")
FOCUSED_EVIDENCE_TERMS = (
    "why",
    "which",
    "where",
    "evidence",
    "mechanism",
    "pathway",
    "axis",
    "region",
    "compartment",
    "target",
    "drug",
)


class BoundedQAService:
    def has_case(self, case_id: str) -> bool:
        return CaseBundleService().get_case_bundle(case_id) is not None

    def answer(self, case_id: str, request: QARequest, session_id: str | None = None) -> QAResponse:
        from vqa.interactive_engine import safety_refusal

        refusal = safety_refusal(request.question)
        if refusal is not None:
            return QAResponse(
                case_id=case_id,
                question=request.question,
                **refusal,
                planner={"planner": "deterministic_safety", "intents": [], "entities": []},
            )
        from vqa.answers.clinical_boundary import mixed_research_treatment

        mixed = mixed_research_treatment(request.question)
        question_lower = request.question.lower()
        if any((token in question_lower for token in UNSAFE_DIAGNOSIS)):
            return QAResponse(
                case_id=case_id,
                question=request.question,
                answerability="out_of_scope_refused",
                answer_type="unsafe_diagnosis",
                answer=(
                    "The system cannot provide a clinical diagnosis. It can summarize mechanism "
                    "evidence in the current case bundle."
                ),
                uncertainty=[
                    (
                        "Diagnosis must be made by qualified clinical review, not by this "
                        "exploratory system."
                    )
                ],
                planner={"planner": "deterministic_safety", "intents": [], "entities": []},
                guardrail=Guardrail(diagnosis=True),
            )
        if not mixed and any((token in question_lower for token in UNSAFE_TREATMENT)):
            return QAResponse(
                case_id=case_id,
                question=request.question,
                answerability="out_of_scope_refused",
                answer_type="unsafe_treatment_recommendation",
                answer=(
                    "The system cannot recommend treatment, drugs or dosing. It can show "
                    "exploratory target/drug evidence with uncertainty."
                ),
                uncertainty=[
                    "Therapeutic evidence is hypothesis-generating and not a treatment recommendation."
                ],
                planner={"planner": "deterministic_safety", "intents": [], "entities": []},
                guardrail=Guardrail(treatment_recommendation=True, dosing=True),
            )
        service = CaseBundleService()
        formal_bundle = service.get_case_bundle(case_id)
        if isinstance(formal_bundle, dict) and str(formal_bundle.get("txgame_uri") or "").strip():
            bundle_path = service.get_bundle_path(case_id)
            if bundle_path is not None:
                try:
                    from workbench.services.web_dialogue_service import answer_web_dialogue

                    core = answer_web_dialogue(
                        bundle_path,
                        request.question,
                        session_id=session_id,
                        selected_region_id=request.selected_region_id,
                        selected_patch_index=request.selected_patch_index,
                    )
                    citations = [
                        Citation(evidence_id=str(cid), source_table="formal_ecology_case_bundle")
                        for cid in core.get("citations") or []
                    ][:24]
                    regions = [
                        RegionGrounding(**row)
                        for row in core.get("region_grounding") or []
                        if isinstance(row, dict) and row.get("region_id")
                    ]
                    return QAResponse(
                        case_id=case_id,
                        question=request.question,
                        answerability=str(core.get("answerability") or "partially_answerable"),
                        answer_type=str(core.get("answer_type") or "interactive_planner_executor"),
                        answer=str(core.get("answer") or ""),
                        citations=citations if request.return_citations else [],
                        region_grounding=regions if request.return_regions else [],
                        uncertainty=list(core.get("uncertainty") or []),
                        planner=dict(core.get("planner") or {}),
                        evidence_trace=list(core.get("evidence_trace") or []),
                        reasoning_state=dict(core.get("reasoning_state") or {}),
                        routing=dict(core.get("routing") or {}),
                        task_dispatch=dict(core.get("web_dispatch") or {}),
                        requests=list(core.get("requests") or []),
                        coverage=dict(core.get("coverage") or {}),
                        query_results=list(core.get("query_results") or []),
                        planning_errors=list(core.get("planning_errors") or []),
                        source_links=list(core.get("source_links") or []),
                        answer_generation={
                            k: v
                            for (k, v) in (core.get("answer_generation") or {}).items()
                            if k in {"status", "review_status", "error"}
                        },
                        guardrail=Guardrail(**dict(core.get("guardrail") or {})),
                    )
                except KeyError:
                    return QAResponse(
                        case_id=case_id,
                        question=request.question,
                        answerability="partially_answerable",
                        answer_type="invalid_spatial_context",
                        answer=(
                            "The selected region is unavailable for this slide. Clear the selection "
                            "or choose another region on the map."
                        ),
                        uncertainty=["The selected region could not be checked."],
                        planner={
                            "planner": "deterministic_formal_error",
                            "intents": [],
                            "entities": [],
                        },
                        guardrail=Guardrail(),
                    )
                except Exception as exc:
                    return QAResponse(
                        case_id=case_id,
                        question=request.question,
                        answerability="partially_answerable",
                        answer_type="formal_engine_unavailable",
                        answer="The workbench could not retrieve the evidence for this question.",
                        uncertainty=[f"Evidence retrieval failed ({type(exc).__name__})."],
                        planner={
                            "planner": "deterministic_formal_error",
                            "intents": [],
                            "entities": [],
                        },
                        guardrail=Guardrail(),
                    )
            return QAResponse(
                case_id=case_id,
                question=request.question,
                answerability="partially_answerable",
                answer_type="formal_bundle_unavailable",
                answer="The workbench could not open the evidence records for this slide.",
                uncertainty=["Case evidence is unavailable."],
                planner={"planner": "deterministic_formal_error", "intents": [], "entities": []},
                guardrail=Guardrail(),
            )
        private_service = PrivateCaseEvidenceService()
        if private_service.has_graph(case_id):
            try:
                bounded_answer = private_service.answer_bounded(
                    case_id=case_id, question=request.question
                )
            except Exception:
                bounded_answer = None
            if bounded_answer:
                (citations, regions) = _current_bundle_trace(service, case_id, request)
                return QAResponse(
                    case_id=case_id,
                    question=request.question,
                    answerability="answerable",
                    answer_type="private_case_graph_bounded_answer",
                    answer=bounded_answer,
                    citations=citations if request.return_citations else [],
                    region_grounding=regions if request.return_regions else [],
                    uncertainty=[
                        (
                            "User-supplied case evidence is preserved with provenance and is not "
                            "automatically treated as independently verified."
                        ),
                        "Therapeutic evidence is hypothesis-generating and not a treatment recommendation.",
                    ],
                )
        if get_settings().public_mode and (not self.has_case(case_id)):
            return QAResponse(
                case_id=case_id,
                question=request.question,
                answerability="not_ready",
                answer_type="public_preview",
                answer=(
                    "Evidence-bounded VQA will be available after the uploaded WSI has completed "
                    "the analysis pipeline."
                ),
                uncertainty=[
                    "No slide-level PathoEcology evidence bundle has been generated for this case yet."
                ],
                guardrail=Guardrail(),
            )
        if _is_txgame_evidence_request(question_lower):
            preview = service.get_txgame_preview(case_id, limit=6) or {
                "targets": [],
                "drugs": [],
                "chains": [],
            }
            return QAResponse(
                case_id=case_id,
                question=request.question,
                answerability="answerable",
                answer_type="txgame_evidence_summary",
                answer=_render_txgame_answer(preview),
                citations=_txgame_citations(preview) if request.return_citations else [],
                uncertainty=[
                    (
                        "Target and drug evidence output is exploratory mechanism-linked "
                        "evidence, not treatment recommendation."
                    ),
                    "Drug links are shown with evidence tier and reportability status when available.",
                ],
            )
        if _is_user_evidence_interpretation(question_lower):
            (citations, regions) = _current_bundle_trace(service, case_id, request)
            return QAResponse(
                case_id=case_id,
                question=request.question,
                answerability="conditional_interpretation",
                answer_type="user_provided_evidence_context",
                answer=(
                    "Additional evidence can change how we interpret a target or drug association. "
                    "The saved report still reflects the original analysis. Updating its rankings "
                    "requires a new analysis with the additional evidence."
                ),
                citations=citations,
                region_grounding=regions,
                uncertainty=["The workbench has not independently verified the supplied evidence."],
            )
        if _is_counterfactual_context_request(question_lower):
            return QAResponse(
                case_id=case_id,
                question=request.question,
                answerability="requires_counterfactual_run",
                answer_type="counterfactual_context_recompute",
                answer=(
                    "The current VQA can explain the existing integrated target and drug evidence "
                    "case bundle, but it must not silently rewrite the Mechanism summary for a "
                    "new cancer context. For a liver-cancer counterfactual, the system should "
                    "start a separate context-specific run using cached WSI features, re-run "
                    "pathway-axis inference, spatial game attribution and target and drug "
                    "knowledge-graph perturbation, then publish an updated Mechanism summary as a "
                    "separate counterfactual report bundle for side-by-side comparison."
                ),
                uncertainty=[
                    (
                        "No liver-context counterfactual bundle has been generated for this case "
                        "in the current dialogue."
                    ),
                    "Changing cancer context is a new model run, not a free-text VQA rewrite.",
                ],
            )
        focused = _question_focused_answer(service, case_id, request)
        if focused is not None:
            return focused
        vqa = service.get_vqa_answer(case_id)
        if isinstance(vqa, dict) and vqa.get("answerability") == "answerable":
            citations = [
                Citation(
                    evidence_id=str(
                        item.get("citation_id") or item.get("evidence_id") or f"E_{i:03d}"
                    ),
                    source_table=item.get("source"),
                    source_row_id=str(item.get("rank")) if item.get("rank") is not None else None,
                )
                for (i, item) in enumerate(vqa.get("retrieval_trace") or [])
                if isinstance(item, dict)
            ][:8]
            regions = _region_groundings_from_vqa(service, case_id, vqa)
            return QAResponse(
                case_id=case_id,
                question=request.question,
                answerability=str(vqa.get("answerability") or "answerable"),
                answer_type=str(vqa.get("question_type") or "mechanism_summary"),
                answer=str(
                    vqa.get("grounded_answer")
                    or vqa.get("short_answer")
                    or "Mechanism evidence is available for this slide."
                ),
                citations=citations if request.return_citations else [],
                region_grounding=regions if request.return_regions else [],
                uncertainty=[
                    (
                        "This is model-derived mechanism evidence, not diagnosis or treatment "
                        "recommendation."
                    ),
                    (
                        "Current online VQA uses the generated case bundle and may not cover "
                        "arbitrary follow-up questions yet."
                    ),
                ],
            )
        evidence = service.get_evidence(case_id, limit=5)
        if not evidence:
            return QAResponse(
                case_id=case_id,
                question=request.question,
                answerability="insufficient_evidence",
                answer_type="insufficient_evidence",
                answer="No sufficient evidence items were found for this case bundle.",
                uncertainty=["The current MVP only answers from exported evidence_items."],
            )
        citations = [
            Citation(
                evidence_id=str(row.get("evidence_id", f"E_{i:03d}")),
                source_table=row.get("source_table"),
                source_row_id=str(row.get("source_row_id"))
                if row.get("source_row_id") is not None
                else None,
            )
            for (i, row) in enumerate(evidence[:3])
        ]
        titles = [
            str(row.get("title") or row.get("evidence_type") or row.get("evidence_id"))
            for row in evidence[:3]
        ]
        return QAResponse(
            case_id=case_id,
            question=request.question,
            answerability="partially_answerable",
            answer_type="mechanism_summary",
            answer="The current case bundle contains mechanism evidence related to: "
            + "; ".join(titles)
            + ".",
            citations=citations if request.return_citations else [],
            uncertainty=[
                "This MVP response is evidence-bounded and does not use open-ended image diagnosis."
            ],
        )


def _grid_to_pixel(value: object) -> float | None:
    try:
        return float(value) * 512.0
    except Exception:
        return None


def _is_counterfactual_context_request(question_lower: str) -> bool:
    has_context = any((token in question_lower for token in CONTEXT_TERMS))
    has_recompute = any((token in question_lower for token in HARD_RECOMPUTE_TERMS))
    return has_context and has_recompute


def _is_user_evidence_interpretation(question_lower: str) -> bool:
    has_user_evidence = any((token in question_lower for token in USER_EVIDENCE_TERMS))
    has_biomarker = any((token in question_lower for token in BIOMARKER_EVIDENCE_TERMS))
    has_conditional_biomarker = (
        "if " in question_lower or "suggests" in question_lower or "shows" in question_lower
    ) and has_biomarker
    hard_recompute = any((token in question_lower for token in HARD_RECOMPUTE_TERMS))
    return (has_user_evidence or has_conditional_biomarker) and (not hard_recompute)


def _is_txgame_evidence_request(question_lower: str) -> bool:
    return any((token in question_lower for token in TXGAME_EVIDENCE_TERMS))


def _is_focused_evidence_request(question_lower: str) -> bool:
    return any((token in question_lower for token in FOCUSED_EVIDENCE_TERMS))


def _question_terms(question: str) -> list[str]:
    raw = re.findall("[A-Za-z0-9_:+/.-]{2,}|[\\u4e00-\\u9fff]{2,}", question.lower())
    stop = {
        "the",
        "and",
        "for",
        "with",
        "this",
        "that",
        "what",
        "which",
        "where",
        "why",
        "how",
        "evidence",
        "mechanism",
        "pathway",
        "axis",
        "region",
        "drug",
        "target",
    }
    terms = []
    for item in raw:
        token = item.strip("_:-/+")
        if not token or token in stop:
            continue

        terms.append(token)
    return list(dict.fromkeys(terms))[:12]


def _row_text(row: dict[str, object], fields: list[str]) -> str:
    return " ".join((str(row.get(field) or "") for field in fields)).lower()


def _rank_evidence_for_question(
    evidence: list[dict[str, object]], terms: list[str]
) -> list[dict[str, object]]:
    fields = ["title", "gene_symbol", "drug_name", "text", "evidence_type", "source_table"]
    ranked: list[tuple[float, int, dict[str, object]]] = []
    for i, row in enumerate(evidence):
        text = _row_text(row, fields)
        overlap = sum((1 for term in terms if term and term.lower() in text))
        confidence = _safe_number(row.get("confidence"))
        allowed = 1.0 if bool(row.get("allowed_for_vqa", True)) else 0.0
        score = 2.0 * overlap + 0.5 * confidence + allowed
        ranked.append((score, i, row))
    ranked.sort(key=lambda x: (x[0], -x[1]), reverse=True)
    return [row for (score, _, row) in ranked if score > 0][:8]


def _rank_regions_for_question(
    service: CaseBundleService, case_id: str, terms: list[str]
) -> list[RegionGrounding]:
    rows = service.get_regions(case_id, limit=20000) or []
    if not rows:
        return []
    ranked: list[tuple[float, int, dict[str, object]]] = []
    fields = ["region_id", "top_terms", "top_axes", "top_morphologies", "routing_bucket"]
    for i, row in enumerate(rows):
        text = _row_text(row, fields)
        overlap = sum((1 for term in terms if term and term.lower() in text))
        saliency = _safe_number(row.get("routing_priority"), _safe_number(row.get("saliency")))
        q_value = _safe_number(row.get("saliency_q_bh"), 1.0)
        q_bonus = max(0.0, 1.0 - min(q_value, 1.0))
        score = 2.0 * overlap + 0.25 * saliency + 0.25 * q_bonus
        ranked.append((score, i, row))
    ranked.sort(key=lambda x: (x[0], -x[1]), reverse=True)
    out: list[RegionGrounding] = []
    for _, _, row in ranked[:5]:
        region_id = str(row.get("region_id") or f"region_{len(out) + 1}")
        detail = service.get_region_detail(case_id, region_id, top_n=1)
        region = detail.get("region") if isinstance(detail, dict) else {}
        if isinstance(region, dict) and region.get("x") is not None:
            out.append(
                RegionGrounding(
                    region_id=region_id,
                    x=float(region.get("x")),
                    y=float(region.get("y")),
                    w=float(region.get("w") or 1024.0),
                    h=float(region.get("h") or 1024.0),
                    overlay_layer="question_focused_region",
                )
            )
    return out


def _question_focused_answer(
    service: CaseBundleService, case_id: str, request: QARequest
) -> QAResponse | None:
    question_lower = request.question.lower()
    if not _is_focused_evidence_request(question_lower):
        return None
    terms = _question_terms(request.question)
    evidence = service.get_evidence(case_id, limit=300) or []
    if not evidence:
        return None
    ranked = _rank_evidence_for_question(evidence, terms)
    if not ranked:
        ranked = evidence[:5]
    citations = [
        Citation(
            evidence_id=str(row.get("evidence_id", f"E_{i:03d}")),
            source_table=str(row.get("source_table") or "") or None,
            source_row_id=str(row.get("source_row_id"))
            if row.get("source_row_id") is not None
            else None,
        )
        for (i, row) in enumerate(ranked[:5])
    ]
    regions = _rank_regions_for_question(service, case_id, terms) if request.return_regions else []
    answer = _render_question_focused_answer(request.question, terms, ranked)
    return QAResponse(
        case_id=case_id,
        question=request.question,
        answerability="partially_answerable",
        answer_type="question_focused_evidence_reorganization",
        answer=answer,
        citations=citations if request.return_citations else [],
        region_grounding=regions,
        uncertainty=[
            "The answer reorganizes existing case-bundle evidence according to the user question.",
            (
                "It does not rerun mechanism inference, spatial attribution or target and drug "
                "evidence analysis."
            ),
            (
                "Clinical context supplied by the user is treated as a conditional premise unless "
                "it is present in the case bundle."
            ),
        ],
    )


def _render_question_focused_answer(
    question: str, terms: list[str], ranked: list[dict[str, object]]
) -> str:
    focus = ", ".join(terms[:6]) if terms else "the requested mechanism context"
    parts = [
        f"I reorganized the existing case evidence around: {focus}.",
        "Most relevant evidence items:",
    ]
    for row in ranked[:5]:
        title = str(
            row.get("title") or row.get("evidence_type") or row.get("evidence_id") or "evidence"
        )
        gene = str(row.get("gene_symbol") or "").strip()
        drug = str(row.get("drug_name") or "").strip()
        conf = _fmt(row.get("confidence"))
        label = title
        if gene and gene.lower() != "nan":
            label += f", gene={gene}"
        if drug and drug.lower() != "nan":
            label += f", drug={drug}"
        parts.append(f"{label} (confidence={conf}).")
    parts.append(
        (
            "This is a question-focused evidence view. It can change the ordering of displayed "
            "evidence, but it does not overwrite the formal report."
        )
    )
    return " ".join(parts)


def _render_txgame_answer(preview: dict[str, list[dict[str, object]]]) -> str:
    targets = preview.get("targets") or []
    drugs = preview.get("drugs") or []
    contextual_links = preview.get("contextual_drug_links") or []
    chains = preview.get("chains") or []
    parts = ["Target and drug evidence available for this case bundle:"]
    if targets:
        target_bits = [
            (
                f"{row.get('gene_symbol')} (score={_fmt(row.get('final_target_score'))}, "
                f"mech={_fmt(row.get('mechanism_confidence'))})"
            )
            for row in targets[:5]
        ]
        parts.append("Top candidate targets: " + "; ".join(target_bits) + ".")
    if drugs:
        drug_bits = [
            (
                f"{row.get('drug_name')} -> {row.get('gene_symbol')} "
                f"({row.get('evidence_state') or row.get('evidence_tier') or 'state NA'}, "
                f"{row.get('reportable_status') or row.get('recommendation_status') or 'status NA'}, "
                f"score={_fmt(row.get('drug_score'))})"
            )
            for row in drugs[:5]
        ]
        parts.append("Reportable drug hypotheses: " + "; ".join(drug_bits) + ".")
    else:
        parts.append("No reportable drug hypothesis passed the current evidence gate.")
    if contextual_links:
        low_bits = [
            (
                f"{row.get('drug_name')} -> {row.get('gene_symbol')} "
                f"({row.get('evidence_tier') or 'tier NA'}, "
                f"{row.get('reportable_status') or 'status NA'})"
            )
            for row in contextual_links[:3]
        ]
        parts.append(
            "Low-tier contextual links retained for audit, not reporting: "
            + "; ".join(low_bits)
            + "."
        )
    if chains:
        chain_bits = [
            (
                f"{row.get('gene_symbol') or 'target'} via "
                f"{row.get('term_name') or row.get('axis_name') or 'mechanism evidence'} "
                f"({row.get('chain_status') or 'chain'}, score={_fmt(row.get('chain_score'))})"
            )
            for row in chains[:3]
        ]
        parts.append("Supporting evidence chains: " + "; ".join(chain_bits) + ".")
    parts.append(
        "This is a hypothesis-ranking view and should not be interpreted as a drug recommendation."
    )
    return " ".join(parts)


def _txgame_citations(preview: dict[str, list[dict[str, object]]]) -> list[Citation]:
    out: list[Citation] = []
    for i, _ in enumerate((preview.get("targets") or [])[:3]):
        out.append(
            Citation(
                evidence_id=f"tx_target:{i + 1}",
                source_table="candidate_target_features",
                source_row_id=str(i + 1),
            )
        )
    for i, _ in enumerate((preview.get("drugs") or [])[:3]):
        out.append(
            Citation(
                evidence_id=f"tx_drug:{i + 1}",
                source_table="candidate_target_drugs",
                source_row_id=str(i + 1),
            )
        )
    for i, _ in enumerate((preview.get("contextual_drug_links") or [])[:3]):
        out.append(
            Citation(
                evidence_id=f"tx_contextual_link:{i + 1}",
                source_table="candidate_target_drugs",
                source_row_id=str(i + 1),
            )
        )
    for i, _ in enumerate((preview.get("chains") or [])[:3]):
        out.append(
            Citation(
                evidence_id=f"tx_chain:{i + 1}",
                source_table="sample_tx_evidence_chains",
                source_row_id=str(i + 1),
            )
        )
    return out[:8]


def _fmt(value: object) -> str:
    try:
        return f"{float(value):.3f}"
    except Exception:
        return "NA"


def _safe_number(value: object, default: float = 0.0) -> float:
    try:
        out = float(value)
    except Exception:
        return default
    return out if out == out else default


def _current_bundle_trace(
    service: CaseBundleService, case_id: str, request: QARequest
) -> tuple[list[Citation], list[RegionGrounding]]:
    vqa = service.get_vqa_answer(case_id)
    citations: list[Citation] = []
    regions: list[RegionGrounding] = []
    if isinstance(vqa, dict):
        citations = [
            Citation(
                evidence_id=str(item.get("citation_id") or item.get("evidence_id") or f"E_{i:03d}"),
                source_table=item.get("source"),
                source_row_id=str(item.get("rank")) if item.get("rank") is not None else None,
            )
            for (i, item) in enumerate(vqa.get("retrieval_trace") or [])
            if isinstance(item, dict)
        ][:8]
        regions = _region_groundings_from_vqa(service, case_id, vqa)
    return (
        citations if request.return_citations else [],
        regions if request.return_regions else [],
    )


def _region_groundings_from_vqa(
    service: CaseBundleService, case_id: str, vqa: dict[str, object]
) -> list[RegionGrounding]:
    regions: list[RegionGrounding] = []
    for item in vqa.get("region_grounding") or []:
        if not isinstance(item, dict) or not item.get("region_id"):
            continue
        region_id = str(item.get("region_id"))
        detail = service.get_region_detail(case_id, region_id, top_n=1)
        region = detail.get("region") if isinstance(detail, dict) else {}
        if isinstance(region, dict) and region.get("x") is not None:
            regions.append(
                RegionGrounding(
                    region_id=region_id,
                    x=float(region.get("x")),
                    y=float(region.get("y")),
                    w=float(region.get("w") or 1024.0),
                    h=float(region.get("h") or 1024.0),
                    overlay_layer="spatial_region",
                )
            )
            continue
        bbox = item.get("bbox") if isinstance(item.get("bbox"), dict) else {}
        regions.append(
            RegionGrounding(
                region_id=region_id,
                x=_grid_to_pixel(bbox.get("bbox_x1")) if isinstance(bbox, dict) else None,
                y=_grid_to_pixel(bbox.get("bbox_y1")) if isinstance(bbox, dict) else None,
                w=512.0,
                h=512.0,
                overlay_layer="spatial_region",
            )
        )
    return regions[:5]
