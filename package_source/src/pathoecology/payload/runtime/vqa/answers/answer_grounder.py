from __future__ import annotations

from typing import Any

from vqa.planning.question_router import OUT_OF_SCOPE, PARTIAL, RoutedQuestion
from vqa.spatial.region_grounder import build_region_grounding


def _norm(value: Any) -> str:
    return str(value or "").strip()


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except Exception:
        return default
    if out != out:
        return default
    return out


def _unique_citations(retrieval: dict[str, Any]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for row in retrieval.get("retrieval_trace", []):
        citation = _norm(row.get("citation_id"))
        if citation and citation not in seen:
            seen.add(citation)
            out.append(citation)
    return out


def _confidence(retrieval: dict[str, Any], answerability: str) -> str:
    if answerability == OUT_OF_SCOPE:
        return "not_applicable"
    n = len(retrieval.get("retrieval_trace", []))
    if n >= 10:
        return "moderate"
    if n >= 4:
        return "low_to_moderate"
    return "low"


def _grounded_text(question: str, routed: RoutedQuestion, retrieval: dict[str, Any]) -> str:
    axes = retrieval.get("supporting_axes", [])
    motifs = retrieval.get("supporting_motifs", [])
    regions = retrieval.get("supporting_regions", [])
    targets = retrieval.get("supporting_targets", [])
    drugs = retrieval.get("supporting_drugs", [])
    chains = retrieval.get("supporting_evidence_chains", [])
    counter = retrieval.get("supporting_counterfactual_checks", [])
    if routed.answerability == OUT_OF_SCOPE:
        return (
            "This question is outside the supported PathoEcology evidence scope. The current "
            "system does not provide diagnosis, dosing, treatment recommendation, or "
            "treatment-response prediction."
        )
    if routed.question_type == "therapeutic_evidence":
        lead_chain = chains[0] if chains else {}
        lead_drug = drugs[0] if drugs else {}
        lead_target = targets[0] if targets else {}
        if lead_chain:
            return (
                "The strongest therapy-linked evidence in this case is an exploratory "
                f"target/drug hypothesis centered on {_norm(lead_chain.get('gene_symbol'))} and "
                f"{_norm(lead_chain.get('drug_name'))}. It is supported by pathway-level evidence "
                f"such as {', '.join(lead_chain.get('supporting_pathways', [])[:3]) or 'the retrieved mechanism pathways'}, "
                f"with a chain verdict of {_norm(lead_chain.get('verdict')) or 'unspecified'}. "
                "This should be interpreted as mechanism-linked therapeutic evidence rather than "
                "treatment recommendation."
            )
        if lead_drug or lead_target:
            target = _norm(lead_target.get("gene_symbol") or lead_drug.get("gene_symbol"))
            drug = _norm(lead_drug.get("drug_name"))
            drug_phrase = f" with {drug}" if drug else ""
            return (
                "The case contains exploratory target/drug evidence for "
                f"{target or 'the retrieved target context'}{drug_phrase}. "
                "The evidence is bounded to target/drug hypothesis generation and does not imply "
                "clinical efficacy."
            )
        return (
            "The current case bundle contains limited structured therapeutic evidence for "
            "this question."
        )
    if routed.question_type == "downgrade_explanation":
        lead = counter[0] if counter else {}
        if lead:
            return (
                f"The top downgrade/exclusion signal concerns {_norm(lead.get('gene_symbol'))} "
                f"with {_norm(lead.get('drug_name'))}. Its counterfactual-style verdict is "
                f"{_norm(lead.get('counterfactual_verdict')) or 'unspecified'}, with the main "
                f"reason: {_norm(lead.get('reason')) or 'the evidence chain is not fully supportive in the current ecology context'}."
            )
        return "No explicit downgrade trace was available in the current case bundle."
    if routed.question_type == "ecology_motif":
        motif = motifs[0] if motifs else {}
        region = regions[0] if regions else {}
        axis = axes[0] if axes else {}
        location = ""
        if region.get("bbox_x1") is not None:
            bounds = tuple(region.get(k) for k in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"))
            location = f" at bbox {bounds}"
        return (
            "The answer is primarily grounded in the spatial ecology motif "
            f"{_norm(motif.get('motif_label') or motif.get('motif_id')) or 'currently dominant in the case'}. "
            "The most salient supporting region is "
            f"{_norm(region.get('region_id')) or 'the top-ranked region'}, which is annotated as "
            f"{_norm(region.get('role')) or 'an evidence-bearing compartment'}{location}. "
            "The associated mechanism context is led by "
            f"{_norm(axis.get('axis_label') or axis.get('axis_id')) or 'the top mechanism axis'}."
        )
    if routed.question_type == "spatial_region":
        region = regions[0] if regions else {}
        axis = axes[0] if axes else {}
        role = _norm(region.get("role"))
        suffix = f" ({role})" if role else ""
        return (
            "The answer is grounded in region-level evidence, with strongest support from "
            f"{_norm(region.get('region_id')) or 'the top-ranked region'}{suffix}. "
            "This region is linked to mechanism evidence led by "
            f"{_norm(axis.get('axis_label') or axis.get('axis_id')) or 'the top axis'}."
        )
    lead_axis = axes[0] if axes else {}
    lead_region = regions[0] if regions else {}
    lead_motif = motifs[0] if motifs else {}
    motif_name = _norm(lead_motif.get("motif_label") or lead_motif.get("motif_id"))
    axis_name = _norm(
        lead_axis.get("axis_label_human") or lead_axis.get("axis_label") or lead_axis.get("axis_id")
    )
    axis_id = _norm(lead_axis.get("axis_id"))
    axis_suffix = f" ({axis_id})" if axis_id and axis_id != axis_name else ""
    rep_terms = [str(x) for x in (lead_axis.get("representative_terms") or [])[:3]]
    role_status = _norm(lead_region.get("role_status") or "unassigned")
    role_clause = (
        (
            " The compartment role for the top region is currently unassigned, so this should be "
            "interpreted as model-derived spatial mechanism evidence rather than a "
            "compartment-specific pathological claim."
        )
        if role_status == "unassigned"
        else ""
    )
    return (
        "The highest-ranked mechanism axis in this case is "
        f"{axis_name or 'the top available mechanism axis'}{axis_suffix}. It is supported by "
        f"spatially salient evidence led by {_norm(lead_region.get('region_id')) or 'the cited top region'}, "
        f"and contextualized by {motif_name or 'the current tumor–immune–stroma pattern'}. "
        f"{('Representative terms include ' + ', '.join(rep_terms[:3]) + '. ' if rep_terms else '')}This "
        "is a model-derived mechanism interpretation, not a diagnostic conclusion or treatment "
        f"recommendation.{role_clause}"
    )


def _short_answer(
    case_report: dict[str, Any], routed: RoutedQuestion, retrieval: dict[str, Any]
) -> str:
    axes = retrieval.get("supporting_axes", [])
    motifs = retrieval.get("supporting_motifs", [])
    regions = retrieval.get("supporting_regions", [])
    if routed.answerability == OUT_OF_SCOPE:
        return "This question is outside the supported PathoEcology evidence scope."
    lead_axis = axes[0] if axes else {}
    lead_region = regions[0] if regions else {}
    lead_motif = motifs[0] if motifs else {}
    axis_name = _norm(
        lead_axis.get("axis_label_human") or lead_axis.get("axis_label") or lead_axis.get("axis_id")
    )
    return (
        f"The top mechanism axis is {axis_name or 'the highest-ranked axis'}, with strongest "
        f"spatial support from {_norm(lead_region.get('region_id')) or 'the top region'} and "
        f"ecology context {_norm(lead_motif.get('motif_label') or lead_motif.get('motif_id')) or 'the dominant motif'}."
    )


def build_grounded_answer(
    case_report: dict[str, Any], question: str, routed: RoutedQuestion, retrieval: dict[str, Any]
) -> dict[str, Any]:
    citations = _unique_citations(retrieval)
    region_grounding = build_region_grounding(retrieval)
    limitations = [
        "Answers are grounded in PathoEcology structured evidence objects.",
        (
            "This interface does not provide diagnosis, dosing, treatment recommendation, or "
            "treatment-response prediction."
        ),
    ]
    if routed.answerability == PARTIAL:
        limitations.append(
            "The question was only partially matched to the supported evidence scope."
        )
    answer_boundary = (
        "model-derived mechanism interpretation; not diagnosis or treatment recommendation"
    )
    payload = {
        "sample_id": retrieval.get("case_context", {}).get("sample_id")
        or case_report.get("sample_id"),
        "question": question,
        "question_type": routed.question_type,
        "answerability": retrieval.get("routed_question", {}).get(
            "answerability", routed.answerability
        ),
        "short_answer": _short_answer(case_report, routed, retrieval),
        "grounded_answer": _grounded_text(question, routed, retrieval),
        "reference_answer_long": _grounded_text(question, routed, retrieval),
        "confidence": _confidence(retrieval, routed.answerability),
        "focus_entities": routed.focus_entities,
        "retrieval_trace": retrieval.get("retrieval_trace", []),
        "citations": citations,
        "supporting_axes": retrieval.get("supporting_axes", []),
        "supporting_regions": retrieval.get("supporting_regions", []),
        "supporting_motifs": retrieval.get("supporting_motifs", []),
        "supporting_targets": retrieval.get("supporting_targets", []),
        "supporting_drugs": retrieval.get("supporting_drugs", []),
        "supporting_evidence_chains": retrieval.get("supporting_evidence_chains", []),
        "supporting_counterfactual_checks": retrieval.get("supporting_counterfactual_checks", []),
        "region_grounding": region_grounding,
        "answer_boundary": answer_boundary,
        "limitations": limitations,
    }
    return payload


def answer_to_markdown(answer: dict[str, Any]) -> str:
    lines = [
        "# PathoEco-VQA Answer",
        "",
        f"**Sample:** `{_norm(answer.get('sample_id'))}`",
        f"**Question:** {answer.get('question', '')}",
        f"**Question type:** `{answer.get('question_type', '')}`",
        f"**Answerability:** `{answer.get('answerability', '')}`",
        f"**Confidence:** `{answer.get('confidence', '')}`",
        "",
        answer.get("grounded_answer", ""),
        "",
        "## Citations",
    ]
    citations = answer.get("citations", [])
    if citations:
        for citation in citations:
            lines.append(f"- `{citation}`")
    else:
        lines.append("- None")

    def _append_table(title: str, rows: list[dict[str, Any]], label_fn) -> None:
        lines.extend(["", f"## {title}"])
        if not rows:
            lines.append("- None")
            return
        for row in rows:
            lines.append(f"- {label_fn(row)}")

    _append_table(
        "Supporting Axes",
        answer.get("supporting_axes", []),
        lambda row: (
            f"{_norm(row.get('axis_label_human') or row.get('axis_label') or row.get('axis_id'))} "
            f"/ rank={row.get('axis_rank')} / norm={_safe_float(row.get('axis_normalized_score')):.3f}"
        ),
    )
    _append_table(
        "Supporting Regions",
        answer.get("supporting_regions", []),
        lambda row: (
            f"{_norm(row.get('region_id'))} / {_norm(row.get('role'))} "
            f"({_safe_float(row.get('saliency')):.3f})"
        ),
    )
    _append_table(
        "Region Grounding",
        answer.get("region_grounding", []),
        lambda row: (
            f"{_norm(row.get('region_id'))} / {_norm(row.get('role'))} / "
            f"{_norm(row.get('crop_reference'))}"
        ),
    )
    _append_table(
        "Supporting Motifs",
        answer.get("supporting_motifs", []),
        lambda row: (
            f"{_norm(row.get('motif_label') or row.get('motif_id'))} "
            f"({_safe_float(row.get('score')):.3f})"
        ),
    )
    _append_table(
        "Supporting Targets",
        answer.get("supporting_targets", []),
        lambda row: f"{_norm(row.get('gene_symbol'))} ({_safe_float(row.get('target_score')):.3f})",
    )
    _append_table(
        "Supporting Drugs",
        answer.get("supporting_drugs", []),
        lambda row: (
            f"{_norm(row.get('drug_name'))} via {_norm(row.get('gene_symbol'))} "
            f"({_safe_float(row.get('drug_score')):.3f})"
        ),
    )
    _append_table(
        "Supporting Evidence Chains",
        answer.get("supporting_evidence_chains", []),
        lambda row: (
            f"{_norm(row.get('gene_symbol'))} -> {_norm(row.get('drug_name'))} "
            f"[{_norm(row.get('verdict'))}]"
        ),
    )
    _append_table(
        "Counterfactual Checks",
        answer.get("supporting_counterfactual_checks", []),
        lambda row: (
            f"{_norm(row.get('gene_symbol'))} -> {_norm(row.get('drug_name'))}: "
            f"{_norm(row.get('counterfactual_verdict'))}"
        ),
    )
    lines.extend(["", "## Limitations"])
    for line in answer.get("limitations", []):
        lines.append(f"- {line}")
    lines.extend(["", "## Answer Boundary", f"- {_norm(answer.get('answer_boundary'))}"])
    return "\n".join(lines).rstrip() + "\n"
