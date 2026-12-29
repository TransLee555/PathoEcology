from __future__ import annotations

import hashlib
import math

INITIAL_REPORT_TOP_N = 5


def known_case_context(report):
    cancer = str(report.get("cancer_type") or "").strip()
    if cancer.casefold() in {"", "unknown", "unspecified", "none", "null"}:
        cancer = None
    return {
        "case_id": report.get("case_id") or report.get("sample_id"),
        "cancer_type": cancer,
        "metadata_source": "supplied_case_metadata",
    }


def case_context_prompt(context):
    cancer = context.get("cancer_type")
    if not cancer:
        return ""
    return f"Known cancer context for this H&E case: {cancer}."


def initial_report_context(report, bundle):
    terms = []
    for term in (report.get("mechanism") or {}).get("formal_terms", []):
        if not isinstance(term, dict) or not term.get("term_id"):
            continue
        try:
            score = float(term["score"])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(score):
            terms.append(term)
    terms.sort(key=lambda term: (-float(term["score"]), term["term_id"]))
    selected = terms[:INITIAL_REPORT_TOP_N]
    metadata = known_case_context(report)
    (bindings, lines) = ({}, [])
    if metadata["cancer_type"]:
        lines.append("Tissue context: " + metadata["cancer_type"] + ".")
    for index, term in enumerate(selected, 1):
        name = term.get("term_name") or term["term_id"]
        bindings[f"M{index}"] = dict(type="term", label=name, canonical=name)
        lines.append(
            f"Pathway: {name} ({term['term_id']}). model score {float(term['score']):.8g}."
        )
    text = "\n".join(lines)
    return dict(
        report_context_id="web-" + hashlib.sha256(text.encode()).hexdigest()[:20],
        case_id=metadata["case_id"],
        text=text,
        bindings=bindings,
        case_context=metadata,
        selection_rules={
            "mechanisms": "top five stored image-predicted slide pathway scores, then term_id",
            "top_n": INITIAL_REPORT_TOP_N,
            "selected_term_ids": [term["term_id"] for term in selected],
            "retrieval_scope": "all registered case pathways; the initial five do not restrict follow-up queries",
        },
        _source_path=bundle.get("report_uri"),
    )


def claim_source_citation(claim, report):
    value = claim.get("value")
    value = value if isinstance(value, dict) else {}
    provenance = report.get("source_provenance") or {}
    if not isinstance(provenance, dict):
        provenance = {}
    kind = claim.get("source", "")
    if kind == "mechanism_context.formal_terms":
        if value.get("citation"):
            return str(value["citation"])
        bulk = provenance.get("bulk") or {}
        bulk_path = bulk.get("path") if isinstance(bulk, dict) else None
        source = value.get("source") or provenance.get("pathway_field") or bulk_path
        return str(source) + "#" + str(value.get("term_id")) if source else None
    if kind.startswith("pcep_context."):
        state = (report.get("mechanism") or {}).get("pcep_state") or {}
        return provenance.get("features") or state.get("source_B") or state.get("source_apre")
    return None
