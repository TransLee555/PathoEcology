from __future__ import annotations

import json
import re

from jsonschema import Draft202012Validator


def explanation_contract(question, result, ledger):
    text = result.get("anchoring", {}).get("text") or question
    explain = bool(
        re.search(
            (
                "\\b(?:role|functions?)\\b|\\bexplain|\\bexplanation\\b|\\bmeaning\\b|same "
                "thing|what.{0,100}relationship|how.{0,100}relat|\\bwhy\\b|how.{0,80}connect|what "
                "does.{0,100}mean|which.{0,100}make up"
            ),
            text,
            re.I,
        )
    )
    explain |= bool(
        re.search(
            (
                "(?:drugs?|inhibitors?).{0,50}(?:related|target|available)|(?:related|target|"
                "available).{0,50}(?:drugs?|inhibitors?)"
            ),
            text,
            re.I,
        )
    )
    explain |= bool(re.search("\\btargets?\\b[\\s\\S]*\\bdrugs?\\b", text, re.I))
    explain |= bool((result.get("semantic_discovery") or {}).get("requires_explanation"))
    explain |= bool(
        re.search(
            "\\b(?:interpret\\w*|supports?|hypothes\\w*|conclusions?|measurements?|distinguish)\\b",
            text,
            re.I,
        )
    )
    refs = {e: s for (e, s) in ledger.items() if s["scope"].startswith("reference_")}
    functional = [
        e
        for (e, s) in refs.items()
        if s["scope"] in {"reference_biology_excerpt", "reference_method_definition"}
        or (
            s["scope"] == "reference_definition"
            and len(s["record"].get("definition", "").split()) > 6
        )
    ]
    relation = [
        e
        for (e, s) in refs.items()
        if s["scope"]
        in {
            "reference_molecular_edge",
            "reference_ontology_edge",
            "reference_shared_gene_membership",
        }
    ]
    return {
        "purpose": "explanation" if explain else "requested_records_or_operation",
        "requires_explanatory_answer": explain,
        "functional_source_ids": functional,
        "relation_source_ids": relation,
        "requirements": [
            (
                "Explain the function or relationship actually requested. Use a case observation "
                "only for what it records; a generic case mechanism or treatment application is "
                "not required."
            ),
            (
                "Use the functional source text when available; names and scores alone are not a "
                "mechanism explanation."
            ),
            "Distinguish a signed programme coefficient from biological up/downregulation.",
            (
                "If a necessary function or connecting edge is absent, identify that specific gap "
                "without inventing it."
            ),
        ]
        if explain
        else [
            (
                "Answer the requested values, records or operation directly; include a relevant "
                "interpretation only when supported."
            )
        ],
    }


def review_answer(question, paragraphs, contract, *, generator):
    if not contract["requires_explanatory_answer"]:
        return {"status": "not_required", "method": "question-level explanation requirement"}
    schema = {
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": ["complete", "partial", "unanswered"]},
            "reason": {"type": "string", "maxLength": 220},
            "missing_elements": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
        },
        "required": ["status", "reason", "missing_elements"],
        "additionalProperties": False,
    }
    messages = [
        {
            "role": "system",
            "content": (
                "Assess whether this source-checked answer addresses the user question. Do not "
                "rejudge biology or authorize any new facts. For a mechanism explanation, a list "
                "of pathway names, gene names or scores alone is partial. A useful explanation "
                "states what a relevant function/registered relation means and connects it to the "
                "question. An explicit, specific missing-evidence explanation can be appropriate; "
                "do not require invented details. Judge only the question as written. Do not "
                "require new experiments, case activation, a diagnosis, patient treatment "
                "relevance or links to other pathways absent from the question. For a pathway "
                "comparison, different source-backed functions plus the retrieved model "
                "observations address the question; no causal case connection is required. For a "
                "gene-drug relationship, the recorded association and the relevant gene/protein "
                "and drug functions are sufficient; do not demand an inferred disease indication. "
                "For an ecological programme, describing its weighted pathway-role composition "
                "and relevant source-backed functions is sufficient; the sign is not a "
                "suppressive phenotype. A coefficient is a model loading, not measured "
                "activation. Explain gaps in English; do not write a replacement answer."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {"question": question, "requirements": contract, "answer": paragraphs},
                ensure_ascii=False,
            ),
        },
    ]
    raw = ""
    try:
        raw = generator(messages, max_new_tokens=256, json_schema=schema)
        parsed = json.loads(raw)
        Draft202012Validator(schema).validate(parsed)
        return {
            **parsed,
            "raw_output": raw,
            "method": "separate question-coverage self-check; not independent correctness",
        }
    except Exception as exc:
        return {
            "status": "unverified",
            "reason": repr(exc),
            "raw_output": raw,
            "method": "question-coverage protocol failure",
        }
