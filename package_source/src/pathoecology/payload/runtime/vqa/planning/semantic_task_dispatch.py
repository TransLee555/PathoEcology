import json

from jsonschema import Draft202012Validator

TOOLS = {
    "tissue_summary": (
        "Read actual H&E-derived coarse patch-role counts/fractions and their source. Direct "
        "cellularity, stromal density or microscopy descriptions are unavailable; state that "
        "subpart as unavailable rather than inventing it."
    ),
    "prospective_validation": (
        "Read prospective measurement definitions for independent RNA, protein abundance, "
        "activation, spatial origin and causality tests. These are proposed future tests, not "
        "measured case observations. Combine with relevant case and registered "
        "gene/reference records."
    ),
    "target_ranking": (
        "Read a named candidate target’s stored rank, score components, ranking rule and "
        "comparisons. Use this call for the candidate’s Open Targets disease association "
        "score as well. Retrieve drug relationships separately with evidence_links."
    ),
    "evidence_links": (
        "Look up named target/pathway/drug relations, and retrieve relevant reference drug "
        "research. Absence of a case drug nomination does not imply absence of research."
    ),
    "target_drug_collection": (
        "Read this case’s candidate target collection and drug evidence when the user does not "
        "specify a named target."
    ),
    "records": (
        "Read a named pathway/PCEP/SEC value or its composition/function context. Retrieved "
        "pathway records are enriched downstream with registered gene membership, shared "
        "memberships and eligible molecular-edge references; names alone do not prove a "
        "mechanism. Choose value_with_source for a scalar, context_with_source for explanations."
    ),
    "report_summary": (
        "Read the initial report's main pathways and selection. Use R0 as report_ref. "
        "Use an empty string for exclude_ref unless the user explicitly excludes a pathway. "
        "Preserve the exclusions specified in the schema."
    ),
    "spatial": (
        "Retrieve representative or complete regions for the selected subject; choose examples, "
        "complete_table or plot_complete_table."
    ),
    "spatial_sets": "Compare two pathway patch sets, including overlap or differences.",
    "topology": (
        "Discover which spatial tissue relationships have already been quantified: read the "
        "current case SEC table, definitions, original values and sources via S0. These describe "
        "PCEP contribution maps, not every raw pathway or measured cell populations. Use this for "
        "an unnamed spatial-measurement question; do not replace it with a pathway score summary."
    ),
    "treatment_context": (
        "Read available/missing clinical information for an individual-treatment question. Never "
        "select a patient regimen or dose."
    ),
    "official_drug_label": (
        "Check drug approval/indication/eligibility source requirements; a research association "
        "is not an approval."
    ),
    "cohort_association": "Read an SEC association with a registered cohort endpoint.",
    "method_definition": "Read a registered method definition.",
    "coordinate_metadata": "Read coordinate units, transforms or artifact consistency.",
    "evidence_limits": (
        "Check whether model/observational evidence supports an expression, causal or "
        "clinical claim."
    ),
    "verify_previous": "Check an actual previous verified answer, only when the user asks about that answer.",
}


def catalog(packet):
    from vqa.evidence.atlas_runtime import enabled

    if enabled():
        return [[a["id"], a["type"], a["canonical"]] for a in packet["references"].values()]
    return [
        {k: a[k] for k in ("id", "type", "canonical", "binding_source") if k in a}
        for a in packet["references"].values()
    ]


def planner_messages(packet, repair, schema):
    from vqa.evidence.case_context import case_context_prompt

    system = (
        (
            "You are the semantic task dispatcher for a pathology evidence application. "
            "Understand the complete user message and its context, in either language. Decompose "
            "every distinct user need into one or more read-only calls. Do not match keywords to "
            "a single intent and do not answer the science yourself. You may output multiple "
            "atomic calls in the requests array; prefer independent atomic calls over a special "
            "compound call. Multiple clauses do not require clarification. Use only grounded "
            "reference IDs. Names in the reference catalog help understanding; never invent a "
            "reference, measurement, drug or patient fact. Read all parts of the question: an "
            "explanation of ranking and a drug question are two tasks; a pathway function and an "
            "individual-treatment question are two tasks; a report summary and its representative "
            "regions are two tasks. Do not replace one task with another. A tool can query a "
            "missing record; missing evidence is not a reason to drop its task. "
            "resolved_query_subjects are the preceding semantic resolver identities bound to "
            "actual references. For a generic theme, use those identities rather than silently "
            "returning an unrelated initial-report term; their selection is a query match, never "
            "proof of positive biological activity. Known cancer/organ metadata is already "
            "supplied and requires no extra lookup. The discovery-selected identities outside the "
            "report are available for generic functional questions. Use tissue_summary for "
            "recorded image-derived tissue roles; it does not describe direct microscopic "
            "details. Use prospective_validation for an explicitly requested independent future "
            "test, with relevant records or report. For an unnamed documented target "
            "relationship, target_drug_collection or evidence_links is available. For an unnamed "
            "case target relationship, inspect target_drug_collection rather than only the "
            "function of the first report pathway. A named pathway or target can use "
            "evidence_links to discover its recorded drug associations; the drug name need not "
            "already be known. Research associations do not require a matching approved "
            "indication or patient eligibility. A pathway function record alone does not retrieve "
            "a requested documented target relationship. TOP1 may be a displayed rank or a gene "
            "symbol: use sentence meaning and grounded identities. R0 is the initial report, R1 "
            "etc its actual pathways, C0 the target/drug collection, S0 the current case SEC "
            "table, A0 an actual previous answer. Do not invent an A0 or use it for a new "
            "question. Preserve exact subjects, exclusions, requested output formats and all "
            "requested regions. For a report plus regions, use report_summary and spatial "
            "calls for the relevant reported pathways. For mechanism plus treatment you "
            "can use records and treatment_context. Clarify only genuine unresolved ambiguity or "
            "an unsupported operation, not because a question is compound. Tool meanings: "
        )
        + json.dumps(TOOLS, ensure_ascii=False)
        + "\nAllowed output schema: "
        + json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
    )
    system += " " + case_context_prompt(packet.get("case_context", {}))
    from vqa.evidence.atlas_runtime import enabled

    if enabled():
        system += (
            " Reference entries are compact triples [ID, type, canonical name]. Select only the "
            "identities needed by the question; registration is not a claim of positive activity "
            "or an obligation to query every entry."
        )
    system += (
        " The initial report summarizes the five highest-scoring image-predicted slide pathways. "
        "All registered pathways remain available for follow-up queries. Tissue contribution, "
        "pathway location and programme topology require their own records, spatial or topology "
        "calls; the initial pathway ranking does not establish those relationships."
    )
    examples = [
        (
            {
                "question": (
                    "Why did [E0:target] end up ahead of the others, and is anything targeting "
                    "its pathway being studied clinically?"
                )
            },
            {
                "requests": [
                    {"operation": "target_ranking", "subject_ref": "E0"},
                    {"operation": "evidence_links", "subject_ref": "E0", "other_ref": ""},
                ]
            },
        ),
        (
            {
                "question": "[E0:term] in lung cancer: what is its function?How should this case be treated?"
            },
            {
                "requests": [
                    {
                        "operation": "records",
                        "subject_ref": "E0",
                        "other_ref": "",
                        "detail": "context_with_source",
                    },
                    {"operation": "treatment_context", "subject_ref": "E0"},
                ]
            },
        ),
        (
            {
                "question": (
                    "Which drug associations merit further investigation for the candidate "
                    "targets in this case?"
                )
            },
            {"requests": [{"operation": "target_drug_collection", "collection_ref": "C0"}]},
        ),
        (
            {"question": "Give the raw value of [E0:pcep]."},
            {
                "requests": [
                    {
                        "operation": "records",
                        "subject_ref": "E0",
                        "other_ref": "",
                        "detail": "value_with_source",
                    }
                ]
            },
        ),
    ]
    system += (
        " For a question asking which independent measurement could test a hypothesis, request "
        "prospective_validation for the relevant subject. For a location follow-up retrieve "
        "evidence for the specific pathway again. Do not repeat a prior drug collection "
        "unless requested."
    )
    messages = [{"role": "system", "content": system}]
    for question, answer in examples:
        messages.extend(
            [
                {"role": "user", "content": json.dumps(question, ensure_ascii=False)},
                {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)},
            ]
        )
    messages.append(
        {
            "role": "user",
            "content": json.dumps(
                {
                    "question": packet["text"],
                    "references": catalog(packet),
                    "report_context": packet.get("report_context"),
                    "question_understanding": packet.get("question_understanding"),
                    "resolved_query_subjects": (packet.get("semantic_discovery") or {}).get(
                        "bound_selected_refs", []
                    ),
                    "case_context": packet.get("case_context", {}),
                },
                ensure_ascii=False,
            ),
        }
    )
    if repair:
        messages.extend(
            [
                {
                    "role": "assistant",
                    "content": repair.get("previous_output") or json.dumps(repair["previous_plan"]),
                },
                {
                    "role": "user",
                    "content": (
                        "Revise the task plan to fix these issues. Preserve the whole request, "
                        "and do not invent identities: "
                    )
                    + json.dumps(repair["errors"], ensure_ascii=False),
                },
            ]
        )
    return (messages, schema)


def review_task_coverage(packet, requests, *, generator=None):
    if generator is None:
        from vqa.qwen_planner_backend import call_semantic_planner

        generator = call_semantic_planner
    call_ids = ["T" + str(i) for i in range(len(requests))]
    schema = {
        "type": "object",
        "properties": {
            "tasks": {
                "type": "array",
                "minItems": 1,
                "maxItems": 6,
                "items": {
                    "type": "object",
                    "properties": {
                        "need": {"type": "string"},
                        "domain": {
                            "type": "string",
                            "enum": [
                                "spatial_location",
                                "spatial_sets",
                                "topology",
                                "tissue_composition",
                                "molecular_context",
                                "pathway_score",
                                "target_ranking",
                                "drug_context",
                                "cohort_association",
                                "method_definition",
                                "interpretation_scope",
                                "prospective_validation",
                                "writing_constraint",
                                "other",
                            ],
                        },
                        "calls": {"type": "array", "items": {"type": "string", "enum": call_ids}},
                        "covered": {"type": "boolean"},
                    },
                    "required": ["need", "domain", "calls", "covered"],
                    "additionalProperties": False,
                },
            },
            "complete": {"type": "boolean"},
            "reason": {"type": "string"},
        },
        "required": ["tasks", "complete", "reason"],
        "additionalProperties": False,
    }
    messages = [
        {
            "role": "system",
            "content": (
                "Audit semantic task coverage before execution. Independently read the whole "
                "question and enumerate its actual needs. Assign each need its evidence domain "
                "from the question, before considering whether the proposed calls cover it. For "
                "each need, cite the proposed call IDs that would retrieve it. Do not inspect "
                "evidence availability or answer biology. Do not add needs the user did not ask "
                "for. Supplied cancer/organ metadata is already covered by case_context and is "
                "NOT a retrieval task. Separation of observation, inference and reference "
                "knowledge is a writing constraint, not a separate lookup. A whole-slide pathway "
                "score is a pathway_score retrieved by records. Only ranked therapeutic targets "
                "use target_ranking. Do not demand regions for every initial report term unless "
                "the question asks for all of them. A representative or selected set is not an "
                "obligation to query all five initial pathways. Tissue_summary requests coarse "
                "H&E-predicted role observations with explicit unavailable visual details; "
                "prospective_validation requests an independent future measurement design, not an "
                "existing case assay. A valid JSON plan may still omit a task. A drug-link lookup "
                "does not read ranking scores; a pathway summary does not retrieve the case "
                "target collection; a numeric value alone does not retrieve a requested function "
                "explanation. An individual-treatment question requires clinical-context/limits "
                "retrieval, not a regimen. For a compound question, every part must be covered. "
                "This is a PRE-EXECUTION audit of query intent, not an audit of returned evidence "
                "or a final answer. A query covers a need when it requests the right source "
                "records; it does not have to contain the answer already. A request to justify a "
                "displayed rank is covered by retrieving its score components, rule and "
                "comparison candidates. Related clinical drug research is not automatically a "
                "question about formal approval or patient eligibility. Do not invent an "
                "additional molecular entity out of an unbound display-position label. Mark "
                "complete only when every requested need has an appropriate call and no unrelated "
                "calls were added. Tool operations in the compiled plan: target_ranking retrieves "
                "the stored rank PLUS score components, ranking formula, comparison scores and "
                "recorded mechanistic anchors, plus the Open Targets disease association when "
                "available. The links operation retrieves target/pathway drug relations PLUS "
                "relevant published clinical/preclinical drug research; records reads requested "
                "values/context; report reads the initial report; collection reads case "
                "targets/drugs; treatment_context reads the clinical information gap; spatial "
                "retrieves regions; topology reads computed spatial relationships, their "
                "definitions and case SEC values; limits checks inference boundaries. A location "
                "need has domain spatial_location and requires spatial coordinates/regions, not "
                "tissue counts or a tissue-role name. A topology need has domain topology and "
                "requires computed SEC/topology records, not pathway scores. An "
                "overlap/difference need has domain spatial_sets. Separate functional "
                "interpretation from spatial localisation when both are requested. Domain "
                "writing_constraint covers presentation instructions, not a biological or spatial "
                "lookup. Other operation names have their literal source-retrieval meaning. "
                "Return only JSON."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "question": packet["text"],
                    "references": catalog(packet),
                    "resolved_query_subjects": (packet.get("semantic_discovery") or {}).get(
                        "bound_selected_refs", []
                    ),
                    "case_context": packet.get("case_context", {}),
                    "calls": [
                        {
                            "id": key,
                            **{k: v for (k, v) in r.items() if k != "request_id"},
                            "capabilities": TOOLS.get(
                                {
                                    "links": "evidence_links",
                                    "report": "report_summary",
                                    "collection": "target_drug_collection",
                                    "drug_label": "official_drug_label",
                                    "tissue": "tissue_summary",
                                    "validation": "prospective_validation",
                                    "association": "cohort_association",
                                    "definition": "method_definition",
                                    "coordinates": "coordinate_metadata",
                                    "verification": "verify_previous",
                                    "limits": "evidence_limits",
                                }.get(r["operation"], r["operation"]),
                                r["operation"],
                            ),
                        }
                        for (key, r) in zip(call_ids, requests)
                    ],
                },
                ensure_ascii=False,
            ),
        },
    ]
    raw = generator(messages, max_new_tokens=512, json_schema=schema)
    parsed = json.loads(raw)
    Draft202012Validator(schema).validate(parsed)
    domains = {
        "spatial_location": {"spatial", "spatial_sets"},
        "spatial_sets": {"spatial_sets"},
        "topology": {"topology"},
        "tissue_composition": {"tissue", "records"},
        "molecular_context": {"records", "report", "links"},
        "pathway_score": {"records", "report"},
        "target_ranking": {"target_ranking"},
        "drug_context": {"links", "collection", "drug_label"},
        "cohort_association": {"association"},
        "method_definition": {"definition", "coordinates", "topology", "records"},
        "interpretation_scope": {"limits", "validation", "treatment_context"},
        "prospective_validation": {"validation"},
    }
    for task in parsed["tasks"]:
        allowed = domains.get(task["domain"])
        actual = {requests[call_ids.index(c)]["operation"] for c in task["calls"]}
        if allowed is not None and (not actual.intersection(allowed)):
            task["covered"] = False
            task["capability_error"] = {
                "code": "TASK_SOURCE_DOMAIN_MISMATCH",
                "required_operations": sorted(allowed),
                "proposed_operations": sorted(actual),
            }
    complete = all((preflight_task_covered(t) for t in parsed["tasks"]))
    return {
        **parsed,
        "complete": bool(complete),
        "raw_output": raw,
        "method": "separate Qwen semantic task-coverage check; not independent correctness validation",
    }


def preflight_task_covered(task):
    return bool(task["covered"] and (task["calls"] or task["domain"] == "writing_constraint"))
