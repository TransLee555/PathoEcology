import itertools


def subject_bindings(refs, table, compatible_pairs, required=()):
    required = set(required)
    bindings = []
    for first in refs:
        candidates = [(first, "")] + [
            (first, second)
            for second in refs
            if second != first and (table[first]["type"], table[second]["type"]) in compatible_pairs
        ]
        bindings.extend((pair for pair in candidates if required <= set(pair) - {""}))
    return bindings


def planner_schema(packet):
    from vqa.evidence.atlas_runtime import compact_planner_schema, enabled

    if enabled():
        return compact_planner_schema(packet)
    table = packet["references"]
    branches = []
    preferred = {}
    for key, a in table.items():
        if key == "R0" or a["type"] in {"previous_answer", "target_drug"}:
            continue
        identity = (a["type"], a["canonical"])
        if identity not in preferred or (
            key.startswith("E") and (not preferred[identity].startswith("E"))
        ):
            preferred[identity] = key
    refs = list(preferred.values())
    explicit = [k for k in refs if k.startswith(("E", "H", "L"))]
    active = refs

    def of(kinds):
        return [k for k in active if table[k]["type"] in kinds]

    def values(xs):
        return {"type": "string", "enum": list(dict.fromkeys(xs))}

    def fixed(value):
        return {"const": value}

    def branch(op, fields, optional=()):
        props = {"operation": fixed(op), **fields}
        branches.append(
            {
                "type": "object",
                "properties": props,
                "required": [k for k in props if k not in optional],
                "additionalProperties": False,
            }
        )

    scalar = of({"term", "pcep", "sec"})
    for target in of({"target"}):
        branch("target_ranking", {"subject_ref": fixed(target)})
        branch("target_ranking_with_drug_research", {"subject_ref": fixed(target)})
    if scalar:
        for first in scalar:
            branch(
                "records",
                {
                    "subject_ref": fixed(first),
                    "other_ref": values([""] + [k for k in scalar if k != first]),
                    "detail": values(
                        ["value_with_source", "context_with_source", "context_and_limits"]
                    ),
                },
                optional=("other_ref",),
            )
    for first in scalar:
        branch(
            "research_with_treatment_context",
            {"subject_ref": fixed(first), "detail": fixed("context_with_source")},
        )
    for first in of({"term", "pcep", "sec"}) + (["R0"] if "R0" in table else []):
        branch("treatment_context", {"subject_ref": fixed(first)})
    spatial = of({"term", "pcep", "target", "drug", "evidence_chain", "region"})
    spatial_formats = ["examples", "complete_table", "plot_complete_table"]
    spatial_required = set()
    spatial_bindings = subject_bindings(
        spatial, table, {("target", "drug"), ("drug", "target"), ("term", "term")}, spatial_required
    )
    for first, second in spatial_bindings:
        branch(
            "spatial",
            {
                "subject_ref": fixed(first),
                "other_ref": fixed(second),
                "format": values(spatial_formats),
            },
        )
    terms = of({"term"})
    for first, second in itertools.combinations(terms, 2):
        branch(
            "spatial_sets",
            {
                "left_ref": fixed(first),
                "right_ref": fixed(second),
                "format": values(["complete_comparison", "plot_complete_comparison"]),
            },
        )
    link_subjects = of({"target", "drug", "term", "evidence_chain"})
    link_bindings = subject_bindings(
        link_subjects, table, {("target", "term"), ("target", "drug"), ("drug", "target")}
    )
    for first, second in link_bindings:
        fields = {"subject_ref": fixed(first), "other_ref": fixed(second)}
        branch("evidence_links", fields)
        branch("links_with_spatial", {**fields, "format": values(spatial_formats)})
    for record in scalar:
        possible = list(spatial)
        if possible:
            branch(
                "records_with_spatial",
                {
                    "record_ref": fixed(record),
                    "spatial_ref": values(possible),
                    "format": values(spatial_formats),
                },
            )
    secs = of({"sec"})
    endpoints = of({"endpoint"})
    if secs:
        branch(
            "cohort_association",
            {
                "sec_ref": values(secs),
                "endpoint_ref": values(endpoints or ["registered_matching_records"]),
            },
        )
    if "S0" in table:
        branch("topology", {"catalog_ref": fixed("S0")})
    if "R0" in table:
        branch(
            "report_summary",
            {
                "report_ref": fixed("R0"),
                "exclude_ref": values([""] + [k for k in refs if table[k]["type"] == "term"]),
                "detail": values(["summary_with_sources", "observations_and_limits"]),
            },
        )
    reported = [key for (key, a) in table.items() if key.startswith("R") and a["type"] == "term"][
        :5
    ]
    if "R0" in table and reported:
        branch(
            "report_with_spatial",
            {
                "report_ref": fixed("R0"),
                "exclude_ref": values([""] + [k for k in refs if table[k]["type"] == "term"]),
                **{f"pathway_{i}_ref": fixed(key) for (i, key) in enumerate(reported, 1)},
                "format": values(spatial_formats),
            },
        )
    concepts = of({"method_concept"})
    for first in concepts:
        branch(
            "method_definition",
            {
                "concept_ref": fixed(first),
                "other_ref": values([""] + [k for k in concepts if k != first]),
            },
        )
    if "A0" in table:
        branch("verify_previous", {"answer_ref": fixed("A0")})
    limit_refs = [
        k
        for k in active
        if table[k]["type"] in {"term", "pcep", "sec", "target", "drug", "evidence_chain"}
    ]
    if not explicit and "R0" in table:
        limit_refs = ["R0"]
    for first in limit_refs:
        others = [""] + [k for k in limit_refs if k != first]
        branch("evidence_limits", {"subject_ref": fixed(first), "other_ref": values(others)})
    drugs = of({"drug", "evidence_chain"})
    if drugs:
        branch(
            "official_drug_label",
            {
                "drug_ref": values(drugs),
                "question": values(["approval_conditions", "case_eligibility"]),
            },
        )
    if "R0" in table:
        branch("tissue_summary", {"report_ref": fixed("R0")})
        branch("prospective_validation", {"subject_ref": values(["R0"] + scalar)})
        branch(
            "coordinate_metadata",
            {
                "source_ref": fixed("R0"),
                "check": values(["coordinate_system", "artifact_consistency"]),
            },
        )
    if "C0" in table:
        branch("target_drug_collection", {"collection_ref": fixed("C0")})
    clarification = {
        "type": "object",
        "properties": {"clarify": values(["ambiguous_request", "unsupported_operation"])},
        "required": ["clarify"],
        "additionalProperties": False,
    }
    alternatives = []
    if branches:
        alternatives.append(
            {"type": "array", "minItems": 1, "maxItems": 6, "items": {"anyOf": branches}}
        )
    alternatives.append({"type": "array", "minItems": 1, "maxItems": 1, "items": clarification})
    return {
        "type": "object",
        "properties": {"requests": {"anyOf": alternatives}},
        "required": ["requests"],
        "additionalProperties": False,
    }


def decode_calls(wire):
    result = []

    def request(op, subjects, outputs, scope="explicit", exclude=None):
        return {
            "operation": op,
            "subjects": subjects,
            "scope": scope,
            "exclude_refs": exclude or [],
            "outputs": outputs,
        }

    for call in wire["requests"]:
        if "clarify" in call:
            result.append(dict(call))
            continue
        op = call["operation"]
        refs = [call[k] for k in ("subject_ref", "other_ref") if call.get(k)]
        if op == "records":
            outputs = (
                ["values", "provenance"]
                if call["detail"] == "value_with_source"
                else ["context", "provenance"]
            )
            if call["detail"] == "context_and_limits":
                outputs += ["limits"]
            r = request("records", refs, outputs)
        elif op == "research_with_treatment_context":
            result.append(request("records", [call["subject_ref"]], ["context", "provenance"]))
            r = request(
                "treatment_context", [call["subject_ref"]], ["context", "limits", "provenance"]
            )
        elif op == "spatial":
            outputs = ["patches", "provenance"]
            if call["format"] != "examples":
                outputs += ["export"]
            if call["format"] == "plot_complete_table":
                outputs += ["plot"]
            r = request(
                "spatial",
                refs,
                outputs,
                "explicit" if call["format"] == "examples" else "all_matching",
            )
        elif op == "spatial_sets":
            outputs = ["patches", "overlap"] + (
                ["plot"] if call["format"] == "plot_complete_comparison" else []
            )
            r = request(
                "spatial_sets", [call["left_ref"], call["right_ref"]], outputs, "all_matching"
            )
        elif op == "target_ranking":
            r = request("target_ranking", refs, ["context", "provenance"])
        elif op == "treatment_context":
            r = request("treatment_context", refs, ["context", "limits", "provenance"])
        elif op == "target_ranking_with_drug_research":
            result.append(request("target_ranking", refs, ["context", "provenance"]))
            r = request("links", refs, ["context", "provenance"])
        elif op == "evidence_links":
            r = request("links", refs, ["context", "provenance"])
        elif op in {"links_with_spatial", "records_with_spatial"}:
            if op == "links_with_spatial":
                result.append(request("links", refs, ["context", "provenance"]))
                subjects = refs
            else:
                result.append(request("records", [call["record_ref"]], ["values", "provenance"]))
                subjects = [call["spatial_ref"]]
            outputs = (
                ["patches", "provenance"]
                + (["export"] if call["format"] != "examples" else [])
                + (["plot"] if call["format"] == "plot_complete_table" else [])
            )
            r = request(
                "spatial",
                subjects,
                outputs,
                "explicit" if call["format"] == "examples" else "all_matching",
            )
        elif op == "cohort_association":
            r = request(
                "association",
                [call["sec_ref"]]
                + (
                    []
                    if call["endpoint_ref"] == "registered_matching_records"
                    else [call["endpoint_ref"]]
                ),
                ["context", "provenance", "limits"],
            )
        elif op == "tissue_summary":
            r = request("tissue", [call["report_ref"]], ["values", "context", "provenance"])
        elif op == "prospective_validation":
            r = request("validation", [call["subject_ref"]], ["context", "limits", "provenance"])
        elif op == "topology":
            r = request(
                "topology",
                [call["catalog_ref"]],
                ["values", "context", "provenance"],
                "all_matching",
            )
        elif op == "report_summary":
            excluded = call["exclude_ref"]
            r = request(
                "report",
                [call["report_ref"]],
                ["context", "provenance", "limits"],
                "report",
                [excluded] if isinstance(excluded, str) and excluded else excluded,
            )
        elif op == "report_with_spatial":
            excludes = [call["exclude_ref"]] if call["exclude_ref"] else []
            result.append(
                request(
                    "report",
                    [call["report_ref"]],
                    ["context", "provenance", "limits"],
                    "report",
                    excludes,
                )
            )
            selected = [
                call[key]
                for key in sorted(call)
                if key.startswith("pathway_") and key.endswith("_ref")
            ]
            outputs = (
                ["patches", "provenance"]
                + (["export"] if call["format"] != "examples" else [])
                + (["plot"] if call["format"] == "plot_complete_table" else [])
            )
            r = request(
                "spatial",
                selected,
                outputs,
                "explicit" if call["format"] == "examples" else "all_matching",
            )
        elif op == "method_definition":
            r = request(
                "definition",
                [call["concept_ref"]] + ([call["other_ref"]] if call["other_ref"] else []),
                ["context", "provenance"],
            )
        elif op == "verify_previous":
            r = request("verification", [call["answer_ref"]], ["provenance"])
        elif op == "evidence_limits":
            r = request("limits", refs, ["context", "limits", "provenance"])
        elif op == "official_drug_label":
            r = request("drug_label", [call["drug_ref"]], ["approval", "eligibility"])
        elif op == "coordinate_metadata":
            r = request(
                "coordinates",
                [call["source_ref"]],
                ["coordinate_system"]
                + (["artifact_consistency"] if call["check"] == "artifact_consistency" else []),
            )
        elif op == "target_drug_collection":
            r = request(
                "collection", [call["collection_ref"]], ["context", "provenance"], "all_matching"
            )
        else:
            raise ValueError("Unsupported wire operation: " + op)
        result.append(r)
    return {"requests": result}


def planner_input(packet, repair=None):
    from vqa.planning.semantic_task_dispatch import planner_messages

    return planner_messages(packet, repair, planner_schema(packet))
