import json
import re

from jsonschema import Draft202012Validator


def plan_functional_evidence(packet, generator):
    from vqa.evidence.compound_evidence import select_plans, understand

    guard = packet["input_constraints"]
    # Slide-wide extrema require the full pathway panel.
    query = " ".join((packet.get("question") or packet["text"]).split())
    match = re.fullmatch(
        r"(?:which|what) pathway (?:has|had|shows|showed) (?:the )?(highest|lowest) "
        r"(?:inferred )?(?:whole[ -]slide )?(?:activity(?: score)?|score)"
        r"(?: (?:in|on|for) this (?:case|slide))?[?.]?"
        r"(?: (?:report|give) its name and score[.]?)?",
        query,
        re.I,
    )
    profile = packet.get("_pathway_profile")
    if match and profile and not packet["anchors"]:
        pick = max if match.group(1).lower() == "highest" else min
        winner = pick(profile, key=lambda name: profile[name]["score"])
        reading = dict(
            mode="functional_inquiry", themes=[], needs=[dict(domain="functional", need=query)]
        )
        packet["question_understanding"] = reading
        selection = dict(
            selected=[winner],
            groups=[],
            missing_themes=[],
            panel_size=len(profile),
            order=match.group(1).lower(),
        )
    else:
        reading = understand(packet, generator)
        packet["question_understanding"] = reading
        domains = {need["domain"] for need in reading["needs"]}
        functional_comparison = (
            reading["themes"]
            and "functional" in domains
            and domains.intersection({"cohort", "case_measurement"})
        )
        if (
            packet["anchors"]
            or (reading["mode"] != "functional_inquiry" and (not functional_comparison))
            or domains == {"case_measurement"}
            or ("other" in domains)
            or any(
                (
                    guard.get(k)
                    for k in (
                        "report_subject",
                        "report_selection",
                        "plot",
                        "export",
                        "mixed_treatment",
                        "target_relationship",
                        "target_drug_research",
                        "drug_label",
                    )
                )
            )
        ):
            return None
        selection = select_plans(packet, reading, generator)
        if selection is None:
            return None
    by_name = {
        r["canonical"]: key for (key, r) in packet["references"].items() if r["type"] == "term"
    }
    selected = selection["selected"]
    spatial = (
        guard.get("contributing_tissue")
        or guard.get("spatial")
        or any((n["domain"] == "location" for n in reading["needs"]))
    )
    task = "pathway_evidence_and_sites" if spatial else "pathway_evidence"
    refs = [by_name[name] for name in selected]
    packet["semantic_discovery"].update(
        selected=selected,
        bound_selected_refs=refs,
        method="whole-slide pathway ranking"
        if selection.get("panel_size")
        else "question decomposition, semantic candidate pools and case-specific plan comparison",
        task=task if refs else "no_direct_match",
        understanding=reading,
        plan_comparison=selection,
        requires_explanation=True,
    )
    calls = [
        {
            "operation": "records_with_spatial",
            "record_ref": ref,
            "spatial_ref": ref,
            "format": "examples",
        }
        if spatial
        else {
            "operation": "records",
            "subject_ref": ref,
            "other_ref": "",
            "detail": "context_with_source",
        }
        for ref in refs
    ]
    return {
        "interface": "typed_contract_calls",
        "raw_output": json.dumps({"requests": calls}),
        "subject_selection": selection,
        "question_understanding": reading,
    }


def discover_subjects(packet):
    from vqa.qwen_planner_backend import call_semantic_planner

    candidates = []
    for kind, key in [("term", "terms"), ("pcep", "pceps"), ("target", "targets")]:
        for name in packet["inventory"].get(key, []):
            if name:
                candidates.append(
                    {
                        "type": kind,
                        "canonical": name,
                        "binding_source": "semantic_selection_from_immutable_case_registry",
                    }
                )
    if not candidates:
        return
    candidates.sort(key=lambda x: (x["type"], x["canonical"].casefold()))
    for index, item in enumerate(candidates):
        item["id"] = "D" + str(index)
    ids = [x["id"] for x in candidates]
    schema = {
        "type": "object",
        "properties": {
            "selected": {"type": "array", "maxItems": 4, "items": {"type": "string", "enum": ids}},
            "requires_explanation": {"type": "boolean"},
            "reason": {"type": "string"},
        },
        "required": ["selected", "requires_explanation", "reason"],
        "additionalProperties": False,
    }
    messages = [
        {
            "role": "system",
            "content": (
                "Resolve the research question to at most four relevant REGISTERED identities. "
                "This is semantic subject discovery, not answering or interpreting this patient. "
                "The initial report is only five entry points, not a restriction on the registry. "
                "Choose names relevant to the actual biological concept, not merely the report "
                "ranking. For an exact named query preserve that identity; for a generic concept "
                "select its most direct registered representations, if present. For a report "
                "overview, unnamed spatial catalogue or inference limits, no extra identity is "
                "required. Do not infer positive activity, score, tissue location, protein "
                "abundance or mechanism from a name. Select no substitute when the concept is "
                "absent. requires_explanation is true for interpretation, evidential support, "
                "meaning, mechanistic reasoning, validation proposals or a compound research "
                "question; false only for a literal scalar/list/coordinate/export request. "
                "Return JSON only."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "question": packet["text"],
                    "case_context": packet.get("case_context"),
                    "existing_references": [
                        [x["id"], x["type"], x["canonical"]] for x in packet["references"].values()
                    ],
                    "registered_identities": [
                        [x["id"], x["type"], x["canonical"]] for x in candidates
                    ],
                },
                ensure_ascii=False,
            ),
        },
    ]
    raw = call_semantic_planner(messages, max_new_tokens=384, json_schema=schema)
    chosen = json.loads(raw)
    Draft202012Validator(schema).validate(chosen)
    table = {x["id"]: x for x in candidates}
    existing = {(x["type"], x["canonical"]): key for (key, x) in packet["references"].items()}
    bound = []
    for key in dict.fromkeys(chosen["selected"]):
        item = table[key]
        if (item["type"], item["canonical"]) not in existing:
            packet["references"][key] = item
            existing[item["type"], item["canonical"]] = key
        bound.append(existing[item["type"], item["canonical"]])
    packet["semantic_discovery"] = {
        **chosen,
        "raw_output": raw,
        "candidate_count": len(candidates),
        "bound_selected_refs": list(dict.fromkeys(bound)),
        "registry_order": "fixed type and canonical-name alphabetical order, independent of case scores",
        "selection_scope": "registered identities, not biological support or measured truth",
    }
