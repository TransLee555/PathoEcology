from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path

from jsonschema import Draft202012Validator

from vqa.answers.semantic_vqa import (
    anchor_question,
    compile_anchored_request,
    request_evidence_coverage,
    typed_request_parameters,
)

OPERATIONS = [
    "records",
    "report",
    "spatial",
    "spatial_sets",
    "links",
    "association",
    "definition",
    "verification",
    "limits",
    "drug_label",
    "coordinates",
    "collection",
    "treatment_context",
    "target_ranking",
    "topology",
    "tissue",
    "validation",
]
OUTPUTS = [
    "values",
    "context",
    "provenance",
    "patches",
    "export",
    "plot",
    "overlap",
    "limits",
    "approval",
    "eligibility",
    "coordinate_system",
    "artifact_consistency",
]
SPATIAL_CUE = (
    "\\bhotspots?\\b|\\bregions?\\b|(?<![A-Za-z])patch(?:es)?(?![A-Za-z])|\\bcoordinates?\\b|"
    "\\bspatial[ -](?:support|evidence|location|distribution)\\b|\\blocal evidence\\b"
)


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode()
    ).hexdigest()


def make_packet(question, report, state):
    from vqa.evidence.case_context import known_case_context
    from vqa.planning.question_planner import build_case_inventory

    inventory = build_case_inventory(report)
    context = report.get("_query_report_context")
    aliases = {}
    if context and context.get("case_id") == state.case_id:
        for binding in context.get("bindings", {}).values():
            (label, canonical) = (binding.get("label"), binding.get("canonical"))
            if label and canonical:
                aliases[label] = canonical
                old = inventory.setdefault("aliases", {}).get(label)
                inventory["aliases"][label] = list(
                    dict.fromkeys(([old] if isinstance(old, str) else old or []) + [canonical])
                )
    packet = anchor_question(question, report, copy.deepcopy(state), inventory=inventory)
    packet["case_context"] = known_case_context(report)
    for a in packet["anchors"]:
        if aliases.get(a["surface"]) == a["canonical"]:
            a["binding_source"] = "frozen_user_visible_report_alias"
    for match in re.finditer(
        '[“\N{LEFT CORNER BRACKET}"]([^”\N{RIGHT CORNER BRACKET}"\\n]+)[”\N{RIGHT CORNER BRACKET}"]|\\b(?:GO:\\d{7}|R-HSA-\\d+)\\b',
        question,
    ):
        (start, end) = match.span(1) if match.group(1) is not None else match.span()
        literal = question[start:end]
        residual = literal
        covered = [a for a in packet["anchors"] if start <= a["span"][0] and a["span"][1] <= end]
        for a in sorted(covered, key=lambda a: -a["span"][0]):
            (i, j) = (a["span"][0] - start, a["span"][1] - start)
            residual = residual[:i] + " " * (j - i) + residual[j:]
        if (not covered or re.search("[A-Za-z0-9_\\u4e00-\\u9fff]", residual)) and (
            not any((a["span"][0] <= start and end <= a["span"][1] for a in packet["anchors"]))
        ):
            retrieval = bool(re.search("patch|GO:|R-HSA-", question, re.I))
            if retrieval and literal not in {"PCEP", "SEC"}:
                packet["errors"].append(
                    {
                        "code": "UNKNOWN_ENTITY",
                        "surface": literal,
                        "span": [start, end],
                        "binding_source": "unresolved_explicit_literal",
                        "no_substitution": True,
                    }
                )
    packet["references"] = {
        a["id"]: copy.deepcopy(a) for a in packet["anchors"] if not a.get("excluded")
    }
    packet["report_context"] = None
    if context:
        if context.get("case_id") != state.case_id:
            packet["errors"].append({"code": "REPORT_CASE_MISMATCH"})
        else:
            packet["report_context"] = copy.deepcopy(context)
            packet["references"]["R0"] = {
                "id": "R0",
                "type": "report",
                "canonical": context["report_context_id"],
                "binding_source": "frozen_initial_report",
                "source_sha256": fingerprint(context),
            }
            reported = []
            for row in report.get("mechanism", {}).get("formal_terms", []):
                (name, tid) = (row.get("term_name") or row["term_id"], row["term_id"])
                marker = "Pathway: " + name + " (" + tid + ")"
                offset = context["text"].find(marker)
                if offset >= 0:
                    reported.append((offset, name, tid))
            for i, (_, name, tid) in enumerate(sorted(reported), 1):
                key = "R" + str(i)
                packet["references"][key] = {
                    "id": key,
                    "type": "term",
                    "canonical": name,
                    "canonical_id": tid,
                    "binding_source": "frozen_report_mechanism_line",
                    "report_context_id": context["report_context_id"],
                }
    previous = state.last_evidence_record or {}
    valid_history = (
        previous.get("case_id") == state.case_id and previous.get("case_key") == state.case_key
    )
    pairs = set()
    if valid_history:
        for c in previous.get("claims", []):
            values = (
                [c.get("value", {})]
                if c["source"] == "formal_mechanism_link"
                else c.get("value", {}).get("chain_evidence", [])
                if c["source"] == "region_grounding"
                else []
            )
            for value in values:
                if value.get("gene_symbol") and value.get("drug_name"):
                    pairs.add((value["gene_symbol"], value["drug_name"]))
    chain_pattern = "(?i:\\b(?:that|this|the previous|the last) (?:evidence )?chain\\b)"
    explicit_current = any(
        (
            a["type"] in {"term", "pcep", "sec", "target", "drug"} and a["id"].startswith("E")
            for a in packet["anchors"]
        )
    )
    if re.search(chain_pattern, question) and (not explicit_current):
        if not pairs and (not previous.get("claims")) and context:
            bindings = context.get("bindings", {})
            (gene, drug) = (
                bindings.get("T1", {}).get("canonical"),
                bindings.get("D1", {}).get("canonical"),
            )
            if gene and drug:
                pairs.add((gene, drug))
        if len(pairs) == 1:
            (gene, drug) = next(iter(pairs))
            packet["references"]["L0"] = {
                "id": "L0",
                "type": "evidence_chain",
                "canonical": "L0",
                "members": [{"type": "target", "value": gene}, {"type": "drug", "value": drug}],
                "binding_source": "same_case_verified_chain"
                if valid_history and previous.get("claims")
                else "frozen_report_displayed_pair",
            }
            packet["text"] = re.sub(chain_pattern, "[L0:evidence_chain]", packet["text"])
        else:
            packet["errors"].append(
                {"code": "AMBIGUOUS_OR_MISSING_CHAIN_REFERENCE", "candidate_count": len(pairs)}
            )
    if valid_history and previous.get("claims"):
        packet["references"]["A0"] = {
            "id": "A0",
            "type": "previous_answer",
            "canonical": "previous_answer",
            "binding_source": "same_case_verified_evidence",
        }
    packet["references"]["C0"] = {
        "id": "C0",
        "type": "target_drug",
        "canonical": "target_drug",
        "binding_source": "collection_type_only_not_selected_entities",
    }
    if report.get("sec_state", {}).get("dictionary_uri"):
        packet["references"]["S0"] = {
            "id": "S0",
            "type": "sec_catalog",
            "canonical": "stored_case_SEC_table",
            "binding_source": "registered_current_case_SEC_table_not_selected_features",
        }
    return apply_literal_constraints(question, packet)


def report_exclusions(question, packet):
    """Bind a requested omission to named pathways, including a coordinated list."""
    excluded = {}
    last_end = None
    for a in packet["anchors"]:
        if a["type"] != "term" or a["id"] not in packet["references"]:
            continue
        start, end = a["span"]
        prefix = question[:start].rstrip(' \n\t"“\u300c')
        cue = re.search(
            r"\b(?:except(?: for)?|with the exception of|excluding|omitting|other than"
            r"|(?P<action>exclude|omit|leave out))"
            r"(?: the)?(?: pathways?)?$",
            prefix,
            re.I,
        )
        if cue:
            before = prefix[: cue.start()].rstrip()
            if re.search(
                r"\b(?:not|never|without|cannot|don['’]t|can['’]t|no need to)$",
                before,
                re.I,
            ):
                continue
            if (
                cue["action"]
                and before
                and not re.search(r"(?:[,;:.!?]|\b(?:and|but|please|also|you to))$", before, re.I)
                and not (
                    re.search(r"\byou$", before, re.I)
                    and re.search(r"\b(?:report|summary)\b", question, re.I)
                )
            ):
                continue
        elif last_end is None or not re.fullmatch(
            r'["”\u300d]?\s*(?:,\s*(?:and\s+)?|and\s+)["“\u300c]?',
            question[last_end:start],
            re.I,
        ):
            continue
        excluded.setdefault(a["canonical"], a["id"])
        last_end = end
    return list(excluded.values())


def apply_literal_constraints(question, packet):
    context = packet.get("report_context")
    excludes = report_exclusions(question, packet)
    text = packet["text"]
    boundary = bool(re.search("(?:does|can).*(?:prove|confirm|establish)|causality", text))
    boundary |= bool(
        re.search(
            (
                "\\b(?:establish|prove|confirm|demonstrate)\\b.{0,100}\\b(?:activat\\w*|protein|"
                "expression|effectiveness|benefit|causal\\w*|mutation)\\b"
            ),
            text,
            re.I,
        )
    )
    spatial_refs = []
    for clause in re.split("[,;.!?]", text):
        if re.search(SPATIAL_CUE, clause, re.I) and (not boundary):
            spatial_refs.extend(re.findall("\\[([EHL]\\d+):[a-z_]+\\]", clause))
    packet["input_constraints"] = {
        "exclude_refs": excludes,
        "spatial": bool(re.search(SPATIAL_CUE, text, re.I)) and (not boundary),
        "plot": bool(re.search("\\bplot\\b", text, re.I)),
        "export": bool(
            re.search(
                "\\bexport(?:ing)?\\b",
                re.sub("\\b(?:do not|don.t|without|no need to)\\s+export\\b", "", text, flags=re.I),
                re.I,
            )
        ),
        "drug_label": bool(re.search("FDA|\\bapproval|\\bindication|\\beligibility", text, re.I)),
        "limits": boundary,
        "spatial_subjects": [ref for ref in dict.fromkeys(spatial_refs) if ref not in excludes],
        "report_subject": bool(
            context
            and (not packet["anchors"])
            and re.search(
                "\\bmain mechanisms?\\b|\\b(?:main|top|highest).{0,20}pathways?\\b", text, re.I
            )
        ),
        "explicit_subjects": [
            a["id"]
            for a in packet["anchors"]
            if a["type"] in {"term", "sec", "pcep", "target", "drug"} and (not a.get("excluded"))
        ],
    }
    guard = packet["input_constraints"]
    guard["contributing_tissue"] = bool(
        re.search(
            (
                "\\b(?:explain|identify|locate|show) (?:the )?(?:contributing|supporting) "
                "tissues?\\b|\\b(?:which|what) tissues? "
                "(?:contribute|contributed|support)|\\bwhere (?:is|are) (?:the "
                ")?(?:supporting|contributing) tissues? located"
            ),
            text,
            re.I,
        )
    )
    guard["report_selection"] = bool(
        context
        and re.search("(?:\\breport\\b).{0,100}(?:\\bidentify|\\bselect|\\brank)", text, re.I)
    )
    guard["cohort_requested"] = bool(
        any((a["type"] == "sec" for a in packet["references"].values()))
        and re.search("\\bcohort\\b|\\bassociation\\b", text, re.I)
    )
    distinct_terms = {
        a["canonical"]
        for a in packet["anchors"]
        if a["type"] == "term" and not a.get("excluded") and a["id"] not in excludes
    }
    guard["set_comparison"] = (
        guard["spatial"]
        and len(distinct_terms) >= 2
        and bool(re.search("overlap|intersection|difference", text, re.I))
    )
    guard["artifact_consistency"] = bool(
        re.search(
            "(?:plot|map).{0,80}(?:consistent|match|verify)|(?:verify|match).{0,80}(?:plot|map)",
            text,
        )
        and re.search("export|list|source records|coordinates", text)
    )
    guard["artifact_consistency"] |= bool(
        re.search(
            (
                "\\b(?:plotted|plot|visuali[sz]ation|points)\\b.{0,120}\\b(?:match(?:ed)?|"
                "correspond|consistent|one.to.one)\\b"
            ),
            text,
            re.I,
        )
        and re.search("\\b(?:exported|source records|coordinates|manifest)\\b", text, re.I)
    )
    from vqa.evidence.target_ranking import asks_target_association

    association_query = asks_target_association(question)
    relation_requested = bool(re.search("evidence[ -]chain|membership|relationship", text, re.I))
    link_context = bool(
        re.search("relationship|member|database|pathway|mechanism|source|support", text)
    )
    if association_query:
        link_context = bool(re.search(r"\b(?:drugs?|pathways?|members?|mechanisms?)\b", text, re.I))
    guard["evidence_links"] = bool(
        any(
            (
                a["type"] in {"target", "drug", "evidence_chain"}
                for a in packet["references"].values()
            )
        )
        and (relation_requested or (link_context and (not guard["spatial"])))
        and (not guard["limits"])
        and (not guard["drug_label"])
    )
    numeric = []
    for clause in re.split("[,;.!?]", text):
        if not re.search("\\b(?:scores?|values?|coordinates?)\\b", clause, re.I):
            continue
        if re.search("(?:do not|omit|without).{0,16}(?:score|raw value|numeric)", clause):
            continue
        local = bool(re.search("patch", clause, re.I))
        if local and (not re.search("case score|sample score|global|overall|raw value", clause)):
            continue
        for ref in re.findall("\\[([EH]\\d+):[a-z_]+\\]", clause):
            if (
                ref in packet["references"]
                and packet["references"][ref]["type"] in {"term", "sec", "pcep"}
                and (ref not in excludes)
            ):
                numeric.append(ref)
    guard["numeric_subjects"] = list(dict.fromkeys(numeric))
    from vqa.answers.clinical_boundary import mixed_research_treatment

    guard["mixed_treatment"] = bool(mixed_research_treatment(question))
    function_question = bool(
        re.search("\\b(?:role|function|explain)\\b|what does.{0,100}do", text, re.I)
    )
    guard["explanation_subjects"] = (
        [
            a["id"]
            for a in packet["anchors"]
            if a["type"] in {"term", "pcep", "sec"}
            and (not a.get("excluded"))
            and a["id"] not in excludes
        ]
        if function_question
        else []
    )
    guard["target_drug_research"] = bool(
        re.search("\\b(?:drugs?|inhibitors?)\\b", text, re.I)
        and (
            re.search("\\btargets?\\b", text, re.I)
            or any((a["type"] in {"target", "term"} for a in packet["anchors"]))
        )
    )
    guard["target_drug_collection"] = guard["target_drug_research"] and (
        not any(
            (a["type"] in {"target", "drug"} and (not a.get("excluded")) for a in packet["anchors"])
        )
    )
    guard["target_relationship"] = bool(
        not association_query
        and re.search(r"\btargets?\b", text, re.I)
        and re.search("\\b(?:relationships?|associations?|documented)\\b", text, re.I)
        and (not guard["drug_label"])
        and (not guard["limits"])
    )
    rank_discourse = question
    for anchor in sorted(packet["anchors"], key=lambda a: -a["span"][0]):
        if anchor["type"] == "target":
            (start, end) = anchor["span"]
            rank_discourse = rank_discourse[:start] + " " * (end - start) + rank_discourse[end:]
    rank_request = bool(
        association_query
        or re.search("\\brank|top[- ]target", rank_discourse, re.I)
        or (
            re.search("why|how", rank_discourse, re.I)
            and re.search("\\btop\\s*\\d+\\b", rank_discourse, re.I)
        )
    )
    guard["target_ranking_subjects"] = (
        [a["id"] for a in packet["anchors"] if a["type"] == "target" and (not a.get("excluded"))]
        if rank_request
        else []
    )
    return packet


def contract_schema(packet):
    refs = list(packet["references"])
    query = {
        "type": "object",
        "properties": {
            "operation": {"type": "string", "enum": OPERATIONS},
            "subjects": {
                "type": "array",
                "items": {"type": "string", "enum": refs},
                "minItems": 1,
                "maxItems": 5,
                "uniqueItems": True,
            },
            "scope": {"type": "string", "enum": ["explicit", "report", "all_matching"]},
            "exclude_refs": {
                "type": "array",
                "items": {"type": "string", "enum": refs},
                "maxItems": max(
                    3, len(packet.get("input_constraints", {}).get("exclude_refs", []))
                ),
                "uniqueItems": True,
            },
            "outputs": {
                "type": "array",
                "items": {"type": "string", "enum": OUTPUTS},
                "minItems": 1,
                "maxItems": 5,
                "uniqueItems": True,
            },
        },
        "required": ["operation", "subjects", "scope", "exclude_refs", "outputs"],
        "additionalProperties": False,
    }
    clarification = {
        "type": "object",
        "properties": {
            "clarify": {"type": "string", "enum": ["ambiguous_request", "unsupported_operation"]}
        },
        "required": ["clarify"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "requests": {
                "anyOf": [
                    {"type": "array", "items": query, "minItems": 1, "maxItems": 12},
                    {"type": "array", "items": clarification, "minItems": 1, "maxItems": 1},
                ]
            }
        },
        "required": ["requests"],
        "additionalProperties": False,
    }


def planner_input(packet, repair=None):
    from vqa.evidence.case_context import case_context_prompt

    catalog = []
    for ref in packet["references"].values():
        item = {k: ref[k] for k in ("id", "type", "binding_source")}
        if ref["id"].startswith("R") and ref["id"] != "R0":
            item["in_report"] = "R0"
        if ref["type"] == "evidence_chain":
            item["member_types"] = ["target", "drug"]
        catalog.append(item)
    messages = [
        {
            "role": "system",
            "content": (
                "Translate the question into a read-only request contract. Use only reference "
                "IDs. records retrieves exact values/context; report queries the displayed report "
                "and its selection rules, including other reported mechanisms with exclude_refs. "
                "spatial retrieves patch evidence; spatial_sets compares complete patch sets for "
                "two pathway subjects. links checks recorded pathway-target-drug relations. "
                "association queries SEC cohort evidence; definition reads formal method "
                "definitions; verification checks an actual prior answer. topology S0 reads the "
                "existing case SEC table with definitions and original values. Use topology for "
                "discovering which tissue relationships are quantified, even without an explicit "
                "feature name. It describes PCEP contribution maps; do not substitute a pathway "
                "abundance report. limits distinguishes observed model evidence from molecular "
                "activation, protein expression, causal inference or patient efficacy. drug_label "
                "is required for approval, indication or patient eligibility questions, even when "
                "official labels are unavailable. coordinates reads the source coordinate system "
                "or checks a referenced artifact. collection C0 retrieves targets and linked drug "
                "rows. R0 means the initial report; R1 etc are its actual mechanisms. L0 is one "
                "verified/displayed target-drug pair. A0 is an actual previous answer. C0 is a "
                "collection type, never a list of selected targets. Use scope report for report "
                "membership; all_matching for complete requested scope. Preserve exclusions. "
                "Other mechanisms means report R0 minus the excluded subject, not repeated reads "
                "of that subject. For two pathways and patch overlap use ONE spatial_sets request "
                "with both refs and output overlap. For a chain spatial question use spatial L0. "
                "For plotting request patches and plot; export requires patches and export. Never "
                "substitute unrelated report contents for an unknown name or missing source. Use "
                "at most three requests; no duplicate requests. The compiler and coverage checker "
                "share this contract. Literal input constraints are mandatory checks, not "
                "evidence. Return only schema-valid JSON."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "question": packet["text"],
                    "references": catalog,
                    "case_context": packet.get("case_context", {}),
                    "literal_constraints": packet["input_constraints"],
                },
                ensure_ascii=False,
            ),
        },
    ]
    messages[0]["content"] += " " + case_context_prompt(packet.get("case_context", {}))
    messages[0]["content"] += (
        " The initial mechanism report contains the five highest-scoring image-predicted "
        "slide pathways. It is an entry point, not a restriction on later pathway queries. "
        "Questions about tissue contributions or spatial topology require the corresponding "
        "PCEP/SEC records or spatial calculations; pathway scores alone do not answer them."
    )
    if repair:
        messages += [
            {
                "role": "assistant",
                "content": json.dumps(repair["previous_plan"], ensure_ascii=False),
            },
            {
                "role": "user",
                "content": "Correct the contract once. No evidence or identity may be invented. Errors: "
                + json.dumps(repair["errors"], ensure_ascii=False),
            },
        ]
    return (messages, contract_schema(packet))


def validate_contract(parsed, packet):
    Draft202012Validator(contract_schema(packet)).validate(parsed)
    requests = parsed["requests"]
    errors = []
    table = packet["references"]
    guard = packet["input_constraints"]
    if "clarify" in requests[0]:
        return [{"code": "MODEL_CLARIFICATION", "reason": requests[0]["clarify"]}]
    allowed_exclusions = {
        table[key]["canonical"] for key in guard["exclude_refs"] if table[key]["type"] == "term"
    }
    seen = set()
    for i, r in enumerate(requests):
        rid = "Q" + str(i)
        r["request_id"] = rid
        key = fingerprint({k: v for (k, v) in r.items() if k != "request_id"})
        if key in seen:
            errors.append({"code": "DUPLICATE_REQUEST", "request_id": rid})
        seen.add(key)
        kinds = {table[ref]["type"] for ref in r["subjects"]}
        op = r["operation"]
        outputs = set(r["outputs"])
        if r["exclude_refs"] and (op != "report" or r["scope"] != "report"):
            errors.append({"code": "EXCLUSION_REQUIRES_REPORT_SCOPE", "request_id": rid})
        invented_exclusions = [
            ref
            for ref in r["exclude_refs"]
            if table[ref]["type"] != "term" or table[ref]["canonical"] not in allowed_exclusions
        ]
        if invented_exclusions:
            errors.append(
                {"code": "UNREQUESTED_EXCLUSION", "request_id": rid, "refs": invented_exclusions}
            )
        if r["scope"] == "report" and (op != "report" or "R0" not in r["subjects"]):
            errors.append({"code": "INVALID_REPORT_SCOPE", "request_id": rid})
        if op == "report" and (r["scope"] != "report" or "R0" not in r["subjects"]):
            errors.append({"code": "REPORT_REFERENCE_AND_SCOPE_REQUIRED", "request_id": rid})
        if op == "spatial_sets" and (
            kinds != {"term"} or len(r["subjects"]) != 2 or "overlap" not in outputs
        ):
            errors.append({"code": "TWO_DISTINCT_SPATIAL_OPERANDS_REQUIRED", "request_id": rid})
        if op == "spatial" and (
            not kinds <= {"term", "pcep", "target", "drug", "evidence_chain", "region"}
            or not outputs & {"patches", "plot", "export"}
        ):
            errors.append({"code": "SPATIAL_SUBJECT_OR_OUTPUT_MISMATCH", "request_id": rid})
        if op == "links" and (not kinds <= {"term", "target", "drug", "evidence_chain"}):
            errors.append({"code": "LINK_SUBJECT_MISMATCH", "request_id": rid})
        if op == "limits" and (
            not kinds <= {"term", "pcep", "sec", "target", "drug", "evidence_chain", "report"}
        ):
            errors.append({"code": "LIMITS_SUBJECT_MISMATCH", "request_id": rid})
        if op == "validation" and (not kinds <= {"term", "pcep", "sec", "report"}):
            errors.append({"code": "VALIDATION_SUBJECT_MISMATCH", "request_id": rid})
        if op == "target_ranking" and kinds != {"target"}:
            errors.append({"code": "TARGET_RANKING_REQUIRES_TARGET", "request_id": rid})
        if op == "association" and (not kinds <= {"sec", "endpoint"} or "sec" not in kinds):
            errors.append({"code": "ASSOCIATION_TYPED_PARAMETERS_REQUIRED", "request_id": rid})
        if op == "treatment_context" and (not kinds <= {"term", "pcep", "sec", "report"}):
            errors.append({"code": "TREATMENT_CONTEXT_SUBJECT_MISMATCH", "request_id": rid})
        if op == "records" and (not kinds <= {"term", "pcep", "sec"}):
            errors.append({"code": "RECORD_SUBJECT_MISMATCH", "request_id": rid})
        if op == "topology" and (kinds != {"sec_catalog"} or r["scope"] != "all_matching"):
            errors.append({"code": "CURRENT_SEC_CATALOG_REQUIRED", "request_id": rid})
        if op == "drug_label" and ("drug" not in kinds and "evidence_chain" not in kinds):
            errors.append({"code": "DRUG_SUBJECT_REQUIRED", "request_id": rid})
        if op == "collection" and kinds != {"target_drug"}:
            errors.append({"code": "COLLECTION_TYPE_REQUIRED", "request_id": rid})
        if op == "definition" and kinds != {"method_concept"}:
            errors.append({"code": "METHOD_CONCEPT_REQUIRED", "request_id": rid})
        if op == "verification" and (not kinds <= {"previous_answer", "term", "sec", "pcep"}):
            errors.append({"code": "PREVIOUS_EVIDENCE_REQUIRED", "request_id": rid})
        if op == "verification" and any(
            (
                table[k]["binding_source"]
                not in {
                    "same_case_verified_evidence",
                    "unique_same_case_verified_evidence",
                    "unique_same_case_verified_evidence_reference",
                }
                for k in r["subjects"]
            )
        ):
            errors.append(
                {"code": "VERIFICATION_SUBJECT_NOT_FROM_PREVIOUS_EVIDENCE", "request_id": rid}
            )
        if op not in {"spatial", "spatial_sets"} and outputs & {
            "patches",
            "plot",
            "export",
            "overlap",
        }:
            errors.append({"code": "OUTPUT_OPERATION_MISMATCH", "request_id": rid})
        if op != "drug_label" and outputs & {"approval", "eligibility"}:
            errors.append({"code": "OFFICIAL_LABEL_OPERATION_REQUIRED", "request_id": rid})

    def identities(refs):
        return {(table[k]["type"], table[k]["canonical"]) for k in refs}

    if guard["exclude_refs"] and (
        not any(
            (
                identities(guard["exclude_refs"]) <= identities(r["exclude_refs"])
                and r["operation"] == "report"
                for r in requests
            )
        )
    ):
        errors.append({"code": "EXPLICIT_EXCLUSION_OMITTED", "refs": guard["exclude_refs"]})
    if guard["drug_label"] and (not any((r["operation"] == "drug_label" for r in requests))):
        errors.append({"code": "DRUG_LABEL_REQUIREMENT_OMITTED"})
    if guard["limits"] and (
        not any((r["operation"] == "limits" or "limits" in r["outputs"] for r in requests))
    ):
        errors.append({"code": "INFERENCE_BOUNDARY_OMITTED"})
    if guard["report_subject"] and (
        not any(
            (r["operation"] in {"report", "limits"} and "R0" in r["subjects"] for r in requests)
        )
    ):
        errors.append({"code": "REPORT_SUBJECT_OMITTED"})
    if guard["spatial"] and (
        not any(
            (
                r["operation"]
                in {"spatial", "spatial_sets", "coordinates", "verification", "topology"}
                for r in requests
            )
        )
    ):
        errors.append({"code": "SPATIAL_REQUIREMENT_OMITTED"})
    if guard.get("mixed_treatment") and (
        not any((r["operation"] == "treatment_context" for r in requests))
    ):
        errors.append({"code": "PATIENT_TREATMENT_BOUNDARY_OMITTED"})
    if guard.get("target_drug_collection") and (
        not any((r["operation"] == "collection" for r in requests))
    ):
        if not any((r["operation"] == "links" for r in requests)):
            errors.append({"code": "TARGET_DRUG_COLLECTION_OMITTED"})
    if guard.get("target_relationship") and (
        not any((r["operation"] in {"links", "collection"} for r in requests))
    ):
        errors.append(
            {
                "code": "TARGET_RELATIONSHIP_LOOKUP_OMITTED",
                "detail": (
                    "Retrieve the requested documented relation with links or the case "
                    "target/drug collection; pathway function records alone do not cover it."
                ),
            }
        )
    ranked = identities(
        ref for r in requests if r["operation"] == "target_ranking" for ref in r["subjects"]
    )
    for ref in guard.get("target_ranking_subjects", []):
        if not identities([ref]) <= ranked:
            errors.append({"code": "TARGET_RANKING_OMITTED", "ref": ref})
    if (
        guard.get("target_ranking_subjects")
        and guard.get("target_drug_research")
        and (not any((r["operation"] == "links" for r in requests)))
    ):
        errors.append({"code": "TARGET_DRUG_RESEARCH_OMITTED"})
    for ref in guard.get("explanation_subjects", []):
        if not any(
            (
                r["operation"] == "records" and ref in r["subjects"] and ("context" in r["outputs"])
                for r in requests
            )
        ):
            errors.append({"code": "NAMED_FUNCTION_QUERY_OMITTED", "ref": ref})
    if guard.get("set_comparison") and (
        not any((r["operation"] == "spatial_sets" for r in requests))
    ):
        errors.append({"code": "SPATIAL_SET_COMPARISON_OMITTED"})
    if guard.get("artifact_consistency") and (
        not any(("artifact_consistency" in r["outputs"] for r in requests))
    ):
        errors.append({"code": "ARTIFACT_CONSISTENCY_CHECK_OMITTED"})
    if guard.get("evidence_links") and (not any((r["operation"] == "links" for r in requests))):
        errors.append({"code": "EVIDENCE_LINK_QUERY_OMITTED"})

    def expanded_identities(refs):
        values = set()
        for ref in refs:
            a = table[ref]
            values.update(((v["type"], v["value"]) for v in a["members"])) if a[
                "type"
            ] == "evidence_chain" else values.add((a["type"], a["canonical"]))
        return values

    spatial_bound = expanded_identities(
        [
            ref
            for r in requests
            if r["operation"] in {"spatial", "spatial_sets"}
            for ref in r["subjects"]
        ]
    )
    for ref in guard["spatial_subjects"]:
        if ref in table and (not expanded_identities([ref]) <= spatial_bound):
            errors.append({"code": "SPATIAL_SUBJECT_OMITTED", "ref": ref})
    numeric_bound = expanded_identities(
        [ref for r in requests if r["operation"] in {"records", "limits"} for ref in r["subjects"]]
    )
    for r in requests:
        if r["operation"] == "report":
            numeric_bound.update(
                ((a["type"], a["canonical"]) for a in selected_entities(r, packet))
            )
    for ref in guard.get("numeric_subjects", []):
        if not expanded_identities([ref]) <= numeric_bound:
            errors.append({"code": "CASE_NUMERIC_QUERY_OMITTED", "ref": ref})
    for kind in ("plot", "export"):
        if guard[kind] and (not any((kind in r["outputs"] for r in requests))):
            errors.append({"code": "REQUIRED_OUTPUT_OMITTED", "output": kind})
    bound = {ref for r in requests for ref in r["subjects"] + r["exclude_refs"]}
    bound_identities = {(table[ref]["type"], table[ref]["canonical"]) for ref in bound}
    resolved = (packet.get("semantic_discovery") or {}).get("bound_selected_refs", [])
    if resolved and (not guard["explicit_subjects"]):
        resolved_ids = {(table[ref]["type"], table[ref]["canonical"]) for ref in resolved}
        if packet["semantic_discovery"].get("task") in {
            "pathway_evidence",
            "pathway_evidence_and_sites",
        }:
            records = {
                ref for r in requests if r["operation"] == "records" for ref in r["subjects"]
            }
            if not set(resolved) <= records:
                errors.append({"code": "THEME_PATHWAY_RECORD_OMITTED", "refs": resolved})
            if packet["semantic_discovery"]["task"] == "pathway_evidence_and_sites" or guard.get(
                "contributing_tissue"
            ):
                if not resolved_ids <= spatial_bound:
                    errors.append({"code": "THEME_PATHWAY_SITES_OMITTED", "refs": resolved})
        expanded = set(bound_identities)
        for r in requests:
            if r["operation"] == "report":
                expanded.update(((a["type"], a["canonical"]) for a in selected_entities(r, packet)))
        if not resolved_ids & expanded:
            errors.append(
                {
                    "code": "RESOLVED_QUERY_SUBJECTS_OMITTED",
                    "refs": resolved,
                    "scope": (
                        "resolved query identities must not be silently replaced; no positive "
                        "biological finding is implied"
                    ),
                }
            )
    for ref in guard["explicit_subjects"]:
        if (table[ref]["type"], table[ref]["canonical"]) not in bound_identities and (
            not any(
                (
                    r["operation"] == "report"
                    and any(
                        (
                            (a["type"], a["canonical"])
                            == (table[ref]["type"], table[ref]["canonical"])
                            for a in selected_entities(r, packet)
                        )
                    )
                    for r in requests
                )
            )
        ):
            errors.append({"code": "EXPLICIT_SUBJECT_OMITTED", "ref": ref})
    return errors


def selected_entities(request, packet):
    table = packet["references"]
    selected = []
    for ref in request["subjects"]:
        a = table[ref]
        if a["type"] == "evidence_chain":
            selected.extend(
                (
                    dict(
                        id=ref + "_" + str(i),
                        type=m["type"],
                        canonical=m["value"],
                        canonical_id=m["value"],
                        binding_source=a["binding_source"],
                    )
                    for (i, m) in enumerate(a["members"])
                )
            )
        elif a["type"] not in {"report", "target_drug"}:
            selected.append(copy.deepcopy(a))
    if request["operation"] == "report":
        excluded = {(table[k]["type"], table[k]["canonical"]) for k in request["exclude_refs"]}
        selected = [
            copy.deepcopy(a)
            for (key, a) in table.items()
            if key.startswith("R")
            and a["type"] == "term"
            and ((a["type"], a["canonical"]) not in excluded)
        ]
    return list({(a["type"], a["canonical"]): a for a in selected}.values())


def run_child(slot, selected, packet, report, snapshot, loaded_case, bundle_path):
    from vqa.interactive_engine import answer_case_bundle

    child = copy.deepcopy(packet)
    child["anchors"] = selected
    strategy = (packet.get("semantic_discovery") or {}).get("plan_comparison") or {}
    clauses = strategy.get("role_clauses", {})
    if len(selected) == 1 and selected[0]["canonical"] in clauses:
        child["_role_clause"] = clauses[selected[0]["canonical"]]
    (parameters, errors) = typed_request_parameters(slot, child)
    compiled = []
    if not errors:
        (compiled, errors) = compile_anchored_request(parameters, child, snapshot, report, "child")
    parts = []
    for c in compiled:
        if c.status == "ready_link":
            from vqa.evidence.links import answer_formal_links

            result = answer_formal_links(report, c)
            receipt = result["link_query_receipt"]
            complete = receipt["status"] in {"completed", "completed_no_match"} and (
                not receipt["missing_edges"]
            )
            coverage = {
                "status": "complete" if complete else "missing",
                "complete": complete,
                "link_query_receipt": receipt,
            }
        elif c.status == "ready_method":
            from vqa.answers.semantic_vqa import method_definitions

            result = method_definitions(c)
            coverage = {"status": result["status"], "complete": result["status"] == "complete"}
        elif c.status == "ready":
            c.plan.answer_language = "en"
            if c.plan.return_regions:
                requested = packet.get("_contract_outputs", [])
                c.plan.spatial_parameters["plot"] = "plot" in requested
                c.plan.spatial_parameters["export"] = "export" in requested
                if (
                    any((k in requested for k in ("plot", "export", "overlap")))
                    or packet.get("_contract_scope") == "all_matching"
                ):
                    c.plan.spatial_parameters["scope"] = "all_stored_matches"
            result = answer_case_bundle(
                bundle_path,
                packet["question"],
                loaded_case=loaded_case,
                conversation_state=copy.deepcopy(snapshot),
                router_mode="semantic_query",
                _compiled_plan=copy.deepcopy(c.plan),
                _commit_state=False,
                **packet.get("_web_spatial_selection", {}) if c.plan.return_regions else {},
            )
            coverage = request_evidence_coverage(c, result, report)
            if c.plan.return_regions:
                from vqa.spatial.spatial_queries import validate_spatial_receipt

                receipt = coverage.get("spatial_query_receipt") or {}
                rows = [
                    x["value"]
                    for x in result.get("claims", [])
                    if x["source"] == "region_grounding"
                ]
                checked = validate_spatial_receipt(receipt, c.plan.spatial_parameters, rows)
                coverage["contract_spatial_check"] = checked
                coverage["complete"] = checked["complete"] and receipt.get("status") in {
                    "completed",
                    "completed_no_match",
                }
                if receipt.get("status") == "completed":
                    text = []
                    text.extend(
                        (
                            (
                                f"{r['region_id']}: {r['term']}. coordinates=({r['source_x']}, "
                                f"{r['source_y']}). role={r['role']}. score/weight={r['score']}. "
                                f"unit={r['coordinate_unit']}."
                            )
                            for r in rows
                        )
                    )
                    text.append(
                        (
                            f"Matched {receipt['matched_count']} records, showing {len(rows)} "
                            "records. see receipt and CSV for the full list."
                        )
                    )
                    if receipt.get("artifact_manifest"):
                        text.append(
                            "Files: "
                            + ". ".join(
                                (a["path"] for a in receipt["artifact_manifest"]["artifacts"])
                            )
                        )
                    result["answer"] = "\n".join(text)
        else:
            result = {}
            coverage = {"status": c.status, "complete": False, "errors": c.errors}
        parts.append({"compiled_query": asdict(c), "coverage": coverage, "result": result})
    if errors:
        parts.append(
            {
                "coverage": {"status": "planning_error", "complete": False, "errors": errors},
                "result": {},
            }
        )
    return parts


def execute_request(request, packet, report, snapshot, loaded_case, bundle_path):
    op = request["operation"]
    selected = selected_entities(request, packet)
    parts = []
    outputs = set(request["outputs"])
    packet = copy.deepcopy(packet)
    packet["_contract_outputs"] = request["outputs"]
    packet["_contract_scope"] = request["scope"]
    if op in {"tissue", "validation"}:
        from vqa.evidence.research_context_tools import tissue_summary, validation_design

        value = tissue_summary(report) if op == "tissue" else validation_design(report, selected)
        kind = "case_tissue_summary" if op == "tissue" else "prospective_validation_definition"
        item = {
            "coverage": {"complete": True, "status": "complete"},
            "result": {
                "claims": [{"source": kind, "value": value}],
                "answer": json.dumps(value, ensure_ascii=False),
                "citations": [value["source_path"]],
            },
        }
        return ([item], {"complete": True, "status": "complete"}, "")
    if op == "topology":
        from vqa.spatial.topology_catalog import topology_catalog_result

        return topology_catalog_result(report)

    def child(action, refs, kind="case_record", **extra):
        slot = {"action": action, "subject_ref": refs[0]["id"], **extra}
        if action in {"read", "explain", "list", "locate"}:
            slot["evidence_kind"] = kind
        parts.extend(run_child(slot, refs, packet, report, snapshot, loaded_case, bundle_path))

    if op in {"records", "report", "limits"}:
        if op == "limits" and (not selected):
            selected = [
                copy.deepcopy(a)
                for (k, a) in packet["references"].items()
                if k.startswith("R") and a["type"] == "term"
            ]
        for a in selected:
            if a["type"] in {"term", "pcep", "sec"}:
                child("explain" if a["type"] == "pcep" or "context" in outputs else "read", [a])
        if op == "report" and (not packet["report_context"]):
            return ([], {"complete": False, "status": "missing_report_context"})
        if op == "report":
            context = packet["report_context"]
            source = {
                "source": "initial_report_selection",
                "value": {
                    "report_context_id": context["report_context_id"],
                    "case_id": context["case_id"],
                    "source_path": context.get("_source_path"),
                    "context_sha256": fingerprint(context),
                    "selection_rules": context["selection_rules"],
                    "selected_entities": [
                        {"type": a["type"], "value": a["canonical"]} for a in selected
                    ],
                    "excluded_entities": [
                        packet["references"][x]["canonical"] for x in request["exclude_refs"]
                    ],
                },
            }
            parts.append(
                {
                    "coverage": {"status": "complete", "complete": True},
                    "result": {
                        "claims": [source],
                        "answer": (
                            "The report orders pathways by their stored model scores. Ranks do "
                            "not establish statistical significance or measured activity."
                        ),
                        "citations": [context.get("_source_path") or context["report_context_id"]],
                    },
                }
            )
    elif op in {"spatial", "spatial_sets"}:
        subjects = [
            a for a in selected if a["type"] in {"term", "pcep", "target", "drug", "region"}
        ]
        if any((a["type"] in {"target", "drug"} for a in subjects)):
            subjects = subjects[:1]
        for a in subjects:
            child("locate", selected, "spatial_support") if len(subjects) == 1 else child(
                "locate", [a], "spatial_support"
            )
        if op == "spatial_sets":
            from vqa.spatial.spatial_queries import spatial_parameters, spatial_set_result

            child_packet = copy.deepcopy(packet)
            child_packet["anchors"] = selected
            params = spatial_parameters(child_packet, report)
            result = spatial_set_result(child_packet, params, [{"components": parts}])
            if result.get("complete") and result.get("required"):
                text = (
                    f"Same patch identifiers: shared {result['intersection_count']} patches, "
                    f"first only {result['left_only_count']} patches, second only "
                    f"{result['right_only_count']} patches."
                )
                parts.append(
                    {
                        "coverage": {"status": "complete", "complete": True},
                        "result": {
                            "claims": [{"source": "spatial_set_result", "value": result}],
                            "answer": text,
                        },
                    }
                )
            else:
                parts.append(
                    {
                        "coverage": {"status": "missing", "complete": False, "detail": result},
                        "result": {},
                    }
                )
    elif op == "links":
        from vqa.evidence.links import _members, formal_links

        entities = [{"type": a["type"], "value": a["canonical"]} for a in selected]
        if {a["type"] for a in selected} == {"target", "term"}:
            target = next((a["canonical"] for a in selected if a["type"] == "target"))
            path = Path((report.get("therapeutics") or {}).get("membership_source") or "")
            if not path.is_file():
                return ([], {"complete": False, "status": "source_unavailable"})
            stat = path.stat()
            members = _members(str(path), stat.st_size, stat.st_mtime_ns)
            rows = []
            for a in selected:
                if a["type"] != "term":
                    continue
                actual = next(
                    (
                        r
                        for r in report["mechanism"]["formal_terms"]
                        if a["canonical"] in (r["term_id"], r.get("term_name"))
                    )
                )
                rows.append(
                    {
                        "gene_symbol": target,
                        "term_id": actual["term_id"],
                        "term_name": actual.get("term_name"),
                        "case_score": actual["score"],
                        "membership_present": (str(actual["term_id"]), target) in members,
                        "source_path": str(path),
                        "query_executed": True,
                        "scope": "exact_pair_in_registered_membership_table",
                    }
                )
            answer = {
                "claims": [{"source": "formal_membership_check", "value": v} for v in rows],
                "answer": "\n".join(
                    (
                        (
                            f"{v['gene_symbol']}—{v['term_name']}: Membership "
                            f"{('present' if v['membership_present'] else 'unavailable')}. source "
                            f"{path}. This does not imply causation or measured protein abundance."
                        )
                        for v in rows
                    )
                ),
                "citations": [str(path)],
            }
            return (
                [{"coverage": {"complete": True, "status": "complete"}, "result": answer}],
                {"complete": True, "status": "complete", "required_outputs": request["outputs"]},
                "",
            )
        result = formal_links(report, entities)
        from types import SimpleNamespace

        from vqa.evidence.links import answer_formal_links

        answer = answer_formal_links(report, SimpleNamespace(binding_provenance=entities))
        parts.append(
            {
                "coverage": {
                    "status": result["status"],
                    "complete": result["status"] in {"completed", "completed_no_match"},
                    "link_query_receipt": result,
                },
                "result": answer,
            }
        )
    elif op == "association":
        sec = next((a for a in selected if a["type"] == "sec"))
        endpoint = next((a for a in selected if a["type"] == "endpoint"), None)
        slot = {"action": "associate", "subject_ref": sec["id"]}
        if endpoint:
            slot["endpoint_ref"] = endpoint["id"]
        else:
            slot["endpoint_scope"] = "registered_matching_records"
        parts.extend(run_child(slot, selected, packet, report, snapshot, loaded_case, bundle_path))
    elif op == "target_ranking":
        from vqa.evidence.target_ranking import ranking_evidence, ranking_text

        claims = []
        for subject in selected:
            value = ranking_evidence(report, subject["canonical"])
            if value:
                claims.append({"source": "target_ranking", "value": value})
        parts.append(
            {
                "coverage": {
                    "complete": len(claims) == len(selected),
                    "status": "complete" if len(claims) == len(selected) else "missing_target_rank",
                },
                "result": {
                    "claims": claims,
                    "answer": ranking_text(packet["question"], {"claims": claims}),
                },
            }
        )
    elif op == "treatment_context":
        context = report.get("clinical_context") or {}
        clinical_fields = {
            "histologic_subtype": report.get("histology_subtype")
            or context.get("histology_subtype"),
            "stage": context.get("stage"),
            "molecular_results": context.get("molecular_results"),
            "performance_status": context.get("performance_status"),
            "treatment_history": context.get("treatment_history"),
        }
        value = {
            "cancer_type": report.get("cancer_type"),
            "recorded_clinical_fields": clinical_fields,
            "missing_clinical_fields": [
                k for (k, v) in clinical_fields.items() if v is None or v == ""
            ],
            "source_scope": "available fields in the server-validated case bundle",
            "patient_specific_treatment_supported": False,
            "boundary": "The mechanism model output alone does not determine a treatment for this patient.",
        }
        parts.append(
            {
                "coverage": {"complete": True, "status": "complete"},
                "result": {
                    "claims": [{"source": "clinical_treatment_context", "value": value}],
                    "answer": "Clinical fields retrieved. Model scores cannot determine individual treatment.",
                },
            }
        )
    elif op == "collection":
        for kind in ("target", "drug"):
            slot = {
                "action": "list",
                "subject_kind": kind,
                "selection": "all_matching",
                "evidence_kind": "case_record",
            }
            parts.extend(run_child(slot, [], packet, report, snapshot, loaded_case, bundle_path))
    elif op == "definition":
        for a in selected:
            child("define", [a])
    elif op == "verification":
        previous = snapshot.last_evidence_record or {}
        if previous.get("case_id") != snapshot.case_id or not previous.get("claims"):
            return ([], {"complete": False, "status": "missing_previous_evidence"})
        parts.append(
            {
                "coverage": {"complete": True, "status": "complete"},
                "result": {
                    "claims": [
                        {"source": "previous_answer_evidence", "value": copy.deepcopy(previous)}
                    ],
                    "answer": "Previous evidence: " + json.dumps(previous, ensure_ascii=False),
                    "citations": previous.get("citations", []),
                },
            }
        )
    elif op == "drug_label":
        return (
            [],
            {
                "complete": False,
                "status": "insufficient_evidence",
                "boundary_handled": True,
                "missing": [
                    "versioned_official_label",
                    "indication_and_conditions",
                    "matched_case_clinical_or_molecular_data",
                ],
            },
        )
    elif op == "coordinates":
        source = report.get("spatial_evidence") or {}
        unit = source.get("coordinate_unit", "source_coordinates_unverified")
        graph = Path(source.get("graph_path", ""))
        if graph.suffix == ".npz":
            import numpy as np

            with np.load(graph, allow_pickle=False) as f:
                unit = str(f["coordinate_unit"].item())
        value = {
            "field_path": source.get("field_path"),
            "graph_path": source.get("graph_path"),
            "coordinate_unit": unit,
            "WSI_level0_transform_verified": False,
        }
        parts.append(
            {
                "coverage": {"complete": True, "status": "complete"},
                "result": {
                    "claims": [{"source": "spatial_source_metadata", "value": value}],
                    "answer": (
                        f"Source coordinates: {unit}. source: "
                        f"{source.get('field_path')}.unverified WSI level-0 mapping."
                    ),
                },
            }
        )
        if "artifact_consistency" in outputs:
            return (
                parts,
                {
                    "complete": False,
                    "status": "missing_artifact_reference",
                    "boundary_handled": True,
                },
            )
    complete = bool(parts) and all(
        (
            p["coverage"].get("complete", p["coverage"].get("status") in {"complete", "no_match"})
            for p in parts
        )
    )
    if op == "limits" or "limits" in outputs:
        parts.append(
            {
                "coverage": {"complete": True, "status": "complete"},
                "result": {
                    "claims": [],
                    "answer": (
                        "Interpretation: Pathway scores and PCEP/SEC are model outputs. Spatial "
                        "evidence indicates associations.These data alone cannot confirm "
                        "molecular activation, protein expression, drug efficacy or causality. "
                        "Cohort statistics cannot predict an individual outcome.Independent "
                        "measurements are needed."
                    ),
                },
            }
        )
        if not parts[:-1]:
            complete = op == "limits"
    if op == "report" and request["exclude_refs"]:
        excluded = {packet["references"][k]["canonical"] for k in request["exclude_refs"]}
        for p in parts:
            for c in p["result"].get("claims", []):
                if (
                    c["source"] == "mechanism_context.formal_terms"
                    and c["value"].get("term_name") in excluded
                ):
                    complete = False
    executed = any(
        (
            p["coverage"].get("complete")
            or p["coverage"].get("status")
            in {"complete", "no_match", "limited_scope", "completed", "completed_no_match"}
            for p in parts
        )
    )
    return (
        parts,
        {
            "complete": complete,
            "status": "complete" if complete else "limited_scope" if executed else "not_covered",
            "evidence_executed": executed,
            "required_outputs": request["outputs"],
            "resolved_entities": [
                {"type": a["type"], "value": a["canonical"], "binding_source": a["binding_source"]}
                for a in selected
            ],
        },
        "",
    )


def answer_contract(
    bundle_path, question, memory, loaded_case, *, use_llm=True, spatial_selection=None
):
    from vqa.planning.question_planner import plan_contract_request

    report = loaded_case[1]
    snapshot = copy.deepcopy(memory)
    packet = make_packet(question, report, snapshot)
    from vqa.evidence.atlas_runtime import enabled

    if enabled() and use_llm:
        from vqa.evidence.compound_evidence import pathway_profile, reference_context

        packet["_pathway_profile"] = pathway_profile(report)
        packet["_functional_reference"] = reference_context(report)
        packet["prior_question"] = (snapshot.last_evidence_record or {}).get("question")
    packet["_web_spatial_selection"] = dict(spatial_selection or {})
    base = {
        "guardrail": {
            "diagnosis": False,
            "treatment_recommendation": bool(packet["input_constraints"].get("mixed_treatment")),
            "dosing": False,
        },
        "case_id": snapshot.case_id,
        "sample_id": report.get("sample_id"),
        "question": question,
        "claims": [],
        "citations": [],
        "query_results": [],
        "anchoring": {
            k: v for (k, v) in packet.items() if k != "inventory" and (not k.startswith("_"))
        },
        "routing": {
            "mode": "semantic_contract",
            "task_dispatch": "qwen_semantic_decomposition_v1",
            "no_silent_fallback": True,
            "validator_rewrote_action": False,
        },
        "coverage": {"all_queries_complete": False, "requested_ids": [], "covered_ids": []},
    }
    if packet["errors"]:
        if any((e["code"] == "UNKNOWN_ENTITY" for e in packet["errors"])):
            return dict(
                base,
                answerability="unknown_entity",
                answer="Query not executed: " + json.dumps(packet["errors"], ensure_ascii=False),
                planning_errors=packet["errors"],
            )
        from vqa.answers.dialogue_boundaries import render_clarification

        (text, clarification) = render_clarification(question, packet["errors"])
        return dict(
            base,
            answerability="needs_clarification",
            answer=text,
            clarification=clarification,
            planning_errors=packet["errors"],
        )
    attempts = []
    repair = None
    parsed = None
    partial_plans = []
    for attempt in range(2):
        parsed = None
        wire = None
        raw = {}
        error_detail = None
        semantic_coverage = None
        try:
            if not use_llm:
                raise ValueError("semantic planner disabled")
            raw = plan_contract_request(packet, repair)
            wire = json.loads(raw["raw_output"])
            if (packet.get("semantic_discovery") or {}).get("task") == "no_direct_match":
                message = (
                    "No directly matching pathway was identified in the case registry. The query "
                    "therefore provides insufficient evidence for this interpretation."
                )
                return dict(
                    base,
                    answerability="insufficient_evidence",
                    answer=message,
                    requests=[],
                    raw_semantic=raw,
                    semantic_discovery=packet["semantic_discovery"],
                    answer_type="no_direct_pathway_match",
                )
            if raw.get("interface") == "typed_contract_calls":
                from vqa.planning.typed_contract_calls import decode_calls, planner_schema

                Draft202012Validator(planner_schema(packet)).validate(wire)
                parsed = decode_calls(wire)
            else:
                parsed = copy.deepcopy(wire)
            errors = validate_contract(parsed, packet)
            from vqa.evidence.atlas_runtime import enabled

            if not errors and raw.get("interface") == "typed_contract_calls":
                direct = (packet.get("semantic_discovery") or {}).get("plan_comparison")
                if direct:
                    semantic_coverage = {
                        "complete": True,
                        "tasks": packet["question_understanding"]["needs"],
                        "method": "functional plan obligations bound to source operations",
                    }
                elif (
                    not enabled()
                    or len((packet.get("question_understanding") or {}).get("needs", [])) > 1
                ):
                    from vqa.planning.semantic_task_dispatch import review_task_coverage

                    semantic_coverage = review_task_coverage(packet, parsed["requests"])
                    if not semantic_coverage["complete"]:
                        errors.append(
                            {"code": "SEMANTIC_TASKS_OMITTED", "review": semantic_coverage}
                        )
        except Exception as exc:
            error_detail = str(exc)
            errors = [
                {
                    "code": type(exc).__name__,
                    "path": list(getattr(exc, "absolute_path", [])),
                    "detail": str(getattr(exc, "message", exc))[:240],
                }
            ]
        if parsed and errors and all((e.get("code") == "SEMANTIC_TASKS_OMITTED" for e in errors)):
            tasks = semantic_coverage["tasks"]
            from vqa.planning.semantic_task_dispatch import preflight_task_covered

            partial_plans.append(
                (
                    sum(map(preflight_task_covered, tasks)) / len(tasks),
                    parsed,
                    raw,
                    semantic_coverage,
                    errors,
                )
            )
        attempts.append(
            {
                "attempt": attempt,
                "raw_semantic": raw,
                "validation_errors": errors,
                "semantic_task_coverage": semantic_coverage,
                "validation_exception_detail": error_detail,
                "state_committed": False,
            }
        )
        if not errors:
            break
        clarification = (
            isinstance(wire, dict)
            and isinstance(wire.get("requests"), list)
            and wire["requests"]
            and isinstance(wire["requests"][0], dict)
            and ("clarify" in wire["requests"][0])
        )
        if raw.get("raw_output"):
            repair = {"previous_output": raw["raw_output"], "previous_plan": wire, "errors": errors}
        else:
            break
    unmet = []
    if errors and partial_plans:
        (_, parsed, raw, semantic_coverage, errors) = max(partial_plans, key=lambda row: row[0])
    if errors and parsed and all((e.get("code") == "SEMANTIC_TASKS_OMITTED" for e in errors)):
        unmet = [
            t["need"]
            for t in (semantic_coverage or {}).get("tasks", [])
            if not preflight_task_covered(t)
        ]
        errors = []
    base.update(
        raw_semantic=raw,
        planning_attempts=attempts,
        question_understanding=packet.get("question_understanding"),
        task_coverage=semantic_coverage,
        semantic_discovery=packet.get("semantic_discovery"),
        unserved_user_needs=unmet,
    )
    if errors:
        return dict(
            base,
            answerability="planning_error",
            answer="I could not match this question to the available records. Please specify the finding you want to check.",
            planning_errors=errors,
        )
    requests = parsed["requests"]
    results = []
    texts = []
    claims = []
    citations = []
    focal = []
    for r in requests:
        try:
            (parts, coverage, note) = execute_request(
                r, packet, report, snapshot, loaded_case, bundle_path
            )
        except Exception as exc:
            parts = []
            coverage = {"complete": False, "status": "execution_failed", "error": repr(exc)}
            note = "Execution failed, no alternative evidence substituted."
        for part in parts:
            value = part["result"]
            claims.extend(value.get("claims", []))
            citations.extend(value.get("citations", []))
            if value.get("answer"):
                texts.append("[" + r["request_id"] + "] " + value["answer"])
        if note:
            texts.append("[" + r["request_id"] + "] " + note)
        results.append(
            {
                "request_id": r["request_id"],
                "contract": r,
                "components": parts,
                "coverage": coverage,
            }
        )
        if coverage["complete"]:
            focal.extend(
                (
                    {"type": a["type"], "value": a["canonical"]}
                    for a in selected_entities(r, packet)
                    if a["type"] in {"term", "sec", "pcep", "target", "drug"}
                )
            )
    full = bool(results) and (not unmet) and all((r["coverage"]["complete"] for r in results))
    any_complete = any((r["coverage"]["complete"] for r in results))
    any_supported_partial = any(
        (
            r["coverage"].get("evidence_executed")
            or any((p["coverage"].get("complete") for p in r["components"]))
            for r in results
        )
    )
    statuses = {r["coverage"]["status"] for r in results}
    status = (
        "answerable"
        if full
        else "partially_answerable"
        if any_complete or any_supported_partial
        else "insufficient_evidence"
        if "insufficient_evidence" in statuses
        else "needs_clarification"
    )
    answer = dict(
        base,
        answerability=status,
        answer="\n\n".join(texts) or "Required evidence unavailable.",
        requests=requests,
        answer_type="shared_contract_evidence",
        planner={
            "planner": "shared_request_contract",
            "intents": list(dict.fromkeys((r["operation"] for r in requests))),
            "entities": list({(e["type"], e["value"]): e for e in focal}.values()),
        },
        query_results=results,
        claims=claims,
        citations=list(dict.fromkeys(citations)),
        focal_entities=list({(e["type"], e["value"]): e for e in focal}.values()),
        coverage={
            "all_queries_complete": full,
            "scope": "generated tool requests; not independent question-level accuracy",
            "requested_ids": [r["request_id"] for r in requests],
            "covered_ids": [r["request_id"] for r in results if r["coverage"]["complete"]],
        },
        request_evidence_coverage={
            "complete": full,
            "checks": [{"request_id": r["request_id"], **r["coverage"]} for r in results],
        },
        spatial_artifacts=[
            p["coverage"]["spatial_query_receipt"]["artifact_manifest"]
            for r in results
            for p in r["components"]
            if p["coverage"].get("spatial_query_receipt", {}).get("artifact_manifest")
        ],
    )
    if claims and any_complete:
        previous = copy.deepcopy(memory.last_evidence_record)
        memory.update(question, answer)
        if all((r["operation"] == "verification" for r in requests)):
            memory.last_evidence_record = previous
    return answer
