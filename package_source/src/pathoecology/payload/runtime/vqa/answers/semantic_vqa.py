from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from vqa.planning.question_planner import QuestionPlan, build_case_inventory, deterministic_entities

ACTIONS = [
    "read",
    "explain",
    "list",
    "locate",
    "associate",
    "verify",
    "compare",
    "summarize",
    "define",
]
OBJECTS = [
    "pcep",
    "sec",
    "term",
    "axis",
    "target",
    "drug",
    "target_drug",
    "region",
    "spatial_ecology",
    "ecology",
    "method_concept",
    "previous_answer",
]
SELECTIONS = ["explicit", "all_matching", "top_ranked", "context_reference", "unspecified"]
NEEDS = [
    "mechanism",
    "ecology_context",
    "spatial",
    "cohort_statistics",
    "provenance",
    "method_definition",
    "numeric",
    "target_evidence",
    "drug_evidence",
]
FIELDS = {
    "action": {"type": "string", "enum": ACTIONS},
    "object": {"type": "string", "enum": OBJECTS},
    "mention": {"type": "string", "maxLength": 1024},
    "selection": {"type": "string", "enum": SELECTIONS},
    "endpoint": {"type": "string", "maxLength": 128},
    "evidence_needs": {"type": "array", "items": {"type": "string", "enum": NEEDS}, "maxItems": 8},
}
SEMANTIC_SCHEMA = {
    "type": "object",
    "properties": {
        "queries": {
            "type": "array",
            "minItems": 1,
            "maxItems": 3,
            "items": {
                "type": "object",
                "properties": FIELDS,
                "required": list(FIELDS),
                "additionalProperties": False,
            },
        },
        "unhandled_requests": {
            "type": "array",
            "items": {"type": "string", "maxLength": 512},
            "maxItems": 8,
        },
    },
    "required": ["queries"],
    "additionalProperties": False,
}
OPERATION_MAP = {
    ("explain", "pcep"): ["pcep_explanation"],
    ("read", "pcep"): ["pcep_explanation"],
    ("list", "pcep"): ["pcep_explanation"],
    ("read", "sec"): ["sec_numeric"],
    ("explain", "sec"): ["sec_numeric"],
    ("compare", "sec"): ["sec_numeric"],
    ("read", "term"): ["mechanism_explanation"],
    ("explain", "term"): ["mechanism_explanation"],
    ("list", "term"): ["mechanism_explanation"],
    ("compare", "term"): ["mechanism_explanation"],
    ("list", "target"): ["target_evidence"],
    ("list", "drug"): ["therapeutic_evidence"],
    ("read", "target"): ["target_evidence"],
    ("explain", "target"): ["target_evidence"],
    ("read", "drug"): ["therapeutic_evidence"],
    ("explain", "drug"): ["therapeutic_evidence"],
    ("list", "target_drug"): ["target_evidence", "therapeutic_evidence"],
    ("associate", "sec"): ["cohort_association"],
    ("locate", "term"): ["spatial_grounding"],
    ("locate", "region"): ["spatial_grounding"],
    ("explain", "spatial_ecology"): ["spatial_grounding"],
    ("verify", "previous_answer"): ["previous_answer_verification"],
    ("summarize", "ecology"): ["general_case_summary"],
}


@dataclass
class SemanticQuery:
    action: str
    object: str
    mention: str
    selection: str
    endpoint: str = ""
    evidence_needs: list[str] = field(default_factory=list)


@dataclass
class CompiledQuery:
    query: SemanticQuery
    plan: QuestionPlan | None = None
    selection: str = "unspecified"
    binding_provenance: list[dict] = field(default_factory=list)
    status: str = "needs_clarification"
    errors: list[dict] = field(default_factory=list)


def error_result(query, code, detail, status="needs_clarification"):
    return CompiledQuery(
        query, selection=query.selection, status=status, errors=[{"code": code, "detail": detail}]
    )


def full_sec_mentions(text):
    return re.findall("(?<![a-zA-Z0-9])SEC\\d*::[a-zA-Z0-9_:.-]+", text, re.I)


def resolve_query_entities(query, inventory, state, question):
    kind = "term" if query.object == "spatial_ecology" else query.object
    entities = []
    provenance = []
    complete = full_sec_mentions(question)
    if kind == "sec" and complete:
        unknown = [x for x in complete if x not in inventory.get("sec_features", [])]
        if unknown:
            return ([], [], [{"code": "UNKNOWN_ENTITY", "detail": unknown}])
    if query.selection == "explicit":
        mentioned = deterministic_entities(query.mention, inventory)
        user_named = deterministic_entities(question, inventory)
        entities = [e for e in mentioned if e["type"] == kind and e in user_named]
        if kind == "sec" and complete:
            entities = [e for e in entities if e["value"] in complete]
        if kind == "sec" and (not complete) and (not entities):
            family = re.search("(?<![a-z0-9])(C[123])(?![a-z0-9])", query.mention, re.I)
            if (
                family
                and family.group(1).casefold() in question.casefold()
                and re.search("\\bone\\b|\\bfirst\\b", question, re.I)
                and any(
                    (
                        "::" + family.group(1).upper() + "::" in x
                        for x in inventory.get("sec_features", [])
                    )
                )
            ):
                entities = [{"type": "sec_family", "value": family.group(1).upper()}]
        if not entities:
            return ([], [], [{"code": "UNKNOWN_ENTITY", "detail": query.mention}])
        source = "explicit_identity_or_registered_alias"
    elif query.selection == "context_reference":
        expected = str(inventory.get("_case_id") or "")
        if expected and state.case_id != expected:
            return ([], [], [{"code": "CASE_CONTEXT_MISMATCH", "detail": state.case_id}])
        entities = [e for e in state.focal_entities if e["type"] == kind]
        if not entities and state.last_evidence_record.get("case_id") == state.case_id:
            for claim in state.last_evidence_record.get("claims", []):
                if kind == "sec" and claim.get("source") == "sec_records":
                    entities.append({"type": "sec", "value": claim["value"]["feature"]})
        unique = {(e["type"], e["value"]) for e in entities}
        if len(unique) != 1:
            return ([], [], [{"code": "AMBIGUOUS_OR_MISSING_REFERENT", "detail": list(unique)}])
        entities = [{"type": k, "value": v} for (k, v) in unique]
        if entities[0] not in deterministic_entities(entities[0]["value"], inventory):
            return ([], [], [{"code": "UNKNOWN_CONTEXT_ENTITY", "detail": entities[0]}])
        source = "unique_same_case_previous_evidence"
    elif query.selection in {"all_matching", "top_ranked"}:
        if kind not in {"pcep", "term", "target", "drug", "target_drug", "ecology"}:
            return (
                [],
                [],
                [{"code": "UNSUPPORTED_SELECTION", "detail": query.selection + " for " + kind}],
            )
        source = "supported_selector_no_model_chosen_entity"
    else:
        return (
            [],
            [],
            [
                {
                    "code": "MISSING_SUBJECT",
                    "detail": "Specify an object, unique referent, or supported selector.",
                }
            ],
        )
    for e in entities:
        provenance.append(
            {**e, "binding_source": source, "case_id": state.case_id, "status": "resolved"}
        )
    if not entities:
        provenance.append(
            {"binding_source": source, "selection": query.selection, "case_id": state.case_id}
        )
    return (entities, provenance, [])


def compile_semantic_query(query, inventory, state, question):
    if query.action == "define" or query.object == "method_concept":
        concepts = [
            x
            for x in ["PCEP", "SEC"]
            if re.search("(?<![a-z0-9])" + x + "(?![a-z0-9])", query.mention or question, re.I)
        ]
        concepts = [
            x for x in concepts if re.search("(?<![a-z0-9])" + x + "(?![a-z0-9])", question, re.I)
        ]
        if not concepts:
            return error_result(
                query, "UNKNOWN_METHOD_CONCEPT", query.mention, "unsupported_parameter"
            )
        return CompiledQuery(
            query,
            selection=query.selection,
            status="ready_method",
            binding_provenance=[
                {
                    "type": "method_concept",
                    "value": x,
                    "binding_source": "versioned_method_registry",
                }
                for x in concepts
            ],
        )
    operations = OPERATION_MAP.get((query.action, query.object))
    if "spatial" in query.evidence_needs:
        if query.object not in {"term", "region", "pcep", "target", "drug"} or query.action not in {
            "read",
            "list",
            "explain",
            "locate",
        }:
            return error_result(
                query, "UNSUPPORTED_SPATIAL_SUBJECT", query.object, "unsupported_parameter"
            )
        operations = ["spatial_grounding"]
    if not operations:
        return error_result(
            query,
            "UNSUPPORTED_ACTION_OBJECT",
            [query.action, query.object],
            "unsupported_parameter",
        )
    if query.object == "previous_answer":
        if not state.last_evidence_record.get("claims"):
            return error_result(query, "NO_PREVIOUS_EVIDENCE", "No previous factual answer")
        if state.last_evidence_record.get("case_id") != state.case_id:
            return error_result(
                query, "CASE_CONTEXT_MISMATCH", "Previous answer belongs to a different case"
            )
        entities = []
        bindings = [{"binding_source": "same_case_previous_answer", "case_id": state.case_id}]
        errors = []
    elif query.object == "ecology" and query.action == "summarize":
        entities = []
        bindings = [{"binding_source": "current_case_summary"}]
        errors = []
    else:
        (entities, bindings, errors) = resolve_query_entities(query, inventory, state, question)
    if errors:
        return CompiledQuery(
            query,
            selection=query.selection,
            binding_provenance=bindings,
            errors=errors,
            status="unknown_entity"
            if any((e["code"] == "UNKNOWN_ENTITY" for e in errors))
            else "needs_clarification",
        )
    if query.action == "associate":
        endpoint = query.endpoint
        if (
            not endpoint
            or endpoint.casefold() not in question.casefold()
            or endpoint not in inventory.get("endpoints", [])
        ):
            return error_result(query, "MISSING_OR_UNKNOWN_ENDPOINT", endpoint)
        entities.append({"type": "endpoint", "value": endpoint})
        bindings.append(
            {
                "type": "endpoint",
                "value": endpoint,
                "binding_source": "explicit_endpoint",
                "case_id": state.case_id,
            }
        )
    plan = QuestionPlan(
        operations,
        entities,
        "none",
        operations[:],
        "spatial_grounding" in operations,
        "en",
        "semantic_query_compiled",
    )
    plan.answer_scope = "strongest" if query.selection == "top_ranked" else "focused"
    canonical = question + " " + " ".join((e["value"] for e in entities))
    if query.selection == "top_ranked":
        canonical += " highest ranked"
    if query.selection == "all_matching":
        canonical += " list"
    from vqa.planning.conversation import PlanValidator

    validation = PlanValidator().validate(plan, inventory["_report"], state, canonical)
    if not validation["valid"]:
        return CompiledQuery(
            query, plan, query.selection, bindings, "unsupported_parameter", validation["errors"]
        )
    return CompiledQuery(query, plan, query.selection, bindings, "ready")


def method_definitions(compiled):
    path = Path(__file__).resolve().parents[2] / "spatial/methods.md"
    if not path.is_file():
        return {
            "status": "insufficient_evidence",
            "errors": [{"code": "METHOD_SOURCE_MISSING", "detail": str(path)}],
        }
    content = path.read_text()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    definitions = {
        "PCEP": (
            "PCEP8_CASE_COORDINATES",
            (
                "Eight ecological program scores summarize pathway contributions across tissue "
                "compartments. Raw coordinates differ from display z scores."
            ),
        ),
        "SEC": (
            "SEC330_CASE_CONFIGURATION",
            (
                "The 330 descriptors measure spatial patterns in positive program fields. They do "
                "not establish causality."
            ),
        ),
    }
    claims = []
    for bound in compiled.binding_provenance:
        concept = bound.get("value", bound.get("canonical"))
        (anchor, text) = definitions[concept]
        if anchor not in content:
            return {
                "status": "insufficient_evidence",
                "errors": [{"code": "METHOD_SOURCE_ANCHOR_MISSING", "detail": concept}],
            }
        line = content[: content.index(anchor)].count("\n") + 1
        claims.append(
            {
                "source": "method_definition",
                "value": {
                    "concept": concept,
                    "definition": text,
                    "registry_version": "semantic_query_PCEP8_SEC330_source_corrected_v1",
                    "source_path": str(path),
                    "source_sha256": digest,
                    "source_line": line,
                    "scope": "Generic definition only; no dimension, filtration or case activation inferred.",
                },
            }
        )
    return {
        "status": "complete",
        "claims": claims,
        "citations": [
            c["value"]["source_path"] + ":" + str(c["value"]["source_line"]) for c in claims
        ],
        "focal_entities": [],
        "answer": "\n".join((c["value"]["definition"] for c in claims)),
        "scope": "The definition does not establish activity,  or specify this analysis.",
    }


def validate_evidence_coverage(compiled, result):
    claims = result.get("claims", [])
    intents = set(compiled.plan.intents) if compiled.plan else set()
    expected = set()
    if "sec_numeric" in intents:
        expected.add("sec_records")
    if "cohort_association" in intents:
        expected.add("cohort_records")
    if "previous_answer_verification" in intents:
        expected.add("previous_answer_evidence")
    if "spatial_grounding" in intents and (
        not any((c["source"] == "local_spatial_evidence" for c in claims))
    ):
        expected.add("region_grounding")
    if "pcep_explanation" in intents:
        expected.add("pcep_context.")
    if "mechanism_explanation" in intents:
        expected.add("mechanism_context.formal_terms")
    if intents & {"target_evidence", "therapeutic_evidence"}:
        expected.add("evidence_rows")
    missing = [p for p in expected if not any((c["source"].startswith(p) for c in claims))]
    needs = set(compiled.query.evidence_needs)
    needs_sources = {
        "cohort_statistics": ["cohort_records"],
        "spatial": ["region_grounding", "local_spatial_evidence"],
        "ecology_context": ["pcep_context.", "mechanism_context."],
        "mechanism": ["mechanism_context.formal_terms", "pcep_identity"],
        "target_evidence": ["evidence_rows"],
        "drug_evidence": ["evidence_rows"],
    }
    for need, prefixes in needs_sources.items():
        if need in needs and (
            not any((any((c["source"].startswith(p) for p in prefixes)) for c in claims))
        ):
            missing.append("requested_" + need)
    if "provenance" in needs and (
        not (
            result.get("citations")
            or any((c["source"] == "previous_answer_evidence" for c in claims))
        )
    ):
        missing.append("requested_provenance")
    named = (
        {e["value"] for e in compiled.plan.entities if e["type"] == "sec"}
        if compiled.plan
        else set()
    )
    returned = {c["value"]["feature"] for c in claims if c["source"] == "sec_records"}
    if named and "sec_numeric" in intents and (returned != named):
        missing.append("exact_SEC_identity")
    cohort = {c["value"]["feature"] for c in claims if c["source"] == "cohort_records"}
    if named and "cohort_association" in intents and (not cohort or not cohort <= named):
        missing.append("cohort_feature_identity")
    if "cohort_association" in intents:
        endpoints = [e["value"] for e in compiled.plan.entities if e["type"] == "endpoint"]
        if not endpoints and "registered_endpoint_enumeration" not in compiled.query.evidence_needs:
            missing.append("missing_endpoint_binding")
        if endpoints and any(
            (
                not any(
                    (
                        re.search(
                            "(^|_)" + re.escape(ep) + "($|_)",
                            str(c["value"].get("endpoint", "")),
                            re.I,
                        )
                        for ep in endpoints
                    )
                )
                for c in claims
                if c["source"] == "cohort_records"
            )
        ):
            missing.append("cohort_endpoint_identity")
    if any((c["source"] == "sec_records" and c["value"].get("value") is None for c in claims)):
        missing.append("finite_SEC_value")
    target_rows = [c["value"] for c in claims if c["source"] == "evidence_rows"]
    if ("target_evidence" in intents or "target_evidence" in needs) and (
        not any((r.get("gene_symbol") for r in target_rows))
    ):
        missing.append("target_identity")
    if ("therapeutic_evidence" in intents or "drug_evidence" in needs) and (
        not any((r.get("drug_name") for r in target_rows))
    ):
        missing.append("drug_database_link")
    if compiled.plan:
        for e in compiled.plan.entities:
            if e["type"] == "pcep" and (
                not any(
                    (
                        c["source"]
                        in (
                            "pcep_context.stable_pcep_z." + e["value"],
                            "pcep_context.pcep_scores." + e["value"],
                        )
                        for c in claims
                    )
                )
            ):
                missing.append("exact_PCEP_identity")
            if e["type"] == "term" and "mechanism_explanation" in intents:
                if not any(
                    (
                        c["source"] == "mechanism_context.formal_terms"
                        and (c["value"].get("term_name") or c["value"].get("term_id")) == e["value"]
                        for c in claims
                    )
                ):
                    missing.append("exact_term_identity")
    limited = compiled.selection == "all_matching"
    return {
        "status": "missing" if missing else "limited_scope" if limited else "complete",
        "missing": missing,
        "requested_scope": compiled.selection,
        "returned_count": len(target_rows) if target_rows else len(claims),
        "total_count": None,
        "truncated": None,
        "scope_fidelity": "unknown" if limited else "bound_object_evidence_checked",
        "causal_interpretation_supported": False,
    }


COLLECTIONS = [
    "none",
    "pcep",
    "term",
    "target",
    "drug",
    "target_drug",
    "ecology",
    "spatial_ecology",
]
REGISTRY_KEYS = {
    "sec": "sec_features",
    "pcep": "pceps",
    "term": "terms",
    "axis": "axes",
    "endpoint": "endpoints",
    "target": "targets",
    "drug": "drugs",
    "region": "regions",
}


def anchored_request_schema(anchor_ids):
    ref = (
        {"type": "string", "enum": list(anchor_ids)}
        if anchor_ids
        else {"type": "string", "pattern": "^NEVER_A_VALID_REF$"}
    )
    fields = {
        "action": {"type": "string", "enum": ACTIONS},
        "refs": {"type": "array", "items": ref, "maxItems": 8},
        "selection": {"type": "string", "enum": SELECTIONS},
        "collection": {"type": "string", "enum": COLLECTIONS},
        "top_k": {"type": "integer", "minimum": 0, "maximum": 100},
    }
    return {
        "type": "object",
        "properties": {
            "requests": {
                "type": "array",
                "minItems": 1,
                "maxItems": 3,
                "items": {
                    "type": "object",
                    "properties": fields,
                    "required": list(fields),
                    "additionalProperties": False,
                },
            }
        },
        "required": ["requests"],
        "additionalProperties": False,
    }


def typed_request_schema(anchors):
    table = {a["id"]: a for a in anchors if not a.get("excluded")}
    branches = []

    def branch(action, properties):
        props = {"action": {"const": action}, **properties}
        branches.append(
            {
                "type": "object",
                "properties": props,
                "required": list(props),
                "additionalProperties": False,
            }
        )

    def refs(kinds):
        return [key for (key, a) in table.items() if a["type"] in kinds]

    def field(values):
        return {"type": "string", "enum": values}

    single = {
        "read": {"pcep", "sec", "term", "target", "drug"},
        "explain": {"pcep", "sec", "term", "target", "drug"},
        "list": {"pcep", "term", "target", "drug"},
        "locate": {"term", "region", "pcep", "target", "drug"},
        "define": {"method_concept"},
        "verify": {"previous_answer", "sec", "pcep", "term"},
    }
    for action, kinds in single.items():
        allowed = refs(kinds)
        if action == "verify":
            allowed = [key for key in allowed if key.startswith("H")]
        if allowed:
            properties = {"subject_ref": field(allowed)}
            if action in {"read", "list", "explain"}:
                properties["evidence_kind"] = {"const": "case_record"}
            elif action == "locate":
                properties["evidence_kind"] = {"const": "spatial_support"}
            branch(action, properties)
    for action in ("read", "list", "explain"):
        allowed = refs({"term", "region"})
        if allowed:
            branch(
                action,
                {"subject_ref": field(allowed), "evidence_kind": {"const": "spatial_support"}},
            )
    for first, a in table.items():
        for second, b in table.items():
            if (a["type"], b["type"]) in {
                ("target", "term"),
                ("target", "drug"),
                ("drug", "target"),
            }:
                for action in ("read", "explain"):
                    branch(
                        action,
                        {
                            "subject_ref": {"const": first},
                            "other_ref": {"const": second},
                            "evidence_kind": {"const": "case_record"},
                        },
                    )
    subjects = refs({"sec"})
    endpoints = refs({"endpoint"})
    if subjects and endpoints:
        branch("associate", {"subject_ref": field(subjects), "endpoint_ref": field(endpoints)})
    if subjects and (not endpoints):
        branch(
            "associate",
            {
                "subject_ref": field(subjects),
                "endpoint_scope": {"const": "registered_matching_records"},
            },
        )
    for first, a in table.items():
        for second, b in table.items():
            if (
                a["type"] in {"sec", "method_concept", "term"}
                and a["type"] == b["type"]
                and (a["canonical"] != b["canonical"])
            ):
                branch("compare", {"subject_ref": {"const": first}, "other_ref": {"const": second}})
    for action, kinds in [
        ("list", ["pcep", "term", "target", "drug", "target_drug"]),
        ("summarize", ["ecology"]),
    ]:
        properties = {
            "subject_kind": field(kinds),
            "selection": field(["all_matching", "top_ranked"]),
        }
        properties["evidence_kind"] = {
            "const": "spatial_support" if kinds == ["spatial_ecology"] else "case_record"
        }
        branch(action, properties)
    reasons = ["ambiguous_request", "unsupported_operation"]
    if not table:
        reasons.insert(0, "missing_subject")
    clarification = {
        "type": "object",
        "properties": {"action": {"const": "clarify"}, "reason": field(reasons)},
        "required": ["action", "reason"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "requests": {
                "anyOf": [
                    {"type": "array", "minItems": 1, "maxItems": 3, "items": {"anyOf": branches}},
                    {"type": "array", "minItems": 1, "maxItems": 1, "items": clarification},
                ]
            }
        },
        "required": ["requests"],
        "additionalProperties": False,
    }


def typed_request_parameters(request, packet):
    from jsonschema import Draft202012Validator

    errors = list(
        Draft202012Validator(typed_request_schema(packet["anchors"])).iter_errors(
            {"requests": [request]}
        )
    )
    if errors:
        return (None, [{"code": "TYPED_PARAMETER_CONTRACT", "detail": errors[0].message}])
    if request["action"] == "clarify":
        return (None, [{"code": "MODEL_REQUESTS_CLARIFICATION", "reason": request["reason"]}])
    refs = [request[k] for k in ("subject_ref", "endpoint_ref", "other_ref") if k in request]
    table = {a["id"]: a for a in packet["anchors"]}
    history = any(
        (
            table[key]["binding_source"]
            in {
                "same_case_previous_evidence",
                "unique_same_case_verified_evidence",
                "same_turn_unique_reference",
            }
            for key in refs
        )
    )
    return (
        {
            "action": request["action"],
            "refs": refs,
            "collection": request.get("subject_kind", "none"),
            "selection": ("context_reference" if history else "explicit")
            if refs
            else request["selection"],
            "top_k": 0,
            "evidence_kind": request.get("evidence_kind", "case_record"),
            "endpoint_scope": request.get("endpoint_scope", "explicit"),
        },
        [],
    )


def _registry(report, inventory):
    from vqa.planning.question_planner import ENTITY_ALIASES

    inv = copy.deepcopy(inventory)
    mech = report.get("mechanism") or {}
    axis_rows = mech.get("top_axes") or []
    inv["axes"] = list(
        dict.fromkeys(
            (
                str(r.get("axis_id") or r.get("axis") or r.get("name"))
                for r in axis_rows
                if isinstance(r, dict) and (r.get("axis_id") or r.get("axis") or r.get("name"))
            )
        )
    )
    spellings = {}

    def add(spelling, kind, value, source):
        if str(spelling).strip():
            spellings.setdefault(str(spelling).casefold(), set()).add((kind, value, source))

    for kind, key in REGISTRY_KEYS.items():
        for value in inv.get(key, []):
            add(value, kind, value, "question_exact")

    def alias(name, canonical, source):
        for kind, key in REGISTRY_KEYS.items():
            for value in inv.get(key, []):
                if value.casefold() == str(canonical).casefold():
                    add(name, kind, value, source)

    for name, value in ENTITY_ALIASES.items():
        alias(name, value, "reviewed_code_alias")
    for name, value in inv.get("aliases", {}).items():
        for v in value if isinstance(value, list) else [value]:
            alias(name, v, "case_registry_alias")
    for row in mech.get("formal_terms", []):
        if isinstance(row, dict):
            canonical = str(row.get("term_name") or row.get("term_id") or "")
            if row.get("term_id"):
                alias(row["term_id"], canonical, "formal_term_id")
            for name in row.get("aliases", []):
                alias(name, canonical, "case_registry_alias")
    for row in axis_rows:
        if isinstance(row, dict):
            canonical = str(row.get("axis_id") or row.get("axis") or row.get("name") or "")
            for name in [row.get("name"), row.get("axis_name")]:
                if name:
                    alias(name, canonical, "formal_axis_alias")
    tx = report.get("therapeutics") or {}
    for kind, key in [("target", "targets"), ("drug", "drugs")]:
        for row in tx.get(key, []):
            if not isinstance(row, dict):
                continue
            canonical = (
                row.get("gene_symbol") or row.get("target")
                if kind == "target"
                else row.get("drug_name") or row.get("drug")
            )
            names = row.get("aliases") or row.get("gene_aliases") or []
            if isinstance(names, str):
                names = re.split("[|,;]", names)
            for name in names:
                alias(name, canonical, "case_registry_alias")
    for value in inv.get("pceps", []):
        m = re.fullmatch("PCEP0*(\\d+)", value, re.I)
        if m:
            for name in [f"PCEP-{int(m[1])}", f"PCEP_{int(m[1])}", f"PCEP{int(m[1])}"]:
                alias(name, value, "reviewed_PCEP_numeric_alias")
    return (inv, spellings)


def _span_matches(text, spelling):
    pattern = "\\s*".join((re.escape(part) for part in re.split("\\s+", spelling.strip())))
    return re.finditer("(?<![A-Za-z0-9_])" + pattern + "(?![A-Za-z0-9_])", text, re.I)


def anchor_question(question, report, state, inventory=None):
    (inv, spellings) = _registry(
        report, inventory if inventory is not None else build_case_inventory(report)
    )
    anchors = []
    errors = []
    reserved = []

    def insert(start, end, kind, canonical, source, candidates=None):
        anchor = {
            "id": f"E{len(anchors)}",
            "type": kind,
            "canonical": canonical,
            "span": [start, end],
            "surface": question[start:end],
            "binding_source": source,
            "case_id": state.case_id,
        }
        if candidates:
            anchor["candidates"] = candidates
        anchor["canonical_id"] = (
            next(
                (
                    str(r.get("term_id") or canonical)
                    for r in (report.get("mechanism") or {}).get("formal_terms", [])
                    if isinstance(r, dict) and (r.get("term_name") or r.get("term_id")) == canonical
                ),
                canonical,
            )
            if kind == "term"
            else canonical
        )
        anchors.append(anchor)
        reserved.append((start, end))
        return anchor

    def overlaps(start, end):
        return any((start < b and end > a for (a, b) in reserved))

    for m in re.finditer("(?<![A-Za-z0-9_])SEC\\d*::[A-Za-z0-9_:.-]+", question, re.I):
        value = m.group()
        valid = value in inv.get("sec_features", [])
        insert(*m.span(), "sec", value, "question_exact" if valid else "unknown_explicit_SEC")
        if not valid:
            errors.append({"code": "UNKNOWN_ENTITY", "span": list(m.span()), "entity": value})
    for m in re.finditer("(?<![A-Za-z0-9_])PCEP[-_ ]?\\d+(?![A-Za-z0-9_])", question, re.I):
        if overlaps(*m.span()):
            continue
        found = {(k, v) for (k, v, s) in spellings.get(m.group().casefold(), set()) if k == "pcep"}
        if not found:
            insert(*m.span(), "pcep", m.group(), "unknown_explicit_PCEP")
            errors.append({"code": "UNKNOWN_ENTITY", "span": list(m.span()), "entity": m.group()})
    candidates = []
    for spelling, values in spellings.items():
        for m in _span_matches(question, spelling):
            candidates.append((m.start(), m.end(), values))
    for start, end, values in sorted(candidates, key=lambda x: (-(x[1] - x[0]), x[0])):
        if overlaps(start, end):
            continue
        identities = {(k, v) for (k, v, s) in values}
        if len(identities) != 1:
            insert(start, end, "ambiguous", "", "ambiguous_registry_alias", sorted(identities))
            errors.append(
                {"code": "AMBIGUOUS_ALIAS", "span": [start, end], "candidates": sorted(identities)}
            )
        else:
            (kind, value) = next(iter(identities))
            source = (
                "question_exact"
                if any((s == "question_exact" for (k, v, s) in values))
                else sorted(values)[0][2]
            )
            insert(start, end, kind, value, source)
    record = state.last_evidence_record or {}
    same_record = (
        record.get("case_id") == state.case_id
        and bool(record.get("claims") or record.get("query_receipts"))
        and (not state.case_key or record.get("case_key") == state.case_key)
    )
    verified = set()
    if same_record:
        for claim in record["claims"]:
            value = claim.get("value")
            source = claim.get("source", "")
            if source == "sec_records" and isinstance(value, dict):
                verified.add(("sec", value.get("feature")))
            elif source.startswith(("pcep_context.stable_pcep_z.", "pcep_context.pcep_scores.")):
                verified.add(("pcep", source.rsplit(".", 1)[-1]))
            elif source == "mechanism_context.formal_terms" and isinstance(value, dict):
                verified.add(("term", value.get("term_name") or value.get("term_id")))
            elif source == "cohort_records" and isinstance(value, dict):
                verified.add(("sec", value.get("feature")))
            elif source == "formal_mechanism_link" and isinstance(value, dict):
                if value.get("gene_symbol"):
                    verified.add(("target", value["gene_symbol"]))
                if value.get("drug_name"):
                    verified.add(("drug", value["drug_name"]))
                if value.get("term_name"):
                    verified.add(("term", value["term_name"]))
            elif source in {"region_grounding", "local_spatial_evidence"} and isinstance(
                value, dict
            ):
                mentioned = value.get("term") or value.get("term_name") or value.get("term_id")
                for row in (report.get("mechanism") or {}).get("formal_terms", []):
                    if mentioned in {row.get("term_id"), row.get("term_name")}:
                        verified.add(("term", row.get("term_name") or row.get("term_id")))
        for receipt in record.get("query_receipts", []):
            if receipt.get("status") not in {"completed", "completed_no_match"}:
                continue
            mentioned = receipt.get("entity")
            for row in (report.get("mechanism") or {}).get("formal_terms", []):
                if mentioned in {row.get("term_id"), row.get("term_name")}:
                    verified.add(("term", row.get("term_name") or row.get("term_id")))
    for m in re.finditer("previous answer|last answer", question, re.I):
        if overlaps(*m.span()):
            continue
        if not same_record:
            errors.append({"code": "NO_PREVIOUS_EVIDENCE", "span": list(m.span())})
            continue
        a = insert(
            *m.span(), "previous_answer", "previous_verified_answer", "same_case_previous_evidence"
        )
        a["id"] = "H_pending"
        a["evidence_turn"] = record.get("turn")
    pronouns = "\\bits?\\b|\\b(?:this|that) (?:feature|pathway|programme|program)\\b"
    for m in re.finditer(pronouns, question, re.I):
        if overlaps(*m.span()):
            continue
        prefix = re.split("[,;.]", question[: m.start()])[-1]
        if re.search("ignore", prefix, re.I):
            continue
        kind = (
            "sec"
            if re.search("SEC", m.group(), re.I)
            else "term"
            if re.search("pathway", m.group(), re.I)
            else None
        )
        local = {
            (a["type"], a["canonical"])
            for a in anchors
            if a["type"] not in {"endpoint", "previous_answer", "ambiguous"}
            and a["span"][1] <= m.start()
        }
        local = {x for x in local if kind is None or x[0] == kind}
        focal = {
            (e.get("type"), e.get("value"))
            for e in state.focal_entities
            if (e.get("type"), e.get("value")) in verified
        }
        focal = {x for x in focal if kind is None or x[0] == kind}
        if (
            not local
            and m.group().casefold() == "its"
            and state.case_id
            and (report.get("_query_report_context") or {}).get("case_id") == state.case_id
            and re.search(
                r"\b(?:report|slide|specimen|case)\b[^?!.]*$", question[: m.start()], re.I
            )
            and re.match(
                r"\s+(?:(?:main|top|dominant|predicted)\s+)?"
                r"(?:pathways|mechanisms|tissue composition|findings)\b",
                question[m.end() :],
                re.I,
            )
        ):
            continue
        # A ranking request can refer to a pathway before its name is known.
        if (
            not local
            and m.group().casefold() == "its"
            and re.search(
                r"\b(?:which|what)\b[^?!.]{0,160}\bpathway\b[^?!.]{0,90}\b(?:highest|lowest)\b",
                question[: m.start()],
                re.I,
            )
        ):
            continue
        choices = local or focal
        if len(choices) != 1:
            introduction = question[: m.start()]
            if (
                not local
                and (not focal)
                and (m.group().casefold() == "its")
                and re.search(
                    (
                        "\\b(?:which|what)\\b[^?!.]{0,220}\\b(?:relationships?|features?|"
                        "measurements?|metrics?)\\b"
                    ),
                    introduction,
                    re.I,
                )
            ):
                continue
            errors.append(
                {
                    "code": "AMBIGUOUS_OR_MISSING_REFERENT",
                    "span": list(m.span()),
                    "candidates": sorted(choices),
                }
            )
            continue
        (k, v) = next(iter(choices))
        if v not in inv.get(REGISTRY_KEYS.get(k, ""), []):
            errors.append({"code": "UNKNOWN_CONTEXT_ENTITY", "entity": v})
            continue
        a = insert(
            *m.span(),
            k,
            v,
            "same_turn_unique_reference" if local else "unique_same_case_verified_evidence",
        )
        a["id"] = "H_pending"
        a["evidence_turn"] = record.get("turn") if not local else None
    if re.search("definition|concept", question, re.I):
        for m in re.finditer("(?<![A-Za-z0-9_])(?:PCEP|SEC)(?![A-Za-z0-9_])", question, re.I):
            if not overlaps(*m.span()):
                insert(*m.span(), "method_concept", m.group().upper(), "versioned_method_registry")
    anchors.sort(key=lambda a: a["span"][0])
    ni = nh = 0
    for a in anchors:
        history = a["binding_source"] in {
            "same_case_previous_evidence",
            "unique_same_case_verified_evidence",
            "same_turn_unique_reference",
        }
        a["id"] = f"H{nh}" if history else f"E{ni}"
        if history:
            nh += 1
        else:
            ni += 1
        (start, end) = a["span"]
        prefix = re.split("[,;.]", question[:start])[-1]
        suffix = re.split("[,;.]", question[end:])[0]
        a["excluded"] = bool(
            re.search("ignore|do not query", prefix, re.I) or re.match(".{0,6}distractor", suffix)
        )
    text = question
    for a in reversed(anchors):
        text = text[: a["span"][0]] + f"[{a['id']}:{a['type']}]" + text[a["span"][1] :]
    return {
        "question": question,
        "text": text,
        "anchors": anchors,
        "errors": errors,
        "case_id": state.case_id,
        "inventory": inv,
        "same_case_previous_evidence": same_record,
    }


def compile_anchored_request(request, packet, state, report, request_id):
    if re.search("previous case|other slide|two cases", packet["question"], re.I):
        return (
            [],
            [
                {
                    "code": "INTERFACE_GAP_CROSS_CASE",
                    "detail": "A second verified case binding is not available.",
                }
            ],
        )
    refs = request["refs"]
    table = {a["id"]: a for a in packet["anchors"]}
    if len(refs) != len(set(refs)):
        return ([], [{"code": "DUPLICATE_REF"}])
    if any((r not in table or table[r].get("excluded") for r in refs)):
        return ([], [{"code": "UNKNOWN_OR_EXCLUDED_REF", "refs": refs}])
    selected = [table[r] for r in refs]
    kinds = {a["type"] for a in selected}
    action = request["action"]
    collection = request["collection"]
    selection = request["selection"]
    asked_k = re.search("(?:(?<![A-Za-z0-9_])top[- ]?)(\\d+)", packet["text"], re.I)
    if request["top_k"] not in (0, 1) or (asked_k and int(asked_k[1]) != 1):
        return (
            [],
            [
                {
                    "code": "INTERFACE_GAP_TOP_K",
                    "value": int(asked_k[1]) if asked_k else request["top_k"],
                }
            ],
        )
    if (request["top_k"] == 1 or asked_k) and selection != "top_ranked":
        return ([], [{"code": "SELECTION_MODIFIER_CONTRADICTION"}])
    if selected and collection != "none":
        return ([], [{"code": "ANCHOR_COLLECTION_CONTRADICTION"}])
    if not selected and collection == "none":
        return ([], [{"code": "MISSING_SUBJECT"}])
    if selected and selection not in {"explicit", "context_reference"}:
        return ([], [{"code": "ANCHOR_SELECTION_CONTRADICTION"}])
    if not selected and selection not in {"all_matching", "top_ranked"}:
        return ([], [{"code": "UNSUPPORTED_COLLECTION_SELECTION"}])
    if action == "associate":
        if kinds == {"sec"} and request.get("endpoint_scope") == "registered_matching_records":
            q = SemanticQuery(
                action,
                "sec",
                selected[0]["canonical"],
                selection,
                "",
                ["cohort_statistics", "registered_endpoint_enumeration"],
            )
            plan = QuestionPlan(
                ["cohort_association"],
                [{"type": "sec", "value": a["canonical"]} for a in selected],
                "none",
                ["cohort_association"],
                False,
                "en",
                "semantic_query_compiled",
            )
            return (
                [
                    CompiledQuery(
                        q,
                        plan,
                        selection,
                        [
                            {
                                **a,
                                "value": a["canonical"],
                                "request_id": request_id,
                                "endpoint_binding_source": "enumerate_only_matching_formal_feature_and_cancer_rows",
                            }
                            for a in selected
                        ],
                        "ready",
                    )
                ],
                [],
            )
        if kinds != {"sec", "endpoint"} or sum((a["type"] == "endpoint" for a in selected)) != 1:
            return (
                [],
                [
                    {
                        "code": "OPERATION_ANCHOR_MISMATCH",
                        "action": action,
                        "anchor_types": sorted(kinds),
                    }
                ],
            )
        kind = "sec"
    elif action == "verify":
        if (
            not selected
            or not kinds <= {"previous_answer", "sec", "pcep", "term"}
            or (not packet["same_case_previous_evidence"])
        ):
            return ([], [{"code": "NO_PREVIOUS_EVIDENCE_OR_INCOMPATIBLE_REF"}])
        for a in selected:
            if a["type"] != "previous_answer" and a["binding_source"] not in {
                "unique_same_case_verified_evidence",
                "same_turn_unique_reference",
            }:
                return ([], [{"code": "UNVERIFIED_PREVIOUS_REFERENT", "ref": a["id"]}])
        kind = "previous_answer"
    elif kinds == {"method_concept"}:
        kind = "method_concept"
    elif kinds in ({"target", "term"}, {"target", "drug"}) and action in {"read", "explain"}:
        kind = "evidence_link"
    elif len(kinds) == 1:
        kind = next(iter(kinds))
    elif not selected:
        kind = collection
    else:
        return ([], [{"code": "MIXED_OBJECT_TYPES", "types": sorted(kinds)}])
    if kind == "target_drug" and action != "list":
        return ([], [{"code": "UNSUPPORTED_ACTION_OBJECT", "action": action, "type": kind}])
    if selected and kind == "axis":
        return ([], [{"code": "INTERFACE_GAP_AXIS", "refs": refs}])
    if kind == "previous_answer" and action != "verify":
        return ([], [{"code": "OPERATION_ANCHOR_MISMATCH", "action": action, "type": kind}])
    if kind == "evidence_link" or (
        kind in {"target", "drug"}
        and selected
        and (action in {"read", "explain"})
        and (request.get("evidence_kind") == "case_record")
    ):
        q = SemanticQuery(action, kind, " ".join((a["canonical"] for a in selected)), selection)
        bindings = [{**a, "value": a["canonical"], "request_id": request_id} for a in selected]
        return (
            [
                CompiledQuery(
                    q, selection=selection, binding_provenance=bindings, status="ready_link"
                )
            ],
            [],
        )
    inv = dict(packet["inventory"], _case_id=state.case_id, _report=report)
    subject = [a for a in selected if a["type"] != "endpoint"]
    endpoint = next((a["canonical"] for a in selected if a["type"] == "endpoint"), "")
    canonical = " ".join((a["canonical"] for a in selected))
    if kind == "previous_answer":
        canonical = "check sources for the previous answer"
    if not selected:
        canonical = "list highest ranked" if selection == "top_ranked" else "list"
    if action == "compare":
        canonical = "compare raw values " + canonical
    subkinds = ["target", "drug"] if kind == "target_drug" else [kind]
    compiled = []
    for subkind in subkinds:
        needs = ["spatial"] if request.get("evidence_kind") == "spatial_support" else []
        q = SemanticQuery(
            action,
            subkind,
            " ".join((a["canonical"] for a in subject)),
            "explicit" if selected else selection,
            endpoint,
            needs,
        )
        c = compile_semantic_query(q, inv, state, canonical)
        if c.plan and c.plan.return_regions:
            from vqa.spatial.spatial_queries import spatial_parameters

            c.plan.spatial_parameters = spatial_parameters(packet, report)
            if subkind in {"target", "drug"}:
                c.plan.spatial_parameters["chain_constraints"] = [
                    {"type": a["type"], "value": a["canonical"]}
                    for a in packet["anchors"]
                    if a["type"] in {"target", "drug"}
                    and a["canonical"] not in {b["canonical"] for b in subject}
                    and (not a.get("excluded"))
                ]
        c.binding_provenance = (
            [{**a, "value": a["canonical"], "request_id": request_id} for a in selected]
            if selected
            else [
                {
                    "binding_source": "explicit_collection_selector",
                    "type": subkind,
                    "selection": selection,
                    "request_id": request_id,
                }
            ]
        )
        compiled.append(c)
    return (compiled, [])


def request_evidence_coverage(compiled, result, report):
    coverage = validate_evidence_coverage(compiled, result)
    action = compiled.query.action
    kind = compiled.query.object
    state = result.get("reasoning_state", {})
    executed = state.get("intents") == compiled.plan.intents
    coverage["execution_status"] = "completed" if executed else "unverified_execution"
    if not executed:
        coverage["status"] = "missing"
        coverage.setdefault("missing", []).append("execution_receipt")
    if result.get("factual_validation", {}).get("valid") is False:
        coverage.update(status="missing")
        coverage.setdefault("missing", []).append("factual_validation")
    if action == "read" and "spatial_grounding" not in compiled.plan.intents:
        import math

        claims = result.get("claims", [])
        values = (
            [
                c["value"].get("score", c["value"].get("term_score"))
                for c in claims
                if c["source"] == "mechanism_context.formal_terms" and isinstance(c["value"], dict)
            ]
            if kind == "term"
            else []
        )
        if kind == "pcep":
            values = [
                c["value"]
                for c in claims
                if c["source"].startswith(
                    ("pcep_context.stable_pcep_z.", "pcep_context.pcep_scores.")
                )
            ]
        if kind == "sec":
            values = [c["value"].get("value") for c in claims if c["source"] == "sec_records"]
        if kind in {"term", "pcep", "sec"} and (
            not values
            or any((not isinstance(v, (int, float)) or not math.isfinite(v) for v in values))
        ):
            coverage["status"] = "missing"
            coverage.setdefault("missing", []).append("requested_finite_numeric_value")
    if kind in {"target", "drug", "sec"} and executed:
        rows = (
            state.get("evidence_rows")
            if kind in {"target", "drug"}
            else state.get("cohort_records")
            if action == "associate"
            else None
        )
        source_available = (
            isinstance(report.get("therapeutics"), dict)
            if kind in {"target", "drug"}
            else bool((report.get("cohort_association_source") or {}).get("path"))
        )
        if (
            rows == []
            and source_available
            and (result.get("factual_validation", {}).get("valid") is not False)
            and (kind in {"target", "drug"} or action == "associate")
        ):
            coverage.update(
                status="no_match",
                execution_status="completed_no_match",
                missing=[],
                returned_count=0,
                scope_fidelity="zero_matches_in_executed_case_query; global_completeness_unknown",
            )
    if "spatial_grounding" in compiled.plan.intents and executed:
        receipt = state.get("spatial_query_receipt") or {}
        coverage["spatial_query_receipt"] = receipt
        if (
            receipt.get("status") == "completed_no_match"
            and result.get("factual_validation", {}).get("valid") is not False
        ):
            coverage.update(
                status="no_match",
                execution_status="completed_no_match",
                missing=[],
                returned_count=0,
                scope_fidelity="verified_zero_matches_in_declared_spatial_source",
            )
        elif receipt.get("status") == "completed":
            coverage.update(
                returned_count=receipt["returned_count"],
                total_count=receipt["matched_count"],
                truncated=receipt["truncated"],
                scope_fidelity="bounded_spatial_examples; not a complete high-score selection",
            )
        else:
            coverage["status"] = "missing"
            coverage.setdefault("missing", []).append("verified_spatial_query_receipt")
    if coverage.get("status") == "no_match":
        coverage["global_completeness"] = "unknown"
    return coverage


def _explicit_obligations(question):
    compound = bool(re.search("(?:targets?).{0,20}(?:and).{0,15}(?:drugs?)", question, re.I))
    if re.search("without|\\bnot\\b", question, re.I):
        compound = False
    operations = {"target_evidence", "therapeutic_evidence"} if compound else set()
    if re.search("verify", question, re.I) and re.search("association", question, re.I):
        operations |= {"previous_answer_verification", "cohort_association"}
    if re.search("why", question, re.I) and re.search("patch|region", question, re.I):
        operations.add("spatial_grounding")
    return operations


def original_request_requirements(packet):
    table = {a["id"]: a for a in packet["anchors"] if not a.get("excluded")}
    requirements = []
    unsupported = set()
    previous = []
    for clause in re.split("[,;.!?]", packet["text"]):
        refs = re.findall("\\[([EH]\\d+):[a-z_]+\\]", clause)
        subjects = [
            table[k]
            for k in refs
            if k in table and table[k]["type"] in {"term", "region", "pcep", "sec"}
        ]
        if subjects:
            previous = subjects
        clean = re.sub(
            (
                "(?:do not query|without).{0,8}(?:spatial support|spatial "
                "evidence|location|patch(?:es)?|coordinates)"
            ),
            "",
            clause,
            flags=re.I,
        )
        spatial = bool(
            re.search(
                (
                    "(?:where|locat|list|find|show).{0,100}(?:patch)|(?:patch).{0,60}(?:export|"
                    "plot|show|where)"
                ),
                clean,
                re.I,
            )
        )
        numeric = bool(re.search("\\bscore\\b|numeric value", clause, re.I)) and (
            not bool(re.search("(?:do not|omit|without).{0,16}(?:score|raw value|numeric)", clause))
        )
        chosen = subjects or previous
        if spatial:
            requirements.extend(
                (
                    {
                        "anchor_id": a["id"],
                        "type": a["type"],
                        "entity": a["canonical"],
                        "domain": "spatial",
                    }
                    for a in chosen
                )
            )
        if numeric:
            requirements.extend(
                (
                    {
                        "anchor_id": a["id"],
                        "type": a["type"],
                        "entity": a["canonical"],
                        "domain": "numeric",
                    }
                    for a in chosen
                )
            )
    unique = {(r["type"], r["entity"], r["domain"]): r for r in requirements}
    for a in packet["anchors"]:
        if a.get("excluded"):
            continue
        if a["type"] == "pcep" and re.search("explain|mean", packet["text"], re.I):
            unique[a["type"], a["canonical"], "pcep_context"] = {
                "anchor_id": a["id"],
                "type": a["type"],
                "entity": a["canonical"],
                "domain": "pcep_context",
            }
        if a["type"] == "target" and re.search("member|support|pathway", packet["text"], re.I):
            unique[a["type"], a["canonical"], "mechanism_link"] = {
                "anchor_id": a["id"],
                "type": a["type"],
                "entity": a["canonical"],
                "domain": "mechanism_link",
            }
    if re.search("FDA", packet["text"], re.I):
        unsupported.add("official_drug_label_not_independently_verified")
    return {"requirements": list(unique.values()), "unsupported_parameters": sorted(unsupported)}


def validate_original_request_coverage(packet, claims, results, report):
    spec = original_request_requirements(packet)
    checks = []
    term_map = {
        str(r.get("term_name") or r.get("term_id")): {
            str(r.get("term_name")),
            str(r.get("term_id")),
        }
        for r in report.get("mechanism", {}).get("formal_terms", [])
    }

    def matching(value, identities):
        if isinstance(value, list):
            return any((matching(v, identities) for v in value))
        return isinstance(value, dict) and any(
            (
                str(value.get(k, "")) in identities
                for k in ["term", "term_id", "term_name", "feature", "chain_subject"]
            )
        )

    for req in spec["requirements"]:
        identities = term_map.get(req["entity"], {req["entity"]})
        if req["domain"] == "spatial":
            found = any(
                (
                    c.get("source") in {"region_grounding", "local_spatial_evidence"}
                    and matching(c.get("value"), identities)
                    for c in claims
                )
            )
            no_match = False
            for result in results:
                for part in result.get("components", []):
                    receipt = (part.get("coverage") or {}).get("spatial_query_receipt") or {}
                    no_match |= (
                        receipt.get("status") == "completed_no_match"
                        and str(receipt.get("entity")) in identities
                    )
            covered = found or no_match
            detail = (
                "spatial_records"
                if found
                else "verified_no_match"
                if no_match
                else "requested_spatial_evidence_not_returned"
            )
        elif req["domain"] == "pcep_context":
            state = any(
                (
                    c.get("source")
                    in (
                        "pcep_context.stable_pcep_z." + req["entity"],
                        "pcep_context.pcep_scores." + req["entity"],
                    )
                    for c in claims
                )
            )
            composition = any(
                (
                    c.get("source") == "pcep_identity"
                    and any(
                        (
                            r.get("formal_pcep_id") == req["entity"]
                            and r.get("role")
                            and r.get("source_path")
                            for r in c.get("value", [])
                            if isinstance(r, dict)
                        )
                    )
                    for c in claims
                )
            )
            covered = state and composition
            detail = (
                "pcep_state_and_registered_composition"
                if covered
                else "missing_PCEP_state_or_composition"
            )
        elif req["domain"] == "mechanism_link":
            terms = {
                a["canonical_id"]
                for a in packet["anchors"]
                if a["type"] == "term" and (not a.get("excluded"))
            }
            links = [
                c["value"]
                for c in claims
                if c.get("source") == "formal_mechanism_link"
                and c.get("value", {}).get("gene_symbol") == req["entity"]
            ]
            links.extend(
                (
                    r
                    for c in claims
                    if c.get("source") == "region_grounding" and isinstance(c.get("value"), dict)
                    for r in c["value"].get("chain_evidence", [])
                    if r.get("gene_symbol") == req["entity"]
                )
            )
            covered = bool(links) and (not terms or terms <= {r["term_id"] for r in links})
            detail = (
                "registered_case_term_membership_links"
                if covered
                else "missing_requested_target_pathway_edge"
            )
        else:
            import math

            found = False
            for c in claims:
                v = c.get("value")
                if (
                    req["type"] == "term"
                    and c.get("source") == "mechanism_context.formal_terms"
                    and matching(v, identities)
                ):
                    found |= isinstance(v.get("score"), (int, float)) and math.isfinite(v["score"])
                if (
                    req["type"] == "sec"
                    and c.get("source") == "sec_records"
                    and isinstance(v, dict)
                    and (v.get("feature") == req["entity"])
                ):
                    found |= isinstance(v.get("value"), (int, float)) and math.isfinite(v["value"])
                if req["type"] == "pcep" and c.get("source") in (
                    "pcep_context.stable_pcep_z." + req["entity"],
                    "pcep_context.pcep_scores." + req["entity"],
                ):
                    found |= isinstance(v, (int, float)) and math.isfinite(v)
            covered = found
            detail = "numeric_record" if found else "requested_numeric_record_not_returned"
        checks.append({**req, "covered": bool(covered), "detail": detail})
    from vqa.spatial.spatial_queries import spatial_parameters, validate_spatial_receipt

    parameters = spatial_parameters(packet, report)
    receipts = []
    for result in results:
        for part in result.get("components", []):
            receipt = (part.get("coverage") or {}).get("spatial_query_receipt")
            if receipt:
                preview = [
                    c["value"]
                    for c in part.get("result", {}).get("claims", [])
                    if c.get("source") == "region_grounding"
                ]
                receipts.append(validate_spatial_receipt(receipt, parameters, preview))
    spatial_needed = (
        any((r["domain"] == "spatial" for r in spec["requirements"]))
        or parameters["set_operation"] != "none"
    )
    constraints_complete = (
        bool(receipts) and all((r["complete"] for r in receipts)) if spatial_needed else True
    )
    return {
        **spec,
        "checks": checks,
        "spatial_constraints": receipts,
        "missing_parameters": parameters["errors"] if spatial_needed else [],
        "complete": all((c["covered"] for c in checks))
        and (not spec["unsupported_parameters"])
        and constraints_complete,
    }


def answer_semantic_query(
    bundle_path,
    question,
    memory,
    loaded_case,
    *,
    use_llm=True,
    selected_region_id=None,
    selected_patch_index=None,
    _repair_context=None,
):
    from jsonschema import Draft202012Validator

    from vqa.interactive_engine import answer_case_bundle
    from vqa.planning.question_planner import plan_semantic_request

    report = loaded_case[1]
    snapshot = copy.deepcopy(memory)
    packet = anchor_question(question, report, snapshot)
    public = {k: v for (k, v) in packet.items() if k != "inventory"}

    def rejected(errors, status="needs_clarification", raw=None):
        return {
            "case_id": snapshot.case_id,
            "question": question,
            "answerability": status,
            "answer_type": "semantic_anchoring_error",
            "answer": "Query not executed. clarify the entity or plan.",
            "anchoring": public,
            "raw_semantic": raw or {},
            "planning_errors": errors,
            "query_results": [],
            "claims": [],
            "citations": [],
            "routing": {
                "mode": "semantic_query",
                "source": "anchoring_or_planning_rejected",
                "no_silent_fallback": True,
            },
            "coverage": {"all_queries_complete": False, "requested_ids": [], "covered_ids": []},
        }

    if packet["errors"]:
        return rejected(packet["errors"])
    try:
        if use_llm is False:
            raise RuntimeError("Semantic parsing is disabled")
        raw = plan_semantic_request(packet["text"], _repair_context or {})
        parsed = json.loads(raw["raw_output"])
        Draft202012Validator(typed_request_schema(packet["anchors"])).validate(parsed)
    except Exception as exc:
        return rejected(
            [{"code": type(exc).__name__, "detail": str(exc)}],
            "planning_unavailable",
            locals().get("raw"),
        )
    requests = [dict(r, request_id=f"Q{i}") for (i, r) in enumerate(parsed["requests"])]
    results = []
    all_claims = []
    citations = []
    focal = []
    texts = []
    accepted_operations = set()
    bound_refs = set()
    for request in requests:
        rid = request["request_id"]
        (parameters, errors) = typed_request_parameters(
            {k: v for (k, v) in request.items() if k != "request_id"}, packet
        )
        compiled = []
        if not errors:
            (compiled, errors) = compile_anchored_request(parameters, packet, snapshot, report, rid)
        parts = []
        if errors:
            parts.append(
                {
                    "coverage": {
                        "status": "planning_inconsistent",
                        "execution_status": "not_executed",
                        "errors": errors,
                    }
                }
            )
        for c in compiled:
            try:
                if c.status == "ready_method":
                    result = method_definitions(c)
                    coverage = {
                        "status": result["status"],
                        "execution_status": "completed",
                        "scope_fidelity": "sourced_definition",
                    }
                elif c.status == "ready_link":
                    from vqa.evidence.links import answer_formal_links

                    result = answer_formal_links(report, c)
                    receipt = result["link_query_receipt"]
                    coverage = {
                        "status": "limited_scope"
                        if receipt["links"] and receipt["missing_edges"]
                        else "complete"
                        if receipt["links"]
                        else "no_match"
                        if receipt["status"] == "completed_no_match"
                        else "missing",
                        "execution_status": "completed",
                        "link_query_receipt": receipt,
                        "scope_fidelity": "exact_case_observation_and_membership_edges",
                    }
                elif c.status == "ready":
                    result = answer_case_bundle(
                        bundle_path,
                        question,
                        loaded_case=loaded_case,
                        conversation_state=copy.deepcopy(snapshot),
                        router_mode="semantic_query",
                        _compiled_plan=copy.deepcopy(c.plan),
                        _commit_state=False,
                        selected_region_id=selected_region_id if c.plan.return_regions else None,
                        selected_patch_index=selected_patch_index
                        if c.plan.return_regions
                        else None,
                    )
                    coverage = request_evidence_coverage(c, result, report)
                else:
                    result = {}
                    coverage = {
                        "status": c.status,
                        "execution_status": "not_executed",
                        "errors": c.errors,
                    }
            except Exception as exc:
                result = {}
                coverage = {
                    "status": "execution_failed",
                    "execution_status": "failed",
                    "errors": [{"code": type(exc).__name__, "detail": str(exc)}],
                }
            parts.append({"compiled_query": asdict(c), "coverage": coverage, "result": result})
        statuses = [p["coverage"]["status"] for p in parts]
        accepted = bool(statuses) and all(
            (s in {"complete", "limited_scope", "no_match"} for s in statuses)
        )
        complete = accepted and all((s in {"complete", "no_match"} for s in statuses))
        if accepted:
            bound_refs.update(parameters["refs"])
            for p in parts:
                c = p.get("compiled_query", {})
                result = p.get("result", {})
                plan = c.get("plan")
                if plan:
                    accepted_operations.update(plan["intents"])
                if c.get("status") == "ready_link":
                    accepted_operations.update(
                        ["target_evidence"]
                        + (
                            ["therapeutic_evidence"]
                            if any((x.get("type") == "drug" for x in c["binding_provenance"]))
                            else []
                        )
                    )
                all_claims.extend(result.get("claims", []))
                citations.extend(result.get("citations", []))
                focal.extend(result.get("focal_entities", []))
                focal.extend(
                    (
                        {"type": a["type"], "value": a["canonical"]}
                        for a in packet["anchors"]
                        if a["id"] in parameters["refs"]
                        and a["type"] in {"sec", "pcep", "term", "target", "drug"}
                    )
                )
                text = result.get("answer", "")
                if p["coverage"]["status"] == "no_match":
                    text = (
                        "Case evidence queried, no matching records. External resources may "
                        "contain additional associations."
                    )
                if p["coverage"]["status"] == "limited_scope":
                    text = "Limited list. full scope unknown.\n" + text
                receipt = p["coverage"].get("spatial_query_receipt") or {}
                if receipt.get("link_receipt", {}).get("links"):
                    constraints = (
                        c.get("plan", {}).get("spatial_parameters", {}).get("chain_constraints", [])
                    )
                    bound_refs.update(
                        (
                            a["id"]
                            for a in packet["anchors"]
                            if {"type": a["type"], "value": a["canonical"]} in constraints
                        )
                    )
                    text += (
                        "\nRegions were retrieved via pathway—gene membership and drug records. "
                        "This is indirect spatial support, protein and drug distributions were "
                        "not measured."
                    )
                if receipt.get("status") == "completed":
                    if receipt.get("complete_stored_record_query"):
                        text = (
                            f"Matching records : {receipt['matched_count']} records. Showing "
                            "at most 3 records.no implicit score/correlation threshold.\n"
                        ) + text
                    else:
                        text = (
                            f"Spatial records: returned {receipt['returned_count']} records, "
                            f"matched {receipt['matched_count']} records. example "
                            "regions only.\n"
                        ) + text
                artifact = receipt.get("artifact_manifest")
                if artifact:
                    text += "\nFiles: " + ". ".join((a["path"] for a in artifact["artifacts"]))
                texts.append(f"[{rid}] " + text)
        else:
            texts.append(
                f"[{rid}] Incomplete request: "
                + json.dumps([p["coverage"] for p in parts], ensure_ascii=False)
            )
        results.append(
            {
                "request_id": rid,
                "raw_request": request,
                "compiled_parameters": parameters,
                "components": parts,
                "coverage": {
                    "status": "complete"
                    if complete
                    else "limited_scope"
                    if accepted
                    else "not_covered",
                    "accepted": accepted,
                    "complete": complete,
                },
            }
        )
    bound_identities = {
        (a["type"], a["canonical"]) for a in packet["anchors"] if a["id"] in bound_refs
    }
    unbound = [
        a["id"]
        for a in packet["anchors"]
        if not a["excluded"] and (a["type"], a["canonical"]) not in bound_identities
    ]
    missing_operations = sorted(_explicit_obligations(question) - accepted_operations)
    requirement_coverage = validate_original_request_coverage(packet, all_claims, results, report)
    from vqa.spatial.spatial_queries import spatial_parameters, spatial_set_result

    spatial_spec = spatial_parameters(packet, report)
    sets = spatial_set_result(packet, spatial_spec, results)
    full = (
        all((r["coverage"]["complete"] for r in results))
        and (not unbound)
        and (not missing_operations)
        and requirement_coverage["complete"]
        and sets["complete"]
    )
    issues = [{"code": "UNBOUND_REF", "ref": key} for key in unbound]
    issues.extend(
        (
            {
                "code": "MISSING_REQUESTED_EVIDENCE",
                "ref": r["anchor_id"],
                "evidence_kind": r["domain"],
            }
            for r in requirement_coverage["checks"]
            if not r["covered"]
        )
    )
    if not sets["complete"]:
        issues.append({"code": "INCOMPLETE_SPATIAL_SET_OPERANDS"})
    issues.extend(
        ({"code": "MODEL_REQUESTS_CLARIFICATION"} for r in requests if r["action"] == "clarify")
    )
    source_problem = any(
        (
            p["coverage"].get("status") == "execution_failed"
            or p.get("result", {}).get("link_query_receipt", {}).get("missing_edges")
            or (p["coverage"].get("spatial_query_receipt") or {}).get("status")
            in {"source_unavailable", "insufficient_chain_evidence", "missing_parameter"}
            for r in results
            for p in r.get("components", [])
        )
    )
    if (
        not full
        and issues
        and (_repair_context is None)
        and (not source_problem)
        and (not requirement_coverage.get("missing_parameters"))
        and (not requirement_coverage["unsupported_parameters"])
    ):
        revised = answer_semantic_query(
            bundle_path,
            question,
            memory,
            loaded_case,
            use_llm=use_llm,
            selected_region_id=selected_region_id,
            selected_patch_index=selected_patch_index,
            _repair_context={
                "previous_plan": parsed,
                "validation_issues": issues,
                "max_reparses": 1,
            },
        )
        revised["planning_attempts"] = [
            {
                "attempt": 0,
                "raw_semantic": raw,
                "requests": requests,
                "validation_issues": issues,
                "query_results": results,
                "state_committed": False,
            },
            {
                "attempt": 1,
                "raw_semantic": revised.get("raw_semantic", {}),
                "requests": revised.get("requests", []),
            },
        ]
        revised.setdefault("routing", {})["explicit_reparse_count"] = 1
        return revised
    if sets.get("required"):
        if sets["complete"]:
            all_claims.append({"source": "spatial_set_result", "value": sets})
            texts.append(
                (
                    f"Shared patch identifiers {sets['operation']}: shared "
                    f"{sets['intersection_count']} patches, first only {sets['left_only_count']} "
                    f"patches, second only {sets['right_only_count']} patches.\nFiles: "
                )
                + ". ".join((a["path"] for a in sets["artifact_manifest"]["artifacts"]))
            )
        else:
            texts.append(
                "Incomplete spatial comparison: "
                + sets.get("error", "missing parameters or records")
            )
    any_accepted = any((r["coverage"]["accepted"] for r in results))
    if unbound:
        texts.append("Unresolved entities: " + ", ".join(unbound))
    if missing_operations:
        texts.append("Missing operations: " + ", ".join(missing_operations))
    missing_requirements = [c for c in requirement_coverage["checks"] if not c["covered"]]
    if missing_requirements:
        texts.append("Unanswered requests: " + json.dumps(missing_requirements, ensure_ascii=False))
    if requirement_coverage["unsupported_parameters"]:
        texts.append(
            "Unsupported parameters: " + ", ".join(requirement_coverage["unsupported_parameters"])
        )
    if requirement_coverage.get("missing_parameters"):
        texts.append(
            "Missing parameters: "
            + json.dumps(requirement_coverage["missing_parameters"], ensure_ascii=False)
        )
    answer = {
        "case_id": snapshot.case_id,
        "sample_id": report.get("sample_id"),
        "question": question,
        "answerability": "answerable"
        if full
        else "partially_answerable"
        if any_accepted
        else "needs_clarification",
        "answer_type": "semantic_query_anchored_evidence",
        "answer": "\n\n".join(texts),
        "anchoring": public,
        "raw_semantic": raw,
        "requests": requests,
        "query_results": results,
        "claims": all_claims,
        "citations": list(dict.fromkeys(citations)),
        "focal_entities": list({(e["type"], e["value"]): e for e in focal}.values()),
        "planner": {
            "planner": "semantic_query_anchored",
            "intents": sorted(accepted_operations),
            "entities": focal,
        },
        "routing": {
            "mode": "semantic_query",
            "source": "anchored_semantic_compiler",
            "no_silent_fallback": True,
            "validator_rewrote_action": False,
        },
        "coverage": {
            "all_queries_complete": full,
            "requested_ids": [r["request_id"] for r in requests],
            "covered_ids": [r["request_id"] for r in results if r["coverage"]["complete"]],
            "unbound_anchor_ids": unbound,
            "missing_operations": missing_operations,
        },
        "request_evidence_coverage": requirement_coverage,
        "spatial_set_result": sets,
        "spatial_artifacts": [
            p["coverage"]["spatial_query_receipt"]["artifact_manifest"]
            for r in results
            for p in r.get("components", [])
            if p.get("coverage", {}).get("spatial_query_receipt", {}).get("artifact_manifest")
        ]
        + ([sets["artifact_manifest"]] if sets.get("artifact_manifest") else []),
        "uncertainty": [],
    }
    if any_accepted:
        previous = copy.deepcopy(memory.last_evidence_record)
        memory.update(question, answer)
        memory.last_evidence_record["query_receipts"] = [
            p["coverage"]["spatial_query_receipt"]
            for r in results
            for p in r.get("components", [])
            if p.get("coverage", {}).get("spatial_query_receipt", {}).get("status")
            in {"completed", "completed_no_match"}
        ]
        if all((r["action"] == "verify" for r in requests)):
            memory.last_evidence_record = previous
    return answer
