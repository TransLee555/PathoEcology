from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from vqa.planning.question_planner import build_case_inventory, deterministic_entities

CAPABILITIES = (
    "Ask about pathway activity, tissue patterns, ecological programs, targets, drug associations "
    "and their sources. Individual diagnosis and treatment decisions are outside the scope of "
    "this workbench."
)


@dataclass
class ConversationState:
    case_id: str = ""
    case_key: str = ""
    previous_user: str = ""
    previous_intents: list[str] = field(default_factory=list)
    previous_entities: list[dict] = field(default_factory=list)
    focal_entities: list[dict] = field(default_factory=list)
    previous_domains: list[str] = field(default_factory=list)
    unresolved_topic: str = ""
    last_answer_type: str = ""
    last_availability: str = ""
    regions: list[dict] = field(default_factory=list)
    turn: int = 0
    offset: int = 0
    last_evidence_record: dict = field(default_factory=dict)

    def bind(self, case_id, case_key=""):
        if self.case_id != case_id or self.case_key != case_key:
            self.__dict__.update(ConversationState(case_id=case_id, case_key=case_key).__dict__)

    def to_dict(self):
        return asdict(self)

    def update(self, question, result):
        plan = result.get("planner", {})
        self.previous_user = question[:2000]
        self.previous_intents = list(plan.get("intents", []))[:8]
        self.previous_entities = list(plan.get("entities", []))[:8]
        self.previous_domains = list(plan.get("requested_evidence_domains", []))[:8]
        self.last_answer_type = result.get("answer_type", "")
        self.last_availability = result.get("answerability", "")
        self.unresolved_topic = plan.get("ambiguity", "")
        new_focus = list(result.get("focal_entities", self.previous_entities))[:8]
        if "previous_answer_verification" not in self.previous_intents or new_focus:
            self.focal_entities = new_focus
        self.regions = [
            {k: r.get(k) for k in ("region_id", "term", "role")}
            for r in result.get("region_grounding", [])[:8]
        ]
        factual_claims = [
            c for c in result.get("claims", []) if c.get("source") != "previous_answer_evidence"
        ]
        self.last_evidence_record = {
            "case_id": self.case_id,
            "case_key": self.case_key,
            "claims": factual_claims,
            "citations": list(result.get("citations", [])),
            "answer_type": result.get("answer_type"),
            "answerability": result.get("answerability"),
            "guardrail": result.get("guardrail"),
            "turn": self.turn + 1,
        }
        self.turn += 1


def has(q, pattern):
    return bool(re.search(pattern, q, re.I))


class DiscourseResolver:
    def resolve(self, question, report, state):
        q = question.strip()
        inv = build_case_inventory(report)
        explicit = deterministic_entities(q, inv)
        meta = has(q, "^/help$|what can you|capabilit")
        phenotype = has(q, "histolog|patholog|subtype|\\b(?:luad|lusc|sclc|nsclc)\\b")
        activity = has(q, "mechanis|pathway|activit")
        pcep = has(q, "pcep|ecolog") or any((e["type"] == "pcep" for e in explicit))
        spatial = any((e["type"] == "region" for e in explicit)) or has(
            q, "where|region|spatial|patch|hotspot"
        )
        rank = has(q, "rank|compar|below|top")
        why = has(q, "why")
        lack = has(q, "no evidence|lack.*evidence")
        relation = has(q, "relat|connect")
        more = has(q, "more|else")
        refer = has(q, "\\bit\\b|\\bthose\\b|\\bwhy\\b")
        drug = has(q, "drug")
        target = has(q, "target")
        inherited = []
        follow = bool(state.turn and (refer or relation) and (not meta))
        if (
            follow
            and (not more)
            and (relation or not (explicit or phenotype or activity or pcep or drug or target))
        ):
            inherited = [e for e in state.focal_entities if e not in explicit]
        entities = (explicit + inherited)[:8]
        sec_query = has(q, "(?<![a-z0-9])SEC(?![a-z0-9])") or any(
            (e["type"] == "sec" for e in entities)
        )
        if sec_query and (not has(q, "where|region|locat|coordinate|patch|hotspot")):
            spatial = False
        cohort_query = (
            has(q, "(?<![a-z0-9])(?:RFS|OS|HR)(?![a-z0-9])|cohort|hazard ratio|odds ratio")
            or bool(re.search("(?<![a-zA-Z0-9])OR(?![a-zA-Z0-9])", q))
            or any((e["type"] == "endpoint" for e in entities))
        )
        verification = has(q, "(?:previous|last answer).{0,40}(?:source|evidence)")
        if sec_query or cohort_query:
            if not any((e["type"] == "sec" for e in entities)) and follow:
                entities += [e for e in state.focal_entities if e["type"] == "sec"]
        if spatial and state.regions and has(q, "these regions|those regions|these locations"):
            entities = [
                {"type": "term", "value": r["term"]} for r in state.regions if r.get("term")
            ][:1]
        kinds = {e["type"] for e in entities}
        intents = []
        if meta:
            intents = ["capability"]
            entities = []
        else:
            if phenotype or (follow and lack and ("phenotype_context" in state.previous_intents)):
                intents.append("phenotype_context")
            if activity and (not spatial):
                intents.append("mechanism_explanation")
                if lack or has(q, "absence|no.*activity"):
                    intents.append("pcep_explanation")
            if pcep or ("pcep" in kinds and (not spatial)):
                intents.append("pcep_explanation")
            if "target" in kinds or "drug" in kinds:
                intents.append(
                    "therapeutic_comparison"
                    if rank
                    else "therapeutic_evidence"
                    if "drug" in kinds
                    else "target_evidence"
                )
            elif target:
                intents.append("target_evidence")
                if drug:
                    intents.append("therapeutic_evidence")
            elif drug:
                intents.append("therapeutic_evidence")
            if drug and "target_evidence" in intents and ("therapeutic_evidence" not in intents):
                intents.append("therapeutic_evidence")
            if spatial:
                intents.append("spatial_grounding")
            elif "term" in kinds:
                intents.append("mechanism_explanation")
            if has(q, "fragil|counterfactual|single.source"):
                intents.append("counterfactual_fragility")
            if not intents and follow:
                intents = list(state.previous_intents)
            if not intents:
                intents = (
                    ["general_case_summary"] if has(q, "case|summar|slide") else ["clarification"]
                )
        if not meta and verification:
            (intents, entities) = (["previous_answer_verification"], [])
        elif not meta and cohort_query:
            intents = ["cohort_association"]
            entities = [e for e in entities if e["type"] in {"sec", "pcep", "endpoint"}]
            endpoint = re.search("(?<![a-z0-9])(RFS|OS)(?![a-z0-9])", q, re.I)
            if endpoint:
                entities.append({"type": "endpoint", "value": endpoint.group(1).upper()})
        elif not meta and sec_query and (not spatial):
            intents = ["sec_numeric"]
            entities = [e for e in entities if e["type"] in {"sec", "pcep"}]
            family = re.search("(?<![a-z0-9])(C[123])(?![a-z0-9])", q, re.I)
            if family:
                entities.append({"type": "sec_family", "value": family.group(1).upper()})
        if spatial:
            for pattern, role_name in [
                ("\\bTIL\\b", "til_rich"),
                ("\\bstroma\\b", "stroma"),
                ("\\btumou?r\\b", "tumor"),
            ]:
                if has(q, pattern):
                    entities.append({"type": "role", "value": role_name})
        if activity and (not relation) and (not explicit) and (not spatial):
            entities = []
        scope = (
            "more"
            if more
            else "strongest"
            if has(q, "strongest|dominant|highest|top(?: ranked)?")
            else "focused"
        )
        state.offset = state.offset + 3 if more else 0
        return {
            "intents": list(dict.fromkeys(intents)),
            "entities": entities,
            "inherited_entities": inherited,
            "followup_of_previous_turn": follow,
            "discourse_act": "capability"
            if meta
            else "relationship"
            if relation
            else "clarify_absence"
            if lack or (why and "phenotype_context" in intents)
            else "explain"
            if why
            else "query",
            "answer_scope": scope,
            "ambiguity": "Specify a mechanism, PCEP, target or region."
            if "clarification" in intents
            else "",
            "offset": state.offset,
            "rank_requested": rank,
            "target_list_requested": target and (not entities),
            "drug_list_requested": drug and (not entities),
        }


class PlanValidator:
    def validate(self, proposed, report, state, question, required_operations=()):
        from vqa.planning.hybrid_router import validate_typed

        return validate_typed(proposed, report, state, question, required_operations)

    def normalize(self, proposed, discourse, report):
        intents = discourse["intents"][:]
        entities = discourse["entities"][:]
        if intents == ["clarification"]:
            kinds = {e["type"] for e in entities}
            allowed = {
                "mechanism_explanation",
                "pcep_explanation",
                "ecology_explanation",
                "general_case_summary",
                "capability",
            }
            if kinds & {"target", "drug"}:
                allowed |= {"target_evidence", "therapeutic_evidence"}
            intents = [i for i in proposed.intents if i in allowed] or intents
        proposed.intents = list(dict.fromkeys(intents))
        proposed.entities = entities
        proposed.return_regions = "spatial_grounding" in intents
        proposed.comparison_mode = (
            "top_ranked_candidate" if "therapeutic_comparison" in intents else "none"
        )
        for key in (
            "inherited_entities",
            "followup_of_previous_turn",
            "discourse_act",
            "answer_scope",
            "ambiguity",
        ):
            setattr(proposed, key, discourse[key])
        proposed.requested_evidence_domains = proposed.intents[:]
        proposed.evidence_queries = proposed.intents[:]
        return proposed
