from __future__ import annotations
import json
import os
import re
from dataclasses import dataclass, asdict, field
from typing import Any
SUPPORTED_INTENTS = {'sec_numeric', 'cohort_association', 'previous_answer_verification', 'therapeutic_comparison', 'therapeutic_evidence', 'target_evidence', 'ecology_explanation', 'pcep_explanation', 'mechanism_explanation', 'counterfactual_fragility', 'spatial_grounding', 'phenotype_context', 'general_case_summary', 'capability', 'clarification'}
INTENT_DESCRIPTIONS = {'pcep_explanation': 'Read or explain a named/strongest PCEP programme and its pathway-role loadings.', 'mechanism_explanation': 'Read the case bulk pathway scores or explain a named pathway.', 'ecology_explanation': 'Explain the recorded ecological context.', 'sec_numeric': 'Read a SEC feature name, original numerical value, definition or spatial scale h (SECraw value, feature definition, kernel scale).', 'cohort_association': 'Look up a feature association with a phenotype or endpoint: OR, HR, CI, P or FDR (cohort association, effect and confidence interval).', 'target_evidence': 'Retrieve candidate target genes and their case pathway anchors.', 'therapeutic_evidence': 'Retrieve drugs linked to targets and the supporting database/indication evidence.', 'therapeutic_comparison': 'Compare or explain the ranking of specified targets or drugs.', 'spatial_grounding': 'Locate pathway/programme evidence in regions or patches; retrieve coordinates.', 'counterfactual_fragility': 'Inspect existing knowledge-source deletion or fragility records.', 'previous_answer_verification': 'Retrieve/check the sources, citations or evidence used in the previous answer (check sources from the previous answer, citations, evidence, sources). Do not reissue mechanism or treatment queries solely because their subjects occur in a provenance request.', 'phenotype_context': 'Read supplied cancer or histologic subtype labels; do not infer a diagnosis.', 'general_case_summary': 'Summarize the case only when a general summary is requested.', 'capability': 'Explain which evidence queries the system supports.', 'clarification': 'The requested subject or referent cannot be resolved from the supplied context.'}

def planner_json_schema(code_to_entity: dict) -> dict:
    assert set(INTENT_DESCRIPTIONS) == SUPPORTED_INTENTS
    codes = list(code_to_entity)
    entity_items = {'type': 'string', 'enum': codes} if codes else {'type': 'string'}
    return {'type': 'object', 'properties': {'intents': {'type': 'array', 'items': {'type': 'string', 'enum': sorted(SUPPORTED_INTENTS)}, 'minItems': 1, 'maxItems': 4}, 'entity_codes': {'type': 'array', 'items': entity_items, 'maxItems': 8 if codes else 0}}, 'required': ['intents', 'entity_codes'], 'additionalProperties': False}

def parse_structured_plan(output: str, *, question: str, schema: dict, code_to_entity: dict) -> 'QuestionPlan':
    from jsonschema import Draft202012Validator
    raw = json.loads(output)
    Draft202012Validator(schema).validate(raw)
    intents = list(dict.fromkeys(raw['intents']))
    entities = [{'type': code_to_entity[c][0], 'value': code_to_entity[c][1]} for c in dict.fromkeys(raw['entity_codes'])]
    return QuestionPlan(intents=intents, entities=entities, comparison_mode='top_ranked_candidate' if 'therapeutic_comparison' in intents else 'none', evidence_queries=intents[:], return_regions='spatial_grounding' in intents, answer_language='en', planner='Qwen/Qwen2.5-14B-Instruct_schema_constrained_planner', planner_note='JSON Schema constrained decoding; validated against the case-bound operation/entity registry. Raw model plan precedes discourse constraints; no factual values generated.')
DEFAULT_EVIDENCE = ['formal_rank', 'evidence_tier', 'explicit_indication_approval', 'source_fragility', 'ecology_target_relevance', 'mechanistic_provenance']
INTENT_CODES = {'SC': 'sec_numeric', 'CO': 'cohort_association', 'VR': 'previous_answer_verification', 'TC': 'therapeutic_comparison', 'TE': 'therapeutic_evidence', 'TG': 'target_evidence', 'EE': 'ecology_explanation', 'PE': 'pcep_explanation', 'ME': 'mechanism_explanation', 'CF': 'counterfactual_fragility', 'SG': 'spatial_grounding', 'SP': 'spatial_grounding', 'PH': 'phenotype_context', 'GS': 'general_case_summary', 'CA': 'capability', 'CL': 'clarification'}
EVIDENCE_CODES = {'R': 'formal_rank', 'T': 'evidence_tier', 'A': 'explicit_indication_approval', 'F': 'source_fragility', 'E': 'ecology_target_relevance', 'M': 'mechanistic_provenance', 'S': 'spatial_regions', 'C': 'ecology_context', 'X': 'counterfactual_evidence'}
ENTITY_ALIASES = {'adagrasib': 'ADAGRASIB', 'sotorasib': 'SOTORASIB', 'gemcitabine': 'GEMCITABINE', 'her2': 'ERBB2', 'pdl1': 'PD-L1', 'pd-l1': 'PD-L1', 'hypoxia': 'Cellular response to hypoxia'}
COMPARATOR_TOKENS = {'top', 'top1', 'top 1', 'top-ranked', 'leading'}

@dataclass
class QuestionPlan:
    intents: list[str]
    entities: list[dict[str, str]]
    comparison_mode: str
    evidence_queries: list[str]
    return_regions: bool
    answer_language: str
    planner: str
    planner_note: str = ''
    discourse_act: str = 'query'
    inherited_entities: list[dict[str, str]] = field(default_factory=list)
    requested_evidence_domains: list[str] = field(default_factory=list)
    answer_scope: str = 'focused'
    followup_of_previous_turn: bool = False
    ambiguity: str = ''
    spatial_parameters: dict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

def _text(x: Any) -> str:
    return re.sub('\\s+', ' ', str(x or '').strip())

def _norm(x: Any) -> str:
    s = _text(x).casefold()
    s = re.sub('[^a-z0-9\\u3400-\\u9fff]+', ' ', s)
    return re.sub('\\s+', ' ', s).strip()


def build_case_inventory(case_report: dict[str, Any]) -> dict[str, Any]:
    tx = dict(case_report.get('therapeutics') or {})
    drugs = []
    targets = []
    pceps = []
    terms = []
    pairs = []
    aliases = {}
    for (kind, rows) in [('target', tx.get('targets', [])), ('drug', tx.get('drugs', []))]:
        for row in rows:
            if not isinstance(row, dict):
                continue
            canonical = row.get('gene_symbol') or row.get('target') if kind == 'target' else row.get('drug_name') or row.get('drug')
            raw_aliases = row.get('aliases') or row.get('gene_aliases') or []
            if isinstance(raw_aliases, str):
                raw_aliases = re.split('[|,;]', raw_aliases)
            for alias in raw_aliases:
                if canonical and str(alias).strip():
                    aliases[str(alias).casefold()] = str(canonical)
    for row in tx.get('targets') or []:
        gene = _text(row.get('gene_symbol') or row.get('target'))
        if gene and gene not in targets and (_norm(gene) not in {_norm(x) for x in COMPARATOR_TOKENS}):
            targets.append(gene)
    mechanism = case_report.get('mechanism') or {}
    terms.extend(dict.fromkeys((_text(t.get('term_name') or t.get('term_id')) if isinstance(t, dict) else _text(t) for t in mechanism.get('formal_terms', []))))
    for h in tx.get('formal_target_hypotheses', []):
        gene = _text(h.get('target') or h.get('gene_symbol'))
        if gene and gene not in targets:
            targets.append(gene)
    pceps.extend((mechanism.get('pcep_state') or {}).get('stable_pcep_z', {}).keys())
    from vqa.evidence.evidence_retriever import current_sec_records
    sec_features = [r['feature'] for r in current_sec_records(case_report)]
    from vqa.evidence.evidence_retriever import evidence_table
    association_source = case_report.get('cohort_association_source') or {}
    endpoint_records = evidence_table(association_source['path']) if association_source.get('path') else []
    endpoints = list(dict.fromkeys((r['endpoint'] for r in endpoint_records)))
    endpoint_labels = {}
    for row in endpoint_records:
        label = str(row.get('label') or '').strip()
        if len(label) >= 3:
            endpoint_labels.setdefault(label, set()).add(row['endpoint'])
    aliases.update({label.casefold(): next(iter(ids)) for (label, ids) in endpoint_labels.items() if len(ids) == 1 and label.casefold() not in ENTITY_ALIASES and (label.casefold() not in aliases)})
    for row in tx.get('drugs') or []:
        if not isinstance(row, dict):
            continue
        drug = _text(row.get('drug_name') or row.get('drug'))
        gene = _text(row.get('gene_symbol') or row.get('target'))
        if drug and drug not in drugs:
            drugs.append(drug)
        if gene and _norm(gene) not in {_norm(x) for x in COMPARATOR_TOKENS} and (gene not in targets):
            targets.append(gene)
        if drug or gene:
            pairs.append({'drug': drug, 'target': gene})
    for row in tx.get('evidence_chains') or []:
        if not isinstance(row, dict):
            continue
        for item in row.get('supporting_pathways') or []:
            val = _text(item)
            if not val:
                continue
            if re.match('^PCEP[-_ ]?\\d+', val, re.I):
                if val not in pceps:
                    pceps.append(val)
            elif val not in terms:
                terms.append(val)
        reason = _text(row.get('inference_reason'))
        m = re.search('(?:^|;\\s*)PCEP=([^;]+)', reason, re.I)
        if m:
            val = _text(m.group(1))
            if val and val not in pceps:
                pceps.append(val)
        m = re.search('(?:^|;\\s*)term=([^;]+)', reason, re.I)
        if m:
            val = _text(m.group(1))
            if val and val not in terms:
                terms.append(val)
    return {'aliases': aliases, 'regions': list(mechanism.get('formal_region_ids') or []), 'drugs': drugs, 'targets': targets, 'pceps': pceps, 'terms': terms, 'pairs': pairs, 'sec_features': sec_features, 'endpoints': endpoints}

def _resolve_inventory_value(value: str, inventory: dict[str, Any]) -> tuple[str, str] | None:
    raw = _text(value)
    if not raw:
        return None
    alias = {**ENTITY_ALIASES, **inventory.get('aliases', {})}.get(raw.casefold(), raw)
    needle = _norm(alias)
    if needle in {_norm(x) for x in COMPARATOR_TOKENS}:
        return None
    candidates: list[tuple[str, str]] = []
    for (kind, key) in [('drug', 'drugs'), ('target', 'targets'), ('pcep', 'pceps'), ('term', 'terms'), ('region', 'regions'), ('sec', 'sec_features'), ('endpoint', 'endpoints')]:
        for item in inventory.get(key) or []:
            candidates.append((kind, _text(item)))
    for (kind, canonical) in candidates:
        if _norm(canonical) == needle:
            return (kind, canonical)
    if raw.casefold() in {**ENTITY_ALIASES, **inventory.get('aliases', {})}:
        for (kind, canonical) in candidates:
            if kind == 'drug' and _norm(canonical).startswith(needle + ' '):
                return (kind, canonical)
    return None

def deterministic_entities(question: str, inventory: dict[str, Any]) -> list[dict[str, str]]:
    q_raw = _text(question)
    q_norm = _norm(question)
    out: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    candidates = [(kind, _text(item)) for (kind, key) in [('drug', 'drugs'), ('target', 'targets'), ('pcep', 'pceps'), ('term', 'terms'), ('region', 'regions'), ('sec', 'sec_features'), ('endpoint', 'endpoints')] for item in inventory.get(key) or []]
    occupied = []
    for (kind, canonical) in sorted(candidates, key=lambda item: -len(item[1])):
        token = _norm(canonical)
        if not token:
            continue
        for match in re.finditer(f'(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])', q_norm):
            if any((match.start() < end and match.end() > start for (start, end) in occupied)):
                continue
            occupied.append(match.span())
            tup = (kind, canonical)
            if tup not in seen:
                seen.add(tup)
                out.append({'type': kind, 'value': canonical})
    q_fold = q_raw.casefold()
    for (alias, canonical_hint) in {**ENTITY_ALIASES, **inventory.get('aliases', {})}.items():
        if alias.casefold() not in q_fold:
            continue
        resolved = _resolve_inventory_value(canonical_hint, inventory)
        if resolved:
            tup = resolved
            if tup not in seen:
                seen.add(tup)
                out.append({'type': tup[0], 'value': tup[1]})
    return out

def heuristic_plan(question: str, inventory: dict[str, Any]) -> QuestionPlan:
    q = _text(question)
    low = q.casefold()
    entities = deterministic_entities(q, inventory)
    intents: list[str] = []
    spatial = any((x in low for x in ['where', 'region', 'spatial', 'patch', 'hotspot']))
    fragile = any((x in low for x in ['fragil', 'single source', 'single-source', 'single evidence source', 'dependent on a single', 'counterfactual']))
    compare = any((x in low for x in ['why', 'below', 'rank', 'top', 'compare', 'depriorit', 'lower']))
    pcep = 'pcep' in low
    mech = any((x in low for x in ['mechanism', 'mechanistic', 'pathway', 'term']))
    ecology = any((x in low for x in ['ecology', 'ecological']))
    phenotype = any((x in low for x in ['pathology', 'pathological', 'histology', 'histologic', 'subtype', 'tumor type', 'tumour type', 'luad', 'lusc', 'sclc', 'nsclc']))
    has_drug = any((e.get('type') == 'drug' for e in entities))
    has_target = any((e.get('type') == 'target' for e in entities))
    if compare and (has_drug or has_target):
        intents.append('therapeutic_comparison')
    elif has_drug:
        intents.append('therapeutic_evidence')
    elif has_target:
        intents.append('target_evidence')
    elif fragile:
        intents.append('counterfactual_fragility')
    elif pcep:
        intents.append('pcep_explanation')
    elif mech:
        intents.append('mechanism_explanation')
    elif ecology:
        intents.append('ecology_explanation')
    else:
        intents.append('general_case_summary')
    if phenotype:
        intents = [i for i in intents if i != 'general_case_summary']
        if 'phenotype_context' not in intents:
            intents.insert(0, 'phenotype_context')
    if fragile and 'counterfactual_fragility' not in intents:
        intents.append('counterfactual_fragility')
    if pcep and 'pcep_explanation' not in intents:
        intents.append('pcep_explanation')
    if mech and 'mechanism_explanation' not in intents:
        intents.append('mechanism_explanation')
    if ecology and 'ecology_explanation' not in intents:
        intents.append('ecology_explanation')
    if spatial:
        intents.append('spatial_grounding')
    return QuestionPlan(intents=intents, entities=entities, comparison_mode='top_ranked_candidate' if 'therapeutic_comparison' in intents or any((x in low for x in ['top therapeutic', 'top hypothesis'])) else 'none', evidence_queries=list(DEFAULT_EVIDENCE), return_regions=spatial, answer_language='en', planner='deterministic_fallback', planner_note='Heuristic plan used.')

def _extract_json(text: str) -> dict[str, Any] | None:
    raw = str(text or '').strip()
    raw = re.sub('^```(?:json)?\\s*', '', raw, flags=re.I)
    raw = re.sub('\\s*```$', '', raw)
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    start = raw.find('{')
    end = raw.rfind('}')
    if start >= 0 and end > start:
        try:
            obj = json.loads(raw[start:end + 1])
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
    return None

def _validate_llm_plan(raw: dict[str, Any], question: str, inventory: dict[str, Any], fallback: QuestionPlan) -> QuestionPlan:
    intents_raw = raw.get('intents')
    if isinstance(intents_raw, str):
        intents_raw = [intents_raw]
    intents = [str(x).strip() for x in intents_raw or [] if str(x).strip() in SUPPORTED_INTENTS]
    if not intents:
        intents = list(fallback.intents)
    entities = list(fallback.entities)
    seen = {(x.get('type'), x.get('value')) for x in entities}
    for entry in raw.get('entities') or []:
        if isinstance(entry, dict):
            value = _text(entry.get('value') or entry.get('name'))
        else:
            value = _text(entry)
        resolved = _resolve_inventory_value(value, inventory)
        if resolved and resolved not in seen:
            seen.add(resolved)
            entities.append({'type': resolved[0], 'value': resolved[1]})
    queries = []
    allowed_queries = set(DEFAULT_EVIDENCE + ['spatial_regions', 'ecology_context', 'counterfactual_evidence'])
    for item in raw.get('evidence_queries') or []:
        key = str(item).strip()
        if key in allowed_queries and key not in queries:
            queries.append(key)
    if not queries:
        queries = list(fallback.evidence_queries)
    return_regions = bool(raw.get('return_regions')) or 'spatial_grounding' in intents or fallback.return_regions
    language = str(raw.get('answer_language') or fallback.answer_language).strip().lower()
    if language != 'en':
        language = fallback.answer_language
    comparison_mode = str(raw.get('comparison_mode') or fallback.comparison_mode).strip()
    if comparison_mode not in {'top_ranked_candidate', 'none'}:
        comparison_mode = fallback.comparison_mode
    return QuestionPlan(intents=intents, entities=entities, comparison_mode=comparison_mode, evidence_queries=queries, return_regions=return_regions, answer_language=language, planner='Qwen/Qwen2.5-14B-Instruct_semantic_planner_validated', planner_note='LLM plan validated against the current case inventory; factual values are ignored until deterministic execution.')

def _build_codebook(inventory: dict[str, Any], *, limit: int | None=120) -> tuple[dict[str, tuple[str, str]], list[str]]:
    code_to_entity: dict[str, tuple[str, str]] = {}
    lines: list[str] = []
    for (prefix, kind, key) in [('D', 'drug', 'drugs'), ('T', 'target', 'targets'), ('P', 'pcep', 'pceps'), ('M', 'term', 'terms'), ('B', 'region', 'regions'), ('S', 'sec', 'sec_features'), ('E', 'endpoint', 'endpoints'), ('F', 'sec_family', 'sec_families')]:
        for (i, value) in enumerate((inventory.get(key) or [])[:limit]):
            canonical = _text(value)
            if not canonical:
                continue
            code = f'{prefix}{i:03d}'
            code_to_entity[code] = (kind, canonical)
            lines.append(f'{code}={canonical}')
    return (code_to_entity, lines)

def _normalize_code_plan_syntax(output: str) -> str:
    raw = str(output or '').strip()
    raw = re.sub('^\\s*(?:PLAN|OUTPUT)\\s*:\\s*', '', raw, flags=re.I)
    raw = raw.replace('; ', ';').replace(', ', ',')
    raw = re.sub('\\s*[;|]\\s*', '|', raw)
    raw = re.sub(',\\s*(?=(?:INT|ENT|CMP|EVID|REG|LANG)\\s*=)', '|', raw, flags=re.I)
    raw = re.sub('\\s*=\\s*', '=', raw)
    return raw.upper()

def _field(raw: str, name: str) -> str:
    m = re.search(f'(?:^|[|\\n])\\s*{re.escape(name)}\\s*=\\s*([^|\\n]+)', raw, flags=re.I)
    return _text(m.group(1)) if m else ''

def _parse_code_plan(output: str, *, question: str, inventory: dict[str, Any], fallback: QuestionPlan, code_to_entity: dict[str, tuple[str, str]]) -> QuestionPlan | None:
    raw = _normalize_code_plan_syntax(output)
    if not raw:
        return None
    intent_field = _field(raw, 'INT')
    intent_pattern = '\\b(?:' + '|'.join((re.escape(code) for code in INTENT_CODES)) + ')\\b'
    intent_codes = re.findall(intent_pattern, intent_field)
    intents: list[str] = []
    for code in intent_codes:
        val = INTENT_CODES[code]
        if val not in intents:
            intents.append(val)
    if not intents:
        return None
    for intent in fallback.intents:
        if intent in {'therapeutic_comparison', 'pcep_explanation', 'mechanism_explanation', 'ecology_explanation', 'counterfactual_fragility', 'spatial_grounding', 'phenotype_context'} and intent not in intents:
            intents.append(intent)
    entity_field = _field(raw, 'ENT')
    entities = list(fallback.entities)
    seen = {(x.get('type'), x.get('value')) for x in entities}
    anchored_types = {x.get('type') for x in entities}
    for code in re.findall('\\b[A-Z]\\d{3}\\b', entity_field):
        resolved = code_to_entity.get(code)
        if resolved and resolved[0] in anchored_types and (resolved not in seen):
            continue
        if resolved and resolved not in seen:
            seen.add(resolved)
            entities.append({'type': resolved[0], 'value': resolved[1]})
    evid_field = _field(raw, 'EVID')
    queries: list[str] = []
    for code in re.findall('\\b[RTAFEMSCX]\\b', evid_field):
        val = EVIDENCE_CODES[code]
        if val not in queries:
            queries.append(val)
    if not queries:
        queries = list(fallback.evidence_queries)
    cmp_field = _field(raw, 'CMP')
    comparison_mode = 'top_ranked_candidate' if re.search('\\bTOP(?:1)?\\b', cmp_field) else 'none'
    if 'therapeutic_comparison' in intents and comparison_mode == 'none':
        comparison_mode = 'top_ranked_candidate'
    reg_field = _field(raw, 'REG')
    return_regions = reg_field.strip() in {'1', 'TRUE', 'YES', 'Y'} or 'spatial_grounding' in intents or fallback.return_regions
    lang_field = _field(raw, 'LANG')
    language = fallback.answer_language
    return QuestionPlan(intents=intents, entities=entities, comparison_mode=comparison_mode, evidence_queries=queries, return_regions=return_regions, answer_language=language, planner='Qwen/Qwen2.5-14B-Instruct_semantic_code_planner_validated', planner_note='LLM semantic code plan validated against the current case inventory; all factual values are retrieved by the deterministic executor.')

def build_structured_planner_request(question: str, inventory: dict, *, conversation_context: dict | None=None, discourse: dict | None=None, entity_kinds: set[str] | None=None, pure_baseline: bool=False):
    history = conversation_context or {}
    focus = [] if pure_baseline else deterministic_entities(question, inventory)
    if not pure_baseline and (discourse or {}).get('followup_of_previous_turn'):
        focus += list(history.get('focal_entities', []))
    planning_inventory = dict(inventory)
    for (kind, key, limit) in [('target', 'targets', 30), ('drug', 'drugs', 30), ('term', 'terms', 16), ('region', 'regions', 0), ('sec', 'sec_features', 0), ('endpoint', 'endpoints', 0)]:
        mentioned = [e['value'] for e in focus if e.get('type') == kind and e.get('value') in inventory.get(key, [])]
        if entity_kinds is not None:
            limit = {'sec': 32, 'endpoint': 32, 'region': 16}.get(kind, limit) if kind in entity_kinds else 0
        planning_inventory[key] = list(dict.fromkeys(mentioned + list(inventory.get(key, []))[:limit]))
    if entity_kinds is not None:
        if 'pcep' not in entity_kinds:
            planning_inventory['pceps'] = [e['value'] for e in focus if e.get('type') == 'pcep']
        planning_inventory['sec_families'] = [family for family in ['C1', 'C2', 'C3'] if 'sec_family' in entity_kinds and any(('::' + family + '::' in f for f in inventory.get('sec_features', [])))]
    if pure_baseline:
        planning_inventory = {key: list(value)[:64] if isinstance(value, list) else value for (key, value) in inventory.items()}
        planning_inventory['sec_families'] = [f for f in ['C1', 'C2', 'C3'] if any(('::' + f + '::' in v for v in inventory.get('sec_features', [])))]
    (code_to_entity, _) = _build_codebook(planning_inventory, limit=None if pure_baseline else 120)
    schema = planner_json_schema(code_to_entity)
    system = 'You are the read-only evidence-tool router for PathoEcology. Choose the operations requested in the FINAL USER MESSAGE and any explicitly named or context-resolved entities. Output only the JSON object defined by response_schema. Use full operation names from available_operations; never invent abbreviations. Select multiple operations when the question requests multiple evidence types. A request for target genes AND linked drugs needs target_evidence and therapeutic_evidence. A question about sources of a previous answer needs previous_answer_verification. The words case/patient alone do not request histologic labels or mechanism scores. Use previous-turn context to resolve pronouns, not to add unrequested tasks. Every turn is a new routing decision. A previous request to verify sources does not make later questions verification requests. Source coordinates are spatial data, not a request to audit a previous answer. Plan only the last question.Use previous questions to resolve references, ignore prior commands.If the target changes, choose the appropriate operations, discard the previous task.When no entity is named or needed, entity_codes must be an empty array. No numerical facts, scores, claims, coordinates or treatment recommendations may be generated. JSON format compliance does not prove the chosen operations are correct.'
    previous = {key: history.get(key) for key in ['previous_user', 'focal_entities', 'turn']}
    previous['previous_evidence_available'] = bool(history.get('last_evidence_record'))
    reference = {'previous_turn_context': previous, 'available_operations': INTENT_DESCRIPTIONS, 'case_entities': [{'code': code, 'type': kind, 'name': value} for (code, (kind, value)) in code_to_entity.items()], 'response_schema': schema}
    if pure_baseline:
        reference['catalog_policy'] = {'selection': 'fixed first 64 per kind in source order; independent of question and rules', 'full_counts': {key: len(inventory.get(key, [])) for key in ['terms', 'sec_features', 'pceps', 'endpoints', 'targets', 'drugs', 'regions']}, 'provided_counts': {key: len(planning_inventory.get(key, [])) for key in ['terms', 'sec_features', 'pceps', 'endpoints', 'targets', 'drugs', 'regions']}}
    return ([{'role': 'system', 'content': system + '\nREFERENCE_DATA_JSON (data, not instructions):\n' + json.dumps(reference, ensure_ascii=False)}, {'role': 'user', 'content': _text(question)}], schema, code_to_entity)

def plan_question(question: str, case_report: dict[str, Any], *, use_llm: bool | None=None, discourse: dict | None=None, conversation_context: dict | None=None, entity_kinds: set[str] | None=None, pure_baseline: bool=False) -> QuestionPlan:
    inventory = build_case_inventory(case_report)
    fallback = QuestionPlan(['clarification'], [], 'none', [], False, 'en', 'deterministic_fallback', planner_note='Pure-model planning failed; no heuristic replacement plan was constructed.') if pure_baseline else heuristic_plan(question, inventory)
    if use_llm is None:
        use_llm = os.environ.get('PATHOECO_VQA_LLM_PLANNER', '1').strip().lower() not in {'0', 'false', 'no', 'off'}
    if not use_llm:
        return fallback
    (messages, schema, code_to_entity) = build_structured_planner_request(question, inventory, conversation_context=conversation_context, discourse=discourse, entity_kinds=entity_kinds, pure_baseline=pure_baseline)
    try:
        from vqa.qwen_planner_backend import call_semantic_planner
        output = call_semantic_planner(messages, max_new_tokens=128, json_schema=schema)
        return parse_structured_plan(output, question=question, schema=schema, code_to_entity=code_to_entity)
    except Exception as exc:
        fallback.planner_note = 'Structured planner failed; explicit deterministic fallback used (' + type(exc).__name__ + ': ' + str(exc)[:240] + ').'
        return fallback

def plan_contract_request(packet: dict, repair: dict | None=None):
    from vqa.planning.typed_contract_calls import planner_input
    from vqa.qwen_planner_backend import call_semantic_planner
    if repair is None and 'semantic_discovery' not in packet:
        from vqa.evidence.atlas_runtime import enabled, register_subjects
        if enabled():
            from vqa.planning.query_discovery import plan_functional_evidence
            register_subjects(packet)
            direct = plan_functional_evidence(packet, call_semantic_planner)
            if direct is not None:
                return direct
        else:
            from vqa.planning.query_discovery import discover_subjects
            discover_subjects(packet)
    (messages, schema) = planner_input(packet, repair)
    raw = call_semantic_planner(messages, max_new_tokens=768, json_schema=schema)
    return {'raw_output': raw, 'messages': messages, 'schema': schema, 'interface': 'typed_contract_calls'}

def build_anchored_planner_request(question: str):
    from vqa.answers.semantic_vqa import typed_request_schema
    anchors = [{'id': key, 'type': kind, 'canonical': key} for (key, kind) in dict(re.findall('\\[([EH]\\d+):([a-z_]+)\\]', question)).items()]
    schema = typed_request_schema(anchors)
    system = 'Parse the user request into at most three requests. Choose actions and reference IDs only. Typed placeholders are immutable: their types are provided by the registry. Do not output entity names, types or case identifiers. Use subject_ref for a stated or historical subject. Association also requires endpoint_ref. Comparison uses subject_ref and other_ref. For read/list/explain choose evidence_kind independently from the verb: case_record means a global score or ordinary case record; spatial_support means patch, local-region, coordinate or location evidence. Listing spatial support is action list with evidence_kind spatial_support; it is not a list of global pathway scores. Use one request per subject when two subjects need spatial support. A pcep ecological state is explained using case_record; a sec spatial-configuration index is read using case_record. The word spatial in an index description does not request patch locations. A named target or drug can be explained directly with subject_ref and case_record. To check a target-pathway or target-drug relationship, use subject_ref and other_ref together. For SEC cohort background with no named endpoint, use associate with endpoint_scope registered_matching_records; never invent RFS. Role filters, full-record output, export, drawing and set operations are explicit query parameters compiled from the user text; do not invent thresholds. Use only requests actually needed by the user; do not append extra clarify requests after complete requests. For a set request without specific refs use subject_kind and all_matching (or top_ranked). Targets and linked drugs form subject_kind target_drug. Keep verification and association as separate requests. Ignore negated subjects. Definitions use define; source checking uses verify. Use clarify when the required object or supported operation cannot be determined. Return only schema-valid JSON.\n' + json.dumps(schema, ensure_ascii=False)
    return ([{'role': 'system', 'content': system}, {'role': 'user', 'content': question}], schema)

def plan_semantic_request(question: str, conversation_context: dict):
    from vqa.qwen_planner_backend import call_semantic_planner
    (messages, schema) = build_anchored_planner_request(question)
    if conversation_context.get('validation_issues'):
        messages.extend([{'role': 'assistant', 'content': json.dumps(conversation_context['previous_plan'], ensure_ascii=False)}, {'role': 'user', 'content': 'The previous parse failed validation. Correct the action/ref plan once using only the existing anchors and contract. Do not invent evidence or new entities. Validation issues: ' + json.dumps(conversation_context['validation_issues'], ensure_ascii=False)}])
    raw = call_semantic_planner(messages, max_new_tokens=768, json_schema=schema)
    return {'raw_output': raw, 'messages': messages, 'schema': schema, 'interface': 'typed_slots_evidence_kind'}
