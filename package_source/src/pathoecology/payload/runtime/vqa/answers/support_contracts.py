from __future__ import annotations

import copy
import re
import unicodedata

SCOPES = ("case_record", "reference_relation", "conditional_hypothesis", "evidence_limitation")


_SENTENCE_END = re.compile(r"""[.!?]["'”’)\]]*(?=\s)""")
_ABBREVIATION = re.compile(r"\b(?:e\.g|i\.e|s\.d|vs|figs?|eqs?|dr|mr|mrs|prof)\.$", re.I)


def split_sentences(text: str) -> list[str]:
    """Keep decimal scores and abbreviations intact when checking evidence."""
    sentences = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        part = text[start : match.end()].strip()
        if _ABBREVIATION.search(part):
            continue
        sentences.append(part)
        start = match.end()
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def evidence_sentences(response):
    sentences = []
    for paragraph in response["paragraphs"]:
        for text in split_sentences(paragraph["text"]):
            sentences.append(
                {
                    "sentence_id": f"T{len(sentences)}",
                    "text": text,
                    "kind": paragraph["kind"],
                    "evidence_ids": paragraph["evidence_ids"],
                }
            )
    return sentences


def source_facts(ledger, cited_ids):
    facts = {}

    def escape(value):
        return str(value).replace("~", "~0").replace("/", "~1")

    def walk(evidence_id, value, pointer):
        if isinstance(value, dict):
            for key, child in value.items():
                walk(evidence_id, child, pointer + "/" + escape(key))
        elif isinstance(value, list) and any((isinstance(x, (dict, list)) for x in value)):
            for index, child in enumerate(value):
                walk(evidence_id, child, pointer + "/" + str(index))
        else:
            ident = evidence_id + "::" + (pointer or "/")
            facts[ident] = {
                "evidence_id": evidence_id,
                "json_pointer": pointer,
                "value": copy.deepcopy(value),
            }

    for evidence_id in sorted(set(cited_ids)):
        walk(evidence_id, ledger[evidence_id]["record"], "")
    return facts


def bind_support_schema(schema, sentences, facts, *, scoped, ledger=None):
    for sentence in sentences:
        unit = schema["properties"]["checks"]["properties"][sentence["sentence_id"]]
        cited = sentence["evidence_ids"]
        unit["properties"]["evidence_ids"]["items"]["enum"] = list(cited)
        unit["properties"]["reason"]["maxLength"] = 180
        if scoped:
            available = [key for (key, fact) in facts.items() if fact["evidence_id"] in cited]
            has_case = any(
                (
                    ledger[e]["scope"]
                    in {"retrieved_case_evidence", "same_case_previous_verified_evidence"}
                    for e in cited
                )
            )
            has_reference = any((ledger[e]["scope"].startswith("reference_") for e in cited))
            allowed_scopes = ["evidence_limitation"]
            if has_case:
                allowed_scopes.append("case_record")
            if has_reference:
                allowed_scopes.append("reference_relation")
            if has_case and has_reference:
                allowed_scopes.append("conditional_hypothesis")
            unit["properties"].update(
                scope={"type": "string", "enum": allowed_scopes},
                fact_ids={
                    "type": "array",
                    "items": {"type": "string", "enum": available},
                    "maxItems": 6,
                },
            )
            unit["required"] += ["scope", "fact_ids"]
    return schema


def score_interpretation_errors(sentence, cited, ledger, capabilities):
    available = set().union(*(capabilities(ledger[e]) for e in cited))
    if "model_output" not in available or "calibrated_probability" in available:
        return []
    clauses = re.split("\\b(?:but|however|yet|whereas)\\b|; |;", sentence, flags=re.I)
    for clause in clauses:
        clause = re.sub("\\bnot only\\b", "", clause, flags=re.I)
        matches = list(
            re.finditer(
                "\\b(?:confidence|likelihood|probability|certainty)\\s+(?:in|of|that|for)\\b",
                clause,
                re.I,
            )
        )
        for match in matches:
            left = clause[max(0, match.start() - 120) : match.start()]
            right = clause[match.end() : match.end() + 45]
            denied = bool(
                re.search(
                    (
                        "\\b(?:not|cannot|can't|neither|no|without|lack(?:s|ing)?|unavailable|"
                        "unestablished|insufficient)\\b"
                    ),
                    left,
                    re.I,
                )
            )
            denied = denied or bool(
                re.search(
                    "^.{0,20}\\b(?:is|are|was|were)\\s+(?:not|unavailable|unestablished)\\b",
                    right,
                    re.I,
                )
            )
            conditional = bool(re.search("^\\s*(?:if|whether|unless)\\b", clause, re.I))
            if not denied and (not conditional):
                return [
                    {
                        "code": "UNCALIBRATED_SCORE_AS_BIOLOGICAL_CONFIDENCE",
                        "instruction": (
                            "Describe the stored model score or its explicit measurement limits; "
                            "no biological-presence/activity confidence is provided by "
                            "this source."
                        ),
                    }
                ]
    return []


def scope_errors(decision, ledger, facts, capabilities, *, sentence=""):
    cited = decision["evidence_ids"]
    chosen = set(cited)
    errors = []
    if decision["verdict"] == "supported" and (not decision.get("fact_ids")):
        errors.append({"code": "SUPPORT_FACTS_MISSING"})
    for key in decision.get("fact_ids", []):
        if key not in facts or facts[key]["evidence_id"] not in chosen:
            errors.append({"code": "SUPPORT_FACT_NOT_IN_CITED_SOURCE", "fact_id": key})
    available = set().union(*(capabilities(ledger[e]) for e in cited))
    errors.extend(
        (
            {"code": "UNSUPPORTED_CASE_MEASUREMENT", "measurement": m}
            for m in sorted(set(decision["case_measurements"]) - available)
        )
    )
    scope = decision["scope"]
    if scope != "case_record" and decision["case_measurements"]:
        errors.append({"code": "REVIEW_SCOPE_MEASUREMENT_CONFLICT"})
    has_case = any(
        (
            ledger[e]["scope"]
            in {"retrieved_case_evidence", "same_case_previous_verified_evidence"}
            for e in cited
        )
    )
    has_reference = any((ledger[e]["scope"].startswith("reference_") for e in cited))
    if scope == "case_record" and (not has_case):
        errors.append({"code": "REVIEW_CASE_SOURCE_MISSING"})
    if scope == "reference_relation" and (not has_reference):
        errors.append({"code": "BIOLOGY_WITHOUT_REFERENCE_SOURCE"})
    if scope == "conditional_hypothesis":
        if not has_case:
            errors.append({"code": "HYPOTHESIS_WITHOUT_CASE_SOURCE"})
        if not has_reference:
            errors.append({"code": "REVIEW_HYPOTHESIS_REFERENCE_MISSING"})
    errors.extend(score_interpretation_errors(sentence, cited, ledger, capabilities))
    return (errors, sorted(available))


def remove_source_identifiers(text, cited_ids, ledger):
    def normalize(value):
        return unicodedata.normalize("NFKC", value).translate(
            str.maketrans({"–": "-", "−": "-", "‑": "-"})
        )

    literals = set()

    def walk(value):
        if isinstance(value, dict):
            for key, child in value.items():
                walk(str(key))
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)
        elif isinstance(value, str):
            value = normalize(value)
            if re.search("[A-Za-zΑ-Ωα-ω]", value) and re.search("\\d", value):
                literals.add(value)
                literals.update(
                    re.findall(
                        "(?<![A-Za-z0-9])[A-Za-zΑ-Ωα-ω]+[-_]?\\d+[A-Za-z0-9]*(?![A-Za-z0-9])", value
                    )
                )
                literals.update(re.findall("(?<![A-Za-z0-9])\\d+[A-Za-z]+(?![A-Za-z0-9])", value))
                literals.update(
                    re.findall(
                        "(?<![A-Za-z0-9])[A-Za-z][A-Za-z_-]*:[A-Za-z]*\\d+(?![A-Za-z0-9])", value
                    )
                )

    for ident in cited_ids:
        walk(ledger[ident]["record"])
    text = normalize(text)
    for literal in sorted(literals, key=len, reverse=True):
        text = re.sub("(?<![A-Za-z0-9])" + re.escape(literal) + "(?![A-Za-z0-9])", " ", text)
    return text
