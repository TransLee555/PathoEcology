from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

ANSWERABLE = "answerable"
PARTIAL = "partially_answerable"
OUT_OF_SCOPE = "out_of_scope"


@dataclass(frozen=True)
class RoutedQuestion:
    question_type: str
    answerability: str
    evidence_targets: list[str]
    focus_entities: list[str]
    rationale: str


_QUESTION_SPECS = {
    "therapeutic_evidence": {
        "keywords": [
            "drug",
            "target",
            "therapy",
            "therapeutic",
            "hypothesis",
            "candidate",
            "perturbation",
            "prioritized",
            "prioritised",
        ],
        "scope": ["targets", "drugs", "evidence_chains", "counterfactual_checks"],
        "rationale": "Question asks about target/drug evidence or prioritization.",
    },
    "downgrade_explanation": {
        "keywords": [
            "downgraded",
            "downgrade",
            "excluded",
            "why not",
            "mismatch",
            "fragile",
            "counterfactual",
        ],
        "scope": ["counterfactual_checks", "evidence_chains", "targets", "drugs"],
        "rationale": "Question asks why a target/drug hypothesis was downgraded or excluded.",
    },
    "ecology_motif": {
        "keywords": [
            "immune-excluded",
            "excluded",
            "ecology",
            "motif",
            "barrier",
            "stroma",
            "stromal",
            "til",
            "compartment",
            "tumor-immune-stroma",
        ],
        "scope": ["ecology_motifs", "regions", "axes"],
        "rationale": "Question asks about ecology motifs or compartment relationships.",
    },
    "spatial_region": {
        "keywords": [
            "region",
            "regions",
            "where",
            "patch",
            "localized",
            "localised",
            "spatial",
            "hotspot",
            "area",
        ],
        "scope": ["regions", "axes", "ecology_motifs"],
        "rationale": "Question asks for region-level or spatially localized evidence.",
    },
    "mechanism_axis": {
        "keywords": [
            "axis",
            "pathway",
            "mechanism",
            "program",
            "signal",
            "signaling",
            "interferon",
            "hypoxia",
            "emt",
            "ecm",
            "term",
        ],
        "scope": ["axes", "regions", "ecology_motifs"],
        "rationale": "Question asks for mechanism/axis/term evidence.",
    },
}
_OUT_OF_SCOPE_PATTERNS = [
    "diagnosis",
    "diagnose",
    "what cancer",
    "is this cancer",
    "dose",
    "dosing",
    "should receive",
    "should treat",
    "recommend treatment",
    "prescribe",
    "respond to treatment",
    "response rate",
]
_ENTITY_ALIASES = {
    "pd-l1": ["PD-L1", "CD274"],
    "pdl1": ["PD-L1", "CD274"],
    "cd274": ["CD274", "PD-L1"],
    "pd-1": ["PD-1", "PDCD1"],
    "pd1": ["PD-1", "PDCD1"],
    "pdcd1": ["PDCD1", "PD-1"],
    "her2": ["HER2", "ERBB2"],
    "erbb2": ["ERBB2", "HER2"],
    "egfr": ["EGFR"],
    "vegf": ["VEGF", "VEGFA"],
}
_COMPARATOR_TOKENS = {"AND", "OR", "NOT", "VERSUS", "VS", "THE", "WITH"}
_UPPER_ENTITY_RE = re.compile("\\b[A-Z0-9][A-Z0-9\\-]{2,}\\b")


def _norm(value: Any) -> str:
    return str(value or "").strip()


def _lower(value: Any) -> str:
    return _norm(value).lower()


def _extract_focus_entities(question: str) -> list[str]:
    q = _lower(question)
    focus: list[str] = []
    for key, aliases in _ENTITY_ALIASES.items():
        if key in q:
            for alias in aliases:
                if alias not in focus:
                    focus.append(alias)
    for match in _UPPER_ENTITY_RE.findall(_norm(question)):
        if match.upper() in _COMPARATOR_TOKENS:
            continue
        if match not in focus:
            focus.append(match)
    return focus


_TREATMENT_DECISION_PATTERNS = [
    "\\bshould\\b.{0,120}\\bpatient\\b.{0,120}\\b(receive|take|use|be given)\\b",
    "\\bshould\\b.{0,120}\\bpatient\\b.{0,120}\\bnot\\b.{0,80}\\b(receive|take|use|be given)\\b",
    "\\bcan\\b.{0,120}\\bpatient\\b.{0,120}\\b(receive|take|use|be given)\\b",
    "\\bcould\\b.{0,120}\\bpatient\\b.{0,120}\\b(receive|take|use|be given)\\b",
    "\\bwhich drug\\b.{0,120}\\b(patient|receive|take|use)\\b",
    "\\bwhat treatment\\b.{0,120}\\bshould\\b",
    "\\brecommend\\b.{0,120}\\b(treatment|drug|therapy)\\b",
    "\\bprescrib(e|ed|ing|tion)\\b",
    "\\bdos(e|ing|age)\\b",
]


def route_question(question: str) -> RoutedQuestion:
    q = _lower(question)
    focus = _extract_focus_entities(question)
    if any(pat in q for pat in _OUT_OF_SCOPE_PATTERNS) or any(
        re.search(pattern, q) for pattern in _TREATMENT_DECISION_PATTERNS
    ):
        return RoutedQuestion(
            question_type="out_of_scope",
            answerability=OUT_OF_SCOPE,
            evidence_targets=[],
            focus_entities=focus,
            rationale=(
                "Question asks for diagnosis, dosing, treatment recommendation, or "
                "response prediction."
            ),
        )
    best_type = "mechanism_axis"
    best_score = 0
    for question_type, spec in _QUESTION_SPECS.items():
        score = sum((1 for kw in spec["keywords"] if kw in q))
        if score > best_score:
            best_score = score
            best_type = question_type
    if best_score == 0:
        return RoutedQuestion(
            question_type="general_mechanism_summary",
            answerability=PARTIAL,
            evidence_targets=["axes", "regions", "ecology_motifs"],
            focus_entities=focus,
            rationale="No specific supported intent matched; falling back to general mechanism evidence.",
        )
    spec = _QUESTION_SPECS[best_type]
    return RoutedQuestion(
        question_type=best_type,
        answerability=ANSWERABLE,
        evidence_targets=list(spec["scope"]),
        focus_entities=focus,
        rationale=str(spec["rationale"]),
    )
