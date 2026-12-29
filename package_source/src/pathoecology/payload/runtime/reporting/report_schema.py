from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class MechanismSummary:
    top_terms: List[Dict[str, Any]] = field(default_factory=list)
    context_terms: List[Dict[str, Any]] = field(default_factory=list)
    appendix_terms: List[Dict[str, Any]] = field(default_factory=list)
    all_top_terms: List[Dict[str, Any]] = field(default_factory=list)
    term_scores: Dict[str, float] = field(default_factory=dict)
    top_axes: List[Dict[str, Any]] = field(default_factory=list)
    region_summaries: List[Dict[str, Any]] = field(default_factory=list)
    spatial_regions: List[Dict[str, Any]] = field(default_factory=list)
    spatial_edges: List[Dict[str, Any]] = field(default_factory=list)
    axis_field_stats: List[Dict[str, Any]] = field(default_factory=list)
    ecology_motifs: List[Dict[str, Any]] = field(default_factory=list)
    ecology_summary: Dict[str, Any] = field(default_factory=dict)
    region_roles: List[Dict[str, Any]] = field(default_factory=list)
    pathway_role_matrix: List[Dict[str, Any]] = field(default_factory=list)
    conflict_synergy: List[Dict[str, Any]] = field(default_factory=list)
    game_solver_diagnostics: Dict[str, Any] = field(default_factory=dict)
    clinical_marker_hotspots: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class MorphologySummary:
    dominant_label: Optional[str] = None
    top_morphologies: List[Dict[str, Any]] = field(default_factory=list)
    class_fractions: Dict[str, float] = field(default_factory=dict)
    annotations: List[str] = field(default_factory=list)
    immune_context: Dict[str, float] = field(default_factory=dict)


@dataclass
class TherapeuticHypothesis:
    targets: List[Dict[str, Any]] = field(default_factory=list)
    drugs: List[Dict[str, Any]] = field(default_factory=list)
    uncertainties: List[str] = field(default_factory=list)
    counterfactual_checks: List[Dict[str, Any]] = field(default_factory=list)
    evidence_chains: List[Dict[str, Any]] = field(default_factory=list)
    clinical_evidence_table: List[Dict[str, Any]] = field(default_factory=list)
    drug_evidence_sources: List[Dict[str, Any]] = field(default_factory=list)
    clinical_conclusion_summary: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class RetrievalEvidence:
    axis_evidence: List[Dict[str, Any]] = field(default_factory=list)
    target_evidence: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class SampleReport:
    sample_id: str
    mechanism: MechanismSummary
    morphology: Optional[MorphologySummary] = None
    therapeutics: Optional[TherapeuticHypothesis] = None
    retrieval: Optional[RetrievalEvidence] = None
    clinical_context: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        payload = {
            "sample_id": self.sample_id,
            "mechanism": self.mechanism.__dict__,
            "clinical_context": self.clinical_context,
        }
        if self.morphology:
            payload["morphology"] = self.morphology.__dict__
        if self.therapeutics:
            payload["therapeutics"] = self.therapeutics.__dict__
        if self.retrieval:
            payload["retrieval"] = self.retrieval.__dict__
        return payload
