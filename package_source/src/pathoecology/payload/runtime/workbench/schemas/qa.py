from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class QARequest(BaseModel):
    question: str = Field(..., min_length=1)
    return_regions: bool = True
    return_citations: bool = False
    selected_region_id: str | None = None
    selected_patch_index: int | None = Field(default=None, ge=0)


class Citation(BaseModel):
    evidence_id: str
    source_table: str | None = None
    source_row_id: str | None = None


class RegionGrounding(BaseModel):
    region_id: str
    x: float | None = None
    y: float | None = None
    w: float | None = None
    h: float | None = None
    overlay_layer: str | None = None
    label: str | None = None
    score: float | None = None
    role: str | None = None
    pcep: str | None = None
    term: str | None = None
    source: str | None = None


class Guardrail(BaseModel):
    diagnosis: bool = False
    treatment_recommendation: bool = False
    dosing: bool = False


class QAResponse(BaseModel):
    case_id: str
    question: str
    answerability: str
    answer_type: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    region_grounding: list[RegionGrounding] = Field(default_factory=list)
    uncertainty: list[str] = Field(default_factory=list)
    planner: dict[str, Any] = Field(default_factory=dict)
    evidence_trace: list[dict[str, Any]] = Field(default_factory=list)
    reasoning_state: dict[str, Any] = Field(default_factory=dict)
    guardrail: Guardrail = Field(default_factory=Guardrail)
    routing: dict[str, Any] = Field(default_factory=dict)
    task_dispatch: dict[str, Any] = Field(default_factory=dict)
    requests: list[dict[str, Any]] = Field(default_factory=list)
    coverage: dict[str, Any] = Field(default_factory=dict)
    answer_generation: dict[str, Any] = Field(default_factory=dict)
    query_results: list[dict[str, Any]] = Field(default_factory=list)
    planning_errors: list[dict[str, Any]] = Field(default_factory=list)
    source_links: list[dict[str, str]] = Field(default_factory=list)
