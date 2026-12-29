from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class CaseEvidenceRequest(BaseModel):
    text: str = Field(..., min_length=1)
    source_id: str = "user_supplied"
    evidence_type: str = "user_supplied"


class CaseEvidenceResponse(BaseModel):
    case_id: str
    recognized_claims: int = 0
    unresolved_claims: int = 0
    claims: list[dict[str, Any]] = Field(default_factory=list)
    resolved_context: dict[str, Any] = Field(default_factory=dict)
    abstention_required: bool = False
    marker_registry_version: str | None = None
    graph_path: str | None = None
