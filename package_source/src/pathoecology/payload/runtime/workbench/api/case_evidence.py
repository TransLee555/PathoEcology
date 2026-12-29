from __future__ import annotations

from fastapi import APIRouter, HTTPException

from workbench.schemas.case_evidence import CaseEvidenceRequest, CaseEvidenceResponse
from workbench.services.private_case_evidence_service import PrivateCaseEvidenceService

router = APIRouter()


@router.post("/{case_id}/case-evidence", response_model=CaseEvidenceResponse)
def add_case_evidence(case_id: str, request: CaseEvidenceRequest) -> CaseEvidenceResponse:
    try:
        result = PrivateCaseEvidenceService().add_evidence(
            case_id=case_id,
            text=request.text,
            source_id=request.source_id,
            evidence_type=request.evidence_type,
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503, detail="Private case evidence updates are unavailable."
        ) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return CaseEvidenceResponse(
        case_id=case_id,
        recognized_claims=int(result.get("recognized_claims", 0)),
        unresolved_claims=int(result.get("unresolved_claims", 0)),
        claims=list(result.get("claims", []) or []),
        resolved_context=dict(result.get("resolved_context", {}) or {}),
        abstention_required=bool(result.get("abstention_required", False)),
        marker_registry_version=result.get("marker_registry_version"),
        graph_path=result.get("graph_path"),
    )
