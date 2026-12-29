from __future__ import annotations

from fastapi import APIRouter, Header

from workbench.schemas.qa import QARequest, QAResponse
from workbench.services.qa_service import BoundedQAService

router = APIRouter()


@router.post("/{case_id}/qa", response_model=QAResponse)
def answer_question(
    case_id: str,
    request: QARequest,
    x_pathoeco_session: str | None = Header(default=None, alias="X-PathoEco-Session"),
) -> QAResponse:
    return BoundedQAService().answer(
        case_id=case_id, request=request, session_id=x_pathoeco_session
    )
