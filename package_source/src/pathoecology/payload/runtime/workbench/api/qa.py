from __future__ import annotations

from fastapi import APIRouter, Header

from vqa.answers.source_display import answer_prose
from workbench.schemas.qa import QARequest, QAResponse
from workbench.services.qa_service import BoundedQAService

router = APIRouter()


@router.post("/{case_id}/qa", response_model=QAResponse, response_model_exclude_unset=True)
def answer_question(
    case_id: str,
    request: QARequest,
    x_pathoeco_session: str | None = Header(default=None, alias="X-PathoEco-Session"),
) -> QAResponse:
    result = BoundedQAService().answer(
        case_id=case_id, request=request, session_id=x_pathoeco_session
    )
    result.answer = answer_prose(result.answer)
    if request.return_citations:
        return result
    return QAResponse(
        case_id=result.case_id,
        question=result.question,
        answerability=result.answerability,
        answer_type=result.answer_type,
        answer=result.answer,
        region_grounding=result.region_grounding,
        source_links=result.source_links,
        uncertainty=result.uncertainty,
        guardrail=result.guardrail,
    )
