from fastapi import APIRouter, Header, HTTPException

from workbench.services.session_cleanup_service import SessionCleanupService, release_question_model

router = APIRouter()


def _call(function, session_id):
    if not session_id:
        raise HTTPException(status_code=400, detail="Missing analysis session")
    try:
        return function(session_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/session/cleanup-preview")
def preview(x_pathoeco_session: str | None = Header(default=None, alias="X-PathoEco-Session")):
    return _call(SessionCleanupService().preview, x_pathoeco_session)


@router.post("/session/delete-and-exit")
def delete_and_exit(
    x_pathoeco_session: str | None = Header(default=None, alias="X-PathoEco-Session"),
):
    return _call(SessionCleanupService().delete_and_exit, x_pathoeco_session)


@router.post("/session/release-model")
def release_model(
    x_pathoeco_session: str | None = Header(default=None, alias="X-PathoEco-Session"),
):
    return _call(release_question_model, x_pathoeco_session)
