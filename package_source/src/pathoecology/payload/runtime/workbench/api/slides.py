from __future__ import annotations

from fastapi import APIRouter, File, Form, Header, HTTPException, Query, Response, UploadFile

from workbench.config import get_settings
from workbench.services.slide_registry import SlideRegistry
from workbench.services.tile_service import TileService

router = APIRouter()


def _public_session(header_value: str | None, query_value: str | None = None) -> str | None:
    value = header_value or query_value
    if get_settings().public_mode and (not value):
        return None
    return value


@router.get("")
def list_slides(
    x_pathoeco_session: str | None = Header(default=None, alias="X-PathoEco-Session"),
) -> dict[str, object]:
    return {
        "slides": SlideRegistry().list_slides(
            public=get_settings().public_mode, session_id=x_pathoeco_session
        )
    }


@router.delete("/{slide_id}")
def delete_slide(
    slide_id: str,
    session_id: str | None = Query(default=None),
    x_pathoeco_session: str | None = Header(default=None, alias="X-PathoEco-Session"),
) -> dict[str, object]:
    resolved_session = _public_session(x_pathoeco_session, session_id)
    if get_settings().public_mode and (not resolved_session):
        raise HTTPException(status_code=404, detail="Slide not found")
    deleted = SlideRegistry().delete_slide(slide_id, session_id=resolved_session)
    if deleted is None:
        raise HTTPException(status_code=404, detail="Slide not found")
    return {"deleted": deleted}


@router.post("/{slide_id}/delete")
def delete_slide_post(
    slide_id: str,
    session_id: str | None = Query(default=None),
    x_pathoeco_session: str | None = Header(default=None, alias="X-PathoEco-Session"),
) -> dict[str, object]:
    return delete_slide(slide_id, session_id=session_id, x_pathoeco_session=x_pathoeco_session)


@router.post("/upload")
def upload_slide(
    file: UploadFile = File(...),
    case_id: str | None = Form(default=None),
    session_id: str | None = Form(default=None),
    x_pathoeco_session: str | None = Header(default=None, alias="X-PathoEco-Session"),
) -> dict[str, object]:
    resolved_session = _public_session(x_pathoeco_session, session_id)
    if get_settings().public_mode and (not resolved_session):
        raise HTTPException(status_code=400, detail="Missing upload session.")
    try:
        row = SlideRegistry().save_upload(file=file, case_id=case_id, session_id=resolved_session)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"slide": SlideRegistry.sanitize_row(row) if get_settings().public_mode else row}


@router.post("/upload-chunk")
def upload_slide_chunk(
    file: UploadFile = File(...),
    upload_id: str = Form(...),
    filename: str = Form(...),
    chunk_index: int = Form(...),
    total_chunks: int = Form(...),
    case_id: str | None = Form(default=None),
    session_id: str | None = Form(default=None),
    x_pathoeco_session: str | None = Header(default=None, alias="X-PathoEco-Session"),
) -> dict[str, object]:
    resolved_session = _public_session(x_pathoeco_session, session_id)
    if get_settings().public_mode and (not resolved_session):
        raise HTTPException(status_code=400, detail="Missing upload session.")
    try:
        row = SlideRegistry().save_upload_chunk(
            file=file,
            upload_id=upload_id,
            filename=filename,
            chunk_index=chunk_index,
            total_chunks=total_chunks,
            case_id=case_id,
            session_id=resolved_session,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"slide": SlideRegistry.sanitize_row(row) if get_settings().public_mode else row}


@router.post("/register")
def register_slide(
    slide_path: str = Form(...), case_id: str | None = Form(default=None)
) -> dict[str, object]:
    if get_settings().public_mode:
        raise HTTPException(status_code=404, detail="Path registration is disabled in public mode.")
    try:
        row = SlideRegistry().register_existing(slide_path=slide_path, case_id=case_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"slide": SlideRegistry.sanitize_row(row) if get_settings().public_mode else row}


@router.get("/{slide_id}/metadata")
def get_slide_metadata(
    slide_id: str,
    session_id: str | None = Query(default=None),
    x_pathoeco_session: str | None = Header(default=None, alias="X-PathoEco-Session"),
) -> dict[str, object]:
    resolved_session = _public_session(x_pathoeco_session, session_id)
    metadata = TileService().get_metadata(slide_id, session_id=resolved_session)
    if metadata is None:
        raise HTTPException(status_code=404, detail=f"Slide not found or unreadable: {slide_id}")
    return metadata


@router.get("/metadata")
def get_slide_metadata_query(
    slide_id: str = Query(...),
    session_id: str | None = Query(default=None),
    x_pathoeco_session: str | None = Header(default=None, alias="X-PathoEco-Session"),
) -> dict[str, object]:
    resolved_session = _public_session(x_pathoeco_session, session_id)
    metadata = TileService().get_metadata(slide_id, session_id=resolved_session)
    if metadata is None:
        raise HTTPException(status_code=404, detail=f"Slide not found or unreadable: {slide_id}")
    return metadata


@router.get("/tilesource")
def get_slide_tilesource(
    slide_id: str = Query(...),
    session_id: str | None = Query(default=None),
    x_pathoeco_session: str | None = Header(default=None, alias="X-PathoEco-Session"),
) -> dict[str, object]:
    resolved_session = _public_session(x_pathoeco_session, session_id)
    tile_source = TileService().get_openseadragon_tile_source(slide_id, session_id=resolved_session)
    if tile_source is None:
        raise HTTPException(status_code=404, detail=f"Slide tile source not available: {slide_id}")
    return tile_source


@router.get("/{slide_id}/tiles/{z}/{x}/{y}.jpg")
def get_slide_tile(
    slide_id: str,
    z: int,
    x: int,
    y: int,
    session_id: str | None = Query(default=None),
    x_pathoeco_session: str | None = Header(default=None, alias="X-PathoEco-Session"),
) -> Response:
    resolved_session = _public_session(x_pathoeco_session, session_id)
    tile = TileService().get_tile(slide_id=slide_id, z=z, x=x, y=y, session_id=resolved_session)
    if tile is None:
        raise HTTPException(status_code=404, detail=f"Tile not available: {slide_id}/{z}/{x}/{y}")
    return Response(content=tile, media_type="image/jpeg")


@router.get("/tile")
def get_slide_tile_query(
    slide_id: str = Query(...),
    z: int = Query(...),
    x: int = Query(...),
    y: int = Query(...),
    session_id: str | None = Query(default=None),
    x_pathoeco_session: str | None = Header(default=None, alias="X-PathoEco-Session"),
) -> Response:
    resolved_session = _public_session(x_pathoeco_session, session_id)
    tile = TileService().get_tile(slide_id=slide_id, z=z, x=x, y=y, session_id=resolved_session)
    if tile is None:
        raise HTTPException(status_code=404, detail=f"Tile not available: {slide_id}/{z}/{x}/{y}")
    return Response(content=tile, media_type="image/jpeg")


@router.get("/region")
def get_slide_region(
    slide_id: str = Query(...),
    x: int = Query(..., ge=0),
    y: int = Query(..., ge=0),
    w: int = Query(..., ge=1, le=200000),
    h: int = Query(..., ge=1, le=200000),
    size: int = Query(320, ge=64, le=1024),
    session_id: str | None = Query(None),
    x_pathoeco_session: str | None = Header(default=None, alias="X-PathoEco-Session"),
) -> Response:
    resolved_session = _public_session(x_pathoeco_session, session_id)
    data = TileService().get_region(slide_id, x, y, w, h, size, session_id=resolved_session)
    if data is None:
        raise HTTPException(status_code=404, detail="Slide region unavailable")
    return Response(
        content=data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"}
    )
