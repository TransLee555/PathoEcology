from __future__ import annotations

from fastapi import APIRouter

from workbench.config import get_settings

router = APIRouter()


@router.get("/health")
def health() -> dict[str, str]:
    settings = get_settings()
    if settings.public_mode:
        return {"status": "ok", "mode": "public"}
    return {
        "status": "ok",
        "artifact_root": str(settings.artifact_root),
        "slide_root": str(settings.slide_root),
    }
