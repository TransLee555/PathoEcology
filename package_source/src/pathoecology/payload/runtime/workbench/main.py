from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from workbench.api import (
    case_evidence,
    cases,
    evidence,
    health,
    models,
    pipeline,
    qa,
    session,
    slides,
)
from workbench.config import get_settings


def create_app() -> FastAPI:
    get_settings()
    app = FastAPI(
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        title="PathoEcology Workbench",
        version="1.1.4",
        description="Local slide analysis and evidence-based question answering.",
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.middleware("http")
    async def workstation_access(request, call_next):
        origin = request.headers.get("origin")
        if origin and origin != "http://" + request.headers.get("host", ""):
            return Response(status_code=403)
        response = await call_next(request)
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; connect-src 'self'; script-src 'self' 'unsafe-inline'; "
            "style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; object-src 'none'; "
            "frame-ancestors 'none'; form-action 'self'; base-uri 'none'"
        )
        if request.url.path == "/static/clinical26.html":
            response.headers["Cache-Control"] = "no-store"
            policy = response.headers["Content-Security-Policy"]
            response.headers["Content-Security-Policy"] = policy.replace(
                "frame-ancestors 'none'", "frame-ancestors 'self'"
            )
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    app.include_router(models.router, prefix="/api/models", tags=["models"])
    app.include_router(health.router, prefix="/api", tags=["health"])
    app.include_router(slides.router, prefix="/api/slides", tags=["slides"])
    app.include_router(cases.router, prefix="/api/cases", tags=["cases"])
    app.include_router(evidence.router, prefix="/api/cases", tags=["evidence"])
    app.include_router(qa.router, prefix="/api/cases", tags=["qa"])
    app.include_router(case_evidence.router, prefix="/api/cases", tags=["case-evidence"])
    app.include_router(pipeline.router, prefix="/api", tags=["pipeline"])
    app.include_router(session.router, prefix="/api", tags=["session"])
    web_dir = Path(__file__).resolve().parent / "web"
    static_dir = web_dir / "static"
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    @app.get("/en", response_class=HTMLResponse, include_in_schema=False)
    def workbench() -> HTMLResponse:
        return HTMLResponse(
            (web_dir / "index.html").read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store"},
        )

    return app


app = create_app()
