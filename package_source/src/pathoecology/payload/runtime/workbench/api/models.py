"""Read aggregate research results or evaluate the active local slide."""

import json

from clinical import endpoint_models as models
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from workbench.config import get_settings
from workbench.services.session_runtime import session_work

router = APIRouter()


class SlideRequest(BaseModel):
    slide: str = Field(min_length=1, max_length=512)
    clinical: dict = Field(default_factory=dict)


@router.get("")
def list_endpoints():
    return [models.profile(e) for e in models.catalog()["endpoints"]]


@router.get("/{endpoint}")
def explain(endpoint: str):
    if endpoint not in models.catalog()["endpoints"]:
        raise HTTPException(404, "Unknown endpoint.")
    return models.profile(endpoint, detailed=True)


@router.post("/{endpoint}")
def compare(endpoint: str, body: SlideRequest, session: str = Header(alias="X-PathoEco-Session")):
    record = models.catalog()["endpoints"].get(endpoint)
    if not record or not session:
        raise HTTPException(404, "Unknown endpoint or session.")
    runs = get_settings().run_root
    try:
        with session_work(session):
            for path in sorted(
                runs.glob("*/status.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True
            ):
                status = json.loads(path.read_text())
                if status.get("session_id") != session or status.get("slide_id") != body.slide:
                    continue
                if status.get("status") != "completed":
                    raise HTTPException(409, "Complete slide analysis before comparing scores.")
                folder = path.parent / "online_inference"
                if not (
                    folder / "case_bundle.json"
                ).is_file() or not folder.resolve().is_relative_to(runs.resolve()):
                    raise HTTPException(409, "No compatible slide analysis is available.")
                if status.get("cancer_type") != record["organ"]:
                    raise HTTPException(
                        409, "Choose an endpoint for the same tissue as this slide."
                    )
                organ, row = models.read_bundle(folder / "formal")
                return models.score(endpoint, organ, row, body.clinical)
    except (ValueError, KeyError, TypeError, OSError, OverflowError):
        raise HTTPException(
            422, "Check clinical values and use a completed analysis from this session."
        ) from None
    raise HTTPException(404, "Analyze this slide in the current session first.")


@router.get("/RFS/template")
def liver_template():
    """The liver cohort used a precomputed panel, with no native slide encoder."""
    return {
        "organ": "Liver",
        "features": dict.fromkeys(models.catalog()["features"]),
        "clinical": dict.fromkeys(models.catalog()["endpoints"]["RFS"]["inputs"]),
    }


@router.post("/RFS/precomputed")
def score_liver(body: dict):
    """Score an aligned panel in memory without writing it to a slide session."""
    try:
        if body.get("organ") != "Liver" or set(body) - {"organ", "features", "clinical"}:
            raise ValueError
        features = body["features"]
        clinical = body.get("clinical", {})
        if not isinstance(features, dict) or not isinstance(clinical, dict):
            raise ValueError
        if any(v is not None and type(v) not in (float, int) for v in features.values()):
            raise ValueError
        if any(v is not None for v in clinical.values()):
            keys = models.catalog()["endpoints"]["RFS"]["inputs"]
            if any(clinical.get(key) is None for key in keys):
                raise HTTPException(422, "Provide all ten clinical inputs or leave them all null.")
        return models.score("RFS", "Liver", features, clinical)
    except (ValueError, KeyError, TypeError, OverflowError):
        raise HTTPException(
            422, "Check the liver template, feature values and clinical codes."
        ) from None
