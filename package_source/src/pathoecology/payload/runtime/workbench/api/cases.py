from __future__ import annotations

from fastapi import APIRouter, HTTPException

from workbench.config import get_settings
from workbench.services.case_bundle_service import CaseBundleService

router = APIRouter()


@router.get("")
def list_cases() -> dict[str, object]:
    if get_settings().public_mode:
        return {"cases": []}
    return {"cases": CaseBundleService().list_cases()}


@router.get("/{case_id}/bundle")
def get_case_bundle(case_id: str) -> dict[str, object]:
    if get_settings().public_mode:
        raise HTTPException(status_code=404, detail="Case bundles are not exposed in public mode.")
    bundle = CaseBundleService().get_case_bundle(case_id)
    if bundle is None:
        raise HTTPException(status_code=404, detail=f"Case bundle not found: {case_id}")
    return bundle


@router.get("/{case_id}/report")
def get_case_report(case_id: str) -> dict[str, object]:
    if get_settings().public_mode:
        raise HTTPException(status_code=404, detail="Reports are not exposed in public mode.")
    report = CaseBundleService().get_report(case_id)
    if report is None:
        raise HTTPException(status_code=404, detail=f"Report not found: {case_id}")
    return report
