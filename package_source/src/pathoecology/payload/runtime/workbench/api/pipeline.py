from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, Header, HTTPException, Query
from pydantic import BaseModel

from workbench.config import get_settings
from workbench.services.pipeline_service import PipelineRequest, PipelineService

router = APIRouter()
PUBLIC_STAGE_SPEC = [
    {
        "id": "tissue_tiling",
        "internal_id": "cellvit",
        "label": "Tissue tiling",
        "purpose": "Prepare high-resolution tissue regions from the uploaded WSI.",
    },
    {
        "id": "patch_feature_extraction",
        "internal_id": "conch",
        "label": "Morphology feature extraction",
        "purpose": "Extract patch-level morphology features for downstream interpretation.",
    },
    {
        "id": "slide_feature_extraction",
        "internal_id": "gigapath",
        "label": "Slide feature extraction",
        "purpose": "Extract slide-scale features for mechanism inference.",
    },
    {
        "id": "tissue_context",
        "internal_id": "morphology",
        "label": "Tissue context annotation",
        "purpose": "Assign tissue component context to extracted features.",
    },
    {
        "id": "mechanism_atlas",
        "internal_id": "mechanism",
        "label": "Pathway-axis and spatial atlas",
        "purpose": "Map morphology to pathway terms, mechanism axes and spatial evidence.",
    },
    {
        "id": "bounded_dialogue",
        "internal_id": "vqa",
        "label": "Target and drug evidence",
        "purpose": "Prepare therapeutic evidence chains, reporting and evidence-grounded dialogue.",
    },
]


class RunCreateRequest(BaseModel):
    slide_id: str
    case_id: str | None = None
    cellvit_config: str | None = None
    patch_root: str | None = None
    conch_embedding_path: str | None = None
    conch_output_npz: str | None = None
    conch_feature_output_dir: str | None = None
    gigapath_feature_output_dir: str | None = None
    device_conch: str = "cuda:0"
    device_gigapath: str = "cuda:0"
    cancer_type: str
    cancer_type_id: int
    max_patches_mechanism: int = 0
    execute: bool = False


@router.get("/pipeline/spec")
def get_pipeline_spec() -> dict[str, object]:
    spec = PipelineService().get_spec()
    if get_settings().public_mode:
        return {"pipeline": "pathoecology_online", "stages": _public_stage_spec()}
    return spec


@router.get("/runs")
def list_runs(
    x_pathoeco_session: str | None = Header(default=None, alias="X-PathoEco-Session"),
) -> dict[str, object]:
    runs = PipelineService().list_runs()
    if get_settings().public_mode:
        runs = [row for row in runs if row.get("session_id") == (x_pathoeco_session or "")]
        return {
            "runs": [
                {
                    "run_id": row.get("run_id"),
                    "case_id": row.get("case_id"),
                    "slide_id": row.get("slide_id"),
                    "cancer_type": row.get("cancer_type"),
                    "status": _public_run_status(row),
                    "created_at": row.get("created_at"),
                    "started_at": row.get("started_at"),
                    "finished_at": row.get("finished_at"),
                    "exit_code": _public_exit_code(row),
                    "progress": _public_progress(row),
                    "outputs": _public_outputs(row),
                }
                for row in runs
            ]
        }
    return {"runs": runs}


@router.post("/runs")
def create_run(
    request: RunCreateRequest,
    x_pathoeco_session: str | None = Header(default=None, alias="X-PathoEco-Session"),
) -> dict[str, object]:
    if get_settings().public_mode and (not x_pathoeco_session):
        raise HTTPException(status_code=400, detail="Missing analysis session.")
    payload = request.model_dump() if hasattr(request, "model_dump") else request.dict()
    payload["session_id"] = x_pathoeco_session or ""
    try:
        run = PipelineService().create_run(PipelineRequest(**payload))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if get_settings().public_mode:
        return {
            "run_id": run.get("run_id"),
            "case_id": run.get("case_id"),
            "slide_id": run.get("slide_id"),
            "cancer_type": run.get("cancer_type"),
            "status": _public_run_status(run),
            "execute": run.get("execute"),
            "created_at": run.get("created_at"),
            "started_at": run.get("started_at"),
            "progress": _public_progress(run),
            "message": "Cached analysis restored."
            if run.get("status") == "completed"
            else "Analysis queued."
            if run.get("execute")
            else "Analysis workflow prepared.",
        }
    return run


@router.get("/runs/{run_id}")
def get_run(
    run_id: str, x_pathoeco_session: str | None = Header(default=None, alias="X-PathoEco-Session")
) -> dict[str, object]:
    run = PipelineService().get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    if get_settings().public_mode and run.get("session_id") != (x_pathoeco_session or ""):
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    if get_settings().public_mode:
        return {
            "run_id": run.get("run_id"),
            "case_id": run.get("case_id"),
            "slide_id": run.get("slide_id"),
            "cancer_type": run.get("cancer_type"),
            "status": _public_run_status(run),
            "created_at": run.get("created_at"),
            "started_at": run.get("started_at"),
            "finished_at": run.get("finished_at"),
            "exit_code": _public_exit_code(run),
            "progress": _public_progress(run),
            "outputs": _public_outputs(run),
        }
    return run


@router.post("/runs/{run_id}/cancel")
def cancel_run(
    run_id: str,
    x_pathoeco_session: str | None = Header(default=None, alias="X-PathoEco-Session"),
    session_id: str | None = Query(default=None),
) -> dict[str, object]:
    session = x_pathoeco_session or session_id or ""
    if get_settings().public_mode and (not session):
        raise HTTPException(status_code=400, detail="Missing analysis session.")
    run = PipelineService().cancel_run(run_id, session_id=session)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    if get_settings().public_mode:
        return {
            "run_id": run.get("run_id"),
            "case_id": run.get("case_id"),
            "status": run.get("status"),
            "finished_at": run.get("finished_at"),
            "exit_code": run.get("exit_code"),
            "progress": _public_progress(run),
        }
    return run


def _public_progress(run: dict[str, object]) -> dict[str, object]:
    run_dir = Path(str(run.get("run_dir") or ""))
    online_dir = run_dir / "online_inference"
    manifest = _read_json(online_dir / "online_inference_manifest.json")
    manifest_stages = manifest.get("stages") if isinstance(manifest, dict) else {}
    if not isinstance(manifest_stages, dict):
        manifest_stages = {}
    inferred = _infer_progress_from_logs(run_dir)
    inferred_stage = inferred.get("stage")
    inferred_stage_percent = inferred.get("stage_percent")
    overall_status = _public_run_status(run)
    stages = []
    completed = 0
    current_stage = None
    failed_stage_index = None
    for index, spec in enumerate(PUBLIC_STAGE_SPEC):
        internal_stage_id = _internal_stage_id(spec)
        raw = manifest_stages.get(internal_stage_id)
        raw_status = raw.get("status") if isinstance(raw, dict) else None
        if raw_status == "failed":
            failed_stage_index = index
            break
    if failed_stage_index is None and overall_status == "failed":
        for index, spec in enumerate(PUBLIC_STAGE_SPEC):
            internal_stage_id = _internal_stage_id(spec)
            raw = manifest_stages.get(internal_stage_id)
            raw_status = raw.get("status") if isinstance(raw, dict) else None
            if _normalize_stage_status(raw_status) == "waiting":
                failed_stage_index = index
                break
    for index, spec in enumerate(PUBLIC_STAGE_SPEC):
        stage_id = str(spec["id"])
        internal_stage_id = _internal_stage_id(spec)
        raw = manifest_stages.get(internal_stage_id)
        raw_status = raw.get("status") if isinstance(raw, dict) else None
        status = _normalize_stage_status(raw_status)
        if (
            failed_stage_index is not None
            and index == failed_stage_index
            and (overall_status == "failed")
        ):
            status = "failed"
        elif failed_stage_index is not None and index > failed_stage_index:
            status = "waiting"
        elif status == "waiting" and inferred_stage:
            inferred_index = _stage_index(inferred_stage)
            if inferred_index is not None:
                if index == inferred_index and overall_status == "running":
                    status = "running"
                elif index == inferred_index and overall_status == "failed":
                    status = "failed"
        if overall_status == "queued":
            status = "waiting"
        elif overall_status == "planned":
            status = "waiting"
        elif overall_status == "failed" and status == "running":
            status = "failed"
        elif (
            overall_status == "canceled"
            and status in {"running", "waiting"}
            and (current_stage is None)
        ):
            status = "canceled"
        if status == "completed":
            completed += 1
        if status in {"running", "failed", "canceled"} and current_stage is None:
            current_stage = stage_id
        stages.append(
            {
                "id": stage_id,
                "label": spec["label"],
                "purpose": spec["purpose"],
                "status": status,
                "error_reason": _public_error_reason(raw) if status == "failed" else None,
                "stage_percent": inferred_stage_percent
                if status == "running" and internal_stage_id == inferred_stage
                else None,
                "started_at": raw.get("started_at") if isinstance(raw, dict) else None,
                "finished_at": raw.get("finished_at") if isinstance(raw, dict) else None,
            }
        )
    if current_stage is None and overall_status == "completed":
        current_stage = PUBLIC_STAGE_SPEC[-1]["id"]
    active_fraction = 0.0
    if overall_status == "running" and isinstance(inferred_stage_percent, (int, float)):
        active_fraction = max(0.0, min(1.0, float(inferred_stage_percent) / 100.0))
    percent = int(round((completed + active_fraction) / max(1, len(PUBLIC_STAGE_SPEC)) * 100))
    if overall_status == "running" and percent == 100:
        percent = 99
    return {
        "status": overall_status,
        "current_stage": current_stage,
        "percent": percent,
        "stages": stages,
        "current_stage_percent": inferred_stage_percent,
        "updated_at": manifest.get("updated_at") if isinstance(manifest, dict) else None,
    }


def _public_stage_spec() -> list[dict[str, object]]:
    return [
        {"id": row["id"], "label": row["label"], "purpose": row["purpose"]}
        for row in PUBLIC_STAGE_SPEC
    ]


def _public_run_status(run: dict[str, object]) -> str:
    status = str(run.get("status") or "")
    return status


def _public_error_reason(raw: object) -> str:
    reason = str(raw.get("error_reason") or "") if isinstance(raw, dict) else ""
    for text in (
        "CUDA invalid device ordinal",
        "CUDA out of memory",
        "missing Python dependency",
        "missing input or model artifact",
        "Formal spatial contract mismatch",
    ):
        if text in reason:
            return text
    return "Stage execution failed; see server logs for details."


def _public_exit_code(run: dict[str, object]) -> object:
    if _public_run_status(run) == "completed" and run.get("exit_code") not in {None, 0}:
        return 0
    return run.get("exit_code")


def _normalize_stage_status(status: object) -> str:
    if status in {"ok", "skipped_existing", "completed"}:
        return "completed"
    if status == "running":
        return "running"
    if status == "failed":
        return "failed"
    if status == "canceled":
        return "canceled"
    return "waiting"


def _stage_index(stage_id: str) -> int | None:
    for index, spec in enumerate(PUBLIC_STAGE_SPEC):
        if spec["id"] == stage_id or _internal_stage_id(spec) == stage_id:
            return index
    return None


def _internal_stage_id(spec: dict[str, object]) -> str:
    return str(spec.get("internal_id") or spec["id"])


def _public_stage_ids() -> set[str]:
    return {str(row["id"]) for row in PUBLIC_STAGE_SPEC}


def _internal_stage_ids() -> set[str]:
    return {_internal_stage_id(row) for row in PUBLIC_STAGE_SPEC}


def _infer_progress_from_logs(run_dir: Path) -> dict[str, object]:
    stdout = _read_text_tail(run_dir / "stdout.log")
    stderr = _read_text_tail(run_dir / "stderr.log")
    text = "\n".join([stdout, stderr])
    current = _infer_current_stage_from_text(text)
    percent = _infer_stage_percent_from_text(text)
    return {"stage": current, "stage_percent": percent}


def _read_text_tail(path: Path, limit: int = 50000) -> str:
    try:
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8", errors="ignore")[-limit:]
    except Exception:
        return ""


def _infer_current_stage_from_text(text: str) -> str | None:
    current = None
    for line in text.splitlines():
        if "[PathoEcology] stage=" in line:
            current = line.rsplit("stage=", 1)[-1].strip()
        elif "[PathoEcology] stage:" in line:
            candidate = line.rsplit("stage:", 1)[-1].strip()
            if candidate in _internal_stage_ids() or candidate in _public_stage_ids():
                current = candidate
    if current in _internal_stage_ids():
        return current
    if current in _public_stage_ids():
        for row in PUBLIC_STAGE_SPEC:
            if row["id"] == current:
                return _internal_stage_id(row)
    lowered = text.lower()
    if (
        "retrieving patches:" in lowered
        or "computing patches" in lowered
        or "start extracting patches" in lowered
    ):
        return "cellvit"
    if "conch_features.py" in lowered or ("conch" in lowered and "embedding" in lowered):
        return "conch"
    if "gigapath_features.py" in lowered or "gigapath" in lowered:
        return "gigapath"
    if "tissue_roles.py" in lowered or "zeroshot" in lowered:
        return "morphology"
    if "build_case.py" in lowered or "sample_reports_" in lowered:
        return "mechanism"
    if "vqa/cli.py" in lowered or "default_answer" in lowered:
        return "vqa"
    return None


def _infer_stage_percent_from_text(text: str) -> int | None:
    matches = re.findall("(\\d{1,3})%\\|", text)
    if not matches:
        matches = re.findall("\\b(\\d{1,3})%\\b", text)
    if not matches:
        return None
    value = max(0, min(100, int(matches[-1])))
    return value


def _public_outputs(run: dict[str, object]) -> dict[str, object]:
    run_dir = Path(str(run.get("run_dir") or ""))
    online_dir = run_dir / "online_inference"
    manifest = _read_json(online_dir / "online_inference_manifest.json")
    vqa = _read_json(online_dir / "vqa" / "default_answer.json")
    bundle = _read_json(online_dir / "case_bundle.json")
    if isinstance(bundle, dict) and bundle.get("txgame_uri"):
        return _formal_outputs(bundle, online_dir, vqa)
    report_files = sorted((online_dir / "mechanism").glob("sample_reports_*.json"))
    report = _read_json(report_files[0]) if report_files else None
    first_report = None
    if isinstance(report, list) and report:
        first_report = report[0] if isinstance(report[0], dict) else None
    elif isinstance(report, dict):
        first_report = report
    mechanism = first_report.get("mechanism") if isinstance(first_report, dict) else {}
    tx_dir = next(iter(sorted((online_dir / "mechanism").glob("therapeutics_outputs_*"))), None)
    tx_counts = _therapeutic_counts(tx_dir) if tx_dir else {}
    tx_preview = _therapeutic_preview(tx_dir) if tx_dir else {"targets": [], "drugs": []}
    final_summary = _integrated_mechanism_summary(first_report, tx_counts)
    top_game_pathways = _top_game_pathways(mechanism if isinstance(mechanism, dict) else {})
    top_axes = []
    if isinstance(mechanism, dict):
        for item in mechanism.get("top_axes") or []:
            if isinstance(item, dict):
                top_axes.append(
                    {
                        "axis_id": item.get("id") or item.get("axis_id"),
                        "label": item.get("label")
                        or item.get("axis_label")
                        or item.get("id")
                        or item.get("axis_id"),
                        "score": item.get("score"),
                    }
                )
    return {
        "manifest_ready": manifest is not None,
        "report_ready": first_report is not None,
        "vqa_ready": vqa is not None,
        "summary_source": "game_txgame_integrated_report" if final_summary else None,
        "final_mechanism_summary": final_summary,
        "top_game_pathways": top_game_pathways,
        "top_axes": top_axes[:5],
        "vqa_short_answer": vqa.get("short_answer") if isinstance(vqa, dict) else None,
        "vqa_grounded_answer": vqa.get("grounded_answer") if isinstance(vqa, dict) else None,
        "vqa_answerability": vqa.get("answerability") if isinstance(vqa, dict) else None,
        "txgame_ready": bool(tx_counts),
        "txgame_counts": tx_counts,
        "txgame_top_targets": tx_preview.get("targets", []),
        "txgame_top_drugs": tx_preview.get("drugs", []),
        "txgame_contextual_drug_links": tx_preview.get("contextual_drug_links", []),
    }


def _formal_outputs(bundle: dict, online_dir: Path, vqa: object) -> dict[str, object]:
    payload = _read_json(Path(bundle["txgame_uri"])) or {}
    tx = payload.get("therapeutic_hypotheses", {})
    state = payload.get("ecological_state", {}).get("pcep_state", {})
    targets = tx.get("target_hypotheses", [])
    drugs = tx.get("eligible_drug_hypotheses", [])
    report = _read_json(Path(bundle.get("report_uri") or online_dir / "formal/report.json"))
    (axes, pathways) = ([], [])
    source = bundle.get("mechanism_outputs_uri")
    if source and Path(source).is_file():
        frame = pd.read_parquet(source)
        if len(frame) == 1:
            row = frame.iloc[0]
            scores = row.get("term_scores", {})
            if isinstance(scores, dict):
                from vqa.evidence.term_names import term_name

                pathways = [
                    dict(
                        pathway_id=t,
                        pathway_label=term_name(t),
                        global_score=float(v),
                        ecology_state="H&E-inferred pathway activity",
                        source="canonical_upstream.term_scores",
                    )
                    for (t, v) in sorted(scores.items(), key=lambda item: -float(item[1]))[:5]
                ]
            for a in row.get("top_axes", []):
                if isinstance(a, dict):
                    axes.append(
                        dict(
                            axis_id=a.get("id"),
                            label=a.get("label") or a.get("id"),
                            score=a.get("score"),
                        )
                    )
    counts = dict(
        candidate_targets=tx.get("candidate_target_count", len(targets)),
        evidence_chains=tx.get("base_evidence_chain_count", 0),
        reportable_drug_hypotheses=len(drugs),
        optional_drugs=len(drugs),
        contextual_drug_links=0,
    )
    dominant = state.get("dominant_pceps", [])
    summary = ["H&E-inferred pathway and spatial evidence are available."]
    if pathways:
        summary.append(
            (
                f"Leading pathway: {pathways[0]['pathway_label']} (score "
                f"{pathways[0]['global_score']:.3g})."
            )
        )
    if dominant:
        summary.append(
            f"Largest absolute PCEP coordinate: {dominant[0]['pcep']} ({dominant[0]['score']:.3g})."
        )
    summary.append(
        (
            f"Target and drug evidence: {counts['candidate_targets']} candidate targets, "
            f"{counts['evidence_chains']} evidence chains, {len(drugs)} reportable "
            "drug hypotheses."
        )
    )
    return dict(
        manifest_ready=True,
        report_ready=isinstance(report, dict),
        vqa_ready=isinstance(vqa, dict),
        summary_source="canonical_pathway_pcep_and_cached_target_evidence",
        final_mechanism_summary=" ".join(summary),
        top_game_pathways=pathways,
        top_axes=axes[:5],
        vqa_short_answer=vqa.get("short_answer") or vqa.get("answer")
        if isinstance(vqa, dict)
        else None,
        vqa_answerability=vqa.get("answerability") if isinstance(vqa, dict) else None,
        txgame_ready=bool(payload),
        txgame_counts=counts,
        txgame_top_targets=[
            dict(gene_symbol=h["target"], score=h.get("final_target_score")) for h in targets[:6]
        ],
        txgame_top_drugs=[
            dict(
                drug_name=h.get("drug"),
                gene_symbol=h.get("target"),
                score=h.get("ecology_target_relevance"),
            )
            for h in drugs[:6]
        ],
        txgame_contextual_drug_links=[],
    )


def _integrated_mechanism_summary(report: object, tx_counts: dict[str, int]) -> str | None:
    if not isinstance(report, dict):
        return None
    mechanism = report.get("mechanism") if isinstance(report.get("mechanism"), dict) else {}
    therapeutics = (
        report.get("therapeutics") if isinstance(report.get("therapeutics"), dict) else {}
    )
    if not mechanism:
        return None
    game = (
        mechanism.get("game_solver_diagnostics")
        if isinstance(mechanism.get("game_solver_diagnostics"), dict)
        else {}
    )
    pathways = _top_game_pathways(mechanism)
    ecology = (
        mechanism.get("ecology_summary")
        if isinstance(mechanism.get("ecology_summary"), dict)
        else {}
    )
    parts = []
    if game:
        status = game.get("status") or ("converged" if game.get("converged") else "reported")
        eligible = game.get("n_game_eligible_pathways") or game.get("n_attributed_pathways")
        residual = game.get("best_response_residual_max")
        solver_bits = [f"game solver {status}"]
        if eligible is not None:
            solver_bits.append(f"{eligible} game-eligible pathways")
        if residual is not None:
            solver_bits.append(f"max residual {float(residual):.3g}")
        parts.append("; ".join(solver_bits) + ".")
    if pathways:
        top = pathways[0]
        label = top.get("pathway_label") or top.get("pathway_id") or "top pathway"
        role = top.get("dominant_role") or "unassigned role"
        state = (
            top.get("ecology_state") or top.get("pathway_context") or "available ecology context"
        )
        confidence = top.get("evidence_confidence")
        score = top.get("global_score")
        score_text = _format_optional_score(confidence, "evidence confidence")
        if not score_text:
            score_text = _format_optional_score(score, "global score")
        parts.append(f"Leading mechanism: {label} ({role}, {state}{score_text}).")
        if len(pathways) > 1:
            names = [
                str(row.get("pathway_label") or row.get("pathway_id")) for row in pathways[1:3]
            ]
            parts.append("Other game-attributed mechanisms: " + "; ".join(names) + ".")
    interaction = ecology.get("dominant_interaction_mode") or ecology.get("dominant_motif")
    if interaction:
        parts.append(f"Spatial ecology: {interaction}.")
    target_count = tx_counts.get("candidate_targets")
    drug_count = tx_counts.get("optional_drugs")
    chain_count = tx_counts.get("evidence_chains")
    if target_count is None:
        targets = (
            therapeutics.get("targets") if isinstance(therapeutics.get("targets"), list) else []
        )
        target_count = len(targets)
    if drug_count is None:
        drugs = therapeutics.get("drugs") if isinstance(therapeutics.get("drugs"), list) else []
        drug_count = len(drugs)
    if chain_count is None:
        chains = (
            therapeutics.get("evidence_chains")
            if isinstance(therapeutics.get("evidence_chains"), list)
            else []
        )
        chain_count = len(chains)
    if any((value for value in (target_count, drug_count, chain_count))):
        parts.append(
            (
                f"Target and drug evidence: {target_count or 0} targets, {drug_count or 0} drug "
                f"links, {chain_count or 0} chains."
            )
        )
    return " ".join(parts)


def _top_game_pathways(mechanism: dict[str, object]) -> list[dict[str, object]]:
    rows = mechanism.get("conflict_synergy") if isinstance(mechanism, dict) else None
    if not isinstance(rows, list):
        rows = mechanism.get("pathway_role_matrix") if isinstance(mechanism, dict) else None
    out: list[dict[str, object]] = []
    if not isinstance(rows, list):
        return out
    for row in rows:
        if not isinstance(row, dict):
            continue
        out.append(
            {
                "pathway_id": row.get("pathway_id") or row.get("term_id"),
                "pathway_label": row.get("pathway_label")
                or row.get("term_label")
                or row.get("pathway_id")
                or row.get("term_id"),
                "dominant_role": row.get("dominant_role"),
                "ecology_state": row.get("ecology_state"),
                "evidence_confidence": row.get("evidence_confidence"),
                "global_score": row.get("global_score"),
            }
        )
    return out[:5]


def _format_optional_score(value: object, label: str) -> str:
    try:
        return f" ({label} {float(value):.3f})"
    except Exception:
        return ""


def _read_json(path: Path) -> object | None:
    try:
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _stage_output_exists(online_dir: Path, stage_id: str) -> bool:
    if stage_id == "cellvit":
        patch_root = online_dir / "cellvit_patches"
        return any(patch_root.glob("*/patches/*.png"))
    if stage_id == "conch":
        return any((online_dir / "conch_npz").glob("*.npz"))
    if stage_id == "gigapath":
        return any((online_dir / "gigapath_npz").glob("*.npz"))
    if stage_id == "morphology":
        return (online_dir / "conch_patch_predictions.npz").exists()
    if stage_id == "mechanism":
        return any((online_dir / "mechanism").glob("sample_reports_*.json"))
    if stage_id == "vqa":
        return (online_dir / "vqa" / "default_answer.json").exists()
    return False


def _therapeutic_counts(tx_dir: Path | None) -> dict[str, int]:
    if tx_dir is None or not tx_dir.exists():
        return {}
    mapping = {
        "candidate_targets": tx_dir / "candidate_target_features.parquet",
        "optional_drugs": tx_dir / "candidate_target_drugs.parquet",
        "evidence_chains": tx_dir / "sample_tx_evidence_chains.parquet",
    }
    out: dict[str, int] = {}
    for key, path in mapping.items():
        if not path.exists():
            continue
        try:
            out[key] = int(pd.read_parquet(path).shape[0])
        except Exception:
            continue
    drug_path = tx_dir / "candidate_target_drugs.parquet"
    if drug_path.exists():
        try:
            drug_df = pd.read_parquet(drug_path)
            reportable = drug_df[drug_df.apply(_is_reportable_drug_row, axis=1)]
            out["reportable_drug_hypotheses"] = int(reportable.shape[0])
            out["contextual_drug_links"] = int(drug_df.shape[0] - reportable.shape[0])
        except Exception:
            pass
    return out


def _therapeutic_preview(tx_dir: Path | None) -> dict[str, list[dict[str, object]]]:
    if tx_dir is None or not tx_dir.exists():
        return {"targets": [], "drugs": []}
    targets: list[dict[str, object]] = []
    drugs: list[dict[str, object]] = []
    contextual_links: list[dict[str, object]] = []
    target_path = tx_dir / "candidate_target_features.parquet"
    drug_path = tx_dir / "candidate_target_drugs.parquet"
    if target_path.exists():
        try:
            df = pd.read_parquet(target_path)
            sort_cols = [
                col
                for col in ["final_target_score", "overall_confidence", "mechanism_confidence"]
                if col in df.columns
            ]
            if sort_cols:
                df = df.sort_values(sort_cols, ascending=False)
            for _, row in df.head(6).iterrows():
                targets.append(
                    {
                        "gene_symbol": row.get("gene_symbol"),
                        "score": _safe_float(row.get("final_target_score")),
                        "mechanism_confidence": _safe_float(row.get("mechanism_confidence")),
                        "overall_confidence": _safe_float(row.get("overall_confidence")),
                    }
                )
        except Exception:
            targets = []
    if drug_path.exists():
        try:
            df = pd.read_parquet(drug_path)
            sort_cols = [
                col
                for col in ["drug_score", "overall_confidence", "final_target_score"]
                if col in df.columns
            ]
            if sort_cols:
                df = df.sort_values(sort_cols, ascending=False)
            for _, row in df.head(12).iterrows():
                item = {
                    "drug_name": row.get("drug_name"),
                    "gene_symbol": row.get("gene_symbol"),
                    "score": _safe_float(row.get("drug_score")),
                    "evidence_tier": row.get("evidence_tier"),
                    "reportable_status": row.get("reportable_status"),
                    "clinical_confidence": _safe_float(row.get("clinical_confidence")),
                    "overall_confidence": _safe_float(row.get("overall_confidence")),
                }
                if _is_reportable_drug_row(row):
                    drugs.append(item)
                else:
                    contextual_links.append(item)
        except Exception:
            drugs = []
            contextual_links = []
    return {"targets": targets, "drugs": drugs[:6], "contextual_drug_links": contextual_links[:6]}


def _safe_float(value: object) -> float | None:
    try:
        if pd.isna(value):
            return None
        return float(value)
    except Exception:
        return None


def _is_reportable_drug_row(row: object) -> bool:
    try:
        status = str(row.get("reportable_status") or "").lower()
        tier = str(row.get("evidence_tier") or "").lower()
        clinical_confidence = float(row.get("clinical_confidence") or 0.0)
        name = str(row.get("drug_name") or "")
    except Exception:
        return False
    if status in {"contextual_only", "not_reportable", "none", "nan", ""}:
        return False
    if tier in {"tier 4", "tier4", "preclinical_or_translational", ""} and clinical_confidence <= 0:
        return False
    if name.endswith("+") or name.upper() in {"ZN2+", "CD2+", "MG2+", "CA2+"}:
        return False
    return True
