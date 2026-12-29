from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pipeline.resources import asset_path

from workbench.config import get_settings
from workbench.services.slide_registry import SlideRegistry

REPO_ROOT = Path(__file__).resolve().parents[2]
CELLVIT_PYTHON = Path(asset_path("python_cellvit"))
ANALYSIS_PYTHON = Path(asset_path("python_analysis"))
CELLVIT_MAIN = Path(asset_path("cellvit_script"))
CONCH_ROOT = Path(asset_path("conch_root"))
ONLINE_INFERENCE_SCRIPT = Path(
    os.environ.get("PATHOECO_WSI_WORKER", str(REPO_ROOT / "assets" / "configured_wsi_worker"))
)
DEFAULT_CHECKPOINT = Path(asset_path("formal_core_checkpoint"))
DEFAULT_TERM_ID_FILE = REPO_ROOT / "configs" / "datasets" / "panel_pancancer.txt"
DEFAULT_TERM2AXIS = (
    REPO_ROOT / "configs" / "datasets" / "panel_pancancer_curated_axis_incidence.parquet"
)


@dataclass(frozen=True)
class PipelineRequest:
    slide_id: str
    cancer_type: str
    cancer_type_id: int
    case_id: str | None = None
    session_id: str | None = None
    cellvit_config: str | None = None
    patch_root: str | None = None
    conch_embedding_path: str | None = None
    conch_output_npz: str | None = None
    conch_feature_output_dir: str | None = None
    gigapath_feature_output_dir: str | None = None
    device_conch: str = "cuda:0"
    device_gigapath: str = "cuda:0"
    max_patches_mechanism: int = 0
    execute: bool = False

    def __post_init__(self) -> None:
        contexts = {"Bowel": 0, "Kidney": 1, "Breast": 2, "Lung": 3}
        if self.cancer_type not in contexts or contexts[self.cancer_type] != self.cancer_type_id:
            raise ValueError(
                "Explicit cancer context and matching canonical cancer_type_id are required."
            )
        if self.device_conch != "cuda:0" or self.device_gigapath != "cuda:0":
            raise ValueError(
                "CUDA device must be logical cuda:0 within the configured visible GPU."
            )


class PipelineService:
    def __init__(self, run_root: Path | None = None) -> None:
        self.run_root = run_root or get_settings().run_root

    def get_spec(self) -> dict[str, Any]:
        return {
            "pipeline": "wsi_to_pathoecology_online",
            "stages": [
                {
                    "id": "tissue_tiling",
                    "label": "Tissue tiling",
                    "runtime": "analysis",
                    "purpose": "Prepare high-resolution tissue regions from the uploaded WSI.",
                },
                {
                    "id": "patch_feature_extraction",
                    "label": "Morphology feature extraction",
                    "runtime": "analysis",
                    "purpose": "Extract patch-level morphology features for downstream interpretation.",
                },
                {
                    "id": "slide_feature_extraction",
                    "label": "Slide feature extraction",
                    "runtime": "analysis",
                    "purpose": "Extract slide-scale features for mechanism inference.",
                },
                {
                    "id": "tissue_context",
                    "label": "Tissue context annotation",
                    "runtime": "analysis",
                    "purpose": "Assign tissue component context to extracted features.",
                },
                {
                    "id": "mechanism_atlas",
                    "label": "Pathway-axis and spatial atlas",
                    "runtime": "analysis",
                    "purpose": "Map morphology to pathway terms, mechanism axes and spatial evidence.",
                },
                {
                    "id": "bounded_dialogue",
                    "label": "Target and drug evidence",
                    "runtime": "analysis",
                    "purpose": "Prepare therapeutic evidence chains, reporting and evidence-grounded dialogue.",
                },
            ],
            "secret_env": ["FEATURE_EXTRACTOR_TOKEN", "SLIDE_FEATURE_TOKEN"],
            "notes": [
                "HF tokens are never stored in case_bundle.json or command plans.",
                "Set feature extraction access tokens in the shell before execute=true.",
            ],
        }

    def create_run(self, request: PipelineRequest) -> dict[str, Any]:
        from workbench.services.session_runtime import session_work

        with session_work(request.session_id):
            return self._create_run(request)

    def _create_run(self, request: PipelineRequest) -> dict[str, Any]:
        if not ONLINE_INFERENCE_SCRIPT.is_file():
            raise FileNotFoundError(
                (
                    "Configure inference.worker_script with the approved PathoEcology WSI worker "
                    "and its model resources before starting new-slide analysis."
                )
            )
        settings = get_settings()
        slide_path = SlideRegistry().resolve_slide_path(
            request.slide_id, session_id=request.session_id, public=settings.public_mode
        )
        if slide_path is None:
            raise FileNotFoundError("Slide is not available for this session.")
        case_id = request.case_id or self._safe_case_id(request.slide_id)
        if request.execute:
            for previous_path in sorted(
                self.run_root.glob("*/status.json"), key=lambda p: p.stat().st_mtime, reverse=True
            ):
                previous = json.loads(previous_path.read_text())
                if (
                    previous.get("session_id", "") != (request.session_id or "")
                    or previous.get("slide_id") != request.slide_id
                    or previous.get("case_id") != case_id
                ):
                    continue
                state_path = previous_path.parent / "online_inference/formal/online_pcep_state.json"
                context = previous.get("cancer_type")
                if context is None and state_path.exists():
                    context = json.loads(state_path.read_text()).get("cancer_type")
                if context != request.cancer_type:
                    continue
                if previous.get("status") in {"completed", "running", "queued"}:
                    return previous
                if (
                    previous.get("status") == "failed"
                    and state_path.exists()
                    and (state_path.parent / "formal_core_output.npz").exists()
                ):
                    return self._resume_cached_finalization(previous)
        run_id = f"{self._safe_case_id(case_id)}_{int(time.time())}"
        run_dir = self.run_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        commands = self._build_commands(
            request=request, run_dir=run_dir, case_id=case_id, slide_path=slide_path
        )
        plan_path = run_dir / "command_plan.sh"
        plan_path.write_text(self._render_script(commands), encoding="utf-8")
        runner_path = run_dir / "runner.sh"
        runner_path.write_text(
            self._render_runner(plan_path=plan_path, run_dir=run_dir), encoding="utf-8"
        )
        status = {
            "run_id": run_id,
            "case_id": case_id,
            "slide_id": request.slide_id,
            "session_id": request.session_id or "",
            "cancer_type": request.cancer_type,
            "run_dir": str(run_dir),
            "plan_path": str(plan_path),
            "status": "queued" if request.execute else "planned",
            "execute": request.execute,
            "created_at": int(time.time()),
            "commands": commands,
        }
        self._write_status(run_dir, status)
        if request.execute:
            self._try_start_next()
            status = self.get_run(run_id) or status
        return status

    def _resume_cached_finalization(self, status: dict[str, Any]) -> dict[str, Any]:
        run_dir = self.run_root / status["run_id"]
        archive = run_dir / f"retry_{time.time_ns()}"
        archive.mkdir()
        (archive / "status.before.json").write_text(json.dumps(status, indent=2))
        for name in ("exit_code.txt", "finished_at.txt", "stdout.log", "stderr.log"):
            path = run_dir / name
            if path.exists():
                path.replace(archive / name)
        script = Path(os.environ.get("PATHOECO_RESUME_WORKER", ""))
        if not script.is_file():
            raise FileNotFoundError(
                (
                    "Configure inference.resume_worker_script with the approved "
                    "cached-finalization worker."
                )
            )
        commands = [
            {
                "stage": "cached_finalization",
                "command": shlex.join(
                    [str(ANALYSIS_PYTHON), str(script), "--run-dir", str(run_dir)]
                ),
            }
        ]
        plan = run_dir / "resume_cached_plan.sh"
        plan.write_text(self._render_script(commands))
        (run_dir / "runner.sh").write_text(self._render_runner(plan, run_dir))
        status.update(
            status="queued",
            resumed_at=int(time.time()),
            recovery="verified_cached_finalization_only",
        )
        status.pop("exit_code", None)
        status.pop("finished_at", None)
        self._write_status(run_dir, status)
        self._try_start_next()
        return self.get_run(status["run_id"]) or status

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        self._refresh_runs()
        status_path = self.run_root / run_id / "status.json"
        if not status_path.exists():
            return None
        return json.loads(status_path.read_text(encoding="utf-8"))

    def list_runs(self) -> list[dict[str, Any]]:
        self._refresh_runs()
        if not self.run_root.exists():
            return []
        rows = []
        for status_path in sorted(self.run_root.glob("*/status.json"), reverse=True):
            try:
                rows.append(json.loads(status_path.read_text(encoding="utf-8")))
            except Exception:
                continue
        return rows

    def cancel_run(
        self, run_id: str, session_id: str | None = None, *, start_next: bool = True
    ) -> dict[str, Any] | None:
        status_path = self.run_root / run_id / "status.json"
        if not status_path.exists():
            return None
        status = json.loads(status_path.read_text(encoding="utf-8"))
        settings = get_settings()
        if settings.public_mode and status.get("session_id") != (session_id or ""):
            return None
        run_dir = status_path.parent
        current_status = status.get("status")
        if current_status in {"completed", "failed", "canceled"}:
            return status
        pid = status.get("pid")
        if pid and self._pid_alive(pid):
            self._terminate_process_group(int(pid))
        status["status"] = "canceled"
        status["exit_code"] = -15
        status["finished_at"] = int(time.time())
        status["note"] = "Canceled by the browser session."
        (run_dir / "exit_code.txt").write_text("-15\n", encoding="utf-8")
        (run_dir / "finished_at.txt").write_text(f"{int(time.time())}\n", encoding="utf-8")
        self._write_status(run_dir, status)
        if start_next:
            self._try_start_next()
        return status

    def _build_commands(
        self, request: PipelineRequest, run_dir: Path, case_id: str, slide_path: Path
    ) -> list[dict[str, str]]:
        output_dir = run_dir / "online_inference"
        command_parts = [
            shlex.quote(str(ANALYSIS_PYTHON)),
            shlex.quote(str(ONLINE_INFERENCE_SCRIPT)),
            "--wsi-path",
            shlex.quote(str(slide_path)),
            "--output-dir",
            shlex.quote(str(output_dir)),
            "--case-id",
            shlex.quote(case_id),
            "--cancer-type",
            shlex.quote(request.cancer_type),
            "--cancer-type-id",
            str(request.cancer_type_id),
            "--device",
            shlex.quote(request.device_gigapath),
        ]
        if request.max_patches_mechanism > 0:
            command_parts.extend(
                ["--max-patches-mechanism", str(int(request.max_patches_mechanism))]
            )
        commands = [{"stage": "wsi_online_inference", "command": " ".join(command_parts)}]
        metadata = {
            "slide_id": request.slide_id,
            "slide_path": str(slide_path),
            "case_id": case_id,
            "online_inference_dir": str(output_dir),
        }
        (run_dir / "run_inputs.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return commands

    def _refresh_runs(self) -> None:
        if not self.run_root.exists():
            return
        changed = False
        for status_path in sorted(self.run_root.glob("*/status.json")):
            try:
                status = json.loads(status_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if status.get("status") == "running":
                exit_path = status_path.parent / "exit_code.txt"
                if exit_path.exists():
                    try:
                        exit_code = int(exit_path.read_text(encoding="utf-8").strip())
                    except Exception:
                        exit_code = 1
                    status["exit_code"] = exit_code
                    if exit_code == -15 and status.get("status") == "canceled":
                        status["status"] = "canceled"
                    else:
                        status["status"] = "completed" if exit_code == 0 else "failed"
                    status["finished_at"] = int(time.time())
                    self._write_status(status_path.parent, status)
                    changed = True
                elif not self._pid_alive(status.get("pid")):
                    status["status"] = "failed"
                    status["exit_code"] = -1
                    status["finished_at"] = int(time.time())
                    status["note"] = "Runner process disappeared before writing exit_code.txt."
                    self._write_status(status_path.parent, status)
                    changed = True
        if changed or not self._has_running_job():
            self._try_start_next()

    def _try_start_next(self) -> None:
        if self._has_running_job() or not self.run_root.exists():
            return
        queued: list[dict[str, Any]] = []
        for status_path in self.run_root.glob("*/status.json"):
            try:
                status = json.loads(status_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if status.get("status") == "queued":
                queued.append(status)
        if not queued:
            return
        queued.sort(key=lambda row: row.get("created_at") or 0)
        self._start_run(queued[0])

    def _start_run(self, status: dict[str, Any]) -> None:
        run_dir = self.run_root / status["run_id"]
        runner_path = run_dir / "runner.sh"
        process = subprocess.Popen(
            ["bash", str(runner_path)],
            cwd=str(REPO_ROOT),
            env=os.environ.copy(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        status["status"] = "running"
        status["pid"] = process.pid
        status["started_at"] = int(time.time())
        self._write_status(run_dir, status)

    def _has_running_job(self) -> bool:
        if not self.run_root.exists():
            return False
        for status_path in self.run_root.glob("*/status.json"):
            try:
                status = json.loads(status_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if (
                status.get("status") == "running"
                and self._pid_alive(status.get("pid"))
                and (not (status_path.parent / "exit_code.txt").exists())
            ):
                return True
        return False

    @staticmethod
    def _render_script(commands: list[dict[str, str]]) -> str:
        lines = ["#!/usr/bin/env bash", "set -euo pipefail", ""]
        for item in commands:
            lines.append(f"echo '[PathoEcology] stage: {item['stage']}'")
            lines.append(item["command"])
            lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _render_runner(plan_path: Path, run_dir: Path) -> str:
        return "\n".join(
            [
                "#!/usr/bin/env bash",
                "set +e",
                f"date +%s > {shlex.quote(str(run_dir / 'started_at.txt'))}",
                (
                    f"bash {shlex.quote(str(plan_path))} > "
                    f"{shlex.quote(str(run_dir / 'stdout.log'))} 2> "
                    f"{shlex.quote(str(run_dir / 'stderr.log'))}"
                ),
                "code=$?",
                f"""printf '%s\\n' "$code" > {shlex.quote(str(run_dir / "exit_code.txt"))}""",
                f"date +%s > {shlex.quote(str(run_dir / 'finished_at.txt'))}",
                'exit "$code"',
                "",
            ]
        )

    @staticmethod
    def _write_cellvit_config(cellvit_config: Path, slide_path: Path, patch_root: Path) -> None:
        cellvit_config.parent.mkdir(parents=True, exist_ok=True)
        patch_root.mkdir(parents=True, exist_ok=True)
        text = "\n".join(
            [
                f"wsi_paths: {slide_path}",
                f"output_path: {patch_root}",
                "patch_size: 512",
                "patch_overlap: 6.25",
                "target_mag: 20",
                "processes: 4",
                "overwrite: false",
                "normalize_stains: true",
                "min_intersection_ratio: 0.05",
                "",
            ]
        )
        cellvit_config.write_text(text, encoding="utf-8")

    @staticmethod
    def _pid_alive(pid: Any) -> bool:
        if not pid:
            return False
        try:
            os.kill(int(pid), 0)
            return True
        except OSError:
            return False

    @staticmethod
    def _terminate_process_group(pid: int) -> None:
        try:
            os.killpg(pid, signal.SIGTERM)
            time.sleep(0.5)
            os.killpg(pid, 0)
        except ProcessLookupError:
            return
        except OSError:
            return
        try:
            os.killpg(pid, signal.SIGKILL)
        except OSError:
            pass

    @staticmethod
    def _safe_case_id(slide_id: str) -> str:
        return Path(slide_id).stem.replace(" ", "_").replace("/", "_") or "case"

    @staticmethod
    def _write_status(run_dir: Path, status: dict[str, Any]) -> None:
        (run_dir / "status.json").write_text(
            json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8"
        )
