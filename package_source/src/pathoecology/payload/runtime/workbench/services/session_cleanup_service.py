import gc
import json
import shutil
from pathlib import Path

from workbench.config import get_settings
from workbench.services.pipeline_service import PipelineService
from workbench.services.session_runtime import CLOSED_SESSIONS, WORK_LOCK
from workbench.services.slide_registry import SlideRegistry


def _size(path):
    if path.is_symlink():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum((p.stat().st_size for p in path.rglob("*") if p.is_file() and (not p.is_symlink())))


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for x in value.values():
            yield from _strings(x)
    elif isinstance(value, list):
        for x in value:
            yield from _strings(x)


class SessionCleanupService:
    def _plan(self, session_id):
        if not session_id:
            raise ValueError("Missing analysis session")
        settings = get_settings()
        registry = SlideRegistry()
        rows = registry.list_slides()
        owned = [r for r in rows if r.get("session_id") == session_id]
        others = [r for r in rows if r.get("session_id") != session_id]
        run_root = settings.run_root.resolve()
        upload_root = settings.upload_root.resolve()
        runs = []
        other_run_files = set()
        for p in run_root.glob("*/status.json"):
            if p.parent.is_symlink():
                continue
            status = json.loads(p.read_text())
            if status.get("session_id") == session_id:
                if p.parent.resolve().parent != run_root:
                    raise ValueError("Invalid session run directory")
                runs.append((p.parent, status))
            else:
                inputs = p.parent / "run_inputs.json"
                if inputs.is_file():
                    source = json.loads(inputs.read_text()).get("slide_path")
                    if source:
                        other_run_files.add(str(Path(source).resolve()))
        files = set()
        shared = 0
        other_files = {
            str(Path(r.get("path") or r["slide_id"]).resolve()) for r in others
        } | other_run_files
        for row in owned:
            if not row.get("storage_mode", "").startswith("uploaded"):
                continue
            raw = Path(row.get("path") or row["slide_id"])
            path = raw.resolve()
            if raw.is_symlink() or not path.is_relative_to(upload_root) or path == upload_root:
                raise ValueError("Upload path is outside this session’s managed storage")
            if str(path) in other_files:
                shared += 1
            elif path.exists():
                files.add(path)
        chunks = []
        for owner in (upload_root / ".chunks").glob("*/session_owner.json"):
            if owner.parent.is_symlink():
                continue
            if json.loads(owner.read_text()).get("session_id") == session_id:
                if owner.parent.resolve().parent != (upload_root / ".chunks").resolve():
                    raise ValueError("Invalid upload chunk directory")
                chunks.append(owner.parent)
        legacy = []
        spatial_root = settings.run_root.parent / "spatial_artifacts"
        run_paths = {p.resolve() for (p, _) in runs}
        for manifest in spatial_root.glob("*/manifest.json"):
            if manifest.parent.is_symlink():
                continue
            metadata = json.loads(manifest.read_text()).get("metadata", {})
            refs = [
                Path(v.split("#", 1)[0]).resolve() for v in _strings(metadata) if v.startswith("/")
            ]
            owned_ref = any((any((v.is_relative_to(root) for root in run_paths)) for v in refs))
            other_ref = any(
                (
                    v.is_relative_to(run_root)
                    and (not any((v.is_relative_to(root) for root in run_paths)))
                    for v in refs
                )
            )
            if owned_ref and (not other_ref):
                legacy.append(manifest.parent)
        return dict(
            registry=registry,
            rows=rows,
            owned=owned,
            files=files,
            runs=runs,
            chunks=chunks,
            legacy=legacy,
            shared=shared,
            upload_root=upload_root,
        )

    def preview(self, session_id):
        plan = self._plan(session_id)
        return {
            "uploads": len(plan["owned"]),
            "analyses": len(plan["runs"]),
            "partial_uploads": len(plan["chunks"]),
            "spatial_exports": len(plan["legacy"]),
            "bytes": sum((_size(p) for p in plan["files"]))
            + sum((_size(p) for (p, _) in plan["runs"]))
            + sum((_size(p) for p in plan["chunks"] + plan["legacy"])),
            "shared_uploads_preserved": plan["shared"],
            "permanent": True,
        }

    def delete_and_exit(self, session_id):
        if not WORK_LOCK.acquire(blocking=False):
            raise RuntimeError(
                "Question answering or an upload is in progress. Try again when it finishes."
            )
        try:
            plan = self._plan(session_id)
            from vqa import qwen_planner_backend as qwen

            if not qwen._INFERENCE_LOCK.acquire(blocking=False):
                raise RuntimeError("Question answering is busy. Try again when it finishes.")
            try:
                pipeline = PipelineService()
                for folder, status in plan["runs"]:
                    if status.get("status") == "running" and pipeline._pid_alive(status.get("pid")):
                        proc = Path("/proc") / str(int(status["pid"]))
                        cmd = (proc / "cmdline").read_bytes().split(b"\x00")
                        if str(folder / "runner.sh").encode() not in cmd:
                            raise RuntimeError(
                                "The active analysis process could not be verified; no files were deleted."
                            )
                for folder, status in plan["runs"]:
                    pipeline.cancel_run(folder.name, session_id=session_id, start_next=False)
                from workbench.services.web_dialogue_service import _LOCK, _SESSIONS

                with _LOCK:
                    for key in list(_SESSIONS):
                        if key[0] == session_id:
                            del _SESSIONS[key]
                from workbench.services.case_bundle_service import CaseBundleService

                for name in vars(CaseBundleService):
                    cache = getattr(CaseBundleService, name)
                    if name.endswith("CACHE") and isinstance(cache, dict):
                        for key in list(cache):
                            if any((str(root) in str(key) for (root, _) in plan["runs"])):
                                del cache[key]
                from workbench.services.tile_service import _cached_source

                _cached_source.cache_clear()
                for path in plan["files"]:
                    path.unlink(missing_ok=True)
                for folder, _ in plan["runs"]:
                    shutil.rmtree(folder)
                for folder in plan["chunks"] + plan["legacy"]:
                    shutil.rmtree(folder)
                kept = [r for r in plan["rows"] if r.get("session_id") != session_id]
                plan["registry"]._write_rows(kept)
                for path in plan["files"]:
                    parent = path.parent
                    while parent != plan["upload_root"] and parent.is_relative_to(
                        plan["upload_root"]
                    ):
                        try:
                            parent.rmdir()
                        except OSError:
                            break
                        parent = parent.parent
                gc.collect()
                memory = qwen.release_model()
                CLOSED_SESSIONS.add(session_id)
                pipeline._try_start_next()
                return {
                    "deleted": True,
                    "uploads_deleted": len(plan["files"]),
                    "analyses_deleted": len(plan["runs"]),
                    "shared_uploads_preserved": plan["shared"],
                    "session_ended": True,
                    "model_memory": memory,
                }
            finally:
                qwen._INFERENCE_LOCK.release()
        finally:
            WORK_LOCK.release()


def release_question_model(session_id):
    if not session_id:
        raise ValueError("Missing analysis session")
    if not WORK_LOCK.acquire(blocking=False):
        raise RuntimeError("Question answering is busy. Try again when it finishes.")
    try:
        from vqa.qwen_planner_backend import release_model

        return release_model()
    finally:
        WORK_LOCK.release()
