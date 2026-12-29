from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if __package__:
    from .resources import asset_path
else:
    sys.path.insert(0, str(REPO_ROOT))
    from pipeline.resources import asset_path

CELLVIT_PYTHON = Path(asset_path("python_cellvit"))
ANALYSIS_PYTHON = Path(asset_path("python_analysis"))
GIGAPATH_PYTHON = Path(asset_path("python_gigapath"))
CELLVIT_MAIN = Path(asset_path("cellvit_script"))
CONCH_ROOT = Path(asset_path("conch_root"))
DEFAULT_CHECKPOINT = Path(asset_path("formal_core_checkpoint"))
DEFAULT_TERM_IDS = REPO_ROOT / "configs/datasets/panel_pancancer.txt"
DEFAULT_TERM2AXIS = REPO_ROOT / "configs/datasets/panel_pancancer_curated_axis_incidence.parquet"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze a whole-slide image and build its case report and evidence atlas."
    )
    parser.add_argument("--wsi-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--case-id", type=str, default="")
    parser.add_argument("--patch-root", type=Path, default=None)
    parser.add_argument("--conch-dir", type=Path, default=None)
    parser.add_argument("--gigapath-dir", type=Path, default=None)
    parser.add_argument("--cellvit-python", type=Path, default=CELLVIT_PYTHON)
    parser.add_argument("--analysis-python", type=Path, default=ANALYSIS_PYTHON)
    parser.add_argument("--gigapath-python", type=Path, default=GIGAPATH_PYTHON)
    parser.add_argument("--cellvit-main", type=Path, default=CELLVIT_MAIN)
    parser.add_argument("--conch-root", type=Path, default=CONCH_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--term-id-file", type=Path, default=DEFAULT_TERM_IDS)
    parser.add_argument("--term2axis-path", type=Path, default=DEFAULT_TERM2AXIS)
    parser.add_argument(
        "--cancer-type", choices=["Bowel", "Kidney", "Breast", "Lung"], required=True
    )
    parser.add_argument("--cancer-type-id", type=int, required=True)
    parser.add_argument("--mechanism-device", type=str, default="cuda:0")
    parser.add_argument("--conch-device", type=str, default="cuda:0")
    parser.add_argument("--gigapath-device", type=str, default="cuda:0")
    parser.add_argument("--patch-size", type=int, default=512)
    parser.add_argument("--patch-overlap", type=float, default=6.25)
    parser.add_argument("--target-mag", type=float, default=20)
    parser.add_argument("--cellvit-processes", type=int, default=4)
    parser.add_argument("--min-intersection-ratio", type=float, default=0.05)
    parser.add_argument("--conch-batch-size", type=int, default=256)
    parser.add_argument("--gigapath-batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument(
        "--max-patches-feature",
        type=int,
        default=0,
        help="Limit patches during feature extraction only; 0 means all.",
    )
    parser.add_argument(
        "--max-patches-mechanism",
        type=int,
        default=0,
        help="Limit patches during mechanism inference only; 0 means all.",
    )
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--skip-existing", action="store_true", default=True)
    parser.add_argument(
        "--force", action="store_true", help="Rerun stages even if expected outputs already exist."
    )
    parser.add_argument(
        "--start-at",
        choices=["cellvit", "conch", "gigapath", "morphology", "mechanism", "vqa"],
        default="cellvit",
    )
    parser.add_argument(
        "--stop-after",
        choices=["cellvit", "conch", "gigapath", "morphology", "mechanism", "vqa"],
        default="vqa",
    )
    parser.add_argument(
        "--vqa-question", type=str, default="What mechanism evidence is available for this slide?"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    for name in ("conch_device", "gigapath_device", "mechanism_device"):
        requested = getattr(args, name)
        if requested.startswith("cuda"):
            if requested not in {"cuda", "cuda:0"}:
                raise ValueError(
                    (
                        f"{name}: physical GPU1 is logical cuda:0 under CUDA_VISIBLE_DEVICES=1; "
                        f"got {requested}"
                    )
                )
            setattr(args, name, "cuda:0")
    if {"Bowel": 0, "Kidney": 1, "Breast": 2, "Lung": 3}.get(
        args.cancer_type
    ) != args.cancer_type_id:
        raise ValueError("Explicit cancer context and canonical cancer_type_id do not match")
    wsi_path = args.wsi_path.expanduser().resolve()
    if not wsi_path.exists():
        raise FileNotFoundError(f"WSI not found: {wsi_path}")
    for path, label in [
        (args.cellvit_python, "CellViT Python"),
        (args.analysis_python, "analysis Python"),
        (args.gigapath_python, "GigaPath Python"),
        (args.cellvit_main, "CellViT main"),
        (args.checkpoint, "checkpoint"),
        (args.term_id_file, "term id file"),
        (args.term2axis_path, "term2axis path"),
    ]:
        if not Path(path).exists():
            raise FileNotFoundError(f"{label} not found: {path}")
    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["PATHOECO_STAGE_LOG_DIR"] = str(out_dir / "stage_logs")
    case_id = _safe_case_id(args.case_id or wsi_path.stem)
    patch_root = (
        args.patch_root.expanduser().resolve() if args.patch_root else out_dir / "cellvit_patches"
    )
    conch_dir = args.conch_dir.expanduser().resolve() if args.conch_dir else out_dir / "conch_npz"
    gigapath_dir = (
        args.gigapath_dir.expanduser().resolve() if args.gigapath_dir else out_dir / "gigapath_npz"
    )
    staged_conch_dir = out_dir / "staged_conch_npz"
    mechanism_dir = out_dir / "formal"
    vqa_dir = out_dir / "vqa"
    cellvit_config = out_dir / "cellvit_preprocessing.yaml"
    conch_morphology_npz = out_dir / "conch_patch_predictions.npz"
    manifest_path = out_dir / "online_inference_manifest.json"
    stage_order = ["cellvit", "conch", "gigapath", "morphology", "mechanism", "vqa"]
    start_index = stage_order.index(args.start_at)
    stop_index = stage_order.index(args.stop_after)
    if stop_index < start_index:
        raise ValueError("--stop-after must be the same as or later than --start-at")
    selected = set(stage_order[start_index : stop_index + 1])
    manifest: dict[str, Any] = (
        _read_manifest(manifest_path) if manifest_path.exists() and (not args.force) else {}
    )
    if manifest.get("wsi_path") not in (None, str(wsi_path)):
        raise ValueError("Cannot resume a run belonging to a different WSI")
    manifest.pop("completed_at", None)
    if not isinstance(manifest.get("stages"), dict):
        manifest["stages"] = {}
    manifest.update(
        {
            "case_id": case_id,
            "wsi_path": str(wsi_path),
            "output_dir": str(out_dir),
            "created_at": int(manifest.get("created_at") or time.time()),
            "updated_at": int(time.time()),
        }
    )
    _write_manifest(manifest_path, manifest)
    try:
        if "cellvit" in selected:
            _write_cellvit_config(
                args, wsi_path=wsi_path, patch_root=patch_root, config_path=cellvit_config
            )
            sample_patch_dir = patch_root / wsi_path.stem
            if _can_resume(manifest, "cellvit", sample_patch_dir, args):
                print("Reusing validated completed tissue tiling", flush=True)
            else:
                _mark(
                    manifest,
                    "cellvit",
                    "running",
                    path=sample_patch_dir,
                    manifest_path=manifest_path,
                )
                _run(
                    [
                        str(args.cellvit_python),
                        str(args.cellvit_main),
                        "--config",
                        str(cellvit_config),
                    ],
                    stage="cellvit",
                    cwd=REPO_ROOT,
                )
                _mark(manifest, "cellvit", "ok", path=sample_patch_dir, manifest_path=manifest_path)
        if "conch" in selected:
            conch_npz = conch_dir / f"{wsi_path.stem}.npz"
            if _can_resume(manifest, "conch", conch_npz, args):
                print("Reusing validated completed CONCH features", flush=True)
            else:
                _mark(manifest, "conch", "running", path=conch_npz, manifest_path=manifest_path)
                cmd = [
                    str(args.analysis_python),
                    str(REPO_ROOT / "slides/conch_features.py"),
                    "--patch-root",
                    str(patch_root),
                    "--output-dir",
                    str(conch_dir),
                    "--samples",
                    wsi_path.stem,
                    "--device",
                    args.conch_device,
                    "--batch-size",
                    str(args.conch_batch_size),
                    "--num-workers",
                    str(args.num_workers),
                    "--conch-root",
                    str(args.conch_root),
                ]
                if args.max_patches_feature > 0:
                    cmd.extend(["--max-patches", str(args.max_patches_feature)])
                _run(cmd, stage="conch", cwd=REPO_ROOT)
                _validate_output(conch_npz, "conch")
                _mark(manifest, "conch", "ok", path=conch_npz, manifest_path=manifest_path)
        if "gigapath" in selected:
            gigapath_npz = gigapath_dir / f"{wsi_path.stem}.npz"
            if _can_resume(manifest, "gigapath", gigapath_npz, args):
                print("Reusing validated completed GigaPath features", flush=True)
            else:
                _mark(
                    manifest, "gigapath", "running", path=gigapath_npz, manifest_path=manifest_path
                )
                base_cmd = [
                    str(args.gigapath_python),
                    str(REPO_ROOT / "slides/gigapath_features.py"),
                    "--patch-root",
                    str(patch_root),
                    "--output-dir",
                    str(gigapath_dir),
                    "--samples",
                    wsi_path.stem,
                    "--device",
                    args.gigapath_device,
                    "--batch-size",
                    str(args.gigapath_batch_size),
                    "--num-workers",
                    str(args.num_workers),
                ]
                if args.max_patches_feature > 0:
                    base_cmd.extend(["--max-patches", str(args.max_patches_feature)])
                _run(
                    base_cmd,
                    stage="gigapath",
                    cwd=REPO_ROOT,
                    env=_gigapath_env(args.gigapath_python),
                )
                _validate_output(gigapath_npz, "gigapath")
                _mark(manifest, "gigapath", "ok", path=gigapath_npz, manifest_path=manifest_path)
        if "morphology" in selected:
            _stage_single_npz(
                source_dir=conch_dir, staged_dir=staged_conch_dir, sample_id=wsi_path.stem
            )
            if _can_resume(manifest, "morphology", conch_morphology_npz, args):
                print("Reusing validated completed morphology", flush=True)
            else:
                _mark(
                    manifest,
                    "morphology",
                    "running",
                    path=conch_morphology_npz,
                    manifest_path=manifest_path,
                )
                cmd = [
                    str(args.analysis_python),
                    str(REPO_ROOT / "slides/tissue_roles.py"),
                    "--embedding-path",
                    str(staged_conch_dir),
                    "--output-npz",
                    str(conch_morphology_npz),
                    "--device",
                    args.conch_device,
                    "--conch-root",
                    str(args.conch_root),
                ]
                _run(cmd, stage="morphology", cwd=REPO_ROOT)
                _mark(
                    manifest,
                    "morphology",
                    "ok",
                    path=conch_morphology_npz,
                    manifest_path=manifest_path,
                )
        if "mechanism" in selected:
            report_json = out_dir / "case_bundle.json"
            _mark(manifest, "mechanism", "running", path=report_json, manifest_path=manifest_path)
            if args.max_patches_feature or args.max_patches_mechanism:
                raise ValueError(
                    "Formal online inference requires the complete canonical patch input"
                )
            cmd = [
                str(args.analysis_python),
                str(REPO_ROOT / "pipeline/build_case.py"),
                "--gigapath-npz",
                str(gigapath_dir / f"{wsi_path.stem}.npz"),
                "--conch-npz",
                str(conch_dir / f"{wsi_path.stem}.npz"),
                "--morphology-npz",
                str(conch_morphology_npz),
                "--wsi-path",
                str(wsi_path),
                "--output-dir",
                str(mechanism_dir),
                "--patch-dir",
                str(patch_root / wsi_path.stem),
                "--checkpoint",
                str(args.checkpoint),
                "--cancer-type",
                args.cancer_type,
                "--cancer-type-id",
                str(args.cancer_type_id),
                "--device",
                args.mechanism_device,
            ]
            _run(cmd, stage="mechanism", cwd=REPO_ROOT)
            _assert_file_exists(report_json, stage="mechanism")
            _mark(manifest, "mechanism", "ok", path=report_json, manifest_path=manifest_path)
        if "vqa" in selected:
            report_json = out_dir / "case_bundle.json"
            vqa_json = vqa_dir / "default_answer.json"
            if _can_resume(manifest, "vqa", vqa_json, args):
                print("Reusing validated completed VQA", flush=True)
            else:
                _mark(manifest, "vqa", "running", path=vqa_json, manifest_path=manifest_path)
                _run(
                    [
                        str(args.analysis_python),
                        str(REPO_ROOT / "vqa/cli.py"),
                        "--case-bundle-json",
                        str(report_json),
                        "--question",
                        args.vqa_question,
                        "--output-json",
                        str(vqa_json),
                    ],
                    stage="vqa",
                    cwd=REPO_ROOT,
                )
                _mark(manifest, "vqa", "ok", path=vqa_json, manifest_path=manifest_path)
        if all((manifest["stages"].get(s, {}).get("status") == "ok" for s in stage_order)):
            manifest["completed_at"] = int(time.time())
        manifest.pop("failed_at", None)
        manifest["updated_at"] = int(time.time())
        _write_manifest(manifest_path, manifest)
        print(f"Saved online inference manifest: {manifest_path}")
    except Exception as exc:
        running = [
            name
            for (name, row) in manifest.get("stages", {}).items()
            if row.get("status") == "running"
        ]
        if running:
            manifest["stages"][running[-1]]["error_reason"] = str(exc)[:400]
            _mark(
                manifest,
                running[-1],
                "failed",
                path=Path(manifest["stages"][running[-1]].get("path") or out_dir),
                manifest_path=manifest_path,
            )
        manifest["failed_at"] = int(time.time())
        manifest["updated_at"] = int(time.time())
        _write_manifest(manifest_path, manifest)
        raise


def _run(
    cmd: list[str],
    stage: str,
    cwd: Path,
    redact: list[str] | None = None,
    env: dict[str, str] | None = None,
) -> None:
    redact = [x for x in redact or [] if x]
    printable = " ".join((shlex.quote(part) for part in cmd))
    for secret in redact:
        printable = printable.replace(secret, "[REDACTED_TOKEN]")
    child_env = dict(env or os.environ)
    print(f"[PathoEcology] stage={stage}", flush=True)
    print(printable, flush=True)
    log_dir = Path(os.environ["PATHOECO_STAGE_LOG_DIR"])
    log_dir.mkdir(parents=True, exist_ok=True)
    _write_manifest(
        log_dir / f"{stage}.execution.json",
        {
            "command": printable,
            "python": cmd[0],
            "CUDA_VISIBLE_DEVICES": child_env.get("CUDA_VISIBLE_DEVICES"),
            "LD_LIBRARY_PATH": child_env.get("LD_LIBRARY_PATH", ""),
            "started_at": int(time.time()),
        },
    )
    error_line = ""
    with (log_dir / f"{stage}.stderr.log").open("w") as log:
        process = subprocess.Popen(
            cmd, cwd=str(cwd), env=child_env, stderr=subprocess.PIPE, text=True
        )
        assert process.stderr is not None
        for line in process.stderr:
            log.write(line)
            sys.stderr.write(line)
            if "Error:" in line or "Exception:" in line:
                error_line = line.strip()
        process.stderr.close()
        code = process.wait()
    if code:
        reasons = {
            "Formal spatial contract mismatch": "Formal spatial contract mismatch",
            "invalid device ordinal": "CUDA invalid device ordinal",
            "out of memory": "CUDA out of memory",
            "No module named": "missing Python dependency",
            "No such file": "missing input or model artifact",
        }
        reason = next(
            (v for (k, v) in reasons.items() if k in error_line), f"exit code {code}; see stage log"
        )
        raise RuntimeError(f"{stage} failed: {reason}")


def _validate_output(path: Path, stage: str) -> None:
    import numpy as np

    if stage == "cellvit":
        from PIL import Image

        patches = sorted((path / "patches").glob("*.png"))
        metadata = json.loads((path / "patch_metadata.json").read_text())
        if not patches or len(metadata) != len(patches):
            raise ValueError("Patch count does not match tissue metadata")
        for patch in patches:
            with Image.open(patch) as image:
                image.verify()
    elif stage in {"conch", "gigapath"}:
        with np.load(path, allow_pickle=False) as data:
            features = data["embeddings"]
            dim = 512 if stage == "conch" else 1536
            if (
                features.ndim != 2
                or features.shape[1] != dim
                or (not len(features))
                or (not np.isfinite(features).all())
            ):
                raise ValueError(f"Invalid {stage} feature matrix")
            coords = [data[k] for k in ("rows", "cols")]
            if any(
                (
                    x.shape != (len(features),) or not np.isfinite(x).all() or (x < 0).any()
                    for x in coords
                )
            ):
                raise ValueError("Invalid patch coordinates")
            if len(np.unique(np.column_stack(coords), axis=0)) != len(features):
                raise ValueError("Duplicate patch coordinates")
    elif stage == "morphology":
        with np.load(path, allow_pickle=True) as data:
            records = data["records"]
            if not len(records) or not np.isfinite(records["top1_score"]).all():
                raise ValueError("Invalid morphology scores")
            coords = np.column_stack([records["row"], records["col"]])
            if (coords < 0).any() or len(np.unique(coords, axis=0)) != len(records):
                raise ValueError("Invalid morphology coordinates")
    else:
        raise ValueError("Resume requires a stage-specific integrity validator")


def _can_resume(manifest: dict[str, Any], stage: str, path: Path, args: argparse.Namespace) -> bool:
    row = manifest.get("stages", {}).get(stage, {})
    if (
        args.force
        or not args.skip_existing
        or row.get("status") != "ok"
        or (row.get("path") != str(path))
    ):
        return False
    try:
        _validate_output(path, stage)
    except (OSError, ValueError, KeyError):
        return False
    return True


def _assert_file_exists(path: Path, stage: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Stage '{stage}' completed without expected output: {path}")


def _gigapath_env(gigapath_python: Path) -> dict[str, str]:
    env = os.environ.copy()
    env_root = Path(gigapath_python).resolve().parents[1]
    lib_dirs = [
        env_root / "lib",
        env_root / "lib/python3.10/site-packages/nvidia/cudnn/lib",
        env_root / "lib/python3.10/site-packages/torch/lib",
        env_root / "targets/x86_64-linux/lib",
    ]
    existing = env.get("LD_LIBRARY_PATH", "")
    prefix = ":".join((str(path) for path in lib_dirs if path.exists()))
    env["LD_LIBRARY_PATH"] = f"{prefix}:{existing}" if existing else prefix
    return env


def _write_cellvit_config(
    args: argparse.Namespace, wsi_path: Path, patch_root: Path, config_path: Path
) -> None:
    patch_root.mkdir(parents=True, exist_ok=True)
    text = "\n".join(
        [
            f"wsi_paths: {wsi_path}",
            f"output_path: {patch_root}",
            f"patch_size: {args.patch_size}",
            f"patch_overlap: {args.patch_overlap}",
            f"target_mag: {args.target_mag:g}",
            f"processes: {args.cellvit_processes}",
            "overwrite: false",
            "normalize_stains: true",
            f"min_intersection_ratio: {args.min_intersection_ratio}",
            "",
        ]
    )
    config_path.write_text(text, encoding="utf-8")


def _safe_case_id(value: str) -> str:
    safe = "".join((ch if ch.isalnum() or ch in "._-" else "_" for ch in value.strip()))
    return safe.strip("_") or "case"


def _stage_single_npz(source_dir: Path, staged_dir: Path, sample_id: str) -> Path:
    source = source_dir / f"{sample_id}.npz"
    if not source.exists():
        raise FileNotFoundError(f"Expected feature NPZ not found: {source}")
    staged_dir.mkdir(parents=True, exist_ok=True)
    target = staged_dir / source.name
    if target.exists() or target.is_symlink():
        target.unlink()
    try:
        target.symlink_to(source)
    except OSError:
        import shutil

        shutil.copy2(source, target)
    return target


def _mark(
    manifest: dict[str, Any], stage: str, status: str, path: Path, manifest_path: Path | None = None
) -> None:
    now = int(time.time())
    existing = manifest.setdefault("stages", {}).get(stage, {})
    row = {**existing, "status": status, "path": str(path), "updated_at": now}
    if status == "running" and (not row.get("started_at")):
        row["started_at"] = now
    if status in {"running", "ok"}:
        row.pop("error_reason", None)
    if status in {"ok", "skipped_existing", "failed"}:
        row["finished_at"] = now
    manifest["stages"][stage] = row
    manifest["updated_at"] = now
    if manifest_path is not None:
        _write_manifest(manifest_path, manifest)


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _read_manifest(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


if __name__ == "__main__":
    main()
