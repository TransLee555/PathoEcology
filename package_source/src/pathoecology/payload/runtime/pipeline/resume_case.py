import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(".recovery.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    run.relative_to(Path(os.environ["PATHOECO_DATA_ROOT"]) / "runs")
    out = run / "online_inference"
    inputs = json.loads((run / "run_inputs.json").read_text())
    status = json.loads((run / "status.json").read_text())
    manifest_path = out / "online_inference_manifest.json"
    progress = json.loads(manifest_path.read_text())
    formal = out / "formal"
    core = json.loads((formal / "formal_core_provenance.json").read_text())
    pcep = json.loads((formal / "online_pcep_state.json").read_text())
    from pipeline.resources import asset_path

    if core.get("upstream_checkpoint_sha256") != sha(Path(asset_path("pathway_checkpoint"))):
        raise ValueError("Re-run case with the current joint predictor")
    if core.get("core_status") != "ok" or pcep.get("pcep_status") != "ok":
        raise ValueError("Complete cached inference is required for finalization-only resume")
    if (
        pcep["sample_id"] != inputs["case_id"]
        or pcep["sample_id"] != Path(inputs["slide_path"]).stem
    ):
        raise ValueError("Cached case identity mismatch")
    for name in ("cellvit", "conch", "gigapath", "morphology"):
        if progress["stages"].get(name, {}).get("status") != "ok":
            raise ValueError(f"Cached prerequisite is not completed: {name}")
    for path, expected in core["input_hashes"].items():
        if sha(path) != expected:
            raise ValueError(f"Cached feature hash mismatch: {Path(path).name}")
    if sha(formal / "formal_core_output.npz") != core["core_output_sha256"]:
        raise ValueError("Cached auxiliary core hash mismatch")
    if sha(pcep["source_B"]) != pcep["source_B_sha256"]:
        raise ValueError("Cached B hash mismatch")
    upstream = formal / "canonical_upstream"
    execution = json.loads((upstream / "validated_execution.json").read_text())
    for path, expected in execution["output_hashes"].items():
        if sha(path) != expected:
            raise ValueError(f"Cached upstream hash mismatch: {Path(path).name}")
    artifact_manifest = json.loads(
        (upstream / "sample_mechanism_export_manifest_online.json").read_text()
    )
    base = formal / "base_therapeutics"
    names = [
        "candidate_target_features.parquet",
        "candidate_target_drugs.parquet",
        "sample_tx_evidence_chains.parquet",
        "term_gene_expansion.parquet",
        "therapeutic_hypothesis.jsonl",
    ]
    frozen = {
        str(path): sha(path)
        for path in [
            *map(Path, core["input_hashes"]),
            formal / "formal_core_output.npz",
            formal / "canonical_B_input.npz",
            formal / "online_pcep_state.json",
            *[base / name for name in names],
        ]
    }
    backup = run / f"recovery_{time.time_ns()}"
    backup.mkdir()
    save(backup / "status.before.json", status)
    save(backup / "manifest.before.json", progress)
    save(backup / "cached_input_hashes.json", frozen)
    for name in ("exit_code.txt", "finished_at.txt"):
        path = run / name
        if path.exists():
            path.replace(backup / name)
    status.update(
        status="running",
        pid=os.getpid(),
        resumed_at=int(time.time()),
        recovery="verified_cached_finalization_only",
        cancer_type=pcep["cancer_type"],
    )
    status.pop("exit_code", None)
    status.pop("finished_at", None)
    save(run / "status.json", status)
    progress.pop("failed_at", None)
    progress["stages"]["mechanism"].update(status="running", resumed_at=int(time.time()))
    progress["stages"]["mechanism"].pop("error_reason", None)
    save(manifest_path, progress)
    try:
        from pipeline.build_case import FORMAL_ROOT, finalize_case

        result = finalize_case(
            out=formal,
            formal_root=FORMAL_ROOT,
            manifest=artifact_manifest,
            wsi=Path(inputs["slide_path"]),
            patch_dir=out / "cellvit_patches" / Path(inputs["slide_path"]).stem,
            base_dir=base,
        )
        if result["spatial"]["spatial_acceptance_status"] != "ok":
            raise ValueError("Spatial acceptance did not pass")
        progress["stages"]["mechanism"].update(status="ok", finished_at=int(time.time()))
        progress["stages"]["vqa"] = dict(
            status="running", started_at=int(time.time()), path=str(out / "vqa/default_answer.json")
        )
        save(manifest_path, progress)
        from vqa.interactive_engine import answer_case_bundle

        answer = answer_case_bundle(
            out / "case_bundle.json",
            "What mechanism evidence is available for this slide?",
            use_llm_planner=False,
        )
        (out / "vqa").mkdir(exist_ok=True)
        save(out / "vqa/default_answer.json", answer)
        if any((sha(path) != expected for (path, expected) in frozen.items())):
            raise ValueError("A frozen cached input changed during finalization")
        progress["stages"]["vqa"].update(status="ok", finished_at=int(time.time()))
        progress.update(completed_at=int(time.time()), updated_at=int(time.time()))
        status.update(status="completed", exit_code=0, finished_at=int(time.time()))
        save(
            backup / "RESULT.json",
            dict(
                status="PASS",
                cached_inputs_unchanged=True,
                spatial=result["spatial"]["spatial_acceptance_status"],
                bundle=result["bundle"],
                answerability=answer.get("answerability"),
            ),
        )
    except Exception as exc:
        status.update(status="failed", exit_code=1, finished_at=int(time.time()))
        stage = (
            "vqa" if progress["stages"].get("vqa", {}).get("status") == "running" else "mechanism"
        )
        progress["stages"][stage].update(
            status="failed", error_reason=str(exc), finished_at=int(time.time())
        )
        save(backup / "ERROR.json", dict(type=type(exc).__name__, message=str(exc)))
        raise
    finally:
        save(manifest_path, progress)
        save(run / "status.json", status)
        (run / "exit_code.txt").write_text(str(status["exit_code"]) + "\n")
        (run / "finished_at.txt").write_text(str(status["finished_at"]) + "\n")
    print("CACHED_RECOVERY_COMPLETE: original run retained; no inference rerun", flush=True)


if __name__ == "__main__":
    main()
