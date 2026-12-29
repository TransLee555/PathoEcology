#!/usr/bin/env python3
"""Start the installed PathoEcology application using local configuration."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent


def verify_release():
    lock_path = BASE / "RUNTIME_MANIFEST.json"
    lock = json.loads(lock_path.read_text())
    for table in ["code_sha256", "required_resources_sha256"]:
        for relative, expected in lock[table].items():
            target = BASE / relative
            if not target.is_file():
                raise ValueError("RELEASE_COMPONENT_MISSING: " + relative)
            if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
                raise ValueError("RELEASE_COMPONENT_VERSION_MISMATCH: " + relative)
    return lock


def configure(path):
    lock = verify_release()
    for name, module in tuple(sys.modules.items()):
        if name.split(".")[0] not in {"vqa", "therapeutics", "pipeline"}:
            continue
        origin = getattr(module, "__file__", None)
        if origin and not Path(origin).resolve().is_relative_to(BASE / "runtime"):
            raise ValueError("RELEASE_IMPORT_SOURCE_MISMATCH: " + name)
    policy = os.environ.get("PATHOECO_VQA_EXECUTION_POLICY", lock["execution_policy"])
    if policy != lock["execution_policy"]:
        raise ValueError("RELEASE_EXECUTION_POLICY_MISMATCH: " + policy)
    os.environ["PATHOECO_VQA_EXECUTION_POLICY"] = lock["execution_policy"]
    os.environ["PATHOECO_RELEASE_RUNTIME_MANIFEST"] = str(BASE / "RUNTIME_MANIFEST.json")
    cfg = json.loads(path.read_text())

    def local(value):
        p = Path(value).expanduser()
        return str(p if p.is_absolute() else BASE / p)

    data = local(cfg["storage"]["root"])
    assets = local(cfg["assets"]["root"])
    for name in ["uploads", "artifacts", "runs"]:
        (Path(data) / name).mkdir(parents=True, exist_ok=True)
    os.environ.update(
        PATHOECO_DATA_ROOT=data,
        PATHOECO_ASSET_ROOT=assets,
        PATHOECO_ONLINE_PUBLIC_MODE="1",
        PATHOECO_ONLINE_ARTIFACT_ROOT=str(Path(data) / "artifacts"),
        PATHOECO_ONLINE_SLIDE_ROOT=str(Path(data) / "uploads"),
        PATHOECO_ONLINE_UPLOAD_ROOT=str(Path(data) / "uploads"),
        PATHOECO_ONLINE_RUN_ROOT=str(Path(data) / "runs"),
        PATHOECO_FORMAL_CASE_BUNDLE_ROOT="",
        PATHOECO_VQA_ROUTER_MODE="semantic_dialogue",
        PATHOECO_VQA_MODEL_NAME=cfg["qwen"]["model_name"],
        PATHOECO_VQA_DEVICE=cfg["qwen"]["device"],
        PATHOECO_VQA_LOCAL_FILES_ONLY="1" if cfg["qwen"]["local_files_only"] else "0",
        CUDA_VISIBLE_DEVICES=str(cfg["gpu"]["visible_devices"]),
    )
    os.environ["PATHOECO_ANSWER_ADAPTER"] = str(Path(assets) / "models" / "answer_adapter")
    paths = {key: local(value) for key, value in cfg.get("resource_paths", {}).items()}
    paths["knowledge_base"] = local(cfg["assets"]["knowledge_base"])
    os.environ["PATHOECO_BIOLOGY_SOURCES"] = local(cfg["assets"]["biology_sources"])
    if cfg["inference"].get("python"):
        paths["python_analysis"] = local(cfg["inference"]["python"])
    if cfg["inference"].get("worker_script"):
        os.environ["PATHOECO_WSI_WORKER"] = local(cfg["inference"]["worker_script"])
    if cfg["inference"].get("resume_worker_script"):
        os.environ["PATHOECO_RESUME_WORKER"] = local(cfg["inference"]["resume_worker_script"])
    runtime_dir = Path(data) / "runtime_config"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    revision = "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8"
    vqa_cfg = {
        "schema": "pathoecology_vqa_runtime_v1",
        "model_path": local(cfg["qwen"]["model_name"]),
        "integrity_lock": local(cfg["qwen"]["integrity_lock"]),
        "official_revision": revision,
        "model_aliases": ["Qwen/Qwen2.5-14B-Instruct"],
    }
    vqa_path = runtime_dir / "vqa_runtime.json"
    vqa_path.write_text(json.dumps(vqa_cfg, indent=2))
    pcep_cfg = {
        "schema": "pathoecology_online_pcep_b8_v1",
        "input": "B_attention_role_pathway",
        "n_components": 8,
        **cfg["pcep"],
    }
    for key in ["model", "pool_checkpoint"]:
        pcep_cfg[key] = local(pcep_cfg[key])
    pcep_path = runtime_dir / "pcep_runtime.json"
    pcep_path.write_text(json.dumps(pcep_cfg, indent=2))
    os.environ["PATHOECO_VQA_RUNTIME_CONFIG"] = str(vqa_path)
    os.environ["PATHOECO_PCEP_RUNTIME_CONFIG"] = str(pcep_path)
    os.environ["PATHOECO_VQA_MODEL_NAME"] = vqa_cfg["model_path"]
    os.environ["PATHOECO_VQA_MODEL_INTEGRITY_LOCK"] = vqa_cfg["integrity_lock"]
    os.environ["PATHOECO_RESOURCE_PATHS_JSON"] = json.dumps(paths)
    sys.path.insert(0, str(BASE / "runtime"))
    return cfg


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=BASE / "config.json")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if sys.version_info[:2] != (3, 10):
        raise SystemExit(
            "This runtime requires Python 3.10. Install that version before continuing."
        )
    if not a.config.is_file():
        raise SystemExit("Copy config.example.json to config.json and set local paths first.")
    cfg = configure(a.config)
    if cfg["server"]["host"] != "127.0.0.1":
        raise SystemExit("Use the workstation loopback interface.")
    from workbench.main import app

    if a.check:
        print(
            (
                "Application imports successfully; configuration is readable. No models or GPU "
                "jobs were started."
            )
        )
        worker = os.environ.get("PATHOECO_WSI_WORKER", "")
        print(
            "WSI worker: "
            + (
                "configured"
                if worker and Path(worker).is_file()
                else "not configured; new-slide analysis is unavailable"
            )
        )
    else:
        import uvicorn

        uvicorn.run(
            app, host=cfg["server"]["host"], port=int(cfg["server"]["port"]), access_log=False
        )
