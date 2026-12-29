import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path(os.environ["PATHOECO_VQA_RUNTIME_CONFIG"])


def load_runtime_config():
    value = json.loads(CONFIG.read_text())
    if value.get("schema") != "pathoecology_vqa_runtime_v1":
        raise ValueError("VQA_RUNTIME_SCHEMA_MISMATCH")
    model = Path(value["model_path"]).resolve()
    lock = Path(value["integrity_lock"])
    lock = lock if lock.is_absolute() else ROOT / lock
    identity = json.loads(lock.read_text())
    if (
        not identity.get("passed")
        or Path(identity["model"]).resolve() != model
        or identity.get("official_revision") != value["official_revision"]
    ):
        raise ValueError("VQA_RUNTIME_CHECKPOINT_IDENTITY_MISMATCH")
    return {**value, "model_path": str(model), "integrity_lock": str(lock.resolve())}


def model_settings():
    runtime = load_runtime_config()
    selected = os.environ.get("PATHOECO_VQA_MODEL_NAME") or runtime["model_path"]
    if selected in [runtime["model_path"], *runtime.get("model_aliases", [])]:
        return (runtime["model_path"], runtime["integrity_lock"])
    lock = os.environ.get("PATHOECO_VQA_MODEL_INTEGRITY_LOCK")
    if not lock:
        raise ValueError("VQA_MODEL_OVERRIDE_REQUIRES_INTEGRITY_LOCK")
    return (selected, lock)
