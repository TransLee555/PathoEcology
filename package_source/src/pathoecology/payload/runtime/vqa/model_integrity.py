import json
from pathlib import Path


def file_identity(path):
    stat = Path(path).stat()
    return {
        key: getattr(stat, key)
        for key in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    }


def validate_model_lock(model_path, lock_path):
    lock = json.loads(Path(lock_path).read_text())
    if not lock.get("passed") or not lock.get("official_revision"):
        raise ValueError("MODEL_INTEGRITY_UNVERIFIED")
    model_path = Path(model_path).resolve()
    if model_path != Path(lock["model"]).resolve():
        raise ValueError("MODEL_INTEGRITY_PATH_MISMATCH")
    names = {row["name"] for row in lock["files"]}
    mandatory = {
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "model.safetensors.index.json",
    }
    index = json.loads((model_path / "model.safetensors.index.json").read_text())
    mandatory.update(index["weight_map"].values())
    if not mandatory <= names:
        raise ValueError("MODEL_INTEGRITY_INCOMPLETE_LOCK")
    for row in lock["files"]:
        if Path(row["name"]).name != row["name"] or not row.get("official_match"):
            raise ValueError("MODEL_INTEGRITY_INVALID_FILE_RECORD")
        if file_identity(model_path / row["name"]) != row["identity"]:
            raise ValueError("MODEL_INTEGRITY_FILE_CHANGED: " + row["name"])
    return {
        "status": "verified_unchanged",
        "official_revision": lock["official_revision"],
        "model": str(model_path),
        "lock": str(Path(lock_path).resolve()),
        "files": len(lock["files"]),
    }
