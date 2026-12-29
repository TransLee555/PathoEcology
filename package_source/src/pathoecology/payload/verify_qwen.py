"""Verify the local Qwen files against the model receipt."""

import argparse
import hashlib
import json
from pathlib import Path


def identity(st):
    return {
        k: getattr(st, k) for k in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    }


def verify(model, receipt):
    model = Path(model).resolve()
    rows = []
    for row in receipt["files"]:
        if Path(row["name"]).name != row["name"]:
            raise ValueError("Invalid receipt name")
        path = model / row["name"]
        h = hashlib.sha256()
        before = path.stat()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                h.update(block)
        after = path.stat()
        if identity(before) != identity(after):
            raise ValueError("Model file changed during verification: " + row["name"])
        if h.hexdigest() != row["sha256"]:
            raise ValueError("Pinned SHA256 mismatch: " + row["name"])
        rows.append({**row, "official_match": True, "identity": identity(after)})
    return dict(
        model=str(model), passed=True, official_revision=receipt["official_revision"], files=rows
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output-lock", type=Path, required=True)
    a = p.parse_args()
    receipt = json.loads(Path(__file__).with_name("QWEN_EXPECTED_HASHES.json").read_text())
    value = verify(a.model, receipt)
    a.output_lock.parent.mkdir(parents=True, exist_ok=True)
    temp = a.output_lock.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(a.output_lock)
    print("PASS: all pinned model files verified; local identity lock written.")
