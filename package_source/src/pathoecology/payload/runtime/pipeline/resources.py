"""Resolve named slide analysis resources from the workstation configuration."""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SLOTS = json.loads((ROOT.parent / "RESOURCE_SLOTS.json").read_text(encoding="utf-8"))


def project_path(relative):
    return str(ROOT / relative)


def asset_path(key):
    paths = json.loads(os.environ.get("PATHOECO_RESOURCE_PATHS_JSON", "{}"))
    slot = SLOTS.get(key, {})
    value = paths.get(key) or paths.get(slot.get("archive_key"))
    if value:
        return str(Path(value).expanduser())
    if key.startswith("python_"):
        return sys.executable
    return str(ROOT.parent / "assets" / "unavailable" / key / slot.get("filename", key))
