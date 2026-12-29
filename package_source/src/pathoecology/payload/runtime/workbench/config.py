from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    artifact_root: Path
    slide_root: Path
    upload_root: Path
    run_root: Path
    public_mode: bool
    cors_origins: list[str]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    artifact_root = Path(
        os.environ.get(
            "PATHOECO_ONLINE_ARTIFACT_ROOT",
            str(Path(os.environ.get("PATHOECO_DATA_ROOT", "data")) / "artifacts"),
        )
    )
    slide_root = Path(
        os.environ.get(
            "PATHOECO_ONLINE_SLIDE_ROOT",
            str(Path(os.environ.get("PATHOECO_DATA_ROOT", "data")) / "uploads"),
        )
    )
    upload_root = Path(
        os.environ.get(
            "PATHOECO_ONLINE_UPLOAD_ROOT",
            str(Path(os.environ.get("PATHOECO_DATA_ROOT", "data")) / "uploads"),
        )
    )
    run_root = Path(
        os.environ.get(
            "PATHOECO_ONLINE_RUN_ROOT",
            str(Path(os.environ.get("PATHOECO_DATA_ROOT", "data")) / "runs"),
        )
    )
    cors_raw = os.environ.get(
        "PATHOECO_ONLINE_CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
    )
    public_mode = os.environ.get("PATHOECO_ONLINE_PUBLIC_MODE", "1").lower() not in {
        "0",
        "false",
        "no",
    }
    return Settings(
        artifact_root=artifact_root,
        slide_root=slide_root,
        upload_root=upload_root,
        run_root=run_root,
        public_mode=public_mode,
        cors_origins=[x.strip() for x in cors_raw.split(",") if x.strip()],
    )
