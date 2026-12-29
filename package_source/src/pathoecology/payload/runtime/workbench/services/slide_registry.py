from __future__ import annotations

import csv
import hashlib
import re
import shutil
import time
from pathlib import Path
from typing import Any

from fastapi import UploadFile

from workbench.config import get_settings
from workbench.services.session_runtime import guard_session_work
from workbench.services.tile_service import TileService

WSI_SUFFIXES = {
    ".svs",
    ".tif",
    ".tiff",
    ".ndpi",
    ".mrxs",
    ".scn",
    ".dcm",
    ".czi",
    ".vms",
    ".vmu",
    ".bif",
}


class SlideRegistry:
    def __init__(self) -> None:
        settings = get_settings()
        self.upload_root = settings.upload_root
        self.registry_path = self.upload_root / "slides.csv"
        self.upload_root.mkdir(parents=True, exist_ok=True)

    def list_slides(
        self, public: bool = False, session_id: str | None = None
    ) -> list[dict[str, Any]]:
        if not self.registry_path.exists():
            return []
        with self.registry_path.open("r", newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        if public:
            if not session_id:
                return []
            rows = [row for row in rows if row.get("session_id") == session_id]
            return [self.sanitize_row(row) for row in rows]
        return rows

    @guard_session_work
    def delete_slide(self, slide_id: str, session_id: str | None = None) -> dict[str, Any] | None:
        rows = self.list_slides()
        kept: list[dict[str, Any]] = []
        target: dict[str, Any] | None = None
        for row in rows:
            if session_id and row.get("session_id") != session_id:
                kept.append(row)
                continue
            public_id = row.get("public_id") or _public_id(
                row.get("case_id") or row.get("filename") or "slide",
                Path(row.get("path") or row.get("slide_id") or "slide"),
            )
            if slide_id in {public_id, row.get("slide_id"), row.get("path")}:
                target = row
            else:
                kept.append(row)
        if target is None:
            return None
        path = Path(target.get("path") or target.get("slide_id") or "")
        if target.get("storage_mode", "").startswith("uploaded") and path.exists():
            parent = path.parent.resolve()
            try:
                upload_root = self.upload_root.resolve()
                if parent != upload_root and parent.is_relative_to(upload_root):
                    shutil.rmtree(parent, ignore_errors=True)
                else:
                    path.unlink()
            except Exception:
                if path.exists():
                    path.unlink()
        self._write_rows(kept)
        return self.sanitize_row(target)

    def resolve_slide_path(
        self, slide_id: str, session_id: str | None = None, public: bool = False
    ) -> Path | None:
        for row in self.list_slides():
            if public and row.get("session_id") != session_id:
                continue
            public_id = row.get("public_id") or _public_id(
                row.get("case_id") or row.get("filename") or "slide",
                Path(row.get("path") or row.get("slide_id") or "slide"),
            )
            if slide_id in {public_id, row.get("slide_id"), row.get("path")}:
                path = Path(row.get("path") or row.get("slide_id") or "")
                return path if path.exists() else None
        try:
            from workbench.services.case_bundle_service import CaseBundleService

            bundle = CaseBundleService().get_case_bundle(slide_id)
            wsi_uri = str((bundle or {}).get("wsi_uri") or "").strip()
            if wsi_uri:
                candidate = Path(wsi_uri).expanduser()
                if candidate.exists() and candidate.suffix.lower() in WSI_SUFFIXES:
                    return candidate
        except Exception:
            pass
        path = Path(slide_id)
        if path.is_absolute() and path.exists() and (not public):
            return path
        return None

    def register_existing(self, slide_path: str, case_id: str | None = None) -> dict[str, Any]:
        path = Path(slide_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Slide does not exist: {path}")
        if path.suffix.lower() not in WSI_SUFFIXES:
            raise ValueError(f"Unsupported WSI suffix: {path.suffix}")
        row = self._build_row(path=path, case_id=case_id, storage_mode="registered")
        self._append_row(row)
        return row

    @guard_session_work
    def save_upload(
        self, file: UploadFile, case_id: str | None = None, session_id: str | None = None
    ) -> dict[str, Any]:
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in WSI_SUFFIXES:
            raise ValueError(f"Unsupported WSI suffix: {suffix}")
        case_slug = _slug(case_id or Path(file.filename or "slide").stem)
        slide_dir = self._session_upload_directory(case_slug, session_id)
        slide_dir.mkdir(parents=True, exist_ok=True)
        target = slide_dir / Path(file.filename or f"{case_slug}{suffix}").name
        temp_target = target.with_name(f"{target.name}.uploading")
        with temp_target.open("wb") as fh:
            shutil.copyfileobj(file.file, fh)
        temp_target.replace(target)
        row = self._build_row(
            path=target.resolve(),
            case_id=case_id or case_slug,
            storage_mode="uploaded",
            session_id=session_id,
        )
        self._append_row(row)
        return row

    @guard_session_work
    def save_upload_chunk(
        self,
        file: UploadFile,
        upload_id: str,
        filename: str,
        chunk_index: int,
        total_chunks: int,
        case_id: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        suffix = Path(filename).suffix.lower()
        if suffix not in WSI_SUFFIXES:
            raise ValueError(f"Unsupported WSI suffix: {suffix}")
        if chunk_index < 0 or total_chunks <= 0 or chunk_index >= total_chunks:
            raise ValueError("Invalid chunk index/total_chunks")
        safe_upload_id = _slug(upload_id)
        chunk_dir = self.upload_root / ".chunks" / safe_upload_id
        chunk_dir.mkdir(parents=True, exist_ok=True)
        import json

        owner_file = chunk_dir / "session_owner.json"
        if owner_file.exists() and json.loads(owner_file.read_text()).get("session_id") != (
            session_id or ""
        ):
            raise ValueError("Upload belongs to another session")
        owner_file.write_text(json.dumps({"session_id": session_id or ""}))
        part_path = chunk_dir / f"part_{chunk_index:08d}"
        with part_path.open("wb") as fh:
            shutil.copyfileobj(file.file, fh)
        received = len(list(chunk_dir.glob("part_*")))
        if received < total_chunks:
            return {
                "upload_id": safe_upload_id,
                "filename": filename,
                "received_chunks": received,
                "total_chunks": total_chunks,
                "complete": False,
            }
        case_slug = _slug(case_id or Path(filename).stem)
        slide_dir = self._session_upload_directory(case_slug, session_id)
        slide_dir.mkdir(parents=True, exist_ok=True)
        target = slide_dir / Path(filename).name
        temp_target = target.with_name(f"{target.name}.uploading")
        with temp_target.open("wb") as out:
            for i in range(total_chunks):
                current = chunk_dir / f"part_{i:08d}"
                if not current.exists():
                    raise ValueError(f"Missing chunk: {i}")
                with current.open("rb") as fh:
                    shutil.copyfileobj(fh, out)
        temp_target.replace(target)
        shutil.rmtree(chunk_dir, ignore_errors=True)
        row = self._build_row(
            path=target.resolve(),
            case_id=case_id or case_slug,
            storage_mode="uploaded_chunked",
            session_id=session_id,
        )
        self._append_row(row)
        row.update(
            {
                "upload_id": safe_upload_id,
                "received_chunks": total_chunks,
                "total_chunks": total_chunks,
                "complete": True,
            }
        )
        return row

    def _build_row(
        self, path: Path, case_id: str | None, storage_mode: str, session_id: str | None = None
    ) -> dict[str, Any]:
        read_error = ""
        try:
            metadata = TileService(public_mode=False).get_metadata(str(path))
        except Exception as exc:
            metadata = None
            read_error = f"{type(exc).__name__}: {exc}"
        readable = metadata is not None
        public_id = _public_id(case_id or path.stem, path)
        row: dict[str, Any] = {
            "slide_id": str(path),
            "public_id": public_id,
            "case_id": case_id or path.stem,
            "filename": path.name,
            "path": str(path),
            "suffix": path.suffix.lower(),
            "storage_mode": storage_mode,
            "session_id": session_id or "",
            "size_bytes": path.stat().st_size,
            "readable": str(readable).lower(),
            "read_error": read_error,
            "created_at": str(int(time.time())),
        }
        if metadata:
            row.update(
                {
                    "width": metadata.get("sizeX") or metadata.get("width") or "",
                    "height": metadata.get("sizeY") or metadata.get("height") or "",
                    "levels": metadata.get("levels") or "",
                    "tile_width": metadata.get("tileWidth") or "",
                    "tile_height": metadata.get("tileHeight") or "",
                }
            )
        return row

    @staticmethod
    def sanitize_row(row: dict[str, Any]) -> dict[str, Any]:
        public_id = row.get("public_id") or _public_id(
            row.get("case_id") or row.get("filename") or "slide",
            Path(row.get("path") or row.get("slide_id") or "slide"),
        )
        return {
            "slide_id": public_id,
            "case_id": row.get("case_id") or Path(row.get("filename") or public_id).stem,
            "filename": row.get("filename") or "slide",
            "suffix": row.get("suffix") or "",
            "storage_mode": row.get("storage_mode") or "",
            "size_bytes": row.get("size_bytes") or "",
            "readable": row.get("readable") or "false",
            "width": row.get("width") or "",
            "height": row.get("height") or "",
            "levels": row.get("levels") or "",
        }

    def _session_upload_directory(self, case_slug, session_id):
        if not session_id:
            return self.upload_root / case_slug
        owner = hashlib.sha256(session_id.encode()).hexdigest()
        return self.upload_root / "sessions" / owner / case_slug

    @guard_session_work
    def _append_row(self, row: dict[str, Any]) -> None:
        rows = self.list_slides()
        rows = [r for r in rows if r.get("slide_id") != row["slide_id"]]
        rows.append(row)
        self._write_rows(rows)

    def _write_rows(self, rows: list[dict[str, Any]]) -> None:
        temporary = self.registry_path.with_suffix(".tmp.csv")
        keys: list[str] = []
        for item in rows:
            for key in item:
                if key not in keys:
                    keys.append(key)
        if not keys:
            temporary.write_text("", encoding="utf-8")
            temporary.replace(self.registry_path)
            return
        with temporary.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(self.registry_path)


def _slug(value: str) -> str:
    cleaned = re.sub("[^A-Za-z0-9_.-]+", "_", value).strip("_")
    return cleaned or "slide"


def _public_id(label: str, path: Path) -> str:
    digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:10]
    return f"{_slug(label)}-{digest}"
