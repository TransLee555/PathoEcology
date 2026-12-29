from __future__ import annotations

import csv
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any

from workbench.config import get_settings

try:
    import large_image
except Exception:
    large_image = None
try:
    import numpy as np
except Exception:
    np = None
try:
    from PIL import Image
except Exception:
    Image = None


class TileService:
    def __init__(self, slide_root: Path | None = None, public_mode: bool | None = None) -> None:
        settings = get_settings()
        self.slide_root = slide_root or settings.slide_root
        self.upload_root = settings.upload_root
        self.public_mode = settings.public_mode if public_mode is None else public_mode

    def get_metadata(self, slide_id: str, session_id: str | None = None) -> dict[str, Any] | None:
        source = self._get_source(slide_id, session_id=session_id)
        if source is None:
            return None
        try:
            metadata = source.getMetadata()
        except Exception:
            return None
        return {"slide_id": slide_id, **metadata}

    def get_openseadragon_tile_source(
        self, slide_id: str, session_id: str | None = None
    ) -> dict[str, Any] | None:
        metadata = self.get_metadata(slide_id, session_id=session_id)
        if metadata is None:
            return None
        width = int(metadata.get("sizeX") or metadata.get("width") or 0)
        height = int(metadata.get("sizeY") or metadata.get("height") or 0)
        tile_size = int(metadata.get("tileWidth") or metadata.get("tileHeight") or 256)
        max_level = int(metadata.get("levels") or 1) - 1
        osd_max_level = max(width, height).bit_length()
        if width <= 0 or height <= 0:
            return None
        return {
            "width": width,
            "height": height,
            "tileSize": tile_size,
            "nativeMinLevel": 0,
            "nativeMaxLevel": max_level,
            "osdMaxLevel": osd_max_level,
            "levelOffset": osd_max_level - max_level,
            "tileUrl": "/api/slides/tile",
        }

    def get_tile(
        self, slide_id: str, z: int, x: int, y: int, session_id: str | None = None
    ) -> bytes | None:
        source = self._get_source(slide_id, session_id=session_id)
        if source is None:
            return None
        try:
            tile = source.getTile(x, y, z, pilImageAllowed=True, sparseFallback=True)
        except Exception:
            return None
        if isinstance(tile, bytes):
            return tile
        if getattr(tile, "mode", None) == "RGBA":
            background = Image.new("RGB", tile.size, "white")
            background.paste(tile, mask=tile.getchannel("A"))
            tile = background
        elif getattr(tile, "mode", None) not in ("RGB", "L"):
            tile = tile.convert("RGB")
        tile = _remove_dark_edge_artifacts(tile)
        buffer = BytesIO()
        tile.save(buffer, format="JPEG", quality=90)
        return buffer.getvalue()

    def get_region(
        self,
        slide_id: str,
        x: int,
        y: int,
        w: int,
        h: int,
        size: int = 320,
        session_id: str | None = None,
    ) -> bytes | None:
        source = self._get_source(slide_id, session_id=session_id)
        if source is None:
            return None
        metadata = source.getMetadata()
        (width, height) = (int(metadata["sizeX"]), int(metadata["sizeY"]))
        if x < 0 or y < 0 or x >= width or (y >= height):
            return None
        (raw, _) = source.getRegion(
            region={
                "left": x,
                "top": y,
                "width": min(w, width - x),
                "height": min(h, height - y),
                "units": "base_pixels",
            },
            output={"maxWidth": size, "maxHeight": size},
            encoding="JPEG",
        )
        return raw

    def _resolve_slide(self, slide_id: str, session_id: str | None = None) -> Path:
        if self.public_mode and Path(slide_id).is_absolute():
            return self.slide_root / "__public_mode_blocks_absolute_paths__"
        registry_path = _resolve_from_registry(
            slide_id, self.upload_root, session_id=session_id, public_mode=self.public_mode
        )
        if registry_path is not None:
            return registry_path
        if self.public_mode:
            return self.upload_root / "__unregistered_or_other_session_slide__"
        path = Path(slide_id)
        if path.is_absolute():
            return path
        return self.slide_root / slide_id

    def _get_source(self, slide_id: str, session_id: str | None = None):
        if large_image is None:
            return None
        path = self._resolve_slide(slide_id, session_id=session_id)
        if not path.exists():
            return None
        try:
            return _cached_source(str(path))
        except Exception:
            return None


@lru_cache(maxsize=16)
def _cached_source(path: str):
    return large_image.open(path)


def _remove_dark_edge_artifacts(tile):
    if np is None or Image is None or getattr(tile, "mode", None) != "RGB":
        return tile
    arr = np.array(tile)
    if arr.ndim != 3 or arr.shape[0] < 8 or arr.shape[1] < 8:
        return tile
    border = 3
    dark_threshold = 28
    work = arr.copy()
    luminance = work.mean(axis=2)
    top_mask = luminance[:border, :] < dark_threshold
    if top_mask.any():
        replacement = np.repeat(work[border : border + 1, :, :], border, axis=0)
        work[:border, :, :] = np.where(top_mask[:, :, None], replacement, work[:border, :, :])
    bottom_mask = luminance[-border:, :] < dark_threshold
    if bottom_mask.any():
        replacement = np.repeat(work[-border - 1 : -border, :, :], border, axis=0)
        work[-border:, :, :] = np.where(bottom_mask[:, :, None], replacement, work[-border:, :, :])
    left_mask = luminance[:, :border] < dark_threshold
    if left_mask.any():
        replacement = np.repeat(work[:, border : border + 1, :], border, axis=1)
        work[:, :border, :] = np.where(left_mask[:, :, None], replacement, work[:, :border, :])
    right_mask = luminance[:, -border:] < dark_threshold
    if right_mask.any():
        replacement = np.repeat(work[:, -border - 1 : -border, :], border, axis=1)
        work[:, -border:, :] = np.where(right_mask[:, :, None], replacement, work[:, -border:, :])
    return Image.fromarray(work)


def _resolve_from_registry(
    slide_id: str, upload_root: Path, session_id: str | None = None, public_mode: bool = False
) -> Path | None:
    registry = upload_root / "slides.csv"
    if not registry.exists():
        return None
    try:
        with registry.open("r", newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if public_mode and row.get("session_id") != session_id:
                    continue
                path_value = row.get("path") or row.get("slide_id") or ""
                derived_public_id = _derive_public_id(
                    row.get("case_id") or row.get("filename") or "slide", path_value
                )
                candidates = {
                    row.get("public_id"),
                    derived_public_id,
                    row.get("slide_id"),
                    row.get("path"),
                }
                if slide_id in candidates:
                    path = Path(path_value)
                    return path if path.exists() else None
    except Exception:
        return None
    return None


def _derive_public_id(label: str, path_value: str) -> str:
    import hashlib
    import re

    cleaned = re.sub("[^A-Za-z0-9_.-]+", "_", label).strip("_") or "slide"
    digest = hashlib.sha1(path_value.encode("utf-8")).hexdigest()[:10]
    return f"{cleaned}-{digest}"
