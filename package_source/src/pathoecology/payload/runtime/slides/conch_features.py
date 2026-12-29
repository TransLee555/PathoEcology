from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

try:
    from tqdm import tqdm
except Exception:
    tqdm = None


def _import_conch_create_fn(conch_root: Optional[str] = None):
    if conch_root:
        conch_path = Path(conch_root).expanduser().resolve()
        if conch_path.exists():
            parent = conch_path.parent
            for candidate in (parent, conch_path):
                candidate_str = str(candidate)
                if candidate_str not in sys.path:
                    sys.path.insert(0, candidate_str)
    try:
        from CONCH_main.conch.open_clip_custom import create_model_from_pretrained

        return create_model_from_pretrained
    except Exception:
        try:
            from CONCH.conch.open_clip_custom import create_model_from_pretrained

            return create_model_from_pretrained
        except Exception as exc:
            raise ImportError(
                "Could not import CONCH. Please ensure CONCH_main (or CONCH) is on PYTHONPATH."
            ) from exc


def _read_sample_list(path: str) -> List[str]:
    sids: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            t = line.strip()
            if not t or t.startswith("#"):
                continue
            sids.append(t)
    return sids


def _flatten_patch_metadata(meta_path: Path) -> Dict[str, Dict[str, Any]]:
    if not meta_path.exists():
        return {}
    with open(meta_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    mapping: Dict[str, Dict[str, Any]] = {}
    if isinstance(payload, dict):
        for k, v in payload.items():
            if isinstance(v, dict):
                mapping[str(k)] = v
    elif isinstance(payload, list):
        for entry in payload:
            if isinstance(entry, dict):
                for k, v in entry.items():
                    if isinstance(v, dict):
                        mapping[str(k)] = v
    return mapping


def _infer_row_col(name: str) -> Tuple[int, int]:
    stem = Path(name).stem
    parts = stem.rsplit("_", 2)
    if len(parts) >= 3:
        try:
            row = int(parts[-2])
            col = int(parts[-1])
            return (row, col)
        except ValueError:
            pass
    return (-1, -1)


class PatchDataset(Dataset):
    def __init__(
        self,
        patch_paths: Sequence[Path],
        preprocess,
        metadata_map: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        self.patch_paths = list(patch_paths)
        self.preprocess = preprocess
        self.metadata_map = metadata_map or {}
        self.rows: List[int] = []
        self.cols: List[int] = []
        self.bg: List[float] = []
        for path in self.patch_paths:
            name = path.name
            meta = self.metadata_map.get(name, {})
            row = meta.get("row")
            col = meta.get("col")
            if row is None or col is None:
                (row, col) = _infer_row_col(name)
            self.rows.append(int(row) if row is not None else -1)
            self.cols.append(int(col) if col is not None else -1)
            self.bg.append(float(meta.get("background_ratio", float("nan"))))

    def __len__(self) -> int:
        return len(self.patch_paths)

    def __getitem__(self, idx: int):
        path = self.patch_paths[idx]
        with Image.open(path) as img:
            img = img.convert("RGB")
            tensor = self.preprocess(img)
        return (tensor, self.rows[idx], self.cols[idx], self.bg[idx])


def _collate_fn(batch: List[Tuple[torch.Tensor, int, int, float]]):
    images = torch.stack([b[0] for b in batch], dim=0)
    rows = torch.tensor([b[1] for b in batch], dtype=torch.long)
    cols = torch.tensor([b[2] for b in batch], dtype=torch.long)
    bgr = torch.tensor([b[3] for b in batch], dtype=torch.float32)
    return (images, rows, cols, bgr)


def _collect_sample_dirs(root: Path, samples: List[str]) -> List[Path]:
    if samples:
        dirs = []
        for sid in samples:
            candidate = root / sid
            if not candidate.exists():
                raise FileNotFoundError(f"Sample directory not found: {candidate}")
            dirs.append(candidate)
        return dirs
    return sorted([p for p in root.iterdir() if p.is_dir()])


@torch.inference_mode()
def encode_sample(
    sample_dir: Path,
    model,
    preprocess,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    use_amp: bool,
    file_ext: str,
    max_patches: int = 0,
) -> Dict[str, Any]:
    patch_dir = sample_dir / "patches"
    if not patch_dir.exists():
        raise FileNotFoundError(f"Patch directory missing: {patch_dir}")
    patch_paths = sorted(patch_dir.glob(f"*{file_ext}"))
    if not patch_paths:
        raise RuntimeError(f"No patch files with extension '{file_ext}' under {patch_dir}")
    if max_patches > 0:
        patch_paths = patch_paths[:max_patches]
    metadata_map = _flatten_patch_metadata(sample_dir / "patch_metadata.json")
    dataset = PatchDataset(patch_paths, preprocess, metadata_map)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=_collate_fn,
    )
    feats: List[torch.Tensor] = []
    rows: List[np.ndarray] = []
    cols: List[np.ndarray] = []
    bgrs: List[np.ndarray] = []
    iterator: Iterable[Any]
    if tqdm is not None:
        iterator = tqdm(loader, desc=f"Encode {sample_dir.name}")
    else:
        iterator = loader
    autocast_ctx = torch.cuda.amp.autocast if device.type == "cuda" and use_amp else None
    model.eval()
    for images, batch_rows, batch_cols, batch_bgr in iterator:
        images = images.to(device, non_blocking=True)
        if autocast_ctx is not None:
            with autocast_ctx():
                emb = model.encode_image(images, proj_contrast=True, normalize=True)
        else:
            emb = model.encode_image(images, proj_contrast=True, normalize=True)
        feats.append(emb.detach().cpu())
        rows.append(batch_rows.numpy())
        cols.append(batch_cols.numpy())
        bgrs.append(batch_bgr.numpy())
    embeddings = torch.cat(feats, dim=0).numpy().astype(np.float32)
    rows_arr = np.concatenate(rows, axis=0).astype(np.int32)
    cols_arr = np.concatenate(cols, axis=0).astype(np.int32)
    bgr_arr = np.concatenate(bgrs, axis=0).astype(np.float32)
    return {
        "embeddings": embeddings,
        "rows": rows_arr,
        "cols": cols_arr,
        "background_ratio": bgr_arr,
        "num_patches": embeddings.shape[0],
        "patch_dir": str(patch_dir),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--patch-root", required=True, help="Directory containing per-sample patch folders"
    )
    parser.add_argument("--output-dir", required=True, help="Where to write NPZ files")
    parser.add_argument(
        "--samples", nargs="*", default=[], help="Optional explicit list of sample IDs"
    )
    parser.add_argument("--sample-list", default="", help="Text file with one sample ID per line")
    parser.add_argument("--file-ext", default=".png", help="Patch file extension (default: .png)")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--max-patches", type=int, default=0, help=">0 to limit number of patches per sample"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no-amp", action="store_true", help="Disable torch.cuda.amp autocast")
    parser.add_argument(
        "--skip-existing", action="store_true", help="Skip writing if output NPZ already exists"
    )
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--model-name", default="conch_ViT-B-16")
    parser.add_argument("--pretrained-tag", default="hf_hub:MahmoodLab/conch")
    parser.add_argument(
        "--hf-token", default=os.environ.get("CONCH_HF_TOKEN") or os.environ.get("HF_TOKEN") or ""
    )
    parser.add_argument(
        "--conch-root",
        default="",
        help="Optional path to CONCH_main (or CONCH) to be added to PYTHONPATH",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    patch_root = Path(args.patch_root).expanduser().resolve()
    if not patch_root.exists():
        raise SystemExit(f"Patch root not found: {patch_root}")
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    sample_ids: List[str] = list(args.samples)
    if args.sample_list:
        sample_ids.extend(_read_sample_list(args.sample_list))
    seen = set()
    ordered_samples: List[str] = []
    for sid in sample_ids:
        if sid not in seen:
            ordered_samples.append(sid)
            seen.add(sid)
    device = torch.device(args.device)
    create_model = _import_conch_create_fn(args.conch_root or None)
    (tile_encoder, preprocess) = create_model(
        args.model_name, args.pretrained_tag, hf_auth_token=args.hf_token if args.hf_token else None
    )
    tile_encoder = tile_encoder.to(device)
    tile_encoder.eval()
    sample_dirs = _collect_sample_dirs(patch_root, ordered_samples)
    use_amp = not args.no_amp
    for sample_dir in sample_dirs:
        sid = sample_dir.name
        out_path = output_dir / f"{sid}.npz"
        if args.skip_existing and out_path.exists():
            print(f"[SKIP] {sid} (exists)")
            continue
        try:
            payload = encode_sample(
                sample_dir=sample_dir,
                model=tile_encoder,
                preprocess=preprocess,
                device=device,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                use_amp=use_amp,
                file_ext=args.file_ext,
                max_patches=args.max_patches,
            )
        except Exception as exc:
            msg = f"[ERROR] {sid}: {exc}"
            print(msg)
            if not args.continue_on_error:
                raise
            continue
        np.savez_compressed(
            out_path,
            embeddings=payload["embeddings"],
            rows=payload["rows"],
            cols=payload["cols"],
            background_ratio=payload["background_ratio"],
        )
        print(f"[DONE] {sid}: {payload['num_patches']} patches -> {out_path}")


if __name__ == "__main__":
    main()
