from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    import pandas as pd
except ModuleNotFoundError:
    pd = None
try:
    import pyarrow.parquet as pq
except ModuleNotFoundError:
    pq = None
import torch
from torch.utils.data import Dataset, get_worker_info

LOGGER = logging.getLogger(__name__)
ST_LABEL_SUFFIXES = (
    ".kegg_scores.parquet",
    ".gobp_scores.parquet",
    ".hallmark_scores.parquet",
    ".reactome_scores.parquet",
)
BULK_LABEL_SUFFIXES = (
    ".kegg_ulm_scores.parquet",
    ".gobp_ulm_scores.parquet",
    ".hallmark_ulm_scores.parquet",
    ".reactome_ulm_scores.parquet",
)


def apply_rigid_coord_augmentation(
    coords: np.ndarray,
    rng: np.random.Generator,
    *,
    enable_translate: bool = True,
    enable_rotate: bool = True,
    enable_flip: bool = True,
    translate_ratio: float = 0.05,
) -> np.ndarray:
    if coords.size == 0:
        return coords
    x = coords.astype(np.float32, copy=True)
    center = x.mean(axis=0, keepdims=True)
    x = x - center
    if enable_flip:
        if rng.random() < 0.5:
            x[:, 0] = -x[:, 0]
        if rng.random() < 0.5:
            x[:, 1] = -x[:, 1]
    if enable_rotate:
        k = int(rng.integers(0, 4))
        if k == 1:
            x = np.stack([-x[:, 1], x[:, 0]], axis=1)
        elif k == 2:
            x = -x
        elif k == 3:
            x = np.stack([x[:, 1], -x[:, 0]], axis=1)
    x = x + center
    if enable_translate:
        span = np.clip(x.max(axis=0) - x.min(axis=0), a_min=1.0, a_max=None)
        shift = rng.uniform(-translate_ratio, translate_ratio, size=(2,)).astype(np.float32) * span
        x = x + shift[None, :]
    return x.astype(np.float32, copy=False)


def _require_pandas() -> None:
    if pd is None:
        raise ImportError(
            (
                "pandas is required to read ST/WSI parquet labels. Install pandas or use "
                "synthetic smoke tests."
            )
        )


@dataclass(frozen=True)
class STSampleInfo:
    sample_id: str
    feature_path: Path
    label_path: Path
    label_entries: Tuple[Path, ...]
    h5ad_path: Path
    patch_count: int
    cancer_type: str = "unknown"
    clinical_stage: Optional[str] = None
    clinical_grade: Optional[str] = None


@dataclass(frozen=True)
class WSISampleInfo:
    sample_id: str
    feature_path: Path
    label_path: Path
    label_entries: Tuple[Path, ...]
    patch_count: int
    cancer_type: str = "unknown"
    clinical_stage: Optional[str] = None
    clinical_grade: Optional[str] = None


class TargetNormalizer:
    def __init__(
        self,
        term_ids: Sequence[str],
        mean: Sequence[float],
        std: Sequence[float],
        eps: float = 1e-06,
    ) -> None:
        self.term_ids = list(term_ids)
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.eps = float(eps)
        if self.mean.shape != self.std.shape:
            raise ValueError("Normalization mean/std shape mismatch")

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / (self.std + self.eps)

    def to_dict(self) -> Dict[str, object]:
        return {
            "term_ids": self.term_ids,
            "mean": self.mean.astype(float).tolist(),
            "std": self.std.astype(float).tolist(),
        }


def _require_pyarrow() -> None:
    if pq is None:
        raise ImportError(
            (
                "pyarrow is required to inspect parquet files. Install pyarrow or use synthetic "
                "smoke tests."
            )
        )


def _non_index_columns(parquet_path: Path) -> List[str]:
    _require_pyarrow()
    pf = pq.ParquetFile(parquet_path)
    cols = [name for name in pf.schema.names if not name.startswith("__index_level_")]
    return cols


def collect_term_ids(label_dir: Path) -> List[str]:
    label_dir = label_dir.expanduser().resolve()
    if not label_dir.exists():
        raise FileNotFoundError(f"Missing label directory: {label_dir}")
    label_entries = _collect_label_entries(label_dir, ST_LABEL_SUFFIXES)
    if not label_entries:
        raise RuntimeError(f"No label tables found under {label_dir}")
    collected: set[str] = set()
    for entries in label_entries.values():
        for path in entries:
            cols = _non_index_columns(path)
            if cols:
                collected.update(cols)
    if not collected:
        raise RuntimeError(f"No score columns found under {label_dir}")
    term_ids = sorted(collected)
    LOGGER.info("Collected %d unique terms from %s", len(term_ids), label_dir)
    return term_ids


def _map_by_stem(paths: Iterable[Path], drop_suffix: Optional[str] = None) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    for path in paths:
        name = path.name
        if drop_suffix and name.endswith(drop_suffix):
            key = name[: -len(drop_suffix)]
        else:
            key = path.stem
        out[key] = path
    return out


def _resolve_label_files(label_dir: Path, pattern: str) -> List[Path]:
    label_dir = Path(label_dir).expanduser().resolve()
    if label_dir.is_file():
        suffix = pattern.split("*", 1)[-1]
        return [label_dir] if label_dir.name.endswith(suffix) else []
    matches = sorted(label_dir.glob(pattern))
    if matches:
        return matches
    return sorted(label_dir.rglob(pattern))


def _collect_label_entries(label_dir: Path, suffixes: Sequence[str]) -> Dict[str, List[Path]]:
    label_dir = Path(label_dir).expanduser().resolve()
    collected: Dict[str, List[Path]] = {}
    for suffix in suffixes:
        pattern = f"*{suffix}"
        matches = _resolve_label_files(label_dir, pattern)
        for path in matches:
            name = path.name
            if not name.endswith(suffix):
                continue
            sample_id = name[: -len(suffix)]
            collected.setdefault(sample_id, []).append(path)
    return collected


def combine_label_tables(
    label_entries: Sequence[Path], columns: Sequence[str] | None = None
) -> pd.DataFrame:
    _require_pandas()
    if not label_entries:
        raise RuntimeError("No label files provided")
    frames: List[pd.DataFrame] = []
    for path in label_entries:
        df = pd.read_parquet(path)
        if df.empty:
            continue
        cols = [col for col in df.columns if not col.startswith("__index_level_")]
        if len(cols) != len(df.columns):
            df = df.loc[:, cols]
        frames.append(df)
    if not frames:
        raise RuntimeError(f"Label tables {label_entries} are empty")
    reference_index = frames[0].index
    if reference_index.has_duplicates:
        raise ValueError(f"Label table 0 has duplicate row indices: {label_entries[0]}")
    for frame_idx, frame in enumerate(frames[1:], start=1):
        if frame.index.has_duplicates:
            raise ValueError(
                f"Label table {frame_idx} has duplicate row indices: {label_entries[frame_idx]}"
            )
        missing_rows = reference_index.difference(frame.index)
        extra_rows = frame.index.difference(reference_index)
        if len(missing_rows) or len(extra_rows):
            raise ValueError(
                (
                    "Label tables for one sample must cover the same row indices; "
                    f"table={label_entries[frame_idx]} missing={len(missing_rows)} "
                    f"extra={len(extra_rows)}"
                )
            )
    if len(frames) == 1:
        merged = frames[0]
    else:
        merged = pd.concat(frames, axis=1, join="outer")
    merged = merged.loc[:, ~merged.columns.duplicated()]
    merged = merged.fillna(0.0)
    if columns is not None:
        merged = merged.reindex(columns=list(columns), fill_value=0.0)
    return merged


def term_availability_mask(label_df: pd.DataFrame, term_ids: Sequence[str]) -> np.ndarray:
    available = set(label_df.columns)
    return np.asarray([term_id in available for term_id in term_ids], dtype=np.bool_)


def require_complete_term_labels(
    label_df: pd.DataFrame, term_ids: Sequence[str], *, sample_id: str, modality: str
) -> None:
    missing = [term_id for term_id in term_ids if term_id not in label_df.columns]
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(
            (
                f"{modality} sample {sample_id!r} is missing {len(missing)}/{len(term_ids)} "
                f"required terms (first: {preview})"
            )
        )


def compute_st_target_normalizer(
    samples: Sequence[STSampleInfo], term_ids: Sequence[str], eps: float = 1e-06
) -> Tuple[TargetNormalizer, Dict[str, object]]:
    _require_pandas()
    if not samples:
        raise ValueError("Need at least one ST sample to compute normalization stats")
    term_count = len(term_ids)
    sums = np.zeros(term_count, dtype=np.float64)
    sums_sq = np.zeros(term_count, dtype=np.float64)
    value_counts = np.zeros(term_count, dtype=np.int64)
    sample_counts = np.zeros(term_count, dtype=np.int64)
    spot_count = 0
    for info in samples:
        raw_df = combine_label_tables(info.label_entries)
        available = term_availability_mask(raw_df, term_ids)
        df = raw_df.reindex(columns=list(term_ids), fill_value=0.0)
        arr = df.to_numpy(dtype=np.float64, copy=False)
        sums[available] += arr[:, available].sum(axis=0)
        sums_sq[available] += (arr[:, available] * arr[:, available]).sum(axis=0)
        value_counts[available] += arr.shape[0]
        sample_counts[available] += 1
        spot_count += arr.shape[0]
    if spot_count == 0:
        raise RuntimeError("ST normalization encountered zero total targets")
    observed = value_counts > 0
    mean = np.zeros(term_count, dtype=np.float64)
    std = np.ones(term_count, dtype=np.float64)
    mean[observed] = sums[observed] / value_counts[observed]
    var = np.zeros(term_count, dtype=np.float64)
    var[observed] = sums_sq[observed] / value_counts[observed] - mean[observed] * mean[observed]
    std[observed] = np.sqrt(np.clip(var[observed], 1e-08, None))
    if not observed.all():
        LOGGER.warning(
            "%d/%d ST terms have no observed training labels; using mean=0/std=1 and masking them",
            int((~observed).sum()),
            term_count,
        )
    normalizer = TargetNormalizer(term_ids, mean, std, eps=eps)
    summary = {
        "term_ids": list(term_ids),
        "mean": mean.astype(float).tolist(),
        "std": std.astype(float).tolist(),
        "sample_count": len(samples),
        "value_count": int(spot_count),
        "observed_value_count": int(value_counts.sum()),
        "value_count_per_term": value_counts.astype(int).tolist(),
        "sample_count_per_term": sample_counts.astype(int).tolist(),
    }
    return (normalizer, summary)


def compute_bulk_target_normalizer(
    samples: Sequence[WSISampleInfo], term_ids: Sequence[str], eps: float = 1e-06
) -> Tuple[TargetNormalizer, Dict[str, object]]:
    _require_pandas()
    if not samples:
        raise ValueError("Need at least one bulk sample to compute normalization stats")
    term_count = len(term_ids)
    sums = np.zeros(term_count, dtype=np.float64)
    sums_sq = np.zeros(term_count, dtype=np.float64)
    sample_count = 0
    for info in samples:
        df = combine_label_tables(info.label_entries)
        require_complete_term_labels(df, term_ids, sample_id=info.sample_id, modality="bulk")
        df = df.reindex(columns=list(term_ids))
        row = df.iloc[0].to_numpy(dtype=np.float64, copy=False)
        sums += row
        sums_sq += row * row
        sample_count += 1
    if sample_count == 0:
        raise RuntimeError("Bulk normalization encountered zero samples")
    mean = sums / sample_count
    var = sums_sq / sample_count - mean * mean
    var = np.clip(var, 1e-08, None)
    std = np.sqrt(var)
    normalizer = TargetNormalizer(term_ids, mean, std, eps=eps)
    summary = {
        "term_ids": list(term_ids),
        "mean": mean.astype(float).tolist(),
        "std": std.astype(float).tolist(),
        "sample_count": sample_count,
    }
    return (normalizer, summary)


def discover_st_samples(
    feature_dir: Path,
    label_dir: Path,
    h5ad_dir: Path,
    default_cancer_type: str = "unknown",
    default_clinical_stage: Optional[str] = None,
    default_clinical_grade: Optional[str] = None,
) -> List[STSampleInfo]:
    feature_map = _map_by_stem(Path(feature_dir).glob("*.npz"))
    label_entries_map = _collect_label_entries(label_dir, ST_LABEL_SUFFIXES)
    if not label_entries_map:
        raise RuntimeError(f"No ST label tables discovered under {label_dir}")
    h5ad_map = _map_by_stem(Path(h5ad_dir).glob("*.h5ad"))
    common = sorted(set(feature_map) & set(label_entries_map) & set(h5ad_map))
    samples: List[STSampleInfo] = []
    skipped: Dict[str, str] = {}
    for sid in common:
        label_entries = label_entries_map.get(sid, [])
        if not label_entries:
            skipped[sid] = "missing_labels"
            continue
        has_columns = False
        for path in label_entries:
            cols = _non_index_columns(path)
            if cols:
                has_columns = True
                break
        if not has_columns:
            skipped[sid] = "empty_label_table"
            continue
        feature_path = feature_map[sid]
        with np.load(feature_path, allow_pickle=True) as data:
            patch_count = int(data["embeddings"].shape[0])
        samples.append(
            STSampleInfo(
                sample_id=sid,
                feature_path=feature_path,
                label_path=label_entries[0],
                label_entries=tuple(label_entries),
                h5ad_path=h5ad_map[sid],
                patch_count=patch_count,
                cancer_type=default_cancer_type,
                clinical_stage=default_clinical_stage,
                clinical_grade=default_clinical_grade,
            )
        )
    if skipped:
        LOGGER.warning(
            "Skipped %d ST samples without usable labels: %s", len(skipped), sorted(skipped)
        )
    LOGGER.info("Discovered %d ST samples with complete resources", len(samples))
    return samples


def discover_wsi_samples(
    feature_dir: Path,
    label_dir: Path,
    default_cancer_type: str = "unknown",
    default_clinical_stage: Optional[str] = None,
    default_clinical_grade: Optional[str] = None,
) -> List[WSISampleInfo]:
    feature_map = _map_by_stem(Path(feature_dir).glob("*.npz"))
    label_entries_map = _collect_label_entries(label_dir, BULK_LABEL_SUFFIXES)
    if not label_entries_map:
        raise RuntimeError(f"No bulk label tables discovered under {label_dir}")
    common = sorted(set(feature_map) & set(label_entries_map))
    samples: List[WSISampleInfo] = []
    for sid in common:
        feature_path = feature_map[sid]
        label_entries = label_entries_map.get(sid, [])
        if not label_entries:
            continue
        with np.load(feature_path, allow_pickle=True) as data:
            patch_count = int(data["embeddings"].shape[0])
        samples.append(
            WSISampleInfo(
                sample_id=sid,
                feature_path=feature_path,
                label_path=label_entries[0],
                label_entries=tuple(label_entries),
                patch_count=patch_count,
                cancer_type=default_cancer_type,
                clinical_stage=default_clinical_stage,
                clinical_grade=default_clinical_grade,
            )
        )
    LOGGER.info("Discovered %d WSI samples with bulk labels", len(samples))
    return samples


class STPatchDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[STSampleInfo],
        term_ids: Sequence[str],
        cache_size: int = 4,
        target_normalizer: Optional[TargetNormalizer] = None,
    ) -> None:
        if not samples:
            raise ValueError("STPatchDataset requires at least one sample")
        self.samples = list(samples)
        self.term_ids = list(term_ids)
        self.cache_size = max(cache_size, 1)
        self.target_normalizer = target_normalizer
        self._patch_indices: List[np.ndarray] = []
        self._targets: List[np.ndarray] = []
        self._lookup: List[Tuple[int, int]] = []
        self._embedding_cache: "OrderedDict[int, np.ndarray]" = OrderedDict()
        self._prepare()

    def _prepare(self) -> None:
        for sample_idx, info in enumerate(self.samples):
            prepared = self._prepare_sample(info)
            if prepared is None:
                continue
            (patch_indices, targets) = prepared
            self._patch_indices.append(patch_indices)
            self._targets.append(targets)
            for local_idx in range(len(patch_indices)):
                self._lookup.append((sample_idx, local_idx))
        if not self._lookup:
            raise RuntimeError("No valid ST patch entries found after preparation")
        LOGGER.info(
            "Prepared %d ST patches across %d samples", len(self._lookup), len(self._patch_indices)
        )

    def _prepare_sample(self, info: STSampleInfo) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        _require_pandas()
        with np.load(info.feature_path, allow_pickle=True) as data:
            barcodes = np.array(data["barcodes"]).astype(str)
        label_df = combine_label_tables(info.label_entries)
        label_df = label_df.reindex(columns=self.term_ids, fill_value=0.0)
        valid_mask = np.array([bc in label_df.index for bc in barcodes])
        if not valid_mask.any():
            LOGGER.warning("Sample %s has no overlapping barcodes", info.sample_id)
            return None
        patch_indices = np.nonzero(valid_mask)[0].astype(np.int64)
        subset_barcodes = barcodes[valid_mask]
        targets = label_df.loc[subset_barcodes].to_numpy(dtype=np.float32, copy=True)
        if self.target_normalizer is not None:
            targets = self.target_normalizer.transform(targets)
        return (patch_indices, targets)

    def __len__(self) -> int:
        return len(self._lookup)

    def _get_embeddings(self, sample_idx: int) -> np.ndarray:
        cached = self._embedding_cache.get(sample_idx)
        if cached is not None:
            self._embedding_cache.move_to_end(sample_idx)
            return cached
        info = self.samples[sample_idx]
        with np.load(info.feature_path, allow_pickle=False) as data:
            embeddings = data["embeddings"].astype(np.float32)
        self._embedding_cache[sample_idx] = embeddings
        if len(self._embedding_cache) > self.cache_size:
            self._embedding_cache.popitem(last=False)
        return embeddings

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        (sample_idx, local_idx) = self._lookup[index]
        patch_idx = self._patch_indices[sample_idx][local_idx]
        embeddings = self._get_embeddings(sample_idx)
        feat = embeddings[patch_idx]
        target = self._targets[sample_idx][local_idx]
        return {
            "x": torch.from_numpy(feat.copy()),
            "y": torch.from_numpy(target.copy()),
            "sample_id": self.samples[sample_idx].sample_id,
        }


class STSampleGraphDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[STSampleInfo],
        term_ids: Sequence[str],
        max_patches_per_sample: int = 0,
        shuffle_patches: bool = True,
        seed: int = 0,
        cancer_type_vocab: Optional[Dict[str, int]] = None,
        target_normalizer: Optional[TargetNormalizer] = None,
        coord_augment: bool = False,
        coord_translate_ratio: float = 0.05,
    ) -> None:
        if not samples:
            raise ValueError("Need at least one ST sample")
        self.samples = list(samples)
        self.term_ids = list(term_ids)
        self.max_patches_per_sample = max_patches_per_sample
        self.shuffle_patches = shuffle_patches
        self.seed = seed
        self.coord_augment = bool(coord_augment)
        self.coord_translate_ratio = float(coord_translate_ratio)
        if cancer_type_vocab is None:
            vocab = sorted({info.cancer_type for info in self.samples} or ["unknown"])
            self.cancer_type_vocab = {ct: idx for (idx, ct) in enumerate(vocab)}
        else:
            self.cancer_type_vocab = dict(cancer_type_vocab)
        self.target_normalizer = target_normalizer

    def __len__(self) -> int:
        return len(self.samples)

    def _load_sample(
        self, info: STSampleInfo
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        _require_pandas()
        with np.load(info.feature_path, allow_pickle=True) as data:
            embeddings = data["embeddings"].astype(np.float32)
            rows = data["rows"].astype(np.float32)
            cols = data["cols"].astype(np.float32)
            barcodes = np.array(data["barcodes"]).astype(str)
        label_df = combine_label_tables(info.label_entries)
        term_available = term_availability_mask(label_df, self.term_ids)
        label_df = label_df.reindex(columns=self.term_ids, fill_value=0.0)
        valid_mask = np.array([bc in label_df.index for bc in barcodes])
        if not valid_mask.any():
            raise RuntimeError(f"No overlapping barcodes for {info.sample_id}")
        embeddings = embeddings[valid_mask]
        rows = rows[valid_mask]
        cols = cols[valid_mask]
        subset_barcodes = barcodes[valid_mask]
        targets = label_df.loc[subset_barcodes].to_numpy(dtype=np.float32, copy=True)
        if self.target_normalizer is not None:
            targets = self.target_normalizer.transform(targets)
        targets[:, ~term_available] = 0.0
        coords = np.stack([rows, cols], axis=1).astype(np.float32)
        return (embeddings, targets, coords, term_available)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        info = self.samples[index]
        (feats, targets, coords, term_available) = self._load_sample(info)
        count = feats.shape[0]
        worker = get_worker_info()
        base_seed = worker.seed if worker is not None else torch.initial_seed()
        call_seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
        rng = np.random.default_rng(base_seed + call_seed + index)
        if self.coord_augment:
            coords = apply_rigid_coord_augmentation(
                coords,
                rng=rng,
                enable_translate=True,
                enable_rotate=True,
                enable_flip=True,
                translate_ratio=self.coord_translate_ratio,
            )
        if self.max_patches_per_sample and count > self.max_patches_per_sample:
            if self.shuffle_patches:
                idx = rng.choice(count, size=self.max_patches_per_sample, replace=False)
            else:
                idx = np.arange(self.max_patches_per_sample)
            feats = feats[idx]
            targets = targets[idx]
            coords = coords[idx]
        cancer_type = info.cancer_type or "unknown"
        cancer_type_id = self.cancer_type_vocab.get(cancer_type, 0)
        return {
            "patches": torch.from_numpy(feats.copy()),
            "term_targets": torch.from_numpy(targets.copy()),
            "term_available_mask": torch.from_numpy(term_available.copy()),
            "coords": torch.from_numpy(coords.copy()),
            "sample_id": info.sample_id,
            "cancer_type": cancer_type,
            "cancer_type_id": torch.tensor(int(cancer_type_id), dtype=torch.long),
            "clinical_stage": info.clinical_stage,
            "clinical_grade": info.clinical_grade,
        }


class WSIBulkDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[WSISampleInfo],
        term_ids: Sequence[str],
        max_patches: int = 2048,
        background_threshold: float = 0.5,
        coord_scale: float = 1.0,
        cancer_type_vocab: Optional[Dict[str, int]] = None,
        target_normalizer: Optional[TargetNormalizer] = None,
        shuffle_patches: bool = True,
        seed: int = 0,
    ) -> None:
        if not samples:
            raise ValueError("WSIBulkDataset requires at least one sample")
        self.samples = list(samples)
        self.term_ids = list(term_ids)
        self.max_patches = max_patches
        self.background_threshold = background_threshold
        self.coord_scale = float(coord_scale)
        self.shuffle_patches = bool(shuffle_patches)
        self.seed = int(seed)
        self._targets: List[np.ndarray] = []
        self._nan_stats: List[Tuple[str, int]] = []
        self.target_normalizer = target_normalizer
        if cancer_type_vocab is None:
            vocab = sorted({info.cancer_type for info in self.samples} or ["unknown"])
            self.cancer_type_vocab = {ct: idx for (idx, ct) in enumerate(vocab)}
        else:
            self.cancer_type_vocab = dict(cancer_type_vocab)
        _require_pandas()
        for info in self.samples:
            df = combine_label_tables(info.label_entries)
            require_complete_term_labels(
                df, self.term_ids, sample_id=info.sample_id, modality="bulk"
            )
            df = df.reindex(columns=self.term_ids)
            arr = df.iloc[0].to_numpy(dtype=np.float32, copy=True)
            if self.target_normalizer is not None:
                arr = self.target_normalizer.transform(arr)
            nan_count = int(np.isnan(arr).sum() + np.isinf(arr).sum())
            if nan_count > 0:
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            self._nan_stats.append((info.sample_id, nan_count))
            self._targets.append(arr)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        info = self.samples[index]
        with np.load(info.feature_path, allow_pickle=False) as data:
            feats = data["embeddings"].astype(np.float32)
            background = data["background_ratio"] if "background_ratio" in data.files else None
            rows = data["rows"].astype(np.float32) if "rows" in data.files else None
            cols = data["cols"].astype(np.float32) if "cols" in data.files else None
        if background is not None:
            mask = background <= self.background_threshold
            if mask.sum() > 0:
                feats = feats[mask]
                if rows is not None and cols is not None:
                    rows = rows[mask]
                    cols = cols[mask]
        if feats.shape[0] == 0:
            with np.load(info.feature_path, allow_pickle=False) as data:
                feats = data["embeddings"].astype(np.float32)
                rows = data["rows"].astype(np.float32) if "rows" in data.files else None
                cols = data["cols"].astype(np.float32) if "cols" in data.files else None
        if self.max_patches and feats.shape[0] > self.max_patches:
            if self.shuffle_patches:
                rng = np.random.default_rng()
            else:
                rng = np.random.default_rng(self.seed + int(index))
            idx = rng.choice(feats.shape[0], size=self.max_patches, replace=False)
            feats = feats[idx]
            if rows is not None and cols is not None:
                rows = rows[idx]
                cols = cols[idx]
        targets = self._targets[index]
        coords = None
        if rows is not None and cols is not None:
            coords = np.stack([rows, cols], axis=1).astype(np.float32)
            if self.coord_scale not in (None, 0.0, 1.0):
                coords = coords * self.coord_scale
        cancer_type = info.cancer_type or "unknown"
        cancer_type_id = self.cancer_type_vocab.get(cancer_type, 0)
        return {
            "patches": torch.from_numpy(feats.copy()),
            "target": torch.from_numpy(targets.copy()),
            "coords": None if coords is None else torch.from_numpy(coords.copy()),
            "sample_id": info.sample_id,
            "cancer_type": cancer_type,
            "cancer_type_id": torch.tensor(int(cancer_type_id), dtype=torch.long),
            "clinical_stage": info.clinical_stage,
            "clinical_grade": info.clinical_grade,
        }


def collate_patch_batch(batch: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    xs = torch.stack([item["x"] for item in batch], dim=0)
    ys = torch.stack([item["y"] for item in batch], dim=0)
    sample_ids = [item["sample_id"] for item in batch]
    return {"x": xs, "y": ys, "sample_id": sample_ids}


def collate_bulk_batch(batch: Sequence[Dict[str, torch.Tensor]]) -> List[Dict[str, torch.Tensor]]:
    return list(batch)


def split_by_fraction(items: Sequence, val_fraction: float, seed: int = 0) -> Tuple[List, List]:
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")
    if len(items) < 2:
        raise ValueError("Need at least two items to create a train/val split")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(items))
    val_size = max(1, int(round(len(items) * val_fraction)))
    if val_size >= len(items):
        val_size = len(items) - 1
    val_indices = set(order[:val_size])
    (train, val) = ([], [])
    for idx, item in enumerate(items):
        (val if idx in val_indices else train).append(item)
    return (train, val)


__all__ = [
    "STSampleInfo",
    "WSISampleInfo",
    "TargetNormalizer",
    "collect_term_ids",
    "discover_st_samples",
    "discover_wsi_samples",
    "STPatchDataset",
    "STSampleGraphDataset",
    "WSIBulkDataset",
    "compute_st_target_normalizer",
    "compute_bulk_target_normalizer",
    "collate_patch_batch",
    "collate_bulk_batch",
    "split_by_fraction",
]
