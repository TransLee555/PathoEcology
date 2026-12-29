from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import numpy as np

try:
    import pandas as pd
except ModuleNotFoundError:
    pd = None
import torch
import torch.nn as nn


@dataclass(frozen=True)
class AxisProjection:
    axis_ids: List[str]
    matrix: torch.Tensor


def _require_pandas() -> None:
    if pd is None:
        raise ImportError(
            (
                "pandas is required to load the term-to-axis projection. Install pandas or switch "
                "to synthetic mode."
            )
        )


def _read_axis_map_table(path: Path) -> "pd.DataFrame":
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if suffix in {".tsv", ".txt"}:
        return pd.read_csv(path, sep="\t")
    if suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported axis map format: {path}")


def load_axis_projection(term_ids: Sequence[str], term2axis_path: Path) -> AxisProjection:
    _require_pandas()
    df = _read_axis_map_table(Path(term2axis_path))
    if "term_id" not in df.columns:
        raise RuntimeError(f"Axis map is missing required column 'term_id': {term2axis_path}")
    incidence_cols = [c for c in df.columns if str(c).startswith("CUR_AXIS_")]
    if incidence_cols:
        keep_cols = ["term_id"] + incidence_cols
        meta_cols = [
            c
            for c in ("term_name", "reportability_class", "reportability_score")
            if c in df.columns
        ]
        df = df[keep_cols + meta_cols].copy()
        df["term_id"] = df["term_id"].astype(str)
        df = df[df["term_id"].isin(term_ids)].drop_duplicates("term_id", keep="first")
        if df.empty:
            raise RuntimeError("Axis incidence table does not overlap with provided term ids")
        axis_ids = sorted(incidence_cols)
        term_to_idx = {term: idx for (idx, term) in enumerate(term_ids)}
        proj = np.zeros((len(term_ids), len(axis_ids)), dtype=np.float32)
        for _, row in df.iterrows():
            term_idx = term_to_idx.get(str(row["term_id"]))
            if term_idx is None:
                continue
            for axis_idx, axis_id in enumerate(axis_ids):
                value = float(row.get(axis_id, 0.0) or 0.0)
                if value > 0:
                    proj[term_idx, axis_idx] = value
        col_sums = proj.sum(axis=0, keepdims=True)
        col_sums[col_sums <= 0] = 1.0
        proj = proj / col_sums
        matrix = torch.from_numpy(proj)
        return AxisProjection(axis_ids=axis_ids, matrix=matrix)
    axis_col = None
    for candidate in ("curated_axis_id", "axis_id"):
        if candidate in df.columns:
            axis_col = candidate
            break
    if axis_col is None:
        raise RuntimeError(
            f"Axis map must contain one of ['curated_axis_id', 'axis_id']: {term2axis_path}"
        )
    df = df[["term_id", axis_col]].copy()
    df["term_id"] = df["term_id"].astype(str)
    df[axis_col] = df[axis_col].astype(str)
    df = df[df["term_id"].isin(term_ids)]
    df = df[df[axis_col].astype(str).str.len() > 0]
    if df.empty:
        raise RuntimeError("Axis map does not overlap with provided term ids")
    axis_ids = sorted(df[axis_col].astype(str).unique().tolist())
    term_to_idx = {term: idx for (idx, term) in enumerate(term_ids)}
    axis_to_terms = {
        axis_id: df[df[axis_col] == axis_id]["term_id"].tolist() for axis_id in axis_ids
    }
    proj = np.zeros((len(term_ids), len(axis_ids)), dtype=np.float32)
    for axis_idx, axis_id in enumerate(axis_ids):
        members = axis_to_terms[axis_id]
        if not members:
            continue
        weight = 1.0 / len(members)
        for term in members:
            term_idx = term_to_idx.get(term)
            if term_idx is not None:
                proj[term_idx, axis_idx] = weight
    matrix = torch.from_numpy(proj)
    return AxisProjection(axis_ids=axis_ids, matrix=matrix)


def project_targets(targets: torch.Tensor, axis_projection: torch.Tensor) -> torch.Tensor:
    return targets @ axis_projection


class SimpleTermAxisModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        term_count: int,
        axis_projection: AxisProjection,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.term_count = term_count
        self.axis_ids = axis_projection.axis_ids
        self.mlp = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, term_count),
        )
        self.register_buffer("axis_projection", axis_projection.matrix)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        term_logits = self.mlp(x)
        axis_logits = term_logits @ self.axis_projection
        return (term_logits, axis_logits)


__all__ = ["AxisProjection", "load_axis_projection", "project_targets", "SimpleTermAxisModel"]
