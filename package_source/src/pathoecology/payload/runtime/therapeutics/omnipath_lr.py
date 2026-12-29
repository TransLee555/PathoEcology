from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

_TRUE_VALUES = {"1", "true", "t", "yes", "y"}


def _to_bool(series: pd.Series) -> pd.Series:
    if series is None:
        return pd.Series(dtype=bool)
    return series.astype(str).str.strip().str.lower().isin(_TRUE_VALUES)


def _norm_gene_symbol(series: pd.Series) -> pd.Series:
    out = series.astype(str).str.strip().str.upper()
    return out.replace({"": np.nan, "NAN": np.nan})


def _load_intercell_roles(intercell_path: Path) -> tuple[set[str], set[str]]:
    usecols = ["genesymbol", "transmitter", "receiver", "secreted"]
    df = pd.read_csv(intercell_path, sep="\t", usecols=usecols, dtype=str, low_memory=False)
    df["genesymbol"] = _norm_gene_symbol(df["genesymbol"])
    df.dropna(subset=["genesymbol"], inplace=True)
    transmitter = _to_bool(df["transmitter"]) | _to_bool(df["secreted"])
    receiver = _to_bool(df["receiver"])
    tx_genes = set(df.loc[transmitter, "genesymbol"].dropna().unique().tolist())
    rx_genes = set(df.loc[receiver, "genesymbol"].dropna().unique().tolist())
    return (tx_genes, rx_genes)


def load_or_build_omnipath_lr_pairs(
    intercell_path: Path,
    interactions_path: Path,
    cache_path: Path | None = None,
    chunksize: int = 1000000,
) -> pd.DataFrame:
    expected_cols = ["ligand_gene", "receptor_gene", "interaction_count", "lr_pair_weight"]
    if cache_path is not None:
        cache_path = Path(cache_path)
        if cache_path.exists():
            cached = pd.read_parquet(cache_path)
            if all((col in cached.columns for col in expected_cols)):
                out = cached[expected_cols].copy()
                out["ligand_gene"] = _norm_gene_symbol(out["ligand_gene"])
                out["receptor_gene"] = _norm_gene_symbol(out["receptor_gene"])
                out.dropna(subset=["ligand_gene", "receptor_gene"], inplace=True)
                out["interaction_count"] = (
                    pd.to_numeric(out["interaction_count"], errors="coerce").fillna(0).astype(int)
                )
                out["lr_pair_weight"] = (
                    pd.to_numeric(out["lr_pair_weight"], errors="coerce").fillna(0.0).astype(float)
                )
                return out.drop_duplicates(["ligand_gene", "receptor_gene"]).reset_index(drop=True)
    (tx_genes, rx_genes) = _load_intercell_roles(Path(intercell_path))
    if not tx_genes or not rx_genes:
        return pd.DataFrame(columns=expected_cols)
    usecols = [
        "source_genesymbol",
        "target_genesymbol",
        "ligrecextra",
        "consensus_direction",
        "is_directed",
    ]
    pair_counts: dict[tuple[str, str], int] = {}
    chunk_iter = pd.read_csv(
        interactions_path,
        sep="\t",
        usecols=usecols,
        dtype=str,
        low_memory=False,
        chunksize=chunksize,
    )
    for chunk in chunk_iter:
        chunk["source_genesymbol"] = _norm_gene_symbol(chunk["source_genesymbol"])
        chunk["target_genesymbol"] = _norm_gene_symbol(chunk["target_genesymbol"])
        chunk.dropna(subset=["source_genesymbol", "target_genesymbol"], inplace=True)
        if chunk.empty:
            continue
        lr_mask = _to_bool(chunk["ligrecextra"])
        dir_mask = _to_bool(chunk["consensus_direction"]) | _to_bool(chunk["is_directed"])
        sub = chunk.loc[lr_mask & dir_mask, ["source_genesymbol", "target_genesymbol"]].copy()
        if sub.empty:
            continue
        src = sub["source_genesymbol"]
        tgt = sub["target_genesymbol"]
        forward_mask = src.isin(tx_genes) & tgt.isin(rx_genes)
        reverse_mask = tgt.isin(tx_genes) & src.isin(rx_genes)
        forward = sub.loc[forward_mask, ["source_genesymbol", "target_genesymbol"]].copy()
        forward.columns = ["ligand_gene", "receptor_gene"]
        reverse = sub.loc[reverse_mask, ["target_genesymbol", "source_genesymbol"]].copy()
        reverse.columns = ["ligand_gene", "receptor_gene"]
        pairs = pd.concat([forward, reverse], ignore_index=True)
        if pairs.empty:
            continue
        counts = pairs.value_counts(["ligand_gene", "receptor_gene"])
        for (ligand, receptor), count in counts.items():
            key = (str(ligand), str(receptor))
            pair_counts[key] = pair_counts.get(key, 0) + int(count)
    if not pair_counts:
        out = pd.DataFrame(columns=expected_cols)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            out.to_parquet(cache_path, index=False)
        return out
    out = pd.DataFrame(
        [
            {"ligand_gene": ligand, "receptor_gene": receptor, "interaction_count": int(count)}
            for ((ligand, receptor), count) in pair_counts.items()
        ]
    )
    max_count = int(out["interaction_count"].max())
    if max_count <= 1:
        out["lr_pair_weight"] = 1.0
    else:
        out["lr_pair_weight"] = np.log1p(out["interaction_count"].astype(float)) / np.log1p(
            float(max_count)
        )
    out.sort_values(
        ["interaction_count", "ligand_gene", "receptor_gene"],
        ascending=[False, True, True],
        inplace=True,
    )
    out.reset_index(drop=True, inplace=True)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(cache_path, index=False)
    return out
