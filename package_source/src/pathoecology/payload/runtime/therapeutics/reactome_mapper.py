from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)
PATHWAY_ID_CANDIDATES = ["pathwayId", "pathway_id", "pathwayIdFromSource", "pathway.id", "pathway"]
PATHWAY_NAME_CANDIDATES = ["pathwayName", "pathway_name", "pathway.displayName"]
GENE_SYMBOL_CANDIDATES = [
    "targetFromSourceId",
    "targetFromSourceName",
    "targetGeneSymbol",
    "targetSymbol",
    "geneSymbol",
    "approvedSymbol",
]
TERM_NAME_CANDIDATES = ["display_name", "displayName", "name", "term_name"]


def _normalize_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower()


def _load_parquet_dir(directory: Path, columns: Optional[Sequence[str]] = None) -> pd.DataFrame:
    directory = directory.expanduser()
    if not directory.exists() or not directory.is_dir():
        LOGGER.warning("Reactome evidence directory missing: %s", directory)
        return pd.DataFrame(columns=list(columns or []))
    frames: List[pd.DataFrame] = []
    for file in sorted(directory.glob("*.parquet")):
        try:
            frames.append(pd.read_parquet(file, columns=columns))
        except Exception as exc:
            LOGGER.warning("Failed to read %s: %s", file, exc)
    if not frames:
        return pd.DataFrame(columns=list(columns or []))
    return pd.concat(frames, axis=0, ignore_index=True)


def _first_column(df: pd.DataFrame, candidates: Sequence[str]) -> Optional[str]:
    for name in candidates:
        if name in df.columns:
            return name
    return None


def _build_protein_symbol_map(target_table_df: Optional[pd.DataFrame]) -> Dict[str, str]:
    if target_table_df is None or target_table_df.empty:
        return {}
    mapping: Dict[str, str] = {}
    for _, row in target_table_df.iterrows():
        symbol = row.get("approvedSymbol")
        if not isinstance(symbol, str) or not symbol.strip():
            continue
        symbol = symbol.strip()
        proteins = row.get("proteinIds")
        entries: List[object]
        if proteins is None:
            entries = []
        elif isinstance(proteins, (list, tuple)):
            entries = list(proteins)
        elif isinstance(proteins, dict):
            entries = [proteins]
        elif hasattr(proteins, "tolist"):
            entries = proteins.tolist()
        else:
            entries = [proteins]
        for entry in entries:
            if isinstance(entry, dict):
                pid = entry.get("id")
            else:
                pid = entry
            if not isinstance(pid, str):
                continue
            pid_norm = pid.strip().upper()
            if pid_norm:
                mapping[pid_norm] = symbol
    return mapping


def build_reactome_term_gene_map(
    term_table_df: pd.DataFrame,
    ot_evidence_reactome_dir: Path,
    target_table_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    if term_table_df is None or term_table_df.empty:
        LOGGER.warning("Term table empty; cannot build Reactome map")
        return pd.DataFrame(
            columns=["term_id", "gene_symbol", "pathway_support_weight", "evidence_count"]
        )
    evidence_df = _load_parquet_dir(ot_evidence_reactome_dir)
    if evidence_df.empty:
        LOGGER.warning("Reactome evidence parquet directory empty: %s", ot_evidence_reactome_dir)
        return pd.DataFrame(
            columns=["term_id", "gene_symbol", "pathway_support_weight", "evidence_count"]
        )
    if "pathways" in evidence_df.columns and (
        not any((col in evidence_df.columns for col in PATHWAY_ID_CANDIDATES))
    ):
        expanded = evidence_df.explode("pathways")
        expanded["pathwayIdFromSource"] = expanded["pathways"].apply(
            lambda entry: entry.get("id") if isinstance(entry, dict) else None
        )
        expanded["pathwayName"] = expanded["pathways"].apply(
            lambda entry: entry.get("name") if isinstance(entry, dict) else None
        )
        evidence_df = expanded.drop(columns=["pathways"])
    pathway_id_col = _first_column(evidence_df, PATHWAY_ID_CANDIDATES)
    pathway_name_col = _first_column(evidence_df, PATHWAY_NAME_CANDIDATES)
    gene_col = _first_column(evidence_df, GENE_SYMBOL_CANDIDATES)
    if gene_col is None:
        LOGGER.error("Unable to find gene symbol column in Reactome evidence")
        return pd.DataFrame(
            columns=["term_id", "gene_symbol", "pathway_support_weight", "evidence_count"]
        )
    work = evidence_df[
        [c for c in [pathway_id_col, pathway_name_col, gene_col] if c is not None]
    ].copy()
    work[gene_col] = work[gene_col].astype(str).str.strip()
    work = work[work[gene_col].astype(bool)]
    if work.empty:
        LOGGER.warning("Reactome evidence contains no gene symbols")
        return pd.DataFrame(
            columns=["term_id", "gene_symbol", "pathway_support_weight", "evidence_count"]
        )
    protein_symbol_map = _build_protein_symbol_map(target_table_df)
    term_table = term_table_df.copy()
    term_id_col = "term_id" if "term_id" in term_table.columns else term_table.columns[0]
    term_name_col = _first_column(term_table, TERM_NAME_CANDIDATES) or term_id_col
    term_table["term_id_norm"] = _normalize_series(term_table[term_id_col])
    term_table["term_name_norm"] = _normalize_series(term_table[term_name_col])
    id_map = dict(zip(term_table["term_id_norm"], term_table[term_id_col]))
    name_map = dict(zip(term_table["term_name_norm"], term_table[term_id_col]))
    name_lookup = dict(zip(term_table[term_id_col], term_table[term_name_col]))
    if pathway_id_col is not None:
        work["pathway_id_norm"] = _normalize_series(work[pathway_id_col])
    else:
        work["pathway_id_norm"] = ""
    if pathway_name_col is not None:
        work["pathway_name_norm"] = _normalize_series(work[pathway_name_col])
    else:
        work["pathway_name_norm"] = ""
    work["term_id"] = work["pathway_id_norm"].map(id_map)
    missing_mask = work["term_id"].isna()
    work.loc[missing_mask, "term_id"] = work.loc[missing_mask, "pathway_name_norm"].map(name_map)
    work.dropna(subset=["term_id"], inplace=True)
    if work.empty:
        LOGGER.warning("No Reactome evidence matched provided term table")
        return pd.DataFrame(
            columns=["term_id", "gene_symbol", "pathway_support_weight", "evidence_count"]
        )
    raw_gene = work[gene_col].astype(str).str.strip()
    if protein_symbol_map:
        upper = raw_gene.str.upper()
        mapped = [
            protein_symbol_map.get(key, raw)
            for (key, raw) in zip(upper.tolist(), raw_gene.tolist())
        ]
        work["gene_symbol"] = mapped
    else:
        work["gene_symbol"] = raw_gene
    work = work[work["gene_symbol"].astype(bool)]
    work["source"] = "reactome_evidence"
    work["pathway_support_weight"] = 1.0
    agg = (
        work.groupby(["term_id", "gene_symbol"], as_index=False)
        .agg(
            evidence_count=("gene_symbol", "size"),
            pathway_support_weight=("pathway_support_weight", "sum"),
        )
        .reset_index(drop=True)
    )
    agg["term_name"] = agg["term_id"].map(name_lookup).fillna(agg["term_id"])
    agg["source"] = "reactome_evidence"
    return agg[
        [
            "term_id",
            "term_name",
            "gene_symbol",
            "pathway_support_weight",
            "evidence_count",
            "source",
        ]
    ]


def _collect_scores(obj: Any) -> Dict[str, float]:
    scores: Dict[str, float] = {}

    def _add(term_id: Any, score: Any) -> None:
        if term_id is None or score is None:
            return
        try:
            val = float(score)
        except Exception:
            return
        if not np.isfinite(val):
            return
        scores[str(term_id)] = val

    if isinstance(obj, dict):
        for key, value in obj.items():
            _add(key, value)
    elif isinstance(obj, list):
        for entry in obj:
            if isinstance(entry, dict):
                _add(
                    entry.get("id") or entry.get("term_id") or entry.get("term"),
                    entry.get("score") or entry.get("value"),
                )
    elif isinstance(obj, str):
        try:
            parsed = json.loads(obj)
        except Exception:
            parsed = None
        if parsed is not None:
            scores.update(_collect_scores(parsed))
    return scores


def _parse_term_scores(row: pd.Series) -> Dict[str, float]:
    scores = _collect_scores(row.get("term_scores"))
    if scores:
        return scores
    return _collect_scores(row.get("top_terms"))


def expand_terms_to_genes_for_samples(
    sample_df: pd.DataFrame, reactome_map_df: pd.DataFrame, top_k_terms: int, min_term_score: float
) -> pd.DataFrame:
    if sample_df is None or sample_df.empty or reactome_map_df is None or reactome_map_df.empty:
        return pd.DataFrame(
            columns=[
                "sample_id",
                "term_id",
                "term_score",
                "gene_symbol",
                "pathway_support_weight",
                "term_gene_support",
            ]
        )
    term_records: List[Dict[str, Any]] = []
    min_term_score = float(min_term_score)
    for _, row in sample_df.iterrows():
        scores = _parse_term_scores(row)
        if not scores:
            continue
        items = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        if top_k_terms > 0:
            items = items[:top_k_terms]
        sample_id = row.get("sample_id", "")
        for term_id, score in items:
            try:
                score_val = float(score)
            except Exception:
                continue
            if not np.isfinite(score_val) or score_val < min_term_score:
                continue
            term_records.append(
                {"sample_id": sample_id, "term_id": str(term_id), "term_score": score_val}
            )
    if not term_records:
        return pd.DataFrame(
            columns=[
                "sample_id",
                "term_id",
                "term_score",
                "gene_symbol",
                "pathway_support_weight",
                "term_gene_support",
            ]
        )
    term_df = pd.DataFrame(term_records)
    merged = term_df.merge(reactome_map_df, on="term_id", how="left")
    merged.dropna(subset=["gene_symbol"], inplace=True)
    if merged.empty:
        return pd.DataFrame(
            columns=[
                "sample_id",
                "term_id",
                "term_score",
                "gene_symbol",
                "pathway_support_weight",
                "term_gene_support",
            ]
        )
    if "pathway_support_weight" not in merged.columns:
        merged["pathway_support_weight"] = 1.0
    merged["term_gene_support"] = merged["term_score"].astype(float) * merged[
        "pathway_support_weight"
    ].astype(float)
    cols = [
        "sample_id",
        "term_id",
        "term_score",
        "gene_symbol",
        "pathway_support_weight",
        "term_gene_support",
        "term_name",
        "evidence_count",
        "source",
    ]
    for col in cols:
        if col not in merged.columns:
            merged[col] = np.nan if col in {"term_name", "source"} else 0.0
    return merged[cols]
