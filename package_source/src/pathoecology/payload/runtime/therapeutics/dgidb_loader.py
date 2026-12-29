from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass
class DGIdbTables:
    genes: pd.DataFrame
    drugs: pd.DataFrame
    interactions: pd.DataFrame
    categories: pd.DataFrame


def _read_tsv(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, sep="\t")


def load_dgidb_tables(
    genes_path: Path, drugs_path: Path, interactions_path: Path, categories_path: Path
) -> DGIdbTables:
    genes = _read_tsv(genes_path)
    drugs = _read_tsv(drugs_path)
    interactions = _read_tsv(interactions_path)
    categories = _read_tsv(categories_path)
    if not interactions.empty:
        rename_map = {
            "gene_name": "gene_symbol",
            "drug_name": "drug_name",
            "interaction_type": "interaction_type",
            "interaction_score": "interaction_score",
            "interaction_source_db_name": "source_db",
            "approved": "approved",
            "anti_neoplastic": "anti_neoplastic",
        }
        for old, new in rename_map.items():
            if old in interactions.columns:
                interactions.rename(columns={old: new}, inplace=True)
        interactions["interaction_score"] = pd.to_numeric(
            interactions.get("interaction_score"), errors="coerce"
        )
        interactions["approved"] = (
            interactions.get("approved", False).astype(str).str.upper() == "TRUE"
        )
        interactions["anti_neoplastic"] = (
            interactions.get("anti_neoplastic", False).astype(str).str.upper() == "TRUE"
        )
        interactions["gene_symbol"] = interactions["gene_symbol"].astype(str)
        interactions["drug_name"] = interactions["drug_name"].astype(str)
    return DGIdbTables(genes=genes, drugs=drugs, interactions=interactions, categories=categories)
