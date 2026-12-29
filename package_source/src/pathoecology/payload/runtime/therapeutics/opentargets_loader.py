from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd


def _iter_parquet_files(path: Path) -> list[Path]:
    path = Path(path)
    if path.is_file():
        return [path] if path.suffix.lower() == ".parquet" else []
    if not path.exists():
        return []
    direct = sorted(path.glob("*.parquet"))
    if direct:
        return direct
    return sorted(path.rglob("*.parquet"))


def _load_frames(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    files = _iter_parquet_files(Path(path))
    if not files:
        return pd.DataFrame()
    frames: list[pd.DataFrame] = []
    for file in files:
        try:
            if columns is None:
                frames.append(pd.read_parquet(file))
            else:
                frames.append(pd.read_parquet(file, columns=columns))
        except Exception:
            try:
                frames.append(pd.read_parquet(file))
            except Exception:
                continue
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, axis=0, ignore_index=True)


def _normalize_gene_symbol(value: object) -> str:
    text = str(value or "").strip().upper()
    if not text or text == "NAN":
        return ""
    return text


def _normalize_disease_name(value: object) -> str:
    text = str(value or "").strip().lower()
    if not text or text == "nan":
        return ""
    return " ".join(text.replace("_", " ").split())


def _resolve_ot_root(path: Path) -> Path:
    path = Path(path)
    if path.name in {
        "target",
        "association_overall_direct",
        "association_by_datasource_direct",
        "evidence_cancer_gene_census",
        "evidence_clinical_precedence",
        "evidence_cancer_biomarkers",
        "evidence_reactome",
        "drug_mechanism_of_action",
    }:
        return path.parent
    return path


@lru_cache(maxsize=8)
def _load_target_symbol_map_cached(root_str: str) -> dict[str, str]:
    root = Path(root_str)
    target_dir = root / "target"
    target_df = _load_frames(target_dir)
    if target_df.empty:
        return {}
    id_col = "id" if "id" in target_df.columns else None
    sym_col = "approvedSymbol" if "approvedSymbol" in target_df.columns else None
    if id_col is None or sym_col is None:
        return {}
    sub = target_df[[id_col, sym_col]].dropna()
    sub[sym_col] = sub[sym_col].map(_normalize_gene_symbol)
    sub = sub[sub[sym_col] != ""].drop_duplicates(id_col)
    return {str(k): str(v) for (k, v) in zip(sub[id_col].tolist(), sub[sym_col].tolist())}


def _with_gene_symbol(df: pd.DataFrame, base_path: Path) -> pd.DataFrame:
    if df.empty:
        return df
    root = _resolve_ot_root(base_path)
    id_to_symbol = _load_target_symbol_map_cached(str(root.resolve()))
    if "targetId" in df.columns:
        df["gene_symbol"] = df["targetId"].astype(str).map(id_to_symbol).fillna("")
    else:
        df["gene_symbol"] = ""
    if "targetFromSourceId" in df.columns:
        src = df["targetFromSourceId"].astype(str)
        src_symbol = src.where(~src.str.startswith("ENSG"), "")
        df["gene_symbol"] = df["gene_symbol"].where(df["gene_symbol"] != "", src_symbol)
    df["gene_symbol"] = df["gene_symbol"].map(_normalize_gene_symbol)
    return df


def load_ot_target_table(path: Path) -> pd.DataFrame:
    df = _load_frames(Path(path))
    if df.empty:
        return pd.DataFrame(columns=["id", "approvedSymbol", "proteinIds"])
    if "approvedSymbol" not in df.columns:
        df["approvedSymbol"] = None
    if "proteinIds" not in df.columns:
        df["proteinIds"] = [[] for _ in range(len(df))]
    if "id" not in df.columns:
        return pd.DataFrame(columns=["id", "approvedSymbol", "proteinIds"])
    return df[["id", "approvedSymbol", "proteinIds"]]


def load_ot_overall_associations(path: Path) -> pd.DataFrame:
    df = _load_frames(Path(path))
    if df.empty:
        return pd.DataFrame(columns=["gene_symbol", "disease_name", "ot_overall_score"])
    df = _with_gene_symbol(df, Path(path))
    if "associationScore" in df.columns:
        df["ot_overall_score"] = pd.to_numeric(df["associationScore"], errors="coerce")
    elif "score" in df.columns:
        df["ot_overall_score"] = pd.to_numeric(df["score"], errors="coerce")
    else:
        df["ot_overall_score"] = 0.0
    disease_col_candidates = [
        "diseaseName",
        "diseaseFromSource",
        "disease",
        "diseaseId",
        "diseaseFromSourceMappedId",
    ]
    disease_col = next((c for c in disease_col_candidates if c in df.columns), None)
    if disease_col is None:
        df["disease_name"] = ""
    else:
        df["disease_name"] = df[disease_col].map(_normalize_disease_name)
    out = df.loc[
        df["gene_symbol"] != "", ["gene_symbol", "disease_name", "ot_overall_score"]
    ].copy()
    out["ot_overall_score"] = out["ot_overall_score"].fillna(0.0).astype(float).clip(lower=0.0)
    out = out.groupby(["gene_symbol", "disease_name"], as_index=False)["ot_overall_score"].max()
    return out


def load_ot_datasource_associations(path: Path) -> pd.DataFrame:
    df = _load_frames(Path(path))
    if df.empty:
        return pd.DataFrame(columns=["gene_symbol", "disease_name", "ot_datasource_score"])
    df = _with_gene_symbol(df, Path(path))
    score_col = (
        "associationScore"
        if "associationScore" in df.columns
        else "score"
        if "score" in df.columns
        else None
    )
    if score_col is None:
        df["ot_datasource_score"] = 0.0
    else:
        df["ot_datasource_score"] = pd.to_numeric(df[score_col], errors="coerce").fillna(0.0)
    disease_col_candidates = [
        "diseaseName",
        "diseaseFromSource",
        "disease",
        "diseaseId",
        "diseaseFromSourceMappedId",
    ]
    disease_col = next((c for c in disease_col_candidates if c in df.columns), None)
    if disease_col is None:
        df["disease_name"] = ""
    else:
        df["disease_name"] = df[disease_col].map(_normalize_disease_name)
    out = df.loc[
        df["gene_symbol"] != "", ["gene_symbol", "disease_name", "ot_datasource_score"]
    ].copy()
    out["ot_datasource_score"] = out["ot_datasource_score"].astype(float).clip(lower=0.0)
    out = out.groupby(["gene_symbol", "disease_name"], as_index=False)["ot_datasource_score"].max()
    return out


def _binary_evidence_flag(
    df: pd.DataFrame, score_col_candidates: list[str], flag_name: str
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["gene_symbol", flag_name])
    score_col = next((c for c in score_col_candidates if c in df.columns), None)
    if score_col is None:
        flag = pd.Series(1.0, index=df.index, dtype=float)
    else:
        flag = pd.to_numeric(df[score_col], errors="coerce").fillna(0.0).astype(float)
    out = pd.DataFrame(
        {"gene_symbol": df["gene_symbol"].map(_normalize_gene_symbol), flag_name: flag}
    )
    out = out[out["gene_symbol"] != ""]
    out = out.groupby("gene_symbol", as_index=False)[flag_name].max()
    out[flag_name] = (out[flag_name] > 0).astype(float)
    return out


def load_ot_cgc_evidence(path: Path) -> pd.DataFrame:
    df = _load_frames(Path(path))
    if df.empty:
        return pd.DataFrame(columns=["gene_symbol", "cgc_flag"])
    df = _with_gene_symbol(df, Path(path))
    return _binary_evidence_flag(
        df, score_col_candidates=["score", "resourceScore"], flag_name="cgc_flag"
    )


def load_ot_clinical_precedence_evidence(path: Path) -> pd.DataFrame:
    df = _load_frames(Path(path))
    if df.empty:
        return pd.DataFrame(columns=["gene_symbol", "clinical_precedence_flag"])
    df = _with_gene_symbol(df, Path(path))
    out = _binary_evidence_flag(
        df, score_col_candidates=["score"], flag_name="clinical_precedence_flag"
    )
    if "clinicalStage" in df.columns:
        stage_df = df.loc[df["clinicalStage"].astype(str).str.strip() != "", ["gene_symbol"]].copy()
        stage_df["gene_symbol"] = stage_df["gene_symbol"].map(_normalize_gene_symbol)
        stage_df = stage_df[stage_df["gene_symbol"] != ""].drop_duplicates()
        if not stage_df.empty:
            stage_df["clinical_precedence_flag"] = 1.0
            out = pd.concat([out, stage_df], axis=0, ignore_index=True)
            out = out.groupby("gene_symbol", as_index=False)["clinical_precedence_flag"].max()
    return out


def load_ot_biomarker_evidence(path: Path) -> pd.DataFrame:
    df = _load_frames(Path(path))
    if df.empty:
        return pd.DataFrame(columns=["gene_symbol", "biomarker_flag"])
    df = _with_gene_symbol(df, Path(path))
    return _binary_evidence_flag(df, score_col_candidates=["score"], flag_name="biomarker_flag")


def _context_evidence_table(
    df: pd.DataFrame,
    path: Path,
    flag_name: str,
    score_col_candidates: list[str],
    allow_clinical_stage: bool = False,
) -> pd.DataFrame:
    columns = ["gene_symbol", "disease_name", flag_name]
    if df is None or df.empty:
        return pd.DataFrame(columns=columns)
    work = _with_gene_symbol(df.copy(), Path(path))
    disease_candidates = [
        "diseaseFromSource",
        "diseaseName",
        "disease_name",
        "disease",
        "diseaseId",
        "diseaseFromSourceMappedId",
    ]
    disease_col = next((c for c in disease_candidates if c in work.columns), None)
    if disease_col is None:
        return pd.DataFrame(columns=columns)
    work["disease_name"] = work[disease_col].map(_normalize_disease_name)
    score_col = next((c for c in score_col_candidates if c in work.columns), None)
    if score_col is None:
        flag = pd.Series(1.0, index=work.index, dtype=float)
    else:
        flag = pd.to_numeric(work[score_col], errors="coerce").fillna(0.0)
    if allow_clinical_stage and "clinicalStage" in work.columns:
        stage_flag = work["clinicalStage"].fillna("").astype(str).str.strip().ne("").astype(float)
        flag = pd.concat([flag.astype(float), stage_flag], axis=1).max(axis=1)
    out = pd.DataFrame(
        {
            "gene_symbol": work["gene_symbol"].map(_normalize_gene_symbol),
            "disease_name": work["disease_name"],
            flag_name: (flag > 0).astype(float),
        }
    )
    out = out[(out["gene_symbol"] != "") & (out["disease_name"] != "")]
    if out.empty:
        return pd.DataFrame(columns=columns)
    return out.groupby(["gene_symbol", "disease_name"], as_index=False)[flag_name].max()


def load_ot_clinical_precedence_context_evidence(path: Path) -> pd.DataFrame:
    df = _load_frames(Path(path))
    return _context_evidence_table(
        df, Path(path), "clinical_precedence_context_flag", ["score"], allow_clinical_stage=True
    )


def load_ot_biomarker_context_evidence(path: Path) -> pd.DataFrame:
    df = _load_frames(Path(path))
    return _context_evidence_table(
        df, Path(path), "biomarker_context_flag", ["score"], allow_clinical_stage=False
    )


def _drug_candidate_columns() -> list[str]:
    return [
        "gene_symbol",
        "drug_name",
        "interaction_type",
        "source_db",
        "disease_context",
        "interaction_score",
        "approved",
        "anti_neoplastic",
        "approval_scope",
    ]


def _as_list(value: object) -> list[object]:
    if isinstance(value, list):
        out: list[object] = []
        for item in value:
            if isinstance(item, (list, tuple)) or hasattr(item, "tolist"):
                out.extend(_as_list(item))
            else:
                out.append(item)
        return out
    if isinstance(value, tuple):
        return _as_list(list(value))
    if hasattr(value, "tolist"):
        return _as_list(value.tolist())
    if value is None:
        return []
    try:
        if pd.isna(value):
            return []
    except Exception:
        pass
    return [value]


def _refs_have_source(refs: object, token: str) -> bool:
    token = token.lower()
    for ref in _as_list(refs):
        if not isinstance(ref, dict):
            continue
        source = str(ref.get("source") or "").lower()
        if token in source:
            return True
    return False


def _looks_oncology(value: object) -> bool:
    text = str(value or "").lower()
    keywords = [
        "cancer",
        "carcinoma",
        "neoplasm",
        "tumor",
        "tumour",
        "leukemia",
        "lymphoma",
        "melanoma",
        "sarcoma",
        "myeloma",
        "glioma",
        "adenocarcinoma",
    ]
    return any((k in text for k in keywords))


def _finalize_drug_candidates(df: pd.DataFrame) -> pd.DataFrame:
    columns = _drug_candidate_columns()
    if df is None or df.empty:
        return pd.DataFrame(columns=columns)
    out = df.copy()
    defaults = {
        "gene_symbol": "",
        "drug_name": "",
        "interaction_type": "",
        "source_db": "",
        "disease_context": "",
        "interaction_score": 0.0,
        "approved": False,
        "anti_neoplastic": False,
        "approval_scope": "",
    }
    for col, default in defaults.items():
        if col not in out.columns:
            out[col] = default

    def _bool_value(v):
        if isinstance(v, (bool, np.bool_)):
            return bool(v)
        if pd.isna(v):
            return False
        if isinstance(v, (int, float, np.integer, np.floating)):
            return bool(v)
        return str(v).strip().lower() in {"1", "true", "yes", "y", "approved"}

    out["gene_symbol"] = out["gene_symbol"].fillna("").astype(str).str.strip().str.upper()
    out["drug_name"] = out["drug_name"].fillna("").astype(str).str.strip()
    for col in ["interaction_type", "source_db", "disease_context", "approval_scope"]:
        out[col] = out[col].fillna("").astype(str).str.strip()
    out["interaction_score"] = (
        pd.to_numeric(out["interaction_score"], errors="coerce").fillna(0.0).clip(lower=0.0)
    )
    out["approved"] = out["approved"].map(_bool_value)
    out["anti_neoplastic"] = out["anti_neoplastic"].map(_bool_value)
    out = out[out["gene_symbol"].ne("") & out["drug_name"].ne("")].copy()
    if out.empty:
        return pd.DataFrame(columns=columns)
    out["_disease_context_list"] = out["disease_context"].map(
        lambda x: [z.strip() for z in str(x).split(";") if z.strip()] or [""]
    )
    out = out.explode("_disease_context_list", ignore_index=True)
    out["disease_context"] = out["_disease_context_list"].fillna("").astype(str).str.strip()
    out.drop(columns=["_disease_context_list"], inplace=True)
    identity_cols = [
        "gene_symbol",
        "drug_name",
        "interaction_type",
        "source_db",
        "disease_context",
        "approved",
        "anti_neoplastic",
        "approval_scope",
    ]
    out.sort_values("interaction_score", ascending=False, inplace=True)
    out = out.drop_duplicates(subset=identity_cols, keep="first").reset_index(drop=True)
    for col in columns:
        if col not in out.columns:
            out[col] = np.nan
    return out[columns]


def load_ot_drug_moa_candidates(path: Path) -> pd.DataFrame:
    df = _load_frames(Path(path))
    if df.empty:
        return pd.DataFrame(columns=_drug_candidate_columns())
    root = _resolve_ot_root(Path(path))
    id_to_symbol = _load_target_symbol_map_cached(str(root.resolve()))
    rows = []
    for _, row in df.iterrows():
        targets = [
            _normalize_gene_symbol(id_to_symbol.get(str(t), str(t)))
            for t in _as_list(row.get("targets"))
        ]
        targets = [g for g in targets if g and (not g.startswith("ENSG"))]
        chembl_ids = [str(x).strip() for x in _as_list(row.get("chemblIds")) if str(x).strip()]
        if not targets or not chembl_ids:
            continue
        action = str(row.get("actionType") or "").strip()
        mechanism = str(row.get("mechanismOfAction") or "").strip()
        interaction_type = "; ".join([x for x in [action, mechanism] if x])
        approved = _refs_have_source(row.get("references"), "dailymed")
        for gene in targets:
            for chembl_id in chembl_ids:
                drug_name = (
                    chembl_id if chembl_id.upper().startswith("CHEMBL") else f"CHEMBL:{chembl_id}"
                )
                rows.append(
                    {
                        "gene_symbol": gene,
                        "drug_name": drug_name,
                        "interaction_type": interaction_type or "drug_mechanism_of_action",
                        "source_db": "OpenTargets:drug_moa",
                        "disease_context": "",
                        "interaction_score": 0.7,
                        "approved": approved,
                        "anti_neoplastic": False,
                        "approval_scope": "drug_level" if approved else "",
                    }
                )
    return _finalize_drug_candidates(pd.DataFrame(rows))


def load_ot_clinical_drug_candidates(path: Path) -> pd.DataFrame:
    df = _load_frames(Path(path))
    if df.empty:
        return pd.DataFrame(columns=_drug_candidate_columns())
    df = _with_gene_symbol(df, Path(path))
    if "drugFromSource" not in df.columns:
        return pd.DataFrame(columns=_drug_candidate_columns())
    score = pd.to_numeric(df.get("score"), errors="coerce").fillna(0.0).clip(lower=0.0)
    stage = (
        df["clinicalStage"].fillna("").astype(str)
        if "clinicalStage" in df.columns
        else pd.Series("", index=df.index)
    )
    disease = (
        df["diseaseFromSource"].fillna("").astype(str)
        if "diseaseFromSource" in df.columns
        else pd.Series("", index=df.index)
    )
    indication_approval = stage.str.upper().eq("APPROVAL")
    out = pd.DataFrame(
        {
            "gene_symbol": df["gene_symbol"],
            "drug_name": df["drugFromSource"],
            "interaction_type": "clinical_precedence:" + stage,
            "source_db": "OpenTargets:clinical_precedence",
            "disease_context": disease,
            "interaction_score": score,
            "approved": indication_approval,
            "anti_neoplastic": disease.map(_looks_oncology),
            "approval_scope": np.where(indication_approval, "indication_specific", ""),
        }
    )
    return _finalize_drug_candidates(out)


def load_ot_biomarker_drug_candidates(path: Path) -> pd.DataFrame:
    df = _load_frames(Path(path))
    if df.empty:
        return pd.DataFrame(columns=_drug_candidate_columns())
    df = _with_gene_symbol(df, Path(path))
    if "drugFromSource" not in df.columns:
        return pd.DataFrame(columns=_drug_candidate_columns())
    score = pd.to_numeric(df.get("score"), errors="coerce").fillna(0.0).clip(lower=0.0)
    confidence = (
        df["confidence"].fillna("").astype(str)
        if "confidence" in df.columns
        else pd.Series("", index=df.index)
    )
    disease = (
        df["diseaseFromSource"].fillna("").astype(str)
        if "diseaseFromSource" in df.columns
        else pd.Series("", index=df.index)
    )
    indication_approval = confidence.str.contains("FDA", case=False, na=False)
    out = pd.DataFrame(
        {
            "gene_symbol": df["gene_symbol"],
            "drug_name": df["drugFromSource"],
            "interaction_type": "cancer_biomarker:" + confidence,
            "source_db": "OpenTargets:cancer_biomarkers",
            "disease_context": disease,
            "interaction_score": score,
            "approved": indication_approval,
            "anti_neoplastic": True,
            "approval_scope": np.where(indication_approval, "indication_specific", ""),
        }
    )
    return _finalize_drug_candidates(out)
