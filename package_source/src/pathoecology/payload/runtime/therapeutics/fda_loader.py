from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pandas as pd


def normalize_drug_key(value: object) -> str:
    text = str(value or "").strip().upper()
    if not text or text == "NAN":
        return ""
    for ch in "-_/(),.;:":
        text = text.replace(ch, " ")
    return " ".join(text.split())


def _drug_name_aliases(value: object) -> set[str]:
    key = normalize_drug_key(value)
    if not key:
        return set()
    aliases = {key}
    suffixes = [
        "HYDROCHLORIDE",
        "HCL",
        "SODIUM",
        "POTASSIUM",
        "CALCIUM",
        "MAGNESIUM",
        "MESYLATE",
        "BESYLATE",
        "TOSYLATE",
        "PHOSPHATE",
        "SULFATE",
        "SULPHATE",
        "ACETATE",
        "MALEATE",
        "TARTRATE",
        "CITRATE",
        "SUCCINATE",
        "FUMARATE",
        "LACTATE",
        "HYDROBROMIDE",
    ]
    parts = key.split()
    while len(parts) > 1 and parts[-1] in suffixes:
        parts = parts[:-1]
        aliases.add(" ".join(parts))
    for sep in [" AND ", " WITH ", " || "]:
        if sep in key:
            aliases.update((normalize_drug_key(x) for x in key.split(sep)))
    return {x for x in aliases if x}


def _read_tsv(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, sep="\t", dtype=str)


def _iter_annotation_names(path: Path) -> Iterable[str]:
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    annotations = payload.get("Annotations", {}) if isinstance(payload, dict) else {}
    rows = annotations.get("Annotation", []) if isinstance(annotations, dict) else []
    if not isinstance(rows, list):
        return []
    out = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = row.get("Name")
        if name:
            out.append(str(name))
    return out


def load_fda_approved_drug_names(path: Path) -> set[str]:
    path = Path(path)
    names: set[str] = set()
    products = _read_tsv(path / "Products.txt")
    if not products.empty:
        for col in ["DrugName", "ActiveIngredient"]:
            if col not in products.columns:
                continue
            for value in products[col].dropna().tolist():
                names.update(_drug_name_aliases(value))
    for json_name in [
        "PubChemAnnotations_DrugsFDA_FDA-Approved-Drugs-Compound.json",
        "PubChemAnnotations_DrugsFDA_Human-Drugs-Compound.json",
    ]:
        for value in _iter_annotation_names(path / json_name):
            names.update(_drug_name_aliases(value))
    return {x for x in names if x}
