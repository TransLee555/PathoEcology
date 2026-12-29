from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Sequence

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTABILITY_PATH = PROJECT_ROOT / "configs/datasets/panel_pancancer_reportability.tsv"
CORE = "core"
CONTEXT = "context"
APPENDIX = "appendix"


def _norm_term_id(value: Any) -> str:
    return str(value or "").strip()


@lru_cache(maxsize=1)
def load_reportability_table() -> dict[str, dict[str, Any]]:
    if not REPORTABILITY_PATH.exists():
        return {}
    try:
        df = pd.read_csv(REPORTABILITY_PATH, sep="\t")
    except Exception:
        return {}
    if df.empty or "term_id" not in df.columns:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for _, row in df.iterrows():
        term_id = _norm_term_id(row.get("term_id"))
        if not term_id:
            continue
        report_class = _norm_term_id(row.get("reportability_class")).lower() or APPENDIX
        if report_class not in {CORE, CONTEXT, APPENDIX}:
            report_class = APPENDIX
        out[term_id] = {
            "reportability_class": report_class,
            "reportability_score": float(row.get("reportability_score", 0.0) or 0.0),
            "meta_label": _norm_term_id(row.get("meta_label")),
            "filter_reason": _norm_term_id(row.get("filter_reason")),
            "positive_hits": _norm_term_id(row.get("positive_hits")),
            "negative_hits": _norm_term_id(row.get("negative_hits")),
        }
    return out


def term_reportability(term_id: Any) -> dict[str, Any]:
    tid = _norm_term_id(term_id)
    meta = load_reportability_table().get(tid)
    if meta is None:
        return {
            "reportability_class": APPENDIX,
            "reportability_score": 0.0,
            "meta_label": "",
            "filter_reason": "missing_reportability_annotation",
            "positive_hits": "",
            "negative_hits": "",
        }
    return dict(meta)


def annotate_term_entry(entry: dict[str, Any]) -> dict[str, Any]:
    out = dict(entry)
    tid = out.get("id") or out.get("term_id") or out.get("name")
    out.update(term_reportability(tid))
    return out


def annotate_term_entries(entries: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [annotate_term_entry(x) for x in entries if isinstance(x, dict)]


def filter_terms_by_reportability(
    entries: Iterable[dict[str, Any]], allowed: Sequence[str] = (CORE,)
) -> list[dict[str, Any]]:
    allowed_set = {str(x).lower() for x in allowed}
    out = []
    for entry in annotate_term_entries(entries):
        if str(entry.get("reportability_class") or APPENDIX).lower() in allowed_set:
            out.append(entry)
    return out


def is_term_allowed(term_id: Any, allowed: Sequence[str] = (CORE, CONTEXT)) -> bool:
    return str(term_reportability(term_id).get("reportability_class") or APPENDIX).lower() in {
        str(x).lower() for x in allowed
    }


def role_display_label(role: Any) -> str:
    role_text = str(role or "unknown").strip().lower()
    mapping = {
        "tumor": "model-assigned tumor-like patches",
        "stroma": "model-assigned stroma-like patches",
        "til_rich": "model-assigned TIL-like patches",
        "necrosis": "model-assigned necrosis-like patches",
        "adipose": "model-assigned adipose-like patches",
        "other": "model-assigned other patches",
        "unknown": "unassigned patches",
    }
    return mapping.get(role_text, f"model-assigned {role_text}-like patches")
