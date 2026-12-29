from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from vqa.planning.question_router import ANSWERABLE, OUT_OF_SCOPE, PARTIAL, RoutedQuestion

PROJECT_ROOT = Path(__file__).resolve().parents[2]
AXIS_REVIEW_CSV = (
    PROJECT_ROOT / "configs/datasets/panel_pancancer_curated_axis_annotation_review.csv"
)


def _load_axis_meta() -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    if not AXIS_REVIEW_CSV.exists():
        return meta
    with AXIS_REVIEW_CSV.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            axis_id = str(row.get("curated_axis_id") or "").strip()
            if not axis_id:
                continue
            example_terms = [
                term.strip()
                for term in str(row.get("example_terms") or "").split("|")
                if term.strip()
            ]
            meta[axis_id] = {
                "axis_label_human": str(row.get("proposed_display_label_en") or "").strip()
                or axis_id,
                "axis_program_label": str(row.get("curated_axis_label") or "").strip(),
                "axis_description": str(row.get("curated_axis_description") or "").strip(),
                "representative_terms": example_terms[:8],
            }
    return meta


AXIS_META = _load_axis_meta()


@lru_cache(maxsize=16)
def _csv_evidence(path: str, mtime_ns: int, size: int) -> tuple[dict, ...]:
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return tuple((dict(row) for row in csv.DictReader(stream)))


def evidence_table(path: str) -> list[dict]:
    p = Path(path)
    stat = p.stat()
    return [dict(r) for r in _csv_evidence(str(p.resolve()), stat.st_mtime_ns, stat.st_size)]


def current_sec_records(report: dict) -> list[dict]:
    source = report.get("sec_state") or {}
    if not source.get("dictionary_uri"):
        return []
    definitions = evidence_table(source["dictionary_uri"])
    values = source.get("values_in_dictionary_order", [])
    if len(definitions) != len(values):
        raise ValueError("SEC values and frozen dictionary have different lengths")
    import re

    rows = []
    for index, (definition, value) in enumerate(zip(definitions, values)):
        column = definition["model_column"]
        h = re.search("gaussian_h([0-9.]+)", column)
        rows.append(
            {
                "feature": column,
                "value": value,
                "dictionary_index": index,
                "pcep": definition.get("pcep"),
                "family": definition.get("family"),
                "definition": definition.get("feature_definition"),
                "h": float(h.group(1)) if h else None,
                "h_unit": "source patch-grid units" if h else None,
                "source_path": source.get("source_path"),
                "dictionary_uri": source["dictionary_uri"],
                "source_sample_id": source.get("source_sample_id"),
                "scope": "case_model_derived_SEC; not a clinical outcome",
            }
        )
    from vqa.spatial.sec_semantics import enrich_sec_record

    return [enrich_sec_record(row) for row in rows]


def _norm(value: Any) -> str:
    text = str(value or "").strip()
    return text


def _lower(value: Any) -> str:
    return _norm(value).lower()


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except Exception:
        return default
    if out != out:
        return default
    return out


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def load_case_bundle(
    path: str | Path, case_index: int = 0
) -> tuple[dict[str, Any], dict[str, Any]]:
    path = Path(path).expanduser().resolve()
    bundle = json.loads(path.read_text(encoding="utf-8"))
    case_report: dict[str, Any]
    if isinstance(bundle, list):
        if not bundle:
            raise ValueError("case bundle is empty")
        case_report = bundle[case_index]
    else:
        case_report = bundle
    if "report" in case_report and isinstance(case_report["report"], dict):
        case_report = case_report["report"]
    if (
        isinstance(bundle, dict)
        and "mechanism" not in case_report
        and str(bundle.get("txgame_uri") or "").strip()
    ):
        from vqa.evidence.ecology import adapt_formal_ecology_bundle

        case_report = adapt_formal_ecology_bundle(bundle, bundle_path=path)
    if not isinstance(case_report, dict) or "mechanism" not in case_report:
        raise ValueError("Input JSON is not a valid PathoEcology case bundle/report.")
    return (bundle, case_report)


def _match_score(text: str, focus_entities: list[str]) -> int:
    if not focus_entities:
        return 0
    lowered = _lower(text)
    return sum((1 for token in focus_entities if _lower(token) in lowered))


def _select_axes(
    case_report: dict[str, Any], focus_entities: list[str], top_k: int
) -> list[dict[str, Any]]:
    mechanism = _as_dict(case_report.get("mechanism"))
    retrieval = _as_dict(case_report.get("retrieval"))
    rows: list[dict[str, Any]] = []
    for entry in _as_list(mechanism.get("top_axes")):
        item = _as_dict(entry)
        axis_id = _norm(item.get("id") or item.get("axis_id"))
        rows.append(
            {
                "axis_id": axis_id,
                "axis_label": axis_id,
                "score": _safe_float(item.get("score")),
                "source": "mechanism.top_axes",
                "citation_id": f"axis:{axis_id}" if axis_id else "",
            }
        )
    for entry in _as_list(retrieval.get("axis_evidence")):
        item = _as_dict(entry)
        axis_id = _norm(item.get("axis_id") or item.get("definition"))
        rows.append(
            {
                "axis_id": axis_id,
                "axis_label": _norm(item.get("definition") or axis_id),
                "score": _safe_float(item.get("score")),
                "source": "retrieval.axis_evidence",
                "citation_id": f"axis:{axis_id}" if axis_id else "",
            }
        )
    rows.sort(
        key=lambda x: (
            _match_score(f"{x.get('axis_id')} {x.get('axis_label')}", focus_entities),
            _safe_float(x.get("score")),
        ),
        reverse=True,
    )
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for row in rows:
        key = _norm(row.get("axis_id") or row.get("axis_label"))
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(row)
    if not out:
        return []
    scores = [_safe_float(row.get("score")) for row in out]
    min_score = min(scores)
    max_score = max(scores)
    n = len(out)
    enriched: list[dict[str, Any]] = []
    for rank, row in enumerate(out, start=1):
        raw_score = _safe_float(row.get("score"))
        if max_score > min_score:
            normalized = (raw_score - min_score) / (max_score - min_score)
        else:
            normalized = 1.0
        percentile = 1.0 - (rank - 1) / max(1, n - 1) if n > 1 else 1.0
        meta = AXIS_META.get(_norm(row.get("axis_id")), {})
        enriched.append(
            {
                **row,
                "axis_rank": rank,
                "axis_raw_score": raw_score,
                "axis_normalized_score": normalized,
                "axis_percentile": percentile,
                "axis_label_human": _norm(
                    meta.get("axis_label_human") or row.get("axis_label") or row.get("axis_id")
                ),
                "axis_program_label": _norm(meta.get("axis_program_label")),
                "axis_description": _norm(meta.get("axis_description")),
                "representative_terms": list(meta.get("representative_terms") or []),
            }
        )
        if len(enriched) >= top_k:
            break
    return enriched


def _select_regions(
    case_report: dict[str, Any], focus_entities: list[str], top_k: int
) -> list[dict[str, Any]]:
    mechanism = _as_dict(case_report.get("mechanism"))
    rows: list[dict[str, Any]] = []
    for idx, entry in enumerate(_as_list(mechanism.get("spatial_regions"))):
        item = _as_dict(entry)
        region_id = _norm(item.get("region_id") or f"region_{idx + 1}")
        role = _norm(
            item.get("role") or item.get("dominant_role") or item.get("region_role") or "unknown"
        )
        terms = []
        for raw_term in _as_list(item.get("top_terms"))[:5]:
            term = _as_dict(raw_term)
            term_id = _norm(term.get("id") or term.get("term_id") or term.get("name"))
            if term_id:
                terms.append(term_id)
        bbox_x1 = _safe_float(item.get("bbox_x1"), default=float("nan"))
        bbox_y1 = _safe_float(item.get("bbox_y1"), default=float("nan"))
        bbox_x2 = _safe_float(item.get("bbox_x2"), default=float("nan"))
        bbox_y2 = _safe_float(item.get("bbox_y2"), default=float("nan"))
        rows.append(
            {
                "region_id": region_id,
                "role": role,
                "role_status": "unassigned"
                if role.lower() in {"", "unknown", "unassigned"}
                else "assigned",
                "saliency": _safe_float(item.get("saliency") or item.get("region_score")),
                "saliency_q_bh": _safe_float(item.get("saliency_q_bh"), default=1.0),
                "matched_terms": terms,
                "bbox_x1": None if bbox_x1 != bbox_x1 else bbox_x1,
                "bbox_y1": None if bbox_y1 != bbox_y1 else bbox_y1,
                "bbox_x2": None if bbox_x2 != bbox_x2 else bbox_x2,
                "bbox_y2": None if bbox_y2 != bbox_y2 else bbox_y2,
                "source": "mechanism.spatial_regions",
                "citation_id": f"region:{region_id}",
            }
        )
    rows.sort(
        key=lambda x: (
            _match_score(
                " ".join(x.get("matched_terms") or []) + " " + _norm(x.get("role")), focus_entities
            ),
            _safe_float(x.get("saliency")),
        ),
        reverse=True,
    )
    return rows[:top_k]


def _select_motifs(
    case_report: dict[str, Any], focus_entities: list[str], top_k: int
) -> list[dict[str, Any]]:
    mechanism = _as_dict(case_report.get("mechanism"))
    rows: list[dict[str, Any]] = []
    for idx, entry in enumerate(_as_list(mechanism.get("ecology_motifs"))):
        item = _as_dict(entry)
        motif = _norm(
            item.get("motif")
            or item.get("motif_type")
            or item.get("name")
            or item.get("ecology_state")
        )
        rows.append(
            {
                "motif_id": motif or f"motif_{idx + 1}",
                "motif_label": motif or f"motif_{idx + 1}",
                "score": max(
                    _safe_float(item.get("score")),
                    _safe_float(item.get("motif_score")),
                    _safe_float(item.get("fraction")),
                    _safe_float(item.get("burden")),
                ),
                "source": "mechanism.ecology_motifs",
                "citation_id": f"motif:{motif or f'motif_{idx + 1}'}",
            }
        )
    for entry in _as_list(mechanism.get("conflict_synergy")):
        item = _as_dict(entry)
        motif = _norm(item.get("ecology_state") or item.get("state") or item.get("dominant_role"))
        if not motif:
            continue
        rows.append(
            {
                "motif_id": motif,
                "motif_label": motif,
                "score": max(
                    _safe_float(item.get("evidence_confidence")),
                    _safe_float(item.get("synergy_score")),
                    _safe_float(item.get("conflict_score")),
                    _safe_float(item.get("global_score")),
                ),
                "source": "mechanism.conflict_synergy",
                "citation_id": f"motif:{motif}",
            }
        )
    rows.sort(
        key=lambda x: (
            _match_score(_norm(x.get("motif_label")), focus_entities),
            _safe_float(x.get("score")),
        ),
        reverse=True,
    )
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for row in rows:
        key = _norm(row.get("motif_id"))
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(row)
        if len(out) >= top_k:
            break
    return out


def _select_targets(
    case_report: dict[str, Any], focus_entities: list[str], top_k: int
) -> list[dict[str, Any]]:
    therapeutics = _as_dict(case_report.get("therapeutics"))
    retrieval = _as_dict(case_report.get("retrieval"))
    rows: list[dict[str, Any]] = []
    for entry in _as_list(therapeutics.get("targets")):
        item = _as_dict(entry)
        gene = _norm(item.get("gene_symbol") or item.get("gene") or item.get("target"))
        if not gene:
            continue
        rows.append(
            {
                "gene_symbol": gene,
                "target_score": max(
                    _safe_float(item.get("final_target_score")),
                    _safe_float(item.get("overall_confidence")),
                ),
                "clinical_confidence": _safe_float(item.get("clinical_confidence")),
                "source": "therapeutics.targets",
                "citation_id": f"target:{gene}",
            }
        )
    for entry in _as_list(retrieval.get("target_evidence")):
        item = _as_dict(entry)
        gene = _norm(item.get("gene_symbol") or item.get("gene"))
        if not gene:
            continue
        rows.append(
            {
                "gene_symbol": gene,
                "target_score": _safe_float(item.get("final_target_score")),
                "clinical_confidence": _safe_float(item.get("clinical_confidence")),
                "source": "retrieval.target_evidence",
                "citation_id": f"target:{gene}",
            }
        )
    rows.sort(
        key=lambda x: (
            _match_score(_norm(x.get("gene_symbol")), focus_entities),
            _safe_float(x.get("target_score")),
        ),
        reverse=True,
    )
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for row in rows:
        key = _norm(row.get("gene_symbol"))
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(row)
        if len(out) >= top_k:
            break
    return out


def _select_drugs_and_chains(
    case_report: dict[str, Any], focus_entities: list[str], top_k: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    therapeutics = _as_dict(case_report.get("therapeutics"))
    drug_rows: list[dict[str, Any]] = []
    for entry in _as_list(therapeutics.get("drugs")):
        item = _as_dict(entry)
        drug_name = _norm(item.get("drug_name"))
        gene = _norm(item.get("gene_symbol"))
        if not drug_name:
            continue
        drug_rows.append(
            {
                "drug_name": drug_name,
                "gene_symbol": gene,
                "drug_score": _safe_float(item.get("drug_score")),
                "approved": bool(item.get("approved")),
                "source_db": _norm(item.get("source_db")),
                "citation_id": f"drug:{drug_name}",
            }
        )
    chain_rows: list[dict[str, Any]] = []
    for entry in _as_list(therapeutics.get("evidence_chains")):
        item = _as_dict(entry)
        drug_name = _norm(item.get("drug_name"))
        gene = _norm(item.get("target_gene") or item.get("gene_symbol"))
        supporting = [str(x) for x in _as_list(item.get("supporting_pathways"))[:5]]
        chain_rows.append(
            {
                "drug_name": drug_name,
                "gene_symbol": gene,
                "verdict": _norm(item.get("verdict")),
                "adjusted_drug_score_final": _safe_float(
                    item.get("adjusted_drug_score_final") or item.get("adjusted_drug_score")
                ),
                "supporting_pathways": supporting,
                "pathway_link_type": _norm(item.get("pathway_link_type")),
                "inference_reason": _norm(item.get("inference_reason")),
                "citation_id": f"chain:{gene}|{drug_name}",
            }
        )
    counter_rows: list[dict[str, Any]] = []
    for entry in _as_list(therapeutics.get("counterfactual_checks")):
        item = _as_dict(entry)
        drug_name = _norm(item.get("drug_name"))
        gene = _norm(item.get("gene_symbol"))
        counter_rows.append(
            {
                "drug_name": drug_name,
                "gene_symbol": gene,
                "counterfactual_verdict": _norm(item.get("counterfactual_verdict")),
                "reason": _norm(item.get("reason")),
                "adjusted_drug_score_final": _safe_float(item.get("adjusted_drug_score_final")),
                "citation_id": f"counterfactual:{gene}|{drug_name}",
            }
        )

    def rank_key(row: dict[str, Any]) -> tuple:
        text = f"{row.get('drug_name', '')} {row.get('gene_symbol', '')}"
        return (
            _match_score(text, focus_entities),
            _safe_float(row.get("adjusted_drug_score_final") or row.get("drug_score")),
        )

    drug_rows.sort(key=rank_key, reverse=True)
    chain_rows.sort(key=rank_key, reverse=True)
    counter_rows.sort(key=rank_key, reverse=True)
    return (drug_rows[:top_k], chain_rows[:top_k], counter_rows[:top_k])


def retrieve_evidence(
    case_report: dict[str, Any],
    routed: RoutedQuestion,
    *,
    top_axes: int = 5,
    top_regions: int = 5,
    top_motifs: int = 5,
    top_targets: int = 5,
    top_drugs: int = 5,
) -> dict[str, Any]:
    clinical_context = _as_dict(case_report.get("clinical_context"))
    case_context = {
        "sample_id": _norm(case_report.get("sample_id")),
        "cancer_type": _norm(
            clinical_context.get("cancer_type") or clinical_context.get("tumor_type")
        ),
    }
    if routed.answerability == OUT_OF_SCOPE:
        return {
            "case_context": case_context,
            "retrieval_trace": [],
            "supporting_axes": [],
            "supporting_regions": [],
            "supporting_motifs": [],
            "supporting_targets": [],
            "supporting_drugs": [],
            "supporting_evidence_chains": [],
            "supporting_counterfactual_checks": [],
        }
    axes = (
        _select_axes(case_report, routed.focus_entities, top_axes)
        if "axes" in routed.evidence_targets
        else []
    )
    regions = (
        _select_regions(case_report, routed.focus_entities, top_regions)
        if "regions" in routed.evidence_targets
        else []
    )
    motifs = (
        _select_motifs(case_report, routed.focus_entities, top_motifs)
        if "ecology_motifs" in routed.evidence_targets
        else []
    )
    targets = (
        _select_targets(case_report, routed.focus_entities, top_targets)
        if "targets" in routed.evidence_targets
        else []
    )
    (drugs, chains, counter) = (
        _select_drugs_and_chains(case_report, routed.focus_entities, top_drugs)
        if any(
            (
                x in routed.evidence_targets
                for x in ["drugs", "evidence_chains", "counterfactual_checks"]
            )
        )
        else ([], [], [])
    )
    trace: list[dict[str, Any]] = []
    for group_name, rows in [
        ("axes", axes),
        ("regions", regions),
        ("motifs", motifs),
        ("targets", targets),
        ("drugs", drugs),
        ("evidence_chains", chains),
        ("counterfactual_checks", counter),
    ]:
        for rank, row in enumerate(rows, start=1):
            trace.append(
                {
                    "group": group_name,
                    "rank": rank,
                    "citation_id": row.get("citation_id"),
                    "source": row.get("source"),
                    "focus_match_count": _match_score(
                        " ".join((str(v) for v in row.values())), routed.focus_entities
                    ),
                }
            )
    if routed.answerability == ANSWERABLE and (
        not any([axes, regions, motifs, targets, drugs, chains, counter])
    ):
        routed = RoutedQuestion(
            question_type=routed.question_type,
            answerability=PARTIAL,
            evidence_targets=routed.evidence_targets,
            focus_entities=routed.focus_entities,
            rationale=routed.rationale + " Structured evidence was limited for this case.",
        )
    return {
        "case_context": case_context,
        "routed_question": {
            "question_type": routed.question_type,
            "answerability": routed.answerability,
            "evidence_targets": routed.evidence_targets,
            "focus_entities": routed.focus_entities,
            "rationale": routed.rationale,
        },
        "retrieval_trace": trace,
        "supporting_axes": axes,
        "supporting_regions": regions,
        "supporting_motifs": motifs,
        "supporting_targets": targets,
        "supporting_drugs": drugs,
        "supporting_evidence_chains": chains,
        "supporting_counterfactual_checks": counter,
    }
