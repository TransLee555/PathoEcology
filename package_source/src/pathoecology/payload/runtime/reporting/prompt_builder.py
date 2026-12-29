from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, List

import pandas as pd
from therapeutics.report_contract import (
    CONTEXTUAL_ONLY,
    REPORTABLE_EXPLORATORY,
    REPORTABLE_HIGH_PRIORITY,
    evidence_tier_rank,
    reportable_status_rank,
)

from reporting.report_schema import SampleReport
from reporting.reportability import CONTEXT, CORE, filter_terms_by_reportability

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TERM_TABLE_PATH = PROJECT_ROOT / "vendor/PLM/pathways/term_table.parquet"
AXIS_KB_PATH = PROJECT_ROOT / "configs/datasets/panel_pancancer_curated_axis_kb.json"


def _clean_label(value: Any) -> str:
    text = str(value or "").strip()
    text = text.replace("_", " ")
    while "  " in text:
        text = text.replace("  ", " ")
    return text


@lru_cache(maxsize=1)
def _load_term_name_map() -> dict[str, str]:
    if not TERM_TABLE_PATH.exists():
        return {}
    try:
        df = pd.read_parquet(TERM_TABLE_PATH)
    except Exception:
        return {}
    if df.empty:
        return {}
    id_col = next((c for c in ["term_id", "id", "term", "termID"] if c in df.columns), None)
    name_col = next(
        (c for c in ["term_name", "name", "display_name", "description"] if c in df.columns), None
    )
    if id_col is None or name_col is None:
        return {}
    out: dict[str, str] = {}
    for term_id, term_name in zip(df[id_col].tolist(), df[name_col].tolist()):
        term_id_text = str(term_id or "").strip()
        term_name_text = str(term_name or "").strip()
        if not term_id_text or not term_name_text:
            continue
        out[term_id_text] = term_name_text
    return out


@lru_cache(maxsize=1)
def _load_axis_name_map() -> dict[str, str]:
    if not AXIS_KB_PATH.exists():
        return {}
    try:
        entries = json.loads(AXIS_KB_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}
    out: dict[str, str] = {}
    if not isinstance(entries, list):
        return out
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        axis_id = str(entry.get("axis_id") or "").strip()
        canonical_name = str(entry.get("canonical_name") or "").strip()
        if axis_id and canonical_name:
            out[axis_id] = canonical_name
    return out


def _resolve_term_label(entry: dict) -> str:
    explicit_name = _clean_label(entry.get("name"))
    term_id = _clean_label(entry.get("id"))
    if explicit_name:
        return explicit_name
    if not term_id:
        return ""
    if re.fullmatch("GO:\\d{4,}", term_id):
        mapped = _load_term_name_map().get(term_id, "")
        if mapped:
            return f"{_clean_label(mapped)} [{term_id}]"
    return term_id


def _resolve_axis_label(entry: dict) -> str:
    explicit_name = _clean_label(entry.get("name"))
    axis_id = _clean_label(entry.get("id"))
    if explicit_name and (
        not re.fullmatch("CUR[\\s_]?AXIS[\\s_]*\\d{1,3}", explicit_name, flags=re.IGNORECASE)
    ):
        return explicit_name
    if axis_id:
        axis_id_norm = re.sub("\\s+", "_", axis_id.strip().upper())
        axis_id_norm = re.sub(
            "CUR_?AXIS_?(\\d+)$", lambda m: f"CUR_AXIS_{int(m.group(1)):02d}", axis_id_norm
        )
        mapped = _load_axis_name_map().get(axis_id_norm, "") or _load_axis_name_map().get(
            axis_id, ""
        )
        if mapped:
            return f"{_clean_label(mapped)} [{axis_id_norm}]"
    return axis_id


def _format_role_short(role: Any) -> str:
    role_text = str(role or "unknown").strip().lower()
    mapping = {
        "tumor": "tumor-like patches",
        "stroma": "stroma-like patches",
        "til_rich": "TIL-like patches",
        "necrosis": "necrosis-like patches",
        "adipose": "adipose-like patches",
        "other": "other patches",
        "unknown": "unassigned patches",
    }
    return mapping.get(role_text, f"{role_text}-like patches")


def _is_reportable_target(entry: dict) -> bool:
    if not isinstance(entry, dict):
        return False
    explicit_status = str(entry.get("reportable_status") or "").strip()
    if explicit_status:
        return explicit_status in {REPORTABLE_HIGH_PRIORITY, REPORTABLE_EXPLORATORY}
    try:
        overall = float(entry.get("overall_confidence", 0.0) or 0.0)
    except Exception:
        overall = 0.0
    try:
        final_score = float(entry.get("final_target_score", 0.0) or 0.0)
    except Exception:
        final_score = 0.0
    try:
        mechanism = float(entry.get("mechanism_confidence", 0.0) or 0.0)
    except Exception:
        mechanism = 0.0
    try:
        spatial = float(entry.get("spatial_confidence", 0.0) or 0.0)
    except Exception:
        spatial = 0.0
    try:
        clinical = float(entry.get("clinical_confidence", 0.0) or 0.0)
    except Exception:
        clinical = 0.0
    return final_score >= 0.1 and overall >= 0.25 and (max(mechanism, spatial, clinical) >= 0.25)


def _format_entries(entries: List[dict], top_k: int, default: str) -> str:
    if not entries:
        return default
    formatted: List[str] = []
    seen: set[str] = set()
    for entry in entries[:top_k]:
        label = _resolve_term_label(entry)
        if not label:
            continue
        if label in seen:
            continue
        seen.add(label)
        score = entry.get("score") or entry.get("support")
        if score is not None:
            formatted.append(f"{label} (score={float(score):.2f})")
        else:
            formatted.append(label)
    return "; ".join(formatted) if formatted else default


def _format_axis_entries(entries: List[dict], top_k: int, default: str) -> str:
    if not entries:
        return default
    formatted: List[str] = []
    seen: set[str] = set()
    for entry in entries[:top_k]:
        label = _resolve_axis_label(entry)
        if not label or label in seen:
            continue
        seen.add(label)
        score = entry.get("score") or entry.get("support")
        if score is not None:
            formatted.append(f"{label} (score={float(score):.2f})")
        else:
            formatted.append(label)
    return "; ".join(formatted) if formatted else default


def _format_core_entries(entries: List[dict], top_k: int, default: str) -> str:
    return _format_entries(filter_terms_by_reportability(entries, allowed=(CORE,)), top_k, default)


def _format_context_entries(entries: List[dict], top_k: int, default: str) -> str:
    return _format_entries(
        filter_terms_by_reportability(entries, allowed=(CONTEXT,)), top_k, default
    )


def _format_ecology_summary(summary: dict, language: str) -> str:
    if not summary:
        return "No sample-level ecology summary was available."

    def _sf(value: Any, default: float = 0.0) -> float:
        try:
            return float(value)
        except Exception:
            return default

    dominant = str(summary.get("dominant_interaction_mode") or "diffuse")
    role_div = _sf(summary.get("role_diversity"))
    motif_div = _sf(summary.get("motif_diversity"))
    tumor_til = _sf(summary.get("tumor_til_interface_fraction"))
    tumor_stroma = _sf(summary.get("tumor_stroma_interface_fraction"))
    til_stroma = _sf(summary.get("til_stroma_interface_fraction"))
    interaction_fractions = dict(summary.get("interaction_fractions") or {})
    coloc = _sf(interaction_fractions.get("co_localized"))
    excl = _sf(interaction_fractions.get("excluded"))
    comp = _sf(interaction_fractions.get("compartmentalized"))
    return (
        f"dominant interaction mode={dominant}; role diversity={role_div:.2f}; motif "
        f"diversity={motif_div:.2f}; tumor-TIL interface={tumor_til:.2f}; tumor-stroma "
        f"interface={tumor_stroma:.2f}; TIL-stroma interface={til_stroma:.2f}; interaction "
        f"fractions co-localized={coloc:.2f}, excluded={excl:.2f}, compartmentalized={comp:.2f}"
    )


def _format_axis_field_stats(axis_field_stats: List[dict], top_k: int, language: str) -> str:
    if not axis_field_stats:
        return "No axis-field summary was available."
    parts: List[str] = []
    for row in axis_field_stats[:top_k]:
        axis_id = _resolve_axis_label(
            {"id": row.get("axis_id") or row.get("id"), "name": row.get("name")}
        )
        burden = float(row.get("field_burden") or row.get("burden") or 0.0)
        primary = float(row.get("primary_fraction") or 0.0)
        hotspot = float(row.get("hotspot_fraction") or 0.0)
        parts.append(
            (
                f"{axis_id}: burden={burden:.2f}, primary_fraction={primary:.2f}, "
                f"hotspot_fraction={hotspot:.2f}"
            )
        )
    return "; ".join(parts)


def _format_ecology_motifs(motifs: List[dict], top_k: int, language: str) -> str:
    if not motifs:
        return "No ecology motifs were summarized."
    parts: List[str] = []
    for row in motifs[:top_k]:
        motif = str(row.get("motif_type") or row.get("motif_id") or "motif")
        score = float(row.get("motif_score") or 0.0)
        inst = int(row.get("instance_count") or 0)
        parts.append(f"{motif}: score={score:.2f}, instances={inst}")
    return "; ".join(parts)


def _format_supporting_terms(entries: List[dict], top_k: int, default: str) -> str:
    allowed = filter_terms_by_reportability(entries, allowed=(CORE, CONTEXT))
    return _format_entries(allowed, top_k, default)


def _format_regions(regions: List[dict], top_k: int, language: str) -> str:
    if not regions:
        return "No salient patch-level spatial evidence detected."

    def _safe_float(value: Any, default: float) -> float:
        try:
            return float(value)
        except Exception:
            return default

    sorted_regions = sorted(
        regions,
        key=lambda region: (
            -int(bool(region.get("hotspot_significant", 0))),
            _safe_float(region.get("saliency_q_bh", 1.0), 1.0),
            -_safe_float(region.get("saliency", 0.0), 0.0),
        ),
    )
    desc: List[str] = []
    for region in sorted_regions[:top_k]:
        rid = region.get("region_id") or "region"
        sal = float(region.get("saliency", 0.0))
        sig_flag = int(bool(region.get("hotspot_significant", 0)))
        q_val = _safe_float(region.get("saliency_q_bh", 1.0), 1.0)
        centroid = region.get("centroid") or {}
        cx = None
        cy = None
        if (
            isinstance(centroid, dict)
            and centroid.get("x") is not None
            and (centroid.get("y") is not None)
        ):
            cx = centroid.get("x")
            cy = centroid.get("y")
        elif region.get("centroid_x") is not None and region.get("centroid_y") is not None:
            cx = region.get("centroid_x")
            cy = region.get("centroid_y")
        elif (
            region.get("bbox_x1") is not None
            and region.get("bbox_x2") is not None
            and (region.get("bbox_y1") is not None)
            and (region.get("bbox_y2") is not None)
        ):
            cx = 0.5 * (float(region.get("bbox_x1")) + float(region.get("bbox_x2")))
            cy = 0.5 * (float(region.get("bbox_y1")) + float(region.get("bbox_y2")))
        if cx is not None and cy is not None:
            coords = f"({float(cx):.0f}, {float(cy):.0f})"
        else:
            coords = "(coordinates missing)"
        reportable_region_terms = filter_terms_by_reportability(
            region.get("top_terms", []) if isinstance(region.get("top_terms"), list) else [],
            allowed=(CORE, CONTEXT),
        )
        terms = ", ".join(
            (_clean_label(t.get("id") or t.get("term_id")) for t in reportable_region_terms[:2])
        )
        sig_text = "significant" if sig_flag else "non-significant"
        desc.append(
            (
                f"{rid} salient patch score={sal:.2f}, q={q_val:.3g}, {sig_text}, location "
                f"{coords}, supporting pathways: {terms or 'NA'}"
            )
        )
    return "; ".join(desc)


def _format_targets(targets: List[dict], top_k: int, language: str) -> str:
    if not targets:
        return "No high-confidence targets were selected."
    items: List[str] = []
    seen: set[str] = set()
    gated = [tgt for tgt in targets if _is_reportable_target(tgt)]
    if not gated:
        return "No targets reached the reportable confidence threshold."
    for tgt in gated:
        gene = tgt.get("gene_symbol") or tgt.get("gene") or "?"
        if gene in seen:
            continue
        score = float(tgt.get("final_target_score", 0.0) or 0.0)
        if score < 0.1:
            continue
        seen.add(str(gene))
        score = float(tgt.get("final_target_score", 0.0))
        mech = float(tgt.get("mechanism_confidence", 0.0))
        clin = float(tgt.get("clinical_confidence", 0.0))
        items.append(f"{gene} (overall={score:.2f}, mechanism={mech:.2f}, clinical={clin:.2f})")
        if len(items) >= top_k:
            break
    if not items:
        return "No high-confidence targets were selected."
    return "; ".join(items)


def _format_drugs(drugs: List[dict], top_k: int, language: str) -> str:
    if not drugs:
        return (
            "No matched drugs currently; further validation around selected targets is recommended."
        )
    ranked = sorted(
        list(drugs),
        key=lambda row: (
            reportable_status_rank(row.get("reportable_status")),
            evidence_tier_rank(row.get("evidence_tier")),
            float(row.get("drug_score", 0.0) or 0.0),
        ),
        reverse=True,
    )
    parts: List[str] = []
    seen_pairs: set[tuple[str, str]] = set()
    for drug in ranked:
        name = drug.get("drug_name") or drug.get("name") or "unknown"
        target = drug.get("gene_symbol") or drug.get("target") or "?"
        pair = (str(name).strip().upper(), str(target).strip().upper())
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        relation = ", ".join(drug.get("interaction_types", []) or [])
        if not relation:
            relation = str(drug.get("interaction_type") or "").strip()
        status = str(drug.get("reportable_status") or CONTEXTUAL_ONLY)
        tier = str(drug.get("evidence_tier") or "Tier 5")
        compat = str(drug.get("indication_compatible") or "unknown")
        parts.append(
            (
                f"{name} targeting {target} (status={status}, tier={tier}, indication={compat}, "
                f"interaction={relation or 'not annotated'})"
            )
        )
        if len(parts) >= top_k:
            break
    return "; ".join(parts)


def _format_region_roles(region_roles: List[dict], top_k: int, language: str) -> str:
    if not region_roles:
        return "No role-level spatial decomposition available."
    parts: List[str] = []
    for row in region_roles[:top_k]:
        role = _format_role_short(row.get("role"))
        cnt = int(row.get("region_count", 0) or 0)
        sig = int(row.get("significant_region_count", 0) or 0)
        top_terms = [
            _clean_label(x.get("label") or x.get("id") or "")
            for x in (row.get("top_pathways") or [])[:2]
            if x.get("label") or x.get("id")
        ]
        parts.append(
            (
                f"{role}: {cnt} regions, {sig} significant, representative "
                f"pathways={(', '.join(top_terms) if top_terms else 'NA')}"
            )
        )
    return "; ".join(parts)


def _format_conflict_rows(conflict_rows: List[dict], top_k: int, language: str) -> str:
    if not conflict_rows:
        return "Role-aware interaction pattern was not assessed or had no eligible pathways."
    parts: List[str] = []
    for row in conflict_rows[:top_k]:
        pid = _clean_label(row.get("pathway_label") or row.get("pathway_id") or "pathway")
        state = str(row.get("ecology_state") or row.get("state") or "unknown")
        c = float(row.get("conflict_score", 0.0) or 0.0)
        s = float(row.get("synergy_score", 0.0) or 0.0)
        state_text = "pattern not confidently resolved" if state == "unknown" else state
        parts.append(
            f"{pid}: ecology_state={state_text}, conflict-like={c:.2f}, coactivation-like={s:.2f}"
        )
    return "; ".join(parts)


def summarize_til_context(report: SampleReport, language: str = "en") -> str:
    if report.morphology and report.morphology.immune_context:
        immune = report.morphology.immune_context
        til = immune.get("lymphocyte_rich_fraction")
        til_hi = immune.get("lymphocyte_high_patch_fraction")
        immune_cls = str(immune.get("immune_classification") or "").strip()
        parts: List[str] = []
        if til is not None:
            parts.append(f"morphology-derived TIL-rich fraction {float(til):.2f}")
        elif til_hi is not None:
            parts.append(f"high-score TIL patch fraction {float(til_hi):.2f}")
        if immune_cls:
            parts.append(f"immune class={immune_cls}")
        if parts:
            return ", ".join(parts)
    region_roles = getattr(report.mechanism, "region_roles", []) or []
    til_row = next(
        (row for row in region_roles if str(row.get("role") or "").strip().lower() == "til_rich"),
        None,
    )
    if til_row is not None:
        cnt = int(til_row.get("region_count", 0) or 0)
        sig = int(til_row.get("significant_region_count", 0) or 0)
        if cnt > 0:
            return f"model-assigned TIL-like patches detected (n={cnt}, significant={sig})"

    return "TIL context unavailable"


def build_prompt(report: SampleReport, language: str = "en") -> str:
    lines: List[str] = [
        (
            "You are a senior clinical pathologist and medical oncologist with deep expertise in "
            "translational oncology, biomarker interpretation, and anticancer therapeutics."
        ),
        (
            "Review the structured evidence below and write a conservative evidence-tiered "
            "exploratory mechanism report."
        ),
        "Writing requirements:",
        "1. Write exactly 3 short paragraphs, followed by one final line: 'For research use only.'",
        "2. Paragraph 1 must begin with 'Evidence Confidence and Bulk-Supported Mechanism:'.",
        "3. Paragraph 2 must begin with 'Spatial Localization and Role-Aware Pattern:'.",
        "4. Paragraph 3 must begin with 'Marker-Context and Exploratory Target Relevance:'.",
        (
            "5. Axis-level programs and ecology-level context must be the primary interpretation "
            "layer. Term-level labels may only be used as supporting examples."
        ),
        (
            "6. Describe spatial outputs as model-assigned salient patches or patch-level "
            "localization, not pathology-confirmed regions or quantitative histology."
        ),
        (
            "7. Describe tumor/stroma/TIL/necrosis labels as model-assigned or -like patch roles "
            "unless morphology-derived measurements are explicitly provided."
        ),
        (
            "8. Describe game outputs as role-aware interaction patterns, not Nash equilibria or "
            "clinical game-theory conclusions."
        ),
        (
            "9. Describe marker findings as marker-associated pathway support, not detected "
            "mutation, IHC positivity, FISH positivity, MSI, TMB, or validated assay evidence."
        ),
        (
            "10. Describe target/drug outputs as exploratory target relevance, not therapeutic "
            "recommendations."
        ),
        "11. If evidence is weak, conflicting, or exploratory, say so explicitly and conservatively.",
        (
            "12. Do not rewrite, paraphrase, translate, abbreviate, or creatively modify "
            "biomedical term names."
        ),
        (
            "13. Copy pathway names, GO terms, gene symbols, drug names, biomarker names, and "
            "region-role labels exactly as provided."
        ),
        (
            "14. If a term is too long, keep the exact label or exact GO ID; do not invent a "
            "shortened name."
        ),
        "15. Do not invent expansions for TIL, axis codes, pathway names, or biomarkers.",
        (
            "16. Paragraph 1 should summarize dominant axis/theme context first, then mention "
            "supporting pathways only secondarily."
        ),
        (
            "17. Paragraph 2 should summarize ecology summary, role-aware interaction pattern, "
            "and salient spatial support before any term examples."
        ),
        (
            "18. Paragraph 3 must explicitly state whether high-priority reportable or "
            "exploratory drug hypotheses were retained, and otherwise keep target-linked signals "
            "exploratory."
        ),
        "",
    ]
    context = report.clinical_context or {}
    background: List[str] = [f"Sample ID: {report.sample_id}"]
    if context.get("cancer_type"):
        background.append(f"Cancer type: {context['cancer_type']}")
    if context.get("clinical_stage"):
        background.append(f"Clinical stage: {context['clinical_stage']}")
    if context.get("clinical_grade"):
        background.append(f"Tumor grade: {context['clinical_grade']}")
    lines.append("[Clinical Background] " + ("; ".join(background) if background else "N/A"))
    mech_terms = _format_core_entries(
        report.mechanism.top_terms, 5, "No core reportable mechanisms passed filtering."
    )
    context_terms = _format_context_entries(
        getattr(report.mechanism, "context_terms", []) or [], 4, "No context terms highlighted."
    )
    axes = _format_axis_entries(report.mechanism.top_axes, 4, "No notable axis-level activity.")
    supporting_terms = _format_supporting_terms(
        report.mechanism.all_top_terms or report.mechanism.top_terms,
        4,
        "No supporting terms highlighted.",
    )
    lines.append(f"[Level 1 Axis-anchored mechanism context] Dominant axis-level activity: {axes}.")
    lines.append(
        (
            f"[Supporting pathways] Core reportable pathways: {mech_terms}. Supporting "
            f"terms/context: {supporting_terms}; context terms: {context_terms}"
        )
    )
    spatial_desc = _format_regions(report.mechanism.spatial_regions, 3, language=language)
    ecology_summary_desc = _format_ecology_summary(
        getattr(report.mechanism, "ecology_summary", {}) or {}, language=language
    )
    axis_field_desc = _format_axis_field_stats(
        getattr(report.mechanism, "axis_field_stats", []) or [], 4, language=language
    )
    motif_desc = _format_ecology_motifs(
        getattr(report.mechanism, "ecology_motifs", []) or [], 4, language=language
    )
    morph_lines: List[str] = []
    if report.morphology:
        dominant = report.morphology.dominant_label or "unlabeled"
        morph_lines.append(f"Dominant morphology: {dominant}")
        if report.morphology.annotations:
            morph_lines.append(
                "Morphology annotations: " + ", ".join(report.morphology.annotations)
            )
        if report.morphology.immune_context:
            til = report.morphology.immune_context.get("lymphocyte_rich_fraction")
            if til is not None:
                morph_lines.append(f"Lymphocyte-rich fraction ≈ {float(til):.2f}")
    til_context_text = summarize_til_context(report, language=language)
    if til_context_text:
        morph_lines.append(f"Immune/TIL context: {til_context_text}")
    morph_block = "; ".join(morph_lines) if morph_lines else ""
    lines.append(f"[Level 2 Ecology summary] {ecology_summary_desc}")
    lines.append(
        (
            f"[Level 2 Axis-field and motif evidence] Axis-field summaries: {axis_field_desc}; "
            f"ecology motifs: {motif_desc}"
        )
    )
    lines.append(
        (
            "[Level 2 Spatially localized mechanism] "
            f"{spatial_desc}{('; ' + morph_block if morph_block else '')}"
        )
    )
    region_role_desc = _format_region_roles(
        getattr(report.mechanism, "region_roles", []) or [], 4, language=language
    )
    conflict_desc = _format_conflict_rows(
        getattr(report.mechanism, "conflict_synergy", []) or [], 4, language=language
    )
    lines.append(f"[Level 2 Model-assigned patch roles] {region_role_desc}")
    lines.append(f"[Level 3 Role-aware interaction pattern] {conflict_desc}")
    target_desc = _format_targets(
        getattr(report.therapeutics, "targets", []) if report.therapeutics else [],
        5,
        language=language,
    )
    drug_desc = _format_drugs(
        getattr(report.therapeutics, "drugs", []) if report.therapeutics else [],
        5,
        language=language,
    )
    lines.append(f"[Level 5 Exploratory target relevance] Candidate targets: {target_desc}")
    lines.append(f"[Evidence-tiered drug hypothesis retention] {drug_desc}")
    if report.therapeutics:
        clinical_tbl = getattr(report.therapeutics, "clinical_evidence_table", []) or []
        if clinical_tbl:
            parts = []
            for row in clinical_tbl[:6]:
                gene = str(row.get("gene_symbol") or "gene")
                variant = str(row.get("variant") or "not_reported")
                lvl = str(row.get("evidence_level") or row.get("evidence_tier") or "Tier 5")
                rec = str(
                    row.get("recommendation") or row.get("reportable_status") or CONTEXTUAL_ONLY
                )
                parts.append(f"{gene}/{variant}: evidence_tier={lvl}, reportable_status={rec}")
            lines.append("[Level 4 Marker-context support] " + "; ".join(parts))
        drug_src_rows = getattr(report.therapeutics, "drug_evidence_sources", []) or []
        if drug_src_rows:
            parts = []
            for row in drug_src_rows[:4]:
                dname = str(row.get("drug_name") or "drug")
                gene = str(row.get("gene_symbol") or "gene")
                lvl = str(row.get("evidence_level") or row.get("evidence_tier") or "Tier 5")
                srcs = []
                for s in (row.get("evidence_sources") or [])[:3]:
                    if not isinstance(s, dict):
                        continue
                    srcs.append(f"{s.get('evidence_type')}:{s.get('source')}")
                src_txt = ", ".join(srcs) if srcs else "NA"
                parts.append(f"{dname}/{gene}: exploratory_level={lvl}, sources={src_txt}")
            lines.append("[Exploratory Drug Evidence Sources] " + "; ".join(parts))
        clinical_summary_rows = (
            getattr(report.therapeutics, "clinical_conclusion_summary", []) or []
        )
        if clinical_summary_rows:
            parts = []
            for row in clinical_summary_rows[:5]:
                dname = str(row.get("drug_name") or "drug")
                gene = str(row.get("gene_symbol") or "gene")
                rec = str(
                    row.get("recommendation") or row.get("reportable_status") or CONTEXTUAL_ONLY
                )
                reason = str(row.get("reason") or "insufficient_support")
                parts.append(f"{dname}/{gene}: reportable_status={rec} ({reason})")
            lines.append("[Exploratory Target Context Summary] " + "; ".join(parts))
        cf_rows = getattr(report.therapeutics, "counterfactual_checks", []) or []
        chain_rows = getattr(report.therapeutics, "evidence_chains", []) or []
        if cf_rows:
            cf_parts = []
            for row in cf_rows[:3]:
                dname = row.get("drug_name") or "drug"
                gene = row.get("gene_symbol") or "gene"
                verdict = row.get("counterfactual_verdict") or "unknown"
                adj = float(row.get("adjustment_factor", 1.0) or 1.0)
                cf_parts.append(f"{dname}/{gene}: {verdict} (factor={adj:.2f})")
            lines.append("[Role-aware Target Context Checks] " + "; ".join(cf_parts))
        if chain_rows:
            chain_parts = []
            for row in chain_rows[:3]:
                dname = row.get("drug_name") or "drug"
                gene = row.get("target_gene") or "gene"
                pathways = [str(x) for x in (row.get("supporting_pathways") or [])[:2]]
                regions = [
                    str(x.get("region_id"))
                    for x in (row.get("dominant_regions") or [])[:2]
                    if isinstance(x, dict)
                ]
                chain_parts.append(
                    (
                        f"{dname}: {gene} -> pathways[{(', '.join(pathways) if pathways else 'NA')}] "
                        f"-> regions[{(', '.join(regions) if regions else 'NA')}]"
                    )
                )
            lines.append("[Spatial Target-Context Evidence Chain] " + "; ".join(chain_parts))
    uncertainties = []
    if report.therapeutics:
        uncertainties = getattr(report.therapeutics, "uncertainties", []) or []
    if uncertainties:
        notes = "; ".join(uncertainties[:3])
        lines.append(f"[Uncertainty Notes] {notes}")
    lines.append(
        (
            "Write exactly the requested 3 evidence-tiered paragraphs. Keep conclusions "
            "exploratory and end with 'For research use only.'"
        )
    )
    return "\n".join(lines)
