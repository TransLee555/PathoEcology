from __future__ import annotations

import re
from typing import List

import torch
from therapeutics.report_contract import (
    CONTEXTUAL_ONLY,
    REPORTABLE_EXPLORATORY,
    REPORTABLE_HIGH_PRIORITY,
)
from transformers import AutoModelForCausalLM, AutoTokenizer

from reporting.prompt_builder import (
    _format_role_short,
    _is_reportable_target,
    _resolve_axis_label,
    _resolve_term_label,
    build_prompt,
    summarize_til_context,
)
from reporting.report_schema import SampleReport
from reporting.reportability import CORE, filter_terms_by_reportability

MODEL_NAME = "Qwen/Qwen2.5-14B-Instruct"
_TOKENIZER = None
_MODEL = None
_LLM_CONFIG = {
    "model_name": MODEL_NAME,
    "device_map": "cuda:0",
    "max_new_tokens": 280,
    "max_input_tokens": 4096,
    "load_in_8bit": False,
    "load_in_4bit": False,
}
BAD_MEDICAL_TERMS = [
    "interleacin",
    "interelin",
    "lactancy",
    "spatial tirs",
    " tirs ",
    "cadhinin",
    "adenotypic",
    "adoquate",
    "neatum",
    "predisson",
    "defusions",
    "defensions",
    "denecass",
    "androeneg",
    "androenic",
    "glycosilation",
    "glyco biology",
    "compliment systems",
    "glmitcordiocoids",
    "tumor infiltrating lancers",
    "immeltive",
]
_CONTEXT_AXIS_IDS = {"CUR_AXIS_90", "CUR_AXIS_91", "CUR_AXIS_92", "CUR_AXIS_93"}


def configure_llm(
    model_name: str | None = None,
    device_map: str = "cuda:0",
    max_new_tokens: int = 280,
    max_input_tokens: int = 4096,
    load_in_8bit: bool = False,
    load_in_4bit: bool = False,
) -> None:
    global _LLM_CONFIG, _TOKENIZER, _MODEL
    next_config = {
        "model_name": model_name or MODEL_NAME,
        "device_map": device_map or "cuda:0",
        "max_new_tokens": int(max_new_tokens),
        "max_input_tokens": int(max_input_tokens),
        "load_in_8bit": bool(load_in_8bit),
        "load_in_4bit": bool(load_in_4bit),
    }
    if next_config != _LLM_CONFIG:
        _TOKENIZER = None
        _MODEL = None
    _LLM_CONFIG = next_config


def _load_llm() -> None:
    global _TOKENIZER, _MODEL
    if _TOKENIZER is None or _MODEL is None:
        model_name = str(_LLM_CONFIG["model_name"])
        device_map_arg = str(_LLM_CONFIG["device_map"])
        if device_map_arg.lower() == "none":
            device_map = None
        elif device_map_arg in {"auto", "balanced", "balanced_low_0", "sequential"}:
            device_map = device_map_arg
        else:
            device_map = {"": device_map_arg}
        model_kwargs = {"torch_dtype": torch.float16, "trust_remote_code": True}
        if device_map is not None:
            model_kwargs["device_map"] = device_map
        if bool(_LLM_CONFIG["load_in_8bit"]):
            model_kwargs["load_in_8bit"] = True
        if bool(_LLM_CONFIG["load_in_4bit"]):
            model_kwargs["load_in_4bit"] = True
        _TOKENIZER = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        _MODEL = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
        if device_map is None and torch.cuda.is_available():
            _MODEL = _MODEL.to("cuda")
        _MODEL.generation_config.do_sample = False
        _MODEL.generation_config.temperature = None
        _MODEL.generation_config.top_p = None
        _MODEL.generation_config.top_k = None


def _call_llm(prompt: str) -> str:
    _load_llm()
    messages = [{"role": "user", "content": prompt}]
    if hasattr(_TOKENIZER, "apply_chat_template"):
        rendered = _TOKENIZER.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        rendered = prompt
    max_input_tokens = max(512, int(_LLM_CONFIG["max_input_tokens"]))
    inputs = _TOKENIZER(
        rendered, return_tensors="pt", truncation=True, max_length=max_input_tokens
    ).to(_MODEL.device)
    prompt_len = int(inputs["input_ids"].shape[1])
    outputs = _MODEL.generate(
        **inputs,
        max_new_tokens=max(64, int(_LLM_CONFIG["max_new_tokens"])),
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        repetition_penalty=1.15,
        no_repeat_ngram_size=4,
        eos_token_id=_TOKENIZER.eos_token_id,
        pad_token_id=_TOKENIZER.eos_token_id,
    )
    generated_ids = outputs[0][prompt_len:]
    response = _TOKENIZER.decode(generated_ids, skip_special_tokens=True).strip()
    if response:
        return response
    return _TOKENIZER.decode(outputs[0], skip_special_tokens=True).strip()


def _normalize_axis_id(value: object) -> str:
    text = str(value or "").strip().upper()
    text = re.sub("\\s+", "_", text)
    text = re.sub("CUR_?AXIS_?(\\d+)$", lambda m: f"CUR_AXIS_{int(m.group(1)):02d}", text)
    return text


def _axis_display_name(text: str) -> str:
    if not text:
        return ""
    return re.sub("\\s*\\[CUR_AXIS_\\d{2}\\]\\s*$", "", text).strip()


def _is_context_axis(entry: dict) -> bool:
    axis_id = _normalize_axis_id(entry.get("id"))
    return axis_id in _CONTEXT_AXIS_IDS


def _build_mechanism_headline(report: SampleReport) -> str:
    def _to_float(value: object, default: float = 0.0) -> float:
        try:
            return float(value)
        except Exception:
            return default

    top_axes_raw = list(report.mechanism.top_axes or [])
    context_axes = [row for row in top_axes_raw if _is_context_axis(row)]
    core_axes = [row for row in top_axes_raw if not _is_context_axis(row)]
    top_context_score = _to_float(context_axes[0].get("score"), 0.0) if context_axes else 0.0
    top_core_score = _to_float(core_axes[0].get("score"), 0.0) if core_axes else 0.0
    core_axis_labels = [
        _axis_display_name(_resolve_axis_label(row or {}))
        for row in core_axes[:2]
        if _axis_display_name(_resolve_axis_label(row or {}))
    ]
    if not core_axis_labels:
        axis_clause = "a context-dominated case with no reportable core-axis dominance"
    elif len(context_axes) >= 2 and (
        top_core_score <= 0 or top_context_score >= max(1e-06, 1.25 * top_core_score)
    ):
        axis_clause = (
            "a context-dominated case with limited reportable core-axis evidence, most "
            f"consistent with {', '.join(core_axis_labels)}"
        )
    else:
        axis_clause = (
            f"a core-axis-supported case most consistent with {', '.join(core_axis_labels)}"
        )
    ecology_summary = getattr(report.mechanism, "ecology_summary", {}) or {}
    dominant_mode = (
        str(ecology_summary.get("dominant_interaction_mode") or "diffuse").strip().lower()
    )
    tumor_til = _to_float(ecology_summary.get("tumor_til_interface_fraction"), 0.0)
    tumor_stroma = _to_float(ecology_summary.get("tumor_stroma_interface_fraction"), 0.0)
    conflict_rows = getattr(report.mechanism, "conflict_synergy", []) or []
    ecology_states = {
        str(row.get("ecology_state") or row.get("state") or "").strip().lower()
        for row in conflict_rows
        if str(row.get("ecology_state") or row.get("state") or "").strip()
    }
    til_row = next(
        (
            row
            for row in getattr(report.mechanism, "region_roles", []) or []
            if str(row.get("role") or "").strip().lower() == "til_rich"
        ),
        None,
    )
    til_sig = int((til_row or {}).get("significant_region_count", 0) or 0)
    if dominant_mode == "diffuse" and tumor_til < 0.1 and (tumor_stroma < 0.1) and (til_sig == 0):
        spatial_clause = (
            "predominantly diffuse spatial organization with limited immune-interface evidence"
        )
    elif (
        "immune_engaged" in ecology_states
        or "tumor_immune_colocalized" in ecology_states
        or tumor_til >= 0.2
    ):
        spatial_clause = "an immune-engaged spatial ecology"
    elif (
        "immune_excluded_stromal_compartment" in ecology_states
        or "stromal_barrier_supported" in ecology_states
        or dominant_mode in {"excluded", "compartmentalized"}
    ):
        spatial_clause = "an immune-excluded or stromal-barrier-associated spatial ecology"
    else:
        spatial_clause = f"a {dominant_mode or 'mixed'} spatial ecology"
    reportable_targets = []
    high_priority_drugs = []
    exploratory_drugs = []
    if report.therapeutics:
        reportable_targets = [
            t for t in report.therapeutics.targets or [] if _is_reportable_target(t)
        ]
        all_drugs = list(report.therapeutics.drugs or [])
        high_priority_drugs = [
            d
            for d in all_drugs
            if str(d.get("reportable_status") or "") == REPORTABLE_HIGH_PRIORITY
        ]
        exploratory_drugs = [
            d for d in all_drugs if str(d.get("reportable_status") or "") == REPORTABLE_EXPLORATORY
        ]
    if high_priority_drugs:
        target_clause = (
            "retained reportable high-priority target-drug hypotheses after evidence gating"
        )
    elif exploratory_drugs:
        target_clause = (
            "retained exploratory game-informed target-drug hypotheses but no high-priority "
            "reportable drug hypothesis"
        )
    elif reportable_targets:
        target_clause = (
            "retained exploratory target-linked hypotheses but no retained reportable drug "
            "hypothesis after evidence gating"
        )
    else:
        target_clause = "no reportable therapeutic hypothesis after confidence gating"
    return f"Mechanism Headline: This is {axis_clause}, with {spatial_clause}, and {target_clause}."


def _fallback_summary(report: SampleReport) -> str:
    def _to_float(value: object, default: float) -> float:
        try:
            return float(value)
        except Exception:
            return default

    core_terms = filter_terms_by_reportability(report.mechanism.top_terms or [], allowed=(CORE,))
    top_terms = [_resolve_term_label(x or {}) for x in core_terms[:4]]
    top_terms = [x for x in top_terms if x]
    top_axes = [_resolve_axis_label(x or {}) for x in (report.mechanism.top_axes or [])[:4]]
    top_axes = [x for x in top_axes if x]
    ecology_summary = getattr(report.mechanism, "ecology_summary", {}) or {}
    dominant_mode = str(ecology_summary.get("dominant_interaction_mode") or "diffuse")
    role_diversity = _to_float(ecology_summary.get("role_diversity"), 0.0)
    motif_diversity = _to_float(ecology_summary.get("motif_diversity"), 0.0)
    tumor_til = _to_float(ecology_summary.get("tumor_til_interface_fraction"), 0.0)
    tumor_stroma = _to_float(ecology_summary.get("tumor_stroma_interface_fraction"), 0.0)
    interaction_fractions = dict(ecology_summary.get("interaction_fractions") or {})
    co_localized = _to_float(interaction_fractions.get("co_localized"), 0.0)
    excluded = _to_float(interaction_fractions.get("excluded"), 0.0)
    compartmentalized = _to_float(interaction_fractions.get("compartmentalized"), 0.0)
    regions = report.mechanism.spatial_regions or []
    region_count = len(regions)
    sorted_regions = sorted(
        regions,
        key=lambda r: (
            -int(bool(r.get("hotspot_significant", 0))),
            _to_float(r.get("saliency_q_bh", 1.0), 1.0),
            -_to_float(r.get("saliency", 0.0), 0.0),
        ),
    )
    top_regions = []
    for region in sorted_regions[:3]:
        rid = str(region.get("region_id") or "region")
        sal = _to_float(region.get("saliency", 0.0), 0.0)
        qval = _to_float(region.get("saliency_q_bh", 1.0), 1.0)
        cx = region.get("centroid_x")
        cy = region.get("centroid_y")
        coord = (
            f"({float(cx):.0f},{float(cy):.0f})" if cx is not None and cy is not None else "(NA)"
        )
        top_regions.append(f"{rid}[S={sal:.2f},q={qval:.3g},loc={coord}]")
    top_regions_text = (
        "; ".join(top_regions) if top_regions else "no prioritized salient patch detail available"
    )
    region_roles = getattr(report.mechanism, "region_roles", []) or []
    role_summaries = []
    for row in region_roles[:3]:
        role = _format_role_short(row.get("role"))
        cnt = int(row.get("region_count", 0) or 0)
        sig = int(row.get("significant_region_count", 0) or 0)
        role_summaries.append(f"{role} ({cnt} regions, {sig} significant)")
    role_text = (
        "; ".join(role_summaries) if role_summaries else "no role-level decomposition available"
    )
    conflict_rows = getattr(report.mechanism, "conflict_synergy", []) or []
    conflict_parts = []
    for row in conflict_rows[:3]:
        pid = str(row.get("pathway_label") or row.get("pathway_id") or "pathway")
        state = str(row.get("ecology_state") or row.get("state") or "unknown")
        if state == "unknown":
            state = "pattern not confidently resolved"
        conflict_parts.append(f"{pid} ({state})")
    conflict_text = (
        "; ".join(conflict_parts)
        if conflict_parts
        else "no eligible role-aware interaction pattern"
    )
    high_priority_drugs = []
    exploratory_drugs = []
    contextual_drugs = []
    if report.therapeutics:
        for d in report.therapeutics.drugs or []:
            name = str(d.get("drug_name") or d.get("name") or "").strip()
            if not name:
                continue
            status = str(d.get("reportable_status") or CONTEXTUAL_ONLY)
            if (
                status == REPORTABLE_HIGH_PRIORITY
                and name not in high_priority_drugs
                and (len(high_priority_drugs) < 3)
            ):
                high_priority_drugs.append(name)
            elif (
                status == REPORTABLE_EXPLORATORY
                and name not in exploratory_drugs
                and (len(exploratory_drugs) < 3)
            ):
                exploratory_drugs.append(name)
            elif (
                status == CONTEXTUAL_ONLY
                and name not in contextual_drugs
                and (len(contextual_drugs) < 3)
            ):
                contextual_drugs.append(name)
    targets = []
    if report.therapeutics:
        for tgt in report.therapeutics.targets or []:
            if not _is_reportable_target(tgt):
                continue
            gene = str(tgt.get("gene_symbol") or tgt.get("gene") or "").strip()
            if gene and gene not in targets:
                targets.append(gene)
            if len(targets) >= 3:
                break
    axes_text = (
        ", ".join(top_axes) if top_axes else "no notable axis-level activity passed current filters"
    )
    terms_text = (
        ", ".join(top_terms)
        if top_terms
        else "no supporting core mechanism labels passed quality filters"
    )
    drugs_text = ", ".join(high_priority_drugs) if high_priority_drugs else ""
    exploratory_text = ", ".join(exploratory_drugs) if exploratory_drugs else ""
    contextual_text = ", ".join(contextual_drugs) if contextual_drugs else ""
    target_text = ", ".join(targets) if targets else ""
    sid = report.sample_id
    til_text = summarize_til_context(report, language="en")
    uncertainty_notes = []
    if report.therapeutics:
        uncertainty_notes = [
            str(x).strip() for x in (report.therapeutics.uncertainties or [])[:2] if str(x).strip()
        ]
    uncertainty_text = " ".join(uncertainty_notes)
    para1 = (
        f"Evidence Confidence and Bulk-Supported Mechanism: Sample {sid} shows axis-anchored "
        f"mechanism evidence centered on {axes_text}. Supporting pathway annotations include "
        f"{terms_text}. These findings are exploratory and should be interpreted as model-derived "
        "mechanism context rather than direct clinical assay results."
    )
    para2 = (
        "Spatial Localization and Role-Aware Pattern: Ecology summary indicates dominant "
        f"interaction mode {dominant_mode} (role diversity={role_diversity:.2f}, motif "
        f"diversity={motif_diversity:.2f}, tumor-TIL interface={tumor_til:.2f}, tumor-stroma "
        f"interface={tumor_stroma:.2f}; co-localized={co_localized:.2f}, excluded={excluded:.2f}, "
        f"compartmentalized={compartmentalized:.2f}). Spatial evidence includes {region_count} "
        f"model-scored salient patches ({top_regions_text}), role summaries {role_text}, and "
        f"role-aware interaction patterns {conflict_text}. Immune/TIL context is summarized as "
        f"{til_text}. Patch roles and spatial regions should be treated as model-assigned "
        "localization signals, not pathology-confirmed tissue quantification."
    )
    if drugs_text:
        therapeutic_text = (
            "Marker-Context and Exploratory Target Relevance: Prioritized reportable target-drug "
            f"hypotheses include {drugs_text}."
        )
        if target_text:
            therapeutic_text += f" These exploratory links are connected to candidate targets such as {target_text}."
        if exploratory_text:
            therapeutic_text += (
                f" Additional exploratory game-informed hypotheses include {exploratory_text}."
            )
        if uncertainty_text:
            therapeutic_text += f" Key uncertainty notes: {uncertainty_text}"
        therapeutic_text += (
            " All target- and drug-linked implications remain exploratory and require "
            "orthogonal validation."
        )
    elif exploratory_text:
        therapeutic_text = (
            "Marker-Context and Exploratory Target Relevance: No high-priority reportable drug "
            "hypothesis was retained, but exploratory game-informed target-drug hypotheses "
            f"include {exploratory_text}. "
        )
        if target_text:
            therapeutic_text += (
                f" These links are connected to candidate targets such as {target_text}. "
            )
        if contextual_text:
            therapeutic_text += f" Lower-tier contextual associations include {contextual_text}. "
        if uncertainty_text:
            therapeutic_text += f"Key uncertainty notes: {uncertainty_text} "
        therapeutic_text += (
            "All target- and drug-linked implications remain exploratory and require "
            "orthogonal validation."
        )
    else:
        therapeutic_text = (
            "Marker-Context and Exploratory Target Relevance: No retained high-priority "
            "reportable drug hypothesis is supported by the current evidence. "
        )
        if target_text:
            therapeutic_text += (
                f" Candidate target-linked signals such as {target_text} remain exploratory and "
                "require orthogonal validation."
            )
        else:
            therapeutic_text += (
                " Any target- or pathway-linked therapeutic implication remains exploratory and "
                "requires orthogonal validation."
            )
        if contextual_text:
            therapeutic_text += f" Lower-tier contextual associations include {contextual_text}. "
        if uncertainty_text:
            therapeutic_text += f" Key uncertainty notes: {uncertainty_text}"
    headline = _build_mechanism_headline(report)
    return f"{headline}\n\n{para1}\n\n{para2}\n\n{therapeutic_text}\n\nFor research use only."


def _dedup_paragraphs(text: str) -> str:
    paragraphs = [p.strip() for p in re.split("\\n\\s*\\n", text) if p.strip()]
    kept: List[str] = []
    seen_norm: set[str] = set()
    for p in paragraphs:
        norm = re.sub("\\s+", " ", p).lower()
        if norm in seen_norm:
            continue
        seen_norm.add(norm)
        kept.append(p)
    return "\n\n".join(kept)


def _strip_control_chars(text: str) -> str:
    if not text:
        return ""
    return "".join((ch for ch in text if ch in "\n\t\r" or ord(ch) >= 32))


def _looks_bad_output(text: str) -> bool:
    if not text or len(text.strip()) < 80:
        return True
    if "!!!!!!!!!!!!!!!!" in text:
        return True
    if text.count("!!!") >= 6:
        return True
    if "\N{REPLACEMENT CHARACTER}" in text:
        return True
    if re.search(
        "!!![\\\"#\\$%&'\\(\\)\\*\\+,\\-\\.\\/0-9:;<=>\\?@A-Z\\[\\\\\\]\\^_`a-z]{8,}", text
    ):
        return True
    if len(re.findall("\\b(\\w+)(?:\\s+\\1){8,}\\b", text, flags=re.I)) > 0:
        return True
    if re.search("[\\u4e00-\\u9fff\\u3040-\\u30ff]", text):
        return True
    if text.count("(") > 30:
        return True
    lower_text = f" {text.lower()} "
    for term in BAD_MEDICAL_TERMS:
        if term in lower_text:
            return True
    paragraphs = [p.strip() for p in re.split("\\n\\s*\\n", text) if p.strip()]
    core_paragraphs = [p for p in paragraphs if p != "For research use only."]
    if len(core_paragraphs) != 3:
        return True
    required_starts = [
        "Evidence Confidence and Bulk-Supported Mechanism:",
        "Spatial Localization and Role-Aware Pattern:",
        "Marker-Context and Exploratory Target Relevance:",
    ]
    for para, prefix in zip(core_paragraphs[:3], required_starts):
        if not para.startswith(prefix):
            return True
    marker_text = core_paragraphs[2].lower()
    expected_markers = [
        "prioritized reportable target-drug hypotheses include",
        "no high-priority reportable drug hypothesis was retained",
        "no retained high-priority reportable drug hypothesis is supported",
    ]
    if not any((token in marker_text for token in expected_markers)):
        return True
    sample = text[:300]
    non_word = sum((1 for ch in sample if not ch.isalnum() and (not ch.isspace())))
    if sample and non_word / len(sample) > 0.45:
        return True
    return False


def _finalize_text(text: str) -> str:
    cleaned = _strip_control_chars(text)
    cleaned = _dedup_paragraphs(cleaned).strip()
    cleaned = re.sub("\\n{3,}", "\n\n", cleaned)
    cleaned = re.sub("[ \\t]{2,}", " ", cleaned)
    if "For research use only." not in cleaned:
        cleaned = cleaned.rstrip(". \n") + ".\n\nFor research use only."
    return cleaned


def generate_text_reports(
    reports: List[SampleReport],
    enable_llm: bool = False,
    llm_model: str | None = None,
    llm_device_map: str = "cuda:0",
    llm_max_new_tokens: int = 280,
    llm_max_input_tokens: int = 4096,
    llm_load_in_8bit: bool = False,
    llm_load_in_4bit: bool = False,
) -> List[str]:
    configure_llm(
        model_name=llm_model,
        device_map=llm_device_map,
        max_new_tokens=llm_max_new_tokens,
        max_input_tokens=llm_max_input_tokens,
        load_in_8bit=llm_load_in_8bit,
        load_in_4bit=llm_load_in_4bit,
    )
    generated: List[str] = []
    for report in reports:
        prompt = build_prompt(report, language="en")
        if enable_llm:
            response = _call_llm(prompt)
            text = response.strip() if isinstance(response, str) else str(response)
            text = _finalize_text(text)
            if _looks_bad_output(text):
                text = _fallback_summary(report)
            generated.append(text)
        else:
            generated.append(_fallback_summary(report))
    return generated


def call_llm_messages(
    messages, *, max_new_tokens: int | None = None, structured: bool = False
) -> str:
    _load_llm()
    if hasattr(_TOKENIZER, "apply_chat_template"):
        rendered = _TOKENIZER.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        rendered = "\n\n".join(
            (f"{str(x.get('role', 'user')).upper()}: {str(x.get('content', ''))}" for x in messages)
        )
    max_input_tokens = max(512, int(_LLM_CONFIG["max_input_tokens"]))
    inputs = _TOKENIZER(
        rendered, return_tensors="pt", truncation=True, max_length=max_input_tokens
    ).to(_MODEL.device)
    prompt_len = int(inputs["input_ids"].shape[1])
    generation_kwargs = {
        "max_new_tokens": max(
            64, int(max_new_tokens if max_new_tokens is not None else _LLM_CONFIG["max_new_tokens"])
        ),
        "do_sample": False,
        "temperature": None,
        "top_p": None,
        "top_k": None,
        "eos_token_id": _TOKENIZER.eos_token_id,
        "pad_token_id": _TOKENIZER.eos_token_id,
    }
    if structured:
        generation_kwargs.update({"repetition_penalty": 1.0})
    else:
        generation_kwargs.update({"repetition_penalty": 1.15, "no_repeat_ngram_size": 4})
    outputs = _MODEL.generate(**inputs, **generation_kwargs)
    generated_ids = outputs[0][prompt_len:]
    return _TOKENIZER.decode(generated_ids, skip_special_tokens=True).strip()
