from __future__ import annotations

import re
from typing import Any

from vqa.planning.question_planner import QuestionPlan


def _text(x: Any) -> str:
    return re.sub("\\s+", " ", str(x or "").strip())


def _norm(x: Any) -> str:
    s = _text(x).casefold()
    s = re.sub("[^a-z0-9]+", " ", s)
    return re.sub("\\s+", " ", s).strip()


def _int_or_none(x: Any) -> int | None:
    try:
        return int(x)
    except Exception:
        return None


def _float_or_none(x: Any) -> float | None:
    try:
        v = float(x)
        return v if v == v else None
    except Exception:
        return None


def _parse_reason(reason: Any) -> dict[str, str]:
    out: dict[str, str] = {}
    for piece in _text(reason).split(";"):
        if "=" not in piece:
            continue
        (key, value) = piece.split("=", 1)
        out[key.strip().casefold()] = value.strip()
    return out


def candidate_records(case_report: dict[str, Any]) -> list[dict[str, Any]]:
    tx = dict(case_report.get("therapeutics") or {})
    drugs = [x for x in tx.get("drugs") or [] if isinstance(x, dict)]
    chains = [x for x in tx.get("evidence_chains") or [] if isinstance(x, dict)]
    counters = [x for x in tx.get("counterfactual_checks") or [] if isinstance(x, dict)]

    def key(gene: Any, drug: Any) -> tuple[str, str]:
        return (_norm(gene), _norm(drug))

    chain_map: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in chains:
        chain_map.setdefault(
            key(row.get("gene_symbol") or row.get("target_gene"), row.get("drug_name")), []
        ).append(row)
    cf_map: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in counters:
        cf_map.setdefault(key(row.get("gene_symbol"), row.get("drug_name")), []).append(row)
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for order, d in enumerate(drugs, start=1):
        k = key(d.get("gene_symbol"), d.get("drug_name"))
        if not all(k) or k in seen:
            continue
        seen.add(k)
        cr = chain_map.get(k) or []
        fr = cf_map.get(k) or []

        def rank_key(row: dict[str, Any]) -> tuple[int, int]:
            rank = _int_or_none(row.get("formal_rank"))
            return (rank if rank is not None else 10**9, 0)

        ch = min(cr, key=rank_key) if cr else {}
        cf = min(fr, key=rank_key) if fr else {}
        parsed = _parse_reason(ch.get("inference_reason"))
        ecology = _float_or_none(parsed.get("ecology_target_relevance"))
        rank = _int_or_none(d.get("formal_rank"))
        if rank is None:
            rank = _int_or_none(ch.get("formal_rank"))
        pcep = _text(parsed.get("pcep"))
        role = _text(parsed.get("ecological_role"))
        term = _text(parsed.get("term"))
        support = [_text(x) for x in ch.get("supporting_pathways") or [] if _text(x)]
        if not pcep:
            pcep = next((x for x in support if re.match("^PCEP[-_ ]?\\d+", x, re.I)), "")
        if not term:
            term = next((x for x in support if x != pcep), "")
        gene = _text(d.get("gene_symbol"))
        drug = _text(d.get("drug_name"))
        if _norm(gene) in {"top", "top1", "top 1", "leading"}:
            continue
        rec = {
            "gene_symbol": gene,
            "drug_name": drug,
            "formal_rank": rank,
            "evidence_tier": _text(d.get("evidence_tier")),
            "approved": bool(d.get("approved")),
            "indication_compatibility": d.get("indication_compatibility"),
            "gate_decision": d.get("gate_decision"),
            "source_db": _text(d.get("source_db")),
            "hypothesis_status": _text(d.get("hypothesis_status") or ch.get("verdict")),
            "recommendation_status": _text(d.get("recommendation_status"))
            or _text(tx.get("recommendation_status")),
            "ecology_target_relevance": ecology,
            "pcep": pcep,
            "term": term,
            "ecological_role": role,
            "source_fragility": _text(cf.get("counterfactual_verdict")),
            "counterfactual_reason": _text(cf.get("reason")),
            "list_order": order,
            "citations": [
                f"target:{gene}",
                f"drug:{drug}",
                f"chain:{gene}|{drug}",
                f"counterfactual:{gene}|{drug}",
            ],
        }
        for field in (
            "ranking_eligible",
            "interaction_type",
            "indication_approved",
            "drug_approved",
            "source_evidence_path",
            "evidence_scope",
        ):
            if field in d:
                rec[field] = d[field]
        rec["ranking_evidence"] = d.get("ranking_evidence") or {}
        if d.get("source_evidence_path"):
            rec["citations"] = [d["source_evidence_path"] + "#" + gene + "|" + drug]
        out.append(rec)
    if tx.get("formal_target_hypotheses"):
        for h in tx.get("formal_target_hypotheses") or []:
            mech = h.get("mechanistic_provenance") or {}
            cf = h.get("counterfactual_evidence_audit") or {}
            gene = _text(h.get("target"))
            if not gene or h.get("drug"):
                continue
            out.append(
                {
                    "gene_symbol": gene,
                    "drug_name": "",
                    "candidate_kind": "target_only",
                    "formal_rank": h.get("rank"),
                    "rank_scope": h.get("rank_scope"),
                    "evidence_tier": h.get("evidence_tier"),
                    "approved": False,
                    "hypothesis_status": "target_only",
                    "recommendation_status": h.get("recommendation_status"),
                    "ecology_target_relevance": h.get("ecology_target_relevance"),
                    "final_target_score": h.get("final_target_score"),
                    "ranking_evidence": h.get("ranking_evidence", {}),
                    "pcep": mech.get("pcep"),
                    "term": mech.get("term_name"),
                    "ecological_role": mech.get("ecological_role"),
                    "source_fragility": cf.get("fragility_class"),
                    "source_db": (h.get("therapeutic_evidence") or {}).get("best_knowledge_source"),
                    "list_order": h.get("rank"),
                    "citations": [
                        str(mech["membership_source"])
                        + "#"
                        + str(mech.get("term_name"))
                        + "::"
                        + gene
                    ]
                    if mech.get("membership_source")
                    else [f"target:{gene}", f"chain:{gene}|", f"counterfactual:{gene}|"],
                }
            )
    return sorted(
        out,
        key=lambda r: (
            r.get("formal_rank") is None,
            r.get("formal_rank") or 10**9,
            r.get("list_order") or 10**9,
        ),
    )


def _selected_candidates(records: list[dict[str, Any]], plan: QuestionPlan) -> list[dict[str, Any]]:
    entities = plan.entities or []
    if not entities:
        return []
    by_type: dict[str, set[str]] = {}
    for ent in entities:
        by_type.setdefault(str(ent.get("type") or ""), set()).add(_norm(ent.get("value")))
    if by_type.get("target") and by_type.get("drug"):
        paired = [
            row
            for row in records
            if _norm(row.get("gene_symbol")) in by_type["target"]
            and _norm(row.get("drug_name")) in by_type["drug"]
        ]
        return paired
    selected: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for ent in entities:
        typ = ent.get("type")
        val = _norm(ent.get("value"))
        for row in records:
            match = (
                typ == "drug"
                and _norm(row.get("drug_name")) == val
                or (typ == "target" and _norm(row.get("gene_symbol")) == val)
                or (typ == "pcep" and _norm(row.get("pcep")) == val)
                or (typ == "term" and _norm(row.get("term")) == val)
            )
            if match:
                k = (_norm(row.get("gene_symbol")), _norm(row.get("drug_name")))
                if k not in seen:
                    seen.add(k)
                    selected.append(row)
    return selected


def _cmp(a: Any, b: Any, *, higher_better: bool = False) -> str:
    if a is None or b is None:
        return "not_available"
    if a == b:
        return "tie"
    if higher_better:
        return "higher" if a > b else "lower"
    return "different"


def _comparison(top: dict[str, Any], query: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "dimension": "formal_rank",
            "top": top.get("formal_rank"),
            "query": query.get("formal_rank"),
            "relation": "lower"
            if top.get("formal_rank") is not None
            and query.get("formal_rank") is not None
            and (query.get("formal_rank") > top.get("formal_rank"))
            else _cmp(query.get("formal_rank"), top.get("formal_rank")),
        },
        {
            "dimension": "evidence_tier",
            "top": top.get("evidence_tier"),
            "query": query.get("evidence_tier"),
            "relation": _cmp(query.get("evidence_tier"), top.get("evidence_tier")),
        },
        {
            "dimension": "explicit_indication_approval",
            "top": top.get("approved"),
            "query": query.get("approved"),
            "relation": _cmp(query.get("approved"), top.get("approved")),
        },
        {
            "dimension": "source_fragility",
            "top": top.get("source_fragility"),
            "query": query.get("source_fragility"),
            "relation": _cmp(query.get("source_fragility"), top.get("source_fragility")),
        },
        {
            "dimension": "ecology_target_relevance",
            "top": top.get("ecology_target_relevance"),
            "query": query.get("ecology_target_relevance"),
            "relation": _cmp(
                query.get("ecology_target_relevance"),
                top.get("ecology_target_relevance"),
                higher_better=True,
            ),
        },
    ]


def _evidence_trace(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for row in records:
        label = str(row.get("gene_symbol")) + (
            f"–{row['drug_name']}" if row.get("drug_name") else " (target-only)"
        )
        parts = []
        if row.get("formal_rank") is not None:
            parts.append(f"rank {row['formal_rank']}")
        if row.get("evidence_tier"):
            parts.append(str(row["evidence_tier"]))
        if row.get("ecology_target_relevance") is not None:
            parts.append(f"ecology={row['ecology_target_relevance']:.6f}")
        if row.get("source_fragility"):
            parts.append(str(row["source_fragility"]))
        out.append(
            {
                "kind": "therapeutic_hypothesis",
                "label": label,
                "detail": " · ".join(parts),
                "gene_symbol": row.get("gene_symbol"),
                "drug_name": row.get("drug_name"),
                "formal_rank": row.get("formal_rank"),
                "pcep": row.get("pcep"),
                "term": row.get("term"),
                "ecological_role": row.get("ecological_role"),
                "citations": list(row.get("citations") or []),
            }
        )
    return out


def execute_plan(case_report: dict[str, Any], plan: QuestionPlan) -> dict[str, Any]:
    records = candidate_records(case_report)
    if (
        set(plan.intents) & {"target_evidence", "therapeutic_comparison"}
        and "therapeutic_evidence" not in plan.intents
        and (not any((e.get("type") == "drug" for e in plan.entities)))
    ):
        target_rows = [r for r in records if r.get("candidate_kind") == "target_only"]
        if target_rows:
            records = target_rows
    top = records[0] if records else None
    selected = _selected_candidates(records, plan)
    if (
        not selected
        and (not plan.entities)
        and (plan.comparison_mode == "top_ranked_candidate")
        and top
    ):
        selected = [top]
    intents = list(plan.intents)
    evidence_rows: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    conclusion_type = "general"
    phenotype_context: dict[str, Any] = {}
    mechanism_obj = case_report.get("mechanism") or {}
    if not isinstance(mechanism_obj, dict):
        mechanism_obj = {}
    formal_terms = mechanism_obj.get("formal_terms") or []
    if not isinstance(formal_terms, list):
        formal_terms = []
    top_axes = mechanism_obj.get("top_axes") or []
    if not isinstance(top_axes, list):
        top_axes = []
    ecology_motifs = mechanism_obj.get("ecology_motifs") or []
    if not isinstance(ecology_motifs, list):
        ecology_motifs = []
    pcep_context = mechanism_obj.get("pcep_state") or {}
    mechanism_context = {
        "formal_terms": formal_terms,
        "top_axes": top_axes,
        "ecology_motifs": ecology_motifs,
        "evidence_scope": "frozen_global_mechanism",
        "therapeutic_records_used": False,
        "spatial_used_for_mechanism_identity": False,
    }
    if "phenotype_context" in intents or "general_case_summary" in intents:
        clinical_context = case_report.get("clinical_context") or {}
        if not isinstance(clinical_context, dict):
            clinical_context = {}
        cancer_type = str(
            case_report.get("cancer_type")
            or clinical_context.get("cancer_type")
            or clinical_context.get("tumor_type")
            or ""
        ).strip()
        histology_subtype = str(
            case_report.get("histology_subtype") or clinical_context.get("histology_subtype") or ""
        ).strip()
        phenotype_context = {
            "cancer_type": cancer_type,
            "histology_subtype": histology_subtype,
            "histology_subtype_supported": bool(histology_subtype),
            "formal_subtype_evidence_available": bool(histology_subtype),
            "evidence_scope": "formal_case_context_only",
        }
        if not set(intents) & {"target_evidence", "therapeutic_evidence", "therapeutic_comparison"}:
            top = None
            selected = []
        conclusion_type = "phenotype_context"
    if "therapeutic_comparison" in intents and top:
        query = selected[0] if selected else None
        if query:
            evidence_rows = [top] if query is top else [top, query]
            comparisons = _comparison(top, query)
            conclusion_type = "therapeutic_comparison"
    elif "target_evidence" in intents or "therapeutic_evidence" in intents:
        evidence_rows = selected[:8] if plan.entities else records[:5]
        if "therapeutic_evidence" in intents and (not plan.entities):
            evidence_rows = sorted(
                [r for r in records if r.get("drug_name")],
                key=lambda r: (r.get("ranking_eligible") is False, r.get("formal_rank") or 10**9),
            )[:5]
            if not evidence_rows and "target_evidence" in intents:
                evidence_rows = [r for r in records if r.get("candidate_kind") == "target_only"][:5]
        conclusion_type = "entity_evidence"
    elif "counterfactual_fragility" in intents:
        pool = [r for r in records if r.get("source_fragility")]
        pool.sort(
            key=lambda r: (
                r.get("ecology_target_relevance") is None,
                -(r.get("ecology_target_relevance") or -1e30),
                r.get("formal_rank") or 10**9,
            )
        )
        evidence_rows = pool[:8]
        conclusion_type = "counterfactual_fragility"
    elif any(
        (i in intents for i in ["pcep_explanation", "mechanism_explanation", "ecology_explanation"])
    ):
        top = None
        selected = []
        evidence_rows = []
        comparisons = []
        conclusion_type = "formal_mechanism_context"
    else:
        evidence_rows = []
        conclusion_type = "unsupported_or_general"
    if not set(intents) & {
        "target_evidence",
        "therapeutic_evidence",
        "therapeutic_comparison",
        "counterfactual_fragility",
    }:
        top = None
        selected = []
    citations: list[str] = []
    seen: set[str] = set()
    for row in evidence_rows:
        for cid in row.get("citations") or []:
            if cid and cid not in seen:
                seen.add(cid)
                citations.append(cid)
    if set(intents) <= {"capability", "clarification"}:
        mechanism_context = {}
        pcep_context = {}
    result = {
        "intents": intents,
        "resolved_entities": list(plan.entities),
        "top_candidate": top,
        "selected_candidates": selected,
        "evidence_rows": evidence_rows,
        "comparisons": comparisons,
        "conclusion_type": conclusion_type,
        "phenotype_context": phenotype_context,
        "mechanism_context": mechanism_context,
        "pcep_context": pcep_context,
        "citations": citations,
        "evidence_trace": _evidence_trace(evidence_rows),
        "region_grounding": [],
        "spatial_requested": bool(plan.return_regions or "spatial_grounding" in intents),
        "spatial_available": False,
    }
    if "sec_numeric" in intents or "cohort_association" in intents:
        from vqa.evidence.evidence_retriever import current_sec_records, evidence_table

        sec_rows = current_sec_records(case_report)
        named = {e["value"] for e in plan.entities if e["type"] == "sec"}
        pceps = {e["value"] for e in plan.entities if e["type"] == "pcep"}
        families = {e["value"] for e in plan.entities if e["type"] == "sec_family"}
        sec_rows = [
            r
            for r in sec_rows
            if (not named or r["feature"] in named)
            and (not pceps or r["pcep"] in pceps)
            and (not families or r["family"] in families)
        ]
        result["sec_records"] = sec_rows if named else sec_rows[:1]
        result["conclusion_type"] = "sec_numeric"
        if "cohort_association" in intents:
            result["conclusion_type"] = "cohort_association"
            source = case_report.get("cohort_association_source") or {}
            endpoint = {e["value"].casefold() for e in plan.entities if e["type"] == "endpoint"}
            cancer_alias = {
                "bowel": "colorectal",
                "colon": "colorectal",
                "colorectal": "colorectal",
            }

            def cancer_key(value):
                value = str(value).casefold()
                return cancer_alias.get(value, value)

            rows = evidence_table(source["path"]) if source.get("path") and named else []
            rows = [
                r
                for r in rows
                if r.get("feature") in named
                and cancer_key(r.get("cancer")) == cancer_key(source.get("cancer_filter"))
                and (r.get("status") == "COMPUTED_EXPLORATORY")
                and (
                    not endpoint
                    or any(
                        (
                            re.search(
                                "(^|_)" + re.escape(e) + "($|_)", r.get("endpoint", "").casefold()
                            )
                            for e in endpoint
                        )
                    )
                )
            ]
            result["cohort_records"] = [
                dict(
                    r,
                    source_path=source["path"],
                    evidence_scope="exploratory_cohort_association_not_patient_prediction",
                )
                for r in rows
            ]
            result["cohort_query_has_feature"] = bool(named)
        for row in result.get("sec_records", []):
            result["citations"].append(
                row["source_path"] + "#" + str(row["source_sample_id"]) + "::" + row["feature"]
            )
        for row in result.get("cohort_records", []):
            result["citations"].append(
                row["source_path"] + "#" + row["endpoint"] + "::" + row["feature"]
            )
    return result
