import math
import re

from vqa.answers.source_display import answer_prose


def clinical_context_text(question, result):
    value = next(
        (
            c.get("value")
            for c in result.get("claims", [])
            if c.get("source") == "clinical_treatment_context"
        ),
        None,
    )
    if not isinstance(value, dict):
        return ""
    missing = value.get("missing_clinical_fields", [])
    detail = ", ".join((k.replace("_", " ") for k in missing))
    return (
        "For treatment, the current case record "
        + (
            "does not provide " + detail + "; "
            if detail
            else "does not support an individual treatment decision; "
        )
        + "this pathway model score cannot determine a patient-specific treatment."
    )


def public_answer(question, result):
    text = _public_answer(question, result)
    notice = result.get("coverage_notice")
    if notice and notice not in text:
        text += "\n\n" + notice
    return answer_prose(text) or "The available records did not support an answer."


def tissue_composition(claims):
    from vqa.spatial.tissue_narrative import ROLE

    for claim in claims:
        if claim.get("source") != "case_tissue_summary":
            continue
        value = claim["value"]
        counts = [
            f"{item['patch_count']} {ROLE.get(item['role'], 'unassigned')}"
            for item in value["tissue_roles"]
        ]
        return (
            f"The model classified {value['retained_patch_count']} retained patches as "
            + ", ".join(counts)
            + "."
        )
    return ""


def _public_answer(question, result):
    from vqa.evidence.target_ranking import ranking_text

    rank_text = ranking_text(question, result)
    generation = result.get("answer_generation") or {}
    text = str(result.get("answer") or "")
    if generation.get("status") in {
        "generated_and_support_checked",
        "source_status_only",
        "generated_source_bound_pending_review",
    }:
        paragraphs = generation.get("paragraphs")
        if paragraphs:
            text = "\n\n".join((p["text"] for p in paragraphs))
        if not re.search("[\\u3400-\\u9fff]", text):
            clinical_text = clinical_context_text(question, result)
            return (
                (rank_text + "\n\n" if rank_text else "")
                + text.strip()
                + ("\n\n" + clinical_text if clinical_text else "")
            )
    claims = result.get("claims") or []
    (terms, coords, sec, targets, drug_pairs) = ([], [], [], [], [])
    for claim in claims:
        (source, value) = (claim.get("source", ""), claim.get("value"))
        if source == "mechanism_context.formal_terms" and isinstance(value, dict):
            name = value.get("term_name") or value.get("term_id")
            score = value.get("score", value.get("term_score"))
            if name and isinstance(score, (int, float)) and math.isfinite(score):
                item = (name, score)
                if item not in terms:
                    terms.append(item)
        elif source.startswith(
            ("pcep_context.pcep_scores.", "pcep_context.stable_pcep_z.")
        ) and isinstance(value, (int, float)):
            item = (source.rsplit(".", 1)[-1], value, ".pcep_scores." in source)
            if item not in coords:
                coords.append(item)
        elif source == "sec_records" and isinstance(value, dict):
            sec.append(value)
        elif source == "formal_target_hypotheses" and isinstance(value, dict):
            targets.append(value)
        if source in {"evidence_rows", "formal_mechanism_link"}:
            for row in value if isinstance(value, list) else [value]:
                if isinstance(row, dict) and row.get("gene_symbol") and row.get("drug_name"):
                    pair = (str(row["gene_symbol"]), str(row["drug_name"]))
                    if pair not in drug_pairs:
                        drug_pairs.append(pair)
    parts = [rank_text] if rank_text else []
    if terms:
        labels = "; ".join((f"{name} ({score:.4f})" for (name, score) in terms))
        parts.append("The H&E-inferred pathway scores for this slide are: " + labels + ".")
    tissue = tissue_composition(claims)
    if tissue:
        parts.append(tissue)
    for name, value, canonical in coords:
        label = "PCA coordinate" if canonical else "standardized coordinate"
        parts.append(f"{name} {label}: {value:.4f}" + ".")
    for row in sec:
        if isinstance(row.get("value"), (int, float)):
            parts.append(f"{row.get('feature', 'SEC')}: {row['value']:.4f}" + ".")
    if targets:
        names = list(
            dict.fromkeys(
                (
                    str(r.get("target") or r.get("gene_symbol"))
                    for r in targets
                    if r.get("target") or r.get("gene_symbol")
                )
            )
        )
        if names:
            parts.append("Retrieved candidate targets: " + ", ".join(names) + ".")
    if drug_pairs and any(
        (r.get("operation") in {"links", "collection"} for r in result.get("requests", []))
    ):
        labels = "; ".join((gene + " – " + drug for (gene, drug) in drug_pairs[:3]))
        parts.append(
            "Retrieved database drug associations (up to three shown): "
            + labels
            + (
                ". These are research associations; direct binding and suitability for this case "
                "are not established."
            )
        )
        if generation.get("status") == "generation_failed":
            parts.append(
                (
                    "The additional explanation is incomplete; the associations above are "
                    "retrieved records."
                )
            )
    regions = result.get("region_grounding") or []
    if regions:
        parts.append(
            (
                f"Found {len(regions)} regions with spatial support. Select a thumbnail below to "
                "zoom to the corresponding region in the H&E image."
            )
        )
    clinical_text = clinical_context_text(question, result)
    if clinical_text:
        parts.append(clinical_text)
    if parts:
        if generation.get("status") == "generation_failed" and re.search(
            "why|explain|interpret", question, re.I
        ):
            if rank_text:
                parts.append(
                    (
                        "The ranking evidence was retrieved; a verified drug-research explanation "
                        "is not yet available."
                    )
                )
            else:
                parts.append(
                    (
                        "The available records support these values and locations, but do not "
                        "establish the requested mechanistic explanation."
                    )
                )
        return "\n\n".join(parts)
    if result.get("answerability") in {
        "needs_clarification",
        "out_of_scope_refused",
        "insufficient_evidence",
        "unknown_entity",
    }:
        cleaned = re.sub("\\[Q\\d+\\]\\s*", "", text).strip()
        if cleaned and not re.search(r"[\u3400-\u9fff]", cleaned):
            return cleaned
    return "This answer could not be completed. Please try again shortly."


def collect_regions(result):
    candidates = list(result.get("region_grounding") or [])
    for query in result.get("query_results") or []:
        for part in query.get("components") or []:
            child = part.get("result") or {}
            candidates.extend(child.get("region_grounding") or [])
            candidates.extend(
                (
                    c["value"]
                    for c in child.get("claims") or []
                    if c.get("source") == "region_grounding" and isinstance(c.get("value"), dict)
                )
            )
    (seen, rows) = (set(), [])
    excluded = {
        (r.get("term"), r.get("patch_index"))
        for r in (result.get("answer_generation") or {}).get("rejected_spatial_sites", [])
    }
    for row in candidates:
        if (row.get("term"), row.get("patch_index")) in excluded:
            continue
        region_id = row.get("region_id")
        key = (region_id, row.get("term"))
        if not region_id or key in seen:
            continue
        if not all(
            (
                isinstance(row.get(k), (int, float)) and math.isfinite(row[k])
                for k in ("x", "y", "w", "h")
            )
        ):
            continue
        if row["w"] <= 0 or row["h"] <= 0:
            continue
        seen.add(key)
        rows.append(row)
    return rows


def public_source_links(result):
    generation = result.get("answer_generation") or {}
    used = {i for p in generation.get("paragraphs", []) for i in p.get("evidence_ids", [])}
    ledger = result.get("answer_sources") or generation.get("source_ledger") or {}
    links = []
    for key, item in ledger.items():
        if key not in used or not item.get("scope", "").startswith("reference_"):
            continue
        url = (item.get("source") or {}).get("url")
        if not url or not url.startswith("https://"):
            continue
        record = item.get("record") or {}
        if "eutils.ncbi.nlm.nih.gov/" in url:
            match = re.search("(?:[?&])id=(\\d+)", url)
            if match:
                url = "https://pubmed.ncbi.nlm.nih.gov/" + match[1] + "/"
        if not any((x["url"] == url for x in links)):
            links.append({"title": record.get("entity") or "Source", "url": url})
    return links
