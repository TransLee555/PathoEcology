from __future__ import annotations

import json
import math
import os

from jsonschema import Draft202012Validator, ValidationError


def enabled():
    return os.environ.get("PATHOECO_VQA_EXECUTION_POLICY", "atlas_execution") == "atlas_execution"


def register_subjects(packet):
    candidates = []
    for kind, key in [("term", "terms"), ("pcep", "pceps"), ("target", "targets")]:
        candidates.extend(
            (
                {
                    "type": kind,
                    "canonical": name,
                    "binding_source": "immutable_case_registry_not_selected",
                }
                for name in packet["inventory"].get(key, [])
                if name
            )
        )
    candidates.sort(key=lambda x: (x["type"], x["canonical"].casefold()))
    existing = {(v["type"], v["canonical"]): key for (key, v) in packet["references"].items()}
    for i, item in enumerate(candidates):
        identity = (item["type"], item["canonical"])
        if identity not in existing:
            key = "D" + str(i)
            packet["references"][key] = {"id": key, **item}
            existing[identity] = key
    packet["semantic_discovery"] = {
        "selected": [],
        "bound_selected_refs": [],
        "requires_explanation": False,
        "candidate_count": len(candidates),
        "registry_order": "fixed type and canonical-name alphabetical order",
        "selection_scope": "planner may select any registered identity; no candidate is a mandatory query",
        "method": "deterministic registry registration; no discovery-model call",
    }


def compact_planner_schema(packet):
    """Share each reference type across tools without widening a field's choices."""
    table = packet["references"]
    preferred = {}
    for key, v in table.items():
        identity = (v["type"], v["canonical"])
        if identity not in preferred or (
            key.startswith("E") and not preferred[identity].startswith("E")
        ):
            preferred[identity] = key
    by_type = {}
    for (kind, _), key in preferred.items():
        by_type.setdefault(kind, []).append(key)
    defs = {}
    branches = []

    def group(*kinds, literal=None):
        choices = [] if literal is None else [{"const": literal}]
        for kind in kinds:
            if kind in by_type:
                defs[kind] = {"type": "string", "enum": by_type[kind]}
                choices.append({"$ref": f"#/$defs/{kind}"})
        if not choices:
            return None
        return choices[0] if len(choices) == 1 else {"anyOf": choices}

    def optional(ref):
        return {"anyOf": [{"const": ""}, ref]} if ref else {"const": ""}

    def enum(values):
        return {"type": "string", "enum": values}

    def branch(op, **fields):
        if any((v is None for v in fields.values())):
            return
        props = {"operation": {"const": op}, **fields}
        branches.append(
            {
                "type": "object",
                "properties": props,
                "required": list(props),
                "additionalProperties": False,
            }
        )

    scalar = group("term", "pcep", "sec")
    case_subject = group("report", "term", "pcep", "sec")
    spatial = group("term", "pcep", "target", "drug", "evidence_chain", "region")
    terms = group("term")
    targets = group("target")
    links = group("term", "target", "drug", "evidence_chain")
    limits = group("report", "term", "pcep", "sec", "target", "drug", "evidence_chain")
    fmt = enum(["examples", "complete_table", "plot_complete_table"])
    branch(
        "records",
        subject_ref=scalar,
        other_ref=optional(scalar),
        detail=enum(["value_with_source", "context_with_source", "context_and_limits"]),
    )
    branch(
        "research_with_treatment_context",
        subject_ref=scalar,
        detail={"const": "context_with_source"},
    )
    branch("treatment_context", subject_ref=case_subject)
    branch("spatial", subject_ref=spatial, other_ref=optional(spatial), format=fmt)
    if len(by_type.get("term", [])) >= 2:
        branch(
            "spatial_sets",
            left_ref=terms,
            right_ref=terms,
            format=enum(["complete_comparison", "plot_complete_comparison"]),
        )
    branch("target_ranking", subject_ref=targets)
    branch("target_ranking_with_drug_research", subject_ref=targets)
    branch("evidence_links", subject_ref=links, other_ref=optional(links))
    branch("links_with_spatial", subject_ref=links, other_ref=optional(links), format=fmt)
    branch("records_with_spatial", record_ref=scalar, spatial_ref=spatial, format=fmt)
    branch(
        "cohort_association",
        sec_ref=group("sec"),
        endpoint_ref=group("endpoint", literal="registered_matching_records"),
    )
    if "S0" in table:
        branch("topology", catalog_ref={"const": "S0"})
    if "R0" in table:
        exclusions = packet.get("input_constraints", {}).get("exclude_refs")
        if exclusions is None:
            exclusion = optional(terms)
        elif len(exclusions) > 1:
            exclusion = {
                "type": "array",
                "prefixItems": [{"const": key} for key in exclusions],
                "minItems": len(exclusions),
                "maxItems": len(exclusions),
            }
        else:
            exclusion = {"const": exclusions[0] if exclusions else ""}
        branch(
            "report_summary",
            report_ref={"const": "R0"},
            exclude_ref=exclusion,
            detail=enum(["summary_with_sources", "observations_and_limits"]),
        )
        branch("tissue_summary", report_ref={"const": "R0"})
        branch(
            "coordinate_metadata",
            source_ref={"const": "R0"},
            check=enum(["coordinate_system", "artifact_consistency"]),
        )
    branch("prospective_validation", subject_ref=case_subject)
    concepts = group("method_concept")
    branch("method_definition", concept_ref=concepts, other_ref=optional(concepts))
    if "A0" in table:
        branch("verify_previous", answer_ref={"const": "A0"})
    branch("evidence_limits", subject_ref=limits, other_ref=optional(limits))
    branch(
        "official_drug_label",
        drug_ref=group("drug", "evidence_chain"),
        question=enum(["approval_conditions", "case_eligibility"]),
    )
    if "C0" in table:
        branch("target_drug_collection", collection_ref={"const": "C0"})
    clarification = {
        "type": "object",
        "properties": {"clarify": enum(["ambiguous_request", "unsupported_operation"])},
        "required": ["clarify"],
        "additionalProperties": False,
    }
    plans = [{"type": "array", "minItems": 1, "maxItems": 1, "items": clarification}]
    if branches:
        plans.insert(
            0, {"type": "array", "minItems": 1, "maxItems": 6, "items": {"anyOf": branches}}
        )
    return {
        "type": "object",
        "$defs": defs,
        "properties": {"requests": {"anyOf": plans}},
        "required": ["requests"],
        "additionalProperties": False,
    }


def returned_drug_sources(result, ledger):
    if not any((r.get("operation") in {"links", "collection"} for r in result.get("requests", []))):
        return []
    found = []
    seen = set()
    for ident, item in ledger.items():
        record = item.get("record") or {}
        if item.get("scope") != "retrieved_case_evidence" or record.get("source_kind") not in {
            "evidence_rows",
            "formal_mechanism_link",
        }:
            continue
        values = record.get("value")
        values = values if isinstance(values, list) else [values]
        for value in values:
            if not isinstance(value, dict):
                continue
            (gene, drug) = (value.get("gene_symbol"), value.get("drug_name"))
            if not isinstance(gene, str) or not gene or (not isinstance(drug, str)) or (not drug):
                continue
            key = (ident, gene, drug)
            if key in seen:
                continue
            seen.add(key)
            found.append({"evidence_id": ident, "gene_symbol": gene, "drug_name": drug})
    return found


def drug_answer_coverage(paragraphs, sources):
    covered = []
    for source in sources:
        for paragraph in paragraphs:
            text = paragraph["text"].casefold()
            if (
                source["evidence_id"] in paragraph["evidence_ids"]
                and source["gene_symbol"].casefold() in text
                and (source["drug_name"].casefold() in text)
            ):
                covered.append(source)
                break
    return {
        "required": bool(sources),
        "covered": bool(covered) or not sources,
        "returned_associations": sources,
        "expressed_associations": covered,
        "scope": (
            "at least one explicitly sourced research association; not recommendation accuracy or "
            "complete-list coverage"
        ),
    }


def functional_evidence_paragraphs(discovery, report, ledger, bundle_path, language):
    panel = {}
    for row in (report.get("mechanism") or {}).get("formal_terms", []):
        try:
            score = float(row["score"])
        except (KeyError, TypeError, ValueError):
            continue
        if row.get("term_id") and math.isfinite(score):
            panel[row["term_id"]] = score
    (scores, sites) = ({}, {})
    for eid, item in ledger.items():
        if item.get("scope") != "retrieved_case_evidence":
            continue
        rec = item["record"]
        val = rec.get("value")
        if rec.get("source_kind") == "mechanism_context.formal_terms":
            scores[val.get("term_name") or val["term_id"]] = (eid, val)
        elif rec.get("source_kind") == "region_grounding" and val.get("patch_index") is not None:
            sites.setdefault(val.get("term"), []).append((eid, val))
    from vqa.evidence.compound_evidence import reference_context, site_visibility

    reference = reference_context(report)
    strategy = discovery["plan_comparison"]
    quality = {}
    checks = {
        "functional": True,
        "location": True,
        "cohort": reference is not None,
        "interpretation": True,
    }
    missing = list(strategy["missing_themes"])
    paras = []
    ranks = []
    rejected_sites = []
    bands = {}
    first_sites = {}
    for name in discovery["selected"]:
        if name not in scores:
            checks["functional"] = False
            continue
        (eid, val) = scores[name]
        (tid, score) = (val["term_id"], float(val["score"]))
        if tid not in panel or not math.isclose(panel[tid], score, rel_tol=1e-07, abs_tol=1e-09):
            raise ValueError("Selected pathway score does not match the score panel")
        rank = 1 + sum((v > score for v in panel.values()))
        rid = "RANK" + str(len(ranks))
        ledger[rid] = {
            "scope": "retrieved_case_evidence",
            "record": {
                "source_kind": "within_slide_pathway_rank",
                "value": {
                    "term_id": tid,
                    "rank": rank,
                    "n_finite_pathways": len(panel),
                    "score": score,
                    "rule": "1 + number of distinct pathway IDs with a higher finite whole-slide score",
                },
            },
            "source": {
                "case_bundle": str(bundle_path),
                "field": "mechanism.formal_terms",
                "score_record": eid,
            },
        }
        ranks.append((rid, rank))
        title = (
            name.replace("HALLMARK_", "").replace("_", " ")
            if name.startswith("HALLMARK_")
            else name
        )
        if title == tid and tid.startswith("GO:"):
            from clinical.endpoint_models import catalog

            panel_data = catalog()
            if tid in panel_data["features"]:
                label = panel_data["names"][panel_data["features"].index(tid)]
                if label != tid:
                    title = f"{label} ({tid})"
        text = (
            f"{title} had an inferred whole-slide score of {score:.3f} (rank {rank} of "
            f"{len(panel)}, highest first)."
        )
        ids = [eid, rid]
        cutoffs = reference["cutoffs"].get(tid) if reference else None
        if cutoffs:
            q = reference["quantiles"]
            pos = sum((score > v for v in cutoffs))
            band = (
                f"≤P{q[0]}"
                if pos == 0
                else f">P{q[-1]}"
                if pos == len(q)
                else f"P{q[pos - 1]}–P{q[pos]}"
            )
            cid = "COHORT" + str(len(ranks))
            bands[name] = (band, cid)
            ledger[cid] = {
                "scope": "retrieved_case_evidence",
                "record": {
                    "source_kind": "same_pathway_reference_band",
                    "value": {
                        "term_id": tid,
                        "band": band,
                        "reference_n": reference["n"],
                        "site": reference["organ"],
                        "cutoffs": cutoffs,
                        "quantiles": q,
                        "fold": reference["fold"],
                    },
                },
                "source": {
                    "asset": "vqa/evidence/functional_reference.json",
                    "checkpoint": reference["checkpoint"],
                    "score_record": eid,
                },
            }
            text += (
                f" Its score was in the {band} band for this pathway in the {reference['organ']} "
                f"cancer training reference (n = {reference['n']})."
            )
            ids.append(cid)
        else:
            checks["cohort"] = False
        if discovery["task"] == "pathway_evidence_and_sites":
            rows = sites.get(tid, [])
            roles = {
                "til_rich": ("lymphocyte-rich tissue",),
                "immune": ("lymphocyte-rich tissue",),
                "tumor": ("tumor",),
                "stroma": ("stroma",),
            }
            labels = []
            for site_id, site in rows:
                key = (site.get("source"), site["patch_index"])
                if key not in quality:
                    quality[key] = site_visibility(site)
                if quality[key] == "low_color_variation":
                    rejected_sites.append(
                        dict(
                            term=tid,
                            patch_index=site["patch_index"],
                            source=site.get("source"),
                            reason="low_native_RGB_1_to_99_percentile_span_all_channels",
                        )
                    )
                    continue
                raw_role = site.get("role")
                role = roles.get(raw_role, (raw_role or "unassigned",))[-1]
                xy = (site.get("source_x"), site.get("source_y"))
                unit = (
                    "level-0 pixels" if site.get("coordinate_unit") == "level0_pixels" else "grid"
                )
                grid = (
                    f", {unit} {xy[0]:g}, {xy[1]:g}"
                    if all((isinstance(v, (int, float)) for v in xy))
                    else ""
                )
                labels.append(f"{site['patch_index']} ({role}{grid})")
                first_sites.setdefault(name, (labels[-1], site_id))
                ids.append(site_id)
            if labels:
                text += " Retrieved patches and predicted tissue roles were "
                text += ", ".join(labels) + "."
            else:
                checks["location"] = False
                text += " No usable candidate tissue location was returned."
            rejected = [
                str(site["patch_index"])
                for (_, site) in rows
                if quality[site.get("source"), site["patch_index"]] == "low_color_variation"
            ]
            if rejected:
                text += (
                    (
                        " Native fields with too little color variation for tissue interpretation "
                        "were excluded: "
                    )
                    + ", ".join(rejected)
                    + "."
                )
                ids.extend((e for (e, site) in rows if str(site["patch_index"]) in rejected))
        paras.append({"kind": "observation", "text": text, "evidence_ids": ids})
    if ranks:
        groups = strategy["groups"]
        high = [n for (n, (band, _)) in bands.items() if band in {">P90", "P75–P90"}]
        if high:
            leads = [n for n in high if n in first_sites] or high
            lead = leads[0]
            lead_id = scores[lead][0]
            summary = (
                f"Among the selected pathways, {lead} scored above the upper quartile of its "
                "same-cancer reference."
            )
            ids = [lead_id, bands[lead][1]]
            if lead in first_sites:
                (label, site_id) = first_sites[lead]
                summary += f" One site for reviewing this signal is patch {label}."
                ids.append(site_id)
            paras.insert(0, dict(kind="observation", text=summary, evidence_ids=ids))
        labels = ", ".join((f"{g['theme']} ({len(g['pool'])})" for g in groups))
        note = (
            f"The candidate search covered {labels} pathways by theme. These scores describe the "
            "named processes."
        )
        if strategy.get("panel_size"):
            note = f"The ranking covers {strategy['panel_size']} inferred pathway scores on this slide."
        if bands:
            lower = [n for (n, (band, _)) in bands.items() if band in {"≤P10", "P10–P25"}]
            if high and lower:
                note += (
                    " The selected processes include both upper- and lower-quartile signals; they "
                    "do not show a uniform increase."
                )
            elif not high:
                note += " None of the reported pathways scored above its reference upper quartile."
            if any(("negative regulation" in n.lower() for n in high)):
                note += (
                    " A high score for a negative-regulation pathway concerns the regulatory "
                    "process and does not establish activation of its target."
                )
        if not reference:
            note += (
                " A compatible same-cancer reference was unavailable. Only within-slide ranks "
                "could be interpreted."
            )
        if any((n["domain"] == "case_measurement" for n in discovery["understanding"]["needs"])):
            note += (
                " The retrieved records contain histology-based predictions. No patient assay "
                "result was retrieved for the requested measurement."
            )
        if discovery["task"] == "pathway_evidence_and_sites":
            note += (
                " The observed data are the H&E fields at the recorded grid coordinates. The "
                "pathway activity and tissue labels at those sites are model predictions."
            )
        paras.append(
            {
                "kind": "limitation",
                "text": note,
                "evidence_ids": [rid for (rid, _) in ranks]
                + [key for key in ledger if key.startswith("COHORT")],
            }
        )
    checks["functional"] &= bool(ranks) and (not missing)
    needs = discovery["understanding"]["needs"]
    audit = [
        dict(need=n["need"], domain=n["domain"], covered=checks.get(n["domain"], False))
        for n in needs
    ]
    if missing:
        audit.extend((dict(need=t, domain="functional", covered=False) for t in missing))
    if discovery["task"] == "pathway_evidence_and_sites" and (not checks["location"]):
        audit.append(dict(need="pathway-matched tissue sites", domain="location", covered=False))
    return (paras, audit, rejected_sites)


def compose_atlas(
    question, result, report, previous, bundle_path, *, generator=None, kb=None, **_unused
):
    from functools import partial

    from vqa.answers.grounded_dialogue import (
        KB,
        biology_schema,
        build_packet,
        explanation_prompt,
        fingerprint,
        render_registered_symbols,
        validate_response,
    )
    from vqa.answers.relational_source_checks import binding_errors
    from vqa.answers.source_verifier import (
        case_inference_errors,
        representation_errors,
        source_kind_errors,
        source_semantic_errors,
    )
    from vqa.evidence.case_context import case_context_prompt, known_case_context
    from vqa.qwen_planner_backend import call_semantic_planner

    record = {
        "status": "generation_failed",
        "attempts": [],
        "review_status": "source_integrity_not_completed",
        "answer_quality": {"status": "not_assessed"},
        "semantic_entailment_automatically_proven": False,
        "execution_policy": "atlas_execution",
        "offline_quality_review_required": True,
    }
    try:
        (packet, ledger) = build_packet(
            question, result, report, previous, bundle_path, kb=kb or KB, source_checked=True
        )
        from vqa.answers.source_display import assign_source_kinds, display_bindings, paragraph_text

        packet["score_display_values"] = display_bindings(ledger)
        import re

        if re.search("\\b(?:unrounded|exact|raw)\\b", question, re.I):
            packet["score_display_values"] = {
                k: v
                for (k, v) in packet["score_display_values"].items()
                if all((x["rule"].startswith("Exact integer") for x in v))
            }
        writer = generator or partial(call_semantic_planner, use_writer=packet["language"] == "en")
        record.update(
            packet=packet,
            source_ledger=ledger,
            atomic_source_ledger=ledger,
            packet_sha256=fingerprint(packet),
            validation_scope=(
                "schema, cited identities, literal quantities, coordinate/set bindings and source "
                "types; not semantic truth"
            ),
        )
        drug_sources = returned_drug_sources(result, ledger)
        if not any(
            (
                s["scope"] not in {"supplied_case_metadata", "query_execution_receipt"}
                and (not s["scope"].startswith("query_execution"))
                for s in ledger.values()
            )
        ):
            record.update(
                error="No retrieved records for a biological explanation",
                validation_errors=[{"code": "NO_EXPLANATION_SOURCE"}],
            )
            return record
        from vqa.evidence_checks import focus, guidance_errors, tissue_coverage

        operations = {req.get("operation") for req in result.get("requests", [])}
        validation = "validation" in operations or any(
            claim.get("source") == "prospective_validation_definition"
            for claim in result.get("claims", [])
        )
        prior = previous.get("last_evidence_record") or {}
        followup = bool(
            prior
            and "H0" in ledger
            and operations.intersection({"spatial", "validation"})
            and not operations.intersection({"verification", "verify", "verify_previous"})
        )
        discovery = result.get("semantic_discovery") or {}
        if not (validation or followup) and discovery.get("task") in {
            "pathway_evidence",
            "pathway_evidence_and_sites",
        }:
            (paragraphs, audit, rejected_sites) = functional_evidence_paragraphs(
                discovery, report, ledger, bundle_path, packet["language"]
            )
            if not paragraphs:
                record.update(
                    error="No selected pathway score could be verified",
                    validation_errors=[{"code": "MISSING_THEME_SCORE"}],
                )
                return record
            overview = discovery["understanding"].get("answer_subject") == "specimen"
            if (overview or discovery["task"] == "pathway_evidence_and_sites") and all(
                (n["covered"] for n in audit)
            ):
                if overview:
                    from vqa.answers.case_overview import compose_case_overview

                    narrative = compose_case_overview(
                        question,
                        packet["language"],
                        discovery,
                        result,
                        report,
                        ledger,
                        rejected_sites,
                        generator or call_semantic_planner,
                        writer,
                    )
                    if not narrative or not narrative["paragraph"]:
                        audit.append(
                            dict(
                                need="case-level synthesis of tissue and pathway evidence",
                                domain="interpretation",
                                covered=False,
                            )
                        )
                else:
                    from vqa.spatial.tissue_narrative import compose_tissue_narrative

                    narrative = compose_tissue_narrative(
                        question,
                        packet["language"],
                        discovery,
                        result,
                        ledger,
                        rejected_sites,
                        generator or call_semantic_planner,
                        writer,
                        spatial=report.get("spatial_evidence"),
                    )
                if narrative:
                    record["tissue_narrative_attempts"] = narrative["attempts"]
                    if narrative["paragraph"]:
                        record["supporting_details"] = paragraphs
                        paragraphs = [narrative["paragraph"]] + (
                            paragraphs if narrative["supporting_details"] else []
                        )
                        record["tissue_narrative_provenance"] = (
                            "model-written interpretation checked against tissue labels, "
                            "local pathway evidence and whole-slide records"
                        )
            record.update(
                status="source_status_only",
                method="compared_functional_plans",
                obligation_checks=audit,
                rejected_spatial_sites=rejected_sites,
                answer_quality={
                    "status": "covered" if all((n["covered"] for n in audit)) else "partial"
                },
                paragraphs=paragraphs,
                review_status="source_records_rendered",
                validation_errors=[],
                answer=paragraph_text(paragraphs),
            )
            return record
        messages = explanation_prompt(
            question, packet["language"], ledger, previous, source_checked=True
        )
        messages[0]["content"] += " " + case_context_prompt(known_case_context(report))
        needs = (result.get("question_understanding") or {}).get("needs", [])
        if needs:
            messages[0]["content"] += (
                " Address every requested item in the following checklist: "
                + json.dumps(needs, ensure_ascii=False)
            )
        if any((n["domain"] == "interpretation" for n in needs)):
            messages[0]["content"] += (
                " State concretely which reported facts come from coordinates or records and "
                "which are inferred. For a slide pathway score and tissue roles, the score "
                "and the role labels are image predictions. Grid coordinates identify sites "
                "for review on H&E. Cite the actual slide records for this distinction."
            )
        messages[0]["content"] += (
            " Answer the whole original question using the returned records. Distinguish "
            "image-inferred functional patterns, computed spatial facts and general reference "
            "biology. A pathway prediction is not a measured activation or gene expression "
            "event. For spatial questions use returned region IDs or coordinates, not tissue "
            "counts as a substitute. For topology explain the recorded PCEP "
            "contribution-field quantity and source; the preview is not a strongest-feature "
            "ranking. Regions suggested for inspection do not establish that microscopy will "
            "reveal a molecular event. Use primary-source excerpts for biochemical details. "
            "When required evidence is absent, state the specific gap. Produce concise, "
            "connected prose and original evidence IDs; no claim of independent verification."
        )
        if drug_sources:
            messages[0]["content"] += (
                " Answer the drug question first. In the first drug sentence copy the exact "
                "full drug name and paired gene symbol together from ONE matching record. "
                "Cite that same record in evidence_ids. Use the original JSON schema. For a "
                "research nomination select exactly one matching ranking_eligible=true row "
                "when available unless the user requests multiple pairs. Respect any named "
                "entity, exclusions and explicit list or comparison request. Never select by "
                "input order or claim a best drug. If none qualifies, state that no qualified "
                "nomination is supported. A missing eligibility flag is unknown. For a "
                "returned database relation with unverified or failed eligibility, "
                "distinguish the documented pair explicitly as a database association only "
                "and never nominate it as eligible. For a nomination include the associated "
                "pathway, exact model score and database source whenever supplied, unless the "
                "user excludes those details. Otherwise follow the requested level of detail. "
                "Cite each fact using evidence_ids. Do not borrow the target from a pathway "
                "title or combine fields from different links. Explain the documented link "
                "using only supplied evidence. Separate predicted scores from reference "
                "events and hypotheses. Do not infer measured expression, binding, efficacy, "
                "approval, patient suitability or treatment from a database link. Follow the "
                "language and paragraph rules. Never append a free-text decision footer."
            )
        elif any(
            (
                r.get("operation") == "collection"
                or (
                    r.get("operation") == "links"
                    and re.search("\\b(?:drugs?|inhibitors?)\\b", question, re.I)
                )
                for r in result.get("requests", [])
            )
        ):
            messages[0]["content"] += (
                " No matching drug-target pair is supplied here. For a drug request state the "
                "evidence gap and do not name a drug. Distinguish missing records from failed "
                "qualification only if documented. Never infer that no therapy exists."
            )
        if packet["language"] == "en":
            focus(messages, validation, followup)
        tissue_sources = [
            key
            for key, item in ledger.items()
            if item.get("record", {}).get("source_kind") == "case_tissue_summary"
        ]
        if "tissue" in operations and tissue_sources:
            messages[0]["content"] += (
                " Include a short observation on tissue composition. Give the total number of "
                "retained patches and the predicted count for each tissue role. Use the "
                "tissue_roles counts, separate from the neighboring patch counts. Describe "
                "til_rich as lymphocyte-rich tissue. Cite "
                + tissue_sources[0]
                + " in evidence_ids only. Cover all requested findings before any background."
            )
            if "report" in operations:
                messages[0]["content"] += (
                    " Summarize the report's selected pathways by name. Their scores determine "
                    "the ranking, with identifiers used only to break ties. Omit scores, ranking "
                    "details and textbook definitions unless specifically requested."
                )
        caller = writer
        for attempt in range(2):
            raw = caller(
                messages,
                max_new_tokens=768,
                json_schema=biology_schema(ledger, source_checked=True),
                repetition_penalty=1.05,
            )
            audit = {"attempt": attempt, "raw_output": raw}
            record["attempts"].append(audit)
            try:
                parsed = json.loads(raw)
                Draft202012Validator(biology_schema(ledger, source_checked=True)).validate(parsed)
            except (ValueError, ValidationError) as exc:
                audit["protocol_error"] = str(exc)
                if attempt == 0:
                    messages += [
                        {"role": "assistant", "content": raw},
                        {
                            "role": "user",
                            "content": (
                                "Return shorter complete JSON in the supplied schema. Preserve "
                                "source identities and do not invent facts."
                            ),
                        },
                    ]
                    continue
                record.update(
                    error="Writer protocol failure",
                    validation_errors=[{"code": "WRITER_PROTOCOL_ERROR"}],
                )
                return record
            record["source_kind_assignment"] = assign_source_kinds(parsed["paragraphs"], ledger)
            errors = validate_response(
                parsed, packet, ledger, allow_background=True, source_checked=True
            )
            for i, p in enumerate(parsed["paragraphs"]):
                p["text"] = render_registered_symbols(p["text"], packet, ledger)
                failures = (
                    case_inference_errors(p["text"], p["evidence_ids"], ledger)
                    + source_kind_errors(p, ledger)
                    + representation_errors(p["text"], p["evidence_ids"], ledger)
                    + binding_errors(p["text"], p["evidence_ids"], ledger)
                    + source_semantic_errors(p["text"], p["evidence_ids"], ledger)
                )
                errors.extend(({"paragraph": i, **e} for e in failures))
            if packet["language"] == "en":
                checks = guidance_errors(
                    parsed["paragraphs"],
                    ledger,
                    prior.get("answer_text", "") if followup else "",
                    validation,
                )
                if "tissue" in operations and tissue_sources:
                    coverage = tissue_coverage(
                        question, parsed["paragraphs"], ledger, tissue_sources[0]
                    )
                    record["tissue_coverage"] = coverage
                    if not coverage["covered"]:
                        checks.append({"code": coverage["reason"]})
                if checks and not errors and attempt == 0:
                    audit["deterministic_errors"] = checks
                    messages = list(messages) + [
                        {
                            "role": "user",
                            "content": (
                                "Write a fresh answer using the same JSON schema. Correct these "
                                "issues using only the current records: "
                            )
                            + ", ".join(x["code"] for x in checks)
                            + ". Omit unsupported comparisons.",
                        }
                    ]
                    continue
                errors.extend(checks)
            coverage = drug_answer_coverage(parsed["paragraphs"], drug_sources)
            record["drug_task_coverage"] = coverage
            if not errors and (not coverage["covered"]):
                audit["omitted_returned_task"] = coverage
                if attempt == 0:
                    ids = list(dict.fromkeys((s["evidence_id"] for s in drug_sources)))
                    messages += [
                        {"role": "assistant", "content": raw},
                        {
                            "role": "user",
                            "content": (
                                "The draft omitted the requested sourced pair. Put the exact full "
                                "drug name and its paired gene symbol in one sentence from the "
                                "same record. Preserve the eligibility limits. Cite the matching "
                                "ID in evidence_ids. Keep the existing JSON schema. Available "
                                "relation source IDs: "
                            )
                            + json.dumps(ids)
                            + (
                                ". Preserve the original question and source identities; this is "
                                "a research association, not a patient regimen or an "
                                "approval claim."
                            ),
                        },
                    ]
                    continue
                errors.append(
                    {
                        "code": "RETURNED_DRUG_TASK_OMITTED",
                        "detail": "Returned drug association was not expressed with its target and source citation.",
                    }
                )
            audit["deterministic_errors"] = errors
            if errors:
                record.update(
                    error="Source-integrity check failed; retrieved records remain available",
                    validation_errors=errors,
                )
                return record
            record.update(
                status="generated_source_bound_pending_review",
                review_status="deterministic_source_integrity_passed_quality_unassessed",
                paragraphs=parsed["paragraphs"],
                validation_errors=[],
                answer=paragraph_text(parsed["paragraphs"]),
            )
            return record
    except Exception as exc:
        record.update(
            error=repr(exc),
            validation_errors=[{"code": "ATLAS_EXPLANATION_ERROR", "detail": str(exc)}],
        )
    return record
