from __future__ import annotations


class AnswerComposer:
    def compose(self, report, state, plan, discourse):
        from vqa.interactive_engine import (
            _render_fragility,
            _render_phenotype,
            _render_selected_spatial,
        )

        (parts, claims, focal) = ([], [], [])
        intents = set(plan.intents)

        def fact(source, value):
            claims.append({"source": source, "value": value})
            return value

        if "sec_numeric" in intents:
            rows = state.get("sec_records", [])
            for row in rows:
                fact("sec_records", row)
                focal.append({"type": "sec", "value": row["feature"]})
                parts.append(
                    (
                        f"SEC: {row['feature']}. raw={row['value']}. h={row['h']} "
                        f"({row['h_unit'] or 'no Gaussian scale'}). Source: {row['source_path']}. "
                        f"sample={row['source_sample_id']}."
                    )
                )
            if not rows:
                parts.append(
                    (
                        "The SEC330 dictionary has no matching definition. No other PCEP or "
                        "feature substituted."
                    )
                )
            elif any((r["value"] is None for r in rows)):
                parts.append("A null value denotes missing data.")
            parts.append(
                (
                    "Values follow dictionary order. The spatial scale is h and the filtration "
                    "parameter is τ."
                )
            )
        if "cohort_association" in intents:
            rows = state.get("cohort_records", [])
            for row in rows:
                fact("cohort_records", row)
                focal.append({"type": "sec", "value": row["feature"]})
                parts.append(
                    (
                        f"{row['cancer']} / {row['endpoint']}: "
                        f"{row['effect_measure']}={float(row['ratio']):.4f}, 95% CI "
                        f"{float(row['ci_low']):.4f}–{float(row['ci_high']):.4f}. "
                        f"P={float(row['p']):.4g}, FDR={float(row['q_BH_global']):.4g}, "
                        f"n={row['n']}.Feature: {row['feature']}. Source: {row['source_path']}."
                    )
                )
            if not rows:
                parts.append(
                    "No matching association for this cancer, this SEC  and endpoint."
                    if state.get("cohort_query_has_feature")
                    else "Specify an SEC Feature. Never substitute another feature’s  HR  or  OR."
                )
            parts.append(
                (
                    "Exploratory associations per 1 SD increase. These do not determine "
                    "individual outcomes."
                )
            )
        if "previous_answer_verification" in intents:
            record = state.get("previous_answer_evidence") or {}
            if record:
                fact("previous_answer_evidence", record)
                if record.get("guardrail"):
                    parts.append(
                        (
                            "The previous request was declined, diagnosis, response and treatment "
                            "require clinical review. No molecular measurements or drug efficacy "
                            "data were queried."
                        )
                    )
                else:
                    parts.append(f"Previous evidence (turn {record.get('turn')} ) records: ")
                    for c in record.get("claims", []):
                        parts.append(f"{c['source']}: {c['value']}")
                    parts.append(
                        "source: " + ". ".join(record.get("citations", []))
                        if record.get("citations")
                        else "No external citation was supplied. Case fields are listed, no citation added."
                    )
            else:
                parts.append(
                    "No previous evidence for this case. Evidence is not shared between cases."
                )
        if "capability" in intents:
            return {
                "answer": (
                    "I can query formal case context, frozen global mechanisms, PCEP state, "
                    "target/drug evidence, spatial localization and uncertainty. I cannot "
                    "diagnose, recommend treatment or predict response."
                ),
                "claims": [],
                "focal_entities": [],
            }
        if "clarification" in intents:
            return {
                "answer": discourse["ambiguity"] or "Specify a topic.",
                "claims": [],
                "focal_entities": [],
            }
        summary = "general_case_summary" in intents
        if summary or "phenotype_context" in intents:
            ctx = state["phenotype_context"]
            fact("phenotype_context", ctx)
            if discourse["discourse_act"] == "clarify_absence":
                parts.append(
                    (
                        "The missing evidence is a validated histologic subtype label, not an "
                        "absence of biological signal."
                    )
                )
            if discourse["discourse_act"] == "clarify_absence":
                parts.append(
                    (
                        f"Recorded tissue {ctx.get('cancer_type') or 'unavailable'}, histological "
                        "subtype unconfirmed."
                    )
                )
            else:
                parts.append(_render_phenotype(state, plan))
        limit = 1 if plan.answer_scope == "strongest" else 3
        offset = discourse.get("offset", 0)
        mech = report.get("mechanism", {})
        if summary or intents & {"mechanism_explanation", "ecology_explanation"}:
            rows = state["mechanism_context"]["formal_terms"]
            requested = {e["value"].casefold() for e in plan.entities if e["type"] == "term"}
            if requested:
                rows = (
                    [
                        r
                        for r in rows
                        if str(r.get("term_name") or r.get("term_id")).casefold() in requested
                    ]
                    if rows and isinstance(rows[0], dict)
                    else [r for r in rows if str(r).casefold() in requested]
                )
            rows = rows[offset : offset + limit]
            labels = []
            for r in rows:
                if isinstance(r, dict):
                    name = r.get("term_name") or r.get("term_id") or r.get("name")
                    score = r.get("score", r.get("term_score"))
                else:
                    (name, score) = (str(r), None)
                fact("mechanism_context.formal_terms", r)
                score_label = (
                    "score"
                    if isinstance(r, dict) and r.get("source") == "canonical_upstream.term_scores"
                    else "G"
                )
                labels.append(
                    str(name) + (f" ({score_label}={score:.4f})" if score is not None else "")
                )
                focal.append({"type": "term", "value": str(name)})
            canonical_terms = (
                rows
                and isinstance(rows[0], dict)
                and (rows[0].get("source") == "canonical_upstream.term_scores")
            )
            prefix = (
                "H&E-inferred slide-level pathway activities: "
                if canonical_terms
                else "Frozen SSL case-level global mechanisms: "
            )
            parts.append(
                prefix + ("; ".join(labels) if labels else "no matching formal terms") + "."
            )
            if any(("MUT" in str(r).upper() for r in rows)):
                parts.append(
                    (
                        "Labels such as  mutant/mutation  are part of pathway names, they do not "
                        "imply a mutation in this patient."
                    )
                )
            parts.append("These are model-inferred pathway scores.")
        if summary or "pcep_explanation" in intents:
            pcep_state = mech.get("pcep_state", {})
            canonical = pcep_state.get("canonical_pcep_input") in {
                "A_pre",
                "B_attention_role_pathway",
            }
            score_field = "pcep_scores" if canonical else "stable_pcep_z"
            z = pcep_state.get(score_field, {})
            requested = {e["value"] for e in plan.entities if e["type"] == "pcep"}
            rows = sorted(z.items(), key=lambda kv: (-abs(kv[1]), kv[0]))
            rows = (
                [r for r in rows if r[0] in requested]
                if requested
                else rows[offset : offset + limit]
            )
            labels = []
            for name, value in rows:
                fact("pcep_context." + score_field + "." + name, value)
                labels.append(
                    f"{name} (" + ("coordinate=" if canonical else "z=") + f"{value:.4f})"
                )
                focal.append({"type": "pcep", "value": name})
            prefix = (
                "Frozen PCEP state ordered by absolute PCA coordinate: "
                if canonical
                else "Frozen PCEP state ordered by absolute standardized deviation |z|: "
            )
            parts.append(prefix + (", ".join(labels) or "No matching PCEP values") + ".")
            if rows and (requested or limit == 1):
                identity = mech.get("pcep_semantics", {}).get("rows", [])
                identity = [r for r in identity if r.get("formal_pcep_id") == rows[0][0]]
                identity.sort(key=lambda r: r.get("energy_rank", 10**9))
                if identity:
                    selected = identity[:3]
                    fact("pcep_identity", selected)
                    parts.append(
                        "Representative component loadings: "
                        + "; ".join(
                            (
                                (
                                    f"{r.get('term_name') or r['term_id']} / {r.get('role', '')} "
                                    f"/ {r.get('coefficient')}"
                                )
                                for r in selected
                            )
                        )
                        + "."
                    )
            if canonical:
                parts.append(
                    (
                        "These are frozen PCA coordinates; negative values indicate the negative "
                        "component direction, not legacy cancer-adjusted z scores."
                    )
                )
            else:
                parts.append(
                    (
                        "PCEP describes slide/patient ecology; negative z is a negative component "
                        "deviation, not a diagnosis or clinical biomarker."
                    )
                )
        therapeutic = intents & {
            "target_evidence",
            "therapeutic_evidence",
            "therapeutic_comparison",
            "counterfactual_fragility",
        }
        if therapeutic and (
            not (
                "spatial_grounding" in intents
                and (not intents & {"therapeutic_comparison", "counterfactual_fragility"})
            )
        ):
            rows = state.get("evidence_rows", [])
            if "therapeutic_evidence" in intents and discourse.get("drug_list_requested"):
                count = report.get("therapeutics", {}).get("eligible_drug_count")
                fact("eligible_drug_count", count)
                parts.append(
                    f"There are {count} eligible drug hypotheses."
                    if count is not None
                    else "No verified drug count is available."
                )
                drug_rows = [r for r in rows if r.get("drug_name")]
                rows = drug_rows or (rows if "target_evidence" in intents else [])
            if "counterfactual_fragility" in intents:
                parts.append(_render_fragility(state, plan))
                fact("evidence_rows", rows)
            elif rows:
                selected = state.get("selected_candidates") or rows
                selected = selected[:limit]
                for row in selected:
                    fact("evidence_rows", row)
                    gene = row["gene_symbol"]
                    focal.append({"type": "target", "value": gene})
                    name = gene + (
                        "–" + row["drug_name"] if row.get("drug_name") else " (target only)"
                    )
                    parts.append(f"{name} has target mechanism rank {row.get('formal_rank')}.")
                    rank_evidence = row.get("ranking_evidence") or {}
                    parts.append(
                        f"Global mechanism provenance: {row.get('term') or 'unavailable'}."
                    )
                    if "therapeutic_comparison" in intents:
                        if rank_evidence:
                            parts.append(
                                "Ranking uses term and axis support: "
                                + ", ".join(
                                    (
                                        f"{k}={v}"
                                        for (k, v) in rank_evidence.items()
                                        if k
                                        in {"term_support", "axis_support", "final_target_score"}
                                    )
                                )
                                + "."
                            )
                        else:
                            parts.append(
                                "Ranking details unavailable, no single cause can be inferred."
                            )
                        parts.append(
                            (
                                "External records inform evidence review. Spatial localization, "
                                "does not raise the ranking."
                            )
                        )
                    if row.get("drug_name"):
                        parts.append(
                            (
                                f"Database approval field: {row.get('approved')}. indication "
                                f"compatibility: {row.get('indication_compatibility') or 'unavailable'}.Check "
                                "the current FDA label independently, Eligibility requires "
                                "clinical review."
                            )
                        )
                        if "ranking_eligible" in row:
                            parts.append(
                                (
                                    "Drug evidence criteria: "
                                    f"{('met' if row['ranking_eligible'] else 'unmet, association retained for review only')}. "
                                    f"interaction: {row.get('interaction_type') or 'unspecified'}."
                                )
                            )
                    parts.append(
                        (
                            f"Source: {row.get('source_db') or 'unavailable'}. evidence tier: "
                            f"{row.get('evidence_tier') or 'unavailable'}. source sensitivity: "
                            f"{row.get('source_fragility') or 'unavailable'}."
                        )
                    )
                    if discourse["discourse_act"] == "relationship":
                        wanted = {e["value"] for e in plan.entities if e["type"] == "pcep"}
                        linked = row.get("pcep")
                        parts.append(
                            f"Linked  PCEP provenance  is  {linked or 'unavailable'}."
                            + (
                                "This differs from the requested PCEP program, no direct match confirmed."
                                if wanted and linked not in wanted
                                else "This link describes ecology, target eligibility needs separate support."
                            )
                        )
                parts.append(
                    "These are research hypotheses, they cannot establish treatment eligibility."
                )
            elif not discourse.get("drug_list_requested"):
                parts.append("No matching target/drug record.")
        if "spatial_grounding" in intents:
            regions = state.get("region_grounding", [])
            if state.get("spatial_scope"):
                for r in state.get("local_spatial_evidence", []):
                    fact("local_spatial_evidence", r)
                parts.append(_render_selected_spatial(state, plan))
            elif regions:
                parts.append("Matched formal local term/role support regions:")
                for r in regions[:3]:
                    fact("region_grounding", r)
                    if (
                        r.get("coordinate_unit")
                        or "term" not in r
                        or (not all((k in r for k in ("x", "y", "w", "h"))))
                    ):
                        parts.append(
                            (
                                f"{r['region_id']}: {r.get('term') or ', '.join(r.get('matched_terms', [])) or 'unknown pathway'} "
                                f"/ {r.get('role') or 'unassigned'}. source "
                                f"coordinates={r.get('source_x', r.get('x'))}, "
                                f"{r.get('source_y', r.get('y'))}. "
                                f"unit={r.get('coordinate_unit') or 'unverified'}.Only verified  "
                                "WSI level-0  coordinates can be overlaid."
                            )
                        )
                    else:
                        parts.append(
                            (
                                f"{r['region_id']}: {r['term']} / {r['role']}; level-0 "
                                f"bbox=({r['x']:g}, {r['y']:g}, {r['w']:g}, {r['h']:g}) [x,y,w,h]."
                            )
                        )
                parts.append(
                    (
                        "Regions localize pathway support. They do not establish  PCEP-high,  or "
                        "affect target ranking."
                    )
                )
            else:
                parts.append("No matching regions. No other targets or coordinates substituted.")
        if not parts:
            parts = []
        if plan.entities and therapeutic:
            focal = plan.entities
        elif focal:
            focal = focal[:1]
        return {"answer": "\n".join(parts), "claims": claims, "focal_entities": focal}


def validate_claims(composed, state, report):
    for claim in composed["claims"]:
        (source, value) = (claim["source"], claim["value"])
        if source == "phenotype_context":
            valid = value == state["phenotype_context"]
        elif source == "mechanism_context.formal_terms":
            valid = value in state["mechanism_context"]["formal_terms"]
        elif source.startswith("pcep_context.stable_pcep_z."):
            valid = value == state["pcep_context"].get("stable_pcep_z", {}).get(
                source.rsplit(".", 1)[1]
            )
        elif source.startswith("pcep_context.pcep_scores."):
            context = state["pcep_context"]
            name = source.rsplit(".", 1)[1]
            valid = (
                context.get("canonical_pcep_input") in {"A_pre", "B_attention_role_pathway"}
                and name in context.get("pcep_scores", {})
                and (value == context["pcep_scores"][name])
            )
        elif source == "pcep_identity":
            valid = all((r in report["mechanism"]["pcep_semantics"]["rows"] for r in value))
        elif source == "evidence_rows":
            valid = (
                value in state["evidence_rows"]
                if isinstance(value, dict)
                else all((r in state["evidence_rows"] for r in value))
            )
        elif source == "eligible_drug_count":
            valid = value == report.get("therapeutics", {}).get("eligible_drug_count")
        elif source == "region_grounding":
            valid = value in state["region_grounding"]
        elif source == "local_spatial_evidence":
            valid = value in state["local_spatial_evidence"]
        elif source in {"sec_records", "cohort_records"}:
            valid = value in state.get(source, [])
        elif source == "previous_answer_evidence":
            valid = value == state.get(source)
        else:
            valid = False
        if not valid:
            raise ValueError("Unvalidated factual slot: " + source)
    return {
        "status": "validated",
        "claim_count": len(composed["claims"]),
        "authority": "deterministic_evidence",
    }
