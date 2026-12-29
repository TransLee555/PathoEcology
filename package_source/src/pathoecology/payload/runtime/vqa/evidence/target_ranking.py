import copy
import math
import re


def asks_target_association(question):
    return bool(
        re.search(
            r"\b(?:target[– -]disease|disease[– -]target|disease association)\b", question, re.I
        )
        or (
            re.search(r"\bopen[ -]*targets\b", question, re.I)
            and (
                re.search(r"\b(?:scores?|diseases?|association scores?|cancers?)\b", question, re.I)
                or not re.search(r"\b(?:drugs?|inhibitors?|medications?)\b", question, re.I)
            )
        )
    )


def association_lookup(packet):
    """Bind a simple database read to the single target named in the question."""
    guard = packet["input_constraints"]
    refs = guard.get("target_ranking_subjects", [])
    if not refs or not asks_target_association(packet["question"]):
        return None
    if any(a.get("excluded") or a["type"] != "target" for a in packet["anchors"]):
        return None
    if len({packet["references"][key]["canonical"] for key in refs}) != 1:
        return None
    # Leave interpretation, cross-disease queries and further tasks to the semantic planner.
    text = re.sub(r"\[\w+:target\]", "", packet["text"]).lower()
    if not re.search(r"\bopen[ -]*targets\b", text) or not re.search(r"\bscores?\b", text):
        return None
    context = (packet.get("case_context") or {}).get("cancer_type") or ""
    if context:
        text = re.sub(r"\b" + re.escape(context.lower()) + r"\b", "", text)
    words = set(re.findall(r"\w+", text))
    allowed = set(
        "a an and any are as association associations cancer carcinoma case direct disease "
        "does first for from give has in is its links list me of on open opentargets please "
        "rank ranked ranking recorded report reports score scores show slide target targets "
        "the this to what which with why drug drugs".split()
    )
    if words - allowed or ("why" in words and not re.search(r"\brank", text)):
        return None
    return {
        "operation": "target_ranking_with_drug_research"
        if guard.get("target_drug_research")
        else "target_ranking",
        "subject_ref": refs[0],
    }


def association_answer(result, ledger):
    """Report the matched score and only independently retrieved links for that gene."""
    from vqa.evidence.atlas_runtime import returned_drug_sources

    ranks = [c["value"] for c in result["claims"] if c["source"] == "target_ranking"]
    if len(ranks) != 1:
        return "The requested candidate target was not found in this case report."
    value = ranks[0]
    gene = value["target"]
    parts = [association_text(gene, value.get("open_targets_association"))]
    if re.search(r"\brank", result["question"], re.I):
        text = f"{gene} ranks {value['rank']} in this case with a score of {value['final_target_score']:.4f}."
        replay = value.get("replayed_score")
        if replay:
            evidence = value["ranking_evidence"]
            text += (
                f" Pathway support ({evidence['term_support']:.4f}) and axis support "
                f"({evidence['axis_support']:.4f}) carry weights of {replay['term_weight']:.0%} "
                f"and {replay['axis_weight']:.0%}, respectively."
            )
        if value["same_score_count"] > 1:
            text += f" {value['same_score_count']} candidates share this score."
        parts.insert(0, text + " The Open Targets association does not affect the ranking.")
    if any(r["operation"] == "links" for r in result["requests"]):
        drugs = sorted(
            {
                d["drug_name"]
                for d in returned_drug_sources(result, ledger)
                if d["gene_symbol"] == gene
            }
        )
        if drugs:
            parts.append(f"The retrieved records link {gene} to " + ", ".join(drugs) + ".")
        elif any(
            q["contract"]["operation"] == "links" and not q["coverage"]["complete"]
            for q in result["query_results"]
        ):
            parts.append(f"The drug lookup for {gene} was incomplete.")
        else:
            parts.append(f"No drug link for {gene} was found in the retrieved records.")
    return "\n\n".join(parts)


def association_sources(report, claims):
    """Return one external disease record per retrieved candidate target."""
    targets = set()
    for claim in claims:
        kind = claim.get("source")
        if kind not in {"target_ranking", "formal_mechanism_link", "evidence_rows"}:
            continue
        value = claim.get("value")
        for row in value if isinstance(value, list) else [value]:
            if isinstance(row, dict):
                targets.add(
                    row.get("target") if kind == "target_ranking" else row.get("gene_symbol")
                )
    candidates = (report.get("therapeutics") or {}).get("formal_target_hypotheses", [])
    for i, row in enumerate(candidates):
        gene = row.get("target")
        if not gene or gene not in targets:
            continue
        association = (row.get("therapeutic_evidence") or {}).get("open_targets_association")
        if not association:
            continue
        targets.remove(gene)
        yield {
            "scope": "reference_target_disease",
            "record": {"gene_symbol": gene, **association},
            "source": {
                "database": "Open Targets",
                "dataset": "association_overall_direct",
                "field": (
                    f"therapeutics.formal_target_hypotheses[{i}]"
                    ".therapeutic_evidence.open_targets_association"
                ),
            },
        }


def ranking_evidence(report, target):
    rows = report.get("therapeutics", {}).get("formal_target_hypotheses", [])
    matches = [r for r in rows if r.get("target") == target]
    if len(matches) != 1:
        return None
    row = copy.deepcopy(matches[0])
    score = row.get("final_target_score")
    if not isinstance(score, (int, float)) or not math.isfinite(score):
        return None
    recorded = row.get("ranking_evidence") or {}
    evidence = dict(
        target=target,
        rank=row.get("rank"),
        final_target_score=score,
        rank_scope=row.get("rank_scope"),
        ranking_method=report["therapeutics"].get("ranking_method"),
        ranking_evidence=recorded,
        mechanistic_provenance=row.get("mechanistic_provenance"),
        higher_score_count=sum((r.get("final_target_score", -math.inf) > score for r in rows)),
        same_score_count=sum(
            (
                math.isclose(r.get("final_target_score", -math.inf), score, abs_tol=1e-12)
                for r in rows
            )
        ),
        next_lower=next(
            (
                dict(target=r["target"], score=r["final_target_score"])
                for r in sorted(rows, key=lambda r: -r.get("final_target_score", -math.inf))
                if r.get("final_target_score", -math.inf) < score
            ),
            None,
        ),
        score_is_probability=False,
        drug_efficacy_determines_rank=False,
    )
    association = (row.get("therapeutic_evidence") or {}).get("open_targets_association")
    if association:
        evidence["open_targets_association"] = association
    from therapeutics.config import TherapeuticsConfig

    cfg = TherapeuticsConfig()
    total = cfg.ALPHA_TERM_SUPPORT + cfg.BETA_AXIS_SUPPORT
    (term, axis) = (recorded.get("term_support"), recorded.get("axis_support"))
    if total > 0 and isinstance(term, (int, float)) and isinstance(axis, (int, float)):
        (wt, wa) = (cfg.ALPHA_TERM_SUPPORT / total, cfg.BETA_AXIS_SUPPORT / total)
        replay = min(1.0, max(0.0, wt * term + wa * axis))
        if math.isclose(score, replay, abs_tol=1e-08):
            evidence["replayed_score"] = dict(
                term_weight=wt,
                axis_weight=wa,
                value=replay,
                scope="Current scorer formula replay matches this stored score",
            )
    return evidence


def association_text(gene, association):
    if not association:
        return f"No matching Open Targets disease association is stored for {gene} in this report."
    disease = f"{association['disease_name']} ({association['disease_id']})"
    direct = association.get("direct_score")
    context = association["context_score"]
    if direct is None:
        return f"The Open Targets context score for {gene} and {disease} is {context:.4f}."
    text = f"The Open Targets direct association score for {gene} and {disease} is {direct:.4f}."
    if not math.isclose(direct, context):
        text += f" Cancer context matching gives a score of {context:.4f}."
    return text


def ranking_text(question, result):
    from vqa.evidence.term_names import term_name

    values = [c["value"] for c in result.get("claims", []) if c.get("source") == "target_ranking"]
    parts = []
    for value in values:
        (gene, rank, score) = (value["target"], value["rank"], value["final_target_score"])
        if asks_target_association(question):
            parts.append(association_text(gene, value.get("open_targets_association")))
            if not re.search(r"\brank|\btop[- ]target", question, re.I):
                continue
            parts[-1] += " This evidence does not enter the target ranking."
        text = (
            f"In this case’s candidate target list, {gene} is ranked {rank}, with a stored score "
            f"of {score:.4f}."
        )
        replay = value.get("replayed_score")
        recorded = value["ranking_evidence"]
        if replay:
            expression = (
                f"{replay['term_weight']:.2g} × {recorded['term_support']:.4f} + "
                f"{replay['axis_weight']:.2g} × {recorded['axis_support']:.4f} = {score:.4f}"
            )
            text += (
                " The pathway-support and axis-support weights reproduce the score: "
                + expression
                + "."
            )
        lower = value.get("next_lower")
        if lower:
            text += (
                f" The next lower-scoring candidate is {lower['target']} ({lower['score']:.4f})."
            )
        if value["same_score_count"] > 1:
            text += (
                f" {value['same_score_count']} candidates share this score; displayed ranks "
                "retain the stored list order."
            )
        anchor = (value.get("mechanistic_provenance") or {}).get("term_id")
        if anchor:
            text += " Its recorded case pathway anchor includes " + term_name(anchor) + "."
        text += (
            " This is a model-evidence ranking, not a measurement of target expression or "
            "drug efficacy."
        )
        parts.append(text)
    return "\n\n".join(parts)
