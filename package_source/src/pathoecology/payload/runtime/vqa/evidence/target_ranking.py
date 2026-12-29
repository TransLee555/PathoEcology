import copy
import math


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


def ranking_text(question, result):
    from vqa.evidence.term_names import term_name

    values = [c["value"] for c in result.get("claims", []) if c.get("source") == "target_ranking"]
    parts = []
    for value in values:
        (gene, rank, score) = (value["target"], value["rank"], value["final_target_score"])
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
