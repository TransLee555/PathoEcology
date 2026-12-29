import math

_STATS = {
    "finite_count": "number of finite positive-length persistence intervals",
    "essential_count": "number of persistence classes remaining essential",
    "total_persistence": "sum of finite positive interval lengths",
    "max_persistence": "maximum finite positive interval length",
    "mean_persistence": "mean finite positive interval length",
    "median_persistence": "median finite positive interval length",
    "q90_persistence": "90th percentile of finite positive interval lengths",
    "persistence_entropy": "Shannon entropy of finite interval lengths divided by their sum",
    "mean_birth": "mean birth filtration value of finite intervals",
    "mean_death": "mean death filtration value of finite intervals",
    "betti_score_area": "area under the Betti-number curve across score thresholds",
    "essential_birth_score_sum": "sum of birth scores of essential classes",
}
_C3 = {
    "cross_role_required_H1": "joint loops outside the image of the disjoint single-role H1 map (cokernel rank)",
    "single_role_supported_H1": "joint loops represented by the single-role H1 map (image rank)",
    "cross_role_H0_merge": "single-role components joined in the joint complex (kernel rank of the H0 inclusion map)",
    "role_a_H1_filled": "role-a loops filled in the joint complex (kernel rank of its H1 inclusion map)",
    "role_b_H1_filled": "role-b loops filled in the joint complex (kernel rank of its H1 inclusion map)",
    "role_a_H0_joined": "role-a components joined in the joint complex (kernel rank of its H0 inclusion map)",
    "role_b_H0_joined": "role-b components joined in the joint complex (kernel rank of its H0 inclusion map)",
    "mixed_H0_components": "joint connected components containing both tissue roles",
}


def enrich_sec_record(row):
    row = dict(row)
    col = row["feature"]
    parts = col.split("__")
    family = str(row.get("family", ""))
    value = row.get("value")
    finite = isinstance(value, (int, float)) and math.isfinite(value)
    row["value_status"] = (
        "missing" if not finite else "computed_zero" if value == 0 else "computed_nonzero"
    )
    row["zero_meaning"] = (
        "A computed zero is not missing. It describes this topological statistic only; it "
        "does not establish absent tissue, no co-localized patches or no biological mechanism."
    )
    row["smoothing_definition"] = (
        "Gaussian h is a smoothing bandwidth in source patch-grid units, not a hard "
        "co-occurrence distance or biological interaction radius."
    )
    stat = parts[-1]
    if "C3" in family or stat in {"rank_score_area", "peak_positive_score_rank"}:
        metric = parts[-2]
        meaning = _C3.get(metric, "the registered inclusion-map metric " + metric)
        summary = (
            "integral of this metric across positive score thresholds"
            if stat == "rank_score_area"
            else "maximum value of this metric over strictly positive score thresholds"
        )
        row["semantic_definition"] = meaning + "; reported summary: " + summary + "."
        row["calculation_source"] = (
            "spatial/role_relations.py::relation_sweep; metrics and areas/peaks"
        )
        row["value_unit"] = (
            "rank multiplied by dimensionless score"
            if stat == "rank_score_area"
            else "homology-map rank/component count, not pathway-strength rank"
        )
    else:
        hom = next((x for x in parts if x in {"H0", "H1"}), "")
        meaning = _STATS.get(stat, "registered topological summary " + stat)
        base = "connected-component" if hom == "H0" else "loop" if hom == "H1" else "homology"
        if "direction_mean" in parts:
            meaning = "arithmetic mean of the two directional " + base + " summaries: " + meaning
        elif "direction_absdiff" in parts:
            meaning = (
                "absolute difference of the two directional " + base + " summaries: " + meaning
            )
        else:
            meaning = base + " persistence summary: " + meaning
        row["semantic_definition"] = meaning + "; a persistence interval is not a patch or cell."
        row["calculation_source"] = (
            "spatial/core.py::C2 directional summaries; spatial/persistence.py::_summary"
            if "C2" in family
            else "spatial/persistence.py::_summary and persistence_h0_h1"
        )
        row["value_unit"] = (
            "finite persistence-interval count (possibly averaged/differenced)"
            if stat == "finite_count"
            else "dimensionless topological summary on the registered contribution field"
        )
    return row
