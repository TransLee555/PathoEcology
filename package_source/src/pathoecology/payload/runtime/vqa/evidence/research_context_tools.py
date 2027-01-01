from collections import Counter
from pathlib import Path


def tissue_summary(report):
    import numpy as np

    from vqa.answers.case_overview import tissue_landscape
    from vqa.spatial.tissue_narrative import ROLE, canonical_role_grid, read_role_grid

    spatial = report.get("spatial_evidence") or {}
    sample = str(report["sample_id"])
    if spatial.get("kind") == "canonical_pathway_patch_scores":
        grid = canonical_role_grid(spatial, sample)
        source = Path(spatial["geometry_path"])
        names = ["tumor", "til_rich", "stroma"]
        counts = Counter(role if role in ROLE else "unassigned" for _, role in grid.values())
    else:
        source = Path(spatial.get("field_path", ""))
        if not source.is_file():
            raise FileNotFoundError("No registered patch-role field")
        with np.load(source, allow_pickle=False) as f:
            if str(f["sample_id"].item()) != sample:
                raise ValueError("Tissue field belongs to another sample")
            roles, names = f["role_index"], [str(x) for x in f["role_names"]]
            if roles.ndim != 1 or roles.dtype.kind not in "iu" or len(set(names)) != len(names):
                raise ValueError("Invalid tissue role field")
            counts = Counter(names[k] if 0 <= k < len(names) else "unassigned" for k in roles)
        grid = read_role_grid(source, sample)
    total = sum(counts.values())
    if not total:
        raise ValueError("No retained patches in this case")
    if counts["unassigned"] and "unassigned" not in names:
        names.append("unassigned")
    rows = [
        {"role": name, "patch_count": counts[name], "retained_patch_fraction": counts[name] / total}
        for name in names
    ]
    contacts = []
    if grid and len(grid) == total:
        landscape = tissue_landscape(grid)
        neighbor_roles = set(ROLE.values())
        for center, neighbors in landscape[
            "patches_of_each_role_bordering_each_other_role"
        ].items():
            base = landscape["predicted_roles"][center]
            for neighbor in sorted(neighbor_roles - {center}):
                n = neighbors.get(neighbor, 0)
                contacts.append(
                    dict(
                        center=center,
                        neighbor=neighbor,
                        touching=n,
                        base=base,
                        percent=round(100 * n / base, 1),
                    )
                )
    return {
        "sample_id": sample,
        "retained_patch_count": total,
        "tissue_roles": rows,
        "contacts": contacts,
        "contact_definition": (
            "Each center patch is counted once per adjacent tissue role across shared edges. The "
            "denominator is the number of patches of the center role."
        ),
        "source_path": str(source),
        "scope": "coarse image-predicted patch roles, not direct visual microscopy findings",
        "unavailable_observations": (
            "Cellularity, stromal density, atypia, necrosis and cell-level identities were not "
            "recorded by this source. Do not invent them."
        ),
    }


def validation_design(report, selected):
    return {
        "sample_id": report["sample_id"],
        "selected_subjects": [{"type": x["type"], "name": x["canonical"]} for x in selected],
        "source_path": str(Path(__file__).resolve()),
        "scope": "prospective measurement design; no patient assay has been performed",
        "measurement_definitions": {
            "RNA_expression": (
                "Independent RNA measurement in a corresponding specimen or selected tissue "
                "region can test expression of registered pathway genes and an independently "
                "computed pathway score."
            ),
            "protein_abundance": (
                "A validated protein assay can test abundance of the named protein, if protein "
                "abundance is the proposed premise; RNA alone does not establish it."
            ),
            "activation": (
                "A mechanism-specific functional or activation-state assay is required to test an "
                "activation premise; total RNA or protein abundance alone does not "
                "establish activation."
            ),
            "spatial_origin": (
                "A spatial molecular assay or region-resolved independent measurement is required "
                "to test a proposed tissue location; bulk measurements do not localize it."
            ),
            "causality": (
                "A controlled perturbation with an appropriate functional readout is required to "
                "test a causal relationship; an observational association alone does not "
                "establish causality."
            ),
        },
        "comparison_design": (
            "Compare a region of higher predicted activity with a lower-scoring region matched "
            "for tissue compartment. Similar or reversed measurements would weaken a proposed "
            "expression difference."
        ),
        "proposal_rule": (
            "Select a measurement matching the stated hypothesis and its source-supported "
            "premises. Any named gene must come from retrieved membership/reference records. "
            "Describe a proposed future test, not an existing finding or guaranteed outcome."
        ),
    }
