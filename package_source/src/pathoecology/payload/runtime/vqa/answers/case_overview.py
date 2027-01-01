import re
from collections import Counter

from jsonschema import ValidationError

from vqa.evidence.compound_evidence import (
    ask_json,
    object_schema,
    pathway_profile,
    reference_context,
)
from vqa.spatial.tissue_narrative import ROLE, canonical_role_grid, read_role_grid


def tissue_landscape(grid):
    counts = Counter((ROLE.get(role, "unassigned") for (_, role) in grid.values()))
    contacts = {role: Counter() for role in counts if role != "unassigned"}
    for (row, col), (_, label) in grid.items():
        role = ROLE.get(label)
        if not role:
            continue
        neighbors = {
            ROLE.get(grid.get((row + dr, col + dc), (None, ""))[1])
            for (dr, dc) in ((0, -1), (0, 1), (-1, 0), (1, 0))
        }
        contacts[role].update((other for other in neighbors if other and other != role))
    return dict(
        mapped_patches=len(grid),
        predicted_roles=dict(counts),
        patches_of_each_role_bordering_each_other_role={k: dict(v) for (k, v) in contacts.items()},
    )


def pathway_landscape(groups, report):
    (profile, reference) = (pathway_profile(report), reference_context(report))
    terms = {}
    for name in sorted({name for group in groups for name in group["pool"]}):
        if name not in profile:
            continue
        entry = profile[name]
        (tid, score) = (entry["id"], entry["score"])
        cutoffs = reference["cutoffs"].get(tid) if reference else None
        item = dict(pathway=name, inferred_score=score)
        if cutoffs:
            quartile = cutoffs[reference["quantiles"].index(75)]
            item.update(
                reference_upper_quartile=quartile, above_reference_upper_quartile=score > quartile
            )
        terms[tid] = item
    compared = [r for r in terms.values() if "above_reference_upper_quartile" in r]
    return dict(
        themes=[group["theme"] for group in groups],
        terms=terms,
        pathways_reviewed=len(terms),
        pathways_with_reference=len(compared),
        above_reference_upper_quartile=sum((r["above_reference_upper_quartile"] for r in compared)),
        reference_cancer=reference["organ"] if reference else None,
        reference_cases=reference["n"] if reference else None,
    )


def molecular_statements(profile, language):
    n = profile["pathways_with_reference"]
    high = [
        v["pathway"] for v in profile["terms"].values() if v.get("above_reference_upper_quartile")
    ]
    count = len(high)
    if not n:
        return ["A matched cancer reference was unavailable for the reviewed pathways."]
    cancer = profile["reference_cancer"]
    group = f"{cancer} cancer reference"
    pass
    if count == 1:
        return [
            (
                f"Of {n} pathways with a matched reference, the only one with an inferred "
                f"whole-slide score above its {group} upper quartile was {high[0]}."
            ),
            (
                f"Only one of the {n} reviewed pathways with a matched {group} exceeded its upper "
                f"quartile on this slide: {high[0]}."
            ),
        ]
    if count == 0:
        return [
            (
                f"None of the {n} pathways with a matched reference had an inferred whole-slide "
                f"score above its {group} upper quartile."
            )
        ]
    return [
        (
            f"Inferred whole-slide scores exceeded their respective {group} upper quartiles for "
            f"{count} of {n} pathways with a matched reference."
        )
    ]


def matched_tissue_quantities(observation, count, total):
    normalized = observation.replace(",", "").replace(", ", " ")
    numbers = re.findall("(\\d+(?:\\.\\d+)?)(\\s*[%\N{FULLWIDTH PERCENT SIGN}])?", normalized)
    absolute = {float(value) for (value, suffix) in numbers if not suffix}
    percentages = [value for (value, suffix) in numbers if suffix]
    if any(
        (
            abs(float(value) - 100 * count / total)
            > 0.5 * 10 ** (-len(value.partition(".")[2])) + 1e-10
            for value in percentages
        )
    ):
        return False
    return (
        absolute <= {count, total}
        and count in absolute
        and (total in absolute or bool(percentages))
    )


def compose_case_overview(
    question, language, discovery, result, report, ledger, rejected, generator, writer=None
):
    groups = discovery["plan_comparison"]["groups"]
    pathways = pathway_landscape(groups, report)
    spatial = report.get("spatial_evidence") or {}
    if spatial.get("kind") == "canonical_pathway_patch_scores":
        try:
            grid = canonical_role_grid(spatial, result.get("sample_id"))
        except (KeyError, OSError, TypeError, ValueError):
            return None
        path = spatial["geometry_path"]
    else:
        path = (report.get("source_provenance") or {}).get("pathway_field") or spatial.get(
            "field_path"
        )
        grid = read_role_grid(path, result.get("sample_id")) if path else {}
    if not grid or not pathways["terms"]:
        return None
    tissue = tissue_landscape(grid)
    ledger["SLIDEROLES"] = dict(
        scope="retrieved_case_evidence",
        record=dict(source_kind="slide_role_landscape", value=tissue),
        source=dict(field=path, sample_id=result["sample_id"], adjacency="shared grid edge"),
    )
    ledger["THEMEPROFILE"] = dict(
        scope="retrieved_case_evidence",
        record=dict(source_kind="slide_theme_profile", value=pathways),
        source=dict(
            sample_id=result["sample_id"],
            field="mechanism.formal_terms",
            groups=groups,
            reference="vqa/evidence/functional_reference.json",
        ),
    )
    choices = molecular_statements(pathways, language)
    roles = [role for role in tissue["predicted_roles"] if role != "unassigned"]
    if not roles:
        return None
    attempts = []
    try:
        selected = ask_json(
            generator,
            (
                "Choose the mapped tissue compartment most relevant to the biological "
                "interpretation asked about. This is the subject of a tissue observation, not a "
                "claim that the tissue causes the molecular signal."
            ),
            dict(question=question, tissue_map=tissue),
            object_schema(role={"enum": roles}),
            65,
        )["role"]
        count = tissue["predicted_roles"][selected]
        total = tissue["mapped_patches"]
        neighbors = tissue["patches_of_each_role_bordering_each_other_role"][selected]
        context = dict(
            question=question,
            language=language,
            predicted_tissue=selected,
            patches_with_this_label=count,
            all_mapped_patches=total,
            neighboring_tissue_types=list(neighbors),
        )
        attempts.append(dict(selected_role=selected))
        schema = object_schema(
            tissue_observation={"type": "string", "minLength": 1},
            functional_interpretation={"enum": choices},
        )
        for _ in range(2):
            draft = ask_json(
                writer or generator,
                (
                    "Write a concise tissue observation in the requested language for the "
                    "pathologist. Describe what the tissue map classified, how many of the mapped "
                    "patches carry this label, and where these regions lie relative to the "
                    "supplied tissue types. Use digits for the count and denominator. A "
                    "neighboring type means some patches share an edge; different patches may "
                    "have different neighbors. Mention only the map findings in this part. Then "
                    "select the whole-slide molecular finding in the answer schema."
                ),
                context,
                schema,
                310,
            )
            observation = draft["tissue_observation"].strip()
            text = " ".join([observation, draft["functional_interpretation"]])
            from vqa.evidence_checks import numeric_issues

            if numeric_issues(observation) or not matched_tissue_quantities(
                observation, count, total
            ):
                issue = "Use the supplied tissue patch count and total only."
            elif re.search("surround|encircl|enclos", observation, re.I):
                issue = "Sharing a patch edge establishes adjacency only. Describe the tissues as neighbors."
            else:
                review = ask_json(
                    generator,
                    (
                        "Does the tissue sentence accurately state the mapped tissue type, its "
                        "count and the total, and the stated neighboring tissue types? Adjacency "
                        "is not a functional finding, diagnosis, cell interaction, or evidence "
                        "that the scored pathway is active there. Reject added mechanisms or a "
                        "claim that every patch has the same neighbors. Judge only the "
                        "tissue sentence."
                    ),
                    dict(text=observation, source=context),
                    object_schema(verdict={"enum": ["supported", "revise"]}),
                    45,
                )
                issue = (
                    ""
                    if review["verdict"] == "supported"
                    else "Describe only the distribution and predicted tissue labels."
                )
            attempts.append(
                dict(
                    draft=text,
                    problem=issue,
                    tissue_observation=observation,
                    molecular_statement=draft["functional_interpretation"],
                )
            )
            if not issue:
                needs = discovery.get("understanding", {}).get("needs", [])
                details = any((n["domain"] in {"cohort", "case_measurement"} for n in needs))
                return dict(
                    paragraph=dict(
                        kind="observation", text=text, evidence_ids=["SLIDEROLES", "THEMEPROFILE"]
                    ),
                    attempts=attempts,
                    supporting_details=details,
                )
            context.update(previous_observation=observation, correction=issue)
        observation = f"The tissue map classified {count:,} of {total:,} patches as {selected}."
        if neighbors:
            observation += " These include sites adjacent to " + " and ".join(neighbors) + "."
        text = " ".join([observation, draft["functional_interpretation"]])
        attempts.append(
            dict(
                rendered=text,
                tissue_observation=observation,
                molecular_statement=draft["functional_interpretation"],
                generator="atlas_role_counts_and_contacts",
                problem="",
            )
        )
        details = any(
            (
                n["domain"] in {"cohort", "case_measurement"}
                for n in discovery.get("understanding", {}).get("needs", [])
            )
        )
        return dict(
            paragraph=dict(
                kind="observation", text=text, evidence_ids=["SLIDEROLES", "THEMEPROFILE"]
            ),
            attempts=attempts,
            supporting_details=details,
        )
    except (ValueError, ValidationError, RuntimeError, OSError, TypeError, KeyError) as err:
        attempts.append(dict(problem=str(err)))
    return dict(paragraph=None, attempts=attempts)
