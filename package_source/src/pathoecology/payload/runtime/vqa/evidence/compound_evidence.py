import hashlib
import json
import math
import re
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator, ValidationError


def ask_json(generator, instruction, data, schema, tokens):
    messages = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
    ]
    value = json.loads(generator(messages, json_schema=schema, max_new_tokens=tokens))
    Draft202012Validator(schema).validate(value)
    return value


def object_schema(**props):
    return {
        "type": "object",
        "properties": props,
        "required": list(props),
        "additionalProperties": False,
    }


def array(items, low, high):
    return {"type": "array", "items": items, "minItems": low, "maxItems": high}


def understand(packet, generator):
    domains = ["functional", "location", "cohort", "interpretation", "case_measurement", "other"]
    schema = object_schema(
        mode={"enum": ["functional_inquiry", "general_atlas"]},
        answer_subject={"enum": ["specimen", "individual_pathways"]},
        selection_goal={"enum": ["representative_examples", "weigh_case_evidence"]},
        needs=array(
            object_schema(need={"type": "string", "minLength": 1}, domain={"enum": domains}), 1, 12
        ),
        themes=array({"type": "string", "minLength": 1}, 0, 3),
    )
    reading = ask_json(
        generator,
        (
            "Read the user question before planning. In needs, list every requested deliverable "
            "in the question language, with its domain. Group parallel requests across themes, "
            "preserving every distinct requirement, including the final clause. Use "
            "case_measurement for actual results of an independent assay on this patient (e.g. "
            "immunohistochemistry). Use interpretation for distinguishing model predictions from "
            "observations. Keep prospective experiments separate. Identify the subject of the "
            "answer independently from how evidence will be selected. A request to interpret the "
            "specimen or to locate the tissue supporting an interpretation has subject specimen. "
            "Use individual_pathways when the user names a pathway or asks to list or compare "
            "individual pathway results. Use representative_examples to select examples and "
            "weigh_case_evidence to weigh support or contrast scores. The themes array contains "
            "ONLY biological processes mentioned by the user, in their own words. Sites, tissue "
            "location, candidate evidence, cohort comparison, and observation versus hypothesis "
            'belong in needs, never in themes. Examples: for "what supports hypoxia, where, and '
            'what is inferred?" use themes ["hypoxia"] and needs functional, location, '
            'interpretation. For "compare proliferation and immune activity with the cohort and '
            'locate each" use themes ["proliferation","immune activity"] and needs functional, '
            "cohort, location. Do not infer more specific cell types or mechanisms than the "
            "question states. Combine synonyms into one theme. Functional_inquiry covers open "
            "biological themes, their evidence, contributing tissues, cohort bands and "
            "interpretation. Use general_atlas when the request also requires different tools, "
            "e.g. drugs, evidence links, topology, explicit named report entries or exports. Do "
            "not treat the supplied cancer context as a task."
        ),
        {
            "question": packet.get("question") or packet["text"],
            "history": packet.get("prior_question"),
        },
        schema,
        700,
    )
    theme_names = {s.casefold() for s in reading["themes"]}
    named = {n.casefold() for n in packet.get("_pathway_profile", {})}
    user_text = (packet.get("question") or packet["text"]).casefold()
    explicit_pathways = (
        bool(theme_names) and theme_names <= named and all((n in user_text for n in theme_names))
    )
    if explicit_pathways:
        reading["answer_subject"] = "individual_pathways"
    for need in reading["needs"]:
        wording = need["need"]
        if (
            explicit_pathways
            and need["domain"] == "case_measurement"
            and re.search("whole.slide score", wording, re.I)
            and (not re.search("assay|measur|RNA|transcript", wording, re.I))
        ):
            need["domain"] = "functional"
        if (
            need["domain"] == "functional"
            and re.search("immunohistochem|\\bIHC\\b|immunostain", wording, re.I)
            and re.search("measur|result|showed|finding", wording, re.I)
        ):
            need["domain"] = "case_measurement"
    return reading


@lru_cache(maxsize=1)
def reference_table():
    return json.loads(Path(__file__).with_name("functional_reference.json").read_text())


def pathway_profile(report):
    profile = {}
    for r in (report.get("mechanism") or {}).get("formal_terms", []):
        try:
            score = float(r["score"])
        except (KeyError, TypeError, ValueError):
            continue
        if r.get("term_id") and math.isfinite(score):
            profile[r.get("term_name") or r["term_id"]] = {"id": r["term_id"], "score": score}
    return profile


def reference_context(report):
    prov = report.get("source_provenance") or {}
    source = prov.get("pathway_field")
    if not source:
        return None
    root = Path(source).parent
    try:
        done = json.loads((root / "DONE.json").read_text())
        lock = json.loads((root.parent / "LOCK.json").read_text())
    except (OSError, ValueError):
        return None
    table = reference_table()
    organ = str(report.get("cancer_type", "")).casefold()
    patient = str(report.get("patient_id") or done.get("patient_id") or "")
    if (
        not patient
        or done.get("patient_id") != patient
        or done.get("sample_id") != report.get("sample_id")
        or (lock.get("patch_limit") != 0)
        or (lock.get("background_threshold") != 0.5)
        or (lock.get("checkpoint_sha256") != table["checkpoint"])
        or (done.get("checkpoint_sha256") != table["checkpoint"])
        or (organ not in table["sites"])
        or (
            done.get("cancer_type_id")
            != next(
                (
                    v
                    for (k, v) in lock.get("checkpoint_cancer_vocabulary", {}).items()
                    if k.casefold() == organ
                ),
                None,
            )
        )
    ):
        return None
    fold = 1 - hashlib.sha256(patient.upper().encode()).digest()[0] % 2
    group = table["sites"][organ][fold]
    return dict(
        organ=organ,
        n=group["n"],
        fold=fold,
        quantiles=table["quantiles"],
        cutoffs=dict(zip(table["terms"], group["values"])),
        checkpoint=table["checkpoint"],
    )


def select_plans(packet, understanding, generator):
    names = set(packet["_pathway_profile"])
    if not names:
        return None
    groups = []
    for theme in understanding["themes"] or [packet["text"]]:
        schema = object_schema(
            phrases=array({"type": "string", "minLength": 2}, 0, 10),
            representatives=array({"enum": sorted(names, key=str.casefold)}, 0, 6),
            tissue_filter_quote={"type": "string"},
        )
        matches = ask_json(
            generator,
            (
                "Build a candidate pool for the supplied biological theme only, without case "
                "scores. Give several distinctive English word/phrase synonyms or mechanistic "
                "subthemes found in pathway names, plus a diverse set of representative exact "
                "registered names. Include both response and regulatory processes when relevant. "
                "Avoid generic terms such as signaling, cell, regulation, or activity on their "
                "own. For unsupported biology return empty lists. Only if the user explicitly "
                "restricts this theme to a named tissue compartment, copy the exact phrase "
                "containing the restriction from the question into tissue_filter_quote. For a "
                "question asking WHERE a signal is found, leave this empty. An immune hypothesis "
                "does not by itself restrict the search to immune tissue. Do not substitute a "
                "merely related biological theme."
            ),
            {
                "theme": theme,
                "question": packet["text"],
                "registered_pathways": sorted(names, key=str.casefold),
            },
            schema,
            410,
        )
        phrases = []
        for text in dict.fromkeys([theme, *matches["phrases"]]):
            words = re.findall("[a-z0-9]+", text.lower())
            if not words or (
                len(words) == 1
                and words[0]
                in {
                    "cell",
                    "cells",
                    "response",
                    "regulation",
                    "activity",
                    "signaling",
                    "pathway",
                    "positive",
                    "negative",
                    "protein",
                    "tissue",
                    "process",
                    "processing",
                }
            ):
                continue
            phrases.append(re.compile("\\b" + "[\\W_]+".join(map(re.escape, words)) + "\\b"))
        explicit = list(dict.fromkeys(matches["representatives"]))
        pool = sorted(
            set(explicit)
            | {n for n in names if any((p.search(n.lower().replace("_", " ")) for p in phrases))}
        )
        if pool:
            verify = object_schema(relevant=array({"enum": pool}, 0, min(30, len(pool))))
            checked = ask_json(
                generator,
                (
                    "Independently curate the candidate list before seeing case scores. Return "
                    "only pathways whose NAMES provide direct evidence about the named theme. "
                    "Exclude ambiguous process terms and matches in unrelated cell types. Include "
                    "recognized constituent stages, direct positive and negative regulation, "
                    "functional response and characteristic markers when applicable. Use the full "
                    "question for context. When it compares two distinct themes, avoid using a "
                    "lineage-specific process as the representative of the other theme if a "
                    "direct general process exists. Retain the relevant range, without "
                    "privileging identical pathways with slightly different names. Do not infer "
                    "case activity."
                ),
                {"theme": theme, "question": packet["text"], "candidates": pool},
                verify,
                1300,
            )
            pool = sorted(set(checked["relevant"]))
        phrase = matches["tissue_filter_quote"].strip()
        if phrase and phrase.casefold() not in packet["text"].casefold():
            raise ValueError("Tissue restriction does not quote the user question")
        if phrase and (
            not re.search(
                "tissue|region|compartment|within|only|in (?:the )?(?:tumou?r|stroma)", phrase, re.I
            )
        ):
            phrase = ""
        groups.append(
            dict(
                theme=theme,
                representatives=[n for n in explicit if n in pool],
                pool=pool,
                tissue_filter_quote=phrase,
            )
        )
    profile = packet["_pathway_profile"]
    ref = packet.get("_functional_reference")

    def strength(name):
        row = profile[name]
        cut = ref["cutoffs"].get(row["id"]) if ref else None
        if cut:
            import numpy as np

            return (float(np.interp(row["score"], cut, ref["quantiles"])), row["score"])
        return (row["score"], row["score"])

    candidates = []
    for method in ["semantic_examples", "case_contrasts"]:
        selections = []
        for group in groups:
            ordered = sorted(group["pool"], key=lambda n: (strength(n), n))
            if not ordered:
                selections.append([])
                continue
            if method == "semantic_examples":
                chosen = (group["representatives"] or group["pool"])[:2]
            else:
                chosen = list(dict.fromkeys([ordered[-1], ordered[0]]))
            selections.append(chosen)
        covered = sum((bool(x) for x in selections))
        span = sum(
            (
                strength(max(x, key=strength))[0] - strength(min(x, key=strength))[0]
                for x in selections
                if x
            )
        )
        representative_count = sum(
            (
                len(set(chosen).intersection(group["representatives"]))
                for (chosen, group) in zip(selections, groups)
            )
        )
        candidates.append(
            dict(
                method=method,
                by_theme=selections,
                themes_covered=covered,
                spread=span,
                representative_count=representative_count,
            )
        )
    priorities = (
        ("spread", "representative_count")
        if understanding["selection_goal"] == "weigh_case_evidence"
        else ("representative_count", "spread")
    )
    best = max(candidates, key=lambda c: (c["themes_covered"], c[priorities[0]], c[priorities[1]]))
    selected = list(dict.fromkeys((name for group in best["by_theme"] for name in group)))
    role_clauses = {}
    for name in selected:
        relevant = [
            g["tissue_filter_quote"]
            for (g, chosen) in zip(groups, best["by_theme"])
            if name in chosen
        ]
        role_clauses[name] = " ".join(relevant) if all(relevant) else ""
    return dict(
        groups=groups,
        proposals=candidates,
        chosen=best["method"],
        selection_goal=understanding["selection_goal"],
        selected=selected,
        role_clauses=role_clauses,
        comparison_basis="same-pathway training reference bands"
        if ref
        else "within-slide inferred scores",
        missing_themes=[g["theme"] for (g, ss) in zip(groups, best["by_theme"]) if not ss],
    )


def site_visibility(site):
    import numpy as np

    try:
        from openslide import OpenSlide, OpenSlideError
        from openslide.deepzoom import DeepZoomGenerator
    except ImportError:
        return "unverified"
    try:
        field = Path(site["source"])
        meta = json.loads((field.parent / "DONE.json").read_text())
        if (
            field.name != "pathway_field.npz"
            or Path(meta["raw_wsi_path"]).stem != meta["sample_id"]
        ):
            return "unverified"
        with np.load(field, allow_pickle=False) as data:
            if data["sample_id"].item() != meta["sample_id"]:
                return "unverified"
        idx = int(site["patch_index"])
        row = int(site["source_x"])
        col = int(site["source_y"])
        with np.load(meta["feature_path"], allow_pickle=False) as feat:
            if int(feat["rows"][idx]) != row or int(feat["cols"][idx]) != col:
                return "unverified"
        with OpenSlide(meta["raw_wsi_path"]) as slide:
            if float(slide.properties.get("openslide.objective-power", 0)) != 40 or any(
                (int(slide.properties.get("openslide.bounds-" + key, 0)) for key in ("x", "y"))
            ):
                return "unverified"
            dz = DeepZoomGenerator(slide, tile_size=480, overlap=16, limit_bounds=True)
            (xy, level, size) = dz.get_tile_coordinates(dz.level_count - 2, (col, row))
            if (
                level != 0
                or size != (1024, 1024)
                or tuple(np.array(xy) + 512) != ((col + 0.5) * 960, (row + 0.5) * 960)
            ):
                return "unverified"
            rgb = np.asarray(slide.read_region(xy, level, size).convert("RGB").resize((256, 256)))
        span = np.percentile(rgb, 99, axis=(0, 1)) - np.percentile(rgb, 1, axis=(0, 1))
        return "low_color_variation" if float(max(span)) < 35 else "candidate"
    except (KeyError, ValueError, OSError, OpenSlideError, IndexError, TypeError):
        return "unverified"


def audit_delivered_answer(question, result, generator):
    needs = (result.get("question_understanding") or {}).get("needs", [])
    if len(needs) < 2 or not result.get("claims"):
        return
    from workbench.services.answer_presentation import public_answer

    answer = public_answer(question, result)
    generation = result.get("answer_generation") or {}
    if generation.get("method") == "compared_functional_plans":
        checks = generation["obligation_checks"]
        missing = [x["need"] for x in checks if not x["covered"]]
        try:
            inspection = ask_json(
                generator,
                (
                    "Check for omitted clauses of the original question beyond the completed "
                    "evidence checks. Review the visible answer. For any explicitly requested "
                    "deliverable that is omitted or for which the answer lacks the requested kind "
                    "of evidence, return a short verbatim excerpt of the QUESTION that asks for "
                    "it. An honestly mixed/low finding still answers a request for support. "
                    "Candidate grid locations with inferred roles answer a localization question. "
                    "Do not require an assay unless requested. If all explicit requests are "
                    "addressed return an empty list."
                ),
                {"question": question, "answer": answer, "verified_deliverables": checks},
                object_schema(unanswered=array({"type": "string", "minLength": 1}, 0, 8)),
                280,
            )
            spans = [q for q in inspection["unanswered"] if q in question]
            missing.extend((q for q in spans if q not in missing))
            verified = len(spans) == len(inspection["unanswered"])
        except (ValueError, ValidationError, RuntimeError, TypeError, KeyError, OSError):
            verified = False
        if not verified:
            missing.append("verification of full-question coverage")
        result["final_question_coverage"] = dict(
            complete=not missing,
            needs=needs,
            checks=checks,
            independent_review_verified=verified,
            uncovered=missing,
            method=(
                "source-bound sections checked against obligations and a separate reread of the "
                "original question"
            ),
        )
        if missing:
            record_gap(question, result, missing)
        return
    keys = [str(i + 1) for i in range(len(needs))]
    entry = object_schema(
        verdict={"enum": ["addressed", "evidence_gap", "omitted"]}, excerpt={"type": "string"}
    )
    schema = object_schema(**{k: entry for k in keys})
    try:
        verdicts = ask_json(
            generator,
            (
                "Independently audit the final answer. For each requested need identify an EXACT "
                "short, contiguous excerpt of the answer that addresses it. A role label alone "
                "does not locate tissue. An explicit evidence gap is evidence_gap; an omitted "
                "answer is omitted. Do not invent additional tasks or require a positive finding. "
                "An explicit distinction between inferred activity and what needs independent "
                "verification addresses a request to distinguish evidence from hypothesis. Return "
                "verdicts only, in the given key order."
            ),
            {
                "question": question,
                "needs": dict(zip(keys, [n["need"] for n in needs])),
                "visible_answer": answer,
            },
            schema,
            650,
        )
        for k, v in verdicts.items():
            if v["verdict"] == "addressed" and (
                not v["excerpt"].strip() or v["excerpt"] not in answer
            ):
                v.update(verdict="omitted", reason="unmatched answer excerpt")
    except Exception as e:
        verdicts = {
            k: dict(verdict="unverified", excerpt="", reason=type(e).__name__) for k in keys
        }
    generation = result.get("answer_generation") or {}
    evidence_checks = generation.get("obligation_checks", [])
    for k, n in zip(keys, needs):
        if n["domain"] == "case_measurement":
            verdicts[k]["verdict"] = "evidence_gap"
        if any((x["need"] == n["need"] and (not x["covered"]) for x in evidence_checks)):
            verdicts[k]["verdict"] = "evidence_gap"
    missing = [n["need"] for (k, n) in zip(keys, needs) if verdicts[k]["verdict"] != "addressed"]
    missing = list(
        dict.fromkeys(
            missing
            + [x["need"] for x in evidence_checks if not x["covered"]]
            + result.get("unserved_user_needs", [])
        )
    )
    result["final_question_coverage"] = dict(
        complete=not missing,
        needs=needs,
        verdicts=verdicts,
        method="independent read of visible answer with literal excerpts and source coverage veto",
    )
    if missing:
        record_gap(question, result, missing)


def reconcile_execution_coverage(question, result):
    failed = [
        item["contract"]["operation"]
        for item in result.get("query_results") or []
        if (item.get("coverage") or {}).get("status") == "execution_failed"
    ]
    if not failed:
        return
    labels = {
        "tissue": "tissue composition",
        "report": "slide summary",
        "spatial": "tissue locations",
        "spatial_sets": "comparison of tissue regions",
        "links": "molecular relationships",
        "target_ranking": "target ranking",
        "treatment_context": "clinical context",
        "validation": "independent validation",
    }
    gaps = [labels.get(op, "requested evidence") for op in failed]
    missing = list(dict.fromkeys((result.get("unserved_user_needs") or []) + gaps))
    review = result.setdefault("final_question_coverage", {})
    review.update(complete=False, failed_operations=list(dict.fromkeys(failed)), uncovered=missing)
    record_gap(question, result, missing)


def record_gap(question, result, missing):
    result["unserved_user_needs"] = missing
    if result["answerability"] in {
        "answerable",
        "answer_generated_pending_quality_review",
        "explanation_pending_review",
    }:
        result["answerability"] = "partially_answerable"
    if result.get("coverage_notice"):
        result["answer"] = result["answer"].removesuffix("\n\n" + result["coverage_notice"])
    if missing == ["tissue composition"]:
        result["coverage_notice"] = "Tissue composition could not be retrieved for this slide."
    else:
        result["coverage_notice"] = (
            "The available evidence did not fully address " + " / ".join(missing).rstrip(".") + "."
        )
    result["answer"] += "\n\n" + result["coverage_notice"]
