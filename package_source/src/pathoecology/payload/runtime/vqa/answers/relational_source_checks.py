import itertools
import re


def patch_rows(ledger, cited=None):
    found = []
    for key in cited if cited is not None else ledger:
        item = ledger[key]
        if item.get("scope") != "retrieved_case_evidence":
            continue
        record = item["record"]
        if record.get("source_kind") == "region_grounding":
            row = record["value"]
            if all((k in row for k in ["term", "patch_index", "source_x", "source_y"])):
                found.append((key, row))
    return found


def intersection_sources(ledger):
    grouped = {}
    for key, row in patch_rows(ledger):
        grouped.setdefault(str(row["term"]), {})[int(row["patch_index"])] = (key, row)
    result = []
    for left, right in itertools.combinations(grouped, 2):
        common = sorted(set(grouped[left]) & set(grouped[right]))
        points = []
        for index in common:
            (a, b) = (grouped[left][index], grouped[right][index])
            if (a[1]["source_x"], a[1]["source_y"]) != (b[1]["source_x"], b[1]["source_y"]):
                raise ValueError("Conflicting coordinates for a shared patch identity")
            points.append(
                {
                    "patch_index": index,
                    "source_x": a[1]["source_x"],
                    "source_y": a[1]["source_y"],
                    "role": a[1].get("role"),
                    "source_evidence_ids": [a[0], b[0]],
                }
            )
        result.append(
            {
                "left_term": left,
                "right_term": right,
                "shared_returned_patches": points,
                "shared_returned_patch_count": len(points),
                "scope": (
                    "intersection of returned support previews only; not a complete-field overlap "
                    "or measured coactivation"
                ),
            }
        )
    return result


def binding_errors(text, cited, ledger):
    rows = patch_rows(ledger, cited)
    if not rows:
        return []
    errors = []
    ids = []
    for match in re.finditer("\\bpatch(?:es)?\\s+((?:\\d+\\s*(?:,|/|and|&)?\\s*)+)", text, re.I):
        ids.extend((int(x) for x in re.findall("\\d+", match.group(1))))
    known = {int(row["patch_index"]): row for (_, row) in rows}
    for index in ids:
        if index not in known:
            errors.append(
                {
                    "code": "PATCH_NOT_IN_CITED_SPATIAL_RECORDS",
                    "instruction": "Use only a patch identity present in the cited spatial records.",
                }
            )
    if ids and re.search("\\b(?:both|shared|common|overlap|co.locali[sz]\\w*)\\b", text, re.I):
        terms = {str(row["term"]) for (_, row) in rows if str(row["term"]) in text}
        for term in terms:
            actual = {int(row["patch_index"]) for (_, row) in rows if str(row["term"]) == term}
            if not set(ids) <= actual:
                errors.append(
                    {
                        "code": "UNSUPPORTED_SHARED_PATCH_JOIN",
                        "instruction": (
                            "A common-patch claim needs exact same-patch membership for every "
                            "named pathway. Read the computed returned_patch_intersection record; "
                            "do not join coordinates from different rows."
                        ),
                    }
                )
    for match in re.finditer(
        (
            "\\bpatch\\s+(\\d+).{0,75}?(?:coordinates?|"
            "at)\\s*\\(?\\s*([-+\\d.]+)\\s*,\\s*([-+\\d.]+)\\s*\\)?"
        ),
        text,
        re.I,
    ):
        (index, x, y) = (int(match.group(1)), float(match.group(2)), float(match.group(3)))
        if index in known and (
            x != float(known[index]["source_x"]) or y != float(known[index]["source_y"])
        ):
            errors.append(
                {
                    "code": "PATCH_COORDINATE_TUPLE_MISMATCH",
                    "instruction": (
                        "Copy the patch ID and its coordinates from the same cited source row, in "
                        "its source coordinate frame."
                    ),
                }
            )
    return errors
