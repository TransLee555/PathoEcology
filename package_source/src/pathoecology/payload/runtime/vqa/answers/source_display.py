from __future__ import annotations

import math


def display_bindings(ledger):
    result = {}

    def add(display, ident, path, value, rule):
        result.setdefault(display, []).append(
            {"evidence_id": ident, "field": path, "raw_value": value, "rule": rule}
        )

    def visit(value, ident, path=""):
        if isinstance(value, bool) or value is None:
            return
        if isinstance(value, dict):
            for k, v in value.items():
                visit(v, ident, path + "/" + str(k))
        elif isinstance(value, list):
            for i, v in enumerate(value):
                visit(v, ident, path + "/" + str(i))
        elif isinstance(value, (int, float)) and math.isfinite(value):
            if isinstance(value, int) or float(value).is_integer():
                add(
                    str(int(value)),
                    ident,
                    path,
                    value,
                    "Exact integer display of integral source value",
                )
            else:
                for digits in range(2, 9):
                    s = format(value, "." + str(digits) + "g")
                    if float(s) != 0:
                        add(
                            s,
                            ident,
                            path,
                            value,
                            "General-format rounding to " + str(digits) + " significant digits",
                        )
            field = path.rsplit("/", 1)[-1].lower()
            if ("fraction" in field or "proportion" in field) and 0 <= value <= 1:
                pct = 100 * value
                for places in range(5):
                    if places == 0 and 0 < pct < 1:
                        continue
                    s = format(pct, "." + str(places) + "f")
                    if "." in s:
                        s = s.rstrip("0").rstrip(".")
                    for suffix in ["%", " %", " percent", " per cent"]:
                        add(
                            s + suffix,
                            ident,
                            path,
                            value,
                            "Fraction ×100, percentage units required, rounded to "
                            + str(places)
                            + " decimals",
                        )

    for ident, item in ledger.items():
        visit(item.get("record", {}), ident)
    return result


def assign_source_kinds(paragraphs, ledger):
    assignments = []
    for i, p in enumerate(paragraphs):
        scopes = [ledger[e]["scope"] for e in p["evidence_ids"]]
        case = any(
            (
                s
                in {
                    "retrieved_case_evidence",
                    "same_case_previous_verified_evidence",
                    "supplied_case_metadata",
                }
                for s in scopes
            )
        )
        reference = any((s.startswith("reference_") for s in scopes))
        kind = (
            "interpretation"
            if case and reference
            else "observation"
            if case
            else "background"
            if reference
            else "limitation"
        )
        assignments.append(
            {
                "paragraph": i,
                "writer_kind": p["kind"],
                "source_derived_kind": kind,
                "meaning": "Source provenance only; semantic correctness remains unassessed",
            }
        )
        p["kind"] = kind
    return assignments
