from __future__ import annotations

import math
import re


_KEY = (
    r"(?:(?:[BCDHJKQR]|META|OT|COHORT|RANK)\d+(?:[._-]\d+)*"
    r"|EDGEC\d+_\d+|LOCALRANKC\d+|SLIDEROLES|THEMEPROFILE)"
)
_KEYS = rf"{_KEY}(?:[ \t]*[,;][ \t]*{_KEY})*"
_CITATION = re.compile(rf"[ \t]*\[[ \t]*(?:background anchors )?{_KEYS}[ \t]*\]")
_KEY_LINE = re.compile(rf"P\d+[ \t:|]+{_KEYS}")
_DESCRIPTOR = re.compile(r"\b(?:SEC\d*::)?(C[123])::(\w+__\w+)\b")
_FAMILY = {"C1": "single-role", "C2": "directional", "C3": "cross-role"}


def _descriptor_label(match):
    family, name = match.groups()
    parts = name.replace("til_rich", "TIL-rich").split("__")
    prefix = [parts.pop(0)] if parts[0].startswith("PCEP") else []
    roles = parts[0].split("_")
    parts[0] = " and ".join(roles)
    if len(roles) == 2:
        parts = [
            p.replace("role_a_", roles[0] + "_").replace("role_b_", roles[1] + "_") for p in parts
        ]
    labels = {
        "positive": "positive contribution",
        "direction_absdiff": "absolute directional difference",
        "direction_mean": "mean across directions",
        "finite_count": "finite interval count",
        "peak_positive_score_rank": "peak rank over positive thresholds",
        "rank_score_area": "area under the rank curve",
    }
    words = [
        labels.get(p, p.replace("gaussian_h", "Gaussian bandwidth ").replace("_", " "))
        for p in parts
    ]
    return ", ".join(prefix + [_FAMILY[family]] + words)


def _spatial_labels(text):
    text = _DESCRIPTOR.sub(_descriptor_label, text)
    text = re.sub(r"\btil_rich\b", "TIL-rich", text)
    text = re.sub(r"\bfinite_count\b", "finite interval count", text)
    if re.search(r"\b(?:PCEP\d*|SEC\d*|cokernel|persistence|H1 loops?)\b", text):
        text = re.sub(
            r"\bfamilies C1, C2,? and C3\b",
            "single-role, directional and cross-role families",
            text,
        )
        text = re.sub(
            r"\bC[123](?:-family)? (?=directional |cross-role |stroma-|H1 loop )", "", text
        )
        text = re.sub(r"\bC[123](?= (?:family|features)\b)", lambda m: _FAMILY[m.group()], text)
        text = re.sub(
            r"\bC[123](?= provides\b)", lambda m: "the " + _FAMILY[m.group()] + " family", text
        )
    return text


def answer_prose(text):
    """Keep paragraph references in the evidence ledger, separate from the text."""
    lines = []
    for line in text.splitlines():
        label = line.strip().strip("*# ").rstrip(":")
        if label.casefold() == "evidence keys by paragraph" or _KEY_LINE.fullmatch(label):
            continue
        lines.append(_CITATION.sub("", line).rstrip())
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return _spatial_labels(text)


def paragraph_text(paragraphs):
    return answer_prose("\n\n".join(p["text"] for p in paragraphs))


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
