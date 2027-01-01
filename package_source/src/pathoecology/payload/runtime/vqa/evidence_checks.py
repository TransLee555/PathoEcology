"""Consistency checks on displayed measurements and linked follow-up answers."""

import re
from decimal import Decimal, InvalidOperation

ROLE = r"(?:lymphocyte[- ]rich(?: tissue)?|tumou?r|strom(?:a|al tissue)|unassigned)"
VALUE = r"[+−-]?(?:\d+(?:\.\d+)?|\.\d+)(?:e[+-]?\d+)?"
CONTACT = re.compile(
    rf"(?P<center>{ROLE}) patches (?:more often )?(?:border|touch|contact) "
    rf"(?P<first>{ROLE}) \((\d+) of (\d+), ([.\d]+)%\)"
    rf"(?: than (?P<second>{ROLE}) \((\d+) of (\d+), ([.\d]+)%\))?",
    re.I,
)
PAIR = re.compile(
    rf"\b(lower|higher|smaller|larger|greater) (?:median |mean )?(?:score |value )?"
    rf"(?:in|for) (?:the )?({ROLE}) \(({VALUE})\) than (?:in |for )?(?:the )?({ROLE}) \(({VALUE})\)"
    rf"(?: (?:or|and) ({ROLE}) \(({VALUE})\))?",
    re.I,
)
DIRECT = re.compile(
    (
        rf"(?<![\w.])({VALUE})(%?)\s*(?:is |was )?(higher than|lower than|greater than|less "
        rf"than|>|<)\s*({VALUE})(%?)(?!\w)"
    ),
    re.I,
)
FRACTION = re.compile(
    r"(?<![\w.])(\d+) (?:out of|of|/) (\d+)(?: (?:\w+[- ]?){1,4})? *\(?(\d+(?:\.\d+)?)%\)?", re.I
)
ASSAY = re.compile(
    (
        r"\b(?:rna|transcriptom\w*|proteomic\w*|protein assay|in situ "
        r"hybridization|immuno\w+|phosphorylation assay|functional assay|activation.state "
        r"assay|molecular assay|spatial assay|perturbation|chromatin "
        r"immunoprecipitation|chip.seq|rt.qpcr|ish|ihc)\b"
    ),
    re.I,
)
COMPARE = re.compile(
    (
        r"\b(?:compar\w*|contrast\w*|match\w*|lower.scoring|lower.signal|control\w*|reference|"
        r"versus|against|relative to|differ\w*|similar\w*)\b"
    ),
    re.I,
)


def role(label):
    if label == "til_rich":
        return "lymphocyte-rich tissue"
    label = label.lower().replace("tumour", "tumor")
    if label.startswith("lymphocyte"):
        return "lymphocyte-rich tissue"
    return "stroma" if label.startswith("strom") else label


def agrees(display, expected):
    # Compare at the actual display precision, preserving sign and scientific notation.
    try:
        a, b = Decimal(display.replace("−", "-")), Decimal(str(expected))
        if not a.is_finite() or not b.is_finite() or abs(a.as_tuple().exponent) > 100:
            return False
        return a * b >= 0 and abs(a - b) <= Decimal("0.5").scaleb(a.as_tuple().exponent)
    except (InvalidOperation, ValueError):
        return False


def ratio_ok(count, total, display):
    return total > 0 and 0 <= count <= total and agrees(display, Decimal(100 * count) / total)


def numeric_issues(text, facts=None):
    facts = facts or {}
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text).replace("−", "-")
    issues = set()
    for a, b, pct in FRACTION.findall(text):
        if not ratio_ok(int(a), int(b), pct):
            issues.add("FRACTION_MISMATCH")
    for a, u, op, b, v in DIRECT.findall(text):
        if u == v and not (
            float(a) > float(b)
            if op.lower() in ("higher than", "greater than", ">")
            else float(a) < float(b)
        ):
            issues.add("COMPARISON_REVERSED")
    for op, _, a, _, b, _, c in PAIR.findall(text):
        for value in (b, c):
            if value and not (
                float(a) < float(value)
                if op.lower() in ("lower", "smaller")
                else float(a) > float(value)
            ):
                issues.add("COMPARISON_REVERSED")
    contacts = {
        (role(x["center"]), role(x["neighbor"])): (x["touching"], x["base"])
        for x in facts.get("contacts", [])
    }
    counts = {role(k): v for k, v in facts.get("counts", {}).items()}
    for num, base, label, other in re.findall(
        rf"\b(\d+) of (\d+) ({ROLE}) patches (?:border|touch|contact)(?:ing|ed|s)? ({ROLE})\b",
        text,
        re.I,
    ):
        key = role(label), role(other)
        pair = int(num), int(base)
        if counts.get(key[0], pair[1]) != pair[1] or (contacts and contacts.get(key) != pair):
            issues.add("CONTACT_DENOMINATOR_OR_COUNT")
    for hit in CONTACT.finditer(text):
        center = role(hit[1])
        for pos in (2, 6):
            if not hit[pos]:
                continue
            n, b = int(hit[pos + 1]), int(hit[pos + 2])
            key = center, role(hit[pos])
            if (
                not ratio_ok(n, b, hit[pos + 3])
                or counts.get(center, b) != b
                or (contacts and contacts.get(key) != (n, b))
            ):
                issues.add("CONTACT_DENOMINATOR_OR_COUNT")
        if hit[6] and (int(hit[4]) != int(hit[8]) or int(hit[3]) <= int(hit[7])):
            issues.add("CONTACT_ORDER_OR_BASE")
    med = {role(k): float(v) for k, v in facts.get("median", {}).items() if v is not None}
    if med:
        headed = re.compile(
            (
                r"\bmedian(?: score)? (?:was|is) (?:also )?(highest|lowest|largest) "
                rf"(?:for|in) ({ROLE})\b"
            ),
            re.I,
        )
        named = re.compile(
            (
                rf"\b({ROLE}) (?:has|had|shows) (?:also )?the (highest|lowest|largest) (?:tissue "
                r"|compartment )?median\b"
            ),
            re.I,
        )
        valued = re.compile(
            (
                r"\b(highest|lowest|largest) (?:tissue |compartment )?median(?: score)? "
                rf"(?:was|is) ({VALUE}) (?:in|for) ({ROLE})\b"
            ),
            re.I,
        )
        for op, name in headed.findall(text) + [(op, k) for k, op in named.findall(text)]:
            best = min(med.values()) if op.lower() == "lowest" else max(med.values())
            if med.get(role(name)) != best:
                issues.add("MEDIAN_ROLE_MISMATCH")
        for op, value, name in valued.findall(text):
            best = min(med.values()) if op.lower() == "lowest" else max(med.values())
            if med.get(role(name)) != best or not agrees(value, best):
                issues.add("MEDIAN_ROLE_MISMATCH")
        for op, name, num in re.findall(
            (
                rf"\b(highest|lowest) (?:compartment )?median (?:is |was )?(?:in )?({ROLE})(?: "
                rf"at| of| is|:)?? *\(?({VALUE})?"
            ),
            text,
            re.I,
        ):
            target = max(med.values()) if op.lower() == "highest" else min(med.values())
            if med.get(role(name)) != target or (num and not agrees(num, target)):
                issues.add("MEDIAN_ROLE_MISMATCH")
    return sorted(issues)


def repeated_sentences(answer, prior):
    def sentences(s):
        return {
            " ".join(x.lower().split())
            for x in re.split(r"(?<=[.!?])\s+", re.sub(r"\s*\[[A-Z][\w, ]*\]", "", s))
            if len(x.split()) >= 10
        }

    return sentences(answer) & sentences(prior)


def followup_issues(text, previous="", validation=False):
    errors = []
    if previous and repeated_sentences(text, previous):
        errors.append("PRIOR_ANSWER_REPEATED")
    if validation:
        if not ASSAY.search(text):
            errors.append("SPECIFY_INDEPENDENT_MEASUREMENT")
        if not COMPARE.search(text):
            errors.append("SPECIFY_COMPARISON")
    return errors


def focus(messages, validation=False, followup=False):
    messages[0]["content"] += (
        " Compare numbers within the same metric and tissue. For each adjacency fraction, "
        "keep the denominator of the central tissue. Do not rank ties or different denominators as one group."
    )
    if followup:
        messages[0]["content"] += (
            " Resolve the subject from the prior turn. Give only the new observation or proposed test. "
            "Do not repeat the earlier mechanism, slide summary or drug list."
        )
    if validation:
        messages[0]["content"] += (
            " Start with the specific independent measurement that tests the stated hypothesis. "
            "Explain the tissue-matched comparison and what result would weaken it. "
            "Use the supplied measurement definitions. Distinguish abundance from activity. "
            "When a suitable test is unavailable, identify the missing premise."
        )
    return messages


def cited_values(ledger, ids):
    """Check measurements against this paragraph’s citations."""
    records = [
        ledger[i]["record"].get("value")
        for i in ids
        if i in ledger and ledger[i]["scope"] == "retrieved_case_evidence"
    ]
    measurements = {}
    for item in records:
        if not isinstance(item, dict):
            continue
        if "tissue_roles" in item and "retained_patch_count" in item:
            measurements["counts"] = {
                role(x["role"]): x["patch_count"] for x in item["tissue_roles"]
            }
            measurements["total"] = item["retained_patch_count"]
            measurements["contacts"] = item.get("contacts", [])
        if isinstance(item.get("median"), dict) and all(
            isinstance(x, (float, int)) for x in item["median"].values()
        ):
            measurements["median"] = item["median"]
    return measurements


def tissue_coverage(question, paragraphs, ledger, source_id):
    text = " ".join(p["text"] for p in paragraphs if source_id in p["evidence_ids"])
    if not text.strip():
        return {"covered": False, "reason": "MISSING_TISSUE_EVIDENCE"}
    if not re.search(
        r"\btissue (?:composition|breakdown|proportions?)\b|\bcomposition of (?:the )?tissue\b",
        question,
        re.I,
    ):
        return {"covered": True}
    facts = cited_values(ledger, [source_id])
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    text = re.sub(r"\btil[-_]rich\b", "lymphocyte-rich", text, flags=re.I)
    missing = {k for k, v in facts["counts"].items() if v}
    for clause in re.split(
        r",(?![^()]*\))|[;\n]|\.\s+|\b(?:and|whereas|while)\b", text, flags=re.I
    ):
        labels = {role(m.group()) for m in re.finditer(rf"\b(?:{ROLE}|stromal)\b", clause, re.I)}
        numbers = re.findall(r"\b(\d+(?:\.\d+)?)\s*(%|percent\b)?", clause, re.I)
        for label in labels & missing:
            count = facts["counts"][label]
            if any(
                ratio_ok(count, facts["total"], value) if percent else Decimal(value) == count
                for value, percent in numbers
            ):
                missing.remove(label)
    if missing:
        return {
            "covered": False,
            "reason": "MISSING_TISSUE_ROLE_OR_QUANTITY",
            "roles": sorted(missing),
        }
    return {"covered": True}


def guidance_errors(paragraphs, ledger, previous, validation):
    errors = []
    for i, p in enumerate(paragraphs):
        facts = cited_values(ledger, p["evidence_ids"])
        for code in numeric_issues(p["text"], facts):
            errors.append(dict(code=code, paragraph=i))
    text = "\n".join(p["text"] for p in paragraphs)
    for code in followup_issues(text, previous, validation):
        errors.append(dict(code=code))
    return errors
