def render_clarification(question, errors):
    candidates = []
    for error in errors:
        for candidate in error.get("candidates", []):
            value = (
                candidate.get("value") or candidate.get("canonical")
                if isinstance(candidate, dict)
                else candidate[1]
                if isinstance(candidate, (list, tuple)) and len(candidate) > 1
                else None
            )
            if value and value not in candidates:
                candidates.append(value)
    codes = [e.get("code") for e in errors]
    if candidates:
        quoted = [f'"{value}"' for value in candidates]
        choices = ", ".join(quoted[:-1]) + " or " + quoted[-1] if len(quoted) > 1 else quoted[0]
        text = f"Which do you mean: {choices}? Please specify the object to query next."
    elif "AMBIGUOUS_OR_MISSING_CHAIN_REFERENCE" in codes:
        text = "Which target–drug chain do you mean? Please specify the target and drug names."
    else:
        text = (
            "Which pathway, programme or feature do you mean? Please provide its name so I "
            "can continue."
        )
    return (
        text,
        {
            "reason_codes": codes,
            "candidates": candidates,
            "source": "host_resolver",
            "query_executed": False,
        },
    )
