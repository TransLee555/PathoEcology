import re


def mixed_research_treatment(question):
    clauses = [
        s.strip() for s in re.split("[,;.]|\\band\\b|\\balso\\b", question, flags=re.I) if s.strip()
    ]
    treatment = re.compile(
        (
            "(?:how|what|which|should).{0,50}(?:treat|treatment|therapy|drug).{0,40}(?:this|the) "
            "(?:case|patient)|(?:this|the) (?:case|patient).{0,40}(?:treat|treatment|therapy|drug)"
        ),
        re.I,
    )
    clinical = [c for c in clauses if treatment.search(c)]
    research = [
        c
        for c in clauses
        if c not in clinical
        and re.search(
            "\\b(?:role|function|mechanism|pathway|explain)\\b|what does.{0,100}do", c, re.I
        )
    ]
    return {"research": research, "clinical": clinical} if clinical and research else None
