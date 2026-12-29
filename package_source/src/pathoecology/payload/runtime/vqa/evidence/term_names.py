import csv
import re
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def term_names():
    path = Path(__file__).resolve().parents[2] / "configs/datasets/panel_pancancer_with_names.tsv"
    with path.open(newline="") as stream:
        rows = csv.DictReader(stream, delimiter="\t")
        return {r["term_id"]: r["term_name"] for r in rows}


def term_name(value):
    return term_names().get(str(value), str(value))


def display_term_names(text):
    return re.sub("GO:\\d{7}", lambda m: term_name(m.group()), str(text))
