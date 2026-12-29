"""Score a slide with the five fitted models for each clinical endpoint."""

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DICTIONARY = "dfcd9eb4fed6f94b601740077ac38aed8d1c115cca6dffab533aef66470be83c"
PROJECTION = "ef76434a4691ddf62021fb9757c3fbeaea14c2cb0929fed984151384abb235ce"


@lru_cache(maxsize=1)
def catalog():
    return json.loads((ROOT / "configs" / "endpoint_models.json").read_text())


def describe(index):
    data = catalog()
    return dict(
        id=data["features"][index],
        name=data["names"][index],
        family="Pathway" if index < 696 else "PCEP" if index < 704 else "SEC",
    )


def profile(endpoint, detailed=False):
    record = catalog()["endpoints"][endpoint]
    summary = {k: v for k, v in record.items() if k not in ("ranks", "models")}
    summary["id"] = endpoint
    summary["ranking"] = [
        dict(**describe(j), retained=n, magnitude=magnitude, direction=direction)
        for j, n, magnitude, direction in record["ranks"][: None if detailed else 1]
    ]
    summary["folds"] = [
        dict(
            fold=m["fold"],
            metric=m["metric"],
            n=m["size"],
            features=len(m["columns"]),
            penalty=m["penalty"],
            image_weight=m["weight"],
            groups=m.get("groups"),
        )
        for m in record["models"]
    ]
    return summary


def read_bundle(directory):
    """Check that the feature tables refer to the same slide."""
    data = catalog()
    directory = Path(directory)

    def read(name):
        return json.loads((directory / name).read_text())

    report = read("report.json")
    programs = read("online_pcep_state.json")
    spatial = read("sec/sec_state.json")
    if not (
        report["sample_id"] == programs["sample_id"] == spatial["source_sample_id"]
        and programs["projector_sha256"] == PROJECTION
        and spatial["dictionary_sha256"] == DICTIONARY
        and spatial["method_sha256"]
        == json.loads((ROOT / "configs/SEC_FROZEN_METHOD.json").read_text())["method_sha256"]
    ):
        raise ValueError("Incompatible slide outputs")
    terms = report["mechanism"]["formal_terms"]
    row = {t["term_id"]: t["score"] for t in terms}
    if len(terms) != 696 or set(row) != set(data["features"][:696]):
        raise ValueError("Incompatible pathway panel")
    row.update(programs["pcep_scores"])
    row.update(zip(data["secOrder"], spatial["values_in_dictionary_order"], strict=True))
    return programs["cancer_type"], row


def prepare(row):
    names = catalog()["features"]
    if set(row) != set(names):
        raise ValueError("Expected the complete 1,034-feature panel")
    x = np.array([row[k] for k in names], dtype=float)
    if x.shape != (1034,) or not np.isfinite(x[:704]).all() or np.isinf(x).any():
        raise ValueError("Invalid feature values")
    x[704:] = np.sign(x[704:]) * np.log1p(np.abs(x[704:]))
    return x


def clinical_vector(keys, fields):
    if set(fields) - set(keys):
        raise ValueError("Unknown clinical input")
    values = []
    for key in keys:
        v = fields.get(key)
        if v is None:
            values.append(np.nan)
            continue
        upper = {
            "age": 125,
            "T": 4,
            "N": 3,
            "stage": 4,
            "grade": 2,
            "tumors": 10000,
            "afp": 1e12,
            "albumin": 150,
        }.get(key, 1)
        if (
            type(v) not in (float, int)
            or not math.isfinite(v)
            or not int(key in ("stage", "tumors")) <= v <= upper
            or (key not in ("afp", "albumin", "age") and int(v) != v)
        ):
            raise ValueError("Invalid clinical input")
        values.append(math.log1p(v) if key == "afp" else v)
    return np.array(values)


def sigmoid(x):
    return np.exp(-np.logaddexp(0.0, -x))


def evaluate(model, x, clinical=None, center=None):
    """Inputs have already undergone the SEC and AFP transforms."""
    cols = model["columns"]
    raw = x[cols]
    med, low, high, mean, scale = np.asarray(model["scaling"])
    u = np.clip(np.where(np.isfinite(raw), raw, med), low, high)
    effects = np.clip((u - mean) / scale, -5.0, 5.0) * model["coefficients"]
    eta = effects.sum()
    adj = model["offset"]
    result = dict(fold=model["fold"], imputed=int(np.isnan(raw).sum()))
    if "clinical" in model:
        weight = model["weight"]
        image = (eta - adj[0]) / adj[1]
        effects *= weight / adj[1]
        result.update(image=float(image), score=None)
        if clinical is not None:
            c = model["clinical"]
            raw = clinical[c["columns"]]
            v = np.where(np.isfinite(raw), raw, c["median"])
            u = np.clip((v - c["mean"]) / c["scale"], -4.0, 4.0) / np.sqrt(len(v))
            z = (u @ c["coefficients"] - c["offset"][0]) / c["offset"][1]
            result.update(score=float(weight * image + (1 - weight) * z))
    else:
        levels = model["centers"]
        eta += adj[levels.index(center)] if center in levels else adj[-1]
        score = sigmoid(eta)
        effects = score - sigmoid(eta - effects)
        result.update(score=float(score))
    return result, effects


def score(endpoint, organ, row, fields=None):
    record = catalog()["endpoints"][endpoint]
    if record["organ"] != organ:
        raise ValueError("Endpoint and tissue must match")
    x = prepare(row)
    fields = fields or {}
    clinical = clinical_vector(record["inputs"], fields)
    complete = bool(clinical.size) and np.isfinite(clinical).all()
    results = []
    for model in record["models"]:
        result, effects = evaluate(model, x, clinical if complete else None)
        if result["imputed"] == len(model["columns"]):
            raise ValueError("Selected inputs unavailable")
        direction = -1 if endpoint == "pCR" else 1
        ranked = sorted(
            zip(model["columns"], effects),
            key=lambda t: -direction * t[1] if endpoint == "pCR" else -abs(t[1]),
        )
        result["drivers"] = [
            dict(**describe(j), delta=float(direction * d))
            for j, d in ranked
            if d != 0 and (direction == 1 or d < 0)
        ][:3]
        results.append(result)
    return dict(folds=results, image_only=bool(clinical.size) and not complete)
