"""Check the order and coverage of the predictor's 728 pathways."""

from hashlib import sha256

ORDER_SHA256 = "d365079a1772947b2f043e632508884bf067586bd2179b2cf9de5157ad3d9789"


def require_predictor_order(terms):
    keys = list(terms)
    if (
        len(keys) != 728
        or len(set(keys)) != 728
        or sha256(("\n".join(keys) + "\n").encode("utf-8")).hexdigest() != ORDER_SHA256
    ):
        raise ValueError(
            (
                "Pathway identifiers or order differ from the frozen predictor. Re-export from "
                "the matching checkpoint."
            )
        )
    return ORDER_SHA256


UNSUPPORTED = {
    "st": [
        39,
        64,
        108,
        140,
        151,
        196,
        313,
        349,
        369,
        378,
        396,
        418,
        423,
        426,
        430,
        471,
        532,
        566,
        612,
        694,
    ],
    "bulk": [
        27,
        41,
        43,
        57,
        62,
        68,
        113,
        114,
        115,
        116,
        117,
        118,
        140,
        196,
        208,
        313,
        349,
        369,
        378,
        396,
        418,
        423,
        426,
        430,
        471,
        487,
        566,
        622,
        633,
        646,
        647,
        654,
    ],
}


def validated_fields(z):
    import numpy as np

    required = {
        "term_ids",
        "st_support",
        "bulk_support",
        "term_scores",
        "st_term_scores",
        "patch_index",
    }
    if not required.issubset(z.files):
        raise ValueError("Missing joint predictor fields. Re-export this case.")
    terms = z["term_ids"].astype(str).tolist()
    require_predictor_order(terms)
    masks = {}
    for modality, key in [("st", "st_term_scores"), ("bulk", "term_scores")]:
        mask = z[modality + "_support"]
        if (
            mask.dtype.kind != "b"
            or mask.shape != (len(terms),)
            or np.flatnonzero(~mask).tolist() != UNSUPPORTED[modality]
        ):
            raise ValueError("Invalid " + modality + " training support")
        x = z[key]
        if (
            x.shape != (len(z["patch_index"]), len(terms))
            or not np.isfinite(x).all()
            or np.any(x[:, ~mask] != 0)
        ):
            raise ValueError("Invalid " + key + " matrix")
        masks[modality] = mask
    return terms, masks
