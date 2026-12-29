import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def runtime():
    import os

    cfg = json.loads(Path(os.environ["PATHOECO_PCEP_RUNTIME_CONFIG"]).read_text())
    if cfg["n_components"] != 8 or cfg["input"] != "B_attention_role_pathway":
        raise ValueError("PCEP8 runtime identity mismatch")
    if sha(cfg["model"]) != cfg["model_sha256"]:
        raise ValueError("PCEP8 frozen model hash mismatch")
    if (
        cfg["model_sha256"] != "ef76434a4691ddf62021fb9757c3fbeaea14c2cb0929fed984151384abb235ce"
        or cfg["pool_checkpoint_sha256"]
        != "e7bdb4383e9259b58a3ff178ea6e38aeadd8e1c06cc3358dcb52b4d8d363a8f7"
    ):
        raise ValueError("Use the bundled SEC resources and an empty case cache.")
    return cfg


def project_cached_case(formal):
    from spatial.projection import compute_attention_B, load_pool_parameters

    formal = Path(formal)
    cfg = runtime()
    model = joblib.load(cfg["model"])
    if sha(cfg["pool_checkpoint"]) != cfg["pool_checkpoint_sha256"]:
        raise ValueError("PCEP8 pool checkpoint mismatch")
    sidecar = formal / "canonical_upstream/sample_mechanism_patch_scores_online.npz"
    regions = formal / "canonical_upstream/sample_mechanism_spatial_regions_online.parquet"
    previous = json.loads((formal / "online_pcep_state.json").read_text())
    with np.load(sidecar, allow_pickle=False) as d:
        if set(d["sample_ids"].astype(str)) != {previous["sample_id"]}:
            raise ValueError("PCEP8 cached sample mismatch")
        term_ids = list(map(str, d["term_ids"]))
        from predictor.pathway_order import validated_fields

        validated_fields(d)
        if (
            list(np.asarray(term_ids)[d["bulk_support"]]) != list(model["term_ids"])
            or len(model["term_ids"]) != 696
        ):
            raise ValueError("PCEP8 pathway dictionary mismatch")
        columns = [term_ids.index(t) for t in model["term_ids"]]
        scores = d["term_scores"][:, columns]
        patch_ids = d["patch_index"].astype(int)
    roles = {}
    lookup = {"tumor_epithelium": 0, "lymphocyte_rich": 1, "stroma": 2}
    for row in pd.read_parquet(regions).itertuples():
        top = (
            json.loads(row.top_morphologies)
            if isinstance(row.top_morphologies, str)
            else row.top_morphologies
        )
        roles[int(row.region_index)] = lookup.get(top[0]["id"], -1) if len(top) else -1
    if set(patch_ids) != set(roles):
        raise ValueError("PCEP8 patch/role identity mismatch")
    morph = np.zeros((len(patch_ids), 3), dtype=np.float32)
    for i, patch in enumerate(patch_ids):
        if roles[patch] >= 0:
            morph[i, roles[patch]] = 1
    pool = load_pool_parameters(Path(cfg["pool_checkpoint"]))
    pool = {key: value[columns] for (key, value) in pool.items()}
    pooled = compute_attention_B(scores, morph, pool)
    B = pooled["B"]
    if tuple(model["role_names"]) != ("tumor", "til_rich", "stroma"):
        raise ValueError("PCEP8 role order mismatch")
    if float(pooled["reconstruction_max_abs_error"]) > 1e-05:
        raise ValueError("PCEP8 role pooling reconstruction failed")
    x = B.reshape(1, -1).astype(np.float64)
    z = (x - model["prep"]["mean"]) / model["prep"]["scale"]
    values = model["pca"].transform(z)[0, :8]
    beta = model["pca"].components_[:8] / model["prep"]["scale"]
    intercept = (
        -(model["prep"]["mean"] / model["prep"]["scale"] + model["pca"].mean_)
        @ model["pca"].components_[:8].T
    )
    replay = x[0] @ beta.T + intercept
    if not np.isfinite(values).all() or not np.allclose(values, replay, atol=1e-06, rtol=1e-06):
        raise ValueError("PCEP8 effective coefficient replay failed")
    input_path = formal / "canonical_B_input.npz"
    np.savez_compressed(
        input_path,
        B=B,
        term_ids=np.asarray(model["term_ids"]),
        role_names=np.asarray(model["role_names"]),
        **{k: v for (k, v) in pooled.items() if k != "B"},
    )
    coordinates = {f"PCEP{i + 1:02d}": float(v) for (i, v) in enumerate(values)}
    state = {k: previous[k] for k in ("sample_id", "patient_id", "cancer_type")}
    state.update(
        schema="pathoecology_online_pcep_b8_v1",
        pcep_status="ok",
        canonical_pcep_input=cfg["input"],
        canonical_lineage=(
            "Attention-weighted pathway contributions by tissue compartment, standardized "
            "using the training set and projected onto the first eight fixed PCA components."
        ),
        projector=cfg["model"],
        projector_sha256=cfg["model_sha256"],
        n_components=8,
        pcep_scores=coordinates,
        stable_pcep_z=coordinates,
        stable_pcep_z_compatibility_note="Alias of raw PCA coordinates, not standardized display z scores",
        source_B=str(input_path.resolve()),
        source_B_sha256=sha(input_path),
        source_apre=previous.get("source_apre"),
        source_apre_sha256=previous.get("source_apre_sha256"),
        pooling_checkpoint=cfg["pool_checkpoint"],
        pooling_checkpoint_sha256=cfg["pool_checkpoint_sha256"],
        source_patch_scores_sha256=sha(sidecar),
        source_roles_sha256=sha(regions),
        reconstruction_max_abs_error=float(pooled["reconstruction_max_abs_error"]),
        coefficient_replay_max_abs_error=float(np.max(np.abs(values - replay))),
        inference_mode="cached_attention_pool_and_frozen_B8_transform_only",
        reference_cohort_member=False,
        dominant_pceps=[
            {"pcep": k, "score": v}
            for (k, v) in sorted(coordinates.items(), key=lambda item: -abs(item[1]))
        ],
    )
    target = formal / "online_pcep_state.json"
    temp = target.with_suffix(".tmp.json")
    temp.write_text(json.dumps(state, indent=2, ensure_ascii=False, allow_nan=False))
    temp.replace(target)
    return state


def alignment_inputs(state):
    cfg = runtime()
    if (
        state.get("canonical_pcep_input") != cfg["input"]
        or state.get("projector_sha256") != cfg["model_sha256"]
    ):
        raise ValueError("PCEP8 state/projector mismatch")
    names = [f"PCEP{i:02d}" for i in range(1, 9)]
    if (
        set(state["pcep_scores"]) != set(names)
        or not np.isfinite(list(state["pcep_scores"].values())).all()
    ):
        raise ValueError("PCEP8 requires eight finite coordinates")
    if sha(state["source_B"]) != state["source_B_sha256"]:
        raise ValueError("PCEP8 source B mismatch")
    model = joblib.load(cfg["model"])
    beta = model["pca"].components_[:8] / model["prep"]["scale"]
    rows = []
    for j, name in enumerate(names):
        for k, term in enumerate(model["term_ids"]):
            weights = beta[j, k * 3 : k * 3 + 3]
            role = model["role_names"][int(np.argmax(weights**2))]
            coefficient = float(weights[np.argmax(weights**2)])
            rows.append(
                dict(
                    candidate_program=name,
                    formal_pcep_id=name,
                    term_id=term,
                    term_name=term,
                    dominant_role="immune" if role == "til_rich" else role,
                    role=role,
                    coefficient=coefficient,
                    term_loading_energy=float(np.sum(weights**2)),
                    signed_loading_sum=float(weights.sum()),
                    source_path=cfg["model"],
                )
            )
    identity = pd.DataFrame(rows)
    identity["energy_rank"] = (
        identity.groupby("candidate_program")
        .term_loading_energy.rank(method="first", ascending=False)
        .astype(int)
    )
    mapping = pd.read_parquet(ROOT / "configs/datasets/panel_pancancer_curated_axis_map.parquet")[
        ["term_id", "curated_axis_id"]
    ].rename(columns={"curated_axis_id": "axis_name"})
    identity = identity.merge(mapping, on="term_id", how="left", validate="many_to_one")
    columns = [f"{n}_z" for n in names]
    eco = pd.DataFrame(
        [{"patient_id": state["patient_id"], **{f"{n}_z": state["pcep_scores"][n] for n in names}}]
    )
    return (
        eco,
        identity,
        columns,
        dict(
            mode="paper_attention_B8_loading_weighted_annotation",
            identity_path=cfg["model"],
            identity_sha256=cfg["model_sha256"],
            legacy_identity_used=False,
            score_semantics="raw PCA coordinates of attention-weighted B; not standardized display z scores",
            clinical_validation_claimed=False,
        ),
    )
