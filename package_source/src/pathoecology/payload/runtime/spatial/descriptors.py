import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from spatial import export_sec as sec
from spatial.persistence import branchwise_quantile
from spatial.programs import runtime as pcep_runtime
from spatial.projection import load_pool_parameters, make_affine_model, project

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def export_case_sec(formal, manifest):
    formal = Path(formal)
    cfg = pcep_runtime()
    dictionary = ROOT / "configs/locked_SEC330_feature_manifest.csv"
    definitions = pd.read_csv(dictionary)
    if len(definitions) != 330 or not definitions.model_column.is_unique:
        raise ValueError("Expected 330 distinct spatial descriptors.")
    if (
        sha(dictionary) != "dfcd9eb4fed6f94b601740077ac38aed8d1c115cca6dffab533aef66470be83c"
        or not definitions.feature_definition.str.contains("__positive__").all()
    ):
        raise ValueError("SEC330 registry mismatch")
    state = json.loads((formal / "online_pcep_state.json").read_text())
    sidecar = Path(manifest["patch_score_npz_path"])
    region_path = Path(manifest["spatial_region_path"])
    method_path = ROOT / "configs/SEC_FROZEN_METHOD.json"
    inputs = {
        str(p): sha(p)
        for p in [
            sidecar,
            region_path,
            dictionary,
            method_path,
            Path(cfg["model"]),
            Path(cfg["pool_checkpoint"]),
        ]
    }
    state_path = formal / "sec/sec_state.json"
    if state_path.is_file():
        saved = json.loads(state_path.read_text())
        if saved.get("input_sha256") == inputs and all(
            (
                Path(saved[k]).is_file() and sha(saved[k]) == saved[k.replace("_path", "_sha256")]
                for k in ["source_path", "contribution_fields_path"]
            )
        ):
            return saved
        raise ValueError(
            "Existing SEC output has different inputs or damaged files. Use a new output directory."
        )
    affine = make_affine_model(Path(cfg["model"]), 8)
    pool = load_pool_parameters(Path(cfg["pool_checkpoint"]))
    sharp = pool["sharpness"]
    scale = pool["scale"]
    with np.load(sidecar, allow_pickle=False) as data:
        ids = data["sample_ids"].astype(str)
        if set(ids) != {state["sample_id"]}:
            raise ValueError("SEC sidecar belongs to a different case.")
        terms = data["term_ids"].astype(str).tolist()
        from predictor.pathway_order import validated_fields

        validated_fields(data)
        if list(np.asarray(terms)[data["bulk_support"]]) != list(affine["term_ids"]):
            raise ValueError("Bulk pathway order mismatch")
        order = np.flatnonzero(data["bulk_support"])
        sharp = sharp[order]
        scale = scale[order]
        scores = data["term_scores"][:, order]
        pids = data["patch_index"].astype(int)
        (x, y) = (data["x"].astype(float), data["y"].astype(float))
    regions = pd.read_parquet(region_path)
    role_lookup = {"tumor_epithelium": 0, "lymphocyte_rich": 1, "stroma": 2}
    roles = {}
    for row in regions.itertuples():
        top = (
            json.loads(row.top_morphologies)
            if isinstance(row.top_morphologies, str)
            else row.top_morphologies
        )
        roles[int(row.region_index)] = role_lookup.get(top[0]["id"], -1) if len(top) else -1
    if set(pids) != set(roles):
        raise ValueError("SEC patch/role alignment mismatch.")
    role = np.array([roles[int(pid)] for pid in pids], dtype=np.int8)
    (B, raw, coordinates) = project(scores, role, affine, sharp, scale)
    reconstruction = affine["intercept"] + raw.sum(0)
    if np.max(np.abs(reconstruction - coordinates)) > 1e-08:
        raise ValueError("Local contribution replay failed.")
    expected = np.array([state["pcep_scores"][f"PCEP{i:02d}"] for i in range(1, 9)])
    if not np.allclose(coordinates, expected, rtol=1e-05, atol=1e-05):
        raise ValueError("SEC field and PCEP state differ.")
    output = formal / "sec"
    output.mkdir(exist_ok=True)
    field_path = output / "PCEP8_contribution_fields.npz"
    (edges, faces, _) = sec.external_geometry(dict(x=x, y=y, role_index=role))
    np.savez_compressed(
        field_path,
        schema=np.asarray("external_D8_attention_weighted_patch_contribution_v1"),
        cohort=np.asarray("ONLINE"),
        sample_id=np.asarray(state["sample_id"]),
        patient_id=np.asarray(state["patient_id"]),
        split=np.asarray("application"),
        cancer_type=np.asarray(state["cancer_type"]),
        pcep_ids=affine["pcep_names"],
        role_names=np.asarray(["tumor", "til_rich", "stroma"]),
        term_ids=affine["term_ids"],
        patch_index=pids,
        x=x,
        y=y,
        role_index=role,
        raw_signed_contribution=raw.astype(np.float32),
        shape_branchwise_quantile=branchwise_quantile(raw, role).astype(np.float32),
        B=B,
        intercept=affine["intercept"],
        matrix_pcep_score=coordinates,
        reconstructed_pcep_score=reconstruction,
        reconstruction_error=reconstruction - coordinates,
        edge_count=np.asarray(edges.shape[1]),
        face_count=np.asarray(faces.shape[1]),
    )
    method = json.loads(method_path.read_text())
    job = dict(
        field_path=str(field_path),
        graph_path=str(sidecar),
        cohort="ONLINE",
        sample_id=state["sample_id"],
        patient_id=state["patient_id"],
        split="application",
        cancer_type=state["cancer_type"],
        geometry="canonical_external_lattice_simplicial_complex",
    )
    result = sec.process(job, method, str(output))
    source = Path(result["cache"]) / "features.json"
    payload = json.loads(source.read_text())
    values = []
    for row in definitions.itertuples():
        family = str(row.family).lower()
        if row.source_column not in payload[family]:
            raise ValueError("Missing frozen SEC descriptor: " + row.source_column)
        values.append(payload[family][row.source_column])
    state_path = output / "sec_state.json"
    sec_state = dict(
        schema="pathoecology_case_SEC330_v1",
        source_sample_id=state["sample_id"],
        dictionary_uri=str(dictionary),
        dictionary_sha256=sha(dictionary),
        values_in_dictionary_order=values,
        source_path=str(source),
        source_sha256=sha(source),
        contribution_fields_path=str(field_path),
        contribution_fields_sha256=sha(field_path),
        method_sha256=method["method_sha256"],
        n_components=8,
        n_descriptors=330,
        generated_from_case_only=True,
        clinical_outcomes_used=False,
        state_path=str(state_path),
        input_sha256=inputs,
    )
    temp = state_path.with_suffix(".tmp.json")
    temp.write_text(json.dumps(sec_state, indent=2, allow_nan=False))
    temp.replace(state_path)
    print("PCEP8/SEC330 case export complete.", flush=True)
    return sec_state
