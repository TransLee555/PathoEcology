import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = ROOT / "task/program_projection"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_alignment_inputs(state, model_root=MODEL_ROOT):
    if state.get("canonical_pcep_input") == "B_attention_role_pathway":
        from spatial.programs import alignment_inputs

        return alignment_inputs(state)
    model_root = Path(model_root)
    pointer = json.loads((model_root / "CANONICAL_PCEP_POINTER.json").read_text())
    if (
        state.get("canonical_pcep_input") != "A_pre"
        or state.get("projector_sha256") != pointer["model_sha256"]
    ):
        raise ValueError("Canonical PCEP identity/projector mismatch")
    scores = state.get("pcep_scores", {})
    names = [f"PCEP{i:02d}" for i in range(1, 17)]
    if set(scores) != set(names) or not np.isfinite(list(scores.values())).all():
        raise ValueError("Expected sixteen finite canonical PCA coordinates")
    loading_path = model_root / "05_component_loadings.parquet"
    manifest = json.loads((model_root / "output_manifest.json").read_text())
    sealed = {r["file"]: r["sha256"] for r in manifest}
    if (
        digest(loading_path) != sealed[loading_path.name]
        or sealed["09_frozen_pcep_model.joblib"] != state["projector_sha256"]
    ):
        raise ValueError("Canonical loading table does not match sealed projector")
    table = pd.read_parquet(loading_path)
    if set(table.pcep) != set(names) or len(table) != 16 * 728 * 3:
        raise ValueError("Incomplete canonical loading table")
    if (
        table.duplicated(["pcep", "term_id_name", "role"]).any()
        or not np.isfinite(table.standardized_loading).all()
    ):
        raise ValueError("Invalid canonical loadings")
    table["energy"] = table.standardized_loading**2
    identity = table.groupby(["pcep", "term_id_name"], as_index=False).agg(
        signed_loading_sum=("standardized_loading", "sum"), term_loading_energy=("energy", "sum")
    )
    dominant = table.sort_values(
        ["energy", "role"], ascending=[False, True], kind="stable"
    ).drop_duplicates(["pcep", "term_id_name"])
    identity = identity.merge(
        dominant[["pcep", "term_id_name", "role", "standardized_loading"]],
        on=["pcep", "term_id_name"],
        validate="one_to_one",
    )
    identity = identity.rename(
        columns={"pcep": "candidate_program", "term_id_name": "term_id", "role": "dominant_role"}
    )
    identity["formal_pcep_id"] = identity.candidate_program
    identity["dominant_role"] = identity.dominant_role.replace({"til_rich": "immune"})
    identity["role"] = identity.dominant_role
    identity["coefficient"] = identity.standardized_loading
    identity["energy_rank"] = (
        identity.groupby("candidate_program")
        .term_loading_energy.rank(method="first", ascending=False)
        .astype(int)
    )
    identity["term_name"] = identity.term_id
    identity["source_path"] = str(loading_path)
    mapping_path = ROOT / "configs/datasets/panel_pancancer_curated_axis_map.parquet"
    mapping = pd.read_parquet(mapping_path)[["term_id", "curated_axis_id"]].rename(
        columns={"curated_axis_id": "axis_name"}
    )
    identity = identity.merge(mapping, on="term_id", how="left", validate="many_to_one")
    columns = [f"{name}_z" for name in names]
    ecology = pd.DataFrame(
        [{"patient_id": state["patient_id"], **{f"{name}_z": scores[name] for name in names}}]
    )
    provenance = {
        "mode": "canonical_A_pre_PCA_loading_weighted_annotation",
        "score_semantics": "PCA coordinates without cancer-specific standardization",
        "identity_path": str(loading_path),
        "identity_sha256": digest(loading_path),
        "axis_mapping_sha256": digest(mapping_path),
        "legacy_identity_used": False,
        "clinical_validation_claimed": False,
    }
    return (ecology, identity, columns, provenance)
