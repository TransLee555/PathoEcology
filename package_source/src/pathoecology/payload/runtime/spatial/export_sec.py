"""Compute and cache spatial features for an individual slide."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from spatial.core import compute
from spatial.coupled_fields import ROLE_PAIRS, ROLES, physical_components
from spatial.geometry import external_geometry
from spatial.role_relations import compute_relations

TABLES = (
    "c1_curves",
    "c1_intervals",
    "c2_summaries",
    "c2_curves",
    "c2_intervals",
    "c3_summaries",
    "c3_curves",
)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, payload):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def scalar(z, name):
    return str(z[name].item())


def load_geometry(job, field, external_rule=None):
    if external_rule is None:
        external_rule = (
            "canonical-lattice"
            if job.get("geometry") == "canonical_external_lattice_simplicial_complex"
            else "legacy-knn"
        )
    if job["cohort"] == "TCGA":
        with np.load(job["graph_path"], allow_pickle=False) as z:
            edges = z["physical_edge_index"].astype(np.int64)
            faces = z["physical_face_index"].astype(np.int64)
    elif external_rule == "canonical-lattice":
        (edges, faces, _) = external_geometry(field)
    else:
        d = pd.read_parquet(job["graph_path"], filters=[("sample_id", "==", job["sample_id"])])
        n = len(field["role_index"])
        if d.empty:
            edges = np.empty((2, 0), np.int64)
        else:
            a = d.src_region_id.map(lambda s: int(str(s).rsplit("_", 1)[-1])).to_numpy(np.int64)
            b = d.dst_region_id.map(lambda s: int(str(s).rsplit("_", 1)[-1])).to_numpy(np.int64)
            ok = (a >= 0) & (b >= 0) & (a < n) & (b < n) & (a != b)
            edges = np.unique(np.c_[np.minimum(a[ok], b[ok]), np.maximum(a[ok], b[ok])], axis=0).T
        faces = np.empty((3, 0), np.int64)
        if edges.shape[1] != int(field["edge_count"]):
            raise ValueError("External reconstructed graph edge count differs from frozen cache")
    n = len(field["role_index"])
    if edges.shape[0] != 2 or faces.shape[0] != 3:
        raise ValueError("Invalid physical complex dimensions")
    if edges.size and (edges.min() < 0 or edges.max() >= n):
        raise ValueError("Physical edge index out of bounds")
    if faces.size and (faces.min() < 0 or faces.max() >= n):
        raise ValueError("Physical face index out of bounds")
    if faces.size:
        e = {tuple(sorted(pair)) for pair in edges.T.tolist()}
        for a, b, c in faces.T:
            if any((tuple(sorted(pair)) not in e for pair in ((a, b), (a, c), (b, c)))):
                raise ValueError("Face boundary missing from physical graph")
    return (edges, faces)


def process(job, config, out):
    fp = Path(job["field_path"])
    with np.load(fp, allow_pickle=False) as z:
        field = {key: z[key] for key in z.files}
    if scalar(field, "sample_id") != job["sample_id"]:
        raise ValueError("Contribution field sample identity mismatch")
    if tuple(field["role_names"].astype(str)) != ("tumor", "til_rich", "stroma"):
        raise ValueError("Role order mismatch")
    (edges, faces) = load_geometry(job, field, config.get("external_geometry", "legacy-knn"))
    graph_hash = hashlib.sha256(edges.tobytes() + faces.tobytes()).hexdigest()
    identity = hashlib.sha256((job["cohort"] + "\x00" + job["sample_id"]).encode()).hexdigest()
    cache = Path(out) / "cache" / job["cohort"] / identity
    cache.mkdir(parents=True, exist_ok=True)
    hashes = dict(
        field_sha256=sha256(fp),
        graph_array_sha256=graph_hash,
        method_sha256=config["method_sha256"],
    )
    complete = cache / "complete.json"
    if complete.is_file():
        record = json.loads(complete.read_text())
        if record["hashes"] != hashes:
            raise ValueError("Frozen source/config changed; use a new output directory")
        for filename, digest in record["output_sha256"].items():
            if not (cache / filename).is_file() or sha256(cache / filename) != digest:
                raise ValueError(
                    "Completed cache output missing/corrupt; remove that sample cache and rerun"
                )
        return dict(**job, cache=str(cache), status="RESUMED")
    shape = field["shape_branchwise_quantile"].astype(float)
    raw = field["raw_signed_contribution"].astype(float)
    roles = field["role_index"].astype(int)
    pceps = field["pcep_ids"].astype(str).tolist()
    if pceps != config["reference_pcep_ids"]:
        raise ValueError("Contribution PCEP order differs from frozen training reference")
    if shape.shape != raw.shape or len(roles) != len(shape):
        raise ValueError("Contribution array dimensions disagree")
    if not np.isfinite(shape).all() or not np.isfinite(raw).all():
        raise ValueError("Nonfinite contribution field")
    if not np.array_equal(np.sign(shape), np.sign(raw)):
        raise ValueError("Raw/quantile contribution signs disagree")
    if np.max(np.abs(shape), initial=0) >= 1:
        raise ValueError("Expected empirical midpoint quantiles strictly inside (-1,1)")
    if (
        np.max(np.abs(field["reconstruction_error"]), initial=0)
        > config["reconstruction_tolerance"]
    ):
        raise ValueError("Frozen PCEP reconstruction error exceeds gate")
    xy = np.c_[field["x"], field["y"]].astype(float)
    if not np.isfinite(xy).all():
        raise ValueError("Nonfinite coordinates")
    reuse_record = None
    if config["reuse_v3_dir"]:
        previous = Path(config["reuse_v3_dir"]) / "cache" / job["cohort"] / identity
        reuse_record = json.loads((previous / "complete.json").read_text())
        expected = dict(
            field_sha256=hashes["field_sha256"],
            graph_array_sha256=graph_hash,
            method_sha256=config["reuse_v3_method_sha256"],
        )
        if reuse_record["hashes"] != expected:
            raise ValueError("V3 cached field/input identity differs")
        for name, digest in reuse_record["output_sha256"].items():
            if sha256(previous / name) != digest:
                raise ValueError(f"V3 cache checksum differs: {name}")
        payload = json.loads((previous / "features.json").read_text())
        result = {
            k + "_features": {
                key: np.nan if value is None else value for (key, value) in payload[k].items()
            }
            for k in ("c1", "c2")
        }
        result["baseline_features"] = {
            key: np.nan if value is None else value for (key, value) in payload["baseline"].items()
        }
        for name in TABLES[:5]:
            result[name] = pd.read_parquet(previous / f"{name}.parquet").to_dict("records")
        with np.load(previous / "c1_full_filtration.npz", allow_pickle=False) as z:
            result.update(c1_summary=z["summaries"], c1_support=z["support"])
        with np.load(previous / "c2_continuous_fields.npz", allow_pickle=False) as z:
            for key, expected_array in (
                ("pcep_ids", np.asarray(pceps)),
                ("role_index", roles),
                ("x", xy[:, 0]),
                ("y", xy[:, 1]),
                ("bandwidths", np.asarray(config["bandwidths"])),
            ):
                if not np.array_equal(z[key], expected_array):
                    raise ValueError(f"V3 cached field axis differs: {key}")
            result.update(
                coupled_scores=z["coupled_scores"],
                continuous_weights=z["continuous_weights"],
                role_rms_scales=z["role_rms_scales"],
            )
        result.update(
            compute_relations(
                result["coupled_scores"],
                roles,
                edges,
                faces,
                physical_components(len(roles), edges),
                pceps,
                config["bandwidths"],
                config["score_grid"],
                ROLE_PAIRS,
                ROLES,
                config["curve_pceps"],
            )
        )
    else:
        result = compute(
            shape,
            raw,
            roles,
            xy,
            edges,
            faces,
            pceps,
            np.asarray(config["c1_curve_grid"]),
            config["bandwidths"],
            config["score_grid"],
            config["curve_pceps"],
            np.asarray(config["reference_scales"]),
        )
    meta = {
        key: job[key]
        for key in ("cohort", "sample_id", "patient_id", "split", "cancer_type", "geometry")
    }
    filenames = []
    for name in TABLES:
        d = pd.DataFrame(result[name])
        if name == "c1_intervals" and d.empty:
            d = pd.DataFrame(
                columns=[
                    "pcep",
                    "role",
                    "sign",
                    "homology",
                    "birth_strength",
                    "death_strength",
                    "persistence",
                ]
            )
        if name == "c2_intervals" and d.empty:
            d = pd.DataFrame(
                columns=[
                    "pcep",
                    "role_pair",
                    "sign",
                    "bandwidth",
                    "channel",
                    "defined",
                    "homology",
                    "birth_score",
                    "death_score",
                    "persistence",
                ]
            )
        if name == "c3_curves" and d.empty:
            d = pd.DataFrame(
                columns=[
                    "pcep",
                    "role_pair",
                    "sign",
                    "bandwidth",
                    "defined",
                    "face_based",
                    "score_threshold",
                    "map",
                    "homology",
                    "domain_betti",
                    "joint_betti",
                    "kernel_rank",
                    "image_rank",
                    "cokernel_rank",
                    "mixed_components",
                    "active_vertices",
                    "active_edges",
                    "active_faces",
                    "cross_role_edges",
                    "terminal_geometry_qc",
                ]
            )
        for key, value in meta.items():
            d[key] = value
        dest = cache / f"{name}.parquet"
        tmp = dest.with_suffix(".tmp.parquet")
        d.to_parquet(tmp, index=False)
        tmp.replace(dest)
        filenames.append(dest.name)
    score_key = "reference_pcep_score" if job["cohort"] == "TCGA" else "matrix_pcep_score"
    feature_payload = dict(
        meta=meta,
        c1=result["c1_features"],
        c2=result["c2_features"],
        c3=result["c3_features"],
        baseline=result["baseline_features"],
        pcep={p: float(v) for (p, v) in zip(pceps, field[score_key])},
    )
    for kind in ("c1", "c2", "c3", "baseline"):
        feature_payload[kind] = {
            k: v if np.isfinite(v) else None for (k, v) in feature_payload[kind].items()
        }
    atomic_json(cache / "features.json", feature_payload)
    filenames.append("features.json")
    npz = cache / "c1_full_filtration.npz"
    with (cache / "c1_full_filtration.tmp.npz").open("wb") as f:
        np.savez_compressed(
            f,
            summaries=result["c1_summary"],
            support=result["c1_support"],
            pcep_ids=np.asarray(pceps),
        )
    (cache / "c1_full_filtration.tmp.npz").replace(npz)
    filenames.append(npz.name)
    fields_path = cache / "c2_continuous_fields.npz"
    with (cache / "c2_continuous_fields.tmp.npz").open("wb") as f:
        np.savez_compressed(
            f,
            coupled_scores=result["coupled_scores"],
            continuous_weights=result["continuous_weights"],
            role_rms_scales=result["role_rms_scales"],
            pcep_ids=np.asarray(pceps),
            role_index=roles,
            x=xy[:, 0],
            y=xy[:, 1],
            bandwidths=np.asarray(config["bandwidths"]),
            role_pair_names=np.asarray(["tumor_til_rich", "tumor_stroma", "til_rich_stroma"]),
            sign_names=np.asarray(["positive", "negative"]),
            physical_edge_index=edges,
            physical_face_index=faces,
        )
    (cache / "c2_continuous_fields.tmp.npz").replace(fields_path)
    filenames.append(fields_path.name)
    atomic_json(
        complete,
        dict(
            hashes=hashes,
            **meta,
            n_patches=len(roles),
            n_edges=edges.shape[1],
            n_faces=faces.shape[1],
            reused_v3_method_sha256=None
            if reuse_record is None
            else config["reuse_v3_method_sha256"],
            max_abs_reconstruction_error=float(
                np.max(np.abs(field["reconstruction_error"]), initial=0)
            ),
            output_sha256={name: sha256(cache / name) for name in filenames},
        ),
    )
    return dict(**job, cache=str(cache), status="OK")
