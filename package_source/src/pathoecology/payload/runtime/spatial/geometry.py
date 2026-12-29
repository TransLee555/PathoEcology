import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from pipeline.resources import asset_path

SPEC_PATH = Path(asset_path("spatial_graph_spec"))


@lru_cache(maxsize=1)
def frozen_spec():
    spec = json.loads(SPEC_PATH.read_text())
    if spec["graph_rule"] != (
        "deterministic planar local lattice triangulation: axial unit neighbours plus one "
        "parity-fixed supported diagonal per unit cell"
    ):
        raise ValueError("Unexpected frozen physical rule")
    if spec["coordinate_unit"] != "patch_grid" or spec["spacing"] != 1.0:
        raise ValueError("Unexpected frozen lattice coordinate unit/spacing")
    return spec


def lattice_graph(
    x: np.ndarray, y: np.ndarray, spacing: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    (gx_float, gy_float) = (x / spacing, y / spacing)
    if (
        max(
            float(np.max(np.abs(gx_float - np.rint(gx_float)))),
            float(np.max(np.abs(gy_float - np.rint(gy_float)))),
        )
        > 1e-05
    ):
        raise ValueError("coordinates violate frozen TRAIN lattice rule")
    (gx, gy) = (np.rint(gx_float).astype(np.int64), np.rint(gy_float).astype(np.int64))
    lookup = {(int(a), int(b)): i for (i, (a, b)) in enumerate(zip(gx, gy))}
    if len(lookup) != len(gx):
        raise ValueError("duplicate lattice coordinates")
    axial: list[tuple[int, int]] = []
    cells: set[tuple[int, int]] = set()
    for i, (a0, b0) in enumerate(zip(gx, gy)):
        (a, b) = (int(a0), int(b0))
        for target in ((a + 1, b), (a, b + 1)):
            j = lookup.get(target)
            if j is not None:
                axial.append((i, j))
        cells.update(((a, b), (a - 1, b), (a, b - 1), (a - 1, b - 1)))
    diagonal: list[tuple[int, int]] = []
    faces: list[tuple[int, int, int]] = []
    dropped = 0
    for a, b in sorted(cells):
        (ll, lr) = (lookup.get((a, b)), lookup.get((a + 1, b)))
        (ul, ur) = (lookup.get((a, b + 1)), lookup.get((a + 1, b + 1)))
        if (a + b) % 2 == 0:
            if ll is not None and ur is not None:
                if lr is not None or ul is not None:
                    diagonal.append((ll, ur))
                else:
                    dropped += 1
            if ll is not None and lr is not None and (ur is not None):
                faces.append((ll, lr, ur))
            if ll is not None and ul is not None and (ur is not None):
                faces.append((ll, ul, ur))
        else:
            if lr is not None and ul is not None:
                if ll is not None or ur is not None:
                    diagonal.append((lr, ul))
                else:
                    dropped += 1
            if ll is not None and lr is not None and (ul is not None):
                faces.append((ll, lr, ul))
            if lr is not None and ul is not None and (ur is not None):
                faces.append((lr, ul, ur))
    pairs = np.asarray(axial + diagonal, dtype=np.int32)
    if len(pairs):
        pairs.sort(axis=1)
        pairs = np.unique(pairs, axis=0)
        edge_index = pairs.T
        points = np.column_stack([x, y])
        distances = np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1).astype(
            np.float32
        )
    else:
        edge_index = np.empty((2, 0), dtype=np.int32)
        distances = np.empty(0, dtype=np.float32)
    face_index = np.asarray(faces, dtype=np.int32).T if faces else np.empty((3, 0), dtype=np.int32)
    diagonal_flag = np.isclose(distances, math.sqrt(2.0) * spacing, atol=1e-05)
    return (
        edge_index,
        distances,
        face_index,
        {
            "n_axial_edges": int(np.sum(~diagonal_flag)),
            "n_diagonal_edges": int(np.sum(diagonal_flag)),
            "n_faces": int(face_index.shape[1]),
            "n_dropped_unsupported_diagonals": int(dropped),
        },
    )


def external_geometry(field):
    x = np.asarray(field["x"], float)
    y = np.asarray(field["y"], float)
    if x.ndim != 1 or y.shape != x.shape or len(x) != len(field["role_index"]):
        raise ValueError("External coordinate/patch length mismatch")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite external coordinates")
    if not len(x):
        raise ValueError("No observed patches for external geometry")
    (edges, distances, faces, counts) = lattice_graph(x, y, float(frozen_spec()["spacing"]))
    if len(distances) and distances.max() > frozen_spec()["dmax"] + 1e-05:
        raise ValueError("External edge exceeds frozen physical distance")
    return (edges.astype(np.int64), faces.astype(np.int64), counts)
