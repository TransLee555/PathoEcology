from __future__ import annotations

from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from spatial.persistence import persistence_h0_h1

ROLES = ("tumor", "til_rich", "stroma")
ROLE_PAIRS = ((0, 1), (0, 2), (1, 2))
SIGNS = (1, -1)
SELECTED_SUMMARY_INDEX = np.asarray([0, 1, 2, 3, 7], dtype=np.int64)
SELECTED_SUMMARY_NAMES = (
    "finite_count",
    "essential_count",
    "total_persistence",
    "max_persistence",
    "persistence_entropy",
)


def physical_components(n: int, edge_index: np.ndarray) -> np.ndarray:
    edge_index = np.asarray(edge_index, dtype=np.int64)
    data = np.ones(edge_index.shape[1] * 2, dtype=np.int8)
    row = np.concatenate([edge_index[0], edge_index[1]])
    col = np.concatenate([edge_index[1], edge_index[0]])
    graph = coo_matrix((data, (row, col)), shape=(n, n)).tocsr()
    return connected_components(graph, directed=False, return_labels=True)[1].astype(np.int32)


def witness_distance(
    xy: np.ndarray, component: np.ndarray, query_mask: np.ndarray, witness_mask: np.ndarray
) -> np.ndarray:
    xy = np.asarray(xy, dtype=np.float64)
    query_mask = np.asarray(query_mask, dtype=bool)
    witness_mask = np.asarray(witness_mask, dtype=bool)
    out = np.full(len(xy), np.inf, dtype=np.float64)
    query_components = np.unique(component[query_mask])
    for comp in query_components:
        qidx = np.flatnonzero(query_mask & (component == comp))
        widx = np.flatnonzero(witness_mask & (component == comp))
        if not len(widx):
            continue
        out[qidx] = cKDTree(xy[widx]).query(xy[qidx], k=1, workers=1)[0]
    return out


def active_mask(
    shape: np.ndarray, role_index: np.ndarray, role: int, sign: int, q: float
) -> np.ndarray:
    signed = np.asarray(shape, dtype=np.float64)
    magnitude = signed if sign == 1 else -signed
    return (np.asarray(role_index) == role) & (magnitude >= float(q))


def directed_relational_ph(
    shape: np.ndarray,
    role_index: np.ndarray,
    xy: np.ndarray,
    component: np.ndarray,
    edge_index: np.ndarray,
    face_index: np.ndarray,
    left_role: int,
    right_role: int,
    sign: int,
    q: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    left = active_mask(shape, role_index, left_role, sign, q)
    right = active_mask(shape, role_index, right_role, sign, q)
    distance = witness_distance(xy, component, left, right)
    valid_left = left & np.isfinite(distance)
    if not valid_left.any() or not right.any():
        return (
            np.zeros((2, 10), dtype=np.float64),
            {
                "undefined": True,
                "n_left": int(left.sum()),
                "n_right": int(right.sum()),
                "n_linked_left": int(valid_left.sum()),
                "nearest": np.nan,
                "mean_nearest": np.nan,
            },
        )
    (summaries, support) = persistence_h0_h1(-distance, valid_left, edge_index, face_index)
    support.update(
        {
            "undefined": False,
            "n_left": int(left.sum()),
            "n_right": int(right.sum()),
            "n_linked_left": int(valid_left.sum()),
            "nearest": float(distance[valid_left].min()),
            "mean_nearest": float(distance[valid_left].mean()),
        }
    )
    return (summaries, support)


def integrate_grid(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    grid = np.asarray(grid, dtype=np.float64)
    if len(grid) == 1:
        return values[0]
    return np.trapz(values, x=grid, axis=0) / float(grid[-1] - grid[0])


def relation_tensor(
    shape_matrix: np.ndarray,
    role_index: np.ndarray,
    xy: np.ndarray,
    edge_index: np.ndarray,
    face_index: np.ndarray,
    quantile_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    shape_matrix = np.asarray(shape_matrix, dtype=np.float64)
    (n, n_pcep) = shape_matrix.shape
    xy = np.asarray(xy, dtype=np.float64)
    component = physical_components(n, edge_index)
    embedding = np.zeros((n_pcep, 3, 2, 2, 2, 5), dtype=np.float64)
    qc = np.zeros((n_pcep, 3, 2, 2, 8), dtype=np.float64)
    baseline = np.zeros((n_pcep, 3, 2, 5), dtype=np.float64)
    edges = np.asarray(edge_index, dtype=np.int64).T
    for j in range(n_pcep):
        field = shape_matrix[:, j]
        for pair_i, (role_a, role_b) in enumerate(ROLE_PAIRS):
            all_pair_edges = (role_index[edges[:, 0]] == role_a) & (
                role_index[edges[:, 1]] == role_b
            ) | (role_index[edges[:, 0]] == role_b) & (role_index[edges[:, 1]] == role_a)
            pair_edge_denom = max(int(all_pair_edges.sum()), 1)
            for sign_i, sign in enumerate(SIGNS):
                per_q = np.zeros((len(quantile_grid), 2, 2, 10), dtype=np.float64)
                per_q_qc = np.zeros((len(quantile_grid), 2, 2, 8), dtype=np.float64)
                per_q_base = np.zeros((len(quantile_grid), 5), dtype=np.float64)
                for qi, q in enumerate(quantile_grid):
                    masks = {
                        role_a: active_mask(field, role_index, role_a, sign, q),
                        role_b: active_mask(field, role_index, role_b, sign, q),
                    }
                    direction_support = []
                    for direction, (left, right) in enumerate(((role_a, role_b), (role_b, role_a))):
                        (summaries, support) = directed_relational_ph(
                            field,
                            role_index,
                            xy,
                            component,
                            edge_index,
                            face_index,
                            left,
                            right,
                            sign,
                            q,
                        )
                        per_q[qi, direction] = summaries
                        direction_support.append(support)
                        for dim in range(2):
                            finite = float(summaries[dim, 0])
                            essential = float(summaries[dim, 1])
                            total = float(summaries[dim, 2])
                            maxp = float(summaries[dim, 3])
                            linked_fraction = support["n_linked_left"] / max(support["n_left"], 1)
                            per_q_qc[qi, direction, dim] = (
                                float(finite + essential == 0),
                                float(support["undefined"]),
                                finite,
                                total,
                                maxp,
                                total * total,
                                linked_fraction,
                                float(np.isfinite(summaries).all()),
                            )
                    (left_mask, right_mask) = (masks[role_a], masks[role_b])
                    da = witness_distance(xy, component, left_mask, right_mask)
                    db = witness_distance(xy, component, right_mask, left_mask)
                    (fa, fb) = (da[left_mask & np.isfinite(da)], db[right_mask & np.isfinite(db)])
                    finite_both = len(fa) and len(fb)
                    if finite_both:
                        edge_active = all_pair_edges & (
                            left_mask[edges[:, 0]] & right_mask[edges[:, 1]]
                            | right_mask[edges[:, 0]] & left_mask[edges[:, 1]]
                        )
                        contact_vertices = (
                            np.unique(edges[edge_active])
                            if edge_active.any()
                            else np.empty(0, dtype=int)
                        )
                        per_q_base[qi] = (
                            min(float(fa.min()), float(fb.min())),
                            0.5 * (float(fa.mean()) + float(fb.mean())),
                            float(edge_active.sum()),
                            float(edge_active.sum()) / pair_edge_denom,
                            len(contact_vertices) / max(int(left_mask.sum() + right_mask.sum()), 1),
                        )
                    else:
                        per_q_base[qi] = np.nan
                selected = per_q[..., SELECTED_SUMMARY_INDEX]
                directional_auc = integrate_grid(selected, quantile_grid)
                embedding[j, pair_i, sign_i, :, 0] = directional_auc.mean(axis=0)
                embedding[j, pair_i, sign_i, :, 1] = np.abs(directional_auc[0] - directional_auc[1])
                qc_auc = integrate_grid(per_q_qc, quantile_grid)
                qc[j, pair_i, sign_i] = qc_auc.mean(axis=0)
                qc[j, pair_i, sign_i, :, 5] = np.maximum(
                    qc[j, pair_i, sign_i, :, 5] - qc[j, pair_i, sign_i, :, 3] ** 2, 0.0
                )
                with np.errstate(invalid="ignore"):
                    baseline[j, pair_i, sign_i] = integrate_grid(
                        np.nan_to_num(per_q_base, nan=0.0), quantile_grid
                    )
    return (embedding, qc, baseline)


def embedding_names() -> list[str]:
    names = []
    for j in range(16):
        for a, b in ROLE_PAIRS:
            pair = f"{ROLES[a]}_{ROLES[b]}"
            for sign in ("positive", "negative"):
                for dim in ("H0", "H1"):
                    for symmetry in ("direction_mean", "direction_absdiff"):
                        for summary in SELECTED_SUMMARY_NAMES:
                            names.append(
                                f"PCEP{j + 1:02d}__{pair}__{sign}__{dim}__{symmetry}__{summary}"
                            )
    return names


def baseline_names() -> list[str]:
    names = []
    for j in range(16):
        for a, b in ROLE_PAIRS:
            pair = f"{ROLES[a]}_{ROLES[b]}"
            for sign in ("positive", "negative"):
                for metric in (
                    "min_nearest",
                    "mean_nearest",
                    "interface_edges",
                    "interface_density",
                    "contact_fraction",
                ):
                    names.append(f"PCEP{j + 1:02d}__{pair}__{sign}__{metric}")
    return names
