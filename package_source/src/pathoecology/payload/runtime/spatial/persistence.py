from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import rankdata

SUMMARY_NAMES = (
    "finite_count",
    "essential_count",
    "total_persistence",
    "max_persistence",
    "mean_persistence",
    "median_persistence",
    "q90_persistence",
    "persistence_entropy",
    "mean_birth",
    "mean_death",
)


def branchwise_quantile(raw: np.ndarray, role_index: np.ndarray) -> np.ndarray:
    raw = np.asarray(raw, dtype=np.float64)
    role_index = np.asarray(role_index, dtype=np.int8)
    out = np.zeros(raw.shape, dtype=np.float32)
    for role in range(3):
        members = np.flatnonzero(role_index == role)
        if not len(members):
            continue
        values = raw[members]
        for j in range(values.shape[1]):
            v = values[:, j]
            for sign in (1, -1):
                choose = v > 0 if sign == 1 else v < 0
                n = int(choose.sum())
                if not n:
                    continue
                magnitude = v[choose] if sign == 1 else -v[choose]
                quantile = (rankdata(magnitude, method="average") - 0.5) / n
                out[members[choose], j] = (sign * quantile).astype(np.float32)
    return out


def branchwise_robust(raw: np.ndarray, role_index: np.ndarray) -> np.ndarray:
    raw = np.asarray(raw, dtype=np.float64)
    role_index = np.asarray(role_index, dtype=np.int8)
    out = np.zeros(raw.shape, dtype=np.float32)
    for role in range(3):
        members = np.flatnonzero(role_index == role)
        if not len(members):
            continue
        values = raw[members]
        for j in range(values.shape[1]):
            v = values[:, j]
            for sign in (1, -1):
                choose = v > 0 if sign == 1 else v < 0
                if not choose.any():
                    continue
                magnitude = v[choose] if sign == 1 else -v[choose]
                scale = float(np.quantile(magnitude, 0.95))
                if not np.isfinite(scale) or scale <= 0:
                    continue
                transformed = magnitude / (magnitude + scale)
                out[members[choose], j] = (sign * transformed).astype(np.float32)
    return out


def exact_local_pullback(
    scores: np.ndarray, role_index: np.ndarray, beta: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scores = np.asarray(scores, dtype=np.float64)
    role_index = np.asarray(role_index, dtype=np.int8)
    beta = np.asarray(beta, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[1] != 728:
        raise ValueError("scores must be [P,728]")
    if beta.shape[1:] != (728, 3):
        raise ValueError("beta must be [J,728,3]")
    raw = np.zeros((len(scores), beta.shape[0]), dtype=np.float64)
    denominator = np.zeros((728, 3), dtype=np.float64)
    for role in range(3):
        members = np.flatnonzero(role_index == role)
        if not len(members):
            continue
        role_scores = scores[members]
        visible = np.isfinite(role_scores)
        denom = visible.sum(axis=0).astype(np.float64)
        denominator[:, role] = denom
        alpha_score = np.divide(
            np.where(visible, role_scores, 0.0),
            denom[None, :],
            out=np.zeros_like(role_scores),
            where=denom[None, :] > 0,
        )
        raw[members] = alpha_score @ beta[:, :, role].T
    return (raw, denominator, denominator > 0)


class UnionFind:
    def __init__(self, birth: np.ndarray, original_id: np.ndarray):
        self.parent = np.arange(len(birth), dtype=np.int32)
        self.birth = np.asarray(birth, dtype=np.float64).copy()
        self.original_id = np.asarray(original_id, dtype=np.int64).copy()

    def find(self, x: int) -> int:
        parent = self.parent
        root = x
        while parent[root] != root:
            root = int(parent[root])
        while parent[x] != x:
            nxt = int(parent[x])
            parent[x] = root
            x = nxt
        return root

    def merge_elder(self, a: int, b: int) -> tuple[int, int] | None:
        (ra, rb) = (self.find(a), self.find(b))
        if ra == rb:
            return None
        key_a = (self.birth[ra], self.original_id[ra])
        key_b = (self.birth[rb], self.original_id[rb])
        (older, younger) = (ra, rb) if key_a <= key_b else (rb, ra)
        self.parent[younger] = older
        return (older, younger)


def _summary(intervals: list[tuple[float, float]], essential_count: int) -> np.ndarray:
    if intervals:
        arr = np.asarray(intervals, dtype=np.float64)
        persistence = arr[:, 1] - arr[:, 0]
        persistence = persistence[np.isfinite(persistence) & (persistence > 0)]
    else:
        arr = np.empty((0, 2), dtype=np.float64)
        persistence = np.empty(0, dtype=np.float64)
    if len(persistence):
        total = float(persistence.sum())
        probabilities = persistence / total
        entropy = float(-(probabilities * np.log(probabilities)).sum())
        births = arr[:, 0]
        deaths = arr[:, 1]
        return np.asarray(
            [
                len(persistence),
                essential_count,
                total,
                persistence.max(),
                persistence.mean(),
                np.median(persistence),
                np.quantile(persistence, 0.9),
                entropy,
                births.mean(),
                deaths.mean(),
            ],
            dtype=np.float64,
        )
    return np.asarray([0, essential_count, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float64)


def persistence_h0_h1(
    magnitude: np.ndarray,
    vertex_mask: np.ndarray,
    edge_index: np.ndarray,
    face_index: np.ndarray,
    *,
    tolerance: float = 1e-14,
) -> tuple[np.ndarray, dict[str, Any]]:
    magnitude = np.asarray(magnitude, dtype=np.float64)
    vertex_mask = np.asarray(vertex_mask, dtype=bool)
    edges_global = np.asarray(edge_index, dtype=np.int64).T
    faces_global = np.asarray(face_index, dtype=np.int64).T
    selected = np.flatnonzero(vertex_mask)
    if not len(selected):
        empty = np.stack([_summary([], 0), _summary([], 0)])
        return (
            empty,
            {
                "n_vertices": 0,
                "n_edges": 0,
                "n_faces": 0,
                "h0_intervals": [],
                "h1_intervals": [],
                "h0_essential": 0,
                "h1_essential": 0,
            },
        )
    old_to_new = np.full(len(magnitude), -1, dtype=np.int32)
    old_to_new[selected] = np.arange(len(selected), dtype=np.int32)
    g = -magnitude[selected]
    keep_edge = vertex_mask[edges_global[:, 0]] & vertex_mask[edges_global[:, 1]]
    induced_global_edges = edges_global[keep_edge]
    induced_edges = old_to_new[induced_global_edges]
    edge_filt = (
        np.maximum(g[induced_edges[:, 0]], g[induced_edges[:, 1]])
        if len(induced_edges)
        else np.empty(0)
    )
    if len(induced_edges):
        lo = np.minimum(induced_global_edges[:, 0], induced_global_edges[:, 1])
        hi = np.maximum(induced_global_edges[:, 0], induced_global_edges[:, 1])
        edge_order = np.lexsort((hi, lo, edge_filt))
        induced_edges = induced_edges[edge_order]
        induced_global_edges = induced_global_edges[edge_order]
        edge_filt = edge_filt[edge_order]
    uf = UnionFind(g, selected)
    h0: list[tuple[float, float]] = []
    positive_edges: set[int] = set()
    for eidx, ((a, b), death) in enumerate(zip(induced_edges, edge_filt)):
        merged = uf.merge_elder(int(a), int(b))
        if merged is None:
            positive_edges.add(eidx)
        else:
            (_, younger) = merged
            birth = float(uf.birth[younger])
            if float(death) - birth > tolerance:
                h0.append((birth, float(death)))
    roots = {uf.find(i) for i in range(len(selected))}
    h0_essential = len(roots)
    pair_to_edge: dict[tuple[int, int], int] = {}
    for eidx, (a, b) in enumerate(induced_global_edges):
        pair_to_edge[tuple(sorted((int(a), int(b))))] = eidx
    keep_face = (
        vertex_mask[faces_global[:, 0]]
        & vertex_mask[faces_global[:, 1]]
        & vertex_mask[faces_global[:, 2]]
    )
    induced_faces = faces_global[keep_face]
    if len(induced_faces):
        local_faces = old_to_new[induced_faces]
        face_filt = np.max(g[local_faces], axis=1)
        ordered_vertices = np.sort(induced_faces, axis=1)
        face_order = np.lexsort(
            (ordered_vertices[:, 2], ordered_vertices[:, 1], ordered_vertices[:, 0], face_filt)
        )
        induced_faces = induced_faces[face_order]
        face_filt = face_filt[face_order]
    pivot_columns: dict[int, int] = {}
    paired_edges: set[int] = set()
    h1: list[tuple[float, float]] = []
    h2_births = 0
    for vertices, death in zip(induced_faces, face_filt if len(induced_faces) else []):
        (a, b, c) = map(int, vertices)
        boundary_indices = [
            pair_to_edge.get(tuple(sorted((a, b)))),
            pair_to_edge.get(tuple(sorted((a, c)))),
            pair_to_edge.get(tuple(sorted((b, c)))),
        ]
        if any((index is None for index in boundary_indices)):
            raise RuntimeError("physical face boundary edge is absent")
        column = 0
        for index in boundary_indices:
            column ^= 1 << int(index)
        while column:
            pivot = column.bit_length() - 1
            prior = pivot_columns.get(pivot)
            if prior is None:
                pivot_columns[pivot] = column
                paired_edges.add(pivot)
                birth = float(edge_filt[pivot])
                if float(death) - birth > tolerance:
                    h1.append((birth, float(death)))
                break
            column ^= prior
        if not column:
            h2_births += 1
    noncycle_pivots = paired_edges.difference(positive_edges)
    if noncycle_pivots:
        raise RuntimeError(
            f"invalid persistence pairing: {len(noncycle_pivots)} face pivots are not H1 births"
        )
    h1_essential = len(positive_edges.difference(paired_edges))
    summary = np.stack([_summary(h0, h0_essential), _summary(h1, h1_essential)])
    return (
        summary,
        {
            "n_vertices": int(len(selected)),
            "n_edges": int(len(induced_edges)),
            "n_faces": int(len(induced_faces)),
            "h0_intervals": h0,
            "h1_intervals": h1,
            "h0_essential": h0_essential,
            "h1_essential": h1_essential,
            "h2_births": h2_births,
        },
    )


def topology_tensor(
    shape_field: np.ndarray, role_index: np.ndarray, edge_index: np.ndarray, face_index: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    shape_field = np.asarray(shape_field)
    j_count = shape_field.shape[1]
    summaries = np.zeros((j_count, 3, 2, 2, len(SUMMARY_NAMES)), dtype=np.float64)
    support = np.zeros((j_count, 3, 2, 7), dtype=np.int32)
    for j in range(j_count):
        for role in range(3):
            role_mask = np.asarray(role_index) == role
            for sign_index, sign in enumerate((1, -1)):
                values = sign * shape_field[:, j].astype(np.float64)
                mask = role_mask & (values > 0)
                (summary, detail) = persistence_h0_h1(values, mask, edge_index, face_index)
                summaries[j, role, sign_index] = summary
                (v, e, f) = (detail["n_vertices"], detail["n_edges"], detail["n_faces"])
                (b0, b1) = (detail["h0_essential"], detail["h1_essential"])
                h2 = detail.get("h2_births", 0)
                euler_residual = b0 - b1 + h2 - (v - e + f)
                if euler_residual != 0:
                    raise RuntimeError(f"Euler identity failed: {euler_residual}")
                support[j, role, sign_index] = [v, e, f, b0, b1, h2, euler_residual]
    return (summaries, support)


def self_test() -> None:
    edge = np.asarray([[0, 0, 1], [1, 2, 2]])
    face = np.asarray([[0], [1], [2]])
    values = np.asarray([1.0, 0.7, 0.2])
    (_, d) = persistence_h0_h1(values, np.ones(3, bool), edge, face)
    assert d["h0_essential"] == 1 and d["h1_essential"] == 0
    (_, d) = persistence_h0_h1(values, np.ones(3, bool), edge, np.empty((3, 0), int))
    assert d["h1_essential"] == 1
    (_, d) = persistence_h0_h1(
        np.asarray([1.0, 0.5]), np.ones(2, bool), np.empty((2, 0), int), np.empty((3, 0), int)
    )
    assert d["h0_essential"] == 2


if __name__ == "__main__":
    self_test()
    print("PH_CORE_SELF_TEST=PASS")
