from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

from spatial.coupled_fields import (
    ROLE_PAIRS,
    ROLES,
    SELECTED_SUMMARY_INDEX,
    SELECTED_SUMMARY_NAMES,
    physical_components,
)
from spatial.persistence import SUMMARY_NAMES, persistence_h0_h1, topology_tensor
from spatial.role_relations import compute_relations

SIGNS = (1, -1)
SIGN_NAMES = ("positive", "negative")


def continuous_weights(raw, roles, sign, reference_scales):
    raw = np.asarray(raw, float)
    reference_scales = np.asarray(reference_scales, float)
    if not np.isfinite(raw).all() or reference_scales.shape != (3,):
        raise ValueError("Invalid raw contribution or reference scales")
    if not np.isfinite(reference_scales).all() or np.any(reference_scales < 0):
        raise ValueError("Invalid training reference scale")
    weights = np.zeros(len(raw), float)
    for role in range(3):
        idx = np.flatnonzero(roles == role)
        amplitude = np.maximum(sign * raw[idx], 0)
        scale = reference_scales[role]
        if scale == 0:
            if np.any(raw[idx] != 0):
                raise ValueError("Nonzero contribution in role unsupported by training reference")
            continue
        weights[idx] = amplitude / (amplitude + scale)
    return (weights, reference_scales.copy())


class ContinuousKernel:
    def __init__(self, xy, components, bandwidths, max_grid_cells=2000000):
        self.xy = np.asarray(xy, float)
        self.components = np.asarray(components)
        self.bandwidths = tuple(bandwidths)
        self.groups = []
        for comp in np.unique(components):
            idx = np.flatnonzero(components == comp)
            points = self.xy[idx]
            offset = points.min(axis=0)
            integer = np.all(points == np.rint(points))
            extent = np.rint(points.max(axis=0) - offset).astype(int) + 1
            grid_ok = integer and int(extent[0]) * int(extent[1]) <= max_grid_cells
            group = dict(idx=idx, points=points, fft=grid_ok, kernels={}, den={})
            if grid_ok:
                ij = np.rint(points - offset).astype(int)
                group.update(ij=ij, extent=tuple(extent))
                counts = np.zeros(tuple(extent), float)
                np.add.at(counts, (ij[:, 0], ij[:, 1]), 1)
                rr = np.arange(-(extent[0] - 1), extent[0], dtype=float)
                cc = np.arange(-(extent[1] - 1), extent[1], dtype=float)
                squared = rr[:, None] ** 2 + cc[None, :] ** 2
                for h in bandwidths:
                    kernel = np.exp(-squared / (2 * h * h))
                    denominator = fftconvolve(counts, kernel, mode="same")[ij[:, 0], ij[:, 1]]
                    if np.any(denominator <= 0):
                        raise ValueError("Nonpositive tissue kernel denominator")
                    group["kernels"][h] = kernel
                    group["den"][h] = denominator
            self.groups.append(group)

    def smooth(self, values, h):
        values = np.asarray(values, float)
        if values.ndim == 1:
            values = values[:, None]
        if len(values) != len(self.xy) or not np.isfinite(values).all():
            raise ValueError("Invalid kernel values")
        out = np.zeros_like(values)
        for group in self.groups:
            idx = group["idx"]
            if group["fft"]:
                ij = group["ij"]
                for channel in range(values.shape[1]):
                    grid = np.zeros(group["extent"], float)
                    np.add.at(grid, (ij[:, 0], ij[:, 1]), values[idx, channel])
                    num = fftconvolve(grid, group["kernels"][h], mode="same")[ij[:, 0], ij[:, 1]]
                    out[idx, channel] = np.clip(num / group["den"][h], 0, 1)
            else:
                points = group["points"]
                for start in range(0, len(idx), 128):
                    query = points[start : start + 128]
                    num = np.zeros((len(query), values.shape[1]))
                    den = np.zeros(len(query))
                    for target in range(0, len(idx), 2048):
                        d2 = cdist(query, points[target : target + 2048], metric="sqeuclidean")
                        kernel = np.exp(-d2 / (2 * h * h))
                        num += kernel @ values[idx[target : target + 2048]]
                        den += kernel.sum(axis=1)
                    out[idx[start : start + len(query)]] = np.clip(num / den[:, None], 0, 1)
        return out


def component_stats(mask, edges, faces):
    idx = np.flatnonzero(mask)
    if not len(idx):
        return dict(
            n_vertices=0, n_edges=0, n_faces=0, h0_components=0, largest_component_fraction=0.0
        )
    ee = edges.T[mask[edges[0]] & mask[edges[1]]]
    ff = faces.T[np.all(mask[faces], axis=0)]
    local = np.full(len(mask), -1, int)
    local[idx] = np.arange(len(idx))
    if len(ee):
        (a, b) = (local[ee[:, 0]], local[ee[:, 1]])
        mat = coo_matrix(
            (np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=(len(idx), len(idx))
        ).tocsr()
        (ncomp, lab) = connected_components(mat, directed=False)
        largest = np.bincount(lab).max() / len(idx)
    else:
        (ncomp, largest) = (len(idx), 1 / len(idx))
    return dict(
        n_vertices=int(len(idx)),
        n_edges=int(len(ee)),
        n_faces=int(len(ff)),
        h0_components=int(ncomp),
        largest_component_fraction=float(largest),
    )


def checked_ph(score, mask, edges, faces):
    (summary, detail) = persistence_h0_h1(score, mask, edges, faces)
    euler = (
        detail["h0_essential"]
        - detail["h1_essential"]
        + detail.get("h2_births", 0)
        - detail["n_vertices"]
        + detail["n_edges"]
        - detail["n_faces"]
    )
    if euler != 0 or detail.get("h2_births", 0) != 0:
        raise ValueError("PH H2/Euler check failed")
    return (summary, detail)


def integrated_betti(score, mask, edges, faces, summary):
    idx = np.flatnonzero(mask)
    if not len(idx):
        return (np.array([np.nan, np.nan]), np.array([np.nan, np.nan]))
    ee = edges.T[mask[edges[0]] & mask[edges[1]]]
    ff = faces.T[np.all(mask[faces], axis=0)]
    local = np.full(len(mask), -1, int)
    local[idx] = np.arange(len(idx))
    if len(ee):
        (a, b) = (local[ee[:, 0]], local[ee[:, 1]])
        matrix = coo_matrix(
            (np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=(len(idx), len(idx))
        ).tocsr()
        (_, labels) = connected_components(matrix, directed=False)
    else:
        labels = np.arange(len(idx))
    maxima = np.zeros(int(labels.max()) + 1)
    np.maximum.at(maxima, labels, score[idx])
    essential0 = maxima.sum()
    area0 = summary[0, 2] + essential0
    euler_area = score[idx].sum()
    if len(ee):
        euler_area -= np.min(score[ee], axis=1).sum()
    if len(ff):
        euler_area += np.min(score[ff], axis=1).sum()
    area1 = area0 - euler_area
    essential1 = area1 - summary[1, 2]
    if area1 < -1e-09 or essential1 < -1e-09:
        raise ValueError("Integrated Betti/Euler identity failed")
    return (np.array([area0, max(area1, 0)]), np.array([essential0, max(essential1, 0)]))


def compute(
    shape,
    raw,
    roles,
    xy,
    edges,
    faces,
    pceps,
    c1_grid,
    bandwidths,
    score_grid,
    curve_pceps=None,
    reference_scales=None,
):
    roles = np.asarray(roles)
    if reference_scales is None or np.asarray(reference_scales).shape != (len(pceps), 3):
        raise ValueError("Frozen training reference scales [PCEP,role] required")
    (c1, c1_support) = topology_tensor(shape, roles, edges, faces)
    if np.any(c1_support[..., 5:7] != 0):
        raise ValueError("C1 H2/Euler gate failed")
    components = physical_components(len(roles), edges)
    kernel = ContinuousKernel(xy, components, bandwidths)
    curves = set(pceps if curve_pceps is None else curve_pceps)
    (c1_features, c2_features, baselines) = ({}, {}, {})
    (c1_curves, c1_intervals, c2_summaries, c2_curves, c2_intervals) = ([], [], [], [], [])
    scores = np.full((len(pceps), 3, 2, len(bandwidths), len(roles)), np.nan)
    weights_export = np.zeros((len(pceps), 2, len(roles)))
    role_scales = np.zeros((len(pceps), 3))
    for j, pcep in enumerate(pceps):
        print(f"CONTINUOUS_FIELD {pcep}", flush=True)
        for role in range(3):
            for si, sign in enumerate(SIGNS):
                for dim in range(2):
                    for ti, metric in enumerate(SUMMARY_NAMES):
                        c1_features[
                            f"{pcep}__{ROLES[role]}__{SIGN_NAMES[si]}__H{dim}__{metric}"
                        ] = float(c1[j, role, si, dim, ti])
                if pcep in curves:
                    for q in c1_grid:
                        mask = (
                            (roles == role) & (sign * shape[:, j] > 0) & (sign * shape[:, j] >= q)
                        )
                        c1_curves.append(
                            dict(
                                pcep=pcep,
                                role=ROLES[role],
                                sign=SIGN_NAMES[si],
                                q=float(q),
                                **component_stats(mask, edges, faces),
                            )
                        )
                    mask = (roles == role) & (sign * shape[:, j] > 0)
                    (_, detail) = checked_ph(sign * shape[:, j], mask, edges, faces)
                    for dim in range(2):
                        for birth, death in detail[f"h{dim}_intervals"]:
                            c1_intervals.append(
                                dict(
                                    pcep=pcep,
                                    role=ROLES[role],
                                    sign=SIGN_NAMES[si],
                                    homology=f"H{dim}",
                                    birth_strength=float(-birth),
                                    death_strength=float(-death),
                                    persistence=float(death - birth),
                                )
                            )
        for si, sign in enumerate(SIGNS):
            (weights, scale) = continuous_weights(raw[:, j], roles, sign, reference_scales[j])
            weights_export[j, si] = weights
            role_scales[j] = scale
            for role in range(3):
                amplitude = np.maximum(sign * raw[roles == role, j], 0)
                prefix = f"{pcep}__{ROLES[role]}__{SIGN_NAMES[si]}"
                baselines[prefix + "__raw_amplitude_sum"] = float(amplitude.sum())
                baselines[prefix + "__raw_amplitude_mean"] = (
                    float(amplitude.mean()) if len(amplitude) else np.nan
                )
                baselines[prefix + "__raw_role_rms_scale"] = float(scale[role])
            weighted_roles = np.column_stack([weights * (roles == r) for r in range(3)])
            for hi, h in enumerate(bandwidths):
                potentials = kernel.smooth(weighted_roles, h)
                for pi, (a, b) in enumerate(ROLE_PAIRS):
                    paired_components = np.intersect1d(
                        np.unique(components[roles == a]), np.unique(components[roles == b])
                    )
                    paired = np.isin(components, paired_components)
                    joint_mask = paired & ((roles == a) | (roles == b))
                    score = np.zeros(len(roles))
                    score[roles == a] = weights[roles == a] * potentials[roles == a, b]
                    score[roles == b] = weights[roles == b] * potentials[roles == b, a]
                    scores[j, pi, si, hi, joint_mask] = score[joint_mask]
                    pair = f"{ROLES[a]}_{ROLES[b]}"
                    prefix = f"{pcep}__{pair}__{SIGN_NAMES[si]}__gaussian_h{h:g}"
                    direction_summaries = []
                    direction_areas = []
                    direction_essential = []
                    for label, mask in (
                        (f"{ROLES[a]}_to_{ROLES[b]}", paired & (roles == a)),
                        (f"{ROLES[b]}_to_{ROLES[a]}", paired & (roles == b)),
                        ("joint", joint_mask),
                    ):
                        defined = bool(mask.any())
                        if defined:
                            (summary, detail) = checked_ph(score, mask, edges, faces)
                            (areas, essential_births) = integrated_betti(
                                score, mask, edges, faces, summary
                            )
                        else:
                            summary = np.full((2, len(SUMMARY_NAMES)), np.nan)
                            detail = dict(
                                n_vertices=0,
                                n_edges=0,
                                n_faces=0,
                                h2_births=0,
                                h0_intervals=[],
                                h1_intervals=[],
                            )
                            areas = np.full(2, np.nan)
                            essential_births = np.full(2, np.nan)
                        if label != "joint":
                            direction_summaries.append(summary)
                            direction_areas.append(areas)
                            direction_essential.append(essential_births)
                        channel = dict(
                            pcep=pcep,
                            role_pair=pair,
                            sign=SIGN_NAMES[si],
                            bandwidth=float(h),
                            channel=label,
                            defined=defined,
                        )
                        for dim in range(2):
                            c2_summaries.append(
                                dict(
                                    **channel,
                                    homology=f"H{dim}",
                                    **{
                                        metric: float(summary[dim, ti])
                                        for (ti, metric) in enumerate(SUMMARY_NAMES)
                                    },
                                    complex_vertices=detail["n_vertices"],
                                    complex_edges=detail["n_edges"],
                                    complex_faces=detail["n_faces"],
                                )
                            )
                            for ti, metric in enumerate(SELECTED_SUMMARY_NAMES):
                                if metric != "essential_count":
                                    c2_features[f"{prefix}__{label}__H{dim}__{metric}"] = float(
                                        summary[dim, SELECTED_SUMMARY_INDEX[ti]]
                                    )
                            c2_features[f"{prefix}__{label}__H{dim}__betti_score_area"] = float(
                                areas[dim]
                            )
                            c2_features[f"{prefix}__{label}__H{dim}__essential_birth_score_sum"] = (
                                float(essential_births[dim])
                            )
                            if pcep in curves:
                                for birth, death in detail[f"h{dim}_intervals"]:
                                    c2_intervals.append(
                                        dict(
                                            **channel,
                                            homology=f"H{dim}",
                                            birth_score=float(-birth),
                                            death_score=float(-death),
                                            persistence=float(death - birth),
                                        )
                                    )
                        values = score[mask]
                        baselines[f"{prefix}__{label}__defined"] = float(defined)
                        baselines[f"{prefix}__{label}__mean_coupling"] = (
                            float(values.mean()) if defined else np.nan
                        )
                        baselines[f"{prefix}__{label}__max_coupling"] = (
                            float(values.max()) if defined else np.nan
                        )
                        baselines[f"{prefix}__{label}__nonzero_fraction"] = (
                            float(np.mean(values > 0)) if defined else np.nan
                        )
                        baselines[f"{prefix}__{label}__n_vertices"] = int(mask.sum())
                        if pcep in curves:
                            for threshold in score_grid:
                                entered = mask & (score >= threshold)
                                stats = component_stats(entered, edges, faces)
                                stats["h1_components"] = (
                                    stats["n_edges"]
                                    - stats["n_vertices"]
                                    + stats["h0_components"]
                                    - stats["n_faces"]
                                )
                                if stats["h1_components"] < 0:
                                    raise ValueError("Curve Euler check failed")
                                c2_curves.append(
                                    dict(
                                        **channel,
                                        score_threshold=float(threshold),
                                        entered_raw_amplitude=float(
                                            np.maximum(sign * raw[entered, j], 0).sum()
                                        ),
                                        **stats,
                                    )
                                )
                    for label, summary in (
                        ("direction_mean", np.mean(direction_summaries, axis=0)),
                        (
                            "direction_absdiff",
                            np.abs(direction_summaries[0] - direction_summaries[1]),
                        ),
                    ):
                        for dim in range(2):
                            for ti, metric in enumerate(SELECTED_SUMMARY_NAMES):
                                if metric != "essential_count":
                                    c2_features[f"{prefix}__{label}__H{dim}__{metric}"] = float(
                                        summary[dim, SELECTED_SUMMARY_INDEX[ti]]
                                    )
                    for label, area, essential in (
                        (
                            "direction_mean",
                            np.mean(direction_areas, axis=0),
                            np.mean(direction_essential, axis=0),
                        ),
                        (
                            "direction_absdiff",
                            np.abs(direction_areas[0] - direction_areas[1]),
                            np.abs(direction_essential[0] - direction_essential[1]),
                        ),
                    ):
                        for dim in range(2):
                            c2_features[f"{prefix}__{label}__H{dim}__betti_score_area"] = float(
                                area[dim]
                            )
                            c2_features[f"{prefix}__{label}__H{dim}__essential_birth_score_sum"] = (
                                float(essential[dim])
                            )
    relations = compute_relations(
        scores,
        roles,
        edges,
        faces,
        components,
        pceps,
        bandwidths,
        score_grid,
        ROLE_PAIRS,
        ROLES,
        curve_pceps,
    )
    return dict(
        **relations,
        c1_features=c1_features,
        c2_features=c2_features,
        baseline_features=baselines,
        c1_summary=c1,
        c1_support=c1_support,
        c1_curves=c1_curves,
        c1_intervals=c1_intervals,
        c2_summaries=c2_summaries,
        c2_curves=c2_curves,
        c2_intervals=c2_intervals,
        coupled_scores=scores,
        continuous_weights=weights_export,
        role_rms_scales=role_scales,
    )
