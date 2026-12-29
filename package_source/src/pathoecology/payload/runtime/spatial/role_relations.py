from __future__ import annotations

import numpy as np


class VertexUnion:
    def __init__(self, n):
        self.parent = np.full(n, -1, dtype=int)
        self.size = np.zeros(n, dtype=int)
        self.bits = np.zeros(n, dtype=int)
        self.components = 0
        self.coverage = np.zeros(2, dtype=int)
        self.mixed = 0

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return int(x)

    def contribution(self, bits, change):
        self.coverage[0] += change * bool(bits & 1)
        self.coverage[1] += change * bool(bits & 2)
        self.mixed += change * (bits == 3)

    def add(self, x, role):
        self.parent[x] = x
        self.size[x] = 1
        self.bits[x] = 1 << int(role)
        self.components += 1
        self.contribution(self.bits[x], 1)

    def union(self, a, b):
        (a, b) = (self.find(a), self.find(b))
        if a == b:
            return
        if self.size[a] < self.size[b]:
            (a, b) = (b, a)
        self.contribution(self.bits[a], -1)
        self.contribution(self.bits[b], -1)
        self.parent[b] = a
        self.size[a] += self.size[b]
        self.bits[a] |= self.bits[b]
        self.contribution(self.bits[a], 1)
        self.components -= 1


class FaceUnion:
    def __init__(self, geometry, edge_in_l, face_in_l):
        self.geometry = geometry
        self.relative_edge = ~edge_in_l
        self.face_in_l = face_in_l
        n = len(geometry.faces)
        self.parent = np.full(n, -1, dtype=int)
        self.size = np.zeros(n, dtype=int)
        self.open = np.zeros(n, dtype=int)
        self.closed = 0

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return int(x)

    def add(self, f):
        if self.face_in_l[f]:
            return
        boundary = [e for e in self.geometry.face_edges[f] if self.relative_edge[e]]
        self.parent[f] = f
        self.size[f] = 1
        self.open[f] = len(boundary)
        self.closed += int(not boundary)
        for e in boundary:
            other = self.geometry.other_face(e, f)
            if other < 0 or self.parent[other] < 0:
                continue
            (a, b) = (self.find(f), self.find(other))
            self.closed -= int(self.open[a] == 0)
            if a != b:
                self.closed -= int(self.open[b] == 0)
                if self.size[a] < self.size[b]:
                    (a, b) = (b, a)
                self.parent[b] = a
                self.size[a] += self.size[b]
                self.open[a] += self.open[b]
            self.open[a] -= 2
            if self.open[a] < 0:
                raise ValueError("Relative face boundary became negative")
            self.closed += int(self.open[a] == 0)


class PairGeometry:
    def __init__(self, roles, mask, edges, faces, role_a, role_b):
        self.vertices = np.flatnonzero(mask)
        local = np.full(len(roles), -1, dtype=int)
        local[self.vertices] = np.arange(len(self.vertices))
        self.roles = (np.asarray(roles)[self.vertices] == role_b).astype(int)
        if not np.all(np.isin(np.asarray(roles)[self.vertices], [role_a, role_b])):
            raise ValueError("Unexpected role in pair geometry")
        self.edges = local[edges[:, np.all(mask[edges], axis=0)].T]
        self.faces = local[faces[:, np.all(mask[faces], axis=0)].T]
        self.edge_role = np.where(
            self.roles[self.edges[:, 0]] == self.roles[self.edges[:, 1]],
            self.roles[self.edges[:, 0]],
            -1,
        )
        self.face_role = np.where(
            np.all(self.roles[self.faces] == self.roles[self.faces[:, :1]], axis=1),
            self.roles[self.faces[:, 0]],
            -1,
        )
        edge_ids = {tuple(sorted(e)): i for (i, e) in enumerate(self.edges.tolist())}
        if len(edge_ids) != len(self.edges):
            raise ValueError("Duplicate physical edges")
        self.face_edges = np.empty((len(self.faces), 3), dtype=int)
        incident = [[] for _ in self.edges]
        seen = set()
        for f, (a, b, c) in enumerate(self.faces):
            key = tuple(sorted((int(a), int(b), int(c))))
            if len(set(key)) != 3 or key in seen:
                raise ValueError("Degenerate or duplicate physical face")
            seen.add(key)
            for j, edge in enumerate(((a, b), (a, c), (b, c))):
                e = edge_ids[tuple(sorted(edge))]
                self.face_edges[f, j] = e
                incident[e].append(f)
                if len(incident[e]) > 2:
                    raise ValueError("Role-map algorithm requires <=2 faces per edge")
        self.incident = np.full((len(self.edges), 2), -1, dtype=int)
        for e, fs in enumerate(incident):
            self.incident[e, : len(fs)] = fs
        audit = FaceUnion(self, np.zeros(len(self.edges), bool), np.zeros(len(self.faces), bool))
        for f in range(len(self.faces)):
            audit.add(f)
        if audit.closed:
            raise ValueError("Role-map algorithm requires H2(K)=0")

    def other_face(self, e, f):
        (a, b) = self.incident[e]
        return int(b if a == f else a)


MAP_NAMES = ("role_a", "role_b", "mono_union")
METRIC_NAMES = (
    "cross_role_required_H1",
    "single_role_supported_H1",
    "cross_role_H0_merge",
    "role_a_H1_filled",
    "role_b_H1_filled",
    "role_a_H0_joined",
    "role_b_H0_joined",
    "mixed_H0_components",
)


def relation_sweep(score, geometry, score_grid):
    values = np.asarray(score, float)[geometry.vertices]
    if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1):
        raise ValueError("Relation field must be finite in [0,1]")
    grid = np.asarray(score_grid, float)
    if np.any(~np.isfinite(grid)) or np.any(grid < 0) or np.any(grid > 1):
        raise ValueError("Invalid relation plotting grid")
    curves = []
    (nv, ne, nf) = (len(values), len(geometry.edges), len(geometry.faces))
    if not nv:
        return dict(areas=np.full(8, np.nan), peaks=np.full(8, np.nan), curves=[])
    vertex_order = np.argsort(-values, kind="stable")
    edge_scores = np.min(values[geometry.edges], axis=1)
    face_scores = np.min(values[geometry.faces], axis=1)
    edge_order = np.argsort(-edge_scores, kind="stable")
    face_order = np.argsort(-face_scores, kind="stable")
    (joint, mono) = (VertexUnion(nv), VertexUnion(nv))
    trackers = [
        FaceUnion(geometry, geometry.edge_role == r, geometry.face_role == r) for r in (0, 1)
    ]
    trackers.append(FaceUnion(geometry, geometry.edge_role >= 0, geometry.face_role >= 0))
    (nvr, ner, nfr) = (np.zeros(2, int), np.zeros(2, int), np.zeros(2, int))
    (areas, peaks) = (np.zeros(8), np.zeros(8))
    rank = np.zeros((3, 2, 5), dtype=int)
    metrics = np.zeros(8, dtype=int)
    pi = ei = fi = 0
    active_v = active_e = active_f = cross_edges = 0
    sorted_grid = sorted(enumerate(grid), key=lambda x: -x[1])
    gi = 0

    def save(threshold):
        for mi, name in enumerate(MAP_NAMES):
            for dim in range(2):
                (d, k, ker, im, cok) = rank[mi, dim]
                curves.append(
                    dict(
                        score_threshold=float(threshold),
                        map=name,
                        homology=f"H{dim}",
                        domain_betti=int(d),
                        joint_betti=int(k),
                        kernel_rank=int(ker),
                        image_rank=int(im),
                        cokernel_rank=int(cok),
                        mixed_components=int(joint.mixed),
                        active_vertices=active_v,
                        active_edges=active_e,
                        active_faces=active_f,
                        cross_role_edges=cross_edges,
                        terminal_geometry_qc=bool(threshold == 0),
                    )
                )

    previous = 1.0
    while pi < nv:
        threshold = float(values[vertex_order[pi]])
        areas += metrics * (previous - threshold)
        while gi < len(sorted_grid) and sorted_grid[gi][1] > threshold:
            save(sorted_grid[gi][1])
            gi += 1
        end = pi + 1
        while end < nv and values[vertex_order[end]] == threshold:
            end += 1
        for v in vertex_order[pi:end]:
            r = int(geometry.roles[v])
            joint.add(v, r)
            mono.add(v, r)
            nvr[r] += 1
        active_v += end - pi
        pi = end
        while ei < ne and edge_scores[edge_order[ei]] >= threshold:
            e = edge_order[ei]
            (a, b) = geometry.edges[e]
            joint.union(a, b)
            r = int(geometry.edge_role[e])
            if r >= 0:
                mono.union(a, b)
                ner[r] += 1
            else:
                cross_edges += 1
            active_e += 1
            ei += 1
        while fi < nf and face_scores[face_order[fi]] >= threshold:
            f = face_order[fi]
            for tracker in trackers:
                tracker.add(f)
            r = int(geometry.face_role[f])
            if r >= 0:
                nfr[r] += 1
            active_f += 1
            fi += 1
        beta0k = joint.components
        beta1k = active_e - active_v + beta0k - active_f
        beta0r = mono.coverage
        beta1r = ner - nvr + beta0r - nfr
        for mi in range(3):
            d0 = int(beta0r[mi]) if mi < 2 else mono.components
            im0 = int(joint.coverage[mi]) if mi < 2 else beta0k
            d1 = int(beta1r[mi]) if mi < 2 else int(beta1r.sum())
            ker1 = trackers[mi].closed
            im1 = d1 - ker1
            rank[mi, 0] = [d0, beta0k, d0 - im0, im0, beta0k - im0]
            rank[mi, 1] = [d1, beta1k, ker1, im1, beta1k - im1]
        if np.any(rank < 0):
            raise ValueError("Negative homology-map rank")
        metrics[:] = [
            rank[2, 1, 4],
            rank[2, 1, 3],
            rank[2, 0, 2],
            rank[0, 1, 2],
            rank[1, 1, 2],
            rank[0, 0, 2],
            rank[1, 0, 2],
            joint.mixed,
        ]
        if threshold > 0:
            peaks = np.maximum(peaks, metrics)
        while gi < len(sorted_grid) and sorted_grid[gi][1] == threshold:
            save(threshold)
            gi += 1
        previous = threshold
    areas += metrics * previous
    while gi < len(sorted_grid):
        save(sorted_grid[gi][1])
        gi += 1
    return dict(areas=areas, peaks=peaks, curves=curves)


def compute_relations(
    scores,
    roles,
    edges,
    faces,
    components,
    pceps,
    bandwidths,
    score_grid,
    pairs,
    role_names,
    curve_pceps=None,
):
    (curves, summaries, features) = ([], [], {})
    if np.shape(scores) != (len(pceps), len(pairs), 2, len(bandwidths), len(roles)):
        raise ValueError("Unexpected coupled-field tensor axes")
    curve_pceps = set(pceps if curve_pceps is None else curve_pceps)
    geometry = []
    for a, b in pairs:
        common = np.intersect1d(
            np.unique(components[roles == a]), np.unique(components[roles == b])
        )
        mask = np.isin(components, common) & ((roles == a) | (roles == b))
        geometry.append(PairGeometry(roles, mask, edges, faces, a, b))
    for j, pcep in enumerate(pceps):
        for pi, (a, b) in enumerate(pairs):
            pair = f"{role_names[a]}_{role_names[b]}"
            for si, sign in enumerate(("positive", "negative")):
                for hi, h in enumerate(bandwidths):
                    defined = bool(len(geometry[pi].vertices))
                    field = np.zeros(len(roles))
                    field[geometry[pi].vertices] = scores[j, pi, si, hi, geometry[pi].vertices]
                    result = relation_sweep(
                        field, geometry[pi], score_grid if pcep in curve_pceps else []
                    )
                    meta = dict(
                        pcep=pcep,
                        role_pair=pair,
                        sign=sign,
                        bandwidth=float(h),
                        defined=defined,
                        face_based=bool(len(geometry[pi].faces)),
                    )
                    prefix = f"{pcep}__{pair}__{sign}__gaussian_h{h:g}"
                    for mi, name in enumerate(METRIC_NAMES):
                        (area, peak) = (float(result["areas"][mi]), float(result["peaks"][mi]))
                        features[f"{prefix}__{name}__rank_score_area"] = area
                        features[f"{prefix}__{name}__peak_positive_score_rank"] = peak
                        summaries.append(
                            dict(
                                **meta,
                                metric=name,
                                rank_score_area=area,
                                peak_positive_score_rank=peak,
                            )
                        )
                    for row in result["curves"]:
                        row["map"] = {
                            "role_a": f"{role_names[a]}_to_joint",
                            "role_b": f"{role_names[b]}_to_joint",
                            "mono_union": "mono_union_to_joint",
                        }[row["map"]]
                        curves.append(dict(**meta, **row))
    return dict(c3_features=features, c3_summaries=summaries, c3_curves=curves)
