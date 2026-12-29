from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd

ROLE_TUMOR = "tumor"
ROLE_STROMA = "stroma"
ROLE_TIL = "til_rich"
ROLE_NECROSIS = "necrosis"
ROLE_ADIPOSE = "adipose"
ROLE_OTHER = "other"
ROLE_UNKNOWN = "unknown"


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except Exception:
        return default
    if out != out:
        return default
    return out


def _clean_role_label(label: str) -> str:
    text = str(label or "").strip().lower()
    if not text:
        return ROLE_UNKNOWN
    if "lymph" in text or "immune" in text or "til" in text:
        return ROLE_TIL
    if "tumor" in text or "epithelium" in text:
        return ROLE_TUMOR
    if "stroma" in text or "fibro" in text:
        return ROLE_STROMA
    if "necro" in text:
        return ROLE_NECROSIS
    if "adipose" in text or "fat" in text:
        return ROLE_ADIPOSE
    return ROLE_OTHER


def region_role(region: Dict[str, Any]) -> str:
    explicit = str(region.get("role") or region.get("region_role") or "").strip()
    if explicit:
        return _clean_role_label(explicit)
    morph = region.get("top_morphologies")
    if not isinstance(morph, list) or not morph:
        return ROLE_UNKNOWN
    top = morph[0]
    if not isinstance(top, dict):
        return ROLE_UNKNOWN
    label = str(top.get("label") or top.get("id") or top.get("name") or "").strip()
    return _clean_role_label(label)


def dominant_axis(region: Dict[str, Any]) -> Tuple[str, float]:
    axes = region.get("top_axes")
    if not isinstance(axes, list) or not axes:
        return ("", 0.0)
    top = axes[0]
    if not isinstance(top, dict):
        return ("", 0.0)
    axis_id = str(top.get("id") or top.get("axis_id") or top.get("label") or "").strip()
    score = _safe_float(top.get("score"), 0.0)
    return (axis_id, score)


def region_weight(region: Dict[str, Any]) -> float:
    sal = max(_safe_float(region.get("saliency"), 0.0), 0.0)
    sig = bool(region.get("hotspot_significant", 0))
    sig_weight = 1.25 if sig else 1.0
    patch_count = max(_safe_float(region.get("support_patch_count"), 1.0), 1.0)
    return sal * sig_weight * math.sqrt(patch_count)


def _entropy_from_counter(counter: Counter[str]) -> float:
    total = sum(counter.values())
    if total <= 0:
        return 0.0
    ent = 0.0
    for count in counter.values():
        p = float(count) / float(total)
        if p > 0:
            ent -= p * math.log(p + 1e-12)
    return float(ent)


def build_axis_field_rows(
    regions: Iterable[Dict[str, Any]], top_k_axes: int = 12
) -> List[Dict[str, Any]]:
    per_sample_axis: Dict[str, Dict[str, Dict[str, float]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(float))
    )
    sample_region_count: Counter[str] = Counter()
    sample_primary_count: Dict[str, Counter[str]] = defaultdict(Counter)
    for region in regions:
        sample_id = str(region.get("sample_id") or "").strip()
        if not sample_id:
            continue
        sample_region_count[sample_id] += 1
        role = region_role(region)
        weight = region_weight(region)
        saliency = max(_safe_float(region.get("saliency"), 0.0), 0.0)
        routing_priority = max(_safe_float(region.get("routing_priority"), 0.0), 0.0)
        hotspot = 1.0 if bool(region.get("hotspot_significant", 0)) else 0.0
        axes = region.get("top_axes")
        if not isinstance(axes, list):
            continue
        for rank, axis in enumerate(axes):
            if not isinstance(axis, dict):
                continue
            axis_id = str(axis.get("id") or axis.get("axis_id") or axis.get("label") or "").strip()
            if not axis_id:
                continue
            axis_score = max(_safe_float(axis.get("score"), 0.0), 0.0)
            row = per_sample_axis[sample_id][axis_id]
            contrib = weight * axis_score
            row["field_burden"] += contrib
            row["saliency_sum"] += saliency
            row["routing_priority_sum"] += routing_priority
            row["hotspot_count"] += hotspot
            row["support_region_count"] += 1.0
            if rank == 0:
                sample_primary_count[sample_id][axis_id] += 1
                row[f"role_{role}_count"] += 1.0
    out: List[Dict[str, Any]] = []
    for sample_id, axis_map in per_sample_axis.items():
        total_regions = max(sample_region_count[sample_id], 1)
        rows: List[Dict[str, Any]] = []
        for axis_id, agg in axis_map.items():
            support_regions = max(int(agg.get("support_region_count", 0.0)), 1)
            primary_count = int(sample_primary_count[sample_id].get(axis_id, 0))
            rows.append(
                {
                    "sample_id": sample_id,
                    "axis_id": axis_id,
                    "field_burden": float(agg.get("field_burden", 0.0)),
                    "mean_saliency": float(agg.get("saliency_sum", 0.0) / support_regions),
                    "mean_routing_priority": float(
                        agg.get("routing_priority_sum", 0.0) / support_regions
                    ),
                    "support_region_count": support_regions,
                    "primary_region_count": primary_count,
                    "primary_region_fraction": float(primary_count / total_regions),
                    "hotspot_fraction": float(agg.get("hotspot_count", 0.0) / support_regions),
                    "role_tumor_count": int(agg.get(f"role_{ROLE_TUMOR}_count", 0.0)),
                    "role_til_count": int(agg.get(f"role_{ROLE_TIL}_count", 0.0)),
                    "role_stroma_count": int(agg.get(f"role_{ROLE_STROMA}_count", 0.0)),
                    "role_necrosis_count": int(agg.get(f"role_{ROLE_NECROSIS}_count", 0.0)),
                    "role_adipose_count": int(agg.get(f"role_{ROLE_ADIPOSE}_count", 0.0)),
                }
            )
        rows.sort(
            key=lambda x: (float(x["field_burden"]), float(x["primary_region_fraction"])),
            reverse=True,
        )
        out.extend(rows[:top_k_axes])
    return out


def build_ecology_motif_rows(
    regions: Iterable[Dict[str, Any]],
    edges: Iterable[Dict[str, Any]],
    max_neighbors: int = 6,
    top_k_motifs: int = 16,
) -> List[Dict[str, Any]]:
    regions_by_sample: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for region in regions:
        sample_id = str(region.get("sample_id") or "").strip()
        region_id = str(region.get("region_id") or "").strip()
        if sample_id and region_id:
            regions_by_sample[sample_id][region_id] = region
    edge_lists: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for edge in edges:
        sample_id = str(edge.get("sample_id") or "").strip()
        src_id = str(edge.get("src_region_id") or "").strip()
        if sample_id and src_id:
            edge_lists[sample_id][src_id].append(edge)
    motif_agg: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for sample_id, region_map in regions_by_sample.items():
        for region_id, region in region_map.items():
            center_role = region_role(region)
            (center_axis, _) = dominant_axis(region)
            neighbors = sorted(
                edge_lists.get(sample_id, {}).get(region_id, []),
                key=lambda row: _safe_float(row.get("edge_weight"), 0.0),
                reverse=True,
            )[:max_neighbors]
            if not neighbors:
                continue
            neighbor_role_counter: Counter[str] = Counter()
            neighbor_axis_counter: Counter[str] = Counter()
            interaction_counter: Counter[str] = Counter()
            weight_sum = 0.0
            signed_sum = 0.0
            excluded_sum = 0.0
            coloc_sum = 0.0
            compartment_sum = 0.0
            for edge in neighbors:
                dst_id = str(edge.get("dst_region_id") or "").strip()
                dst_region = region_map.get(dst_id)
                if dst_region is None:
                    continue
                edge_weight = max(_safe_float(edge.get("edge_weight"), 0.0), 0.0)
                signed = _safe_float(edge.get("signed_edge_weight"), 0.0)
                interaction = str(edge.get("interaction_type") or "diffuse").strip() or "diffuse"
                n_role = region_role(dst_region)
                (n_axis, _) = dominant_axis(dst_region)
                neighbor_role_counter[n_role] += 1
                if n_axis:
                    neighbor_axis_counter[n_axis] += 1
                interaction_counter[interaction] += 1
                weight_sum += edge_weight
                signed_sum += signed
                if interaction == "excluded":
                    excluded_sum += edge_weight
                elif interaction == "co_localized":
                    coloc_sum += edge_weight
                elif interaction == "compartmentalized":
                    compartment_sum += edge_weight
            if not neighbor_role_counter:
                continue
            top_roles = [role for (role, _) in neighbor_role_counter.most_common(2)]
            top_axes = [axis for (axis, _) in neighbor_axis_counter.most_common(2)]
            motif_type = f"{center_role}|{'+'.join(top_roles)}".replace(" ", "")
            motif_id = f"{motif_type}|{center_axis or 'axis_unknown'}"
            key = (sample_id, motif_id)
            if key not in motif_agg:
                motif_agg[key] = {
                    "sample_id": sample_id,
                    "motif_id": motif_id,
                    "motif_type": motif_type,
                    "center_role": center_role,
                    "dominant_axis_id": center_axis or "",
                    "neighbor_roles": top_roles,
                    "neighbor_axis_ids": top_axes,
                    "instance_count": 0,
                    "motif_score_sum": 0.0,
                    "signed_edge_sum": 0.0,
                    "co_localized_weight": 0.0,
                    "excluded_weight": 0.0,
                    "compartmentalized_weight": 0.0,
                    "interaction_type_counts": Counter(),
                }
            entry = motif_agg[key]
            saliency = max(_safe_float(region.get("saliency"), 0.0), 0.0)
            routing = max(_safe_float(region.get("routing_priority"), 0.0), 0.0)
            motif_score = saliency * (1.0 + routing) * (1.0 + max(weight_sum, 0.0))
            entry["instance_count"] += 1
            entry["motif_score_sum"] += motif_score
            entry["signed_edge_sum"] += signed_sum
            entry["co_localized_weight"] += coloc_sum
            entry["excluded_weight"] += excluded_sum
            entry["compartmentalized_weight"] += compartment_sum
            entry["interaction_type_counts"].update(interaction_counter)
    rows: List[Dict[str, Any]] = []
    for (_, _), entry in motif_agg.items():
        cnt = max(int(entry["instance_count"]), 1)
        interaction_counter = entry.pop("interaction_type_counts")
        total_weight = max(
            float(
                entry["co_localized_weight"]
                + entry["excluded_weight"]
                + entry["compartmentalized_weight"]
            ),
            1e-08,
        )
        rows.append(
            {
                **entry,
                "motif_score": float(entry["motif_score_sum"] / cnt),
                "mean_signed_edge": float(entry["signed_edge_sum"] / cnt),
                "co_localized_fraction": float(entry["co_localized_weight"] / total_weight),
                "excluded_fraction": float(entry["excluded_weight"] / total_weight),
                "compartmentalized_fraction": float(
                    entry["compartmentalized_weight"] / total_weight
                ),
                "interaction_type_counts": dict(interaction_counter),
            }
        )
    rows.sort(key=lambda x: (float(x["motif_score"]), int(x["instance_count"])), reverse=True)
    sample_counts: Dict[str, int] = defaultdict(int)
    filtered: List[Dict[str, Any]] = []
    for row in rows:
        sample_id = str(row["sample_id"])
        if sample_counts[sample_id] >= top_k_motifs:
            continue
        filtered.append(row)
        sample_counts[sample_id] += 1
    return filtered


def build_ecology_summary(
    regions: Iterable[Dict[str, Any]],
    edges: Iterable[Dict[str, Any]],
    motifs: Optional[Iterable[Dict[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    region_counter: Counter[str] = Counter()
    role_counter: Dict[str, Counter[str]] = defaultdict(Counter)
    interaction_counter: Dict[str, Counter[str]] = defaultdict(Counter)
    edge_counter: Counter[str] = Counter()
    motif_counter: Dict[str, Counter[str]] = defaultdict(Counter)
    interface_counter: Dict[str, Counter[str]] = defaultdict(Counter)
    region_lookup: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for region in regions:
        sample_id = str(region.get("sample_id") or "").strip()
        region_id = str(region.get("region_id") or "").strip()
        if not sample_id:
            continue
        region_counter[sample_id] += 1
        role_counter[sample_id][region_role(region)] += 1
        if region_id:
            region_lookup[sample_id, region_id] = region
    for edge in edges:
        sample_id = str(edge.get("sample_id") or "").strip()
        if not sample_id:
            continue
        edge_counter[sample_id] += 1
        interaction = str(edge.get("interaction_type") or "diffuse").strip() or "diffuse"
        interaction_counter[sample_id][interaction] += 1
        src = region_lookup.get((sample_id, str(edge.get("src_region_id") or "").strip()))
        dst = region_lookup.get((sample_id, str(edge.get("dst_region_id") or "").strip()))
        if src is None or dst is None:
            continue
        src_role = region_role(src)
        dst_role = region_role(dst)
        if {src_role, dst_role} == {ROLE_TUMOR, ROLE_TIL}:
            interface_counter[sample_id]["tumor_til"] += 1
        elif {src_role, dst_role} == {ROLE_TUMOR, ROLE_STROMA}:
            interface_counter[sample_id]["tumor_stroma"] += 1
        elif {src_role, dst_role} == {ROLE_TIL, ROLE_STROMA}:
            interface_counter[sample_id]["til_stroma"] += 1
    if motifs is not None:
        for motif in motifs:
            sample_id = str(motif.get("sample_id") or "").strip()
            motif_type = str(motif.get("motif_type") or motif.get("motif_id") or "").strip()
            if sample_id and motif_type:
                motif_counter[sample_id][motif_type] += int(motif.get("instance_count", 1) or 1)
    out: Dict[str, Dict[str, Any]] = {}
    sample_ids = set(region_counter) | set(edge_counter) | set(motif_counter)
    for sample_id in sample_ids:
        n_regions = int(region_counter.get(sample_id, 0))
        n_edges = int(edge_counter.get(sample_id, 0))
        roles = role_counter.get(sample_id, Counter())
        interactions = interaction_counter.get(sample_id, Counter())
        motifs_ctr = motif_counter.get(sample_id, Counter())
        interfaces = interface_counter.get(sample_id, Counter())
        interaction_total = max(sum(interactions.values()), 1)
        dominant_mode = interactions.most_common(1)[0][0] if interactions else "diffuse"
        out[sample_id] = {
            "n_regions": n_regions,
            "n_edges": n_edges,
            "role_counts": dict(roles),
            "role_diversity": _entropy_from_counter(roles),
            "interaction_type_counts": dict(interactions),
            "interaction_fractions": {
                name: float(count / interaction_total) for (name, count) in interactions.items()
            },
            "motif_counts": dict(motifs_ctr),
            "motif_diversity": _entropy_from_counter(motifs_ctr),
            "dominant_interaction_mode": dominant_mode,
            "interface_counts": dict(interfaces),
            "tumor_til_interface_fraction": float(
                interfaces.get("tumor_til", 0) / interaction_total
            ),
            "tumor_stroma_interface_fraction": float(
                interfaces.get("tumor_stroma", 0) / interaction_total
            ),
            "til_stroma_interface_fraction": float(
                interfaces.get("til_stroma", 0) / interaction_total
            ),
        }
    return out


def derive_spatial_ecology_tables(
    region_df: Optional[pd.DataFrame],
    edge_df: Optional[pd.DataFrame],
    *,
    top_k_axes: int = 12,
    max_neighbors: int = 6,
    top_k_motifs: int = 16,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if region_df is None or region_df.empty:
        return (pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    regions = region_df.to_dict("records")
    edges = edge_df.to_dict("records") if edge_df is not None and (not edge_df.empty) else []
    axis_rows = build_axis_field_rows(regions, top_k_axes=top_k_axes)
    motif_rows = build_ecology_motif_rows(
        regions, edges, max_neighbors=max_neighbors, top_k_motifs=top_k_motifs
    )
    summary_map = build_ecology_summary(regions, edges, motifs=motif_rows)
    summary_rows = [
        {"sample_id": sample_id, **payload} for (sample_id, payload) in summary_map.items()
    ]
    return (pd.DataFrame(axis_rows), pd.DataFrame(motif_rows), pd.DataFrame(summary_rows))
