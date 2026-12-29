from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def resolve_current_spatial_evidence(
    report,
    reasoning_state,
    *,
    selected_patch_index=None,
    limit=3,
    with_receipt=False,
    roles=None,
    exclude_roles=None,
    min_score=None,
    strict_min=False,
):
    import numpy as np

    source = report.get("spatial_evidence") or {}
    if source.get("kind") == "canonical_pathway_patch_scores":
        return resolve_canonical_pathway_spatial(
            source,
            reasoning_state,
            selected_patch_index=selected_patch_index,
            limit=limit,
            with_receipt=with_receipt,
            roles=roles,
            exclude_roles=exclude_roles,
            min_score=min_score,
            strict_min=strict_min,
        )
    requested_roles = sorted(roles or [])
    meta = {}

    def reply(records, status, *, entity="", matched_count=0, scope="", evidence_path=None):
        receipt = {
            "status": status,
            "entity": entity,
            "returned_count": len(records),
            "matched_count": int(matched_count),
            "truncated": len(records) < matched_count,
            "candidate_patch_count": meta.get("candidate_patch_count"),
            "eligible_patch_count": meta.get("eligible_patch_count"),
            "source": str(evidence_path or source.get("field_path") or ""),
            "score_definition": scope,
            "selection_rule": (
                "finite source rows ranked by existing support score; bounded examples; no new "
                "high-score threshold"
            ),
            "coordinate_unit": meta.get("coordinate_unit", source.get("coordinate_unit")),
            "patch_manifest_id": meta.get("patch_manifest_id"),
            "role_filter": requested_roles,
            "excluded_roles": sorted(exclude_roles or []),
            "minimum_score": min_score,
            "strict_minimum": strict_min,
            "complete_stored_record_query": limit is None,
            "full_high_support_selection_executed": False,
        }
        return {"records": records, "query_receipt": receipt} if with_receipt else records

    if not source.get("field_path"):
        return reply([], "source_unavailable")
    entities = reasoning_state.get("resolved_entities", [])
    named_terms = {str(e["value"]).casefold() for e in entities if e["type"] == "term"}
    named_pcep = {str(e["value"]) for e in entities if e["type"] == "pcep"}
    explicit_target = any((e["type"] in {"target", "drug"} for e in entities))
    candidate = reasoning_state.get("selected_candidates") or []
    if explicit_target:
        named_terms |= {str(r["term"]).casefold() for r in candidate if r.get("term")}
        if not named_terms:
            return reply([], "unsupported_or_unbound_spatial_subject")
    wanted_roles = set(requested_roles) | {str(e["value"]) for e in entities if e["type"] == "role"}
    with np.load(source["field_path"], allow_pickle=False) as f:
        ids = f["patch_index"].astype(int)
        (x, y) = (f["x"], f["y"])
        role_index = f["role_index"].astype(int)
        roles = f["role_names"].astype(str).tolist()
        pcs = f["pcep_ids"].astype(str).tolist()
        values = f["raw_signed_contribution"]
    import hashlib

    if len(set(map(int, ids))) != len(ids):
        raise ValueError("Duplicate patch identity in source manifest")
    if (
        not len(ids) == len(x) == len(y) == len(role_index)
        or not np.all(np.isfinite(x))
        or (not np.all(np.isfinite(y)))
    ):
        raise ValueError("Invalid patch coordinate manifest")
    digest = hashlib.sha256(str(source["field_path"]).encode())
    for arr in (ids, x, y, role_index):
        digest.update(np.ascontiguousarray(arr).tobytes())
    digest.update(json.dumps(roles, ensure_ascii=False).encode())
    meta["patch_manifest_id"] = digest.hexdigest()
    meta["candidate_patch_count"] = len(ids)
    valid = np.ones(len(ids), dtype=bool)
    if wanted_roles:
        valid &= np.array([0 <= i < len(roles) and roles[i] in wanted_roles for i in role_index])
    if exclude_roles:
        valid &= np.array(
            [not (0 <= i < len(roles) and roles[i] in exclude_roles) for i in role_index]
        )
    if selected_patch_index is not None:
        valid &= ids == int(selected_patch_index)
        if not valid.any():
            raise KeyError("Unknown current patch: " + str(selected_patch_index))
    meta["eligible_patch_count"] = int(valid.sum())
    score = None
    term_id = ""
    scope = "raw_signed_PCEP_contribution"
    evidence_path = source["field_path"]
    unit = source.get("coordinate_unit", "source_coordinates; WSI transform unverified")
    if named_terms:
        matching = [
            r
            for r in report["mechanism"]["formal_terms"]
            if str(r.get("term_id", "")).casefold() in named_terms
            or str(r.get("term_name", "")).casefold() in named_terms
        ]
        if len(matching) != 1:
            return reply([], "unsupported_or_unbound_spatial_subject")
        term_id = matching[0]["term_id"]
        graph_path = Path(source["graph_path"])
        if graph_path.suffix == ".npz":
            with np.load(graph_path, allow_pickle=False) as graph:
                patch_path = str(graph["patch_term_source_path"].item())
                unit = str(graph["coordinate_unit"].item())
                key = str(graph["patch_term_value_key"].item())
            with np.load(patch_path, allow_pickle=False) as patches:
                term_ids = patches["term_ids"].astype(str).tolist()
                if term_id not in term_ids:
                    return reply(
                        [],
                        "completed_no_match",
                        entity=term_id,
                        evidence_path=patch_path,
                        scope="term absent from queried patch term tensor",
                    )
                positions = {int(pid): i for (i, pid) in enumerate(patches["patch_index"])}
                matrix = patches[key]
                score = np.full(len(ids), np.nan)
                for i, pid in enumerate(ids):
                    j = positions.get(int(pid))
                    if j is not None:
                        if not np.allclose(
                            [x[i], y[i]], [patches["x"][j], patches["y"][j]], atol=1e-05
                        ):
                            raise ValueError(
                                "Current spatial source coordinates disagree for patch " + str(pid)
                            )
                        score[i] = matrix[j, term_ids.index(term_id)]
                evidence_path = patch_path
            scope = "source_patch_term_score"
        else:
            region_files = list(
                graph_path.parent.glob("sample_mechanism_spatial_regions_*.parquet")
            )
            support_files = list(
                graph_path.parent.glob("sample_mechanism_spatial_support_*.parquet")
            )
            if len(region_files) != 1 or len(support_files) != 1:
                return reply([], "source_unavailable", entity=term_id)
            regions = pd.read_parquet(
                region_files[0], filters=[("sample_id", "==", report["sample_id"])]
            )
            matching_regions = set()
            for row in regions.to_dict("records"):
                entries = row.get("top_terms", [])
                if isinstance(entries, str):
                    entries = json.loads(entries)
                if any(
                    (
                        str(r.get("term_id") or r.get("id") or r.get("term")) == term_id
                        for r in entries
                        if isinstance(r, dict)
                    )
                ):
                    matching_regions.add(str(row["region_id"]))
            if not matching_regions:
                return reply(
                    [],
                    "completed_no_match",
                    entity=term_id,
                    evidence_path=region_files[0],
                    scope=(
                        "no matching term in exported region/support records; not absence of "
                        "biological signal"
                    ),
                )
            support = pd.read_parquet(
                support_files[0], filters=[("sample_id", "==", report["sample_id"])]
            )
            support = support[support.region_id.astype(str).isin(matching_regions)]
            mapping = support.groupby("patch_index").support_weight.max().to_dict()
            score = np.array([mapping.get(int(pid), np.nan) for pid in ids])
            evidence_path = str(support_files[0])
            scope = "exported_region_patch_support_weight; not per-patch term activity"
    elif named_pcep:
        if len(named_pcep) != 1 or not named_pcep.issubset(pcs):
            return reply([], "unsupported_or_unbound_spatial_subject")
        term_id = next(iter(named_pcep))
        score = values[:, pcs.index(term_id)]
    else:
        return reply([], "unsupported_or_unbound_spatial_subject")
    meta["coordinate_unit"] = unit
    valid &= np.isfinite(score)
    if min_score is not None:
        valid &= score > min_score if strict_min else score >= min_score
    positions = np.flatnonzero(valid)
    order = positions[
        np.argsort(-np.abs(score[positions]) if named_pcep else -score[positions], kind="stable")[
            :limit
        ]
    ]
    records = [
        {
            "region_id": "patch_" + str(int(ids[i])),
            "patch_index": int(ids[i]),
            "term": term_id,
            "role": roles[role_index[i]] if 0 <= role_index[i] < len(roles) else "unassigned",
            "source_x": float(x[i]),
            "source_y": float(y[i]),
            "coordinate_unit": unit,
            "score": float(score[i]),
            "score_definition": scope,
            "source": evidence_path,
            "WSI_level0_transform_verified": False,
            "image_overlay_available": False,
        }
        for i in order
    ]
    return reply(
        records,
        "completed" if len(positions) else "completed_no_match",
        entity=term_id,
        matched_count=len(positions),
        scope=scope,
        evidence_path=evidence_path,
    )


def _resolve(bundle_path: Path, uri: Any) -> Path | None:
    text = str(uri or "").strip()
    if not text:
        return None
    path = Path(text)
    return path if path.is_absolute() else bundle_path.parent / path


def _records(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.exists():
        return []
    frame = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
    return frame.where(pd.notna(frame), None).to_dict("records")


def _norm(value: Any) -> str:
    return " ".join(str(value or "").casefold().split())


def _indices(value: Any) -> list[int]:
    if isinstance(value, (list, tuple)):
        return [int(x) for x in value]
    if isinstance(value, str) and value.strip():
        parsed = json.loads(value)
        return [int(x) for x in parsed]
    return []


def _grounding(row: dict[str, Any]) -> dict[str, Any]:
    x1 = float(row["bbox_x1"])
    y1 = float(row["bbox_y1"])
    x2 = float(row["bbox_x2"])
    y2 = float(row["bbox_y2"])
    return {
        "region_id": str(row["region_id"]),
        "x": x1,
        "y": y1,
        "w": x2 - x1,
        "h": y2 - y1,
        "overlay_layer": "formal_term_role_support",
        "label": str(row.get("term_name") or row.get("term_id") or row["region_id"]),
        "score": float(row.get("region_support_score") or 0.0),
        "role": str(row.get("role") or ""),
        "pcep": str(row.get("linked_slide_pcep_id") or ""),
        "term": str(row.get("term_name") or row.get("term_id") or ""),
        "source": str(row.get("source") or "frozen_formal_spatial_replay"),
    }


def resolve_formal_spatial_evidence(
    bundle: dict[str, Any],
    bundle_path: str | Path,
    reasoning_state: dict[str, Any],
    *,
    selected_region_id: str | None = None,
    selected_patch_index: int | None = None,
    limit: int = 8,
) -> dict[str, Any]:
    bundle_path = Path(bundle_path)
    region_path = _resolve(bundle_path, bundle.get("regions_uri"))
    patch_path = _resolve(bundle_path, bundle.get("patch_evidence_uri"))
    provenance_path = _resolve(bundle_path, bundle.get("spatial_provenance_uri"))
    regions = _records(region_path)
    patches = _records(patch_path)
    provenance: dict[str, Any] = {}
    if provenance_path is not None and provenance_path.exists():
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    if not regions or not patches or (not provenance):
        return {
            "available": False,
            "region_grounding": [],
            "local_evidence": [],
            "spatial_scope": None,
        }
    if provenance.get("mixed_spatial_sources") is not False:
        raise ValueError("Formal spatial provenance must explicitly exclude legacy spatial mixing")
    evidence_rows = list(reasoning_state.get("evidence_rows") or [])
    selected_candidates = list(reasoning_state.get("selected_candidates") or [])
    top_candidate = reasoning_state.get("top_candidate") or {}
    if selected_candidates:
        query_rows = selected_candidates
    elif top_candidate:
        query_rows = [top_candidate]
    else:
        query_rows = evidence_rows
    entity_types = {e.get("type") for e in reasoning_state.get("resolved_entities", [])}
    if (
        entity_types & {"target", "drug"}
        and (not query_rows)
        and (selected_region_id is None)
        and (selected_patch_index is None)
    ):
        return {
            "available": True,
            "region_grounding": [],
            "local_evidence": [],
            "spatial_scope": None,
        }
    query_terms = {_norm(r.get("term")) for r in query_rows if r.get("term")}
    query_roles = {_norm(r.get("ecological_role")) for r in query_rows if r.get("ecological_role")}
    explicit_terms = {
        _norm(e.get("value"))
        for e in reasoning_state.get("resolved_entities", [])
        if e.get("type") == "term" and e.get("value")
    }
    if explicit_terms:
        query_terms = explicit_terms
        query_roles = set()
    requested_pceps = {
        str(e.get("value"))
        for e in reasoning_state.get("resolved_entities", [])
        if e.get("type") == "pcep"
    }
    if (
        requested_pceps
        and (not query_terms)
        and (selected_region_id is None)
        and (selected_patch_index is None)
    ):
        regions = [r for r in regions if str(r.get("linked_slide_pcep_id")) in requested_pceps]
    scope: dict[str, Any] | None = None
    scoped_regions = regions
    patch_ids: set[int] = set()
    focal_terms: set[str] = set()
    focal_roles: set[str] = set()
    if selected_region_id:
        scoped_regions = [r for r in regions if str(r.get("region_id")) == str(selected_region_id)]
        if not scoped_regions:
            raise KeyError(f"Unknown formal region: {selected_region_id}")
        for row in scoped_regions:
            patch_ids.update(_indices(row.get("supporting_patch_indices")))
            focal_terms.update({_norm(row.get("term_id")), _norm(row.get("term_name"))})
            focal_roles.add(_norm(row.get("role")))
        focal_terms.discard("")
        focal_roles.discard("")
        scope = {"type": "region", "region_id": str(selected_region_id)}
    elif selected_patch_index is not None:
        patch_ids = {int(selected_patch_index)}
        if not any((int(r.get("patch_index")) == int(selected_patch_index) for r in patches)):
            raise KeyError(f"Unknown formal patch: {selected_patch_index}")
        scoped_regions = [
            r
            for r in regions
            if int(selected_patch_index) in _indices(r.get("supporting_patch_indices"))
        ]
        scope = {"type": "patch", "patch_index": int(selected_patch_index)}
    else:
        matched = [
            r
            for r in regions
            if (
                not query_terms
                or _norm(r.get("term_id")) in query_terms
                or _norm(r.get("term_name")) in query_terms
            )
            and (not query_roles or _norm(r.get("role")) in query_roles)
        ]
        scoped_regions = matched
    scoped_regions = sorted(
        scoped_regions,
        key=lambda r: (-float(r.get("region_support_score") or 0.0), str(r.get("region_id") or "")),
    )[: max(1, int(limit))]
    grounding = [_grounding(r) for r in scoped_regions]
    if selected_patch_index is not None:
        exact = next((r for r in patches if int(r.get("patch_index")) == int(selected_patch_index)))
        grounding = [
            {
                "region_id": f"patch_{int(selected_patch_index):06d}",
                "x": float(exact["bbox_x1"]),
                "y": float(exact["bbox_y1"]),
                "w": float(exact["bbox_x2"]) - float(exact["bbox_x1"]),
                "h": float(exact["bbox_y2"]) - float(exact["bbox_y1"]),
                "overlay_layer": "formal_patch_term_support",
                "label": f"Formal patch {int(selected_patch_index)}",
                "score": float(exact.get("term_support_score") or 0.0),
                "role": str(exact.get("role") or ""),
                "pcep": "",
                "term": str(exact.get("term_name") or exact.get("term_id") or ""),
                "source": str(exact.get("source") or "frozen_formal_spatial_replay"),
            }
        ]
    if scope is None:
        return {
            "available": True,
            "region_grounding": grounding,
            "local_evidence": [],
            "spatial_scope": None,
            "direct_patch_level_pcep": False,
            "provenance": provenance,
        }
    local_rows = [r for r in patches if int(r.get("patch_index")) in patch_ids]
    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in local_rows:
        key = (
            str(row.get("term_id") or ""),
            str(row.get("term_name") or ""),
            str(row.get("role") or ""),
        )
        agg = grouped.setdefault(
            key,
            {
                "term_id": key[0],
                "term_name": key[1],
                "role": key[2],
                "scores": [],
                "patch_indices": [],
            },
        )
        agg["scores"].append(float(row.get("term_support_score") or 0.0))
        agg["patch_indices"].append(int(row.get("patch_index")))
    local_evidence = []
    for agg in grouped.values():
        scores = agg.pop("scores")
        agg["mean_term_support_score"] = sum(scores) / len(scores)
        agg["max_term_support_score"] = max(scores)
        agg["support_patch_count"] = len(set(agg["patch_indices"]))
        linked = [
            r
            for r in evidence_rows
            if _norm(r.get("term")) in {_norm(agg["term_id"]), _norm(agg["term_name"])}
            and _norm(r.get("ecological_role")) == _norm(agg["role"])
        ]
        agg["linked_slide_level_hypotheses"] = [
            {
                "gene_symbol": r.get("gene_symbol"),
                "drug_name": r.get("drug_name"),
                "formal_rank": r.get("formal_rank"),
                "pcep": r.get("pcep"),
            }
            for r in linked
        ]
        agg["pcep_semantics"] = "slide_level_term_role_provenance_only"
        local_evidence.append(agg)

    def local_priority(row: dict[str, Any]) -> tuple[Any, ...]:
        terms = {_norm(row.get("term_id")), _norm(row.get("term_name"))}
        role = _norm(row.get("role"))
        focal_match = bool(terms & focal_terms) and (not focal_roles or role in focal_roles)
        query_match = bool(terms & query_terms) and (not query_roles or role in query_roles)
        return (not focal_match, not query_match, -row["mean_term_support_score"], row["term_id"])

    local_evidence.sort(key=local_priority)
    return {
        "available": True,
        "region_grounding": grounding,
        "local_evidence": local_evidence[:24],
        "spatial_scope": scope,
        "direct_patch_level_pcep": False,
        "provenance": provenance,
    }


def resolve_canonical_pathway_spatial(
    source,
    state,
    *,
    selected_patch_index=None,
    limit=3,
    with_receipt=False,
    roles=None,
    exclude_roles=None,
    min_score=None,
    strict_min=False,
):
    import hashlib

    import numpy as np

    terms = [str(e["value"]) for e in state.get("resolved_entities", []) if e["type"] == "term"]
    receipt = dict(
        status="unsupported_or_unbound_spatial_subject",
        entity=terms[0] if len(terms) == 1 else "",
        returned_count=0,
        matched_count=0,
        truncated=False,
        source=source["field_path"],
        coordinate_unit="level0_pixels",
        role_filter=sorted(roles or []),
        excluded_roles=sorted(exclude_roles or []),
        minimum_score=min_score,
        strict_minimum=strict_min,
        complete_stored_record_query=limit is None,
        score_definition="H&E-inferred source patch term score",
        selection_rule="finite cached patch scores ordered descending; no significance cutoff",
        WSI_level0_transform_verified=True,
    )
    records = []
    if len(terms) == 1:
        with np.load(source["field_path"], allow_pickle=False) as cache:
            labels = cache["term_ids"].astype(str).tolist()
            index = next(
                (i for (i, t) in enumerate(labels) if t.casefold() == terms[0].casefold()), None
            )
            if index is not None:
                ids = cache["patch_index"].astype(int)
                values = cache["term_scores"][:, index].astype(float)
            else:
                (ids, values) = (np.array([], dtype=int), np.array([]))
        table = (
            pd.read_parquet(
                source["geometry_path"],
                columns=["patch_index", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "role"],
            )
            .drop_duplicates("patch_index")
            .set_index("patch_index")
        )
        if len(set(ids)) != len(ids) or any((i not in table.index for i in ids)):
            raise ValueError("Canonical patch score/geometry identities disagree")
        digest = hashlib.sha256()
        digest.update(np.ascontiguousarray(ids).tobytes())
        geometry = table.loc[ids, ["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]].to_numpy(
            dtype=float
        )
        digest.update(geometry.tobytes())
        receipt.update(
            patch_manifest_id=digest.hexdigest(),
            candidate_patch_count=len(ids),
            entity=terms[0],
            status="completed_no_match",
        )
        for pos in np.argsort(-values, kind="stable"):
            (pid, score) = (int(ids[pos]), float(values[pos]))
            if not np.isfinite(score) or (
                selected_patch_index is not None and pid != selected_patch_index
            ):
                continue
            row = table.loc[pid]
            role = str(row["role"])
            if roles and role not in roles or (exclude_roles and role in exclude_roles):
                continue
            if min_score is not None and (
                not (score > min_score if strict_min else score >= min_score)
            ):
                continue
            (x, y, x2, y2) = map(float, geometry[pos])
            if x2 <= x or y2 <= y:
                raise ValueError("Invalid canonical patch box")
            records.append(
                dict(
                    region_id=f"patch_{pid:06d}",
                    patch_index=pid,
                    term=terms[0],
                    role=role,
                    x=x,
                    y=y,
                    w=x2 - x,
                    h=y2 - y,
                    source_x=x,
                    source_y=y,
                    coordinate_unit="level0_pixels",
                    score=score,
                    score_definition=receipt["score_definition"],
                    source=source["field_path"],
                    WSI_level0_transform_verified=True,
                    image_overlay_available=True,
                )
            )
        if selected_patch_index is not None and selected_patch_index not in ids:
            raise KeyError("Unknown canonical patch")
        total = len(records)
        records = records if limit is None else records[:limit]
        receipt.update(
            status="completed" if total else "completed_no_match",
            matched_count=total,
            returned_count=len(records),
            truncated=len(records) < total,
            eligible_patch_count=total,
        )
    result = {"records": records, "query_receipt": receipt}
    return result if with_receipt else records
