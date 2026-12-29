import json
from pathlib import Path

import numpy as np
import openslide
import pandas as pd
import yaml
from openslide.deepzoom import DeepZoomGenerator
from reporting.patch_mechanism_evidence import load_patch_evidence


def connected_components(indices: list[int], rows: np.ndarray, cols: np.ndarray) -> list[list[int]]:
    remaining = set(indices)
    by_coord = {(int(rows[i]), int(cols[i])): i for i in indices}
    components: list[list[int]] = []
    while remaining:
        seed = min(remaining)
        remaining.remove(seed)
        stack = [seed]
        component: list[int] = []
        while stack:
            current = stack.pop()
            component.append(current)
            (r, c) = (int(rows[current]), int(cols[current]))
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    neighbor = by_coord.get((r + dr, c + dc))
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        stack.append(neighbor)
        components.append(sorted(component))
    return sorted(
        components,
        key=lambda x: (min((int(rows[i]) for i in x)), min((int(cols[i]) for i in x)), x[0]),
    )


def build_local_support(
    *, manifest: dict, patch_dir: Path, wsi: Path, out: Path, core_provenance: dict
) -> dict:
    sid = wsi.stem
    metadata = yaml.safe_load((patch_dir / "metadata.yaml").read_text())
    config = yaml.safe_load((patch_dir.parent.parent / "cellvit_preprocessing.yaml").read_text())
    if config.get("target_mpp"):
        raise ValueError("MPP-rescaled tiling requires explicit rescaling geometry")
    patch = load_patch_evidence(
        Path(manifest["patch_score_npz_path"]),
        Path(manifest["spatial_region_path"]),
        sid,
        device="cpu",
    )
    (rows, cols) = (patch["x"].numpy(), patch["y"].numpy())
    if not np.array_equal(rows, np.rint(rows)) or not np.array_equal(cols, np.rint(cols)):
        raise ValueError("Expected canonical integer grid coordinates")
    (size, total_overlap) = (int(metadata["patch_size"]), int(metadata["patch_overlap"]))
    level = int(metadata["level"])
    boxes = []
    with openslide.OpenSlide(str(wsi)) as slide:
        dz = DeepZoomGenerator(
            slide,
            tile_size=size - total_overlap,
            overlap=total_overlap // 2,
            limit_bounds=bool(config.get("limit_bounds", True)),
        )
        if dz.level_tiles[level] != (
            int(metadata["orig_n_tiles_cols"]),
            int(metadata["orig_n_tiles_rows"]),
        ):
            raise ValueError("WSI DeepZoom grid does not match extraction metadata")
        for row, col in zip(rows, cols):
            (location, slide_level, read_size) = dz.get_tile_coordinates(
                level, (int(col), int(row))
            )
            scale = slide.level_downsamples[slide_level]
            (x1, y1) = map(float, location)
            (x2, y2) = (
                min(slide.dimensions[0], x1 + read_size[0] * scale),
                min(slide.dimensions[1], y1 + read_size[1] * scale),
            )
            if not (0 <= x1 < x2 <= slide.dimensions[0] and 0 <= y1 < y2 <= slide.dimensions[1]):
                raise ValueError("Invalid level-0 patch footprint")
            boxes.append((x1, y1, x2, y2))
        dimensions = list(slide.dimensions)
    boxes = np.asarray(boxes)
    scores = patch["term_scores"].numpy()
    terms = patch["term_ids"]
    roles = np.asarray([{"til_rich": "immune", "til": "immune"}.get(x, x) for x in patch["roles"]])
    pids = patch["patch_index"].numpy()
    hypoxia = [j for (j, t) in enumerate(terms) if "hypoxi" in t.casefold()]
    payload = json.loads((out / "therapeutics/ecology_therapeutic_payload.json").read_text())
    links = {}
    for h in payload["therapeutic_hypotheses"]["target_hypotheses"]:
        m = h["mechanistic_provenance"]
        if m.get("term_id") and m.get("ecological_role"):
            links.setdefault((m["term_id"], m["ecological_role"]), []).append(h)
    therapy_terms = [j for (j, t) in enumerate(terms) if any((k[0] == t for k in links))]

    def linked(j, role):
        return links.get((terms[j], str(role)), [])

    records = []
    for i, pid in enumerate(pids):
        order = np.argsort(-scores[i], kind="stable")
        chosen = list(dict.fromkeys(order[:10].tolist() + hypoxia + therapy_terms))
        for j in chosen:
            records.append(
                {
                    "case_id": sid,
                    "patch_index": int(pid),
                    "grid_row": int(rows[i]),
                    "grid_col": int(cols[i]),
                    **dict(zip(("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"), map(float, boxes[i]))),
                    "role": str(roles[i]),
                    "term_id": terms[j],
                    "term_name": terms[j],
                    "term_support_score": float(scores[i, j]),
                    "patch_weight": float(patch["patch_weight"][i]),
                    "linked_slide_pcep_ids": json.dumps(
                        sorted(
                            {
                                h["mechanistic_provenance"]["pcep"]
                                for h in linked(j, roles[i])
                                if h["mechanistic_provenance"].get("pcep")
                            }
                        )
                    ),
                    "is_therapeutic_provenance": bool(linked(j, roles[i])),
                    "source": "canonical_online_term_role_support",
                    "pcep_semantics": "local term/role support linked to slide-level PCEP mechanistic provenance",
                }
            )
    pd.DataFrame(records).to_parquet(out / "formal_patch_evidence.parquet", index=False)
    region_records = []
    for role in sorted(set(roles)):
        eligible = np.flatnonzero(roles == role)
        selected_terms = list(
            dict.fromkeys([j for j in therapy_terms if linked(j, role)] + hypoxia)
        )
        for j in selected_terms:
            threshold = float(np.quantile(scores[eligible, j], 0.9))
            selected = eligible[scores[eligible, j] >= threshold].tolist()
            for component in connected_components(selected, rows, cols):
                bb = boxes[component]
                region_records.append(
                    {
                        "case_id": sid,
                        "region_id": f"FR{len(region_records) + 1:06d}",
                        "bbox_x1": float(bb[:, 0].min()),
                        "bbox_y1": float(bb[:, 1].min()),
                        "bbox_x2": float(bb[:, 2].max()),
                        "bbox_y2": float(bb[:, 3].max()),
                        "role": str(role),
                        "term_id": terms[j],
                        "term_name": terms[j],
                        "region_support_score": float(scores[component, j].mean()),
                        "max_term_support_score": float(scores[component, j].max()),
                        "selection_quantile": 0.9,
                        "support_patch_count": len(component),
                        "supporting_patch_indices": json.dumps(pids[component].tolist()),
                        "linked_slide_pcep_id": linked(j, role)[0]["mechanistic_provenance"]["pcep"]
                        if linked(j, role)
                        else "",
                        "linked_therapeutic_ranks": json.dumps(
                            [h["rank"] for h in linked(j, role)]
                        ),
                        "linked_rank_scope": "base_target_hypotheses",
                        "source": "canonical_online_term_role_support",
                        "direct_patch_level_pcep": False,
                    }
                )
    pd.DataFrame(region_records).to_parquet(out / "formal_regions.parquet", index=False)
    provenance = {
        "schema": "formal_online_local_support_v1",
        "sample_id": sid,
        "inference_mode": "frozen formal model online inference",
        "reference_cohort_member": False,
        "mixed_spatial_sources": False,
        "canonical_upstream_manifest": manifest,
        "formal_checkpoint_sha256": core_provenance["checkpoint_sha256"],
        "formal_core_output_sha256": core_provenance["core_output_sha256"],
        "direct_patch_level_pcep": False,
        "pcep_links_status": payload.get("provenance", {})
        .get("alignment", {})
        .get("mode", "frozen_distributed_term_alignment"),
        "local_evidence_semantics": "canonical patch term/role input support; not patch-level ecological utility or PCEP",
        "patch_reporting_selection": (
            "top ten terms per patch plus therapeutic provenance and hypoxia terms; complete "
            "728-term tensor retained"
        ),
        "region_reporting_selection": (
            "therapeutic provenance term/role plus hypoxia; role-specific top decile and "
            "deterministic 8-neighbor connected components"
        ),
        "coordinate_system": "level-0 OpenSlide pixels",
        "coordinate_conversion": "DeepZoom.get_tile_coordinates using original extraction geometry",
        "slide_dimensions": dimensions,
        "patch_count": len(pids),
        "patch_evidence_rows": len(records),
        "region_count": len(region_records),
    }
    expected_boxes = np.column_stack([cols * 512, rows * 512, cols * 512 + 512, rows * 512 + 512])
    provenance["locked_grid_512_contract_matches_extraction"] = bool(
        np.array_equal(boxes, expected_boxes)
    )
    provenance["coordinate_contract"] = "validated_cellvit_deepzoom_extraction_geometry_level0"
    provenance["grid_512_equivalence_is_diagnostic_only"] = True
    provenance["spatial_acceptance_status"] = "ok"
    (out / "spatial_provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2)
    )
    return provenance
