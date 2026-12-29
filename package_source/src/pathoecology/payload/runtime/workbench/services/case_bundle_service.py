from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import yaml

from workbench.config import get_settings


class CaseBundleService:
    _BUNDLE_CACHE_TTL_SECONDS: ClassVar[float] = 20.0
    _BUNDLE_PATH_CACHE: ClassVar[dict[tuple[str, str, str, str], tuple[float, Path | None]]] = {}
    _JSON_CACHE: ClassVar[dict[tuple[str, int, int], dict[str, Any]]] = {}
    _TABLE_CACHE: ClassVar[dict[tuple[str, int, int], list[dict[str, Any]]]] = {}
    _PATCH_SCORE_CACHE: ClassVar[dict[tuple[str, int, int], dict[str, np.ndarray] | None]] = {}
    _GEOMETRY_CACHE: ClassVar[dict[tuple[str, str, int, int], dict[str, float]]] = {}
    _OVERLAY_CACHE: ClassVar[
        dict[tuple[str, str, str, str, int, str, int, int], list[dict[str, Any]] | None]
    ] = {}
    _FORMAL_BOX_CACHE: ClassVar[dict[tuple[str, int, int], dict[int, dict[str, float]]]] = {}

    def __init__(self, artifact_root: Path | None = None) -> None:
        settings = get_settings()
        self.artifact_root = artifact_root or settings.artifact_root
        self.run_root = settings.run_root
        formal_root = os.environ.get("PATHOECO_FORMAL_CASE_BUNDLE_ROOT", "").strip()
        self.formal_bundle_root = Path(formal_root).expanduser() if formal_root else None

    def list_cases(self) -> list[dict[str, Any]]:
        cases: list[dict[str, Any]] = []
        roots_exist = (
            self.artifact_root.exists()
            or self.run_root.exists()
            or (self.formal_bundle_root is not None and self.formal_bundle_root.exists())
        )
        if not roots_exist:
            return cases
        for bundle_path in self._iter_bundle_paths():
            try:
                bundle = self._read_json(bundle_path)
            except Exception:
                continue
            cases.append(
                {
                    "case_id": bundle.get("case_id", bundle_path.parent.name),
                    "slide_id": bundle.get("slide_id"),
                    "bundle_path": str(bundle_path),
                    "scope_status": bundle.get("scope_status"),
                }
            )
        return sorted(cases, key=lambda x: str(x.get("case_id", "")))

    def get_case_bundle(self, case_id: str) -> dict[str, Any] | None:
        path = self._find_bundle(case_id)
        return self._read_json(path) if path else None

    def get_bundle_path(self, case_id: str) -> Path | None:
        return self._find_bundle(case_id)

    def get_report(self, case_id: str) -> dict[str, Any] | None:
        bundle = self.get_case_bundle(case_id)
        if not bundle:
            return None
        report_uri = bundle.get("report_uri")
        if not report_uri:
            return {"case_id": case_id, "status": "missing_report_uri"}
        path = self._resolve_uri(report_uri)
        if not path.exists():
            return {"case_id": case_id, "status": "report_missing", "path": str(path)}
        if path.suffix.lower() == ".json":
            return self._read_json(path)
        return {
            "case_id": case_id,
            "report_text": path.read_text(encoding="utf-8", errors="replace"),
        }

    def get_regions(self, case_id: str, limit: int = 200) -> list[dict[str, Any]] | None:
        return self._read_table_from_bundle(case_id, "regions_uri", limit)

    def get_evidence(self, case_id: str, limit: int = 200) -> list[dict[str, Any]] | None:
        return self._read_table_from_bundle(case_id, "evidence_items_uri", limit)

    def get_terms(self, case_id: str) -> dict[str, list[str]] | None:
        scores = self._read_patch_scores(case_id)
        if scores is not None:
            return {
                "term_ids": [str(x) for x in scores["term_ids"].tolist()],
                "axis_ids": [str(x) for x in scores["axis_ids"].tolist()],
            }
        formal_rows = self._read_table_from_bundle(case_id, "patch_evidence_uri", 50000)
        if formal_rows:
            terms = sorted(
                {str(row.get("term_id") or "") for row in formal_rows if row.get("term_id")}
            )
            return {"term_ids": terms, "axis_ids": []}
        bundle = self.get_case_bundle(case_id)
        if not bundle:
            return None
        mechanism_rows = self._read_table_from_bundle(case_id, "mechanism_outputs_uri", 1)
        if not mechanism_rows:
            return {"term_ids": [], "axis_ids": []}
        row = mechanism_rows[0]
        term_scores = row.get("term_scores") if isinstance(row.get("term_scores"), dict) else {}
        axis_scores = row.get("axis_scores") if isinstance(row.get("axis_scores"), dict) else {}
        return {
            "term_ids": sorted(map(str, term_scores.keys())),
            "axis_ids": sorted(map(str, axis_scores.keys())),
        }

    def get_pcep_profiles(self, case_id: str) -> list[dict[str, Any]]:
        bundle_path = self._find_bundle(case_id)
        if not bundle_path:
            return []
        formal = bundle_path.parent / "formal"
        state_path = formal / "online_pcep_state.json"
        identity_path = formal / "therapeutics" / "canonical_PCEP_term_identity.csv"
        if not state_path.exists() or not identity_path.exists():
            return []
        state = self._read_json(state_path)
        if state.get("canonical_pcep_input") != "B_attention_role_pathway":
            return []
        from spatial.programs import alignment_inputs

        alignment_inputs(state)
        from vqa.evidence.term_names import term_name

        identity = pd.read_csv(identity_path)
        profiles = []
        for component, coordinate in state.get("pcep_scores", {}).items():
            terms = (
                identity[identity.formal_pcep_id == component].sort_values("energy_rank").head(6)
            )
            profiles.append(
                {
                    "id": component,
                    "coordinate": float(coordinate),
                    "semantics": "PCA coordinate of attention-weighted role-pathway B",
                    "terms": [
                        {
                            "id": r.term_id,
                            "label": term_name(r.term_id),
                            "role": r.role,
                            "coefficient": float(r.coefficient),
                        }
                        for r in terms.itertuples()
                    ],
                }
            )
        return profiles

    def _cached_tissue_overlays(self, case_id: str, limit: int) -> list[dict[str, Any]] | None:
        bundle_path = self._find_bundle(case_id)
        if not bundle_path:
            return None
        path = (
            bundle_path.parent
            / "formal"
            / "canonical_upstream"
            / "sample_mechanism_spatial_regions_online.parquet"
        )
        bundle = self.get_case_bundle(case_id) or {}
        boxes_path = Path(bundle.get("patch_evidence_uri") or "")
        if not path.is_file() or not boxes_path.is_file():
            return None
        key = self._path_cache_key(boxes_path)
        if key not in self._FORMAL_BOX_CACHE:
            table = pd.read_parquet(
                boxes_path, columns=["patch_index", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]
            ).drop_duplicates("patch_index")
            self._FORMAL_BOX_CACHE[key] = {
                int(r.patch_index): dict(
                    x=float(r.bbox_x1),
                    y=float(r.bbox_y1),
                    w=float(r.bbox_x2 - r.bbox_x1),
                    h=float(r.bbox_y2 - r.bbox_y1),
                )
                for r in table.itertuples()
            }
        boxes = self._FORMAL_BOX_CACHE[key]
        rows = []
        for row in pd.read_parquet(
            path, columns=["region_id", "region_index", "top_morphologies"]
        ).itertuples():
            top = self._parse_jsonish(row.top_morphologies)
            index = int(row.region_index)
            if not top or index not in boxes:
                continue
            rows.append(
                {
                    "region_id": row.region_id,
                    **boxes[index],
                    "value": float(top[0]["score"]),
                    "label": top[0]["id"],
                    "color_key": top[0]["id"],
                    "layer": "morphology",
                    "source": "cached_tissue_classification",
                    "coord_source": "formal_level0_bbox",
                }
            )
        if len(rows) > limit:
            rows = [rows[int(i)] for i in np.linspace(0, len(rows) - 1, limit)]
        return rows

    def get_vqa_answer(self, case_id: str) -> dict[str, Any] | None:
        bundle_path = self._find_bundle(case_id)
        if not bundle_path:
            return None
        candidate = bundle_path.parent / "vqa" / "default_answer.json"
        if candidate.exists():
            return self._read_json(candidate)
        return None

    def get_txgame_preview(
        self, case_id: str, limit: int = 6
    ) -> dict[str, list[dict[str, Any]]] | None:
        bundle_path = self._find_bundle(case_id)
        if not bundle_path:
            return None
        bundle = json.loads(bundle_path.read_text())
        if bundle.get("txgame_uri"):
            tx_path = Path(bundle["txgame_uri"])
            if not tx_path.is_absolute():
                tx_path = bundle_path.parent / tx_path
            payload = json.loads(tx_path.read_text())
            tx = payload.get("therapeutic_hypotheses", {})
            if "target_hypotheses" in tx:
                return {
                    "targets": [
                        dict(h, gene_symbol=h["target"]) for h in tx["target_hypotheses"][:limit]
                    ],
                    "drugs": tx.get("eligible_drug_hypotheses", [])[:limit],
                    "chains": tx.get("top_hypotheses", [])[:limit],
                    "contextual_drug_links": [],
                }
        tx_dirs = sorted((bundle_path.parent / "mechanism").glob("therapeutics_outputs_*"))
        if not tx_dirs:
            return {"targets": [], "drugs": [], "chains": []}
        tx_dir = tx_dirs[0]
        audit_dir = tx_dir / "evidence_state_audit"
        drug_path = audit_dir / "candidate_target_drugs_with_states.parquet"
        chain_path = audit_dir / "sample_tx_evidence_chains_with_states.parquet"
        if not drug_path.exists():
            drug_path = tx_dir / "candidate_target_drugs.parquet"
        if not chain_path.exists():
            chain_path = tx_dir / "sample_tx_evidence_chains.parquet"
        drug_rows = self._tx_table_preview(
            drug_path,
            ["drug_score", "overall_confidence", "final_target_score"],
            [
                "drug_name",
                "gene_symbol",
                "drug_score",
                "evidence_state",
                "gate_type",
                "evidence_state_reason",
                "evidence_tier",
                "reportable_status",
                "recommendation_status",
                "overall_confidence",
                "clinical_confidence",
            ],
            max(limit * 2, 12),
        )
        reportable_drugs = [row for row in drug_rows if _is_reportable_drug_link(row)]
        contextual_links = [row for row in drug_rows if not _is_reportable_drug_link(row)]
        return {
            "targets": self._tx_table_preview(
                tx_dir / "candidate_target_features.parquet",
                ["final_target_score", "overall_confidence", "mechanism_confidence"],
                ["gene_symbol", "final_target_score", "mechanism_confidence", "overall_confidence"],
                limit,
            ),
            "drugs": reportable_drugs[:limit],
            "contextual_drug_links": contextual_links[:limit],
            "chains": self._tx_table_preview(
                chain_path,
                ["chain_score", "overall_confidence", "final_target_score"],
                [
                    "gene_symbol",
                    "drug_name",
                    "term_name",
                    "axis_name",
                    "chain_status",
                    "chain_score",
                    "reportable_status",
                    "evidence_state",
                    "gate_type",
                    "evidence_state_reason",
                    "recommendation_status",
                ],
                limit,
            ),
        }

    def get_overlays(
        self,
        case_id: str,
        *,
        layer: str,
        term: str | None = None,
        axis: str | None = None,
        limit: int = 5000,
    ) -> list[dict[str, Any]] | None:
        cache_key = self._overlay_cache_key(case_id, layer, term, axis, limit)
        if cache_key in self._OVERLAY_CACHE:
            return self._OVERLAY_CACHE[cache_key]
        full_score_rows = (
            self._cached_tissue_overlays(case_id, limit)
            if layer == "morphology"
            else self._score_overlays(case_id, layer=layer, term=term, axis=axis, limit=limit)
        )
        if full_score_rows is not None:
            self._OVERLAY_CACHE[cache_key] = full_score_rows
            return full_score_rows
        rows = self.get_regions(case_id, limit=max(20000, int(limit)))
        if rows is None:
            self._OVERLAY_CACHE[cache_key] = None
            return None
        out: list[dict[str, Any]] = []
        for row in rows:
            overlay = self._row_to_overlay(row, layer=layer, term=term, axis=axis)
            if overlay is not None:
                out.append(overlay)
        out = self._select_fallback_overlays(out, layer=layer, limit=limit)
        self._OVERLAY_CACHE[cache_key] = out
        return out

    def get_region_detail(
        self, case_id: str, region_id: str, top_n: int = 12
    ) -> dict[str, Any] | None:
        rows = self.get_regions(case_id, limit=20000)
        if rows is None:
            return None
        match = next((row for row in rows if str(row.get("region_id")) == str(region_id)), None)
        if match is None:
            bundle_path = self._find_bundle(case_id)
            candidate = (
                bundle_path.parent
                / "formal/canonical_upstream/sample_mechanism_spatial_regions_online.parquet"
                if bundle_path
                else None
            )
            if candidate and candidate.is_file():
                matches = pd.read_parquet(candidate, filters=[("region_id", "==", region_id)])
                if len(matches):
                    match = matches.iloc[0].to_dict()
            if match is None:
                return None
        term_ranking = self._parse_jsonish(match.get("top_terms"))[:top_n]
        axis_ranking = self._parse_jsonish(match.get("top_axes"))[:top_n]
        source = "top_k_spatial_regions"
        if str(match.get("source") or "").startswith("frozen_formal"):
            term_ranking = [
                {
                    "rank": 1,
                    "id": str(match.get("term_name") or match.get("term_id") or ""),
                    "score": float(match.get("region_support_score") or 0.0),
                }
            ]
            source = "frozen_formal_spatial_replay"
        detail = {
            "case_id": case_id,
            "region": self._public_region_like(match),
            "term_ranking": term_ranking,
            "axis_ranking": axis_ranking,
            "morphology": self._parse_jsonish(match.get("top_morphologies"))[:top_n],
            "source": source,
        }
        scores = self._read_patch_scores(case_id)
        patch_idx = self._num(match.get("region_index"))
        if scores is not None and patch_idx is not None:
            idx = int(patch_idx)
            if 0 <= idx < int(scores["term_scores"].shape[0]):
                detail["term_ranking"] = self._top_named_scores(
                    scores["term_scores"][idx], scores["term_ids"], top_n
                )
                detail["axis_ranking"] = self._top_named_scores(
                    scores["axis_scores"][idx], scores["axis_ids"], top_n
                )
                detail["source"] = "full_patch_score_cache"
        return detail

    def _read_table_from_bundle(
        self, case_id: str, field: str, limit: int
    ) -> list[dict[str, Any]] | None:
        bundle = self.get_case_bundle(case_id)
        if not bundle:
            return None
        uri = bundle.get(field)
        if not uri:
            inferred = self._infer_standard_artifact_path(case_id, bundle, field)
            if inferred is None:
                return []
            path = inferred
        else:
            raw_path = Path(str(uri))
            if raw_path.is_absolute():
                path = raw_path
            else:
                bundle_path = self._find_bundle(case_id)
                local_path = bundle_path.parent / raw_path if bundle_path is not None else raw_path
                path = local_path if local_path.exists() else self._resolve_uri(str(uri))
        if not path.exists():
            return []
        key = self._path_cache_key(path)
        rows = self._TABLE_CACHE.get(key)
        if rows is None:
            if path.suffix.lower() == ".parquet":
                df = pd.read_parquet(path)
            else:
                df = pd.read_csv(path)
            rows = df.where(pd.notna(df), None).to_dict(orient="records")
            self._TABLE_CACHE[key] = rows
        return rows[: max(1, int(limit))]

    def _read_patch_scores(self, case_id: str) -> dict[str, np.ndarray] | None:
        bundle = self.get_case_bundle(case_id)
        if not bundle:
            return None
        uri = bundle.get("patch_scores_npz_uri")
        if uri:
            raw_path = Path(str(uri))
            if raw_path.is_absolute():
                path = raw_path
            else:
                bundle_path = self._find_bundle(case_id)
                local_path = bundle_path.parent / raw_path if bundle_path is not None else raw_path
                path = local_path if local_path.exists() else self._resolve_uri(str(uri))
        else:
            path = self._infer_standard_artifact_path(case_id, bundle, "patch_scores_npz_uri")
            if path is None:
                return None
        if not path.exists():
            return None
        key = self._path_cache_key(path)
        if key in self._PATCH_SCORE_CACHE:
            return self._PATCH_SCORE_CACHE[key]
        with np.load(path, allow_pickle=False) as data:
            required = {
                "term_scores",
                "axis_scores",
                "term_ids",
                "axis_ids",
                "x",
                "y",
                "patch_index",
            }
            if not required.issubset(set(data.files)):
                self._PATCH_SCORE_CACHE[key] = None
                return None
            from predictor.pathway_order import validated_fields

            _, masks = validated_fields(data)
            mask = masks["st"]
            scores = {
                "term_scores": data["st_term_scores"][:, mask].astype(np.float32, copy=False),
                "axis_scores": data["axis_scores"].astype(np.float32, copy=False),
                "term_ids": data["term_ids"][mask].astype(str),
                "axis_ids": data["axis_ids"].astype(str),
                "x": data["x"].astype(np.float32, copy=False),
                "y": data["y"].astype(np.float32, copy=False),
                "patch_index": data["patch_index"].astype(np.int32, copy=False),
                "patch_size": data["patch_size"].astype(np.float32, copy=False)
                if "patch_size" in data.files
                else np.asarray([512.0], dtype=np.float32),
            }
            self._PATCH_SCORE_CACHE[key] = scores
            return scores

    def _tx_table_preview(
        self, path: Path, sort_cols: list[str], keep_cols: list[str], limit: int
    ) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        try:
            df = pd.read_parquet(path)
            active_sort_cols = [col for col in sort_cols if col in df.columns]
            if active_sort_cols:
                df = df.sort_values(active_sort_cols, ascending=False)
            cols = [col for col in keep_cols if col in df.columns]
            if not cols:
                return []
            rows = (
                df.head(max(1, int(limit)))[cols]
                .where(pd.notna(df[cols]), None)
                .to_dict(orient="records")
            )
            return rows
        except Exception:
            return []

    def _score_overlays(
        self, case_id: str, *, layer: str, term: str | None, axis: str | None, limit: int
    ) -> list[dict[str, Any]] | None:
        layer = (layer or "saliency").lower()
        if layer not in {"term", "axis", "combo"}:
            return None
        scores = self._read_patch_scores(case_id)
        if scores is None:
            return None
        term_idx = self._label_index(scores["term_ids"], term) if term else None
        axis_idx = self._label_index(scores["axis_ids"], axis) if axis else None
        if layer == "term" and term_idx is None:
            return []
        if layer == "axis" and axis_idx is None:
            return []
        if layer == "combo" and term_idx is None and (axis_idx is None):
            return []
        if layer == "term":
            values = scores["term_scores"][:, int(term_idx)]
            label = str(scores["term_ids"][int(term_idx)])
            color_key = "term"
        elif layer == "axis":
            values = scores["axis_scores"][:, int(axis_idx)]
            label = str(scores["axis_ids"][int(axis_idx)])
            color_key = "axis"
        else:
            parts: list[np.ndarray] = []
            labels: list[str] = []
            if term_idx is not None:
                term_values = scores["term_scores"][:, int(term_idx)]
                parts.append(self._normalize_vector(term_values))
                labels.append(str(scores["term_ids"][int(term_idx)]))
            if axis_idx is not None:
                axis_values = scores["axis_scores"][:, int(axis_idx)]
                parts.append(self._normalize_vector(axis_values))
                labels.append(str(scores["axis_ids"][int(axis_idx)]))
            values = (
                np.mean(np.vstack(parts), axis=0)
                if parts
                else np.zeros(scores["x"].shape[0], dtype=np.float32)
            )
            label = " + ".join(labels)
            color_key = "combo"
        intensity = self._normalize_vector(values)
        geometry = self._patch_geometry(case_id)
        order = self._balanced_intensity_order(intensity, scores["x"], scores["y"], limit, geometry)
        bundle = self.get_case_bundle(case_id) or {}
        boxes = None
        if bundle.get("spatial_provenance_uri") and bundle.get("patch_evidence_uri"):
            path = Path(bundle["patch_evidence_uri"])
            key = self._path_cache_key(path)
            if key not in self._FORMAL_BOX_CACHE:
                table = pd.read_parquet(
                    path, columns=["patch_index", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]
                ).drop_duplicates("patch_index")
                self._FORMAL_BOX_CACHE[key] = {
                    int(r.patch_index): dict(
                        x=float(r.bbox_x1),
                        y=float(r.bbox_y1),
                        w=float(r.bbox_x2 - r.bbox_x1),
                        h=float(r.bbox_y2 - r.bbox_y1),
                    )
                    for r in table.itertuples()
                }
            boxes = self._FORMAL_BOX_CACHE[key]
            if any((int(scores["patch_index"][idx]) not in boxes for idx in order)):
                raise ValueError("Full-score heatmap patch is missing validated level-0 geometry")
        return [
            {
                "region_id": f"patch_{int(scores['patch_index'][idx]):06d}",
                **(
                    boxes[int(scores["patch_index"][idx])]
                    if boxes is not None
                    else self._grid_coords_to_image_box(
                        float(scores["x"][idx]), float(scores["y"][idx]), geometry
                    )
                ),
                "value": float(values[idx]),
                "intensity": float(intensity[idx]),
                "label": label,
                "color_key": color_key,
                "layer": layer,
                "source": "full_patch_score_cache",
            }
            for idx in order
        ]

    def _find_bundle(self, case_id: str) -> Path | None:
        cache_key = (
            str(self.artifact_root),
            str(self.run_root),
            str(self.formal_bundle_root or ""),
            str(case_id),
        )
        now = time.monotonic()
        cached = self._BUNDLE_PATH_CACHE.get(cache_key)
        if cached is not None and now - cached[0] < self._BUNDLE_CACHE_TTL_SECONDS:
            return cached[1]
        direct = self.artifact_root / case_id / "case_bundle.json"
        if direct.exists():
            self._BUNDLE_PATH_CACHE[cache_key] = (now, direct)
            return direct
        matches: list[Path] = []
        for path in self._iter_bundle_paths():
            try:
                bundle = self._read_json(path)
            except Exception:
                continue
            if str(bundle.get("case_id", path.parent.name)) == str(case_id):
                matches.append(path)
        if not matches:
            self._BUNDLE_PATH_CACHE[cache_key] = (now, None)
            return None
        latest = max(matches, key=lambda p: p.stat().st_mtime)
        self._BUNDLE_PATH_CACHE[cache_key] = (now, latest)
        return latest

    def _iter_bundle_paths(self) -> list[Path]:
        paths: list[Path] = []
        roots = [self.artifact_root, self.run_root]
        if self.formal_bundle_root is not None:
            roots.append(self.formal_bundle_root)
        for root in roots:
            if root.exists():
                paths.extend(root.rglob("case_bundle.json"))
        return sorted(set(paths))

    def _resolve_uri(self, value: str) -> Path:
        path = Path(value)
        if path.is_absolute():
            return path
        return self.artifact_root / path

    def _infer_standard_artifact_path(
        self, case_id: str, bundle: dict[str, Any], field: str
    ) -> Path | None:
        report_uri = bundle.get("report_uri")
        if not report_uri:
            bundle_path = self._find_bundle(case_id)
            base = bundle_path.parent / "mechanism" if bundle_path else None
        else:
            base = self._resolve_uri(str(report_uri)).parent
        if base is None:
            return None
        names = {
            "mechanism_outputs_uri": f"sample_mechanism_outputs_{case_id}.parquet",
            "patch_scores_npz_uri": f"sample_mechanism_patch_scores_{case_id}.npz",
        }
        name = names.get(field)
        return None if name is None else base / name

    def _read_json(self, path: Path) -> dict[str, Any]:
        key = self._path_cache_key(path)
        cached = self._JSON_CACHE.get(key)
        if cached is not None:
            return cached
        payload = json.loads(path.read_text(encoding="utf-8"))
        self._JSON_CACHE[key] = payload
        return payload

    @staticmethod
    def _parse_jsonish(value: Any) -> list[dict[str, Any]]:
        if isinstance(value, list):
            return [x for x in value if isinstance(x, dict)]
        if isinstance(value, str) and value.strip():
            try:
                parsed = json.loads(value)
            except Exception:
                return []
            if isinstance(parsed, list):
                return [x for x in parsed if isinstance(x, dict)]
        return []

    def _row_to_overlay(
        self, row: dict[str, Any], *, layer: str, term: str | None, axis: str | None
    ) -> dict[str, Any] | None:
        layer = (layer or "saliency").lower()
        formal = str(row.get("source") or "").startswith("frozen_formal")
        if formal:
            try:
                (x1, y1) = (float(row["bbox_x1"]), float(row["bbox_y1"]))
                (x2, y2) = (float(row["bbox_x2"]), float(row["bbox_y2"]))
            except Exception:
                return None
            if layer == "term":
                target = str(term or "").strip().lower()
                values = {
                    str(row.get("term_id") or "").lower(),
                    str(row.get("term_name") or "").lower(),
                }
                if not target or target not in values:
                    return None
            elif layer == "axis":
                return None
            elif layer == "morphology" and (not row.get("role")):
                return None
            value = float(
                row.get("region_support_score") or row.get("max_term_support_score") or 0.0
            )
            label = str(
                row.get("term_name") or row.get("term_id") or row.get("role") or "formal support"
            )
            return {
                "region_id": row.get("region_id"),
                "x": x1,
                "y": y1,
                "w": x2 - x1,
                "h": y2 - y1,
                "value": value,
                "label": label,
                "color_key": str(row.get("role") or "formal"),
                "layer": layer,
                "role": row.get("role"),
                "term": row.get("term_name") or row.get("term_id"),
                "pcep": row.get("linked_slide_pcep_id"),
                "source": "frozen_formal_spatial_replay",
                "coord_source": "formal_level0_bbox",
            }
        geometry = self._patch_geometry(str(row.get("sample_id") or ""))
        grid_x = self._num(row.get("centroid_x"), row.get("patch_x"), row.get("bbox_x1"))
        grid_y = self._num(row.get("centroid_y"), row.get("patch_y"), row.get("bbox_y1"))
        if grid_x is None or grid_y is None:
            return None
        value = 0.0
        label = ""
        color_key = ""
        if layer == "morphology":
            morphs = self._parse_jsonish(row.get("top_morphologies"))
            if not morphs:
                return None
            top = morphs[0]
            value = float(top.get("score") or 0.0)
            label = str(top.get("id") or "morphology")
            color_key = label
        elif layer == "term":
            target = (term or "").strip().lower()
            if not target:
                return None
            for item in self._parse_jsonish(row.get("top_terms")):
                item_id = str(item.get("id") or "").strip()
                if item_id.lower() == target:
                    value = float(item.get("score") or 0.0)
                    label = item_id
                    color_key = "term"
                    break
            if not label:
                return None
        elif layer == "axis":
            target = (axis or "").strip().lower()
            if not target:
                return None
            for item in self._parse_jsonish(row.get("top_axes")):
                item_id = str(item.get("id") or "").strip()
                if item_id.lower() == target:
                    value = float(item.get("score") or 0.0)
                    label = item_id
                    color_key = "axis"
                    break
            if not label:
                return None
        else:
            value = float(row.get("routing_priority") or row.get("saliency") or 0.0)
            label = str(row.get("routing_bucket") or "saliency")
            color_key = label
        return {
            "region_id": row.get("region_id"),
            **self._grid_coords_to_image_box(grid_x, grid_y, geometry),
            "value": value,
            "label": label,
            "color_key": color_key,
            "layer": layer,
            "saliency": row.get("saliency"),
            "q_value": row.get("saliency_q_bh"),
            "source": "top_k_spatial_regions",
        }

    def _patch_geometry(self, case_id: str) -> dict[str, float]:
        bundle_path = self._find_bundle(case_id)
        if bundle_path is not None:
            key = self._path_cache_key(bundle_path)
            geometry_key = (str(bundle_path), case_id, key[1], key[2])
            cached = self._GEOMETRY_CACHE.get(geometry_key)
            if cached is not None:
                return cached
        patch_size = 512.0
        stride = 512.0
        downsampling = 1.0
        if bundle_path is not None:
            metadata_path = bundle_path.parent / "cellvit_patches" / case_id / "metadata.yaml"
            if metadata_path.exists():
                try:
                    metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8")) or {}
                    patch_size = float(metadata.get("patch_size") or patch_size)
                    overlap = float(metadata.get("patch_overlap") or 0.0)
                    downsampling = float(metadata.get("downsampling") or downsampling)
                    if downsampling <= 0:
                        base_mag = float(metadata.get("base_magnification") or 0.0)
                        mag = float(metadata.get("magnification") or 0.0)
                        downsampling = base_mag / mag if base_mag > 0 and mag > 0 else 1.0
                    patch_size = patch_size * downsampling
                    stride = (
                        (patch_size / downsampling - overlap) * downsampling
                        if 0.0 <= overlap < patch_size / downsampling
                        else patch_size
                    )
                except Exception:
                    stride = patch_size
        geometry = {"patch_size": patch_size, "stride": stride, "downsampling": downsampling}
        if bundle_path is not None:
            self._GEOMETRY_CACHE[geometry_key] = geometry
        if bundle_path is not None:
            metadata_path = bundle_path.parent / "cellvit_patches" / case_id / "metadata.yaml"
            if metadata_path.exists():
                try:
                    metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8")) or {}
                    geometry["orig_n_tiles_rows"] = float(metadata.get("orig_n_tiles_rows") or 0.0)
                    geometry["orig_n_tiles_cols"] = float(metadata.get("orig_n_tiles_cols") or 0.0)
                except Exception:
                    pass
        return geometry

    def _overlay_cache_key(
        self, case_id: str, layer: str, term: str | None, axis: str | None, limit: int
    ) -> tuple[str, str, str, str, int, str, int, int]:
        bundle_path = self._find_bundle(case_id)
        if bundle_path is None:
            return (case_id, layer or "", term or "", axis or "", int(limit), "", 0, 0)
        path_key = self._path_cache_key(bundle_path)
        return (
            case_id,
            (layer or "").lower(),
            (term or "").strip().lower(),
            (axis or "").strip().lower(),
            int(limit),
            str(bundle_path),
            path_key[1],
            path_key[2],
        )

    @staticmethod
    def _path_cache_key(path: Path) -> tuple[str, int, int]:
        stat = path.stat()
        return (str(path), int(stat.st_mtime_ns), int(stat.st_size))

    @staticmethod
    def _top_intensity_order(intensity: np.ndarray, limit: int) -> np.ndarray:
        arr = np.asarray(intensity, dtype=np.float32)
        n = max(0, min(int(limit), int(arr.shape[0])))
        if n <= 0:
            return np.asarray([], dtype=np.int64)
        if n >= int(arr.shape[0]):
            return np.argsort(-arr)
        candidates = np.argpartition(-arr, n - 1)[:n]
        return candidates[np.argsort(-arr[candidates])]

    @classmethod
    def _balanced_intensity_order(
        cls,
        intensity: np.ndarray,
        coord_x: np.ndarray,
        coord_y: np.ndarray,
        limit: int,
        geometry: dict[str, float],
    ) -> np.ndarray:
        arr = np.asarray(intensity, dtype=np.float32)
        n = max(0, min(int(limit), int(arr.shape[0])))
        if n <= 0:
            return np.asarray([], dtype=np.int64)
        if n >= int(arr.shape[0]):
            return cls._top_intensity_order(arr, n)
        top_n = max(1, int(round(n * 0.7)))
        top = cls._top_intensity_order(arr, top_n).tolist()
        selected = set((int(i) for i in top))
        remainder = n - len(selected)
        if remainder > 0:
            boxes = [
                cls._grid_coords_to_image_box(float(coord_x[i]), float(coord_y[i]), geometry)
                for i in range(arr.shape[0])
            ]
            spatial_order = sorted(
                range(arr.shape[0]),
                key=lambda i: (
                    float(boxes[i].get("grid_row") or 0.0),
                    float(boxes[i].get("grid_col") or 0.0),
                ),
            )
            if remainder >= len(spatial_order):
                candidates = spatial_order
            else:
                idx = np.linspace(0, len(spatial_order) - 1, remainder * 2, dtype=np.int64)
                candidates = [spatial_order[int(i)] for i in idx]
            for i in candidates:
                selected.add(int(i))
                if len(selected) >= n:
                    break
        return np.asarray(
            sorted(selected, key=lambda i: float(arr[i]), reverse=True), dtype=np.int64
        )

    @staticmethod
    def _select_fallback_overlays(
        overlays: list[dict[str, Any]], *, layer: str, limit: int
    ) -> list[dict[str, Any]]:
        n = max(1, int(limit))
        if len(overlays) <= n:
            return overlays
        layer = (layer or "").lower()
        if layer == "saliency":
            return sorted(
                overlays,
                key=lambda row: float(row.get("value") or row.get("saliency") or 0.0),
                reverse=True,
            )[:n]
        ordered = sorted(
            overlays,
            key=lambda row: (float(row.get("grid_row") or 0.0), float(row.get("grid_col") or 0.0)),
        )
        if n == 1:
            return [ordered[len(ordered) // 2]]
        idx = np.linspace(0, len(ordered) - 1, n, dtype=np.int64)
        return [ordered[int(i)] for i in idx]

    @staticmethod
    def _grid_coords_to_image_box(
        coord_x: float, coord_y: float, geometry: dict[str, float]
    ) -> dict[str, float]:
        patch_size = float(geometry.get("patch_size") or 512.0)
        stride = float(geometry.get("stride") or patch_size)
        n_rows = float(geometry.get("orig_n_tiles_rows") or 0.0)
        n_cols = float(geometry.get("orig_n_tiles_cols") or 0.0)
        if n_rows > 0 and n_cols > 0 and (coord_x <= n_rows + 1) and (coord_y <= n_cols + 1):
            grid_row = coord_x
            grid_col = coord_y
            coord_source = "cellvit_row_col_level0_stride"
        elif n_rows > 0 and n_cols > 0 and (coord_x <= n_cols + 1) and (coord_y <= n_rows + 1):
            grid_row = coord_y
            grid_col = coord_x
            coord_source = "cellvit_col_row_level0_stride"
        else:
            grid_row = coord_y
            grid_col = coord_x
            coord_source = "xy_grid_level0_stride"
        return {
            "x": float(grid_col) * stride,
            "y": float(grid_row) * stride,
            "w": patch_size,
            "h": patch_size,
            "grid_row": float(grid_row),
            "grid_col": float(grid_col),
            "grid_x": float(coord_x),
            "grid_y": float(coord_y),
            "coord_source": coord_source,
        }

    @staticmethod
    def _label_index(labels: np.ndarray, target: str | None) -> int | None:
        if not target:
            return None
        needle = str(target).strip().lower()
        lowered = [str(label).strip().lower() for label in labels.tolist()]
        for idx, label in enumerate(lowered):
            if label == needle:
                return idx
        for idx, label in enumerate(lowered):
            if needle and needle in label:
                return idx
        return None

    @staticmethod
    def _normalize_vector(values: np.ndarray) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        lo = float(np.nanpercentile(arr, 2))
        hi = float(np.nanpercentile(arr, 98))
        if hi <= lo:
            hi = float(np.max(arr))
            lo = float(np.min(arr))
        if hi <= lo:
            return np.zeros_like(arr, dtype=np.float32)
        return np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _top_named_scores(
        values: np.ndarray, labels: np.ndarray, top_n: int
    ) -> list[dict[str, Any]]:
        arr = np.asarray(values, dtype=np.float32)
        order = np.argsort(-arr)[: max(1, int(top_n))]
        return [
            {"rank": int(rank), "id": str(labels[idx]), "score": float(arr[idx])}
            for (rank, idx) in enumerate(order)
        ]

    def _public_region_like(self, row: dict[str, Any]) -> dict[str, Any]:
        overlay = self._row_to_overlay(row, layer="saliency", term=None, axis=None) or {}
        return {
            **overlay,
            "region_index": row.get("region_index"),
            "support_patch_count": row.get("support_patch_count"),
            "supporting_patch_indices": row.get("supporting_patch_indices"),
            "hotspot_significant": row.get("hotspot_significant"),
            "attention_score": row.get("attention_score"),
            "axis_margin": row.get("axis_margin"),
        }

    @staticmethod
    def _num(*values: Any) -> float | None:
        for value in values:
            try:
                if value is not None and pd.notna(value):
                    return float(value)
            except Exception:
                continue
        return None


def _is_reportable_drug_link(row: dict[str, Any]) -> bool:
    status = str(row.get("reportable_status") or "").lower()
    tier = str(row.get("evidence_tier") or "").lower()
    name = str(row.get("drug_name") or "")
    try:
        clinical_confidence = float(row.get("clinical_confidence") or 0.0)
    except Exception:
        clinical_confidence = 0.0
    if status in {"contextual_only", "not_reportable", "none", "nan", ""}:
        return False
    if tier in {"tier 4", "tier4", "preclinical_or_translational", ""} and clinical_confidence <= 0:
        return False
    if name.endswith("+") or name.upper() in {"ZN2+", "CD2+", "MG2+", "CA2+"}:
        return False
    return True
