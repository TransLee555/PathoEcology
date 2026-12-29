from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__:
    from .resources import asset_path
else:
    sys.path.insert(0, str(ROOT))
    from pipeline.resources import asset_path

FORMAL_ROOT = Path(asset_path("formal_core"))
UPSTREAM_CHECKPOINT = Path(asset_path("pathway_checkpoint"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path: Path, value: dict) -> None:
    temp = path.with_suffix(".tmp.json")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def finalize_case(
    *,
    out: Path,
    formal_root: Path,
    manifest: dict,
    wsi: Path,
    patch_dir: Path,
    base_dir: Path | None = None,
) -> dict:
    import jsonschema
    import pandas as pd
    from therapeutics.case_evidence import build_payload

    from pipeline.spatial_support import build_local_support

    provenance = json.loads((out / "formal_core_provenance.json").read_text())
    state = json.loads((out / "online_pcep_state.json").read_text())
    inputs = {
        k: sha256(Path(manifest[k]))
        for k in (
            "mechanism_path",
            "spatial_region_path",
            "spatial_edge_path",
            "spatial_support_path",
        )
    }
    base = base_dir or out / "base_therapeutics"
    ledger = base / "validated_execution.json"
    expected_names = [
        "term_gene_expansion.parquet",
        "candidate_target_features.parquet",
        "candidate_target_drugs.parquet",
        "sample_tx_evidence_chains.parquet",
        "therapeutic_hypothesis.jsonl",
    ]
    from therapeutics.reference_nomination import POLICY

    context = dict(
        sample_id=state["sample_id"],
        patient_id=state["patient_id"],
        cancer_type=state["cancer_type"],
        checkpoint=provenance["upstream_checkpoint_sha256"],
        patch_limit=0,
        background_threshold=provenance["upstream_background_threshold"],
    )
    previous = json.loads(ledger.read_text()) if ledger.exists() else {}
    disease_table = Path(asset_path("open_targets")) / "disease" / "disease.parquet"
    disease_hash = sha256(disease_table) if disease_table.is_file() else None
    reuse = previous.get("status") == "ok" and previous.get("input_hashes") == inputs
    reuse = (
        reuse
        and previous.get("nomination_policy") == POLICY
        and disease_hash is not None
        and previous.get("disease_table_sha256") == disease_hash
        and (previous.get("scoring_context") == context)
    )
    reuse = (
        reuse
        and bool(previous.get("output_hashes"))
        and all(
            (
                Path(p).is_file() and sha256(Path(p)) == h
                for (p, h) in previous.get("output_hashes", {}).items()
            )
        )
    )
    if not reuse and base_dir is None:
        save_json(out / "pathway_scoring_context.json", context)
        cmd = [
            sys.executable,
            "-m",
            "therapeutics.run_target_nomination",
            "--output-dir",
            str(base),
            "--scoring-context",
            str(out / "pathway_scoring_context.json"),
        ]
        for key in inputs:
            cmd.extend(["--" + key.replace("_", "-"), manifest[key]])
        subprocess.run(cmd, check=True, cwd=ROOT, env=os.environ.copy())
    for name in expected_names:
        path = base / name
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.suffix == ".parquet":
            table = pd.read_parquet(path)
            if not table.empty and set(table.sample_id.astype(str)) != {wsi.stem}:
                raise ValueError("Base therapeutic identity mismatch")
    payload = build_payload(
        formal_dir=out,
        base_dir=base,
        formal_root=formal_root,
        sample_id=wsi.stem,
        cancer_type=state["cancer_type"],
    )
    if (not base_dir or previous.get("nomination_policy") == POLICY) and payload.get(
        "formal_term_score_source", {}
    ).get("kind") == "canonical_upstream.term_scores":
        payload["pathway_scoring_context"] = context
        save_json(out / "therapeutics/ecology_therapeutic_payload.json", payload)
    save_json(
        ledger,
        {
            "status": "ok",
            "input_hashes": inputs,
            "scoring_context": context,
            "nomination_policy": previous.get("nomination_policy") if base_dir else POLICY,
            "disease_table_sha256": previous.get("disease_table_sha256")
            if base_dir
            else disease_hash,
            "reuse_authority": "explicit_user_validated_diagnostic_base"
            if base_dir
            else "pipeline_execution",
            "output_hashes": {str((base / n).resolve()): sha256(base / n) for n in expected_names},
        },
    )
    provenance.update(
        pcep_status="ok",
        projector=state["projector"],
        canonical_pcep_input=state["canonical_pcep_input"],
        canonical_pcep_lineage=state["canonical_lineage"],
        projector_sha256=state["projector_sha256"],
        pcep_inference_scope=state["inference_mode"],
        therapeutic_status="ok",
    )
    spatial = build_local_support(
        manifest=manifest, patch_dir=patch_dir, wsi=wsi, out=out, core_provenance=provenance
    )
    items = []
    for h in payload["therapeutic_hypotheses"]["target_hypotheses"]:
        items.append(
            dict(
                h,
                evidence_id=f"target:{h['target']}",
                case_id=wsi.stem,
                allowed_for_report=False,
                evidence_scope="target_only",
            )
        )
    pd.DataFrame(items).to_parquet(out / "evidence_items.parquet", index=False)
    save_json(
        out / "qa_index.json",
        {
            "case_id": wsi.stem,
            "terms": payload["formal_terms"],
            "targets": [
                h["target"] for h in payload["therapeutic_hypotheses"]["target_hypotheses"]
            ],
            "pceps": list(state["stable_pcep_z"]),
            "drugs": [
                h["drug"] for h in payload["therapeutic_hypotheses"]["eligible_drug_hypotheses"]
            ],
            "factual_authority": "deterministic_formal_evidence_executor",
        },
    )
    bundle = {
        "case_id": wsi.stem,
        "slide_id": wsi.stem,
        "patient_id": state["patient_id"],
        "cancer_type": state["cancer_type"],
        "wsi_uri": str(wsi.resolve()),
        "inference_mode": "prospective_frozen_out_of_sample",
        "reference_cohort_member": False,
        "pipeline_version": "gft78_B8_SEC330_online",
        "model_version": "formal_ecology_ssl_v1_epoch40_step106520",
        "scope_status": "unknown",
        "release_acceptance_status": "not_accepted",
        "recommendation_status": "not_a_treatment_recommendation",
    }
    for key, name in {
        "evidence_items_uri": "evidence_items.parquet",
        "txgame_uri": "therapeutics/ecology_therapeutic_payload.json",
        "qa_index_uri": "qa_index.json",
        "regions_uri": "formal_regions.parquet",
        "patch_evidence_uri": "formal_patch_evidence.parquet",
        "spatial_provenance_uri": "spatial_provenance.json",
        "pcep_state_uri": "online_pcep_state.json",
        "formal_core_uri": "formal_core_output.npz",
        "formal_provenance_uri": "formal_core_provenance.json",
    }.items():
        bundle[key] = str((out / name).resolve())
    bundle["report_uri"] = str((out / "report.json").resolve())
    bundle["mechanism_outputs_uri"] = manifest["mechanism_path"]
    bundle["patch_scores_npz_uri"] = manifest["patch_score_npz_path"]
    from spatial.descriptors import export_case_sec

    bundle["sec_state_uri"] = export_case_sec(out, manifest)["state_path"]
    schema = json.loads((ROOT / "pipeline/schemas/case_bundle.schema.json").read_text())
    jsonschema.validate(bundle, schema)
    valid_spatial = spatial["spatial_acceptance_status"] == "ok"
    bundle_path = (
        out.parent / "case_bundle.json" if valid_spatial else out / "case_bundle.diagnostic.json"
    )
    save_json(bundle_path, bundle)
    from vqa.evidence.ecology import adapt_formal_ecology_bundle

    report = adapt_formal_ecology_bundle(bundle, bundle_path=bundle_path)
    save_json(out / "report.json", report)
    provenance.update(
        case_bundle_status="ok" if valid_spatial else "diagnostic_not_accepted",
        spatial_status=spatial["spatial_acceptance_status"],
    )
    save_json(out / "formal_core_provenance.json", provenance)
    return {"bundle": str(bundle_path), "spatial": spatial, "therapeutics": payload["audit"]}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the pathway, spatial and molecular evidence records for a slide."
    )
    parser.add_argument("--gigapath-npz", type=Path, required=True)
    parser.add_argument("--conch-npz", type=Path, required=True)
    parser.add_argument("--morphology-npz", type=Path, required=True)
    parser.add_argument("--wsi-path", type=Path, required=True)
    parser.add_argument("--patch-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--formal-root", type=Path, default=FORMAL_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=FORMAL_ROOT / "training/best.pt")
    parser.add_argument("--upstream-checkpoint", type=Path, default=UPSTREAM_CHECKPOINT)
    parser.add_argument("--cancer-type", required=True)
    parser.add_argument("--cancer-type-id", type=int, required=True)
    parser.add_argument("--device", choices=["cuda:0"], default="cuda:0")
    parser.add_argument(
        "--core-only",
        action="store_true",
        help="Diagnostic core output only; never a completed web case.",
    )
    args = parser.parse_args()
    if {"Bowel": 0, "Kidney": 1, "Breast": 2, "Lung": 3}.get(
        args.cancer_type
    ) != args.cancer_type_id:
        raise ValueError("Explicit cancer context does not match canonical cancer_type_id")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    import numpy as np
    import pandas as pd
    import torch
    from reporting.ecology_core_runtime import (
        build_core_model,
        load_core_resources,
        tensorize_core_sample,
    )
    from reporting.ecology_self_supervision import MaskedEcologyConditionedMechanismModeling

    out = args.output_dir.resolve()
    if os.getenv("PATHOECO_DATA_ROOT"):
        out.relative_to(Path(os.environ["PATHOECO_DATA_ROOT"]).resolve())
    else:
        out.relative_to(ROOT)
    out.mkdir(parents=True, exist_ok=True)
    sid = args.wsi_path.stem
    if args.gigapath_npz.stem != sid or args.conch_npz.stem != sid:
        raise ValueError("Feature sample IDs must match the uploaded WSI")
    with (
        np.load(args.gigapath_npz, allow_pickle=False) as g,
        np.load(args.conch_npz, allow_pickle=False) as c,
    ):
        n = len(g["embeddings"])
        assert g["embeddings"].shape == (n, 1536) and c["embeddings"].shape == (n, 512)
        assert n > 0 and np.isfinite(g["embeddings"]).all() and np.isfinite(c["embeddings"]).all()
        assert all((np.array_equal(g[k], c[k]) for k in ("rows", "cols")))
        assert len(np.unique(np.column_stack([g["rows"], g["cols"]]), axis=0)) == n
        kept = int((g["background_ratio"] <= 0.5).sum())
    cache_contract = json.loads((args.formal_root / "train_cache/cache_metadata.json").read_text())
    resources = {
        "prior": ROOT / "configs/pathway_interaction_prior_v2_scored.csv",
        "graph": ROOT / "configs/pathway_interaction_graph_v1_1.parquet",
        "curated_axis_map": ROOT / "configs/datasets/panel_pancancer_curated_axis_map.parquet",
    }
    for name, path in resources.items():
        if sha256(path) != cache_contract[f"{name}_sha256"]:
            raise ValueError(f"Frozen resource hash mismatch: {name}")
    upstream = out / "canonical_upstream"
    upstream.mkdir(exist_ok=True)
    feature_dir = out / "input_gigapath"
    feature_dir.mkdir(exist_ok=True)
    feature_link = feature_dir / args.gigapath_npz.name
    if not feature_link.exists():
        feature_link.symlink_to(args.gigapath_npz.resolve())
    if feature_link.resolve() != args.gigapath_npz.resolve():
        raise ValueError("Staged GigaPath input points at a different source")
    provenance = {
        "schema": "pathoecology_gft78_B8",
        "inference_mode": "Joint pathway inference, fixed PCEP projection and auxiliary model",
        "sample_id": sid,
        "wsi_uri": str(args.wsi_path.resolve()),
        "reference_cohort_member": False,
        "clinical_outcomes_used": False,
        "CUDA_VISIBLE_DEVICES": os.environ["CUDA_VISIBLE_DEVICES"],
        "device": args.device,
        "feature_shapes": {"gigapath": [n, 1536], "conch": [n, 512]},
        "patch_order": "lexicographic PNG order, exact CONCH/GigaPath grid alignment",
        "upstream_background_threshold": 0.5,
        "expected_retained_patches": kept or n,
        "mechanism_coordinate_convention": "canonical [row,col] * 512; not level-0 viewer coordinates",
        "term_count": 728,
        "axis_count": 17,
        "resource_hashes": {k: sha256(v) for (k, v) in resources.items()},
        "input_hashes": {
            str(p.resolve()): sha256(p)
            for p in (args.gigapath_npz, args.conch_npz, args.morphology_npz)
        },
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256(args.checkpoint),
        "upstream_checkpoint": str(args.upstream_checkpoint.resolve()),
        "upstream_checkpoint_sha256": sha256(args.upstream_checkpoint),
        "upstream_model_role": "Joint spatial and whole-slide pathway predictor",
        "spatial_readout": "ST 6-NN plus coordinate detrending",
        "downstream_validation": "Frozen, exploratory",
        "auxiliary_core_role": "Additional evidence for the case report only",
        "legacy_core_used_by_pcep": False,
        "resolve_post_state_used_by_pcep": False,
    }
    from predictor.pathway_order import ORDER_SHA256

    provenance["term_order_sha256"] = ORDER_SHA256
    execution = upstream / "validated_execution.json"
    expected = upstream / "sample_mechanism_export_manifest_online.json"
    reuse = False
    if execution.exists() and expected.exists():
        previous = json.loads(execution.read_text())
        reuse = (
            previous.get("status") == "ok"
            and previous.get("inputs") == provenance["input_hashes"]
            and (previous.get("checkpoint_sha256") == provenance["upstream_checkpoint_sha256"])
            and (previous.get("cancer_type") == args.cancer_type)
            and (previous.get("cancer_type_id") == args.cancer_type_id)
        )
        reuse = reuse and json.loads(expected.read_text()).get("term_order_sha256") == ORDER_SHA256
        if reuse:
            reuse = all(
                (
                    Path(p).is_file() and sha256(Path(p)) == h
                    for (p, h) in previous.get("output_hashes", {}).items()
                )
            ) and bool(previous.get("output_hashes"))
    if not reuse:
        cmd = [
            sys.executable,
            str(ROOT / "pipeline/infer_pathways.py"),
            "--feature-dir",
            str(feature_dir),
            "--checkpoint",
            str(args.upstream_checkpoint),
            "--term-id-file",
            str(ROOT / "configs/datasets/panel_pancancer.txt"),
            "--term2axis-path",
            str(ROOT / "configs/datasets/panel_pancancer_curated_axis_incidence.parquet"),
            "--output-dir",
            str(upstream),
            "--output-prefix",
            "online",
            "--cancer-type",
            args.cancer_type,
            "--cancer-type-id",
            str(args.cancer_type_id),
            "--device",
            args.device,
            "--input-dim",
            "1536",
            "--morphology-npz",
            str(args.morphology_npz.resolve()),
            "--bulk-coord-scale",
            "512",
        ]
        print("Canonical input encoder:", json.dumps(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=ROOT, env=os.environ.copy())
    manifest = json.loads(expected.read_text())
    sidecar = Path(manifest["patch_score_npz_path"])
    with np.load(sidecar, allow_pickle=False) as scores:
        from predictor.pathway_order import validated_fields

        validated_fields(scores)
        if manifest.get("term_order_sha256") != ORDER_SHA256:
            raise ValueError("Invalid pathway export metadata")
    regions = pd.read_parquet(manifest["spatial_region_path"])
    motifs = pd.read_parquet(manifest["ecology_motif_path"])
    mechanism = pd.read_parquet(manifest["mechanism_path"])
    assert mechanism["sample_id"].astype(str).tolist() == [sid]
    assert len(regions) == (kept or n)
    terms = mechanism.iloc[0]["term_scores"]
    if isinstance(terms, str):
        terms = json.loads(terms)
    save_json(
        out / "online_pcep_state.json",
        dict(sample_id=sid, patient_id=sid, cancer_type=args.cancer_type),
    )
    from spatial.programs import project_cached_case

    state = project_cached_case(out)
    provenance.update(
        pcep_status="ok",
        pcep_input=state["source_B"],
        canonical_pcep_input=state["canonical_pcep_input"],
        canonical_pcep_lineage=state["canonical_lineage"],
        canonical_lineage=state["canonical_lineage"],
        projector=state["projector"],
        projector_sha256=state["projector_sha256"],
        pcep_inference_scope=state["inference_mode"],
    )
    (prior, graph, vocabulary, relations) = load_core_resources()
    assert len(vocabulary["term_ids"]) == 728 and len(vocabulary["axis_to_index"]) == 17
    (inputs, motif_inputs, graph_inputs, _) = tensorize_core_sample(
        sample_id=sid,
        patch_score_sidecar=sidecar,
        patch_metadata=regions,
        ecology_motifs=motifs[motifs.sample_id.astype(str) == sid].to_dict("records"),
        prior=prior,
        graph=graph,
        vocabulary=vocabulary,
        relation_vocabulary=relations,
        global_term_scores=terms,
        device=args.device,
    )
    output_paths = [
        Path(manifest[k])
        for k in (
            "patch_score_npz_path",
            "spatial_region_path",
            "ecology_motif_path",
            "mechanism_path",
        )
    ]
    save_json(
        execution,
        {
            "status": "ok",
            "inputs": provenance["input_hashes"],
            "checkpoint_sha256": provenance["upstream_checkpoint_sha256"],
            "cancer_type": args.cancer_type,
            "cancer_type_id": args.cancer_type_id,
            "output_hashes": {str(p): sha256(p) for p in output_paths},
        },
    )
    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    if int(checkpoint["epoch"]) != 39 or int(checkpoint["global_step"]) != 106520:
        raise ValueError("Checkpoint must be zero-based epoch 39 (epoch 40), step 106520")
    model = MaskedEcologyConditionedMechanismModeling(build_core_model(vocabulary)).to(args.device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    with torch.inference_mode():
        output = model(inputs, motif_inputs, graph_inputs, mode="pathway", mask_rate=0.0)[
            "core_output"
        ]
    arrays = {k: v.detach().cpu().numpy() for (k, v) in output.items() if torch.is_tensor(v)}
    assert arrays["U_total"].size == 2184 and all((np.isfinite(v).all() for v in arrays.values()))
    arrays["term_ids"] = np.asarray(vocabulary["term_ids"], dtype=str)
    arrays["role_names"] = np.asarray(["tumor", "immune", "stroma"], dtype=str)
    temp = out / "formal_core_output.tmp.npz"
    np.savez_compressed(temp, **arrays)
    temp.replace(out / "formal_core_output.npz")
    provenance.update(
        {
            "core_status": "ok",
            "checkpoint_epoch_zero_based": 39,
            "checkpoint_epoch": 40,
            "global_step": 106520,
            "core_output_sha256": sha256(out / "formal_core_output.npz"),
            "therapeutic_status": "not_executed",
            "case_bundle_status": "not_created",
        }
    )
    save_json(out / "formal_core_provenance.json", provenance)
    print("FROZEN_FORMAL_CORE_EXECUTION=PASS", flush=True)
    if not args.core_only:
        result = finalize_case(
            out=out,
            formal_root=args.formal_root,
            manifest=manifest,
            wsi=args.wsi_path,
            patch_dir=args.patch_dir,
        )
        if result["spatial"]["spatial_acceptance_status"] != "ok":
            raise RuntimeError(
                (
                    "Formal spatial contract mismatch: extraction geometry differs from locked "
                    "level-0 grid512. Diagnostic artifacts retained."
                )
            )


if __name__ == "__main__":
    main()
