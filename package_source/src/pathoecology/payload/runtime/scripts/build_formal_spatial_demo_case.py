from __future__ import annotations
from pathoecology_runtime import asset_path as _release_asset, project_path as _release_project
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import torch
DEFAULT_FORMAL_ROOT = Path(_release_asset('resource_63329f2e40a3'))
DEFAULT_CANONICAL_CODE_ROOT = Path(_release_asset('resource_98d0fefd4acf'))
PATCH_SIZE_LEVEL0 = 512.0

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--formal-root', type=Path, default=DEFAULT_FORMAL_ROOT)
    parser.add_argument('--case-id', required=True)
    parser.add_argument('--canonical-code-root', type=Path, default=DEFAULT_CANONICAL_CODE_ROOT)
    parser.add_argument('--wsi-path', type=Path, default=None)
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    return parser.parse_args()

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda : handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def normalize_role(role: str) -> str:
    return {'til_rich': 'immune', 'til': 'immune'}.get(str(role), str(role))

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
    return sorted(components, key=lambda x: (min((int(rows[i]) for i in x)), min((int(cols[i]) for i in x)), x[0]))

def main() -> None:
    args = parse_args()
    formal_root = args.formal_root.resolve()
    case_id = str(args.case_id)
    case_dir = formal_root / 'training/pcep_downstream/12_formal_ecology_case_bundles' / case_id
    bundle_path = case_dir / 'case_bundle.json'
    evidence_path = case_dir / 'evidence_items.csv'
    checkpoint_path = formal_root / 'training/best.pt'
    groundwork_path = formal_root / 'training/program_groundwork_axis17/program_groundwork_axis17_reference.npz'
    for required in (bundle_path, evidence_path, checkpoint_path, groundwork_path):
        if not required.exists():
            raise FileNotFoundError(required)
    sys.path.insert(0, str(args.canonical_code_root.resolve()))
    from reporting.ecology_core_runtime import build_core_model, load_core_resources
    from reporting.ecology_self_supervision import MaskedEcologyConditionedMechanismModeling
    from reporting.patch_mechanism_evidence import load_patch_evidence
    cache_manifest = pd.read_csv(formal_root / 'train_cache/manifest.csv')
    matches = cache_manifest[cache_manifest['sample_id'].astype(str) == case_id]
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one train-cache row for {case_id}; found {len(matches)}')
    cache_row = matches.iloc[0]
    batch_dir = Path(json.loads((formal_root / 'train_cache/cache_metadata.json').read_text())['source_root']) / str(cache_row['source_batch'])
    export_manifest_path = next(batch_dir.glob('sample_mechanism_export_manifest_*.json'))
    export_manifest = json.loads(export_manifest_path.read_text(encoding='utf-8'))
    patch_manifest = pd.read_parquet(batch_dir / 'patch_store/patch_scores_manifest.parquet')
    patch_match = patch_manifest[patch_manifest['sample_id'].astype(str) == case_id]
    if len(patch_match) != 1:
        raise ValueError('Canonical patch sidecar row is missing or ambiguous')
    patch_npz = batch_dir / 'patch_store' / str(patch_match.iloc[0]['relative_path'])
    region_metadata_path = Path(export_manifest['spatial_region_path'])
    device = torch.device(args.device)
    (_, _, vocabulary, _) = load_core_resources()
    model = MaskedEcologyConditionedMechanismModeling(build_core_model(vocabulary)).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.eval()
    cache_payload = torch.load(formal_root / 'train_cache' / str(cache_row['cache_file']), map_location=device, weights_only=False)
    graph = torch.load(formal_root / 'train_cache/shared_graph.pt', map_location=device, weights_only=False)
    with torch.inference_mode():
        replay = model({k: v.to(device) if torch.is_tensor(v) else v for (k, v) in cache_payload['pathway_inputs'].items()}, {k: v.to(device) if torch.is_tensor(v) else v for (k, v) in cache_payload['motif_inputs'].items()}, {k: v.to(device) if torch.is_tensor(v) else v for (k, v) in graph.items()}, mode='pathway', mask_rate=0.0)['core_output']
    groundwork = np.load(groundwork_path, allow_pickle=True)
    ground_idx = np.where(groundwork['sample_id'].astype(str) == case_id)[0]
    if len(ground_idx) != 1:
        raise ValueError('Groundwork sample row is missing or ambiguous')
    expected_u = groundwork['U_total'][int(ground_idx[0])]
    replay_u = replay['U_total'].detach().cpu().reshape(-1).numpy()
    max_abs_error = float(np.max(np.abs(replay_u - expected_u)))
    relative_error = float(np.linalg.norm(replay_u - expected_u) / max(np.linalg.norm(expected_u), 1e-12))
    if relative_error > 1e-05:
        raise RuntimeError(f'Frozen replay does not reproduce locked U_total: relative_error={relative_error}')
    patch = load_patch_evidence(patch_npz, region_metadata_path, case_id, device='cpu')
    patch_index = patch['patch_index'].numpy().astype(int)
    grid_rows = patch['x'].numpy().astype(float)
    grid_cols = patch['y'].numpy().astype(float)
    term_ids = np.asarray(patch['term_ids'], dtype=str)
    term_scores = patch['term_scores'].numpy()
    patch_weights = patch['patch_weight'].numpy()
    roles = np.asarray([normalize_role(x) for x in patch['roles']], dtype=str)
    metadata = pd.read_parquet(region_metadata_path)
    metadata = metadata[metadata['sample_id'].astype(str) == case_id].sort_values('region_index').reset_index(drop=True)
    if not np.array_equal(metadata['region_index'].to_numpy(dtype=int), patch_index):
        raise ValueError('Patch metadata and dense sidecar indices are not aligned')
    evidence = pd.read_csv(evidence_path)
    provenance_pairs: dict[tuple[str, str], dict[str, Any]] = {}
    for row in evidence.to_dict('records'):
        key = (str(row.get('term_id') or ''), normalize_role(str(row.get('ecological_role') or '')))
        item = provenance_pairs.setdefault(key, {'term_name': str(row.get('term_name') or key[0]), 'pceps': set(), 'genes': set(), 'drugs': set(), 'ranks': set()})
        if row.get('pcep'):
            item['pceps'].add(str(row['pcep']))
        if row.get('gene_symbol'):
            item['genes'].add(str(row['gene_symbol']))
        if row.get('drug_name'):
            item['drugs'].add(str(row['drug_name']))
        if pd.notna(row.get('rank')):
            item['ranks'].add(int(row['rank']))
    term_to_index = {term: i for (i, term) in enumerate(term_ids)}
    missing_terms = sorted({term for (term, _) in provenance_pairs}.difference(term_to_index))
    if missing_terms:
        raise ValueError(f'Therapeutic provenance terms absent from canonical 728 tensor: {missing_terms}')
    top_k = 10
    patch_rows: list[dict[str, Any]] = []
    for (i, pidx) in enumerate(patch_index):
        order = np.argsort(-term_scores[i])[:top_k].tolist()
        required = [term_to_index[t] for (t, role) in provenance_pairs if role == roles[i]]
        chosen = order + [j for j in required if j not in order]
        for (rank, j) in enumerate(chosen, start=1):
            key = (str(term_ids[j]), str(roles[i]))
            link = provenance_pairs.get(key)
            patch_rows.append({'case_id': case_id, 'patch_index': int(pidx), 'grid_row': float(grid_rows[i]), 'grid_col': float(grid_cols[i]), 'x': float(grid_cols[i] * PATCH_SIZE_LEVEL0), 'y': float(grid_rows[i] * PATCH_SIZE_LEVEL0), 'bbox_x1': float(grid_cols[i] * PATCH_SIZE_LEVEL0), 'bbox_y1': float(grid_rows[i] * PATCH_SIZE_LEVEL0), 'bbox_x2': float((grid_cols[i] + 1.0) * PATCH_SIZE_LEVEL0), 'bbox_y2': float((grid_rows[i] + 1.0) * PATCH_SIZE_LEVEL0), 'role': str(roles[i]), 'source_role': str(patch['roles'][i]), 'term_id': str(term_ids[j]), 'term_name': str(link['term_name'] if link else term_ids[j]), 'term_rank_within_patch': int(np.where(np.argsort(-term_scores[i]) == j)[0][0] + 1), 'term_support_score': float(term_scores[i, j]), 'saliency': float(metadata.iloc[i]['saliency']), 'patch_weight': float(patch_weights[i]), 'is_therapeutic_provenance': bool(link), 'linked_slide_pcep_ids': json.dumps(sorted(link['pceps']) if link else []), 'source': 'frozen_formal_patch_term_evidence', 'pcep_semantics': 'slide_level_term_role_provenance_only'})
    patch_frame = pd.DataFrame(patch_rows)
    region_rows: list[dict[str, Any]] = []
    region_counter = 0
    for ((term_id, role), link) in sorted(provenance_pairs.items()):
        j = term_to_index[term_id]
        eligible = np.where(roles == role)[0]
        if not len(eligible):
            continue
        threshold = float(np.quantile(term_scores[eligible, j], 0.9))
        selected = [int(i) for i in eligible if float(term_scores[i, j]) >= threshold]
        for component in connected_components(selected, grid_rows, grid_cols):
            region_counter += 1
            region_id = f'FR{region_counter:03d}'
            rr = grid_rows[component]
            cc = grid_cols[component]
            scores = term_scores[component, j]
            region_rows.append({'case_id': case_id, 'region_id': region_id, 'bbox_x1': float(np.min(cc) * PATCH_SIZE_LEVEL0), 'bbox_y1': float(np.min(rr) * PATCH_SIZE_LEVEL0), 'bbox_x2': float((np.max(cc) + 1.0) * PATCH_SIZE_LEVEL0), 'bbox_y2': float((np.max(rr) + 1.0) * PATCH_SIZE_LEVEL0), 'role': role, 'term_id': term_id, 'term_name': link['term_name'], 'region_support_score': float(np.mean(scores)), 'max_term_support_score': float(np.max(scores)), 'selection_quantile': 0.9, 'selection_threshold': threshold, 'support_patch_count': len(component), 'supporting_patch_indices': json.dumps([int(patch_index[i]) for i in component]), 'linked_slide_pcep_id': ','.join(sorted(link['pceps'])), 'linked_gene_symbols': json.dumps(sorted(link['genes'])), 'linked_drug_names': json.dumps(sorted(link['drugs'])), 'linked_formal_ranks': json.dumps(sorted(link['ranks'])), 'source': 'frozen_formal_spatial_replay', 'pcep_semantics': 'slide_level_term_role_provenance_only'})
    region_frame = pd.DataFrame(region_rows).sort_values(['term_id', 'role', 'region_support_score'], ascending=[True, True, False]).reset_index(drop=True)
    spatial_dir = case_dir / 'spatial'
    spatial_dir.mkdir(parents=True, exist_ok=True)
    patch_output = spatial_dir / 'formal_patch_evidence.parquet'
    region_output = spatial_dir / 'formal_regions.parquet'
    provenance_output = spatial_dir / 'spatial_provenance.json'
    patch_frame.to_parquet(patch_output, index=False)
    region_frame.to_parquet(region_output, index=False)
    wsi_path = args.wsi_path.resolve() if args.wsi_path else None
    wsi_exists = bool(wsi_path and wsi_path.exists())
    provenance = {'schema': 'pathoecology_formal_spatial_demo_v1', 'case_id': case_id, 'slide_id': case_id, 'source_wsi_path': str(wsi_path) if wsi_path else None, 'source_wsi_available': wsi_exists, 'checkpoint_path': str(checkpoint_path), 'checkpoint_sha256': sha256(checkpoint_path), 'checkpoint_epoch_zero_based': int(checkpoint['epoch']), 'checkpoint_epoch_human': int(checkpoint['epoch']) + 1, 'global_step': int(checkpoint['global_step']), 'model_version': 'canonical_trainer_reference_v1', 'canonical_code_root': str(args.canonical_code_root.resolve()), 'replay_script': str(Path(__file__).resolve()), 'feature_definition': 'frozen formal 728-term x 3-role ecology state; patch rows expose canonical pre-aggregation term scores and morphology-derived role only', 'formal_core_replay_contract': 'locked zero-rate pathway export wrapper used by program_groundwork_axis17', 'u_total_replay_max_abs_error': max_abs_error, 'u_total_replay_relative_l2_error': relative_error, 'patch_encoder_feature_path': str(Path(export_manifest['feature_dir']) / f'{case_id}.npz'), 'formal_patch_term_sidecar': str(patch_npz), 'formal_patch_source_checkpoint': str(export_manifest['checkpoint']), 'patch_count': int(len(patch_index)), 'patch_evidence_rows': int(len(patch_frame)), 'region_count': int(len(region_frame)), 'coordinate_system': 'WSI level-0 pixels derived from canonical (row,col) patch grid with fixed 512-pixel stride and 512-pixel patch size', 'source_coordinate_fields': {'grid_row': 'formal x', 'grid_col': 'formal y'}, 'spatial_aggregation_method': 'for each therapeutic provenance term/role pair, select the within-role top decile and join 8-neighbor contiguous grid patches', 'pcep_projection': 'not performed', 'pcep_spatial_semantics': 'local term/role support linked to slide-level PCEP mechanistic provenance; no direct patch-level PCEP assignment', 'mixed_spatial_sources': False, 'alternate_region_edge_support_tables_attached': False}
    provenance_output.write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    backup = case_dir / 'case_bundle.pre_formal_spatial.json'
    if not backup.exists():
        shutil.copy2(bundle_path, backup)
    bundle = json.loads(bundle_path.read_text(encoding='utf-8'))
    bundle['regions_uri'] = 'spatial/formal_regions.parquet'
    bundle['patch_evidence_uri'] = 'spatial/formal_patch_evidence.parquet'
    bundle['spatial_provenance_uri'] = 'spatial/spatial_provenance.json'
    if wsi_exists:
        bundle['wsi_uri'] = str(wsi_path)
    bundle_path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({'case_id': case_id, 'patches': int(len(patch_index)), 'patch_evidence_rows': int(len(patch_frame)), 'regions': int(len(region_frame)), 'u_total_replay_relative_l2_error': relative_error, 'source_wsi_available': wsi_exists, 'outputs': [str(patch_output), str(region_output), str(provenance_output)]}, indent=2))
if __name__ == '__main__':
    main()
