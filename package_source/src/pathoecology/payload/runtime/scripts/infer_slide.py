from __future__ import annotations
import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Sequence
import numpy as np
import pandas as pd
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
import torch
from torch.utils.data import DataLoader, Dataset
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from experiments.bowel_baseline.model import load_axis_projection
from experiments.bowel_baseline.data import collate_bulk_batch
import joint_gft as joint
from pathway_inference import MorphologyPatchLookup, build_model, export_patch_spatial_evidence, _topk_named_scores_1d
LOGGER = logging.getLogger('infer_slide')

class ExternalBulkNPZDataset(Dataset):

    def __init__(self, feature_dir: Path, term_count: int, cancer_type: str, cancer_type_id: int, max_patches: int=0, background_threshold: float=0.5, coord_scale: float=512.0, recursive: bool=False, skip_invalid_npz: bool=False) -> None:
        self.feature_dir = Path(feature_dir).expanduser().resolve()
        self.term_count = int(term_count)
        self.cancer_type = str(cancer_type)
        self.cancer_type_id = int(cancer_type_id)
        self.max_patches = int(max_patches)
        self.background_threshold = float(background_threshold)
        self.coord_scale = float(coord_scale)
        candidates = sorted(self.feature_dir.rglob('*.npz') if recursive else self.feature_dir.glob('*.npz'))
        valid_paths: List[Path] = []
        invalid_paths: List[tuple[Path, str]] = []
        for path in candidates:
            try:
                with np.load(path, allow_pickle=False) as data:
                    if 'embeddings' not in data.files:
                        invalid_paths.append((path, f'missing embeddings (keys={sorted(data.files)})'))
                        continue
            except Exception as exc:
                invalid_paths.append((path, f'{type(exc).__name__}: {exc}'))
                continue
            valid_paths.append(path)
        if invalid_paths and (not skip_invalid_npz):
            preview = '; '.join((f'{path.name}: {reason}' for (path, reason) in invalid_paths[:5]))
            raise RuntimeError(f"Found {len(invalid_paths)} invalid NPZ archive(s) under {self.feature_dir}; expected an 'embeddings' array. First: {preview}. Point --feature-dir at the GigaPath directory or pass --skip-invalid-npz.")
        if invalid_paths:
            LOGGER.warning('Skipped %d invalid NPZ archive(s) under %s', len(invalid_paths), self.feature_dir)
        self.paths = valid_paths
        if not self.paths:
            scope = 'recursively under' if recursive else 'under'
            raise RuntimeError(f'No valid GigaPath *.npz files found {scope} {self.feature_dir}')

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        npz_path = self.paths[index]
        sample_id = npz_path.stem
        embeddings,xy,background=joint.align([npz_path])
        rows,cols=xy.astype('f').T
        if background is not None:
            keep = background <= self.background_threshold
            if keep.sum() > 0:
                embeddings = embeddings[keep]
                if rows is not None and cols is not None:
                    rows = rows[keep]
                    cols = cols[keep]
        if self.max_patches > 0 and embeddings.shape[0] > self.max_patches:
            select = np.random.default_rng(seed=index).choice(embeddings.shape[0], size=self.max_patches, replace=False)
            embeddings = embeddings[select]
            if rows is not None and cols is not None:
                rows = rows[select]
                cols = cols[select]
        if rows is not None and cols is not None:
            coords = np.stack([rows, cols], axis=1).astype(np.float32)
        else:
            coords = np.zeros((embeddings.shape[0], 2), dtype=np.float32)
        if self.coord_scale not in (0.0, 1.0):
            coords = coords * self.coord_scale
        return {'patches': torch.from_numpy(embeddings.copy()), 'coords': torch.from_numpy(coords.copy()), 'target': torch.zeros(self.term_count, dtype=torch.float32), 'sample_id': sample_id, 'cancer_type': self.cancer_type, 'cancer_type_id': torch.tensor(self.cancer_type_id, dtype=torch.long), 'clinical_stage': '', 'clinical_grade': ''}

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='Label-free external inference for PathoEcology')
    ap.add_argument('--feature-dir', type=Path, required=True, help='Directory with external *.npz files')
    ap.add_argument('--checkpoint', type=Path, required=True, help='Trained PathoEcology checkpoint')
    ap.add_argument('--term-id-file', type=Path, required=True, help='Term id list used by checkpoint')
    ap.add_argument('--term2axis-path', type=Path, default=PROJECT_ROOT / 'configs/datasets/panel_pancancer_curated_axis_incidence.parquet')
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--output-prefix', type=str, default='external')
    ap.add_argument('--cancer-type', type=str, default='Bowel')
    ap.add_argument('--cancer-type-id', type=int, default=0)
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--max-samples', type=int, default=0)
    ap.add_argument('--max-patches', type=int, default=0)
    ap.add_argument('--recursive', action='store_true', help='Search recursively below --feature-dir for NPZ archives.')
    ap.add_argument('--skip-invalid-npz', action='store_true', help='Ignore NPZ archives that do not contain an embeddings array.')
    ap.add_argument('--background-threshold', type=float, default=0.5)
    ap.add_argument('--bulk-coord-scale', type=float, default=512.0)
    ap.add_argument('--morphology-npz', type=Path, action='append', default=[])
    ap.add_argument('--patch-score-npz', type=Path, default=None, help='Optional compressed cache with full patch x term and patch x axis scores for interactive heatmaps.')
    ap.add_argument('--mechanism-only', action='store_true', help='Export sample-level term/axis profiles only; skip patch-level spatial evidence.')
    ap.add_argument('--input-dim',type=int,choices=[1536],default=1536)
    ap.add_argument('--hidden-dim', type=int, default=768)
    ap.add_argument('--shared-dim', type=int, default=768)
    ap.add_argument('--mechanism-dim', type=int, default=64)
    ap.add_argument('--mechanism-heads', type=int, default=8)
    ap.add_argument('--mechanism-layers', type=int, default=1)
    ap.add_argument('--bulk-mamba-backend', choices=['vendor', 'stub'], default='vendor')
    ap.add_argument('--bulk-mamba-scan-backend', choices=['cuda', 'python'], default='cuda')
    ap.add_argument('--bulk-mamba-layers', type=int, default=2)
    ap.add_argument('--bulk-mamba-state-dim', type=int, default=16)
    ap.add_argument('--bulk-mamba-patch-size', type=int, default=256)
    ap.add_argument('--bulk-mamba-max-width', type=int, default=110000)
    ap.add_argument('--bulk-mamba-max-height', type=int, default=110000)
    ap.add_argument('--st-spatial-mamba-max-grid-cells', type=int, default=32768)
    ap.add_argument('--bulk-spatial-mamba-max-grid-cells', type=int, default=32768)
    ap.add_argument('--bulk-mamba-dropout', type=float, default=0.1)
    ap.add_argument('--bulk-mamba-inner-layernorms', action='store_true')
    return ap.parse_args()

def _load_term_ids(path: Path) -> List[str]:
    term_ids = [line.strip() for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]
    if not term_ids:
        raise RuntimeError(f'No term ids loaded from {path}')
    return term_ids

def _align_cancer_embeddings(model: torch.nn.Module, state_dict: Dict[str, torch.Tensor], device: torch.device) -> None:
    key = 'cancer_type_embeddings.weight'
    if key not in state_dict:
        return
    target_shape = tuple(state_dict[key].shape)
    embed = getattr(model, 'cancer_type_embeddings', None)
    current_shape = None if embed is None else tuple(embed.weight.shape)
    if current_shape == target_shape:
        return
    new_embed = torch.nn.Embedding(target_shape[0], target_shape[1], device=device, dtype=state_dict[key].dtype)
    model.cancer_type_embeddings = new_embed
    model.cancer_type_vocab_size = target_shape[0]
    LOGGER.info('Adjusted cancer_type_embeddings to %s (was %s)', target_shape, current_shape)

def _load_checkpoint(model: torch.nn.Module, checkpoint: Path, device: torch.device) -> None:
    ckpt = torch.load(Path(checkpoint).expanduser().resolve(), map_location=device)
    state_dict = ckpt.get('model_state') or ckpt.get('model_state_dict') or ckpt.get('state_dict') or ckpt
    _align_cancer_embeddings(model, state_dict, device)
    model.load_state_dict(state_dict, strict=True)

def _vector_to_dict(vector: torch.Tensor, labels: Sequence[str]) -> Dict[str, float]:
    vector = vector.detach().cpu().float().view(-1)
    return {str(label): float(vector[idx].item()) for (idx, label) in enumerate(labels)}

def export_mechanism_outputs_unlabeled(model: torch.nn.Module, loader: DataLoader, device: torch.device, term_ids: Sequence[str], axis_ids: Sequence[str], output_path: Path, max_samples: int=0, top_terms: int=5, top_axes: int=3) -> int:
    rows: List[Dict[str, Any]] = []
    processed = 0
    model.eval()
    with torch.no_grad():
        for batch in loader:
            samples = batch if isinstance(batch, list) else [batch]
            for sample in samples:
                patches = torch.nan_to_num(sample['patches'].to(device), nan=0.0, posinf=0.0, neginf=0.0)
                coords = torch.nan_to_num(sample['coords'].to(device), nan=0.0, posinf=0.0, neginf=0.0)
                cancer_type_id = sample.get('cancer_type_id')
                if torch.is_tensor(cancer_type_id):
                    cancer_type_id = cancer_type_id.to(device)
                out,support=joint.bulk(model,sample['patches'],sample['coords'],sample['cancer_type'])
                term_profile = out['term_profile'].squeeze(0)
                axis_profile = term_profile.masked_fill(~support,0.) @ model.axis_projection_matrix
                top_scores=term_profile.masked_fill(~support,float('-inf'))
                term_profile=term_profile.masked_fill(~support,0.)
                rows.append({'sample_id': sample.get('sample_id', f'sample_{processed:04d}'), 'patch_count': int(patches.shape[0]), 'cancer_type': sample.get('cancer_type', 'unknown'), 'clinical_stage': sample.get('clinical_stage', ''), 'clinical_grade': sample.get('clinical_grade', ''), 'bulk_supported': support.cpu().tolist(), 'top_terms': _topk_named_scores_1d(top_scores.detach().cpu(), term_ids, top_terms), 'top_axes': _topk_named_scores_1d(axis_profile.detach().cpu(), axis_ids, top_axes), 'term_scores': _vector_to_dict(term_profile, term_ids), 'axis_scores': _vector_to_dict(axis_profile, axis_ids)})
                processed += 1
                if max_samples > 0 and processed >= max_samples:
                    break
            if max_samples > 0 and processed >= max_samples:
                break
    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(output_path, index=False)
    LOGGER.info('Exported %d mechanism rows to %s', len(rows), output_path)
    return len(rows)

def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(message)s')
    term_ids = _load_term_ids(args.term_id_file)
    from pathway_order import require_predictor_order
    order_hash=require_predictor_order(term_ids)
    axis_proj = load_axis_projection(term_ids, args.term2axis_path)
    dataset = ExternalBulkNPZDataset(feature_dir=args.feature_dir, term_count=len(term_ids), cancer_type=args.cancer_type, cancer_type_id=args.cancer_type_id, max_patches=args.max_patches, background_threshold=args.background_threshold, coord_scale=args.bulk_coord_scale, recursive=args.recursive, skip_invalid_npz=args.skip_invalid_npz)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_bulk_batch)
    device = torch.device(args.device if args.device != 'cuda' or torch.cuda.is_available() else 'cpu')
    model=joint.load_model(args.checkpoint,term_ids,axis_proj,device)
    dataset.cancer_type_id=model.organs[args.cancer_type]
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix.strip() or 'external'
    mechanism_path = out_dir / f'sample_mechanism_outputs_{prefix}.parquet'
    region_path = out_dir / f'sample_mechanism_spatial_regions_{prefix}.parquet'
    edge_path = out_dir / f'sample_mechanism_spatial_edges_{prefix}.parquet'
    support_path = out_dir / f'sample_mechanism_spatial_support_{prefix}.parquet'
    spatial_jsonl_path = out_dir / f'sample_mechanism_spatial_{prefix}.jsonl'
    patch_score_npz_path = args.patch_score_npz or out_dir / f'sample_mechanism_patch_scores_{prefix}.npz'
    axis_field_path = out_dir / f'sample_mechanism_axis_fields_{prefix}.parquet'
    ecology_motif_path = out_dir / f'sample_mechanism_ecology_motifs_{prefix}.parquet'
    ecology_summary_path = out_dir / f'sample_mechanism_ecology_summary_{prefix}.parquet'
    manifest_path = out_dir / f'sample_mechanism_export_manifest_{prefix}.json'
    sample_count = export_mechanism_outputs_unlabeled(model=model, loader=loader, device=device, term_ids=term_ids, axis_ids=axis_proj.axis_ids, output_path=mechanism_path, max_samples=args.max_samples, top_terms=5, top_axes=3)
    spatial_stats: Dict[str, Any]
    if args.mechanism_only:
        spatial_stats = {'skipped': True, 'reason': 'mechanism_only'}
    else:
        morph_paths = [Path(path) for path in args.morphology_npz or []]
        morphology_lookup = MorphologyPatchLookup(morph_paths) if morph_paths else None
        spatial_stats = export_patch_spatial_evidence(model=model, loader=loader, device=device, term_ids=term_ids, axis_ids=axis_proj.axis_ids, spatial_region_path=region_path, spatial_edge_path=edge_path, spatial_support_path=support_path, spatial_jsonl_path=spatial_jsonl_path, max_samples=args.max_samples, top_terms=5, top_axes=3, edge_k=8, morphology_lookup=morphology_lookup, bulk_coord_scale=float(args.bulk_coord_scale), patch_score_npz_path=patch_score_npz_path)
    manifest = {'sample_count': int(sample_count), 'term_count': int(len(term_ids)), 'axis_count': int(len(axis_proj.axis_ids)), 'checkpoint': str(Path(args.checkpoint).expanduser().resolve()), 'feature_dir': str(Path(args.feature_dir).expanduser().resolve()), 'cancer_type': args.cancer_type, 'cancer_type_id': int(args.cancer_type_id), 'bulk_coord_scale': float(args.bulk_coord_scale), 'mechanism_only': bool(args.mechanism_only), 'mechanism_path': str(mechanism_path), 'spatial_region_path': str(region_path), 'spatial_edge_path': str(edge_path), 'spatial_support_path': str(support_path), 'spatial_jsonl_path': str(spatial_jsonl_path), 'patch_score_npz_path': str(patch_score_npz_path), 'axis_field_path': str(axis_field_path), 'ecology_motif_path': str(ecology_motif_path), 'ecology_summary_path': str(ecology_summary_path), 'spatial_stats': spatial_stats}
    manifest.update(term_order_sha256=order_hash,encoder_order=list(joint.NAMES),input_dim=1536,epoch=78,model_cancer_type_id=dataset.cancer_type_id,
        spatial_field='st_term_scores',pool_field='term_scores',bulk_support=model.bulk_support.tolist(),st_support=model.st_support.tolist(),
        patch_scope='all retained patches by default',downstream='Frozen projections require revalidation')
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    LOGGER.info('Done.')
    LOGGER.info('Mechanism: %s', mechanism_path)
    if not args.mechanism_only:
        LOGGER.info('Spatial regions: %s', region_path)
        LOGGER.info('Spatial edges: %s', edge_path)
        LOGGER.info('Spatial support: %s', support_path)
        LOGGER.info('Axis fields: %s', axis_field_path)
        LOGGER.info('Ecology motifs: %s', ecology_motif_path)
        LOGGER.info('Ecology summary: %s', ecology_summary_path)
    LOGGER.info('Manifest: %s', manifest_path)
if __name__ == '__main__':
    main()
