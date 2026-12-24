from __future__ import annotations
from pathoecology_runtime import asset_path as _release_asset, project_path as _release_project
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
ROOT = Path(_release_project(''))
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from frozen_sec.core import compute
from frozen_sec.role_relations import compute_relations
from task.coupled_fields.relational_core import physical_components, ROLE_PAIRS, ROLES
from frozen_sec.normalization import calibrate
from frozen_sec.geometry import external_geometry, SPEC_PATH
PAPER = Path(_release_asset('resource_083774776e3d'))
INTERNAL = PAPER / 'spatial_inputs'
EXTERNAL = PAPER / 'external_spatial_inputs'
COHORTS = {'CPS': (_release_asset('resource_dcacd14ae419'), 'cps'), 'HMU-C': (_release_asset('resource_88715399e68b'), 'HMU-C'), 'YALE_NAT': (_release_asset('resource_082da0476028'), 'Yale_NAT'), 'PURDUE_HER2': (_release_asset('resource_e3b15d460c41'), 'her2'), 'JCH_HER2': (_release_asset('resource_d7d5142b71a9'), 'jch_her2'), **{f'NANJING_{c}': (f'<configured-resource>/{c}_mechanism_gigapath_tx', c) for c in 'ABCDEF'}}
TABLES = ('c1_curves', 'c1_intervals', 'c2_summaries', 'c2_curves', 'c2_intervals', 'c3_summaries', 'c3_curves')

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda : f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

def atomic_json(path, payload):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + f'.tmp.{os.getpid()}')
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)

def scalar(z, name):
    return str(z[name].item())

def discover(args):
    jobs = []
    if args.scope in ('all', 'internal'):
        source = args.internal_dir
        with (source / '00_D8_SEC_SAMPLE_MANIFEST.csv').open() as f:
            internal_meta = {r['sample_id']: r for r in csv.DictReader(f)}
        files = sorted((source / '05_D8_PATCH_CONTRIBUTION_FIELDS').glob('*/*.npz'))
        if not files:
            raise FileNotFoundError(f'No internal contribution fields: {source}')
        for fp in files:
            with np.load(fp, allow_pickle=False) as z:
                sid = scalar(z, 'sample_id')
                meta = internal_meta[sid]
                graph = scalar(z, 'source_graph_path')
                if not Path(graph).is_file():
                    raise FileNotFoundError(graph)
                jobs.append(dict(field_path=str(fp), graph_path=graph, cohort='TCGA', sample_id=sid, patient_id=meta['patient_id'], split=meta['split'], cancer_type=meta['cancer_type'], geometry='canonical_tissue_simplicial_complex'))
        if len(files) != len(internal_meta):
            raise ValueError('Internal field/manifest count mismatch; refusing a partial full export')
    if args.scope in ('all', 'external'):
        dirs = sorted((args.external_dir / '05_D8_PATCH_CONTRIBUTION_FIELDS').iterdir())
        expected = set(COHORTS)
        found = {p.name for p in dirs if p.is_dir()}
        if expected != found:
            raise ValueError(f'External cohort set differs: missing={expected - found}, extra={found - expected}')
        expected_samples = pd.read_parquet(args.external_dir / 'source_data/external_D8_PCEP_scores.parquet')
        expected_keys = set(zip(expected_samples.cohort.astype(str), expected_samples.sample_id.astype(str)))
        observed_keys = set()
        for directory in dirs:
            if not directory.is_dir():
                continue
            (folder, prefix) = COHORTS[directory.name]
            edge_path = Path(folder) / f'sample_mechanism_spatial_edges_{prefix}.parquet'
            if not edge_path.is_file():
                raise FileNotFoundError(edge_path)
            for fp in sorted(directory.glob('*.npz')):
                with np.load(fp, allow_pickle=False) as z:
                    sid = scalar(z, 'sample_id')
                    observed_keys.add((directory.name, sid))
                    jobs.append(dict(field_path=str(fp), graph_path=str(edge_path), cohort=directory.name, sample_id=sid, patient_id=scalar(z, 'patient_id'), split=scalar(z, 'split'), cancer_type=scalar(z, 'cancer_type'), geometry='legacy_external_knn_graph_no_faces'))
        if observed_keys != expected_keys:
            raise ValueError(f'External cache/score-table sample mismatch: {len(observed_keys)} vs {len(expected_keys)}')
    keys = [(j['cohort'], j['sample_id']) for j in jobs]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate cohort/sample_id')
    if args.max_samples_per_cohort:
        (selected, counts) = ([], {})
        for job in jobs:
            co = job['cohort']
            counts[co] = counts.get(co, 0) + 1
            if counts[co] <= args.max_samples_per_cohort:
                selected.append(job)
        jobs = selected
    if not jobs:
        raise ValueError('No samples selected')
    return jobs

def load_geometry(job, field, external_rule=None):
    if external_rule is None:
        external_rule = 'canonical-lattice' if job.get('geometry') == 'canonical_external_lattice_simplicial_complex' else 'legacy-knn'
    if job['cohort'] == 'TCGA':
        with np.load(job['graph_path'], allow_pickle=False) as z:
            edges = z['physical_edge_index'].astype(np.int64)
            faces = z['physical_face_index'].astype(np.int64)
    elif external_rule == 'canonical-lattice':
        (edges, faces, _) = external_geometry(field)
    else:
        d = pd.read_parquet(job['graph_path'], filters=[('sample_id', '==', job['sample_id'])])
        n = len(field['role_index'])
        if d.empty:
            edges = np.empty((2, 0), np.int64)
        else:
            a = d.src_region_id.map(lambda s: int(str(s).rsplit('_', 1)[-1])).to_numpy(np.int64)
            b = d.dst_region_id.map(lambda s: int(str(s).rsplit('_', 1)[-1])).to_numpy(np.int64)
            ok = (a >= 0) & (b >= 0) & (a < n) & (b < n) & (a != b)
            edges = np.unique(np.c_[np.minimum(a[ok], b[ok]), np.maximum(a[ok], b[ok])], axis=0).T
        faces = np.empty((3, 0), np.int64)
        if edges.shape[1] != int(field['edge_count']):
            raise ValueError('External reconstructed graph edge count differs from frozen cache')
    n = len(field['role_index'])
    if edges.shape[0] != 2 or faces.shape[0] != 3:
        raise ValueError('Invalid physical complex dimensions')
    if edges.size and (edges.min() < 0 or edges.max() >= n):
        raise ValueError('Physical edge index out of bounds')
    if faces.size and (faces.min() < 0 or faces.max() >= n):
        raise ValueError('Physical face index out of bounds')
    if faces.size:
        e = {tuple(sorted(pair)) for pair in edges.T.tolist()}
        for (a, b, c) in faces.T:
            if any((tuple(sorted(pair)) not in e for pair in ((a, b), (a, c), (b, c)))):
                raise ValueError('Face boundary missing from physical graph')
    return (edges, faces)

def process(job, config, out):
    fp = Path(job['field_path'])
    with np.load(fp, allow_pickle=False) as z:
        field = {key: z[key] for key in z.files}
    if scalar(field, 'sample_id') != job['sample_id']:
        raise ValueError('Contribution field sample identity mismatch')
    if tuple(field['role_names'].astype(str)) != ('tumor', 'til_rich', 'stroma'):
        raise ValueError('Role order mismatch')
    (edges, faces) = load_geometry(job, field, config.get('external_geometry', 'legacy-knn'))
    graph_hash = hashlib.sha256(edges.tobytes() + faces.tobytes()).hexdigest()
    identity = hashlib.sha256((job['cohort'] + '\x00' + job['sample_id']).encode()).hexdigest()
    cache = Path(out) / 'cache' / job['cohort'] / identity
    cache.mkdir(parents=True, exist_ok=True)
    hashes = dict(field_sha256=sha256(fp), graph_array_sha256=graph_hash, method_sha256=config['method_sha256'])
    complete = cache / 'complete.json'
    if complete.is_file():
        record = json.loads(complete.read_text())
        if record['hashes'] != hashes:
            raise ValueError('Frozen source/config changed; use a new output directory')
        for (filename, digest) in record['output_sha256'].items():
            if not (cache / filename).is_file() or sha256(cache / filename) != digest:
                raise ValueError('Completed cache output missing/corrupt; remove that sample cache and rerun')
        return dict(**job, cache=str(cache), status='RESUMED')
    shape = field['shape_branchwise_quantile'].astype(float)
    raw = field['raw_signed_contribution'].astype(float)
    roles = field['role_index'].astype(int)
    pceps = field['pcep_ids'].astype(str).tolist()
    if pceps != config['reference_pcep_ids']:
        raise ValueError('Contribution PCEP order differs from frozen training reference')
    if shape.shape != raw.shape or len(roles) != len(shape):
        raise ValueError('Contribution array dimensions disagree')
    if not np.isfinite(shape).all() or not np.isfinite(raw).all():
        raise ValueError('Nonfinite contribution field')
    if not np.array_equal(np.sign(shape), np.sign(raw)):
        raise ValueError('Raw/quantile contribution signs disagree')
    if np.max(np.abs(shape), initial=0) >= 1:
        raise ValueError('Expected empirical midpoint quantiles strictly inside (-1,1)')
    if np.max(np.abs(field['reconstruction_error']), initial=0) > config['reconstruction_tolerance']:
        raise ValueError('Frozen PCEP reconstruction error exceeds gate')
    xy = np.c_[field['x'], field['y']].astype(float)
    if not np.isfinite(xy).all():
        raise ValueError('Nonfinite coordinates')
    reuse_record = None
    if config['reuse_v3_dir']:
        previous = Path(config['reuse_v3_dir']) / 'cache' / job['cohort'] / identity
        reuse_record = json.loads((previous / 'complete.json').read_text())
        expected = dict(field_sha256=hashes['field_sha256'], graph_array_sha256=graph_hash, method_sha256=config['reuse_v3_method_sha256'])
        if reuse_record['hashes'] != expected:
            raise ValueError('V3 cached field/input identity differs')
        for (name, digest) in reuse_record['output_sha256'].items():
            if sha256(previous / name) != digest:
                raise ValueError(f'V3 cache checksum differs: {name}')
        payload = json.loads((previous / 'features.json').read_text())
        result = {k + '_features': {key: np.nan if value is None else value for (key, value) in payload[k].items()} for k in ('c1', 'c2')}
        result['baseline_features'] = {key: np.nan if value is None else value for (key, value) in payload['baseline'].items()}
        for name in TABLES[:5]:
            result[name] = pd.read_parquet(previous / f'{name}.parquet').to_dict('records')
        with np.load(previous / 'c1_full_filtration.npz', allow_pickle=False) as z:
            result.update(c1_summary=z['summaries'], c1_support=z['support'])
        with np.load(previous / 'c2_continuous_fields.npz', allow_pickle=False) as z:
            for (key, expected_array) in (('pcep_ids', np.asarray(pceps)), ('role_index', roles), ('x', xy[:, 0]), ('y', xy[:, 1]), ('bandwidths', np.asarray(config['bandwidths']))):
                if not np.array_equal(z[key], expected_array):
                    raise ValueError(f'V3 cached field axis differs: {key}')
            result.update(coupled_scores=z['coupled_scores'], continuous_weights=z['continuous_weights'], role_rms_scales=z['role_rms_scales'])
        result.update(compute_relations(result['coupled_scores'], roles, edges, faces, physical_components(len(roles), edges), pceps, config['bandwidths'], config['score_grid'], ROLE_PAIRS, ROLES, config['curve_pceps']))
    else:
        result = compute(shape, raw, roles, xy, edges, faces, pceps, np.asarray(config['c1_curve_grid']), config['bandwidths'], config['score_grid'], config['curve_pceps'], np.asarray(config['reference_scales']))
    meta = {key: job[key] for key in ('cohort', 'sample_id', 'patient_id', 'split', 'cancer_type', 'geometry')}
    filenames = []
    for name in TABLES:
        d = pd.DataFrame(result[name])
        if name == 'c1_intervals' and d.empty:
            d = pd.DataFrame(columns=['pcep', 'role', 'sign', 'homology', 'birth_strength', 'death_strength', 'persistence'])
        if name == 'c2_intervals' and d.empty:
            d = pd.DataFrame(columns=['pcep', 'role_pair', 'sign', 'bandwidth', 'channel', 'defined', 'homology', 'birth_score', 'death_score', 'persistence'])
        if name == 'c3_curves' and d.empty:
            d = pd.DataFrame(columns=['pcep', 'role_pair', 'sign', 'bandwidth', 'defined', 'face_based', 'score_threshold', 'map', 'homology', 'domain_betti', 'joint_betti', 'kernel_rank', 'image_rank', 'cokernel_rank', 'mixed_components', 'active_vertices', 'active_edges', 'active_faces', 'cross_role_edges', 'terminal_geometry_qc'])
        for (key, value) in meta.items():
            d[key] = value
        dest = cache / f'{name}.parquet'
        tmp = dest.with_suffix('.tmp.parquet')
        d.to_parquet(tmp, index=False)
        tmp.replace(dest)
        filenames.append(dest.name)
    score_key = 'reference_pcep_score' if job['cohort'] == 'TCGA' else 'matrix_pcep_score'
    feature_payload = dict(meta=meta, c1=result['c1_features'], c2=result['c2_features'], c3=result['c3_features'], baseline=result['baseline_features'], pcep={p: float(v) for (p, v) in zip(pceps, field[score_key])})
    for kind in ('c1', 'c2', 'c3', 'baseline'):
        feature_payload[kind] = {k: v if np.isfinite(v) else None for (k, v) in feature_payload[kind].items()}
    atomic_json(cache / 'features.json', feature_payload)
    filenames.append('features.json')
    npz = cache / 'c1_full_filtration.npz'
    with (cache / 'c1_full_filtration.tmp.npz').open('wb') as f:
        np.savez_compressed(f, summaries=result['c1_summary'], support=result['c1_support'], pcep_ids=np.asarray(pceps))
    (cache / 'c1_full_filtration.tmp.npz').replace(npz)
    filenames.append(npz.name)
    fields_path = cache / 'c2_continuous_fields.npz'
    with (cache / 'c2_continuous_fields.tmp.npz').open('wb') as f:
        np.savez_compressed(f, coupled_scores=result['coupled_scores'], continuous_weights=result['continuous_weights'], role_rms_scales=result['role_rms_scales'], pcep_ids=np.asarray(pceps), role_index=roles, x=xy[:, 0], y=xy[:, 1], bandwidths=np.asarray(config['bandwidths']), role_pair_names=np.asarray(['tumor_til_rich', 'tumor_stroma', 'til_rich_stroma']), sign_names=np.asarray(['positive', 'negative']), physical_edge_index=edges, physical_face_index=faces)
    (cache / 'c2_continuous_fields.tmp.npz').replace(fields_path)
    filenames.append(fields_path.name)
    atomic_json(complete, dict(hashes=hashes, **meta, n_patches=len(roles), n_edges=edges.shape[1], n_faces=faces.shape[1], reused_v3_method_sha256=None if reuse_record is None else config['reuse_v3_method_sha256'], max_abs_reconstruction_error=float(np.max(np.abs(field['reconstruction_error']), initial=0)), output_sha256={name: sha256(cache / name) for name in filenames}))
    return dict(**job, cache=str(cache), status='OK')

def aggregate(results, out):
    out = Path(out)
    source = out / 'source_data'
    source.mkdir(exist_ok=True)
    import pyarrow as pa
    import pyarrow.parquet as pq
    for (kind, filename) in (('c1', 'SEC_V4_C1.parquet'), ('c2', 'SEC_V4_C2.parquet'), ('c3', 'SEC_V4_ROLE_RELATIONS.parquet'), ('baseline', 'SEC_V4_BASELINES.parquet'), ('pcep', 'FROZEN_PCEP_SCORES.parquet')):
        tmp = source / (filename + '.tmp')
        first = json.loads((Path(results[0]['cache']) / 'features.json').read_text())
        meta_keys = list(first['meta'])
        feature_keys = list(first[kind])
        schema = pa.schema([(key, pa.string()) for key in meta_keys] + [(key, pa.float64()) for key in feature_keys])
        with pq.ParquetWriter(tmp, schema, compression='snappy') as writer:
            for offset in range(0, len(results), 64):
                batch = []
                for result in results[offset:offset + 64]:
                    payload = json.loads((Path(result['cache']) / 'features.json').read_text())
                    if list(payload[kind]) != feature_keys or list(payload['meta']) != meta_keys:
                        raise ValueError('Feature/metadata schema differs across frozen samples')
                    batch.append({**payload['meta'], **payload[kind]})
                writer.write_table(pa.Table.from_pylist(batch, schema=schema))
        tmp.replace(source / filename)
    pd.DataFrame([{**{k: r[k] for k in ('cohort', 'sample_id', 'patient_id', 'split', 'cancer_type', 'geometry')}, **{name + '_path': str(Path(r['cache']) / (name + '.parquet')) for name in TABLES}} for r in results]).to_csv(source / 'SEC_V4_CURVE_MANIFEST.csv', index=False)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scope', choices=('all', 'internal', 'external'), default='all')
    ap.add_argument('--internal-dir', type=Path, default=INTERNAL)
    ap.add_argument('--external-dir', type=Path, default=EXTERNAL)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--reuse-v3-dir', type=Path, default=None, help='Reuse checksummed frozen V3 fields; compute only new role-map ranks')
    ap.add_argument('--external-geometry', choices=('legacy-knn', 'canonical-lattice'), default='legacy-knn')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--max-samples-per-cohort', type=int, default=0)
    ap.add_argument('--c1-curve-grid', type=float, nargs='+', default=[0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
    ap.add_argument('--bandwidths', type=float, nargs='+', default=[1, 2, 4, 8])
    ap.add_argument('--score-grid', type=float, nargs='+', default=[0, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8])
    ap.add_argument('--curve-pceps', nargs='+', default=None)
    ap.add_argument('--preflight-only', action='store_true')
    args = ap.parse_args()
    if args.workers < 1 or args.max_samples_per_cohort < 0:
        ap.error('workers must be positive and sample limit nonnegative')
    q = np.asarray(args.c1_curve_grid)
    if len(q) < 2 or q[0] != 0 or np.any(np.diff(q) <= 0) or (not np.all(np.isfinite(q))) or (q[-1] >= 1):
        ap.error('q grid must increase strictly from 0 to a value below 1')
    h = np.asarray(args.bandwidths)
    if not len(h) or not np.all(np.isfinite(h)) or np.any(h <= 0) or np.any(np.diff(h) <= 0):
        ap.error('bandwidths must be finite, positive and strictly increasing')
    score = np.asarray(args.score_grid)
    if not len(score) or not np.all(np.isfinite(score)) or score[0] < 0 or (score[-1] > 1) or np.any(np.diff(score) <= 0):
        ap.error('score grid must be finite and increase strictly within [0,1]')
    if args.out_dir.resolve() in (args.internal_dir.resolve(), args.external_dir.resolve()):
        ap.error('Output must be separate from frozen input directories')
    if args.reuse_v3_dir and args.out_dir.resolve() == args.reuse_v3_dir.resolve():
        ap.error('Output must be separate from reused V3 results')
    if args.reuse_v3_dir and args.scope in ('all', 'external') and (args.external_geometry == 'canonical-lattice'):
        ap.error('Changed external geometry requires recomputing fields; omit --reuse-v3-dir')
    jobs = discover(args)
    if args.external_geometry == 'canonical-lattice':
        for job in jobs:
            if job['cohort'] != 'TCGA':
                job['geometry'] = 'canonical_external_lattice_simplicial_complex'
    code_hashes = {str(p): sha256(p) for p in (Path(__file__), Path(__file__).with_name('core.py'), Path(__file__).with_name('normalization.py'), Path(__file__).with_name('role_relations.py'), Path(__file__).with_name('geometry.py'), SPEC_PATH, ROOT / 'task/topology/phase_c_core.py', ROOT / 'task/coupled_fields/relational_core.py')}
    if not args.preflight_only:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    normalization = calibrate(args.internal_dir, None if args.preflight_only else args.out_dir / 'NORMALIZATION.json')
    config = dict(schema='D8_SEC_CONTINUOUS_FIELD_V4_ROLE_INCLUSION_RANKS', c1_curve_grid=q.tolist(), bandwidths=h.tolist(), score_grid=score.tolist(), curve_pceps=args.curve_pceps, scope=args.scope, max_samples_per_cohort=args.max_samples_per_cohort, internal_dir=str(args.internal_dir.resolve()), external_dir=str(args.external_dir.resolve()), reconstruction_tolerance=0.0001, code_sha256=code_hashes, weight='a=max(sign*raw_contribution,0); w=a/(a+s_role); s_role fixed from training-patient median mean-slide RMS; not normalized per sample', reference_scales=normalization['scales'], reference_pcep_ids=normalization['pcep_ids'], normalization_training_source_sha256=normalization['training_source_sha256'], target_field='R_B(i)=sum_{j in same physical component,role B} exp(-d_ij^2/(2h^2))*w_j / sum_{j in same component} exp(-d_ij^2/(2h^2))', coupled_field='F_A_to_B(i)=w_i*R_B(i); joint field uses F_A_to_B on A vertices and F_B_to_A on B vertices', C1='unchanged quantile-based C1; C1 plotting grid has no role in C2', C2='superlevel PH of continuous amplitude-coupled fields on fixed source-role and joint role-pair physical complexes', support='all source/joint morphology-role patches in components containing both roles; no contribution threshold or nearest-witness selection; zero/opposite-sign weights enter terminal score zero', terminal='terminal essential counts/score-zero components describe fixed geometry and are QC only; exact Betti-score integrals include essential births extended to score zero', implementation='full finite-grid Gaussian FFT convolution or exact blocked all-pairs Gaussian sum; no radius cutoff', scales='four prespecified bandwidths 1,2,4,8 frozen coordinate units; not a validated optimal scale; not multiparameter persistence', geometry='frozen TCGA triangulation; external legacy KNN edges with no faces; H1 not directly comparable', units='coupled score dimensionless; bandwidth in frozen patch coordinate units, not verified microns', outcome_labels_used=False, method_validation_status='new measurement; population robustness and endpoint validation pending', role_relations='GF2 ranks of A->joint, B->joint and disjoint mono-role union->joint at every score event; exact rank integrals; no full kernel/image/cokernel interval pairing', relation_geometry_gate='<=2 incident faces per edge and H2=0; no-face external graphs have no filling signal and are not comparable to triangulated H1', activity_constraint='all maps share exactly the same coupled score; F_i=w_i*R_other(i)<=w_i, so averaging cannot bypass the own-amplitude upper bound', reuse_v3_dir=None if args.reuse_v3_dir is None else str(args.reuse_v3_dir.resolve()), reuse_v3_method_sha256=None, external_geometry=args.external_geometry, external_geometry_spec_sha256=sha256(SPEC_PATH) if args.external_geometry == 'canonical-lattice' else None, external_edge_paths={co: str(Path(folder) / f'sample_mechanism_spatial_edges_{prefix}.parquet') for (co, (folder, prefix)) in COHORTS.items()})
    if args.external_geometry == 'canonical-lattice':
        config['geometry'] = 'frozen TCGA local lattice triangulation and external triangulation by the identical frozen local lattice rule; algorithm units are patch_grid, not verified microns'
    if args.reuse_v3_dir:
        original = json.loads((args.reuse_v3_dir / 'METHOD_MANIFEST.json').read_text())
        if original.get('schema') != 'D8_SEC_CONTINUOUS_COUPLED_FIELD_V3_FIXED_TRAIN_SCALE':
            raise ValueError('Reuse requires an original V3 result directory')
        for key in ('reference_scales', 'reference_pcep_ids', 'normalization_training_source_sha256', 'bandwidths', 'score_grid', 'c1_curve_grid', 'curve_pceps', 'target_field', 'coupled_field'):
            if original[key] != config[key]:
                raise ValueError(f'V3 reuse definition differs: {key}')
        if original['method_sha256'] != json.loads((args.reuse_v3_dir / 'logs/SUMMARY.json').read_text())['method_sha256']:
            raise ValueError('V3 reuse manifest/summary differs')
        config['reuse_v3_method_sha256'] = original['method_sha256']
    config['method_sha256'] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    summary = dict(n_samples=len(jobs), cohorts={c: sum((j['cohort'] == c for j in jobs)) for c in sorted({j['cohort'] for j in jobs})})
    print(json.dumps(summary, indent=2), flush=True)
    if args.preflight_only:
        for job in jobs:
            with np.load(job['field_path'], allow_pickle=False) as f:
                load_geometry(job, f, args.external_geometry)
        print('PREFLIGHT_PASS', flush=True)
        return
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / 'logs').mkdir(exist_ok=True)
    method_path = out / 'METHOD_MANIFEST.json'
    if method_path.exists() and json.loads(method_path.read_text()) != config:
        raise ValueError('Method/input selection differs from existing output; use a new directory')
    atomic_json(method_path, config)
    jobs_path = out / 'INPUT_MANIFEST.json'
    if jobs_path.exists() and json.loads(jobs_path.read_text()) != jobs:
        raise ValueError('Input sample set changed; use a new output directory')
    atomic_json(jobs_path, jobs)
    (results, errors) = ([], [])
    started = time.time()

    def collect(job, fn):
        try:
            results.append(fn())
        except Exception as exc:
            errors.append(dict(cohort=job['cohort'], sample_id=job['sample_id'], error=repr(exc)))
            print('ERROR', errors[-1], flush=True)
        done = len(results) + len(errors)
        print(f'SEC_V4 {done}/{len(jobs)} errors={len(errors)} elapsed_min={(time.time() - started) / 60:.1f}', flush=True)
    if args.workers == 1:
        for job in jobs:
            collect(job, lambda job=job: process(job, config, str(out)))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(process, job, config, str(out)): job for job in jobs}
            for future in as_completed(futures):
                collect(futures[future], future.result)
    pd.DataFrame(errors, columns=['cohort', 'sample_id', 'error']).to_csv(out / 'logs/ERRORS.csv', index=False)
    if errors:
        raise RuntimeError(f'{len(errors)} failures; partial caches retained; rerun same command after repair')
    results.sort(key=lambda r: (r['cohort'], r['sample_id']))
    aggregate(results, out)
    records = [json.loads((Path(r['cache']) / 'complete.json').read_text()) for r in results]
    pd.DataFrame([{key: r[key] for key in ('cohort', 'sample_id', 'patient_id', 'geometry', 'n_patches', 'n_edges', 'n_faces')} for r in records]).to_csv(out / 'source_data/SEC_V4_GEOMETRY_QC.csv', index=False)
    summary.update(method_sha256=config['method_sha256'], elapsed_min=(time.time() - started) / 60, max_abs_reconstruction_error=max((r['max_abs_reconstruction_error'] for r in records)), n_resumed=sum((r['status'] == 'RESUMED' for r in results)), status='COMPLETE')
    atomic_json(out / 'logs/SUMMARY.json', summary)
    print(json.dumps(summary, indent=2), flush=True)
if __name__ == '__main__':
    main()
