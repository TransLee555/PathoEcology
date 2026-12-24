from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda : f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

def calibrate(internal_dir, destination=None):
    internal_dir = Path(internal_dir)
    with (internal_dir / '00_D8_SEC_SAMPLE_MANIFEST.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['split'] == 'train']
    if not rows:
        raise ValueError('No training patients for reference normalization')
    sources = []
    for row in rows:
        key = hashlib.sha1(row['sample_id'].encode()).hexdigest()
        fp = internal_dir / '05_D8_PATCH_CONTRIBUTION_FIELDS' / 'train' / f'{key}.npz'
        if not fp.is_file():
            raise FileNotFoundError(fp)
        sources.append(dict(sample_id=row['sample_id'], patient_id=row['patient_id'], field_path=str(fp), field_sha256=file_hash(fp)))
    sources.sort(key=lambda r: r['sample_id'])
    fingerprint = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    if destination and Path(destination).is_file():
        frozen = json.loads(Path(destination).read_text())
        if frozen.get('training_source_sha256') != fingerprint:
            raise ValueError('Training normalization sources changed; use a new output root')
        if frozen.get('recipe') != 'median_patient_mean_slide_role_rms_v1':
            raise ValueError('Training normalization recipe differs')
        return frozen
    patients = {}
    pceps = None
    for (i, source) in enumerate(sources, 1):
        with np.load(source['field_path'], allow_pickle=False) as z:
            ids = z['pcep_ids'].astype(str).tolist()
            if pceps is None:
                pceps = ids
            if pceps != ids:
                raise ValueError('Training PCEP dimension/order mismatch')
            raw = z['raw_signed_contribution'].astype(float)
            roles = z['role_index']
            if not np.isfinite(raw).all():
                raise ValueError('Nonfinite training contribution')
            slide = np.full((len(ids), 3), np.nan)
            for role in range(3):
                values = raw[roles == role]
                if len(values):
                    peak = np.max(np.abs(values), axis=0)
                    scaled = np.divide(values, peak[None, :], out=np.zeros_like(values), where=peak[None, :] > 0)
                    slide[:, role] = peak * np.sqrt(np.mean(scaled ** 2, axis=0))
            patients.setdefault(source['patient_id'], []).append(slide)
        if i % 500 == 0 or i == len(sources):
            print(f'TRAIN_REFERENCE {i}/{len(sources)}', flush=True)
    patient_values = []
    for slides in patients.values():
        stack = np.stack(slides)
        count = np.isfinite(stack).sum(axis=0)
        mean = np.divide(np.nansum(stack, axis=0), count, out=np.full_like(stack[0], np.nan), where=count > 0)
        patient_values.append(mean)
    tensor = np.stack(patient_values)
    if np.any(np.isfinite(tensor).sum(axis=0) == 0):
        raise ValueError('Morphology role absent throughout training calibration')
    scales = np.nanmedian(tensor, axis=0)
    frozen = dict(schema='SEC_CONTINUOUS_TRAIN_REFERENCE_V1', recipe='median_patient_mean_slide_role_rms_v1', calibration_split='train', pcep_ids=pceps, role_names=['tumor', 'til_rich', 'stroma'], scales=scales.tolist(), n_training_slides=len(sources), n_training_patients=len(patients), training_source_sha256=fingerprint, training_sources=sources, note='Frozen magnitude reference only; PCEP scores/coefficients are not refitted; no phenotype/outcome or external samples used')
    if destination:
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        tmp = destination.with_suffix('.tmp.json')
        tmp.write_text(json.dumps(frozen, indent=2, allow_nan=False) + '\n')
        tmp.replace(destination)
    return frozen
