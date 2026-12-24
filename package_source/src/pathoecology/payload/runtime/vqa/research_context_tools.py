from pathlib import Path
from collections import Counter

def tissue_summary(report):
    import numpy as np
    source = Path(report.get('spatial_evidence', {}).get('field_path', ''))
    if not source.is_file():
        raise FileNotFoundError('No registered patch-role field')
    with np.load(source, allow_pickle=False) as f:
        (roles, names) = (f['role_index'], [str(x) for x in f['role_names']])
        sample = str(f['sample_id'].item())
        if sample != str(report['sample_id']):
            raise ValueError('Tissue field belongs to another sample')
        counts = Counter((int(x) for x in roles))
        rows = [{'role': name, 'patch_count': counts[i], 'retained_patch_fraction': counts[i] / len(roles)} for (i, name) in enumerate(names)]
    return {'sample_id': sample, 'retained_patch_count': len(roles), 'tissue_roles': rows, 'source_path': str(source), 'scope': 'coarse image-predicted patch roles, not direct visual microscopy findings', 'unavailable_observations': 'Cellularity, stromal density, atypia, necrosis and cell-level identities were not recorded by this source. Do not invent them.'}

def validation_design(report, selected):
    return {'sample_id': report['sample_id'], 'selected_subjects': [{'type': x['type'], 'name': x['canonical']} for x in selected], 'source_path': str(Path(__file__).resolve()), 'scope': 'prospective measurement design; no patient assay has been performed', 'measurement_definitions': {'RNA_expression': 'Independent RNA measurement in a corresponding specimen or selected tissue region can test expression of registered pathway genes and an independently computed pathway score.', 'protein_abundance': 'A validated protein assay can test abundance of the named protein, if protein abundance is the proposed premise; RNA alone does not establish it.', 'activation': 'A mechanism-specific functional or activation-state assay is required to test an activation premise; total RNA or protein abundance alone does not establish activation.', 'spatial_origin': 'A spatial molecular assay or region-resolved independent measurement is required to test a proposed tissue location; bulk measurements do not localize it.', 'causality': 'A controlled perturbation with an appropriate functional readout is required to test a causal relationship; an observational association alone does not establish causality.'}, 'proposal_rule': 'Select a measurement matching the stated hypothesis and its source-supported premises. Any named gene must come from retrieved membership/reference records. Describe a proposed future test, not an existing finding or guaranteed outcome.'}
