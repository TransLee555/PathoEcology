from pathlib import Path
import json, os, sys
ROOT = Path(__file__).resolve().parent
DEFAULT_NAMES = {'resource_083774776e3d': 'paper', 'resource_dcacd14ae419': 'cps_mechanism_gigapath_tx', 'resource_88715399e68b': 'HMU-C_mechanism_gigapath_tx', 'resource_082da0476028': 'mechanism_gigapath_tx', 'resource_e3b15d460c41': 'her2_mechanism_gigapath_tx', 'resource_d7d5142b71a9': 'jch_her2_mechanism_gigapath_tx', 'resource_a7e865445143': 'frozen_physical_graph_spec.json', 'resource_63329f2e40a3': 'canonical_trainer_reference_v1', 'pathway_checkpoint': 'best_joint.pt', 'python_cellvit': 'python', 'python_analysis': 'python', 'python_gigapath': 'python', 'cellvit_script': 'main_extraction.py', 'conch_root': 'CONCH_main', 'resource_bbec8d704bbd': 'best.pt', 'resource_98d0fefd4acf': 'PathoEcology_release', 'resource_3289ab741795': 'pathoecology_formal_ecology_ssl_v1', 'resource_a29ae1187996': 'Open_Targets', 'resource_c6c4968c7faa': 'DGIdb', 'resource_c40b5af4e7a6': 'target', 'resource_12373d67cd30': 'association_overall_direct', 'resource_91bd405aac86': 'association_by_datasource_direct', 'resource_348b164fb6aa': 'evidence_reactome', 'resource_7bc8c3a062bd': 'evidence_cancer_gene_census', 'resource_ed718a09c42e': 'evidence_cancer_biomarkers', 'resource_43ba2b2fb0f5': 'evidence_clinical_precedence', 'resource_6a150eca7a27': 'drug_mechanism_of_action', 'resource_d1e49a2f145d': 'go', 'resource_70895bd5a765': 'genes.tsv', 'resource_cac19b0f9585': 'drugs.tsv', 'resource_f568280e3a53': 'interactions.tsv', 'resource_6a8d6f9cecc4': 'categories.tsv', 'resource_7fcac577f921': 'sample_mechanism_outputs.parquet', 'resource_60cbd2184db0': 'sample_mechanism_spatial_regions.parquet', 'resource_da3bcf6ce2f1': 'sample_mechanism_spatial_edges.parquet', 'resource_80ef4c335c95': 'sample_mechanism_spatial_support.parquet', 'resource_5ffb6e27b121': 'therapeutics_outputs', 'resource_5bcc98676cd7': 'term_gene_expansion.parquet', 'resource_2e820e442740': 'candidate_target_features.parquet', 'resource_7593f1b418fe': 'candidate_target_drugs.parquet', 'resource_771de882ed40': 'sample_tx_evidence_chains.parquet', 'resource_6bcc6c8d6a66': 'therapeutic_hypothesis.jsonl'}

def project_path(relative):
    return str(ROOT / relative)

def asset_path(key):
    paths = json.loads(os.environ.get('PATHOECO_RESOURCE_PATHS_JSON', '{}'))
    if key in paths:
        return str(Path(paths[key]).expanduser())
    if key.startswith('python_'):
        return sys.executable
    return str(ROOT.parent / 'assets' / 'unavailable' / key / DEFAULT_NAMES.get(key, key))
