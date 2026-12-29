from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pipeline.resources import asset_path, project_path


@dataclass(frozen=True)
class TherapeuticsConfig:
    OPEN_TARGETS_DIR: Path = Path(asset_path("open_targets"))
    DGIDB_DIR: Path = Path(asset_path("dgidb"))
    PROJECT_ROOT: Path = Path(project_path(""))
    OT_TARGET_DIR: Path = Path(asset_path("ot_targets"))
    OT_ASSOC_OVERALL_DIR: Path = Path(asset_path("ot_overall_associations"))
    OT_ASSOC_DATASOURCE_DIR: Path = Path(asset_path("ot_source_associations"))
    OT_EVIDENCE_REACTOME_DIR: Path = Path(asset_path("ot_reactome"))
    OT_EVIDENCE_CGC_DIR: Path = Path(asset_path("ot_cancer_gene_census"))
    OT_EVIDENCE_BIOMARKER_DIR: Path = Path(asset_path("ot_cancer_biomarkers"))
    OT_EVIDENCE_CLINICAL_DIR: Path = Path(asset_path("ot_clinical_precedence"))
    OT_DRUG_MOA_DIR: Path = Path(asset_path("ot_drug_mechanisms"))
    OT_GO_DIR: Path = Path(asset_path("ot_gene_ontology"))
    DGIDB_GENES_PATH: Path = Path(asset_path("dgidb_genes"))
    DGIDB_DRUGS_PATH: Path = Path(asset_path("dgidb_drugs"))
    DGIDB_INTERACTIONS_PATH: Path = Path(asset_path("dgidb_interactions"))
    DGIDB_CATEGORIES_PATH: Path = Path(asset_path("dgidb_categories"))
    TERM2AXIS_PATH: Path = Path(
        project_path("configs/datasets/panel_pancancer_curated_axis_map.parquet")
    )
    TERM_TABLE_PATH: Path = Path(project_path("vendor/PLM/pathways/term_table.parquet"))
    AXIS_KB_PATH: Path = Path(project_path("configs/datasets/panel_pancancer_curated_axis_kb.json"))
    AXIS_RELIABILITY_PATH: Path = Path(
        project_path("configs/datasets/panel_pancancer_curated_axis_reliability.csv")
    )
    AXIS_DIRECTION_EDGES_PATH: Path = Path(
        project_path("configs/datasets/panel_pancancer_curated_axis_direction_edges.parquet")
    )
    OMNIPATH_INTERCELL_PATH: Path = Path(
        project_path("vendor/PLM/pathways/omnipath_webservice_intercell__latest.tsv")
    )
    OMNIPATH_INTERACTIONS_PATH: Path = Path(
        project_path("vendor/PLM/pathways/omnipath_webservice_interactions__latest.tsv")
    )
    OMNIPATH_LR_CACHE_PATH: Path = Path(
        project_path("vendor/PLM/pathways/omnipath_lr_pairs.parquet")
    )
    DRUG_FDA_DIR: Path = Path(project_path("vendor/PLM/pathways/drug_fda"))
    SAMPLE_MECHANISM_OUTPUTS_PATH: Path = Path(asset_path("mechanism_outputs"))
    SPATIAL_REGION_OUTPUTS_PATH: Path = Path(asset_path("spatial_regions"))
    SPATIAL_EDGE_OUTPUTS_PATH: Path = Path(asset_path("spatial_edges"))
    SPATIAL_SUPPORT_OUTPUTS_PATH: Path = Path(asset_path("spatial_support"))
    OUTPUT_DIR: Path = Path(asset_path("therapeutics_outputs"))
    TERM_GENE_EXPANSION_PATH: Path = Path(asset_path("term_gene_expansion"))
    CANDIDATE_TARGET_FEATURES_PATH: Path = Path(asset_path("candidate_target_features"))
    CANDIDATE_TARGET_DRUGS_PATH: Path = Path(asset_path("candidate_target_drugs"))
    THERAPEUTIC_EVIDENCE_CHAINS_PATH: Path = Path(asset_path("therapeutic_evidence_chains"))
    THERAPEUTIC_HYPOTHESIS_JSONL_PATH: Path = Path(asset_path("therapeutic_hypotheses"))
    DEFAULT_DISEASE_NAME: str = "colorectal cancer"
    DEFAULT_CANCER_TYPE: str = "CRC"
    TOP_K_TERMS: int = 20
    TOP_K_AXES: int = 8
    TOP_K_TARGETS: int = 10
    TOP_K_DRUGS_PER_TARGET: int = 10
    MIN_TERM_SCORE: float = 0.0
    MIN_AXIS_SCORE: float = 0.0
    MIN_TARGET_SCORE_FOR_DRUG_LOOKUP: float = 0.35
    ALPHA_TERM_SUPPORT: float = 0.35
    BETA_AXIS_SUPPORT: float = 0.15
    GAMMA_REGION_SUPPORT: float = 0.2
    DELTA_OPEN_TARGETS: float = 0.2
    EPSILON_CLINICAL_PROXY: float = 0.1
    ZETA_LR_SUPPORT: float = 0.1
    LR_RECEPTOR_WEIGHT: float = 0.7
    LR_LIGAND_WEIGHT: float = 0.3
    LAMBDA_OT_OVERALL: float = 0.7
    LAMBDA_OT_DATASOURCE: float = 0.3
    C1_CGC: float = 0.4
    C2_CLINICAL_PRECEDENCE: float = 0.4
    C3_BIOMARKER: float = 0.2
    TARGET_GENE_SYMBOL_CANDIDATES: tuple[str, ...] = (
        "approvedSymbol",
        "symbol",
        "geneSymbol",
        "targetSymbol",
    )
    TARGET_ID_CANDIDATES: tuple[str, ...] = ("id", "targetId", "target_id")
    DISEASE_ID_CANDIDATES: tuple[str, ...] = ("diseaseId", "disease_id", "disease")
    DISEASE_NAME_CANDIDATES: tuple[str, ...] = ("diseaseName", "disease_name")
    ASSOCIATION_SCORE_CANDIDATES: tuple[str, ...] = ("score", "association_score", "overallScore")
    TARGET_SCORE_HIGH: float = 0.65
    TARGET_SCORE_MEDIUM: float = 0.45
    HOUSEKEEPING_GENE_PREFIXES: tuple[str, ...] = ("RPL", "RPS", "MRPL", "MRPS", "RPLP")
    HOUSEKEEPING_GENE_SYMBOLS: tuple[str, ...] = ("UBA52", "RPS27A", "RPS27L", "UBB", "UBC", "FAU")
    SPATIAL_ALPHA_LOCAL: float = 0.4
    SPATIAL_BETA_MULTI: float = 0.25
    SPATIAL_GAMMA_ADJ: float = 0.2
    SPATIAL_DELTA_MORPH: float = 0.15
    MIN_REGION_GENE_SUPPORT: float = 0.0001

    def ensure_output_dirs(self) -> None:
        self.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
