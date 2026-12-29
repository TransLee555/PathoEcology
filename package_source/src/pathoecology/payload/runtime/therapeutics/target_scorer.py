from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .config import TherapeuticsConfig
from .report_contract import infer_cancer_context_details


@dataclass
class TargetScoreComponents:
    gene_symbol: str
    term_support: float
    axis_support: float
    region_support: float
    lr_support: float
    ot_support: float
    clinical_proxy: float
    final_target_score: float


def safe_norm_dict(score_dict: dict[str, float]) -> dict[str, float]:
    if not score_dict:
        return {}
    vals = [float(v) for v in score_dict.values()]
    vmax = max(vals) if vals else 1.0
    if vmax <= 0:
        return {k: 0.0 for k in score_dict}
    return {k: float(v) / vmax for (k, v) in score_dict.items()}


def extract_top_items(
    score_dict: dict[str, float], top_k: int, min_score: float = 0.0
) -> list[tuple[str, float]]:
    items = [(k, float(v)) for (k, v) in score_dict.items() if float(v) >= min_score]
    items.sort(key=lambda x: x[1], reverse=True)
    return items[:top_k]


def compute_term_support(expanded_term_gene_df: pd.DataFrame) -> pd.DataFrame:
    out_cols = [
        "sample_id",
        "gene_symbol",
        "term_support",
        "term_support_raw",
        "term_support_count",
    ]
    if expanded_term_gene_df is None or expanded_term_gene_df.empty:
        return pd.DataFrame(columns=out_cols)
    work = expanded_term_gene_df.copy()
    if "term_score" not in work.columns:
        work["term_score"] = 0.0
    work["term_score"] = pd.to_numeric(work["term_score"], errors="coerce").fillna(0.0)
    if "pathway_support_weight" not in work.columns:
        work["pathway_support_weight"] = 1.0
    work["pathway_support_weight"] = pd.to_numeric(
        work["pathway_support_weight"], errors="coerce"
    ).fillna(1.0)
    if "term_gene_support" not in work.columns:
        work["term_gene_support"] = work["term_score"] * work["pathway_support_weight"]
    else:
        work["term_gene_support"] = pd.to_numeric(
            work["term_gene_support"], errors="coerce"
        ).fillna(0.0)
    raw = work.groupby(["sample_id", "gene_symbol"], as_index=False).agg(
        term_support_raw=("term_gene_support", "max" if "reference_event" in work else "sum"),
        term_support_count=("term_id", "nunique"),
    )
    vmax = raw.groupby("sample_id")["term_support_raw"].transform("max")
    vmax = vmax.replace(0.0, np.nan)
    raw["term_support"] = (raw["term_support_raw"] / vmax).fillna(0.0).clip(0.0, 1.0)
    return raw[out_cols]


def compute_axis_support(
    sample_df: pd.DataFrame,
    expanded_term_gene_df: pd.DataFrame,
    term2axis_df: pd.DataFrame,
    cfg: TherapeuticsConfig,
) -> pd.DataFrame:
    out_cols = [
        "sample_id",
        "gene_symbol",
        "axis_support",
        "axis_support_raw",
        "axis_support_count",
    ]
    if expanded_term_gene_df is None or expanded_term_gene_df.empty:
        return pd.DataFrame(columns=out_cols)
    axis_col = "curated_axis_id" if "curated_axis_id" in term2axis_df.columns else "axis_id"
    if axis_col not in term2axis_df.columns:
        raise KeyError("term2axis_df must contain 'curated_axis_id' or 'axis_id'")
    t2a = (
        term2axis_df[["term_id", axis_col]]
        .dropna()
        .drop_duplicates()
        .rename(columns={axis_col: "axis_id"})
    )
    term_gene_axis = expanded_term_gene_df.merge(t2a, on="term_id", how="left")
    rows: list[pd.DataFrame] = []
    for _, sample_row in sample_df.iterrows():
        sample_id = sample_row["sample_id"]
        axis_scores = sample_row.get("axis_scores", {})
        if not isinstance(axis_scores, dict) or not axis_scores:
            continue
        axis_scores = safe_norm_dict(axis_scores)
        top_axes = dict(extract_top_items(axis_scores, cfg.TOP_K_AXES, cfg.MIN_AXIS_SCORE))
        sub = term_gene_axis[term_gene_axis["sample_id"] == sample_id][
            ["sample_id", "gene_symbol", "axis_id"]
        ].copy()
        if sub.empty:
            continue
        sub["axis_weight"] = sub["axis_id"].map(lambda x: float(top_axes.get(x, 0.0)))
        sub = sub[sub["axis_weight"] > 0.0].copy()
        if sub.empty:
            continue
        sub = sub.drop_duplicates(["sample_id", "gene_symbol", "axis_id"])
        rows.append(sub)
    if not rows:
        return pd.DataFrame(columns=out_cols)
    work = pd.concat(rows, axis=0, ignore_index=True)
    out = work.groupby(["sample_id", "gene_symbol"], as_index=False).agg(
        axis_support_raw=("axis_weight", "sum"), axis_support_count=("axis_id", "nunique")
    )
    vmax = out.groupby("sample_id")["axis_support_raw"].transform("max")
    vmax = vmax.replace(0.0, np.nan)
    out["axis_support"] = (out["axis_support_raw"] / vmax).fillna(0.0).clip(0.0, 1.0)
    return out[out_cols]


def compute_region_support(sample_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, row in sample_df.iterrows():
        sample_id = row["sample_id"]
        region_gene_support = row.get("region_gene_support", None)
        if not isinstance(region_gene_support, dict) or not region_gene_support:
            continue
        vals = {k: float(v) for (k, v) in region_gene_support.items()}
        vmax = max(vals.values()) if vals else 1.0
        vmax = vmax if vmax > 0 else 1.0
        for gene, score in vals.items():
            rows.append(
                {"sample_id": sample_id, "gene_symbol": gene, "region_support": float(score) / vmax}
            )
    if not rows:
        return pd.DataFrame(columns=["sample_id", "gene_symbol", "region_support"])
    out = pd.DataFrame(rows)
    out = out.groupby(["sample_id", "gene_symbol"], as_index=False)["region_support"].max()
    return out


def expand_terms_to_genes_for_regions(
    region_df: pd.DataFrame, reactome_map_df: pd.DataFrame, min_term_score: float
) -> pd.DataFrame:
    if region_df is None or region_df.empty or reactome_map_df is None or reactome_map_df.empty:
        return pd.DataFrame(
            columns=[
                "sample_id",
                "region_id",
                "term_id",
                "term_score",
                "gene_symbol",
                "term_gene_support",
            ]
        )
    records: list[dict[str, Any]] = []
    min_term_score = float(min_term_score)
    for _, row in region_df.iterrows():
        sample_id = row.get("sample_id")
        region_id = row.get("region_id")
        term_entries = row.get("top_terms", [])
        if not isinstance(term_entries, list):
            continue
        for entry in term_entries:
            if not isinstance(entry, dict):
                continue
            term_id = entry.get("id") or entry.get("term_id")
            if not term_id:
                continue
            try:
                score = float(entry.get("score", 0.0))
            except Exception:
                score = 0.0
            if score < min_term_score:
                continue
            records.append(
                {
                    "sample_id": sample_id,
                    "region_id": region_id,
                    "term_id": term_id,
                    "term_score": score,
                }
            )
    if not records:
        return pd.DataFrame(
            columns=[
                "sample_id",
                "region_id",
                "term_id",
                "term_score",
                "gene_symbol",
                "term_gene_support",
            ]
        )
    region_terms = pd.DataFrame(records)
    term_genes = region_terms.merge(
        reactome_map_df[["term_id", "gene_symbol", "pathway_support_weight"]],
        on="term_id",
        how="left",
    )
    term_genes.dropna(subset=["gene_symbol"], inplace=True)
    if term_genes.empty:
        return pd.DataFrame(
            columns=[
                "sample_id",
                "region_id",
                "term_id",
                "term_score",
                "gene_symbol",
                "term_gene_support",
            ]
        )
    term_genes["term_gene_support"] = term_genes["term_score"].astype(float) * term_genes[
        "pathway_support_weight"
    ].astype(float)
    return term_genes


def compute_spatial_target_metrics(
    region_term_gene_df: pd.DataFrame,
    region_df: pd.DataFrame,
    edge_df: pd.DataFrame,
    cfg: TherapeuticsConfig,
) -> pd.DataFrame:
    if region_term_gene_df is None or region_term_gene_df.empty:
        return pd.DataFrame(
            columns=[
                "sample_id",
                "gene_symbol",
                "region_support",
                "local_target_support",
                "multi_region_coherence",
                "adjacency_conditioned_support",
                "morph_mech_consistency",
                "spatial_confidence",
            ]
        )
    region_support = region_term_gene_df.groupby(
        ["sample_id", "region_id", "gene_symbol"], as_index=False
    )["term_gene_support"].sum()
    region_support.rename(columns={"term_gene_support": "region_gene_support"}, inplace=True)
    dominant_scores: dict[tuple[Any, str], float] = {}
    if region_df is not None and (not region_df.empty):
        meta = region_df[["sample_id", "region_id", "top_morphologies"]].copy()
        meta["dominant_morph_score"] = meta["top_morphologies"].apply(_dominant_morph_score)
        dominant_scores = {
            (row["sample_id"], str(row["region_id"])): float(row["dominant_morph_score"])
            for (_, row) in meta.iterrows()
        }
    adjacency_lookup: dict[str, set[tuple[str, str]]] = {}
    if edge_df is not None and (not edge_df.empty):
        for sample_id, sub in edge_df.groupby("sample_id"):
            pairs: set[tuple[str, str]] = set()
            for _, row in sub.iterrows():
                src = row.get("src_region_id")
                dst = row.get("dst_region_id")
                if not src or not dst:
                    continue
                ordered = tuple(sorted((str(src), str(dst))))
                pairs.add(ordered)
            adjacency_lookup[str(sample_id)] = pairs
    rows: list[dict[str, Any]] = []
    grouped = region_support.groupby(["sample_id", "gene_symbol"], as_index=False)
    for (sample_id, gene_symbol), sub in grouped:
        region_ids = sub["region_id"].astype(str).tolist()
        supports = sub["region_gene_support"].astype(float).tolist()
        total_support = float(sum(supports))
        if total_support <= cfg.MIN_REGION_GENE_SUPPORT:
            continue
        local_support = float(max(supports))
        local_norm = local_support / total_support
        multi_region = 0.0
        if len(supports) > 1:
            multi_region = min(1.0, (total_support - local_support) / total_support)
        adjacency_pairs = adjacency_lookup.get(str(sample_id), set())
        adjacency_score = 0.0
        if adjacency_pairs and len(region_ids) > 1:
            for i in range(len(region_ids)):
                for j in range(i + 1, len(region_ids)):
                    pair = tuple(sorted((region_ids[i], region_ids[j])))
                    if pair in adjacency_pairs:
                        adjacency_score += min(supports[i], supports[j]) / total_support
            adjacency_score = min(1.0, adjacency_score)
        morph_scores = []
        for rid, support in zip(region_ids, supports):
            dom = dominant_scores.get((sample_id, str(rid)), 0.0)
            morph_scores.append(dom * support)
        morph_consistency = 0.0
        if morph_scores:
            morph_consistency = sum(morph_scores) / total_support
            morph_consistency = min(1.0, max(0.0, morph_consistency))
        spatial_confidence = (
            cfg.SPATIAL_ALPHA_LOCAL * local_norm
            + cfg.SPATIAL_BETA_MULTI * multi_region
            + cfg.SPATIAL_GAMMA_ADJ * adjacency_score
            + cfg.SPATIAL_DELTA_MORPH * morph_consistency
        )
        spatial_confidence = min(1.0, max(0.0, spatial_confidence))
        rows.append(
            {
                "sample_id": sample_id,
                "gene_symbol": gene_symbol,
                "region_support": spatial_confidence,
                "local_target_support": local_norm,
                "multi_region_coherence": multi_region,
                "adjacency_conditioned_support": adjacency_score,
                "morph_mech_consistency": morph_consistency,
                "spatial_confidence": spatial_confidence,
            }
        )
    return pd.DataFrame(rows)


def compute_lr_support(
    region_term_gene_df: pd.DataFrame,
    edge_df: pd.DataFrame,
    lr_pairs_df: pd.DataFrame,
    cfg: TherapeuticsConfig,
) -> pd.DataFrame:
    out_cols = [
        "sample_id",
        "gene_symbol",
        "lr_support",
        "lr_receptor_support",
        "lr_ligand_support",
        "lr_interaction_count",
    ]
    if (
        region_term_gene_df is None
        or region_term_gene_df.empty
        or edge_df is None
        or edge_df.empty
        or (lr_pairs_df is None)
        or lr_pairs_df.empty
    ):
        return pd.DataFrame(columns=out_cols)
    required_region_cols = {"sample_id", "region_id", "gene_symbol", "term_gene_support"}
    if not required_region_cols.issubset(region_term_gene_df.columns):
        return pd.DataFrame(columns=out_cols)
    required_edge_cols = {"sample_id", "src_region_id", "dst_region_id"}
    if not required_edge_cols.issubset(edge_df.columns):
        return pd.DataFrame(columns=out_cols)
    required_lr_cols = {"ligand_gene", "receptor_gene"}
    if not required_lr_cols.issubset(lr_pairs_df.columns):
        return pd.DataFrame(columns=out_cols)
    lr_pairs = lr_pairs_df.copy()
    lr_pairs["ligand_gene"] = lr_pairs["ligand_gene"].astype(str).str.upper()
    lr_pairs["receptor_gene"] = lr_pairs["receptor_gene"].astype(str).str.upper()
    if "lr_pair_weight" not in lr_pairs.columns:
        lr_pairs["lr_pair_weight"] = 1.0
    lr_pairs["lr_pair_weight"] = (
        pd.to_numeric(lr_pairs["lr_pair_weight"], errors="coerce").fillna(1.0).clip(0.0, 1.0)
    )
    lr_pairs = lr_pairs[["ligand_gene", "receptor_gene", "lr_pair_weight"]].drop_duplicates()
    if lr_pairs.empty:
        return pd.DataFrame(columns=out_cols)
    ligands = set(lr_pairs["ligand_gene"].unique().tolist())
    receptors = set(lr_pairs["receptor_gene"].unique().tolist())
    lr_gene_universe = ligands | receptors
    region_gene = (
        region_term_gene_df.groupby(["sample_id", "region_id", "gene_symbol"], as_index=False)[
            "term_gene_support"
        ]
        .sum()
        .copy()
    )
    region_gene["gene_symbol"] = region_gene["gene_symbol"].astype(str).str.upper()
    region_gene = region_gene[region_gene["gene_symbol"].isin(lr_gene_universe)].copy()
    if region_gene.empty:
        return pd.DataFrame(columns=out_cols)
    region_gene["region_id"] = region_gene["region_id"].astype(str)
    region_max = region_gene.groupby(["sample_id", "region_id"])["term_gene_support"].transform(
        "max"
    )
    region_max = region_max.replace(0.0, np.nan)
    region_gene["region_norm_support"] = (
        (region_gene["term_gene_support"].astype(float) / region_max).fillna(0.0).clip(0.0, 1.0)
    )
    lr_map: dict[str, list[tuple[str, float]]] = {}
    for ligand, sub in lr_pairs.groupby("ligand_gene"):
        lr_map[ligand] = list(
            zip(sub["receptor_gene"].tolist(), sub["lr_pair_weight"].astype(float).tolist())
        )
    edge_cols = ["sample_id", "src_region_id", "dst_region_id"]
    if "edge_weight" in edge_df.columns:
        edge_cols.append("edge_weight")
    edges = edge_df[edge_cols].copy()
    if "edge_weight" not in edges.columns:
        edges["edge_weight"] = 1.0
    edges["src_region_id"] = edges["src_region_id"].astype(str)
    edges["dst_region_id"] = edges["dst_region_id"].astype(str)
    edges["edge_weight"] = (
        pd.to_numeric(edges["edge_weight"], errors="coerce").fillna(1.0).clip(lower=0.0)
    )
    rows: list[dict[str, Any]] = []
    for sample_id, edge_sub in edges.groupby("sample_id"):
        sample_region_gene = region_gene[region_gene["sample_id"] == sample_id]
        if sample_region_gene.empty:
            continue
        lig_df = sample_region_gene[sample_region_gene["gene_symbol"].isin(ligands)][
            ["region_id", "gene_symbol", "region_norm_support"]
        ]
        rec_df = sample_region_gene[sample_region_gene["gene_symbol"].isin(receptors)][
            ["region_id", "gene_symbol", "region_norm_support"]
        ]
        if lig_df.empty or rec_df.empty:
            continue
        region_ligands = {
            rid: dict(
                zip(sub["gene_symbol"].tolist(), sub["region_norm_support"].astype(float).tolist())
            )
            for (rid, sub) in lig_df.groupby("region_id")
        }
        region_receptors = {
            rid: dict(
                zip(sub["gene_symbol"].tolist(), sub["region_norm_support"].astype(float).tolist())
            )
            for (rid, sub) in rec_df.groupby("region_id")
        }
        sample_edges = edge_sub[["src_region_id", "dst_region_id", "edge_weight"]].dropna(
            subset=["src_region_id", "dst_region_id"]
        )
        if sample_edges.empty:
            continue
        pair_id = np.sort(
            sample_edges[["src_region_id", "dst_region_id"]].values.astype(str), axis=1
        )
        sample_edges = sample_edges.assign(_r1=pair_id[:, 0], _r2=pair_id[:, 1])
        sample_edges = sample_edges.groupby(["_r1", "_r2"], as_index=False)["edge_weight"].max()
        if sample_edges.empty:
            continue
        receptor_score: dict[str, float] = {}
        ligand_score: dict[str, float] = {}
        interaction_count: dict[str, int] = {}
        for _, edge_row in sample_edges.iterrows():
            region_a = str(edge_row["_r1"])
            region_b = str(edge_row["_r2"])
            edge_weight = float(edge_row["edge_weight"])
            if edge_weight <= 0:
                continue
            for src_region, dst_region in ((region_a, region_b), (region_b, region_a)):
                src_ligands = region_ligands.get(src_region)
                dst_receptors = region_receptors.get(dst_region)
                if not src_ligands or not dst_receptors:
                    continue
                for ligand_gene, ligand_support in src_ligands.items():
                    partners = lr_map.get(ligand_gene)
                    if not partners:
                        continue
                    ligand_support = float(ligand_support)
                    if ligand_support <= 0:
                        continue
                    for receptor_gene, pair_weight in partners:
                        receptor_support = dst_receptors.get(receptor_gene)
                        if receptor_support is None:
                            continue
                        receptor_support = float(receptor_support)
                        if receptor_support <= 0:
                            continue
                        evidence = (
                            edge_weight
                            * float(pair_weight)
                            * float(np.sqrt(ligand_support * receptor_support))
                        )
                        if evidence <= 0:
                            continue
                        receptor_score[receptor_gene] = (
                            receptor_score.get(receptor_gene, 0.0) + evidence
                        )
                        ligand_score[ligand_gene] = ligand_score.get(ligand_gene, 0.0) + evidence
                        interaction_count[receptor_gene] = (
                            interaction_count.get(receptor_gene, 0) + 1
                        )
                        interaction_count[ligand_gene] = interaction_count.get(ligand_gene, 0) + 1
        if not receptor_score and (not ligand_score):
            continue
        max_receptor = max(receptor_score.values()) if receptor_score else 0.0
        max_ligand = max(ligand_score.values()) if ligand_score else 0.0
        if max_receptor <= 0:
            max_receptor = 1.0
        if max_ligand <= 0:
            max_ligand = 1.0
        genes = set(receptor_score.keys()) | set(ligand_score.keys())
        for gene in genes:
            receptor_norm = float(receptor_score.get(gene, 0.0) / max_receptor)
            ligand_norm = float(ligand_score.get(gene, 0.0) / max_ligand)
            lr_support = cfg.LR_RECEPTOR_WEIGHT * receptor_norm + cfg.LR_LIGAND_WEIGHT * ligand_norm
            rows.append(
                {
                    "sample_id": sample_id,
                    "gene_symbol": gene,
                    "lr_support": float(np.clip(lr_support, 0.0, 1.0)),
                    "lr_receptor_support": float(np.clip(receptor_norm, 0.0, 1.0)),
                    "lr_ligand_support": float(np.clip(ligand_norm, 0.0, 1.0)),
                    "lr_interaction_count": int(interaction_count.get(gene, 0)),
                }
            )
    if not rows:
        return pd.DataFrame(columns=out_cols)
    out = pd.DataFrame(rows)
    out = out.groupby(["sample_id", "gene_symbol"], as_index=False).agg(
        {
            "lr_support": "max",
            "lr_receptor_support": "max",
            "lr_ligand_support": "max",
            "lr_interaction_count": "sum",
        }
    )
    return out


def _dominant_morph_score(entry: Any) -> float:
    if isinstance(entry, list) and entry:
        try:
            return float(entry[0].get("score", 0.0))
        except Exception:
            return 0.0
    return 0.0


def compute_ot_support(
    candidate_gene_df: pd.DataFrame,
    ot_overall_df: pd.DataFrame,
    ot_datasource_df: pd.DataFrame,
    sample_df: pd.DataFrame,
    cfg: TherapeuticsConfig,
) -> pd.DataFrame:
    out_cols = [
        "sample_id",
        "gene_symbol",
        "ot_overall_score",
        "ot_datasource_score",
        "ot_support",
        "ot_context_match_source",
        "ot_pan_overall_score",
        "ot_pan_datasource_score",
        "ot_pan_disease_prior",
    ]

    def norm_disease(v: Any) -> str:
        text = str(v or "").strip().lower()
        return " ".join(text.replace("_", " ").split())

    contexts = {}
    for _, r in sample_df.iterrows():
        contexts[r["sample_id"]] = {
            "cancer_type": str(r.get("cancer_type", "") or ""),
            "disease_name": str(r.get("disease_name", "") or ""),
        }
    overall = ot_overall_df.copy()
    datasource = ot_datasource_df.copy()
    if "disease_name" in overall.columns:
        overall["disease_name"] = overall["disease_name"].map(norm_disease)
    if "disease_name" in datasource.columns:
        datasource["disease_name"] = datasource["disease_name"].map(norm_disease)

    def best_context_score(
        frame: pd.DataFrame, score_col: str, cancer_type: str, disease_name: str
    ) -> tuple[float, str]:
        if frame.empty:
            return (0.0, "none")
        best_score = 0.0
        best_source = "none"
        for _, rr in frame.iterrows():
            candidate_disease = str(rr.get("disease_name", "") or "")
            if not candidate_disease:
                continue
            detail = infer_cancer_context_details(
                cancer_type=cancer_type,
                disease_name=disease_name,
                disease_context=candidate_disease,
                anti_neoplastic=True,
                approved=False,
            )
            level = detail["match_level"]
            if level in {"contradictory", "unknown"}:
                continue
            context_weight = float(detail["cancer_context_score"])
            raw = float(rr.get(score_col, 0.0) or 0.0)
            value = raw * context_weight
            if value > best_score:
                best_score = value
                best_source = level
        return (float(np.clip(best_score, 0.0, 1.0)), best_source)

    rows = []
    for _, row in candidate_gene_df.drop_duplicates(["sample_id", "gene_symbol"]).iterrows():
        sid = row["sample_id"]
        gene = row["gene_symbol"]
        ctx = contexts.get(sid, {"cancer_type": "", "disease_name": ""})
        og = overall[overall["gene_symbol"] == gene].copy()
        dg = datasource[datasource["gene_symbol"] == gene].copy()
        pan_o = float(og["ot_overall_score"].max()) if not og.empty else 0.0
        pan_d = float(dg["ot_datasource_score"].max()) if not dg.empty else 0.0
        (context_o, source_o) = best_context_score(
            og, "ot_overall_score", ctx["cancer_type"], ctx["disease_name"]
        )
        (context_d, source_d) = best_context_score(
            dg, "ot_datasource_score", ctx["cancer_type"], ctx["disease_name"]
        )
        ot_support = cfg.LAMBDA_OT_OVERALL * context_o + cfg.LAMBDA_OT_DATASOURCE * context_d
        pan_prior = cfg.LAMBDA_OT_OVERALL * pan_o + cfg.LAMBDA_OT_DATASOURCE * pan_d
        sources = [x for x in [source_o, source_d] if x != "none"]
        rows.append(
            {
                "sample_id": sid,
                "gene_symbol": gene,
                "ot_overall_score": context_o,
                "ot_datasource_score": context_d,
                "ot_support": float(np.clip(ot_support, 0.0, 1.0)),
                "ot_context_match_source": ";".join(sorted(set(sources))) if sources else "none",
                "ot_pan_overall_score": pan_o,
                "ot_pan_datasource_score": pan_d,
                "ot_pan_disease_prior": float(np.clip(pan_prior, 0.0, 1.0)),
            }
        )
    return pd.DataFrame(rows, columns=out_cols)


def compute_clinical_proxy(
    candidate_gene_df: pd.DataFrame,
    cgc_df: pd.DataFrame,
    clinical_df: pd.DataFrame,
    biomarker_df: pd.DataFrame,
    cfg: TherapeuticsConfig,
    sample_df: pd.DataFrame | None = None,
    clinical_context_df: pd.DataFrame | None = None,
    biomarker_context_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    genes = candidate_gene_df[["sample_id", "gene_symbol"]].drop_duplicates().copy()

    def gene_flag(frame: pd.DataFrame, col: str) -> pd.DataFrame:
        if frame is None or frame.empty or col not in frame.columns:
            return pd.DataFrame(columns=["gene_symbol", col])
        return frame[["gene_symbol", col]].groupby("gene_symbol", as_index=False)[col].max()

    out = genes.copy()
    for frame, col in [
        (cgc_df, "cgc_flag"),
        (clinical_df, "clinical_precedence_flag"),
        (biomarker_df, "biomarker_flag"),
    ]:
        out = out.merge(gene_flag(frame, col), on="gene_symbol", how="left")
    for col in ["cgc_flag", "clinical_precedence_flag", "biomarker_flag"]:
        if col not in out.columns:
            out[col] = 0.0
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    out["pan_cancer_clinical_prior"] = (
        cfg.C1_CGC * out["cgc_flag"]
        + cfg.C2_CLINICAL_PRECEDENCE * out["clinical_precedence_flag"]
        + cfg.C3_BIOMARKER * out["biomarker_flag"]
    ).clip(0.0, 1.0)
    contexts = {}
    if sample_df is not None:
        for _, r in sample_df.iterrows():
            contexts[r["sample_id"]] = {
                "cancer_type": str(r.get("cancer_type", "") or ""),
                "disease_name": str(r.get("disease_name", "") or ""),
            }

    def contextual_flag(
        sid: Any, gene: Any, frame: pd.DataFrame | None, flag_col: str
    ) -> tuple[float, str]:
        if frame is None or frame.empty or flag_col not in frame.columns:
            return (0.0, "none")
        sub = frame[frame["gene_symbol"].astype(str) == str(gene)]
        if sub.empty:
            return (0.0, "none")
        ctx = contexts.get(sid, {"cancer_type": "", "disease_name": ""})
        best = 0.0
        best_source = "none"
        for _, rr in sub.iterrows():
            disease = str(rr.get("disease_name", "") or "")
            if not disease:
                continue
            detail = infer_cancer_context_details(
                cancer_type=ctx["cancer_type"],
                disease_name=ctx["disease_name"],
                disease_context=disease,
                anti_neoplastic=True,
                approved=False,
            )
            level = detail["match_level"]
            if level in {"contradictory", "unknown"}:
                continue
            value = float(rr.get(flag_col, 0.0) or 0.0) * float(detail["cancer_context_score"])
            if value > best:
                best = value
                best_source = level
        return (float(np.clip(best, 0.0, 1.0)), best_source)

    clinical_values = []
    biomarker_values = []
    sources = []
    for _, r in out.iterrows():
        (c, cs) = contextual_flag(
            r["sample_id"],
            r["gene_symbol"],
            clinical_context_df,
            "clinical_precedence_context_flag",
        )
        (b, bs) = contextual_flag(
            r["sample_id"], r["gene_symbol"], biomarker_context_df, "biomarker_context_flag"
        )
        clinical_values.append(c)
        biomarker_values.append(b)
        ss = [x for x in [cs, bs] if x != "none"]
        sources.append(";".join(sorted(set(ss))) if ss else "none")
    out["clinical_context_flag"] = clinical_values
    out["biomarker_context_flag"] = biomarker_values
    out["clinical_context_match_source"] = sources
    denom = cfg.C2_CLINICAL_PRECEDENCE + cfg.C3_BIOMARKER
    if denom > 0:
        out["clinical_context_support"] = (
            cfg.C2_CLINICAL_PRECEDENCE * out["clinical_context_flag"]
            + cfg.C3_BIOMARKER * out["biomarker_context_flag"]
        ) / denom
    else:
        out["clinical_context_support"] = 0.0
    out["clinical_context_support"] = out["clinical_context_support"].clip(0.0, 1.0)
    out["clinical_proxy"] = out["clinical_context_support"]
    return out


def score_targets(
    term_support_df: pd.DataFrame,
    axis_support_df: pd.DataFrame,
    region_support_df: pd.DataFrame,
    lr_support_df: pd.DataFrame,
    ot_support_df: pd.DataFrame,
    clinical_proxy_df: pd.DataFrame,
    cfg: TherapeuticsConfig,
) -> pd.DataFrame:
    dfs = [
        term_support_df,
        axis_support_df,
        region_support_df,
        lr_support_df,
        ot_support_df,
        clinical_proxy_df,
    ]
    base = None
    for df in dfs:
        if df is None or df.empty:
            continue
        cur = df.copy()
        if not {"sample_id", "gene_symbol"}.issubset(cur.columns):
            continue
        cur = cur.drop_duplicates(subset=["sample_id", "gene_symbol"], keep="first")
        if base is None:
            base = cur
        else:
            overlapping = [
                c
                for c in cur.columns
                if c not in {"sample_id", "gene_symbol"} and c in base.columns
            ]
            if overlapping:
                cur = cur.drop(columns=overlapping)
            base = base.merge(cur, on=["sample_id", "gene_symbol"], how="outer")
    if base is None or base.empty:
        return pd.DataFrame()
    numeric_defaults = [
        "term_support",
        "axis_support",
        "region_support",
        "ot_support",
        "lr_support",
        "lr_receptor_support",
        "lr_ligand_support",
        "lr_interaction_count",
        "ot_overall_score",
        "ot_datasource_score",
        "clinical_proxy",
        "cgc_flag",
        "clinical_precedence_flag",
        "biomarker_flag",
    ]
    for col in numeric_defaults:
        if col not in base.columns:
            base[col] = 0.0
        base[col] = pd.to_numeric(base[col], errors="coerce").fillna(0.0)
    for col in [
        "term_support",
        "axis_support",
        "region_support",
        "ot_support",
        "lr_support",
        "clinical_proxy",
    ]:
        base[col] = base[col].clip(0.0, 1.0)
    base["global_term_anchor"] = base["term_support"] > 0.0
    base = base[base["global_term_anchor"]].copy()
    if base.empty:
        return base
    mechanism_weight_sum = cfg.ALPHA_TERM_SUPPORT + cfg.BETA_AXIS_SUPPORT
    if mechanism_weight_sum <= 0:
        raise ValueError("Global mechanism target-score weights must sum to a positive value")
    base["mechanism_target_score"] = (
        cfg.ALPHA_TERM_SUPPORT * base["term_support"] + cfg.BETA_AXIS_SUPPORT * base["axis_support"]
    ) / mechanism_weight_sum
    base["mechanism_target_score"] = base["mechanism_target_score"].clip(0.0, 1.0)
    base["final_target_score"] = base["mechanism_target_score"]
    base["spatial_ranking_contribution"] = 0.0
    base["lr_ranking_contribution"] = 0.0
    base["external_ranking_contribution"] = 0.0
    base["target_nomination_contract"] = (
        "global_term_hard_gate__term_axis_rank__external_qualification__spatial_localization_only"
    )
    base["mechanism_confidence"] = (0.5 * base["term_support"] + 0.5 * base["axis_support"]).clip(
        0.0, 1.0
    )
    base["knowledge_confidence"] = base["ot_support"].clip(0.0, 1.0)
    base["clinical_confidence"] = base["clinical_proxy"].clip(0.0, 1.0)
    base["lr_confidence"] = base["lr_support"].clip(0.0, 1.0)
    if "spatial_confidence" not in base.columns:
        base["spatial_confidence"] = 0.0
    else:
        base["spatial_confidence"] = (
            pd.to_numeric(base["spatial_confidence"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
        )
    base["contextual_support_confidence"] = (
        base["spatial_confidence"]
        + base["knowledge_confidence"]
        + base["clinical_confidence"]
        + base["lr_confidence"]
    ) / 4.0
    base["contextual_support_confidence"] = base["contextual_support_confidence"].clip(0.0, 1.0)
    base["overall_confidence"] = base["mechanism_confidence"].clip(0.0, 1.0)
    return base.sort_values(
        ["sample_id", "final_target_score"], ascending=[True, False]
    ).reset_index(drop=True)


def select_top_targets(scored_df: pd.DataFrame, cfg: TherapeuticsConfig) -> pd.DataFrame:
    if scored_df.empty:
        return scored_df
    rows = []
    for sample_id, sub in scored_df.groupby("sample_id"):
        rows.append(sub.sort_values("final_target_score", ascending=False).head(cfg.TOP_K_TARGETS))
    return (
        pd.concat(rows, axis=0, ignore_index=True)
        if rows
        else pd.DataFrame(columns=scored_df.columns)
    )


def filter_housekeeping_targets(scored_df: pd.DataFrame, cfg: TherapeuticsConfig) -> pd.DataFrame:
    if scored_df.empty:
        return scored_df
    hk_symbols = {symbol.upper() for symbol in cfg.HOUSEKEEPING_GENE_SYMBOLS}
    hk_prefixes = tuple((prefix.upper() for prefix in cfg.HOUSEKEEPING_GENE_PREFIXES))

    def _is_housekeeping(symbol: Any) -> bool:
        gene = str(symbol or "").upper()
        if not gene or gene == "NAN":
            return False
        if gene in hk_symbols:
            return True
        return gene.startswith(hk_prefixes)

    mask = scored_df["gene_symbol"].apply(_is_housekeeping)
    if not mask.any():
        return scored_df
    return scored_df[~mask].reset_index(drop=True)
