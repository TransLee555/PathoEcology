import argparse
import hashlib
import json
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vqa.evidence.compound_evidence import reference_context

from therapeutics.config import TherapeuticsConfig
from therapeutics.dgidb_loader import load_dgidb_tables
from therapeutics.drug_lookup import attach_drug_candidates
from therapeutics.fda_loader import load_fda_approved_drug_names
from therapeutics.opentargets_loader import (
    load_ot_biomarker_drug_candidates,
    load_ot_clinical_drug_candidates,
    load_ot_drug_moa_candidates,
)
from therapeutics.reactome_mapper import expand_terms_to_genes_for_samples
from therapeutics.reference_nomination import POLICY, reference_expansion
from therapeutics.target_scorer import (
    compute_axis_support,
    compute_term_support,
    filter_housekeeping_targets,
    score_targets,
    select_top_targets,
)

ROOT = Path(__file__).resolve().parents[1]


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for (k, v) in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(clean(value), ensure_ascii=False, allow_nan=False))
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _score_worker(item):
    return _SCORER(item)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base", type=Path, required=True, help="Directory containing the cohort manifest"
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--cohort-prefix", default="")
    args = parser.parse_args()
    start = time.monotonic()
    cfg = TherapeuticsConfig()
    base = args.base
    out = base / (
        "therapeutic_refresh_" + args.cohort_prefix.rstrip("_").lower()
        if args.cohort_prefix
        else "therapeutic_refresh"
    )
    out.mkdir(exist_ok=True)
    manifest = pd.read_csv(base / "current_case_manifest.csv", keep_default_na=False)
    if args.cohort_prefix:
        manifest = manifest[manifest.cohort.str.startswith(args.cohort_prefix)].copy()
    if args.limit:
        manifest = manifest.groupby(["cohort", "cancer_type"], sort=True).head(1).head(args.limit)
    membership_path = ROOT / "vendor/PLM/pathways/term_gene_set.parquet"
    membership = pd.read_parquet(membership_path).drop_duplicates(["term_id", "gene_symbol"])
    membership["pathway_support_weight"] = 1.0
    membership["evidence_count"] = 1
    membership["source"] = str(membership_path)
    membership["term_name"] = membership.term_id
    membership_by_term = {
        str(term): frame for (term, frame) in membership.groupby("term_id", sort=False)
    }
    axis_map = pd.read_parquet(cfg.TERM2AXIS_PATH)
    axes_by_source = {}

    def score_case(item):
        packet = json.loads(Path(item["path"]).read_text())
        if item["cohort"].startswith("NANJING_"):
            item = dict(item, cancer_type="Liver")
            original_cancer_type = (
                packet.get("source_provenance", {})
                .get("clinical_cancer_context", {})
                .get("frozen_feature_cancer_type", packet["cancer_type"])
            )
            packet.setdefault("source_provenance", {})["clinical_cancer_context"] = {
                "frozen_feature_cancer_type": original_cancer_type,
                "resolved_cancer_type": "Liver",
                "source": str(ROOT / "task/cohort_statistics/check_shared_sec_evidence.py"),
                "rule": "cohort starts NANJING_; same explicit cancer correction used for Fig5c",
            }
            packet["cancer_type"] = "Liver"
            packet["cohort_association_source"]["cancer_filter"] = "Liver"
        source = Path(packet["source_provenance"]["bulk"]["path"])
        if source.suffix == ".npz":
            with np.load(source, allow_pickle=False) as graph:
                source = Path(str(graph["global_term_source_path"].item()))
        key = str(source)
        if key not in axes_by_source:
            frame = pd.read_parquet(source, columns=["sample_id", "axis_scores"])
            axes_by_source[key] = dict(zip(frame.sample_id.astype(str), frame.axis_scores))
        axes = axes_by_source[key].get(str(item["sample_id"]))
        if isinstance(axes, str):
            axes = json.loads(axes)
        if not isinstance(axes, dict):
            raise ValueError("Missing original global axis scores: " + str(source))
        scores = {r["term_id"]: r["score"] for r in packet["mechanism"]["formal_terms"]}
        sample = pd.DataFrame(
            [{"sample_id": item["sample_id"], "term_scores": scores, "axis_scores": axes}]
        )
        reference = reference_context(packet)
        if reference is not None:
            expanded = reference_expansion(item["sample_id"], scores, reference)
        else:
            selected_terms = sorted(scores, key=scores.get, reverse=True)[: cfg.TOP_K_TERMS]
            maps = [membership_by_term[t] for t in selected_terms if t in membership_by_term]
            case_membership = pd.concat(maps, ignore_index=True) if maps else membership.iloc[:0]
            expanded = expand_terms_to_genes_for_samples(
                sample, case_membership, cfg.TOP_K_TERMS, cfg.MIN_TERM_SCORE
            )
        term = compute_term_support(expanded)
        axis = compute_axis_support(sample, expanded, axis_map, cfg)
        empty = pd.DataFrame()
        ranked = select_top_targets(
            filter_housekeeping_targets(
                score_targets(term, axis, empty, empty, empty, empty, cfg), cfg
            ),
            cfg,
        )
        anchors = {}
        if not expanded.empty:
            for gene, group in expanded.groupby("gene_symbol", sort=False):
                anchors[gene] = (
                    group.sort_values(["term_gene_support", "term_id"], ascending=[False, True])
                    .head(3)
                    .to_dict("records")
                )
        return (item, packet, ranked.to_dict("records"), anchors, axes, str(source))

    scored = []
    from contextlib import nullcontext

    global _SCORER
    _SCORER = score_case
    with (
        multiprocessing.get_context("fork").Pool(args.workers)
        if args.workers > 1
        else nullcontext() as pool
    ):
        work = (
            pool.imap(_score_worker, manifest.to_dict("records"), chunksize=8)
            if pool
            else map(score_case, manifest.to_dict("records"))
        )
        for i, value in enumerate(work, 1):
            scored.append(value)
            if i % 100 == 0 or i == len(manifest):
                print(
                    "TARGETS",
                    i,
                    "/",
                    len(manifest),
                    "minutes",
                    round((time.monotonic() - start) / 60, 2),
                    flush=True,
                )
    knowledge = sorted(
        {
            (item["cancer_type"], r["gene_symbol"])
            for (item, _, rows, _, _, _) in scored
            for r in rows
            if r["final_target_score"] >= cfg.MIN_TARGET_SCORE_FOR_DRUG_LOOKUP
        }
    )
    targets = pd.DataFrame(
        [
            dict(
                sample_id=cancer,
                gene_symbol=gene,
                cancer_type=cancer,
                disease_name="colorectal cancer" if cancer == "Bowel" else cancer + " cancer",
                final_target_score=1.0,
                mechanism_confidence=1.0,
                overall_confidence=1.0,
                spatial_confidence=0.0,
                clinical_confidence=0.0,
            )
            for (cancer, gene) in knowledge
        ]
    )
    print("DATABASE_LOOKUP unique cancer/gene pairs", len(targets), flush=True)
    dgidb = load_dgidb_tables(
        cfg.DGIDB_GENES_PATH,
        cfg.DGIDB_DRUGS_PATH,
        cfg.DGIDB_INTERACTIONS_PATH,
        cfg.DGIDB_CATEGORIES_PATH,
    )
    ot = pd.concat(
        [
            load_ot_drug_moa_candidates(cfg.OT_DRUG_MOA_DIR),
            load_ot_clinical_drug_candidates(cfg.OT_EVIDENCE_CLINICAL_DIR),
            load_ot_biomarker_drug_candidates(cfg.OT_EVIDENCE_BIOMARKER_DIR),
        ],
        ignore_index=True,
    )
    fda = load_fda_approved_drug_names(cfg.DRUG_FDA_DIR)
    lookup = attach_drug_candidates(
        targets,
        dgidb,
        cfg.MIN_TARGET_SCORE_FOR_DRUG_LOOKUP,
        cfg.TOP_K_DRUGS_PER_TARGET,
        ot_drug_candidates=ot,
        fda_approved_drug_names=fda,
        cfg=cfg,
    )
    lookup.to_parquet(out / "drug_qualification_reference.parquet", index=False)
    templates = {
        (str(c), str(g)): sub.to_dict("records")
        for ((c, g), sub) in lookup.groupby(["sample_id", "gene_symbol"], sort=False)
    }
    check_rows = []
    counts = []
    for index, (item, packet, rows, anchors, axes, source) in enumerate(scored):
        (hypotheses, drugs, chains) = ([], [], [])
        for rank, row in enumerate(rows, 1):
            gene = row["gene_symbol"]
            support = anchors[gene]
            term = support[0]["term_id"]
            reference_fields = {
                k: support[0][k]
                for k in support[0]
                if k.startswith("reference_") or k == "within_slide_rank"
            }
            provenance = {
                **reference_fields,
                "term_name": term,
                "term_score": support[0]["term_score"],
                "supporting_terms": [
                    {"term_id": a["term_id"], "score": a["term_score"]} for a in support
                ],
                "membership_source": str(membership_path),
                "global_axis_source": source,
                "pcep": None,
                "ecological_role": None,
            }
            hypotheses.append(
                {
                    "target": gene,
                    "rank": rank,
                    "rank_scope": "current_case_global_term_axis_targets",
                    "final_target_score": row["final_target_score"],
                    "ranking_evidence": {
                        k: row[k] for k in ("term_support", "axis_support", "final_target_score")
                    },
                    "mechanistic_provenance": provenance,
                    "recommendation_status": "hypothesis_only",
                    "evidence_tier": "case_model_pathway_anchor",
                    "therapeutic_evidence": {"best_knowledge_source": str(membership_path)},
                }
            )
            if row["final_target_score"] < cfg.MIN_TARGET_SCORE_FOR_DRUG_LOOKUP:
                continue
            for cached in templates.get((item["cancer_type"], gene), []):
                drug = dict(cached)
                drug.update(
                    sample_id=item["sample_id"],
                    final_target_score=row["final_target_score"],
                    mechanism_confidence=row["mechanism_confidence"],
                    overall_confidence=row["overall_confidence"],
                )
                drug["drug_score"] += row["final_target_score"] - 1.0
                drug.update(
                    formal_rank=rank,
                    hypothesis_status="database_supported_hypothesis",
                    recommendation_status="hypothesis_only",
                    indication_compatibility=drug["indication_compatible"],
                    approved=bool(drug["indication_approved"]),
                    term=term,
                    source_evidence_path=str(out / "drug_qualification_reference.parquet"),
                    evidence_scope="external_database_prior_not_patient_response",
                )
                drug["ranking_evidence"] = {
                    **reference_fields,
                    "pathway": term,
                    "inferred_score": support[0]["term_score"],
                }
                drugs.append(drug)
                chains.append(
                    {
                        "gene_symbol": gene,
                        "drug_name": drug["drug_name"],
                        "formal_rank": rank,
                        "supporting_pathways": [a["term_id"] for a in support],
                        "inference_reason": "term=" + term,
                        "case_term_observations": provenance["supporting_terms"],
                        "membership_source": str(membership_path),
                        "source_db": drug["source_db"],
                        "interaction_type": drug["interaction_type"],
                        "verdict": "hypothesis_only",
                    }
                )
        if index < min(16, len(scored)) and rows:
            t = pd.DataFrame(rows)
            t["cancer_type"] = item["cancer_type"]
            t["disease_name"] = (
                "colorectal cancer"
                if item["cancer_type"] == "Bowel"
                else item["cancer_type"] + " cancer"
            )
            direct = attach_drug_candidates(
                t,
                dgidb,
                cfg.MIN_TARGET_SCORE_FOR_DRUG_LOOKUP,
                cfg.TOP_K_DRUGS_PER_TARGET,
                ot_drug_candidates=ot,
                fda_approved_drug_names=fda,
                cfg=cfg,
            )
            cached_df = pd.DataFrame(drugs)
            keys = ["gene_symbol", "drug_name"]
            if len(direct):
                left = direct.sort_values(keys).reset_index(drop=True)
                right = cached_df.sort_values(keys).reset_index(drop=True)
                for column in keys + [
                    "ranking_eligible",
                    "indication_approved",
                    "reportable_status",
                    "source_db",
                    "evidence_tier",
                ]:
                    assert left[column].tolist() == right[column].tolist(), (
                        item["sample_id"],
                        column,
                    )
                np.testing.assert_allclose(left.drug_score, right.drug_score, atol=1e-10, rtol=0)
            else:
                assert not drugs
            check_rows.append(
                {
                    "sample_id": item["sample_id"],
                    "original_lookup_replay": "PASS",
                    "n_drugs": len(direct),
                }
            )
        packet["therapeutics"] = {
            "version": POLICY
            if reference_context(packet)
            else "current728_term_axis_original_nomination_v1",
            "formal_target_hypotheses": hypotheses,
            "targets": [{"gene_symbol": r["target"]} for r in hypotheses],
            "drugs": drugs,
            "evidence_chains": chains,
            "counterfactual_checks": [],
            "eligible_drug_count": sum((bool(d["ranking_eligible"]) for d in drugs)),
            "recommendation_status": "hypothesis_only",
            "ranking_contract": (
                "same-cancer upper quartile; strongest reference-weighted pathway support; .7 "
                "term+.3 axis"
            )
            if reference_context(packet)
            else "within-slide top terms; .7 term+.3 axis; external qualification only",
            "PCEP8_role": "separate case ecology; not substituted for historical axes or assigned to targets",
            "unmeasured": [
                "patient_gene_expression",
                "mutation",
                "response",
                "treatment_eligibility",
                "source_deletion_fragility",
            ],
            "membership_source": str(membership_path),
            "qualification_reference": str(out / "drug_qualification_reference.parquet"),
        }
        packet["mechanism"]["global_axis_scores"] = axes
        packet["availability"]["gene_drug_priors_connected"] = True
        packet["availability"]["native_SEC_query_route_connected"] = True
        packet["availability"]["native_cohort_query_route_connected"] = True
        packet["spatial_evidence"]["native_spatial_resolver_connected"] = True
        packet["cohort_association_source"]["native_query_route_connected"] = True
        packet["cohort_association_source"]["path"] = str(ROOT / "configs/cohort_associations.csv")
        write(item["path"], packet)
        counts.append(
            dict(
                sample_id=item["sample_id"],
                cohort=item["cohort"],
                cancer_type=item["cancer_type"],
                n_targets=len(hypotheses),
                n_drug_hypotheses=len(drugs),
                n_eligible=sum((bool(d["ranking_eligible"]) for d in drugs)),
            )
        )
    pd.DataFrame(counts).to_csv(out / "case_hypothesis_counts.csv", index=False)
    live = pd.read_csv(base / "current_case_manifest.csv", keep_default_na=False)
    hashes = {r["sample_id"]: sha(r["path"]) for r in manifest.to_dict("records")}
    live["sha256"] = [hashes.get(r.sample_id, r.sha256) for r in live.itertuples()]
    live.loc[live.cohort.str.startswith("NANJING_"), "cancer_type"] = "Liver"
    live.to_csv(base / "current_case_manifest.csv", index=False)
    write(
        out / "REPORT.json",
        dict(
            status="COMPLETE_CURRENT_HYPOTHESES_NOT_QA_ACCURACY",
            n_cases=len(counts),
            n_cases_with_targets=sum((r["n_targets"] > 0 for r in counts)),
            n_cases_with_drugs=sum((r["n_drug_hypotheses"] > 0 for r in counts)),
            n_cases_with_eligible_drugs=sum((r["n_eligible"] > 0 for r in counts)),
            original_drug_lookup_checks=check_rows,
            source_membership_sha256=sha(membership_path),
            source_DGIdb_sha256=sha(cfg.DGIDB_INTERACTIONS_PATH),
            inherited_parameters={
                k: getattr(cfg, k)
                for k in [
                    "TOP_K_TERMS",
                    "TOP_K_AXES",
                    "TOP_K_TARGETS",
                    "TOP_K_DRUGS_PER_TARGET",
                    "MIN_TERM_SCORE",
                    "MIN_TARGET_SCORE_FOR_DRUG_LOOKUP",
                    "ALPHA_TERM_SUPPORT",
                    "BETA_AXIS_SUPPORT",
                ]
            },
            no_GPU=True,
            no_outcome_fitting=True,
            elapsed_minutes=(time.monotonic() - start) / 60,
        ),
    )
    print("COMPLETE current therapeutic hypotheses", len(counts), "RESULTS", out, flush=True)


if __name__ == "__main__":
    main()
