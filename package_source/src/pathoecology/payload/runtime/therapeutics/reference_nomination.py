import hashlib
import json
import math
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import pandas as pd
from vqa.evidence.compound_evidence import reference_table

POLICY = "same_cancer_pathway_reference_v1"
ROOT = Path(__file__).resolve().parents[1]
SYMBOL = re.compile("(?<![A-Za-z0-9])[A-Z][A-Z0-9-]{1,}(?![A-Za-z0-9])")


def online_reference(context, sample_id, scores):
    table = reference_table()
    if not context or context.get("sample_id") != sample_id or (not context.get("patient_id")):
        return None
    organ = str(context.get("cancer_type", "")).lower()
    if (
        context.get("checkpoint") != table["checkpoint"]
        or organ not in table["sites"]
        or context.get("background_threshold") != 0.5
        or (context.get("patch_limit") != 0)
        or (set(scores) != set(table["terms"]))
    ):
        return None
    patient = context["patient_id"].upper()
    if patient.startswith("TCGA-"):
        patient = patient[:12]
    fold = 1 - hashlib.sha256(patient.encode()).digest()[0] % 2
    group = table["sites"][organ][fold]
    return dict(
        organ=organ,
        fold=fold,
        n=group["n"],
        checkpoint=table["checkpoint"],
        quantiles=table["quantiles"],
        cutoffs=dict(zip(table["terms"], group["values"])),
    )


@lru_cache(maxsize=1)
def pathway_members():
    files = ROOT / "biology_sources"
    events = defaultdict(dict)
    for entry in json.loads((files / "index.json").read_text())["records"]:
        if entry.get("format") != "reactome_pathway_json":
            continue
        record = json.loads((files / entry["snapshot"]).read_text())
        for event in record.get("hasEvent", []):
            if event.get("speciesName", "Homo sapiens") != "Homo sapiens":
                continue
            for symbol in SYMBOL.findall(event["displayName"]):
                events[entry["entity"]].setdefault(
                    symbol, event["stId"] + " " + event["displayName"]
                )
    frame = pd.read_parquet(ROOT / "vendor/PLM/pathways/term_gene_set.parquet").drop_duplicates()
    return {
        term: [(gene, events[term].get(gene, "")) for gene in group.gene_symbol]
        for (term, group) in frame.groupby("term_id")
    }


def reference_expansion(sample_id, scores, reference):
    members = pathway_members()
    rows = []
    ranks = {term: i for (i, term) in enumerate(sorted(scores, key=scores.get, reverse=True), 1)}
    for term, score in scores.items():
        cuts = reference["cutoffs"].get(term)
        genes = members.get(term)
        if not cuts or not genes or (not math.isfinite(score)):
            continue
        q = dict(zip(reference["quantiles"], cuts))
        iqr = q[75] - q[25]
        if score <= q[75] or iqr <= 0:
            continue
        excess = (score - q[50]) / iqr
        for gene, event in genes:
            weight = 1.0 if event else 1 / math.sqrt(len(genes))
            rows.append(
                (
                    sample_id,
                    term,
                    score,
                    gene,
                    weight,
                    excess * weight,
                    term,
                    1,
                    "Reactome event" if event else "term_gene_set",
                    event,
                    ranks[term],
                    q[50],
                    q[75],
                    q[90],
                    excess,
                    reference["organ"],
                    reference["n"],
                    reference["fold"],
                )
            )
    return pd.DataFrame(
        rows,
        columns=[
            "sample_id",
            "term_id",
            "term_score",
            "gene_symbol",
            "pathway_support_weight",
            "term_gene_support",
            "term_name",
            "evidence_count",
            "source",
            "reference_event",
            "within_slide_rank",
            "reference_median",
            "reference_q75",
            "reference_q90",
            "reference_iqr_deviation",
            "reference_organ",
            "reference_n",
            "reference_fold",
        ],
    )


@lru_cache(maxsize=1)
def pharmacology_index():
    from therapeutics.config import TherapeuticsConfig

    path = TherapeuticsConfig().DGIDB_INTERACTIONS_PATH
    columns = [
        "gene_name",
        "drug_name",
        "interaction_source_db_name",
        "interaction_type",
        "anti_neoplastic",
        "drug_concept_id",
    ]
    rows = pd.read_csv(path, sep="\t", usecols=columns).dropna()
    actions = {
        "inhibitor",
        "antagonist",
        "agonist",
        "modulator",
        "blocker",
        "activator",
        "negative modulator",
        "positive modulator",
    }
    rows = rows[
        rows.anti_neoplastic.astype(str).str.lower().eq("true")
        & rows.interaction_type.isin(actions)
    ]
    index = defaultdict(list)
    for (gene, drug, concept), group in rows.groupby(["gene_name", "drug_name", "drug_concept_id"]):
        evidence = sorted(set(zip(group.interaction_source_db_name, group.interaction_type)))
        index[gene].append(dict(drug=drug, concept=concept, evidence=evidence, source=str(path)))
    return index


def pathway_drug_links(report, wanted, genes, drugs):
    from vqa.evidence.compound_evidence import reference_context

    records = {
        r["term_id"]: r
        for r in report["mechanism"].get("formal_terms", [])
        if isinstance(r, dict) and r.get("term_id") and isinstance(r.get("score"), (int, float))
    }
    ref = reference_context(report)
    if ref is None:
        ref = online_reference(
            report.get("pathway_scoring_context"), report.get("sample_id"), records
        )
    if not ref or not wanted:
        return []
    links = []
    for term in sorted(wanted & records.keys() & ref["cutoffs"].keys()):
        value = records[term]
        cuts = dict(zip(ref["quantiles"], ref["cutoffs"][term]))
        if not math.isfinite(value["score"]) or value["score"] <= cuts[75] or cuts[75] <= cuts[25]:
            continue
        for gene, event in pathway_members().get(term, []):
            if not event or (genes and gene not in genes):
                continue
            for pair in pharmacology_index().get(gene, []):
                if drugs and pair["drug"] not in drugs:
                    continue
                sources = pair["evidence"]
                links.append(
                    dict(
                        gene_symbol=gene,
                        drug_name=pair["drug"],
                        term_id=term,
                        term_name=value.get("term_name") or term,
                        case_score=value["score"],
                        case_id=report.get("case_id") or report.get("sample_id"),
                        membership_source=str(ROOT / "vendor/PLM/pathways/term_gene_set.parquet"),
                        membership_record=term + "::" + gene,
                        reference_event=event,
                        reference_q75=cuts[75],
                        reference_median=cuts[50],
                        reference_n=ref["n"],
                        reference_organ=ref["organ"],
                        reference_fold=ref["fold"],
                        case_chain_source="same_pathway_training_reference_and_Reactome_event",
                        drug_relation_source=pair["source"],
                        drug_concept_id=pair["concept"],
                        drug_evidence_rows=sources,
                        interaction_type="; ".join((s + ": " + a for (s, a) in sources)),
                        evidence_scope=(
                            "external pharmacology of a named reaction participant; patient "
                            "eligibility unassessed"
                        ),
                        FDA_label_independently_verified=False,
                    )
                )
    return sorted(
        links,
        key=lambda r: (
            -len({s for (s, a) in r["drug_evidence_rows"]}),
            r["term_id"],
            r["gene_symbol"],
            r["drug_name"],
        ),
    )
