import math
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=8)
def _members(path, size, mtime):
    import pandas as pd

    rows = pd.read_parquet(path, columns=["term_id", "gene_symbol"])
    return frozenset(((str(t), str(g)) for (t, g) in rows.itertuples(index=False, name=None)))


def formal_links(report, entities):
    tx = report.get("therapeutics") or {}
    genes = {str(e["value"]) for e in entities if e["type"] == "target"}
    drugs = {str(e["value"]) for e in entities if e["type"] == "drug"}
    terms = {str(e["value"]) for e in entities if e["type"] == "term"}
    formal = report.get("mechanism", {}).get("formal_terms", [])
    by_name = {str(r.get("term_name") or r["term_id"]): r for r in formal}
    by_id = {str(r["term_id"]): r for r in formal}
    wanted = {str((by_name.get(t) or by_id.get(t) or {}).get("term_id", t)) for t in terms}
    candidates = []
    if not drugs:
        for i, row in enumerate(tx.get("formal_target_hypotheses", [])):
            gene = str(row.get("target") or row.get("gene_symbol") or "")
            if genes and gene not in genes:
                continue
            p = row.get("mechanistic_provenance") or {}
            for observation in p.get("supporting_terms", []):
                candidates.append(
                    (
                        gene,
                        "",
                        observation,
                        p.get("membership_source") or tx.get("membership_source"),
                        f"therapeutics.formal_target_hypotheses[{i}].mechanistic_provenance",
                        row,
                    )
                )
    for i, row in enumerate(tx.get("evidence_chains", [])):
        if not (drugs or genes or terms):
            continue
        gene = str(row.get("gene_symbol") or row.get("target_gene") or "")
        drug = str(row.get("drug_name") or "")
        if genes and gene not in genes or (drugs and drug not in drugs):
            continue
        observations = {str(v["term_id"]): v for v in row.get("case_term_observations", [])}
        for term in row.get("supporting_pathways", []):
            registered = by_name.get(str(term)) or by_id.get(str(term))
            tid = str(registered["term_id"]) if registered else str(term)
            observation = observations.get(tid)
            if observation:
                candidates.append(
                    (
                        gene,
                        drug,
                        observation,
                        row.get("membership_source") or tx.get("membership_source"),
                        f"therapeutics.evidence_chains[{i}]",
                        row,
                    )
                )
    links = []
    missing = []
    seen = set()
    for gene, drug, obs, path, source, row in candidates:
        tid = str(obs.get("term_id") or "")
        if wanted and tid not in wanted:
            continue
        identity = (gene, drug, tid)
        if identity in seen:
            continue
        registered = by_id.get(tid)
        if not registered:
            missing.append({"edge": identity, "reason": "term_not_in_case_registry"})
            continue
        actual = registered.get("score")
        score = obs.get("score")
        if (
            not isinstance(actual, (int, float))
            or not isinstance(score, (int, float))
            or (not math.isfinite(actual))
            or (not math.isclose(score, actual, rel_tol=1e-05, abs_tol=1e-06))
        ):
            missing.append({"edge": identity, "reason": "case_term_score_mismatch_or_missing"})
            continue
        if not path or not Path(path).is_file():
            missing.append({"edge": identity, "reason": "membership_source_unavailable"})
            continue
        p = Path(path)
        st = p.stat()
        if (tid, gene) not in _members(str(p), st.st_size, st.st_mtime_ns):
            missing.append({"edge": identity, "reason": "membership_edge_absent"})
            continue
        seen.add(identity)
        links.append(
            {
                "gene_symbol": gene,
                "drug_name": drug,
                "term_id": tid,
                "term_name": registered.get("term_name") or tid,
                "case_score": actual,
                "case_id": report.get("case_id") or report.get("sample_id"),
                "membership_source": str(p),
                "membership_record": f"{tid}::{gene}",
                "case_chain_source": source,
                "drug_relation_source": row.get("source_db") if drug else None,
                "interaction_type": row.get("interaction_type") if drug else None,
                "evidence_scope": (
                    "case_model_score_and_registered_gene_membership; "
                    "database_drug_relation_is_not_patient_response"
                ),
                "FDA_label_independently_verified": False,
            }
        )
    if wanted:
        from therapeutics.reference_nomination import pathway_drug_links

        expanded = pathway_drug_links(report, wanted, genes, drugs)
        keys = {(r["gene_symbol"], r["drug_name"], r["term_id"]) for r in expanded}
        links = expanded + [
            r for r in links if (r["gene_symbol"], r["drug_name"], r["term_id"]) not in keys
        ]
    return {
        "links": links,
        "missing_edges": missing,
        "query_executed": True,
        "status": "completed"
        if links
        else "completed_no_match"
        if not missing
        else "insufficient_evidence",
        "constraints": {"targets": sorted(genes), "drugs": sorted(drugs), "terms": sorted(wanted)},
        "drug_lookup_scope": (
            "stored case chains and pathway-specific reference pharmacology; patient "
            "eligibility unassessed"
        ),
        "drug_relation_count": sum((bool(row["drug_name"]) for row in links)),
    }


def answer_formal_links(report, compiled):
    entities = [
        {"type": b["type"], "value": b.get("canonical", b.get("value"))}
        for b in compiled.binding_provenance
    ]
    result = formal_links(report, entities)
    targets = [r for r in result["links"] if not r["drug_name"]][:3]
    drugs = [r for r in result["links"] if r["drug_name"]][:3]
    preview = targets + drugs
    result["claim_preview"] = {
        "returned_count": len(preview),
        "total_count": len(result["links"]),
        "truncated": len(preview) < len(result["links"]),
        "selection": (
            "first three target links and first three drug links in source order; complete "
            "records retained in links"
        ),
    }
    claims = [{"source": "formal_mechanism_link", "value": r} for r in preview]
    text = []
    if result["claim_preview"]["truncated"]:
        text.append(
            (
                f"Reviewed {len(result['links'])} links. Showing up to three targets and three "
                "drug links, see the retrieved records for details."
            )
        )
    for r in preview:
        relation = f"{r['gene_symbol']}—{r['drug_name']}" if r["drug_name"] else r["gene_symbol"]
        text.append(
            (
                f"{relation}: pathway {r['term_name']} ({r['term_id']}), model "
                f"score={r['case_score']:.8g}. membership source "
                f"{r['membership_source']}#{r['membership_record']}. case record "
                f"{r['case_chain_source']}."
            )
        )
    if not text:
        text = []
    if result["missing_edges"]:
        text.append("Missing links: " + str(result["missing_edges"]))
    text.append(
        (
            "These records support research hypotheses. They cannot establish measured "
            "expression, efficacy or treatment eligibility.Check the current FDA label "
            "independently."
        )
    )
    return {
        "answer": "\n".join(text),
        "claims": claims,
        "citations": list(
            dict.fromkeys(
                (r["membership_source"] + "#" + r["membership_record"] for r in result["links"])
            )
        ),
        "focal_entities": entities,
        "link_query_receipt": result,
        "reasoning_state": {"formal_mechanism_links": result["links"]},
        "factual_validation": {
            "valid": True,
            "authority": "exact_case_score_and_source_membership_join",
        },
    }
