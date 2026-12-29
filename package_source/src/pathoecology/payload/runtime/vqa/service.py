from functools import lru_cache

from vqa.interactive_engine import ConversationSession, load_case_bundle


class DialogueSession(ConversationSession):
    def __init__(self, bundle_path, *, use_llm_planner=True, router_mode="semantic_dialogue"):
        super().__init__(bundle_path, use_llm_planner=use_llm_planner, router_mode=router_mode)
        from vqa.evidence.case_context import initial_report_context

        (bundle, report) = self.loaded_case
        _require_release_bundle(bundle, report, self.bundle_path)
        report["_query_report_context"] = initial_report_context(report, bundle)


def answer_once(bundle_path, question, *, loaded_case=None, use_llm_planner=True, **selection):
    from vqa.evidence.case_context import initial_report_context
    from vqa.interactive_engine import answer_case_bundle
    from vqa.planning.conversation import ConversationState

    loaded_case = loaded_case if loaded_case is not None else load_case_bundle(bundle_path)
    (bundle, report) = loaded_case
    _require_release_bundle(bundle, report, bundle_path)
    report["_query_report_context"] = initial_report_context(report, bundle)
    return answer_case_bundle(
        bundle_path,
        question,
        loaded_case=loaded_case,
        conversation_state=ConversationState(),
        router_mode="semantic_dialogue",
        use_llm_planner=use_llm_planner,
        **selection,
    )


def _require_release_bundle(bundle, report, bundle_path):
    import json
    import math
    import os
    from pathlib import Path

    if not os.environ.get("PATHOECO_RELEASE_RUNTIME_MANIFEST"):
        return
    if (
        isinstance(bundle, dict)
        and bundle.get("txgame_uri")
        and report.get("_formal_ecology_bundle")
    ):
        path = Path(bundle["txgame_uri"])
        if not path.is_absolute():
            path = Path(bundle_path).resolve().parent / path
        therapeutic = json.loads(path.read_text()).get("therapeutic_hypotheses", {})
        required = {
            "eligible_drug_hypotheses",
            "eligible_drug_count",
            "target_hypotheses",
            "base_evidence_chain_count",
        }
        if not required.issubset(therapeutic):
            raise ValueError(
                "RELEASE_THERAPEUTICS_INCOMPLETE: missing computed drug-stage metadata"
            )
        count = therapeutic["eligible_drug_count"]
        if count != len(therapeutic["eligible_drug_hypotheses"]):
            raise ValueError(
                "RELEASE_THERAPEUTICS_INCOMPLETE: drug count differs from stored evidence"
            )
        if count == 0 and (not therapeutic.get("empty_drug_reason")):
            raise ValueError("RELEASE_THERAPEUTICS_INCOMPLETE: empty result has no recorded reason")
        if count and (not report.get("therapeutics", {}).get("drugs")):
            raise ValueError(
                "RELEASE_THERAPEUTICS_INCOMPLETE: drug hypotheses were not exposed to QA"
            )
        return
    tx = report.get("therapeutics") or {}
    from therapeutics.reference_nomination import POLICY

    if tx.get("version") not in ("current728_term_axis_original_nomination_v1", POLICY):
        raise ValueError(
            (
                "RELEASE_CANONICAL_BUNDLE_REQUIRED: use a complete canonical bundle or a verified "
                "existing cached-report drug-stage output"
            )
        )
    required = {
        "formal_target_hypotheses",
        "targets",
        "drugs",
        "evidence_chains",
        "eligible_drug_count",
        "membership_source",
        "qualification_reference",
    }
    if not required.issubset(tx):
        raise ValueError("RELEASE_THERAPEUTICS_INCOMPLETE: cached drug-stage output is incomplete")
    for key in ["membership_source", "qualification_reference"]:
        if not Path(tx[key]).is_file():
            raise ValueError("RELEASE_COMPONENT_MISSING: " + key)
    if tx["eligible_drug_count"] != sum((bool(d.get("ranking_eligible")) for d in tx["drugs"])):
        raise ValueError("RELEASE_THERAPEUTICS_INCOMPLETE: incorrect cached eligible count")
    pairs = {(str(d.get("gene_symbol")), str(d.get("drug_name"))) for d in tx["drugs"]}
    chains = {
        (str(d.get("gene_symbol") or d.get("target_gene")), str(d.get("drug_name")))
        for d in tx["evidence_chains"]
    }
    if pairs != chains:
        raise ValueError("RELEASE_THERAPEUTICS_INCOMPLETE: drug records and evidence chains differ")
    path = Path(tx["qualification_reference"])
    st = path.stat()
    keys = _qualification_keys(str(path), st.st_size, st.st_mtime_ns)
    if not pairs <= keys:
        raise ValueError(
            "RELEASE_THERAPEUTICS_INCOMPLETE: drug pair absent from recorded qualification source"
        )
    scores = {
        str(r["term_id"]): r["score"] for r in report.get("mechanism", {}).get("formal_terms", [])
    }
    for chain in tx["evidence_chains"]:
        for observation in chain.get("case_term_observations", []):
            term = str(observation.get("term_id"))
            if term not in scores or not math.isclose(
                float(scores[term]), float(observation["score"]), rel_tol=1e-06, abs_tol=1e-07
            ):
                raise ValueError("RELEASE_THERAPEUTICS_INCOMPLETE: drug chain case score mismatch")


@lru_cache(maxsize=8)
def _qualification_keys(path, size, mtime):
    import pandas as pd

    frame = pd.read_parquet(path, columns=["gene_symbol", "drug_name"])
    return set(zip(frame.gene_symbol.astype(str), frame.drug_name.astype(str)))
