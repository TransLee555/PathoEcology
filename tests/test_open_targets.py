import sys
from unittest.mock import patch
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "package_source/src/pathoecology/payload/runtime")
)
from therapeutics import opentargets_loader as ot
from therapeutics.config import TherapeuticsConfig
from therapeutics.case_evidence import open_targets_association
from vqa.evidence.target_ranking import ranking_evidence, ranking_text
from therapeutics.run_target_nomination import enrich_sample_context
from therapeutics.target_scorer import compute_ot_support, score_targets


class OpenTargets(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.write("target", [{"id": "ENSG1", "approvedSymbol": "GENE1"}])
        self.write(
            "disease",
            [
                {
                    "id": "EFO_0000305",
                    "name": "breast carcinoma",
                    "ancestors": ["MONDO_0004992", "MONDO_0007254"],
                },
                {
                    "id": "EFO_0001071",
                    "name": "lung carcinoma",
                    "ancestors": ["MONDO_0004992", "MONDO_0008903"],
                },
                {"id": "TEST_1", "name": "kidney disease", "ancestors": []},
                {"id": "TEST_2", "name": "adrenal carcinoma", "ancestors": ["MONDO_0004992"]},
            ],
        )
        self.cfg = TherapeuticsConfig()
        self.cases = enrich_sample_context(
            pd.DataFrame(
                [dict(sample_id=k, cancer_type=k) for k in ("Breast", "Lung", "Kidney", "Bowel")]
            ),
            self.cfg,
        )
        self.pairs = self.cases[["sample_id"]].assign(gene_symbol="GENE1")

    def write(self, name, rows):
        path = self.root / name
        path.mkdir(exist_ok=True)
        pd.DataFrame(rows).to_parquet(path / "records.parquet", index=False)
        return path

    def test_associations_distinguish_tumor_site_and_pan_disease_score(self):
        path = self.write(
            "association_overall_direct",
            [
                dict(targetId="ENSG1", diseaseId=key, associationScore=score)
                for key, score in [
                    ("EFO_0000305", 0.5),
                    ("EFO_0000305", 0.7),
                    ("EFO_0001071", 0.8),
                    ("TEST_1", 0.91),
                    ("TEST_2", 0.93),
                    ("EFO_9999999", 0.98),
                ]
            ],
        )
        table = ot.load_ot_overall_associations(path, {"GENE1"})
        self.assertEqual(len(table), 5)
        self.assertTrue(ot.load_ot_overall_associations(path, {"GENE2"}).empty)
        self.assertEqual(table.loc[table.disease_id == "EFO_9999999", "disease_name"].item(), "")
        values = compute_ot_support(self.pairs, table, pd.DataFrame(), self.cases, self.cfg)
        scores = values.set_index("sample_id")
        self.assertEqual(scores.at["Breast", "ot_overall_disease_id"], "EFO_0000305")
        self.assertEqual(scores.at["Lung", "ot_overall_disease_name"], "lung carcinoma")
        self.assertEqual(scores.ot_overall_score.to_list(), [0.7, 0.8, 0.0, 0.0])
        self.assertTrue(scores.ot_pan_overall_score.eq(0.98).all())
        self.assertAlmostEqual(scores.at["Breast", "ot_support"], self.cfg.LAMBDA_OT_OVERALL * 0.7)
        empty = pd.DataFrame()

        def rank(evidence):
            return score_targets(
                self.pairs.assign(term_support=0.6),
                self.pairs.assign(axis_support=0.4),
                empty,
                empty,
                evidence,
                empty,
                self.cfg,
            )

        before, after = rank(empty), rank(values)
        self.assertGreater(after.knowledge_confidence.max(), 0)
        pd.testing.assert_series_equal(before.final_target_score, after.final_target_score)

    def test_optional_source_and_mixed_name_columns(self):
        path = self.write(
            "association_by_datasource_direct",
            [
                dict(
                    targetId="ENSG1",
                    diseaseName=None,
                    diseaseFromSourceMappedId="EFO:0000305",
                    score=0.4,
                ),
                dict(targetId="ENSG1", diseaseName="Lung carcinoma", score=0.5),
            ],
        )
        df = ot.load_ot_datasource_associations(path / "records.parquet")
        scores = compute_ot_support(self.pairs, pd.DataFrame(), df, self.cases, self.cfg)
        self.assertEqual(scores.ot_datasource_score.tolist(), [0.4, 0.5, 0, 0])
        self.assertEqual(scores.ot_datasource_disease_id.tolist(), ["EFO_0000305", "", "", ""])

    def test_drug_evidence_keeps_explicit_indication_and_uses_id_only_as_fallback(self):
        rows = [
            dict(
                targetId="ENSG1",
                drugFromSource=drug,
                diseaseId=key,
                diseaseFromSource=label,
                score=0.65,
                clinicalStage="PHASE2",
                confidence="study",
            )
            for drug, key, label in [
                ("A", "EFO_0000305", "HER2-negative breast cancer"),
                ("B", "EFO_0001071", None),
                ("C", "EFO_9999999", ""),
                ("D", None, "EFO_0000305"),
            ]
        ]
        for name, loader, contexts in [
            (
                "clinical_precedence",
                ot.load_ot_clinical_drug_candidates,
                ot.load_ot_clinical_precedence_context_evidence,
            ),
            (
                "cancer_biomarkers",
                ot.load_ot_biomarker_drug_candidates,
                ot.load_ot_biomarker_context_evidence,
            ),
        ]:
            with self.subTest(table=name):
                path = self.write("evidence_" + name, rows)
                out = loader(path).set_index("drug_name")
                self.assertEqual(out.at["A", "disease_context"], "HER2-negative breast cancer")
                self.assertEqual(out.at["B", "disease_context"], "lung carcinoma")
                self.assertEqual(out.at["C", "disease_context"], "")
                self.assertEqual(out.at["D", "disease_context"], "breast carcinoma")
                self.assertFalse(out.approved.any())
                self.assertEqual(
                    set(contexts(path).disease_name),
                    {"her2-negative breast cancer", "lung carcinoma", "breast carcinoma"},
                )

    def test_association_is_separate_from_drug_evidence_and_rank(self):
        self.assertIsNone(open_targets_association({"ot_overall_score": 0.0}))
        link = open_targets_association(
            {
                "ot_overall_score": 0.67,
                "ot_overall_disease_id": "EFO_0000305",
                "ot_overall_disease_name": "breast carcinoma",
            }
        )
        row = dict(
            target="GENE1",
            rank=1,
            final_target_score=0.8,
            therapeutic_evidence={
                "open_targets_association": link,
                "drug_evidence_available": False,
            },
        )
        report = {"therapeutics": {"formal_target_hypotheses": [row]}}
        value = ranking_evidence(report, "GENE1")
        result = {"claims": [dict(source="target_ranking", value=value)]}
        self.assertEqual(value["final_target_score"], 0.8)
        self.assertNotIn("drug", value)
        self.assertNotIn("0.6700", ranking_text("Explain the ranking.", result))
        reply = ranking_text("What does Open Targets report?", result)
        self.assertIn("EFO_0000305", reply)
        self.assertIn("0.6700", reply)
        del row["therapeutic_evidence"]
        self.assertNotIn("open_targets_association", ranking_evidence(report, "GENE1"))

    def test_writer_receives_distinct_rank_disease_and_drug_records(self):
        from vqa.answers.grounded_dialogue import build_packet, explanation_prompt
        from vqa.evidence.atlas_runtime import returned_drug_sources

        association = open_targets_association(
            dict(
                ot_overall_score=0.45,
                ot_overall_direct_score=0.60,
                ot_overall_disease_id="EFO_0000305",
                ot_overall_disease_name="breast carcinoma",
            )
        )
        row = {
            "target": "GENE1",
            "rank": 1,
            "final_target_score": 0.82,
            "therapeutic_evidence": {"open_targets_association": association},
        }
        report = {
            "cancer_type": "Breast",
            "therapeutics": {"formal_target_hypotheses": [row, dict(row, target="GENE2", rank=2)]},
        }
        claim = dict(source="target_ranking", value=ranking_evidence(report, "GENE1"))
        link = dict(source="evidence_rows", value=[dict(gene_symbol="GENE1", drug_name="Drug A")])
        question = "Explain the rank, Open Targets disease score and drug links for GENE1."
        result = dict(
            claims=[claim, link],
            requests=[dict(operation="target_ranking"), dict(operation="links")],
        )
        with patch("vqa.answers.grounded_dialogue.graph_context", return_value=[]):
            _, ledger = build_packet(question, result, report, {}, self.root)
        self.assertNotIn("open_targets_association", ledger["C0"]["record"]["value"])
        self.assertEqual(ledger["C0"]["record"]["value"]["final_target_score"], 0.82)
        self.assertEqual(ledger["OT0"]["scope"], "reference_target_disease")
        self.assertEqual(ledger["OT0"]["record"], dict(gene_symbol="GENE1", **association))
        self.assertNotIn("OT1", ledger)
        links = returned_drug_sources(result, ledger)
        self.assertEqual(links, [dict(gene_symbol="GENE1", drug_name="Drug A", evidence_id="C1")])
        prompt = explanation_prompt(question, "en", ledger, {}, source_checked=True)
        text = " ".join(m["content"] for m in prompt)
        for token in ["[OT0]", "EFO_0000305", "breast carcinoma", "Drug A", "0.6", "0.45", "0.82"]:
            self.assertIn(token, text)
        self.assertIn("open_targets_association", claim["value"])

    def test_old_report_does_not_acquire_external_evidence(self):
        from vqa.evidence.target_ranking import association_sources

        row = dict(target="GENE1", rank=1, final_target_score=0.7)
        report = {"therapeutics": {"formal_target_hypotheses": [row]}}
        claim = dict(source="target_ranking", value=ranking_evidence(report, "GENE1"))
        self.assertEqual(list(association_sources(report, [claim])), [])
        reply = ranking_text("What is the Open Targets disease score?", {"claims": [claim]})
        self.assertIn("No matching Open Targets", reply)

    def test_disease_query_resolves_repeated_target_references(self):
        from vqa.planning.request_contract import apply_literal_constraints, validate_contract
        from vqa.planning.typed_contract_calls import decode_calls

        question = "For GENE1, what is its Open Targets association score?"
        anchors = [
            dict(id=key, type="target", canonical="GENE1", span=span, binding_source="literal")
            for key, span in [("E0", [4, 9]), ("H0", [19, 22])]
        ]
        packet = apply_literal_constraints(
            question,
            dict(
                text="For [E0:target], what is [H0:target] Open Targets association score?",
                references={a["id"]: a for a in anchors},
                anchors=anchors,
            ),
        )
        calls = dict(requests=[dict(operation="target_ranking", subject_ref="E0")])
        self.assertEqual(validate_contract(decode_calls(calls), packet), [])
        anchors[1]["canonical"] = "GENE2"
        errors = validate_contract(decode_calls(calls), packet)
        self.assertIn("TARGET_RANKING_OMITTED", [e["code"] for e in errors])

    def test_direct_lookup_uses_the_named_target_across_clauses(self):
        from vqa.evidence.target_ranking import association_lookup

        q = "Why is GENE1 ranked first? Give its Open Targets score and recorded drug links."
        refs = {key: dict(type="target", canonical="GENE1") for key in ("E0", "H0")}
        packet = dict(
            question=q,
            text=q.replace("GENE1", "[E0:target]").replace("its", "[H0:target]"),
            input_constraints=dict(target_ranking_subjects=["E0", "H0"], target_drug_research=True),
            anchors=list(refs.values()),
            references=refs,
        )
        self.assertEqual(
            association_lookup(packet),
            dict(operation="target_ranking_with_drug_research", subject_ref="E0"),
        )
        refs["H0"]["canonical"] = "GENE2"
        self.assertIsNone(association_lookup(packet))

    def test_score_lookup_leaves_other_tasks_to_the_planner(self):
        from vqa.evidence.target_ranking import association_lookup

        target = dict(type="target", canonical="GENE1")
        q = "What is the Open Targets disease association score for GENE1 in breast cancer?"
        packet = dict(
            question=q,
            text=q.replace("GENE1", "[E0:target]"),
            input_constraints=dict(target_ranking_subjects=["E0"]),
            anchors=[target],
            references={"E0": target},
            case_context=dict(cancer_type="Breast"),
        )
        self.assertEqual(
            association_lookup(packet), dict(operation="target_ranking", subject_ref="E0")
        )
        for suffix in (
            " Compare with lung cancer.",
            " Explain its mechanism.",
            " Is treatment indicated?",
        ):
            self.assertIsNone(
                association_lookup(dict(packet, text=packet["text"] + suffix, question=q + suffix))
            )

    def test_disease_record_does_not_supply_drug_links(self):
        from vqa.evidence.target_ranking import association_answer

        value = dict(
            target="GENE1",
            rank=1,
            final_target_score=0.82,
            open_targets_association=dict(
                disease_id="EFO_0000305",
                disease_name="breast carcinoma",
                context_score=0.45,
                direct_score=0.6,
            ),
        )
        result = dict(
            question="Give the Open Targets score and drug links for GENE1.",
            claims=[dict(source="target_ranking", value=value)],
            query_results=[dict(contract=dict(operation="links"), coverage=dict(complete=True))],
            requests=[dict(operation="target_ranking"), dict(operation="links")],
        )
        ledger = dict(
            OT0=dict(scope="reference_target_disease", record=value["open_targets_association"])
        )
        text = association_answer(result, ledger)
        for term in ["0.6000", "0.4500", "No drug link for GENE1"]:
            self.assertIn(term, text)
        self.assertNotIn("0.8200", text)
        ledger["C1"] = dict(
            scope="retrieved_case_evidence",
            record=dict(
                source_kind="evidence_rows",
                value=[
                    dict(gene_symbol="GENE1", drug_name="Drug A"),
                    dict(gene_symbol="GENE2", drug_name="Drug B"),
                ],
            ),
        )
        text = association_answer(result, ledger)
        self.assertIn("Drug A", text)
        self.assertNotIn("Drug B", text)
        self.assertNotIn("No drug", text)

    def test_contradictory_breast_subtypes_are_skipped(self):
        path = self.write(
            "association_overall_direct",
            [
                dict(
                    targetId="ENSG1",
                    diseaseName="HER2-positive breast carcinoma",
                    associationScore=0.93,
                ),
                dict(
                    targetId="ENSG1",
                    diseaseName="HER2-negative breast carcinoma",
                    associationScore=0.41,
                ),
            ],
        )
        cases = self.cases.copy()
        cases.loc[cases.sample_id == "Breast", "disease_name"] = "HER2-negative breast cancer"
        scores = compute_ot_support(
            self.pairs, ot.load_ot_overall_associations(path), pd.DataFrame(), cases, self.cfg
        )
        self.assertEqual(scores.ot_overall_score.tolist(), [0.41, 0, 0, 0])
        self.assertEqual(scores.ot_pan_overall_score.tolist(), [0.93] * 4)

    def test_damaged_partition_is_reported(self):
        path = self.write(
            "association_overall_direct",
            [dict(targetId="ENSG1", diseaseId="EFO_0000305", associationScore=0.5)],
        )
        (path / "invalid.parquet").write_bytes(b"invalid")
        with self.assertRaisesRegex(ValueError, "invalid.parquet"):
            ot.load_ot_overall_associations(path)

    def test_missing_dictionary_does_not_silently_zero_id_only_scores(self):
        path = self.write(
            "association_overall_direct",
            [dict(targetId="ENSG1", diseaseId="EFO_0000305", associationScore=0.4)],
        )
        (self.root / "disease" / "records.parquet").unlink()
        with self.assertRaisesRegex(ValueError, "disease table"):
            ot.load_ot_overall_associations(path)

    def test_conflicting_labels_are_rejected(self):
        self.write("disease", [{"id": "X_1", "name": "one"}, {"id": "X_1", "name": "two"}])
        path = self.write(
            "association_overall_direct",
            [dict(targetId="ENSG1", diseaseId="X_1", associationScore=0.3)],
        )
        with self.assertRaisesRegex(ValueError, "X_1"):
            ot.load_ot_overall_associations(path)


if __name__ == "__main__":
    unittest.main()
