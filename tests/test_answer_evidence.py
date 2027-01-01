import sys
import unittest
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "package_source/src/pathoecology/payload/runtime")
)
from vqa import evidence_checks as ec
from vqa.answers.support_contracts import evidence_sentences, split_sentences


class SentenceChecks(unittest.TestCase):
    def test_scientific_numbers(self):
        text = "The score was −0.659 (s.d. 0.040). The proportion was 33.3% (2 of 6)."
        self.assertEqual(
            split_sentences(text),
            [
                "The score was −0.659 (s.d. 0.040).",
                "The proportion was 33.3% (2 of 6).",
            ],
        )
        self.assertEqual(split_sentences("p = 0.001, q = 1.2e-3."), ["p = 0.001, q = 1.2e-3."])

    def test_boundaries(self):
        self.assertEqual(split_sentences("  \n  "), [])
        self.assertEqual(
            split_sentences("See Fig. 6a, e.g. the first row. Why?\nCheck the score!"),
            [
                "See Fig. 6a, e.g. the first row.",
                "Why?",
                "Check the score!",
            ],
        )
        self.assertEqual(split_sentences("PCEP08 vs. PCEP07"), ["PCEP08 vs. PCEP07"])

    def test_sources_follow_the_original_paragraph(self):
        from vqa.answers.source_verifier import retain_supported_units

        first = dict(
            kind="observation", text="The score was 0.659. It ranked first.", evidence_ids=["C0"]
        )
        second = dict(kind="background", text="A separate claim.", evidence_ids=["K1", "K2"])
        response = {"paragraphs": [first, second]}
        units = evidence_sentences(response)
        self.assertEqual([u["sentence_id"] for u in units], ["T0", "T1", "T2"])
        self.assertEqual([u["evidence_ids"] for u in units], [["C0"], ["C0"], ["K1", "K2"]])
        self.assertEqual([u["kind"] for u in units], ["observation", "observation", "background"])
        checks = [{"sentence_id": u["sentence_id"], "verdict": "supported"} for u in units]
        audit = {"sentences": units, "checks": checks}
        self.assertEqual(retain_supported_units(response, audit)["paragraphs"], [first, second])
        checks[1]["verdict"] = "unsupported"
        self.assertEqual(retain_supported_units(response, audit)["paragraphs"], [second])
        second["evidence_ids"] = ["C0"]
        self.assertIsNone(retain_supported_units(response, audit))

    def test_percentages(self):
        from vqa.answers.source_display import display_bindings

        displays = display_bindings({"C0": {"record": {"fraction": 1 / 3}}})
        self.assertIn("33.3%", displays)
        self.assertTrue(all(key.isascii() for key in displays))


class EvidenceChecks(unittest.TestCase):
    def test_patch_fraction_scope(self):
        from vqa.answers.source_verifier import source_semantic_errors

        ledger = {
            "C0": {
                "scope": "retrieved_case_evidence",
                "record": {"source_kind": "case_tissue_summary", "value": {"fraction": 0.125}},
            }
        }
        for text, invalid in (
            ("Tumor accounts for 12.5% of retained patches.", False),
            ("Proportions are image-derived estimates.", False),
            ("The patch fractions describe image-predicted classes.", False),
            ("These are patch fractions, not percentages of the slide.", False),
            ("Tumor covers 12.5% of the slide.", True),
            ("Tumor comprises 12.5 percent of tissue area.", True),
            ("Area was not measured. Tumor covers 12.5% of the image.", True),
            ("The labels are not measured, but tumor covers 12.5% of the slide.", True),
        ):
            with self.subTest(text=text):
                errors = source_semantic_errors(text, ["C0"], ledger)
                codes = [e["code"] for e in errors]
                self.assertEqual("RETAINED_PATCH_FRACTION_AS_IMAGE_AREA" in codes, invalid)

    def test_pathway_labels_and_case_claims(self):
        from vqa.answers.source_verifier import case_inference_errors

        ledger = {
            "C0": {
                "scope": "retrieved_case_evidence",
                "record": {
                    "source_kind": "mechanism_context.formal_terms",
                    "value": {"term_name": "response to oxidative stress"},
                },
            }
        }
        for text, invalid in (
            ("The pathway scores for this case reflect stress-related pathways.", False),
            ("Model outputs for this case include stress and immune response pathways.", False),
            ("The scores do not establish that this case has oxidative stress.", False),
            ("The model outputs prove that this case has oxidative stress.", True),
            ("Protein levels were not measured. This case shows pathway activation.", True),
            ("Tumor-rich patches show active signaling.", True),
            ("The model outputs confirm that this case has active stress pathways.", True),
        ):
            with self.subTest(text=text):
                errors = case_inference_errors(text, ["C0"], ledger)
                codes = [e["code"] for e in errors]
                self.assertEqual("UNMEASURED_CASE_INFERENCE" in codes, invalid)

    def test_tie_and_denominator(self):
        e = {
            "contacts": [
                dict(center="tumor", neighbor="stroma", base=6, touching=2),
                dict(center="tumor", neighbor="lymphocyte-rich tissue", base=6, touching=2),
            ]
        }
        start = (
            "Tumor patches more often border stroma (2 of 6, 33.3%) than lymphocyte-rich tissue "
        )
        self.assertIn(
            "CONTACT_DENOMINATOR_OR_COUNT", ec.numeric_issues(start + "(2 of 60, 3.3%).", e)
        )
        self.assertIn("CONTACT_ORDER_OR_BASE", ec.numeric_issues(start + "(2 of 6, 33.3%).", e))
        self.assertEqual([], ec.numeric_issues("Tumor patches border stroma (2 of 6, 33.3%).", e))

    def test_units_and_rounding(self):
        self.assertTrue(ec.ratio_ok(2, 3, "66.7"))
        self.assertFalse(ec.ratio_ok(1, 0, "0"))
        self.assertFalse(ec.ratio_ok(2, 3, "66.5"))
        self.assertIn(
            "FRACTION_MISMATCH", ec.numeric_issues("Of the total, 2 of 3 (33.3%) were positive.")
        )
        self.assertFalse(ec.numeric_issues("One region contains 2 of 3 (66.7%) patches."))

    def test_signed_comparison(self):
        sentence = (
            "A lower score for stroma (1.3) than tumor (1.2) or lymphocyte-rich tissue (0.7)."
        )
        self.assertIn("COMPARISON_REVERSED", ec.numeric_issues(sentence))
        self.assertFalse(ec.numeric_issues(sentence.replace("lower", "higher")))
        self.assertIn("COMPARISON_REVERSED", ec.numeric_issues("−0.9 > −0.8"))
        self.assertFalse(ec.numeric_issues("−0.9 < −0.8"))

    def test_role(self):
        e = {"median": {"stroma": -0.47, "tumor": -0.72}}
        self.assertIn(
            "MEDIAN_ROLE_MISMATCH", ec.numeric_issues("The highest median is in tumor at -0.72.", e)
        )
        self.assertFalse(ec.numeric_issues("The highest median is in stroma at -0.47.", e))

    def test_followup(self):
        history = "The model identified a higher score in one region of the slide."
        self.assertIn("PRIOR_ANSWER_REPEATED", ec.followup_issues(history, history))
        self.assertIn(
            "SPECIFY_INDEPENDENT_MEASUREMENT",
            ec.followup_issues("Compare the two sites.", history, True),
        )
        self.assertEqual(
            [],
            ec.followup_issues(
                "Compare spatial RNA levels in tissue-matched regions.", history, True
            ),
        )

    def test_citations_and_alternate_median_wording(self):
        ledger = {
            "A": {
                "scope": "retrieved_case_evidence",
                "record": {"value": {"median": {"tumor": 0.2, "stroma": 0.6}}},
            },
            "H": {
                "scope": "same_case_previous_verified_evidence",
                "record": {"value": {"median": {"tumor": 0.8, "stroma": 0.1}}},
            },
        }
        for text in (
            "The median is highest in tumor at 0.2.",
            "The highest compartment median is 0.2 in tumor.",
            "Tumor has the highest median.",
        ):
            errors = ec.guidance_errors(
                [dict(text=text, evidence_ids=["A", "H"])], ledger, "", False
            )
            self.assertEqual(errors, [dict(code="MEDIAN_ROLE_MISMATCH", paragraph=0)])
        text = "The highest compartment median is 0.6 in stroma."
        self.assertFalse(
            ec.guidance_errors([dict(text=text, evidence_ids=["A"])], ledger, "", False)
        )

    def test_adapter_revision_and_files(self):
        from tempfile import TemporaryDirectory

        from vqa.answer_adapter import REVISION, verify_adapter

        with TemporaryDirectory() as path:
            with self.assertRaisesRegex(ValueError, "revision"):
                verify_adapter(path, "unknown")
            with self.assertRaisesRegex(ValueError, "adapter_config"):
                verify_adapter(path, REVISION)

    def test_installer_tracks_the_writer(self):
        import json

        from vqa.answer_adapter import DIGESTS

        root = Path(__file__).resolve().parents[1]
        manifest = json.loads((root / "resource_manifest.json").read_text())
        lookup = {r["path"]: r["sha256"] for r in manifest["files"]}
        lock = json.loads(
            (root / "package_source/src/pathoecology/payload/RUNTIME_MANIFEST.json").read_text()
        )
        for name, digest in DIGESTS.items():
            key = "assets/models/answer_adapter/" + name
            self.assertEqual(lookup[key], digest)
            self.assertEqual(lock["required_resources_sha256"][key], digest)


class DialoguePresentation(unittest.TestCase):
    def test_references_are_separate_from_answer_text(self):
        from vqa.answers.source_display import paragraph_text
        from workbench.services.answer_presentation import public_answer, public_source_links

        paragraphs = [
            dict(text="Complement C3 was discussed. [C0, K10]", evidence_ids=["C0", "K10"]),
            dict(text="H1 loops were counted. [B2]", evidence_ids=["B2"]),
        ]
        ledger = {
            "C0": {"scope": "retrieved_case_evidence"},
            "B2": {"scope": "reference_method_definition"},
            "K10": {
                "scope": "reference_definition",
                "record": {"entity": "Complement"},
                "source": {"url": "https://example.org/complement"},
            },
        }
        generation = {
            "status": "generated_source_bound_pending_review",
            "paragraphs": paragraphs,
            "source_ledger": ledger,
        }
        result = {"answer_generation": generation, "answer": "Unused text [Q0]"}
        expected = "Complement C3 was discussed.\n\nH1 loops were counted."
        self.assertEqual(paragraph_text(paragraphs), expected)
        self.assertEqual(public_answer("Summarize the records.", result), expected)
        self.assertEqual(paragraphs[0]["evidence_ids"], ["C0", "K10"])
        self.assertEqual(
            public_source_links(result),
            [{"title": "Complement", "url": "https://example.org/complement"}],
        )

    def test_source_notes_and_coverage(self):
        from workbench.services.answer_presentation import public_answer

        result = {
            "answerability": "insufficient_evidence",
            "answer": (
                "Check [TP53] and E3 ligase activity. [background anchors K1, B2]\n\n"
                "Evidence keys by paragraph\nP1   C0\nP2   C1, C2, C3, B0, K12"
            ),
            "coverage_notice": "The assay is missing. [Q2]",
        }
        self.assertEqual(
            public_answer("What is missing?", result),
            "Check [TP53] and E3 ligase activity.\n\nThe assay is missing.",
        )

    def test_private_turns_and_conversations(self):
        import json
        import tempfile
        from workbench.services.web_dialogue_service import DialogueAudit

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            first, second = DialogueAudit(root), DialogueAudit(root)
            self.assertNotEqual(first.directory, second.directory)
            for log, question, number in [
                (first, "Where?", 1),
                (second, "Why?", 1),
                (first, "How?", 2),
            ]:
                result = {
                    "answer": "One region.",
                    "answer_generation": {
                        "status": "generated_and_support_checked",
                        "paragraphs": [{"text": "One region.", "evidence_ids": ["C0"]}],
                        "source_ledger": {"C0": {"record": {"count": 1}}},
                        "attempts": [{"attempt": 1}],
                    },
                }
                log.save(question, result)
                turn = log.directory / f"turn_{number:04d}"
                files = {p.stem: json.loads(p.read_text()) for p in turn.glob("*.json")}
                self.assertEqual(set(files), {"answer", "checks", "evidence", "trace"})
                self.assertEqual(files["answer"]["question"], question)
                self.assertEqual(files["answer"]["answer"], result["answer"])
                self.assertNotIn("C0", json.dumps(files["answer"]))
                self.assertEqual(files["evidence"]["sources"]["C0"]["record"]["count"], 1)
                self.assertEqual(
                    files["checks"]["generation"]["status"], "generated_and_support_checked"
                )
                self.assertEqual(files["trace"]["generation_attempts"], [{"attempt": 1}])
                self.assertTrue(all(p.stat().st_mode & 0o077 == 0 for p in turn.iterdir()))

    def test_dialogue_response_omits_execution_details(self):
        from unittest.mock import patch
        from workbench.api.qa import answer_question
        from workbench.schemas.qa import QARequest, QAResponse

        original = QAResponse(
            case_id="demo",
            question="Why?",
            answer_type="summary",
            answerability="answerable",
            answer="One finding. [C0]",
            citations=[{"evidence_id": "C0"}],
            query_results=[{"source": "C0"}],
            requests=[{"subject_ref": "E1"}],
            region_grounding=[{"region_id": "region", "x": 3}],
            planner={"trace": "K0"},
        )
        with patch("workbench.api.qa.BoundedQAService.answer", return_value=original):
            response = answer_question("demo", QARequest(question="Why?"), None)
            public = response.model_dump(exclude_unset=True)
            self.assertEqual(public["answer"], "One finding.")
            self.assertEqual(public["region_grounding"][0]["x"], 3)
            for key in ("citations", "query_results", "requests", "planner"):
                self.assertNotIn(key, public)
            details = answer_question(
                "demo", QARequest(question="Why?", return_citations=True), None
            )
            self.assertEqual(details.citations[0].evidence_id, "C0")
            self.assertEqual(details.answer, public["answer"])


class TissueEvidence(unittest.TestCase):
    def setUp(self):
        import tempfile
        import numpy as np
        import pandas as pd

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.field = root / "pathways.npz"
        self.geometry = root / "regions.parquet"
        self.report = {
            "sample_id": "slide",
            "spatial_evidence": {
                "kind": "canonical_pathway_patch_scores",
                "field_path": str(self.field),
                "geometry_path": str(self.geometry),
            },
        }
        np.savez(
            self.field,
            patch_index=[23, 7, 1],
            sample_ids=["slide"] * 3,
            x=[1.0, 0.0, 0.0],
            y=[0.0, 1.0, 0.0],
            term_ids=["A"],
            term_scores=[[0.3], [0.2], [0.5]],
        )
        self.rows = pd.DataFrame(
            {
                "case_id": ["slide"] * 4,
                "patch_index": [1, 1, 7, 23],
                "grid_row": [0, 0, 0, 1],
                "grid_col": [0, 0, 1, 0],
                "role": ["tumor", "tumor", "immune", "stroma"],
                "term_id": ["A", "B", "A", "B"],
            }
        )
        self.rows.to_parquet(self.geometry, index=False)

    def test_counts_use_unique_retained_patches(self):
        from vqa.evidence.research_context_tools import tissue_summary

        result = tissue_summary(self.report)
        self.assertEqual(result["source_path"], str(self.geometry))
        self.assertEqual(result["retained_patch_count"], 3)
        roles = {row["role"]: row["retained_patch_fraction"] for row in result["tissue_roles"]}
        self.assertEqual(roles, dict(tumor=1 / 3, til_rich=1 / 3, stroma=1 / 3))
        contacts = {(v["center"], v["neighbor"]): v["touching"] for v in result["contacts"]}
        self.assertEqual(contacts["lymphocyte-rich tissue", "tumor"], 1)
        self.assertEqual(contacts["lymphocyte-rich tissue", "stroma"], 0)

    def test_inconsistent_case_geometry_is_not_used(self):
        from vqa.evidence.research_context_tools import tissue_summary

        for column, index, wrong in (
            ("role", 1, "stroma"),
            ("case_id", 3, "other"),
            ("grid_row", 3, 7),
            ("grid_col", 2, 0),
            ("patch_index", 2, 23),
            ("patch_index", 2, 111),
            ("role", 2, None),
        ):
            with self.subTest(column=column, value=wrong):
                rows = self.rows.copy()
                rows.loc[index, column] = wrong
                rows.to_parquet(self.geometry, index=False)
                with self.assertRaises(ValueError):
                    tissue_summary(self.report)
        self.rows.iloc[:-1].to_parquet(self.geometry, index=False)
        with self.assertRaises(ValueError):
            tissue_summary(self.report)
        self.rows.to_parquet(self.geometry, index=False)
        with self.assertRaises(ValueError):
            tissue_summary(dict(self.report, sample_id="other"))

    def test_local_neighbors_use_patch_identity_and_grid_not_pixels(self):
        from vqa.spatial.tissue_narrative import local_pathway_rank, site_facts

        value = dict(
            term="A",
            role="immune",
            patch_index=7,
            score=0.2,
            source=str(self.field),
            source_x=3200,
            source_y=800,
            coordinate_unit="level0_pixels",
        )
        entry = dict(record=dict(source_kind="region_grounding", value=value))
        ledger = {"C1": entry}
        facts = site_facts({"sample_id": "slide"}, ledger, [], self.report["spatial_evidence"])
        self.assertEqual(facts["C1"]["predicted_role"], "lymphocyte-rich tissue")
        contacts = [v for v in facts.values() if v["kind"] == "shared patch-grid edge"]
        self.assertEqual([c["neighboring_patch"] for c in contacts], [1])
        self.assertEqual(local_pathway_rank(entry, "slide")["local_rank"], 3)
        self.assertIsNone(local_pathway_rank(entry, "other"))

    def test_single_file_tissue_field(self):
        import numpy as np
        from vqa.evidence.research_context_tools import tissue_summary

        np.savez(
            self.field,
            sample_id="slide",
            patch_index=[0, 1, 2],
            rows=[0, 1, 1],
            cols=[0, 0, 1],
            role_index=[0, 1, -1],
            role_names=["tumor", "stroma"],
        )
        result = tissue_summary(
            {"sample_id": "slide", "spatial_evidence": {"field_path": str(self.field)}}
        )
        self.assertEqual(result["retained_patch_count"], 3)
        self.assertEqual(
            {r["role"]: r["patch_count"] for r in result["tissue_roles"]},
            dict(tumor=1, stroma=1, unassigned=1),
        )


class DialogueCoverage(unittest.TestCase):
    def test_failed_query_overrides_positive_text_review(self):
        from vqa.evidence.compound_evidence import reconcile_execution_coverage
        from workbench.services.answer_presentation import public_answer

        row = dict(
            contract={"operation": "tissue"},
            coverage={"status": "execution_failed", "error": "KeyError('role_index')"},
        )
        result = dict(
            answer="A finding.",
            answerability="answer_generated_pending_quality_review",
            query_results=[row],
            final_question_coverage={"complete": True},
            answer_generation={
                "status": "generated_source_bound_pending_review",
                "paragraphs": [{"text": "A finding."}],
            },
        )
        for _ in range(2):
            reconcile_execution_coverage("What is the tissue composition?", result)
        self.assertFalse(result["final_question_coverage"]["complete"])
        self.assertEqual(result["answerability"], "partially_answerable")
        text = public_answer("", result)
        self.assertEqual(
            text, "A finding.\n\nTissue composition could not be retrieved for this slide."
        )
        self.assertEqual(result["answer"], text)
        self.assertNotIn("role_index", text)

    def test_key_groups_and_named_terms(self):
        from unittest.mock import patch
        from vqa.answers.source_display import answer_prose
        from vqa.evidence.term_names import display_term_names

        text = "A finding. [META0, C5, OT14]\nTwo sites. [EDGEC7_15, LOCALRANKC7, RANK0, COHORT1]\n[SLIDEROLES, THEMEPROFILE]"
        self.assertEqual(answer_prose(text), "A finding.\nTwo sites.")
        with patch(
            "vqa.evidence.term_names.term_names", return_value={"GO:1234567": "test pathway"}
        ):
            text = "Test pathway (GO:1234567). Also GO:1234567 and (GO:9876543)."
            self.assertEqual(
                display_term_names(text), "Test pathway. Also test pathway and (GO:9876543)."
            )

    def test_tissue_fallback_uses_counts_and_human_readable_labels(self):
        from workbench.services.answer_presentation import public_answer

        value = dict(
            retained_patch_count=9,
            tissue_roles=[dict(role="tumor", patch_count=5), dict(role="til_rich", patch_count=4)],
            source_path="private.parquet",
        )
        result = dict(
            claims=[dict(source="case_tissue_summary", value=value)],
            answer_generation=dict(status="generation_failed"),
        )
        self.assertEqual(
            public_answer("What is the tissue composition?", result),
            "The model classified 9 retained patches as 5 tumor, 4 lymphocyte-rich tissue.",
        )

    def test_coverage_requires_the_retrieved_tissue_counts_or_fractions(self):
        from vqa.evidence_checks import tissue_coverage

        data = {
            "retained_patch_count": 40,
            "tissue_roles": [
                {"role": "tumor", "patch_count": 20},
                {"role": "til_rich", "patch_count": 11},
                {"role": "stroma", "patch_count": 9},
            ],
        }
        ledger = {
            "C4": {
                "scope": "retrieved_case_evidence",
                "record": {"source_kind": "case_tissue_summary", "value": data},
            }
        }

        def covers(text, key="C4"):
            paragraphs = [dict(text=text, evidence_ids=[key])]
            return tissue_coverage("What is the tissue composition?", paragraphs, ledger, "C4")[
                "covered"
            ]

        self.assertFalse(covers("The slide is from a breast cancer case.", "META0"))
        self.assertFalse(covers("The model found tumor, stroma and lymphocyte-rich tissue."))
        self.assertFalse(
            covers("9 tumor patches, 11 lymphocyte-rich patches and 20 stromal patches.")
        )
        self.assertTrue(
            covers("Of 40 retained patches, 20 were tumor, 11 lymphocyte-rich and 9 stromal.")
        )
        self.assertTrue(
            covers(
                "Tumor accounted for 50%, lymphocyte-rich tissue for 27.5% and stroma for 22.5%."
            )
        )

    def test_human_readable_spatial_labels_preserve_scientific_names(self):
        from vqa.answers.source_display import answer_prose

        answer = answer_prose(
            "SEC534::C1::PCEP02__stroma__positive__H1__finite_count: 4.0000. "
            "The C2 directional summary and C3 family use til_rich patches. "
            "Complement C3, C2, plexin-B1 and HALLMARK_E2F_TARGETS were reported. [C1, K1]"
        )
        self.assertIn(
            "PCEP02, single-role, stroma, positive contribution, H1, finite interval count: 4.0000.",
            answer,
        )
        self.assertIn("The directional summary and cross-role family use TIL-rich patches.", answer)
        self.assertIn(
            "Complement C3, C2, plexin-B1 and HALLMARK_E2F_TARGETS were reported.", answer
        )
        self.assertEqual(answer_prose(answer), answer)

    def test_tissue_count_with_expanded_name(self):
        from vqa.evidence_checks import tissue_coverage

        data = {
            "retained_patch_count": 10,
            "tissue_roles": [
                {"role": "tumor", "patch_count": 6},
                {"role": "til_rich", "patch_count": 4},
            ],
        }
        ledger = {
            "C1": {
                "scope": "retrieved_case_evidence",
                "record": {"source_kind": "case_tissue_summary", "value": data},
            }
        }
        text = "Tumor (6 patches) and til_rich (lymphocyte-rich tissue, 4 patches)."
        outcome = tissue_coverage(
            "Tissue composition?", [dict(text=text, evidence_ids=["C1"])], ledger, "C1"
        )
        self.assertEqual(outcome, {"covered": True})
