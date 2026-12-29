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
