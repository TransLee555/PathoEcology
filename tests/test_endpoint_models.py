"""Regression checks for the published panel. No patient files required."""
import statistics
import sys
import unittest
from pathlib import Path

RUNTIME = Path(__file__).resolve().parents[1] / "package_source/src/pathoecology/payload/runtime"
sys.path.insert(0, str(RUNTIME))
from clinical import endpoint_models as models


class EndpointModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = models.catalog()
        cls.records = data["endpoints"]
        cls.example = dict.fromkeys(data["features"], 0.1)

    def test_folds_and_rankings(self):
        self.assertEqual(len(self.records), 26)
        self.assertEqual(sum(item["n"] for item in self.records.values()), 15311)
        for key in self.records:
            with self.subTest(endpoint=key):
                item = models.profile(key, detailed=True)
                self.assertEqual([row["fold"] for row in item["folds"]], [1, 2, 3, 4, 5])
                scores = [row["metric"] for row in item["folds"]]
                self.assertAlmostEqual(statistics.mean(scores), item["mean"])
                self.assertAlmostEqual(statistics.stdev(scores), item["sd"])
                self.assertEqual(sum(row["n"] for row in item["folds"]), item["n"])
                self.assertEqual({row["id"] for row in item["ranking"]}, set(self.example))
                self.assertAlmostEqual(item["ranking"][0]["magnitude"], 1.0)

    def test_reference_means(self):
        item = models.profile("pCR")
        fold = max(item["folds"], key=lambda row: row["metric"])
        self.assertEqual([group["count"] for group in fold["groups"]], [20, 25])
        self.assertEqual([round(group["mean"], 3) for group in fold["groups"]], [0.376, 0.696])

    def test_synthetic_input(self):
        for key, item in self.records.items():
            with self.subTest(endpoint=key):
                result = models.score(key, item["organ"], self.example)
                self.assertEqual(len(result["folds"]), 5)
                self.assertEqual(result["image_only"], bool(item["inputs"]))
                for row in result["folds"]:
                    if item["inputs"]:
                        self.assertIsNone(row["score"])
                    else:
                        self.assertTrue(0 <= row["score"] <= 1)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            models.score("pCR", "Liver", self.example)
        with self.assertRaises(ValueError):
            models.score("pCR", "Breast", {})
        with self.assertRaises(ValueError):
            models.score("RFS", "Liver", self.example, {"grade": 7})
