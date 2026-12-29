import hashlib
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAYLOAD = ROOT / "package_source/src/pathoecology/payload"


class DistributionTests(unittest.TestCase):
    def test_source_manifest(self):
        manifest = json.loads((PAYLOAD / "RUNTIME_MANIFEST.json").read_text())
        for key, expected in manifest["code_sha256"].items():
            if key.endswith("/pscan.so"):
                continue  # The wheel builder verifies the separately supplied native kernel.
            with self.subTest(source=key):
                path = PAYLOAD / key
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
        for path in (PAYLOAD / "runtime").rglob("*.py"):
            self.assertIn(path.relative_to(PAYLOAD).as_posix(), manifest["code_sha256"])

    def test_resource_catalog(self):
        catalog = json.loads((PAYLOAD.parent / "resource_catalog.json").read_text())
        data = (ROOT / "resource_manifest.json").read_bytes()
        manifest = json.loads(data)
        self.assertEqual(hashlib.sha256(data).hexdigest(), catalog["manifest_sha256"])
        self.assertEqual(manifest["application_version"], catalog["application_version"])
        for script in manifest["configuration"]["inference"].values():
            self.assertTrue((PAYLOAD / script).is_file(), script)

    def test_pipeline_help(self):
        for name in ("analyze_slide", "build_case", "resume_case"):
            path = PAYLOAD / "runtime" / "pipeline" / f"{name}.py"
            with self.subTest(script=name):
                result = subprocess.run(
                    [sys.executable, "-I", "-B", str(path), "--help"],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("--help", result.stdout)

    def test_source_links(self):
        for doc in (PAYLOAD / "runtime/README.md", ROOT / "package_source/SOURCE_BUILD.md"):
            for link in re.findall(r"\]\(([^)]+)\)", doc.read_text()):
                if not link.startswith("https://"):
                    self.assertTrue((doc.parent / link).exists(), link)

    def test_resource_names(self):
        import os
        from unittest.mock import patch

        with patch.object(sys, "path", [str(PAYLOAD / "runtime"), *sys.path]):
            from pipeline.resources import SLOTS, asset_path

        config = json.loads((ROOT / "resource_manifest.json").read_text())["configuration"]
        paths = config["resource_paths"]
        aliases = {
            slot["archive_key"]: name for name, slot in SLOTS.items() if "archive_key" in slot
        }
        names = {aliases.get(k, k): v for k, v in paths.items()}
        self.assertFalse(any(k.startswith("resource_") for k in names))
        self.assertTrue(
            {
                "pathway_checkpoint",
                "formal_core",
                "formal_core_checkpoint",
                "ot_targets",
                "dgidb_genes",
            }
            <= names.keys()
        )
        for environment in (paths, names):
            with patch.dict(os.environ, {"PATHOECO_RESOURCE_PATHS_JSON": json.dumps(environment)}):
                for name, value in names.items():
                    with self.subTest(name=name):
                        self.assertEqual(asset_path(name), value)

    def test_workbench_controls(self):
        web = PAYLOAD / "runtime/workbench/web"
        pages = {
            "index.html": ["app.js"],
            "static/clinical26.html": ["models.js", "associations.js"],
        }
        for page, scripts in pages.items():
            markup = (web / page).read_text(encoding="utf-8")
            ids = re.findall(r'\bid="([^"]+)"', markup)
            self.assertEqual(len(ids), len(set(ids)), page)
            for link in re.findall(r'(?:href|src)="/static/([^"?]+)', markup):
                self.assertTrue((web / "static" / link).is_file(), link)
            code = "\n".join(
                (web / "static" / name).read_text(encoding="utf-8") for name in scripts
            )
            dynamic = set(re.findall(r'\bid="([\w-]+)"', code))
            references = set(re.findall(r'(?:\$|\bel)\("([\w-]+)"\)', code))
            self.assertFalse(references - set(ids) - dynamic, page)
