"""Check the source layout without downloading the models or initializing CUDA."""
import hashlib
import json
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
PAYLOAD = ROOT / 'package_source/src/pathoecology/payload'


class DistributionTests(unittest.TestCase):
    def test_source_manifest(self):
        manifest = json.loads((PAYLOAD / 'RUNTIME_MANIFEST.json').read_text())
        for key, expected in manifest['code_sha256'].items():
            if key.endswith('/pscan.so'):
                continue  # The wheel builder verifies the separately supplied native kernel.
            with self.subTest(source=key):
                path = PAYLOAD / key
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
        for path in (PAYLOAD / 'runtime').rglob('*.py'):
            self.assertIn(path.relative_to(PAYLOAD).as_posix(), manifest['code_sha256'])

    def test_source_links(self):
        for doc in (PAYLOAD / 'runtime/README.md', ROOT / 'package_source/SOURCE_BUILD.md'):
            for link in re.findall(r'\]\(([^)]+)\)', doc.read_text()):
                if not link.startswith('https://'):
                    self.assertTrue((doc.parent / link).exists(), link)
