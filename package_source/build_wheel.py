"""Build the Linux wheel with the checked native extension from the release."""

import argparse
import base64
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parent
src = root / "src"
version = "1.1.3"
dist = f"pathoecology-{version}.dist-info"
tag = "cp310-cp310-linux_x86_64"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("kernel", type=Path, help="pscan.so or a released PathoEcology wheel")
parser.add_argument("--out", type=Path, default=Path("dist"))
args = parser.parse_args()
lock = json.loads((src / "pathoecology/payload/RUNTIME_MANIFEST.json").read_text())
native = next(p for p in lock["code_sha256"] if p.endswith("/pscan.so"))
kernel = "pathoecology/payload/" + native
if args.kernel.suffix == ".whl":
    with zipfile.ZipFile(args.kernel) as original:
        binary = original.read(kernel)
else:
    binary = args.kernel.read_bytes()
if hashlib.sha256(binary).hexdigest() != lock["code_sha256"][native]:
    raise SystemExit("The native scan extension does not match the release.")
files = {
    str(f.relative_to(src)): f.read_bytes()
    for f in (src / "pathoecology").rglob("*")
    if f.is_file() and "__pycache__" not in f.parts and not f.name.startswith(".")
}
files[kernel] = binary
for path, digest in lock["code_sha256"].items():
    if hashlib.sha256(files["pathoecology/payload/" + path]).hexdigest() != digest:
        raise SystemExit(f"Source checksum mismatch in {path}")
files[dist + "/licenses/LICENSE.txt"] = (root / "LICENSE.txt").read_bytes()
files[dist + "/METADATA"] = f"""Metadata-Version: 2.4
Name: pathoecology
Version: {version}
Summary: Whole-slide pathway analysis, spatial topology and mechanistic question answering
License-Expression: LicenseRef-Proprietary
License-File: LICENSE.txt
Requires-Python: >=3.10,<3.11
Requires-Dist: uv<1,>=0.8
Requires-Dist: platformdirs<5,>=4
Requires-Dist: filelock<4,>=3.18
Requires-Dist: httpx<1,>=0.27
Requires-Dist: tqdm<5,>=4.66
Requires-Dist: huggingface-hub==1.33.0

PathoEcology local research workbench. See the installation guide in the release.
""".encode()
files[dist + "/entry_points.txt"] = b"[console_scripts]\npathoecology = pathoecology.cli:main\n"
files[dist + "/WHEEL"] = (
    f"Wheel-Version: 1.0\nGenerator: PathoEcology\nRoot-Is-Purelib: false\nTag: {tag}\n".encode()
)
record = io.StringIO()
writer = csv.writer(record)
for path, data in sorted(files.items()):
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
    writer.writerow([path, "sha256=" + digest, len(data)])
writer.writerow([dist + "/RECORD", "", ""])
files[dist + "/RECORD"] = record.getvalue().encode()
args.out.mkdir(exist_ok=True, parents=True)
target = args.out / f"pathoecology-{version}-{tag}.whl"
with zipfile.ZipFile(target, "w") as wheel:
    for path, data in sorted(files.items()):
        info = zipfile.ZipInfo(path)
        info.external_attr = 0o100644 << 16
        wheel.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
print(target)
