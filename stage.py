"""Prepare institution-owned media on a matching Linux workstation. No case files."""
from pathlib import Path
import hashlib
import subprocess
import sys
import tempfile

from pathoecology.installation import PACKAGE
from pathoecology.model_setup import provision

media = Path(sys.argv[1]).resolve()
media.mkdir(parents=True, exist_ok=True)
if any(media.iterdir()):
    raise SystemExit("Choose a new, empty media directory.")
pip = [sys.executable, "-m", "pip", "wheel"]
uv = str(Path(sys.executable).parent / "uv")
wheel = next(Path(__file__).parent.glob("pathoecology-1.1.1-*.whl"))
subprocess.run(pip + ["-w", str(media/"launcher"), str(wheel)], check=True)
(media/"launcher"/wheel.name).unlink()
for name in ("analysis", "tiling"):
    dest = str(media/name)
    req = str(PACKAGE/"requirements"/(name+".txt"))
    extras = ["progressbar2==4.5.0","python-utils==3.9.1"] if name=="analysis" else []
    subprocess.run(pip + ["-w", dest, "--no-deps", "-r", req, *extras], check=True)
    check = [uv, "pip", "install", "--dry-run", "--offline", "--no-index",
             "--find-links", dest, "-r", req]
    if name=="tiling":
        check += ["--overrides",str(PACKAGE/"requirements/tiling-overrides.txt")]
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([uv,"venv","--python",sys.executable,tmp+"/test"],check=True)
        subprocess.run(check+["--python",tmp+"/test/bin/python"],check=True)
provision(media/"models",PACKAGE/"model_catalog.json")
with (media/"MEDIA.sha256.tmp").open("w") as checks:
    for folder in ("analysis","tiling","launcher","models"):
        for path in sorted((media/folder).rglob("*")):
            if not path.is_file():
                continue
            digest = hashlib.sha256()
            with path.open("rb") as source:
                for block in iter(lambda:source.read(8*1024*1024),b""):
                    digest.update(block)
            print(digest.hexdigest(), " "+str(path.relative_to(media)), file=checks)
(media/"MEDIA.sha256.tmp").replace(media/"MEDIA.sha256")
print("Media ready. Transport only within your authorized installation scope.")
