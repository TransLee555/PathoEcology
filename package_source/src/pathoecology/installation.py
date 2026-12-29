"""Manage the workstation environment, models and runtime files."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlparse

import httpx
from filelock import FileLock
from platformdirs import user_data_path
from tqdm import tqdm

from . import __version__

PACKAGE = Path(__file__).resolve().parent


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(data)
    return result.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


@dataclass
class Installation:
    home: Path

    @classmethod
    def at(cls, value=None):
        supplied = value or os.environ.get("PATHOECOLOGY_HOME")
        home = (
            Path(supplied).expanduser()
            if supplied
            else user_data_path("pathoecology", appauthor=False)
        )
        return cls(home.resolve())

    @property
    def root(self):
        return self.home / "applications" / __version__

    @property
    def resources(self):
        return self.root / "resource_receipt.json"

    def prepare_code(self):
        self.home.mkdir(parents=True, exist_ok=True)
        with FileLock(str(self.home / "installation.lock")):
            self.root.mkdir(parents=True, exist_ok=True)
            for source in (PACKAGE / "payload").rglob("*"):
                if source.is_file():
                    dest = self.root / source.relative_to(PACKAGE / "payload")
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if not dest.exists() or digest(dest) != digest(source):
                        shutil.copy2(source, dest)

    def discover_resource_archive(self):
        catalog = json.loads((PACKAGE / "resource_catalog.json").read_text())
        configured = os.environ.get("PATHOECOLOGY_RESOURCE_ARCHIVE")
        if configured:
            return configured
        try:
            direct = metadata.distribution("pathoecology").read_text("direct_url.json")
            url = json.loads(direct or "{}").get("url", "")
            parsed = urlparse(url)
            if parsed.scheme == "file":
                parent = Path(unquote(parsed.path)).parent
                for name in catalog["archive_names"]:
                    candidate = parent / name
                    if candidate.is_file():
                        return str(candidate)
        except (metadata.PackageNotFoundError, ValueError):
            pass
        return next(iter(catalog.get("urls", [])), None)

    def install_resources(self, source):
        self.home.mkdir(parents=True, exist_ok=True)
        with FileLock(str(self.home / "installation.lock")):
            parsed = urlparse(str(source))
            if parsed.scheme in {"http", "https"}:
                if parsed.scheme != "https":
                    raise ValueError("Remote resources must use HTTPS.")
                downloads = self.home / "downloads"
                downloads.mkdir(exist_ok=True)
                archive = downloads / Path(parsed.path).name
                if not archive.name:
                    raise ValueError("Resource URL has no archive filename.")
                partial = archive.with_suffix(archive.suffix + ".partial")
                with httpx.stream(
                    "GET", str(source), follow_redirects=True, timeout=120
                ) as response:
                    response.raise_for_status()
                    with (
                        partial.open("wb") as handle,
                        tqdm(
                            total=int(response.headers.get("content-length", 0)) or None,
                            unit="B",
                            unit_scale=True,
                            desc="PathoEcology resources",
                        ) as progress,
                    ):
                        for chunk in response.iter_bytes(8 * 1024 * 1024):
                            handle.write(chunk)
                            progress.update(len(chunk))
                partial.replace(archive)
            elif parsed.scheme == "file":
                archive = Path(unquote(parsed.path))
            elif parsed.scheme:
                raise ValueError("Unsupported resource location.")
            else:
                archive = Path(source).expanduser()
            if not archive.is_file():
                raise FileNotFoundError(archive)
            staging = Path(tempfile.mkdtemp(prefix=".resources-", dir=self.home))
            try:
                with tarfile.open(archive, "r:*") as bundle:
                    manifest_member = bundle.getmember("resource_manifest.json")
                    if not manifest_member.isfile():
                        raise ValueError("Invalid resource manifest.")
                    manifest_data = bundle.extractfile(manifest_member).read()
                    catalog = json.loads((PACKAGE / "resource_catalog.json").read_text())
                    if hashlib.sha256(manifest_data).hexdigest() != catalog["manifest_sha256"]:
                        raise ValueError(
                            "This resource bundle does not match the installed application release."
                        )
                    manifest = json.loads(manifest_data)
                    if manifest.get("application_version") != __version__:
                        raise ValueError("Resource/application version mismatch.")
                    expected = {row["path"]: row for row in manifest["files"]}
                    extracted = set()
                    for member in tqdm(
                        bundle,
                        total=len(expected) + 1,
                        desc="Installing PathoEcology resources",
                        unit="files",
                    ):
                        if member.name == "resource_manifest.json":
                            continue
                        path = PurePosixPath(member.name)
                        if path.is_absolute() or ".." in path.parts or not path.parts:
                            raise ValueError("Unsafe resource path.")
                        if not member.isfile() or member.name not in expected:
                            raise ValueError("Unexpected resource member: " + member.name)
                        if member.name in extracted:
                            raise ValueError("Duplicate archive member.")
                        extracted.add(member.name)
                        row = expected[member.name]
                        if member.size != row["size"]:
                            raise ValueError("Resource size mismatch.")
                        target = staging / member.name
                        target.parent.mkdir(parents=True, exist_ok=True)
                        hasher = hashlib.sha256()
                        with bundle.extractfile(member) as src, target.open("wb") as dst:
                            for data in iter(lambda: src.read(8 * 1024 * 1024), b""):
                                dst.write(data)
                                hasher.update(data)
                        if hasher.hexdigest() != row["sha256"]:
                            raise ValueError("Resource checksum mismatch: " + member.name)
                        target.chmod(0o755 if row.get("executable") else 0o644)
                    if extracted != set(expected):
                        raise ValueError("Incomplete resource archive.")
                self.root.mkdir(parents=True, exist_ok=True)
                if self.resources.is_file():
                    old = json.loads(self.resources.read_text())
                    for row in old.get("manifest", {}).get("files", []):
                        if row["path"] not in expected:
                            target = self.root / row["path"]
                            if target.is_file() and digest(target) == row["sha256"]:
                                target.unlink()
                for item in staging.rglob("*"):
                    if item.is_file():
                        target = self.root / item.relative_to(staging)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        item.replace(target)
                write_json(
                    self.resources,
                    {
                        "schema": 1,
                        "application_version": __version__,
                        "source_archive_sha256": digest(archive),
                        "manifest_sha256": hashlib.sha256(manifest_data).hexdigest(),
                        "manifest": manifest,
                    },
                )
                print(f"Installed and verified {len(expected):,} resource files.", flush=True)
            finally:
                shutil.rmtree(staging, ignore_errors=True)

    def ensure_resources(self):
        catalog = json.loads((PACKAGE / "resource_catalog.json").read_text())
        if (
            self.resources.is_file()
            and json.loads(self.resources.read_text()).get("manifest_sha256")
            == catalog["manifest_sha256"]
        ):
            return
        source = self.discover_resource_archive()
        if not source:
            raise RuntimeError(
                "The model resource archive has not been provisioned. Put the supplied archive next to the wheel, "
                f"or run: pathoecology resources install /path/to/PathoEcology-resources-{__version__}.tar"
            )
        self.install_resources(source)

    def runtime_python(self, name):
        return self.home / "environments" / __version__ / name / "bin/python"

    def prepare_runtimes(self):
        self.home.mkdir(parents=True, exist_ok=True)
        with FileLock(str(self.home / "environments.lock")):
            bundled_uv = Path(sys.executable).parent / "uv"
            uv = str(bundled_uv) if bundled_uv.is_file() else shutil.which("uv")
            if not uv:
                raise RuntimeError(
                    "The uv dependency is missing; reinstall the PathoEcology wheel with dependencies."
                )
            env = os.environ.copy()
            env.update(
                UV_PYTHON_INSTALL_DIR=str(self.home / "python"),
                UV_CACHE_DIR=str(self.home / "cache/uv"),
            )
            for name in ["analysis", "tiling"]:
                requirements = PACKAGE / "requirements" / f"{name}.txt"
                py = self.runtime_python(name)
                receipt = py.parent.parent / "pathoecology_environment.json"
                expected = digest(requirements)
                if (
                    receipt.is_file()
                    and py.is_file()
                    and json.loads(receipt.read_text()).get("requirements_sha256") == expected
                ):
                    continue
                print(f"Preparing PathoEcology {name} runtime...", flush=True)
                py.parent.parent.parent.mkdir(parents=True, exist_ok=True)
                if not py.is_file():
                    subprocess.run(
                        [uv, "venv", "--python", sys.executable, str(py.parent.parent)],
                        env=env,
                        check=True,
                    )
                command = [
                    uv,
                    "pip",
                    "install",
                    "--index-strategy",
                    "unsafe-best-match",
                    "--python",
                    str(py),
                    "-r",
                    str(requirements),
                ]
                if env.get("PATHOECOLOGY_MEDIA"):
                    command.extend(
                        [
                            "--offline",
                            "--no-index",
                            "--find-links",
                            str(Path(env["PATHOECOLOGY_MEDIA"]) / name),
                        ]
                    )
                overrides = PACKAGE / "requirements" / f"{name}-overrides.txt"
                if overrides.is_file():
                    command.extend(["--overrides", str(overrides)])
                subprocess.run(command, env=env, check=True)
                write_json(
                    receipt, {"application_version": __version__, "requirements_sha256": expected}
                )

    def configure(self, gpu="0", port=8808, host="127.0.0.1"):
        receipt = json.loads(self.resources.read_text())
        template = receipt["manifest"]["configuration"]

        def resolve(value):
            return str(self.root / value)

        cfg = json.loads(json.dumps(template))
        cfg["server"] = {"host": host, "port": port}
        cfg["storage"] = {"root": str(self.home / "data")}
        cfg["gpu"] = {"visible_devices": str(gpu)}
        cfg["qwen"].update(
            model_name=resolve(cfg["qwen"]["model_name"]),
            integrity_lock=str(self.home / "data/qwen.verified.json"),
        )
        cfg["assets"] = {key: resolve(value) for key, value in cfg["assets"].items()}
        cfg["pcep"]["model"] = resolve(cfg["pcep"]["model"])
        cfg["pcep"]["pool_checkpoint"] = resolve(cfg["pcep"]["pool_checkpoint"])
        slots = json.loads((self.root / "RESOURCE_SLOTS.json").read_text(encoding="utf-8"))
        paths = cfg["resource_paths"]
        for name, slot in slots.items():
            archive_key = slot.get("archive_key")
            if archive_key in paths:
                paths.setdefault(name, paths.pop(archive_key))
        cfg["resource_paths"] = {key: resolve(value) for key, value in paths.items()}
        cfg["resource_paths"].update(
            {
                f"python_{key}": str(self.runtime_python(value))
                for key, value in [
                    ("analysis", "analysis"),
                    ("cellvit", "tiling"),
                    ("gigapath", "analysis"),
                ]
            }
        )
        cfg["inference"] = {
            "worker_script": resolve("run_pipeline.py"),
            "resume_worker_script": resolve("runtime/pipeline/resume_case.py"),
        }
        cfg["inference"]["python"] = str(self.runtime_python("analysis"))
        path = self.home / "config.json"
        write_json(path, cfg)
        return path, cfg

    def environment(self):
        env = os.environ.copy()
        env["PYTHONPATH"] = str(self.root / "runtime")
        env["PATHOECO_APPLICATION_ROOT"] = str(self.root)
        env["PATHOECO_DATA_ROOT"] = str(self.home / "data")
        env["HF_HOME"] = str(self.root / "assets/huggingface")
        env["HF_HUB_CACHE"] = str(self.root / "assets/huggingface/hub")
        env.update(
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_DATASETS_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            PIP_NO_INDEX="1",
            UV_OFFLINE="1",
            DO_NOT_TRACK="1",
            WANDB_MODE="offline",
            NO_ALBUMENTATIONS_UPDATE="1",
            PATHOECO_ONLINE_CORS_ORIGINS="",
        )
        for key in (
            "http_proxy",
            "https_proxy",
            "all_proxy",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
        ):
            env.pop(key, None)
        env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        for key in [
            "HF_TOKEN",
            "HUGGING_FACE_HUB_TOKEN",
            "HUGGINGFACE_HUB_TOKEN",
            "CONCH_HF_TOKEN",
            "GIGAPATH_HF_TOKEN",
        ]:
            env.pop(key, None)
        env["TOKENIZERS_PARALLELISM"] = "false"
        env["MPLCONFIGDIR"] = str(self.home / "cache/matplotlib")
        return env

    def prepare_upstream_models(self):
        env = os.environ.copy()
        offline = "1" if env.get("PATHOECOLOGY_MEDIA") else "0"
        env.update(
            HF_HUB_OFFLINE=offline,
            TRANSFORMERS_OFFLINE=offline,
            HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
            HF_HUB_DISABLE_TELEMETRY="1",
        )
        subprocess.run(
            [
                str(self.runtime_python("analysis")),
                str(PACKAGE / "model_setup.py"),
                "--root",
                str(self.root),
                "--catalog",
                str(PACKAGE / "model_catalog.json"),
            ],
            env=env,
            check=True,
        )

    def verify_qwen(self, cfg):
        lock = Path(cfg["qwen"]["integrity_lock"])
        if lock.is_file():
            saved = json.loads(lock.read_text())
            if (
                saved.get("model") == cfg["qwen"]["model_name"]
                and all(
                    Path(cfg["qwen"]["model_name"], r["name"]).is_file()
                    and Path(cfg["qwen"]["model_name"], r["name"]).stat().st_size
                    == r["identity"]["st_size"]
                    and Path(cfg["qwen"]["model_name"], r["name"]).stat().st_ino
                    == r["identity"]["st_ino"]
                    and Path(cfg["qwen"]["model_name"], r["name"]).stat().st_mtime_ns
                    == r["identity"]["st_mtime_ns"]
                    for r in saved.get("files", [])
                )
                and saved.get("files")
            ):
                return
        lock.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                str(self.runtime_python("analysis")),
                str(self.root / "verify_qwen.py"),
                "--model",
                cfg["qwen"]["model_name"],
                "--output-lock",
                str(lock),
            ],
            env=self.environment(),
            check=True,
        )

    def release_status(self):
        import runpy

        try:
            lock = runpy.run_path(str(self.root / "run.py"))["verify_release"]()
            if lock["software_version"] != __version__:
                raise ValueError("RELEASE_APPLICATION_VERSION_MISMATCH")
            return {
                "status": "PASS",
                "version": lock["software_version"],
                "shared_qa_entry": lock["shared_qa_entry"],
                "execution_policy": lock["execution_policy"],
                "verified_code_files": len(lock["code_sha256"]),
                "verified_required_resources": len(lock["required_resources_sha256"]),
            }
        except (OSError, ValueError, KeyError) as exc:
            return {"status": "FAIL", "detail": str(exc)}

    def ready(self, gpu="0", port=8808, host="127.0.0.1"):
        self.prepare_code()
        self.ensure_resources()
        self.prepare_runtimes()
        self.prepare_upstream_models()
        path, cfg = self.configure(gpu, port, host)
        self.verify_qwen(cfg)
        return path, cfg

    def offline(self, gpu="0", port=8808):
        hint = "Ask the workstation administrator to complete setup.sh install."
        if (
            not self.resources.is_file()
            or not (self.root / "upstream_model_receipt.json").is_file()
        ):
            raise RuntimeError(hint)
        if digest(PACKAGE / "payload/RUNTIME_MANIFEST.json") != digest(
            self.root / "RUNTIME_MANIFEST.json"
        ):
            raise RuntimeError("Installed workbench does not match this launcher. " + hint)
        for name in ("tiling", "analysis"):
            py = self.runtime_python(name)
            receipt = py.parent.parent / "pathoecology_environment.json"
            if (
                not py.is_file()
                or not receipt.is_file()
                or json.loads(receipt.read_text()).get("requirements_sha256")
                != digest(PACKAGE / "requirements" / (name + ".txt"))
            ):
                raise RuntimeError(name + " environment incomplete. " + hint)
        for model in json.loads((PACKAGE / "model_catalog.json").read_text())["models"]:
            for entry in model["files"]:
                file = self.root / entry["path"]
                if not file.is_file() or file.stat().st_size != entry["size"]:
                    raise RuntimeError(
                        "Missing or incomplete model " + model["repo_id"] + ". " + hint
                    )
        path, cfg = self.configure(gpu, port, "127.0.0.1")
        self.verify_qwen(cfg)
        return path, cfg
