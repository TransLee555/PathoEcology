"""Download the upstream model revisions listed in the model catalog."""

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def identity(path):
    st = Path(path).stat()
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "inode": st.st_ino}


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def provision(root, catalog_path):
    from huggingface_hub import get_token, hf_hub_download
    from huggingface_hub.constants import HF_HUB_CACHE

    root = Path(root)
    catalog = json.loads(Path(catalog_path).read_text())
    receipt_path = root / "upstream_model_receipt.json"
    saved = json.loads(receipt_path.read_text()) if receipt_path.is_file() else {}
    old = {row["path"]: row for row in saved.get("files", [])}
    catalog_sha = sha(catalog_path)

    def ready(row):
        target = root / row["path"]
        previous = old.get(row["path"])
        return bool(
            target.is_file()
            and previous
            and previous["sha256"] == row["sha256"]
            and previous["identity"] == identity(target)
        )

    all_rows = [row for model in catalog["models"] for row in model["files"]]
    if saved.get("catalog_sha256") == catalog_sha and all(ready(row) for row in all_rows):
        return
    cache = (
        os.environ.get("PATHOECOLOGY_HF_CACHE")
        or os.environ.get("HF_HUB_CACHE")
        or str(root.parents[1] / "cache/huggingface/hub")
    )
    lookup_caches = list(dict.fromkeys([cache, HF_HUB_CACHE]))
    cached = {}
    missing_gated = []
    for model in catalog["models"]:
        for row in model["files"]:
            key = (model["repo_id"], row["filename"])
            if ready(row):
                continue
            if (
                (root / row["path"]).is_file()
                and (root / row["path"]).stat().st_size == row["size"]
                and sha(root / row["path"]) == row["sha256"]
            ):
                continue
            if os.environ.get("PATHOECOLOGY_MEDIA"):
                local = Path(os.environ["PATHOECOLOGY_MEDIA"]) / "models" / row["path"]
                if not local.is_file():
                    raise RuntimeError("File absent from installation media: " + row["path"])
                cached[key] = local
                continue
            for existing_cache in lookup_caches:
                try:
                    cached[key] = hf_hub_download(
                        model["repo_id"],
                        row["filename"],
                        revision=model["revision"],
                        cache_dir=existing_cache,
                        local_files_only=True,
                        token=False,
                    )
                    break
                except Exception:
                    pass
            if key not in cached and model["gated"]:
                missing_gated.append(model)
    token = get_token() if missing_gated else None
    if missing_gated and not token:
        urls = sorted({model["access_url"] for model in missing_gated})
        raise RuntimeError(
            "Image encoder access is required. Accept the official conditions at "
            + ", ".join(urls)
            + (
                "; then run hf auth login with your own read token, or set HF_TOKEN, and retry. "
                "Qwen does not require an API token."
            )
        )
    results = []
    for model in catalog["models"]:
        print("Preparing upstream model: " + model["repo_id"], flush=True)
        for row in model["files"]:
            target = root / row["path"]
            key = (model["repo_id"], row["filename"])
            if not ready(row):
                if (
                    target.is_file()
                    and target.stat().st_size == row["size"]
                    and sha(target) == row["sha256"]
                ):
                    pass
                else:
                    source = cached.get(key)
                    if not source:
                        try:
                            source = hf_hub_download(
                                model["repo_id"],
                                row["filename"],
                                revision=model["revision"],
                                cache_dir=cache,
                                token=(token or get_token()) if model["gated"] else False,
                                local_files_only=False,
                            )
                        except Exception as exc:
                            raise RuntimeError(
                                "Could not obtain "
                                + model["repo_id"]
                                + "/"
                                + row["filename"]
                                + ". Review "
                                + model["access_url"]
                                + " and your own Hugging Face access. Provider error: "
                                + type(exc).__name__
                            ) from None
                    if Path(source).stat().st_size != row["size"] or sha(source) != row["sha256"]:
                        raise ValueError(
                            "Upstream model differs from the pinned release: "
                            + model["repo_id"]
                            + "/"
                            + row["filename"]
                        )
                    target.parent.mkdir(parents=True, exist_ok=True)
                    tmp = target.with_name(target.name + ".installing")
                    if tmp.exists():
                        tmp.unlink()
                    try:
                        if os.environ.get("PATHOECOLOGY_MEDIA"):
                            shutil.copyfile(source, tmp)
                        else:
                            os.link(Path(source).resolve(), tmp)
                    except OSError:
                        shutil.copyfile(source, tmp)
                    tmp.replace(target)
            results.append(
                {"path": row["path"], "sha256": row["sha256"], "identity": identity(target)}
            )
        if model.get("ref_path"):
            ref = root / model["ref_path"]
            ref.parent.mkdir(parents=True, exist_ok=True)
            ref.write_text(model["revision"])
    write(
        receipt_path,
        {
            "schema": 1,
            "catalog_sha256": catalog_sha,
            "files": results,
            "models": [
                {"repo_id": m["repo_id"], "revision": m["revision"], "gated": m["gated"]}
                for m in catalog["models"]
            ],
            "tokens_stored_in_application_receipt": False,
        },
    )
    print("Upstream models verified. Inference uses local files.", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--catalog", required=True)
    a = p.parse_args()
    try:
        provision(a.root, a.catalog)
    except (OSError, ValueError, RuntimeError) as exc:
        print("PathoEcology model setup: " + str(exc), file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
