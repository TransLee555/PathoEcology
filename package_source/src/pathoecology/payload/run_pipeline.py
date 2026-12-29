"""Run slide analysis or resume a cached case."""

import argparse
import json
import os
import runpy
import subprocess
from pathlib import Path

BASE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    parser.add_argument("--wsi-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--cancer-type", required=True)
    parser.add_argument("--cancer-type-id", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.config:
        module = runpy.run_path(str(BASE / "run.py"))
        module["configure"](args.config)
    paths = json.loads(os.environ["PATHOECO_RESOURCE_PATHS_JSON"])
    cmd = [
        paths["python_analysis"],
        str(BASE / "runtime/pipeline/analyze_slide.py"),
        "--wsi-path",
        args.wsi_path,
        "--output-dir",
        args.output_dir,
        "--case-id",
        args.case_id,
        "--cancer-type",
        args.cancer_type,
        "--cancer-type-id",
        args.cancer_type_id,
        "--cellvit-python",
        paths["python_cellvit"],
        "--analysis-python",
        paths["python_analysis"],
        "--gigapath-python",
        paths["python_gigapath"],
        "--cellvit-main",
        paths["cellvit_script"],
        "--conch-root",
        paths["conch_root"],
        "--checkpoint",
        paths["formal_core_checkpoint"],
        "--gigapath-batch-size",
        "16",
        "--conch-batch-size",
        "64",
        "--num-workers",
        "4",
        "--conch-device",
        args.device,
        "--gigapath-device",
        args.device,
        "--mechanism-device",
        args.device,
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(BASE / "runtime")
    subprocess.run(cmd, env=env, check=True, cwd=BASE / "runtime")


if __name__ == "__main__":
    main()
