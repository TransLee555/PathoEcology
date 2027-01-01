"""Verify the pathway order in an exported NPZ file."""

import argparse
import hashlib
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz", type=Path)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path.home()
        / ".local/share/pathoecology-1.1/applications/1.1.6/assets/models/best_joint.pt",
    )
    args = parser.parse_args()
    import torch

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    expected = list(ck["term_ids"])
    with np.load(args.npz, allow_pickle=False) as f:
        actual = f["term_ids"].astype(str).tolist()
        for name in ("term_scores", "st_term_scores", "bulk_support", "st_support"):
            if name in f and f[name].shape[-1] != len(actual):
                raise SystemExit("Incompatible last dimension for " + name)
    if len(set(expected)) != len(expected) or actual != expected:
        diff = [(i + 1, a, b) for i, (a, b) in enumerate(zip(expected, actual)) if a != b]
        print(
            "expected length, observed length, mismatches in common range",
            len(expected),
            len(actual),
            len(diff),
        )
        for i, a, b in diff[:5]:
            print("column", i, "expected", a, "found", b)
        raise SystemExit("FAIL. Do not use scores by pathway name until the run is traced.")
    print("PASS", len(expected), "ordered pathway IDs. This checks identifiers only.")
    print("sha256", hashlib.sha256(("\n".join(expected) + "\n").encode()).hexdigest())


if __name__ == "__main__":
    main()
