"""Predict pathway activity at slide and patch level."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from predictor.inference import build_model

DIMS = (1536,)
NAMES = ("gigapath",)


def align(paths):
    parts = []
    if len(paths) != 1 or len({Path(p).stem for p in paths}) != 1:
        raise ValueError("Expected one GigaPath input")
    for path, name, d in zip(paths, NAMES, DIMS):
        with np.load(path, allow_pickle=False) as f:
            x = f["embeddings"].astype("f")
            coords = np.column_stack((f["rows"], f["cols"]))
            if (
                x.shape != (len(coords), d)
                or not len(x)
                or not np.isfinite(x).all()
                or not np.isfinite(coords).all()
            ):
                raise ValueError("Invalid features for " + name)
            lut = {tuple(v): i for i, v in enumerate(coords)}
            if len(lut) != len(coords):
                raise ValueError("Duplicate patch coordinates for " + name)
            if not parts:
                xy = coords
                bg = f["background_ratio"].reshape(-1)
                if len(bg) != len(x) or not np.isfinite(bg).all():
                    raise ValueError("Invalid background ratios")
            elif not np.array_equal(xy, coords):
                if len(xy) != len(x) or any(tuple(v) not in lut for v in xy):
                    raise ValueError("Different patch grids for " + name)
                x = x[[lut[tuple(v)] for v in xy]]
            parts.append(x)
    return np.concatenate(parts, axis=1), xy, bg


def load_model(path, terms, projection, device):
    c = torch.load(path, weights_only=True, map_location="cpu")
    if (
        c.get("version") != "pathoecology-joint-1"
        or c.get("feature_widths") != DIMS
        or c.get("epoch") != 78
        or c.get("encoder_order") != NAMES
        or c["term_ids"] != list(terms)
    ):
        raise ValueError("Incompatible predictor or pathway ordering")
    # Deterministic accumulation when multiple patches share one spatial lattice cell.
    import os

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    net = build_model(SimpleNamespace(**c["args"]), projection, terms, len(c["cancer_type_vocab"]))
    if not torch.equal(net.axis_projection_matrix, c["model_state"]["axis_projection_matrix"]):
        raise ValueError("Axis projection mismatch")
    net.load_state_dict(c["model_state"], strict=True)
    net.organs = c["cancer_type_vocab"]
    net.bulk_support = c["bulk_stats"][2]
    net.st_support = c["st_stats"][2]
    net.feature_stats = c["feature_stats"]
    return net.to(device).eval()


def geometry(xy):
    from pygam import LinearGAM, te
    from scipy.spatial import cKDTree

    class Fit(LinearGAM):
        def _estimate_model_statistics(self, y, modelmat, *args, **kw):
            self.map = kw["B"]
            self.design = modelmat.toarray()
            return super()._estimate_model_statistics(y, modelmat, *args, **kw)

    xy = np.asarray(xy, dtype=float)
    if len(xy) < 8 or not (np.ptp(xy, axis=0) > 0).all():
        raise ValueError("Spatial readout requires at least eight patches on a 2D grid")
    ind = cKDTree(xy).query(xy, k=7)[1]
    ix = np.stack([j[j != i][:6] for i, j in enumerate(ind)])
    g = Fit(te(0, 1)).fit(xy, np.random.default_rng(7).normal(size=len(xy)))
    return dict(xy=xy.astype("f"), idx=ix, design=g.design.astype("f"), project=g.map.astype("f"))


def inputs(features, xy):
    raw = torch.as_tensor(features, dtype=torch.float32, device="cpu")
    xy = torch.as_tensor(xy, dtype=torch.float32, device="cpu")
    if raw.ndim != 2 or raw.shape[1] != sum(DIMS) or not len(raw) or xy.shape != (len(raw), 2):
        raise ValueError("Expected a 1536-channel bank and paired [row,col] pixel positions")
    if not torch.isfinite(raw).all() or not torch.isfinite(xy).all():
        raise ValueError("Nonfinite features or coordinates")
    return raw, xy


@torch.no_grad()
def spatial(net, features, grid, organ):
    raw, xy = inputs(features, grid["xy"])
    device = net.axis_projection_matrix.device
    blocks = []
    for part in raw.split(DIMS, dim=1):
        h = part.contiguous()
        blocks.append((h - h.mean(0)) / h.std(0, correction=0).clamp_min(1e-8))
    ix = torch.as_tensor(grid["idx"], device=device, dtype=torch.long)
    if ix.shape != (len(raw), 6) or ix.min() < 0 or ix.max() >= len(raw):
        raise ValueError("Invalid neighbors")
    design, project = [
        torch.as_tensor(grid[k], device=device, dtype=torch.float32) for k in ["design", "project"]
    ]
    logits = net.forward_st_sample(
        torch.cat(blocks, 1).to(device), xy.to(device), cancer_type_id=net.organs[organ]
    ).term_logits
    y = logits.index_select(0, ix.flatten()).view(len(raw), 6, -1).mean(1)
    return y - design @ (project @ y), net.st_support.to(device)


@torch.no_grad()
def bulk(net, features, xy, organ):
    raw, xy = inputs(features, xy)
    device = net.axis_projection_matrix.device
    mu, sd = net.feature_stats
    x = (raw.to(device) - mu.to(device)) / sd.to(device)
    return net.forward_bulk_sample(
        x, coords=xy.to(device), cancer_type_id=net.organs[organ]
    ), net.bulk_support.to(device)
