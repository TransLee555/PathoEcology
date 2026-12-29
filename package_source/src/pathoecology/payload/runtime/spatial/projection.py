from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch

ROLE_NAMES = ("tumor", "til_rich", "stroma")


def softmax_term_attention(scores: np.ndarray, sharpness: np.ndarray) -> np.ndarray:
    logits = scores.T.astype(np.float64, copy=False) * sharpness[:, None]
    logits -= np.nanmax(logits, axis=1, keepdims=True)
    att = np.exp(logits)
    att /= np.maximum(att.sum(axis=1, keepdims=True), 1e-300)
    return att


def make_affine_model(model_path: Path, n_components: int) -> dict[str, Any]:
    model = joblib.load(model_path)
    pca = model["pca"]
    prep = model["prep"]
    components = np.asarray(pca.components_[:n_components], dtype=np.float64)
    scale = np.asarray(prep["scale"], dtype=np.float64)
    mean = np.asarray(prep["mean"], dtype=np.float64)
    pca_mean = np.asarray(pca.mean_, dtype=np.float64)
    beta_flat = components / scale[None, :]
    beta = beta_flat.reshape(n_components, len(model["term_ids"]), 3)
    intercept = -(beta_flat * mean[None, :]).sum(axis=1) - (components * pca_mean[None, :]).sum(
        axis=1
    )
    return {
        "schema": "D8_PCEP_from_attention_weighted_B_affine_v1",
        "beta": beta.astype(np.float64),
        "intercept": intercept.astype(np.float64),
        "term_ids": np.asarray(model["term_ids"]).astype(str),
        "role_names": np.asarray(model["role_names"]).astype(str),
        "n_components": int(n_components),
        "pcep_names": np.asarray([f"PCEP{i:02d}" for i in range(1, n_components + 1)]),
        "source_model": str(model_path),
        "definition": model.get("definition", ""),
    }


def project(scores, roles, affine, sharp, scale):
    scores = np.asarray(scores, np.float64)
    att = softmax_term_attention(scores, np.asarray(sharp, np.float64))
    w = att * scores.T * np.asarray(scale, np.float64)[:, None]
    B = np.zeros((len(affine["term_ids"]), 3))
    raw = np.zeros((len(scores), 8))
    for role in range(3):
        ids = np.flatnonzero(roles == role)
        if len(ids):
            B[:, role] = w[:, ids].sum(axis=1)
            raw[ids] = w[:, ids].T @ affine["beta"][:, :, role].T
    score = affine["intercept"] + B.reshape(-1) @ affine["beta"].reshape(8, -1).T
    return (B, raw, score)


def load_pool_parameters(checkpoint: Path) -> dict[str, np.ndarray]:
    ck = torch.load(checkpoint, map_location="cpu")
    sd = ck.get("model_state") or ck.get("model_state_dict") or ck.get("state_dict") or ck
    log_sharp = sd["bulk_term_pool.log_sharpness"].detach().cpu().float()
    log_scale = sd["bulk_term_pool.log_scale"].detach().cpu().float()
    bias = sd["bulk_term_pool.bias"].detach().cpu().float()
    return {
        "sharpness": torch.nn.functional.softplus(log_sharp)
        .clamp(0.001, 20.0)
        .numpy()
        .astype(np.float32),
        "scale": torch.exp(log_scale).clamp(0.05, 20.0).numpy().astype(np.float32),
        "bias": bias.numpy().astype(np.float32),
    }


def compute_attention_B(
    term_scores: np.ndarray, morph: np.ndarray, pool: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    scores = np.nan_to_num(term_scores.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    sharp = pool["sharpness"].astype(np.float64)
    scale = pool["scale"].astype(np.float64)
    bias = pool["bias"].astype(np.float64)
    logits = scores.T * sharp[:, None]
    logits -= np.max(logits, axis=1, keepdims=True)
    att = np.exp(logits)
    att /= np.maximum(att.sum(axis=1, keepdims=True), 1e-300)
    pooled = (att * scores.T).sum(axis=1)
    g = scale * pooled + bias
    B = np.zeros((scores.shape[1], len(ROLE_NAMES)), dtype=np.float64)
    A_mass = np.zeros_like(B)
    known = morph.sum(axis=1) > 0
    for r in range(len(ROLE_NAMES)):
        m = morph[:, r].astype(bool)
        if m.any():
            A_mass[:, r] = att[:, m].sum(axis=1)
            B[:, r] = scale * (att[:, m] * scores[m].T).sum(axis=1)
    B_res = (
        scale * (att[:, ~known] * scores[~known].T).sum(axis=1)
        if (~known).any()
        else np.zeros(scores.shape[1])
    )
    A_res = att[:, ~known].sum(axis=1) if (~known).any() else np.zeros(scores.shape[1])
    return {
        "B": B.astype(np.float32),
        "A_mass": A_mass.astype(np.float32),
        "B_residual": B_res.astype(np.float32),
        "A_residual": A_res.astype(np.float32),
        "G": g.astype(np.float32),
        "reconstruction_max_abs_error": np.asarray(
            np.max(np.abs(B.sum(axis=1) + B_res + bias - g)), dtype=np.float32
        ),
        "attention_mass_max_abs_error": np.asarray(
            np.max(np.abs(att.sum(axis=1) - 1.0)), dtype=np.float32
        ),
        "assigned_patch_fraction": np.asarray(
            float(known.mean()) if len(known) else 0.0, dtype=np.float32
        ),
    }
