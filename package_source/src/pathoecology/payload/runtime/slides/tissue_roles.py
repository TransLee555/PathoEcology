from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def _import_conch_apis(conch_root: Optional[str] = None):
    if conch_root:
        conch_path = Path(conch_root).expanduser().resolve()
        if conch_path.exists():
            parent = conch_path.parent
            for candidate in (parent, conch_path):
                candidate_str = str(candidate)
                if candidate_str not in sys.path:
                    sys.path.insert(0, candidate_str)
    try:
        from CONCH_main.conch.open_clip_custom import (
            create_model_from_pretrained,
            get_tokenizer,
            tokenize,
        )

        return (create_model_from_pretrained, tokenize, get_tokenizer)
    except Exception:
        try:
            from CONCH.conch.open_clip_custom import (
                create_model_from_pretrained,
                get_tokenizer,
                tokenize,
            )

            return (create_model_from_pretrained, tokenize, get_tokenizer)
        except Exception as exc:
            raise ImportError(
                "Could not import CONCH. Please ensure CONCH_main (or CONCH) is on PYTHONPATH."
            ) from exc


BASE_CLASS_TO_PROMPTS = {
    "tumor_epithelium": [
        "an H&E image patch of tumor epithelium",
        "an H&E pathology patch dominated by malignant epithelial cells",
        "a histology patch showing carcinoma cells",
        "a pathology patch of dense tumor epithelial regions",
    ],
    "stroma": [
        "an H&E image patch of fibrous stroma",
        "a histology patch dominated by stromal tissue",
        "an H&E pathology patch of collagen-rich stroma",
        "a pathology patch showing fibroconnective stromal regions",
    ],
    "lymphocyte_rich": [
        "an H&E image patch of a lymphocyte-rich region",
        "a histology patch with dense lymphocytic infiltration",
        "an H&E pathology patch enriched with immune cells",
        "a pathology patch showing many small lymphocyte-like cells",
    ],
    "necrosis": [
        "an H&E image patch of necrosis",
        "a histology patch with necrotic debris",
        "an H&E pathology patch showing tumor necrosis",
        "a pathology patch with acellular eosinophilic necrotic material",
    ],
    "adipose": [
        "an H&E image patch of adipose tissue",
        "a histology patch dominated by adipocytes",
        "an H&E pathology patch of fat tissue",
        "a pathology patch showing clear adipose spaces",
    ],
    "normal_epithelium": [
        "an H&E image patch of normal epithelium",
        "a histology patch of benign glandular epithelium",
        "an H&E pathology patch showing non-neoplastic epithelial tissue",
        "a pathology patch with organized benign epithelial structures",
    ],
}
CLASS_TO_CANCER_PHRASE = {
    "brca": "breast cancer",
    "coad": "colorectal cancer",
    "crc": "colorectal cancer",
    "luad": "lung adenocarcinoma",
    "lusc": "lung squamous cell carcinoma",
    "stad": "gastric cancer",
    "paad": "pancreatic cancer",
    "ov": "ovarian cancer",
    "ucec": "endometrial cancer",
    "prad": "prostate cancer",
    "kirc": "kidney clear cell carcinoma",
    "read": "rectal cancer",
    "esca": "esophageal cancer",
    "hnsc": "head and neck squamous cell carcinoma",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="CONCH zero-shot morphology classification from precomputed patch embeddings"
    )
    parser.add_argument(
        "--embedding-path",
        type=str,
        required=True,
        help="Path to precomputed patch embeddings (.pt/.npz) or a directory containing many of them",
    )
    parser.add_argument(
        "--output-npz",
        type=str,
        required=True,
        help="Compressed NPZ output path for patch-level predictions",
    )
    parser.add_argument(
        "--metadata-csv",
        type=str,
        default=None,
        help=(
            "Optional patch metadata CSV with columns including patch_id and optional "
            "slide_id,x,y,cancer_type"
        ),
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cuda:0", "cpu"],
        help="Device for text encoder",
    )
    parser.add_argument(
        "--conch-root",
        type=str,
        default="",
        help="Optional path to CONCH_main (or CONCH) to be added to PYTHONPATH.",
    )
    parser.add_argument(
        "--model-name", type=str, default="conch_ViT-B-16", help="CONCH model cfg name."
    )
    parser.add_argument(
        "--pretrained-tag",
        type=str,
        default="hf_hub:MahmoodLab/conch",
        help="Pretrained tag passed to create_model_from_pretrained.",
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=os.environ.get("CONCH_HF_TOKEN") or os.environ.get("HF_TOKEN") or "",
        help="Optional HF token for loading CONCH weights.",
    )
    parser.add_argument(
        "--temperature-mode",
        type=str,
        default="model",
        choices=["model", "none"],
        help="Use model.logit_scale.exp() or not",
    )
    parser.add_argument(
        "--use-cancer-context",
        action="store_true",
        help=(
            "If set, prompts will be conditioned on cancer type from metadata CSV. Recommended "
            "only as an ablation, not the default main run."
        ),
    )
    parser.add_argument(
        "--uncertain-margin",
        type=float,
        default=0.1,
        help="If top1-top2 margin < this value, mark patch as uncertain",
    )
    parser.add_argument(
        "--batch-size", type=int, default=8000, help="Batch size for patch embedding scoring"
    )
    return parser.parse_args()


def resolve_embedding_files(path: Path) -> List[Path]:
    if path.is_dir():
        files = sorted([p for p in path.iterdir() if p.suffix.lower() in {".npz", ".pt"}])
        if not files:
            raise ValueError(f"No .npz/.pt embedding files found under directory: {path}")
        return files
    if not path.exists():
        raise FileNotFoundError(f"Embedding path not found: {path}")
    return [path]


def _rows_cols_from_npz(payload, n: int):
    rows = payload["rows"] if "rows" in payload else np.arange(n, dtype=np.int32)
    cols = payload["cols"] if "cols" in payload else np.zeros(n, dtype=np.int32)
    return (rows, cols)


def load_patch_embeddings(path: Path) -> Dict[str, torch.Tensor]:
    (parsed, _) = load_patch_embeddings_with_metadata(path)
    return parsed


def load_patch_embeddings_with_metadata(path: Path) -> Tuple[Dict[str, torch.Tensor], pd.DataFrame]:
    if path.suffix.lower() == ".npz":
        payload = np.load(path, allow_pickle=True)
        if "embeddings" not in payload:
            raise ValueError(f"NPZ file missing 'embeddings': {path}")
        embeddings = payload["embeddings"]
        (rows, cols) = _rows_cols_from_npz(payload, len(embeddings))
        bg = (
            payload["background_ratio"]
            if "background_ratio" in payload
            else np.full(len(embeddings), np.nan, dtype=np.float32)
        )
        parsed: Dict[str, torch.Tensor] = {}
        meta_rows: List[Dict[str, object]] = []
        slide_id = path.stem
        for idx, emb in enumerate(embeddings):
            row = int(rows[idx])
            col = int(cols[idx])
            patch_id = f"{slide_id}_r{row}_c{col}"
            original_patch_name = f"{slide_id}_{row}_{col}.png"
            parsed[patch_id] = torch.tensor(emb, dtype=torch.float32)
            meta_rows.append(
                {
                    "patch_id": patch_id,
                    "patch_key": patch_id,
                    "slide_id": slide_id,
                    "source_file": str(path),
                    "source_npz": str(path),
                    "row": row,
                    "col": col,
                    "x": col,
                    "y": row,
                    "background_ratio": float(bg[idx]) if not np.isnan(bg[idx]) else np.nan,
                    "original_patch_name": original_patch_name,
                    "reconstructed_patch_name": original_patch_name,
                }
            )
        return (parsed, pd.DataFrame(meta_rows))
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict):
        if "features" in obj and isinstance(obj["features"], dict):
            obj = obj["features"]
        parsed = {}
        meta_rows = []
        slide_id = path.stem
        for k, v in obj.items():
            if not torch.is_tensor(v):
                v = torch.tensor(v)
            v = v.float()
            if v.ndim == 2 and v.shape[0] == 1:
                v = v.squeeze(0)
            if v.ndim != 1:
                raise ValueError(f"Embedding for {k} has invalid shape: {tuple(v.shape)}")
            patch_id = str(k)
            parsed[patch_id] = v
            meta_rows.append(
                {
                    "patch_id": patch_id,
                    "patch_key": patch_id,
                    "slide_id": slide_id,
                    "source_file": str(path),
                    "source_npz": None,
                    "row": np.nan,
                    "col": np.nan,
                    "x": np.nan,
                    "y": np.nan,
                    "background_ratio": np.nan,
                    "original_patch_name": patch_id,
                    "reconstructed_patch_name": patch_id,
                }
            )
        return (parsed, pd.DataFrame(meta_rows))
    raise ValueError(
        (
            "Unsupported embedding file format. Expect dict[patch_id, embedding] or .npz with "
            "embeddings/rows/cols."
        )
    )


def load_metadata(path: Optional[Path]) -> Optional[pd.DataFrame]:
    if path is None:
        return None
    df = pd.read_csv(path)
    required = {"patch_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"metadata_csv missing required columns: {missing}")
    return df


def normalize_cancer_type(raw: str) -> str:
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return "cancer"
    key = str(raw).strip().lower()
    return CLASS_TO_CANCER_PHRASE.get(key, str(raw).replace("_", " ").strip().lower())


def build_prompt_set(
    base_class_to_prompts: Dict[str, List[str]],
    use_cancer_context: bool,
    cancer_type: Optional[str],
) -> Dict[str, List[str]]:
    if not use_cancer_context or cancer_type is None:
        return base_class_to_prompts
    cancer_phrase = normalize_cancer_type(cancer_type)
    out = {}
    for cls_name, prompts in base_class_to_prompts.items():
        conditioned = []
        for p in prompts:
            conditioned.append(f"{p} in {cancer_phrase}")
            conditioned.append(f"{p} from {cancer_phrase}")
        out[cls_name] = conditioned
    return out


def _extract_input_ids(payload):
    if payload is None:
        return None
    if torch.is_tensor(payload):
        return payload
    if isinstance(payload, dict):
        tensor = payload.get("input_ids")
        if tensor is not None:
            return tensor
    if hasattr(payload, "input_ids"):
        tensor = getattr(payload, "input_ids")
        if torch.is_tensor(tensor):
            return tensor
    return None


def _tokenize_prompts(prompts: List[str], tokenizer, tokenize_fn, device: torch.device):
    if tokenize_fn is not None:
        try:
            legacy = tokenize_fn(texts=prompts, tokenizer=tokenizer)
            tensor = _extract_input_ids(legacy)
            if tensor is not None:
                return tensor.to(device)
        except Exception:
            pass
    try:
        direct = tokenizer(prompts, padding=True, truncation=True, return_tensors="pt")
    except TypeError:
        direct = tokenizer(prompts)
    tensor = _extract_input_ids(direct)
    if tensor is not None:
        return tensor.to(device)
    raise RuntimeError(f"Tokenizer output lacked usable input_ids (type={type(direct)})")


def encode_class_prototypes(
    model, tokenizer, tokenize, class_to_prompts: Dict[str, List[str]], device: torch.device
) -> Tuple[List[str], torch.Tensor]:
    class_names = []
    class_protos = []
    with torch.inference_mode():
        for cls_name, prompts in class_to_prompts.items():
            tokenized = _tokenize_prompts(prompts, tokenizer, tokenize, device)
            text_emb = model.encode_text(tokenized)
            text_emb = F.normalize(text_emb, dim=-1)
            proto = text_emb.mean(dim=0, keepdim=True)
            proto = F.normalize(proto, dim=-1)
            class_names.append(cls_name)
            class_protos.append(proto)
    protos = torch.cat(class_protos, dim=0).to(device)
    return (class_names, protos)


def shannon_entropy(probs: List[float]) -> float:
    eps = 1e-12
    return float(-sum((p * math.log(p + eps) for p in probs)))


def safe_float(x):
    if torch.is_tensor(x):
        return float(x.item())
    return float(x)


def classify_embeddings(
    image_emb_matrix: torch.Tensor, class_protos: torch.Tensor, logit_scale: Optional[float]
) -> torch.Tensor:
    image_emb_matrix = F.normalize(image_emb_matrix, dim=-1)
    scores = image_emb_matrix @ class_protos.T
    if logit_scale is not None:
        scores = scores * logit_scale
    probs = torch.softmax(scores, dim=-1)
    return probs


def classify_one_table(
    patch_df: pd.DataFrame,
    patch_embeddings: Dict[str, torch.Tensor],
    class_names: List[str],
    class_protos: torch.Tensor,
    logit_scale: Optional[float],
    args: argparse.Namespace,
) -> List[Dict[str, object]]:
    patch_ids = patch_df["patch_id"].tolist()
    emb_mat = torch.stack([patch_embeddings[pid] for pid in patch_ids], dim=0).float()
    all_probs = []
    with torch.inference_mode():
        for start in range(0, emb_mat.shape[0], args.batch_size):
            batch = emb_mat[start : start + args.batch_size].to(
                class_protos.device, non_blocking=True
            )
            probs = classify_embeddings(batch, class_protos, logit_scale).cpu()
            all_probs.append(probs)
    all_probs = torch.cat(all_probs, dim=0)
    results = []
    for i, pid in enumerate(patch_ids):
        probs = all_probs[i].tolist()
        order = sorted(range(len(probs)), key=lambda j: probs[j], reverse=True)
        (top1_idx, top2_idx) = (order[0], order[1])
        rec: Dict[str, object] = {
            "patch_id": pid,
            "pred_class": class_names[top1_idx],
            "top1_score": probs[top1_idx],
            "top2_class": class_names[top2_idx],
            "top2_score": probs[top2_idx],
            "margin": probs[top1_idx] - probs[top2_idx],
            "entropy": shannon_entropy(probs),
            "is_uncertain": probs[top1_idx] - probs[top2_idx] < args.uncertain_margin,
        }
        for cls_name, score in zip(class_names, probs):
            rec[f"score_{cls_name}"] = score
        results.append(rec)
    return results


def main():
    args = parse_args()
    device = torch.device("cuda:0" if args.device == "cuda" else args.device)
    if device.type == "cuda" and (not torch.cuda.is_available()):
        raise RuntimeError("CUDA requested for morphology but unavailable")
    embedding_root = Path(args.embedding_path)
    output_npz = Path(args.output_npz)
    metadata_csv = Path(args.metadata_csv) if args.metadata_csv else None
    metadata_df = load_metadata(metadata_csv)
    (create_model_from_pretrained, tokenize, get_tokenizer) = _import_conch_apis(
        args.conch_root or None
    )
    (model, _) = create_model_from_pretrained(
        args.model_name, args.pretrained_tag, hf_auth_token=args.hf_token if args.hf_token else None
    )
    model = model.to(device)
    model.eval()
    try:
        tokenizer = get_tokenizer(args.model_name)
    except TypeError:
        tokenizer = get_tokenizer()
    (base_class_names, base_class_protos) = encode_class_prototypes(
        model=model,
        tokenizer=tokenizer,
        tokenize=tokenize,
        class_to_prompts=BASE_CLASS_TO_PROMPTS,
        device=device,
    )
    logit_scale = None
    if args.temperature_mode == "model":
        logit_scale = safe_float(model.logit_scale.exp())
    result_frames: List[pd.DataFrame] = []
    for embedding_path in resolve_embedding_files(embedding_root):
        (patch_embeddings, generated_meta) = load_patch_embeddings_with_metadata(embedding_path)
        patch_df = generated_meta.copy()
        if metadata_df is not None:
            patch_df = patch_df.merge(
                metadata_df, on="patch_id", how="left", suffixes=("", "_meta")
            )
            for col in ["slide_id", "x", "y", "cancer_type", "original_patch_name"]:
                meta_col = f"{col}_meta"
                if meta_col in patch_df.columns:
                    patch_df[col] = (
                        patch_df[meta_col].combine_first(patch_df[col])
                        if col in patch_df.columns
                        else patch_df[meta_col]
                    )
                    patch_df = patch_df.drop(columns=[meta_col])
        if not args.use_cancer_context:
            rows = classify_one_table(
                patch_df=patch_df,
                patch_embeddings=patch_embeddings,
                class_names=base_class_names,
                class_protos=base_class_protos,
                logit_scale=logit_scale,
                args=args,
            )
        else:
            if "cancer_type" not in patch_df.columns:
                raise ValueError(
                    "--use-cancer-context requires cancer_type metadata for each patch."
                )
            rows = []
            grouped = patch_df.groupby("cancer_type", dropna=False)
            for cancer_type, subdf in grouped:
                cancer_prompts = build_prompt_set(BASE_CLASS_TO_PROMPTS, True, cancer_type)
                (class_names, class_protos) = encode_class_prototypes(
                    model=model,
                    tokenizer=tokenizer,
                    tokenize=tokenize,
                    class_to_prompts=cancer_prompts,
                    device=device,
                )
                sub_rows = classify_one_table(
                    patch_df=subdf,
                    patch_embeddings=patch_embeddings,
                    class_names=class_names,
                    class_protos=class_protos,
                    logit_scale=logit_scale,
                    args=args,
                )
                for row in sub_rows:
                    row["used_cancer_context"] = str(cancer_type)
                rows.extend(sub_rows)
        result_df = pd.DataFrame(rows)
        result_df = result_df.merge(patch_df, on="patch_id", how="left")
        result_frames.append(result_df)
    final_df = pd.concat(result_frames, ignore_index=True) if result_frames else pd.DataFrame()
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    structured = final_df.to_records(index=False)
    np.savez_compressed(
        output_npz, records=structured, columns=np.array(final_df.columns.tolist(), dtype=object)
    )
    print(f"[OK] saved patch predictions to: {output_npz}")
    print("\nClass distribution:")
    if not final_df.empty:
        print(final_df["pred_class"].value_counts(dropna=False))
    else:
        print("<empty>")
    if "slide_id" in final_df.columns and (not final_df.empty):
        print("\nPer-slide coarse fractions (mean over slides):")
        frac_df = final_df.groupby(["slide_id", "pred_class"]).size().rename("count").reset_index()
        totals = frac_df.groupby("slide_id")["count"].sum().rename("total")
        frac_df = frac_df.merge(totals, on="slide_id")
        frac_df["fraction"] = frac_df["count"] / frac_df["total"]
        print(frac_df.groupby("pred_class")["fraction"].mean().sort_values(ascending=False))


if __name__ == "__main__":
    main()
