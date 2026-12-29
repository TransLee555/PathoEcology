from __future__ import annotations

import json
import os
import threading
import time
import uuid
from contextlib import nullcontext
from functools import wraps
from pathlib import Path
from typing import Any

_INFERENCE_LOCK = threading.RLock()


def serialized_inference(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        with _INFERENCE_LOCK:
            return function(*args, **kwargs)

    return wrapped


_TOKENIZER: Any = None
_MODEL: Any = None
_LOADED_MODEL_NAME: str | None = None
_LOADED_MODEL_LOCK: str | None = None
_LOAD_ERROR: Exception | None = None
_FORMAT_TOKENIZER: Any = None
_FORMAT_VOCAB_SIZE: int | None = None
_GRAMMAR_COMPILER: Any = None
LAST_INFERENCE_AUDIT: dict | None = None


def _record_audit(record):
    global LAST_INFERENCE_AUDIT
    LAST_INFERENCE_AUDIT = record
    directory = os.environ.get("PATHOECO_VQA_INFERENCE_LOG_DIR")
    if directory:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True, mode=448)
        target = path / (str(time.time_ns()) + "_" + uuid.uuid4().hex + ".json")
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 384)
        with os.fdopen(fd, "w") as stream:
            json.dump(record, stream, ensure_ascii=False, indent=2, default=str)


def build_json_logits_processor(tokenizer, schema: dict, vocab_size: int):
    import xgrammar as xgr

    global _FORMAT_TOKENIZER, _FORMAT_VOCAB_SIZE, _GRAMMAR_COMPILER
    if _FORMAT_TOKENIZER is not tokenizer or _FORMAT_VOCAB_SIZE != vocab_size:
        info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=vocab_size)
        _GRAMMAR_COMPILER = xgr.GrammarCompiler(info, max_threads=2)
        _FORMAT_TOKENIZER = tokenizer
        _FORMAT_VOCAB_SIZE = vocab_size
    compiled = _GRAMMAR_COMPILER.compile_json_schema(
        json.dumps(schema), strict_mode=True, any_whitespace=True, max_whitespace_cnt=2
    )
    return xgr.contrib.hf.LogitsProcessor(compiled)


def _load() -> tuple[Any, Any]:
    global _TOKENIZER, _MODEL, _LOADED_MODEL_NAME, _LOADED_MODEL_LOCK
    from vqa.model_integrity import validate_model_lock
    from vqa.runtime_config import model_settings

    (model_name, model_lock) = model_settings()
    identity = validate_model_lock(model_name, model_lock)
    if _TOKENIZER is not None and _MODEL is not None:
        if _LOADED_MODEL_NAME is not None and _LOADED_MODEL_NAME != model_name:
            raise ValueError(
                "MODEL_CHANGED_WITHIN_PROCESS: start a new process for a different checkpoint"
            )
        return (_TOKENIZER, _MODEL)
    if _LOAD_ERROR is not None:
        raise RuntimeError("Qwen initialization previously failed in this process") from _LOAD_ERROR
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device_name = os.environ.get("PATHOECO_VQA_DEVICE")
    if not device_name:
        device_name = (
            f"cuda:{max(range(torch.cuda.device_count()), key=lambda i: torch.cuda.mem_get_info(i)[0])}"
            if torch.cuda.is_available()
            else "none"
        )
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "1" and device_name != "cuda:0":
        raise ValueError("Selected physical GPU1 must be addressed as logical cuda:0")
    local_only = os.environ.get("PATHOECO_VQA_LOCAL_FILES_ONLY", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }
    if device_name.lower() == "none":
        device_map: Any = None
    elif device_name in {"auto", "balanced", "balanced_low_0", "sequential"}:
        device_map = device_name
    else:
        device_map = {"": device_name}
    _TOKENIZER = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=True, local_files_only=local_only
    )
    kwargs: dict[str, Any] = {
        "dtype": torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float16,
        "trust_remote_code": True,
        "local_files_only": local_only,
    }
    if device_map is not None:
        kwargs["device_map"] = device_map
    base = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if device_map is None and torch.cuda.is_available():
        base = base.to(device_name if device_name.startswith("cuda") else "cuda")
    folder = os.environ.get("PATHOECO_ANSWER_ADAPTER")
    if folder:
        from vqa.answer_adapter import attach_adapter

        base = attach_adapter(base, folder, identity["official_revision"])
    elif os.environ.get("PATHOECO_ONLINE_PUBLIC_MODE") == "1":
        raise RuntimeError("Missing workbench answer model configuration.")
    _MODEL = base.eval()
    _LOADED_MODEL_NAME = model_name
    _LOADED_MODEL_LOCK = model_lock
    return (_TOKENIZER, _MODEL)


@serialized_inference
def call_semantic_planner(
    messages: list[dict[str, str]],
    *,
    max_new_tokens: int = 96,
    json_schema: dict | None = None,
    repetition_penalty: float = 1.0,
    no_repeat_ngram_size: int = 0,
    use_writer: bool = False,
) -> str:
    import torch

    global _LOAD_ERROR
    _record_audit(
        {"status": "INITIALIZING", "messages": messages, "constrained": json_schema is not None}
    )
    try:
        (tokenizer, model) = _load()
    except Exception as exc:
        _LOAD_ERROR = exc
        _record_audit({"status": "LOAD_ERROR", "messages": messages, "error": repr(exc)})
        raise
    template_kwargs = (
        {"enable_thinking": False} if getattr(model.config, "model_type", None) == "qwen3" else {}
    )
    if hasattr(tokenizer, "apply_chat_template"):
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **template_kwargs
        )
    else:
        rendered = "\n\n".join(
            (f"{row.get('role', 'user').upper()}: {row.get('content', '')}" for row in messages)
        )
    inputs = tokenizer(rendered, return_tensors="pt", truncation=False).to(model.device)
    prompt_len = int(inputs["input_ids"].shape[1])
    if prompt_len + max(32, int(max_new_tokens)) > model.config.max_position_embeddings:
        raise ValueError(
            "Semantic codebook exceeds model context; no entity codes were silently truncated"
        )
    generation_kwargs = {}
    if json_schema is not None:
        generation_kwargs["logits_processor"] = [
            build_json_logits_processor(tokenizer, json_schema, int(model.config.vocab_size))
        ]
    audit = {
        "messages": messages,
        "rendered_prompt": rendered,
        "input_token_ids": inputs["input_ids"][0].tolist(),
        "input_tokens": prompt_len,
        "model_name": _LOADED_MODEL_NAME,
        "model_integrity_lock": _LOADED_MODEL_LOCK,
        "tokenizer_name": getattr(tokenizer, "name_or_path", None),
        "device": str(model.device),
        "dtype": str(getattr(model, "dtype", None)),
        "chat_template": getattr(tokenizer, "chat_template", None),
        "thinking_argument": template_kwargs or "not supplied; native checkpoint template used",
        "model_generation_config": model.generation_config.to_dict()
        if hasattr(model, "generation_config")
        else None,
        "constrained": json_schema is not None,
        "json_schema": json_schema,
        "generation": {
            "max_new_tokens": max(32, int(max_new_tokens)),
            "do_sample": False,
            "temperature": None,
            "top_p": None,
            "top_k": None,
            "repetition_penalty": float(repetition_penalty),
            "no_repeat_ngram_size": int(no_repeat_ngram_size),
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token_id": tokenizer.eos_token_id,
        },
    }
    try:
        adapted = hasattr(model, "peft_config")
        audit["answer_adapter"] = bool(adapted and use_writer)
        # Planning and writing share one model instance.
        mode = model.disable_adapter() if adapted and not use_writer else nullcontext()
        with mode, torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=max(32, int(max_new_tokens)),
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=float(repetition_penalty),
                no_repeat_ngram_size=int(no_repeat_ngram_size),
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id,
                **generation_kwargs,
            )
    except Exception as exc:
        audit.update(status="GENERATION_ERROR", error=repr(exc))
        _record_audit(audit)
        raise
    generated = output[0][prompt_len:].tolist()
    text = tokenizer.decode(output[0][prompt_len:], skip_special_tokens=True).strip()
    eos = tokenizer.eos_token_id
    stop = (
        "eos_token"
        if generated and generated[-1] in (eos if isinstance(eos, list) else [eos])
        else "max_new_tokens"
        if len(generated) >= max(32, int(max_new_tokens))
        else "other_stopping_condition"
    )
    audit.update(
        status="GENERATED",
        generated_token_ids=generated,
        generated_tokens=len(generated),
        stop_reason=stop,
        raw_decoded_output=tokenizer.decode(output[0][prompt_len:], skip_special_tokens=False),
        output=text,
    )
    _record_audit(audit)
    return text


def release_model():
    global _MODEL, _TOKENIZER, _FORMAT_TOKENIZER, _FORMAT_VOCAB_SIZE, _GRAMMAR_COMPILER
    global _LOADED_MODEL_NAME, _LOADED_MODEL_LOCK, _LOAD_ERROR, LAST_INFERENCE_AUDIT
    if not _INFERENCE_LOCK.acquire(blocking=False):
        raise RuntimeError("Question answering is busy. Try again after it finishes.")
    try:
        import gc
        import sys

        torch = sys.modules.get("torch")
        cuda = torch.cuda if torch is not None and torch.cuda.is_initialized() else None
        before = cuda.memory_allocated() if cuda else 0
        loaded = _MODEL is not None
        _MODEL = _TOKENIZER = _FORMAT_TOKENIZER = _GRAMMAR_COMPILER = None
        _FORMAT_VOCAB_SIZE = _LOADED_MODEL_NAME = _LOADED_MODEL_LOCK = _LOAD_ERROR = None
        LAST_INFERENCE_AUDIT = None
        gc.collect()
        if cuda:
            cuda.synchronize()
            cuda.empty_cache()
        after = cuda.memory_allocated() if cuda else 0
        return {
            "released": loaded,
            "allocated_before_bytes": before,
            "allocated_after_bytes": after,
            "released_bytes": max(0, before - after),
            "reload_on_next_question": True,
        }
    finally:
        _INFERENCE_LOCK.release()
