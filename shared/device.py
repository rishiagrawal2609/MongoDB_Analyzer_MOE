"""Device detection + per-backend training overrides.

The training stack is built around CUDA + bitsandbytes by default
(4-bit base weights, paged 8-bit AdamW). Neither works on Apple Silicon
or CPU, so this module centralises the "what does this machine support?"
question and produces a *patched* training-config dict that the rest of
the codebase consumes without caring which backend is in use.

Backends recognised:
    cuda  : NVIDIA GPU. Full speed; uses bitsandbytes 4-bit + paged_adamw_8bit.
    mps   : Apple Silicon (Metal Performance Shaders). No bitsandbytes;
            falls back to fp16 on the device + adamw_torch.
    cpu   : Last-resort fallback. fp32 + adamw_torch.
"""

from __future__ import annotations

from typing import Any


def detect_backend() -> str:
    """Return one of ``'cuda' | 'mps' | 'cpu'``.

    Imports torch lazily so the data-generation / evaluation tooling
    does not pay the import cost on machines that don't have it
    installed yet.
    """
    try:
        import torch
    except ImportError:
        return "cpu"

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def torch_device(backend: str | None = None):
    """Return a ``torch.device`` for the given (or detected) backend."""
    import torch
    backend = backend or detect_backend()
    return torch.device(backend if backend != "cpu" else "cpu")


def supports_bitsandbytes(backend: str | None = None) -> bool:
    """``bitsandbytes`` only ships CUDA kernels."""
    return (backend or detect_backend()) == "cuda"


def preferred_dtype(backend: str | None = None) -> str:
    """Pick a sensible default torch dtype string for the backend."""
    b = backend or detect_backend()
    if b == "cuda":
        return "bfloat16"
    if b == "mps":
        # MPS supports fp16 reliably; bf16 has gaps in some op coverage.
        return "float16"
    return "float32"


def patch_training_config(cfg: dict[str, Any], backend: str | None = None) -> dict[str, Any]:
    """Return a copy of ``cfg`` with backend-incompatible options replaced.

    On MPS / CPU we:
      * disable 4-bit quantization,
      * swap ``paged_adamw_8bit`` for plain ``adamw_torch``,
      * pick fp16 (MPS) or fp32 (CPU) instead of bf16,
      * shrink batch / context defaults so a Mac-class machine can
        actually run a small smoke-test fine-tune.
    """
    b = backend or detect_backend()
    out = dict(cfg)

    if b == "cuda":
        return out

    # No bitsandbytes: turn off 4-bit and use a CPU-side AdamW.
    out["optim"] = "adamw_torch"

    if b == "mps":
        out["bf16"] = False
        out["fp16"] = True
        # MPS works best with smaller effective batches.
        out["per_device_train_batch_size"] = 1
        out["per_device_eval_batch_size"] = min(out.get("per_device_eval_batch_size", 1), 2)
        out["gradient_accumulation_steps"] = max(out.get("gradient_accumulation_steps", 4), 16)
        # Respect an explicitly configured max_seq_length: clamping it below
        # the prompt length silently truncates the system prompt out of every
        # training example (the fast profile needs 1536 for models 2/3).
        out.setdefault("max_seq_length", 1024)
        out["report_to"] = ["none"]
    else:  # cpu
        out["bf16"] = False
        out["fp16"] = False
        out["per_device_train_batch_size"] = 1
        out["per_device_eval_batch_size"] = 1
        out["gradient_accumulation_steps"] = max(out.get("gradient_accumulation_steps", 1), 32)
        out.setdefault("max_seq_length", 512)
        out["report_to"] = ["none"]

    return out


_LARGE_MODEL_HINTS = ("32B", "30B", "35B", "70B", "72B", "65B")


def patch_base_config(base: dict[str, Any], backend: str | None = None) -> dict[str, Any]:
    """Mirror of :func:`patch_training_config` for the base-model config."""
    b = backend or detect_backend()
    out = dict(base)

    if b == "cuda":
        return out

    out["load_in_4bit"] = False
    out["torch_dtype"] = preferred_dtype(b)

    # Friendly warning if the user kept the CUDA-default 32B model on a
    # backend that almost certainly cannot host it.
    name = str(out.get("model_name", ""))
    if any(hint in name for hint in _LARGE_MODEL_HINTS):
        import sys
        print(
            f"[device] WARNING: backend={b} but model_name={name!r} is a large "
            "model that will likely OOM. Pass "
            "--base-config config/qwen_base_config.mps.yaml (or override "
            "model_name) to use a smaller Qwen variant.",
            file=sys.stderr,
        )
    return out


def summary() -> dict[str, Any]:
    """Tiny human-readable description of the current backend."""
    b = detect_backend()
    info: dict[str, Any] = {
        "backend": b,
        "supports_bitsandbytes": supports_bitsandbytes(b),
        "preferred_dtype": preferred_dtype(b),
    }
    try:
        import torch
        info["torch_version"] = torch.__version__
        if b == "cuda":
            info["device_name"] = torch.cuda.get_device_name(0)
            info["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
        elif b == "mps":
            info["device_name"] = "Apple Silicon (MPS)"
    except Exception:
        pass
    return info
