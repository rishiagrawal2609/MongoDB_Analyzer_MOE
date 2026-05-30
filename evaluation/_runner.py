"""Shared evaluation runner.

Two modes are supported:

1.  **Inference mode** (`--checkpoint <path>`): load the LoRA adapter,
    run generation on each eval row and score the parsed tool-call.
2.  **Self-check mode** (default, no checkpoint): validate that the
    *gold* tool-calls in the held-out eval JSONL satisfy each tool's
    JSON schema. This is what you run during data generation to catch
    schema bugs before launching a 48-hour fine-tune.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from shared.tool_calling_formats import parse_tool_call, system_prompt_with_tools  # noqa: E402
from shared.utils import read_jsonl                                                # noqa: E402

from evaluation.metrics import evaluate_dataset, validate_against_tool_schema       # noqa: E402


def self_check(
    eval_file: str,
    tools: list[dict[str, Any]],
    label: str,
) -> dict[str, Any]:
    """Validate that every gold output in ``eval_file`` is schema-correct.

    Returns a metrics dict that should always show 100% validity if the
    data generator is correct.
    """
    rows = read_jsonl(eval_file)

    def gold_predict(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "name": row["output"]["tool_use"],
            "arguments": row["output"]["parameters"],
        }

    metrics = evaluate_dataset(rows, gold_predict, tools)
    metrics["mode"] = "self_check"
    metrics["label"] = label
    return metrics


def inference_check(
    eval_file: str,
    tools: list[dict[str, Any]],
    persona: str,
    base_model: str,
    adapter_path: str,
    label: str,
    max_examples: int = 200,
    max_new_tokens: int = 512,
) -> dict[str, Any]:
    """Run real generation against the eval set. Imports torch+peft lazily."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    from shared.device import detect_backend, preferred_dtype  # noqa: WPS433

    backend = detect_backend()
    dtype = getattr(torch, preferred_dtype(backend))

    rows = read_jsonl(eval_file)[:max_examples]

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    load_kwargs: dict[str, Any] = dict(torch_dtype=dtype, trust_remote_code=True)
    if backend == "cuda":
        load_kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(base_model, **load_kwargs)
    model = PeftModel.from_pretrained(model, adapter_path)
    if backend == "mps":
        model.to("mps")
    elif backend == "cpu":
        model.to("cpu")
    model.eval()

    system_text = system_prompt_with_tools(persona, tools)

    def predict_fn(row: dict[str, Any]) -> dict[str, Any] | None:
        user_text = row["instruction"]
        if row.get("input"):
            user_text = f"{user_text}\n\nContext:\n{row['input']}"
        msgs = [
            {"role": "system", "content": system_text},
            {"role": "user", "content": user_text},
        ]
        prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        text = tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return parse_tool_call(text)

    metrics = evaluate_dataset(rows, predict_fn, tools)
    metrics["mode"] = "inference"
    metrics["label"] = label
    return metrics


def main_for(
    *,
    label: str,
    eval_file: str,
    tools: list[dict[str, Any]],
    persona: str,
    default_base_model: str = "Qwen/Qwen2.5-32B",
):
    """Generic CLI entry point reused by all three eval scripts."""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=None, help="Path to LoRA adapter directory.")
    parser.add_argument("--base-model", default=default_base_model)
    parser.add_argument("--max-examples", type=int, default=200)
    args = parser.parse_args()

    if args.checkpoint:
        result = inference_check(
            eval_file=eval_file,
            tools=tools,
            persona=persona,
            base_model=args.base_model,
            adapter_path=args.checkpoint,
            label=label,
            max_examples=args.max_examples,
        )
    else:
        result = self_check(eval_file, tools, label)

    print(json.dumps(result, indent=2))
