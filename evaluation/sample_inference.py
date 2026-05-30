"""Run one real generation through each fine-tuned LoRA adapter.

Loads the base model + adapter for each of the three SLMs, sends a
representative prompt, and prints the generated tool-call. Useful as a
final smoke test once `python models/<n>/src/finetune.py ...` has run.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from shared.device import detect_backend, preferred_dtype                # noqa: E402
from shared.tool_calling_formats import (                                # noqa: E402
    parse_tool_call,
    system_prompt_with_tools,
)
from shared.utils import load_yaml                                        # noqa: E402


def _import_tools(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.TOOLS


MODELS = [
    {
        "name": "query_translator",
        "config": REPO_ROOT / "models/1_query_translator/training_config.fast.yaml",
        "tools": REPO_ROOT / "models/1_query_translator/src/tool_definitions.py",
        "adapter": REPO_ROOT / "models/1_query_translator/checkpoints_fast",
        "prompt": "Find all e-commerce orders for user_id 'u-42' that are still in 'pending' status, sorted by newest first, top 20.",
    },
    {
        "name": "architecture_optimizer",
        "config": REPO_ROOT / "models/2_architecture_optimizer/training_config.fast.yaml",
        "tools": REPO_ROOT / "models/2_architecture_optimizer/src/tool_definitions.py",
        "adapter": REPO_ROOT / "models/2_architecture_optimizer/checkpoints_fast",
        "prompt": (
            "Cluster: M60 (5 members, sharded=False). Data size 800 GB, avg doc 8 KB. "
            "Throughput 8000 qps with 80/20 read/write split. Open connections: 1000. "
            "Recommend an indexing strategy."
        ),
    },
    {
        "name": "performance_analyzer",
        "config": REPO_ROOT / "models/3_performance_analyzer/training_config.fast.yaml",
        "tools": REPO_ROOT / "models/3_performance_analyzer/src/tool_definitions.py",
        "adapter": REPO_ROOT / "models/3_performance_analyzer/checkpoints_fast",
        "prompt": (
            "An aggregation pipeline against `events` is slow. nReturned=120, "
            "totalDocsExamined=2,500,000, winningPlan_stage=COLLSCAN, "
            "executionTimeMillis=4200. Diagnose and fix."
        ),
    },
]


def main() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    backend = detect_backend()
    dtype = getattr(torch, preferred_dtype(backend))
    base_cfg = load_yaml(REPO_ROOT / "config/qwen_base_config.fast.yaml")
    base_model_name = base_cfg["model_name"]

    print(f"backend     : {backend}")
    print(f"base model  : {base_model_name}")
    print(f"dtype       : {dtype}\n")

    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    for spec in MODELS:
        cfg = load_yaml(spec["config"])
        tools = _import_tools(spec["tools"])
        persona = cfg["system_persona"]

        print(f"=== {spec['name']} ===")
        print(f"prompt: {spec['prompt']}\n")

        # Load a *fresh* base model per adapter to avoid PEFT stacking
        # the previous adapter's weights on top of this one.
        base = AutoModelForCausalLM.from_pretrained(
            base_model_name, torch_dtype=dtype, trust_remote_code=True
        )
        model = PeftModel.from_pretrained(base, str(spec["adapter"]))
        if backend in ("mps", "cpu"):
            model.to(backend)
        model.eval()

        msgs = [
            {"role": "system", "content": system_prompt_with_tools(persona, tools)},
            {"role": "user", "content": spec["prompt"]},
        ]
        prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=400,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        text = tokenizer.decode(
            out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True
        )

        print("--- raw model output ---")
        print(text[:1200])
        print()
        parsed = parse_tool_call(text)
        if parsed:
            print("--- parsed tool call ---")
            print(json.dumps(parsed, indent=2)[:1200])
        else:
            print("(no <tool_call> block parsed)")
        print()

        del model, base
        if backend == "mps":
            torch.mps.empty_cache()

    print("done.")


if __name__ == "__main__":
    main()
