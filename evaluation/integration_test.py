"""End-to-end smoke test that runs without GPU access.

Validates:

1.  The shared / per-model imports all resolve.
2.  The router picks the right model for representative prompts.
3.  The held-out eval JSONL for each model passes schema validation.
4.  ``build_chat_dataset`` produces non-empty tokenised examples when
    given a tiny mock tokenizer (so the training loop will at least
    receive labelled data).

Run:
    python evaluation/integration_test.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from shared.device import (                                      # noqa: E402
    detect_backend,
    patch_base_config,
    patch_training_config,
    summary as device_summary,
)
from shared.ensemble import route_request                        # noqa: E402
from shared.tool_calling_formats import (                        # noqa: E402
    parse_tool_call, render_tool_call, system_prompt_with_tools,
)
from shared.training import build_chat_dataset                    # noqa: E402
from shared.utils import load_yaml, read_jsonl                    # noqa: E402

from evaluation._runner import self_check                         # noqa: E402


PASS = "[PASS]"
FAIL = "[FAIL]"


def _import_tool_defs(rel_path: str):
    """Import ``models/<n>_*/src/tool_definitions.py`` from a numeric-prefixed dir."""
    import importlib.util
    p = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(p.stem, p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.TOOLS


# ---------------------------------------------------------------------------
# Mock tokenizer (just enough for build_chat_dataset)
# ---------------------------------------------------------------------------

class _MockTokenizer:
    """Toy whitespace tokenizer that supports ``apply_chat_template``."""

    eos_token = "</s>"
    pad_token = "<pad>"

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, **kw):
        text = ""
        for m in messages:
            text += f"<|{m['role']}|>\n{m['content']}\n"
        if add_generation_prompt:
            text += "<|assistant|>\n"
        if not tokenize:
            return text
        # one token per whitespace-separated chunk
        return [hash(w) & 0xFFFF for w in text.split()]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_tool_call_roundtrip() -> tuple[bool, str]:
    rendered = render_tool_call("foo", {"a": 1, "b": [2, 3]})
    parsed = parse_tool_call(rendered)
    if parsed != {"name": "foo", "arguments": {"a": 1, "b": [2, 3]}}:
        return False, f"roundtrip failed: {parsed!r}"
    return True, "tool-call render+parse roundtrip ok"


def test_routing() -> tuple[bool, str]:
    cases = [
        ("Find all products with price > 50",                "query_translator"),
        ("Build an aggregation pipeline that groups orders", "query_translator"),
        ("Recommend a shard key for our orders collection",  "optimizer"),
        ("How should we tune the connection pool?",          "optimizer"),
        ("Why is this query slow? COLLSCAN with nReturned 100", "analyzer"),
        ("Diagnose this explain plan, performance is bad",   "analyzer"),
    ]
    failures = []
    for prompt, expected in cases:
        actual = route_request(prompt).model
        if actual != expected:
            failures.append(f"{prompt!r} -> {actual} (expected {expected})")
    if failures:
        return False, "; ".join(failures)
    return True, f"router correct on {len(cases)}/{len(cases)} prompts"


def test_self_check_all_models() -> tuple[bool, str]:
    targets = [
        ("query_translator",
         "models/1_query_translator/data/processed/eval.jsonl",
         "models/1_query_translator/src/tool_definitions.py"),
        ("architecture_optimizer",
         "models/2_architecture_optimizer/data/processed/eval.jsonl",
         "models/2_architecture_optimizer/src/tool_definitions.py"),
        ("performance_analyzer",
         "models/3_performance_analyzer/data/processed/eval.jsonl",
         "models/3_performance_analyzer/src/tool_definitions.py"),
    ]
    summary = []
    for label, eval_file, tdef in targets:
        tools = _import_tool_defs(tdef)
        result = self_check(str(REPO_ROOT / eval_file), tools, label)
        if result["tool_call_validity"] < 1.0:
            return False, f"{label} failed self-check: {result}"
        summary.append(
            f"{label}: validity={result['tool_call_validity']:.2f}, "
            f"name_acc={result['name_accuracy']:.2f}, n={result['n']}"
        )
    return True, " | ".join(summary)


def test_train_split_sizes() -> tuple[bool, str]:
    paths = [
        "models/1_query_translator/data/processed/train.jsonl",
        "models/2_architecture_optimizer/data/processed/train.jsonl",
        "models/3_performance_analyzer/data/processed/train.jsonl",
    ]
    sizes = []
    for p in paths:
        n = sum(1 for _ in open(REPO_ROOT / p))
        sizes.append((p, n))
        if n < 7000:
            return False, f"{p} has only {n} rows (expected ~7200)"
    return True, ", ".join(f"{p}: {n}" for p, n in sizes)


def test_dataset_builder() -> tuple[bool, str]:
    try:
        import datasets  # noqa: F401
    except ImportError:
        return True, "skipped (datasets package not installed)"

    cfg_path = REPO_ROOT / "models/1_query_translator/training_config.yaml"
    cfg = load_yaml(cfg_path)
    tools = _import_tool_defs("models/1_query_translator/src/tool_definitions.py")

    # Build a dataset from a tiny in-memory subset to keep this fast.
    eval_file = REPO_ROOT / cfg["eval_file"].lstrip("./")
    rows = read_jsonl(eval_file)[:8]
    tmp = REPO_ROOT / ".tmp_smoketest.jsonl"
    try:
        with open(tmp, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        ds = build_chat_dataset(
            tmp, persona=cfg["system_persona"], tools=tools,
            tokenizer=_MockTokenizer(), max_seq_length=2048,
        )
        if len(ds) != len(rows):
            return False, f"expected {len(rows)} rows, got {len(ds)}"
        sample = ds[0]
        if not (sample["input_ids"] and sample["labels"] and sample["attention_mask"]):
            return False, f"empty tokenised row: {sample}"
        # Confirm at least one label is *not* -100 (we trained on assistant turn).
        if not any(x != -100 for x in sample["labels"]):
            return False, "no positive labels found; loss would be zero"
        return True, f"tokenised {len(ds)} rows; first row has {len(sample['input_ids'])} tokens"
    finally:
        if tmp.exists():
            tmp.unlink()


def test_device_detection() -> tuple[bool, str]:
    backend = detect_backend()
    if backend not in ("cuda", "mps", "cpu"):
        return False, f"unexpected backend {backend!r}"
    info = device_summary()
    if info["backend"] != backend:
        return False, f"summary disagrees with detect_backend: {info}"
    return True, f"backend={backend} dtype={info['preferred_dtype']}"


def test_mps_config_patching() -> tuple[bool, str]:
    """Force ``backend='mps'`` and confirm patches are applied correctly."""
    cuda_train = load_yaml(REPO_ROOT / "config/training_params.yaml")
    cuda_base = load_yaml(REPO_ROOT / "config/qwen_base_config.yaml")
    mps_train = patch_training_config(cuda_train, backend="mps")
    mps_base = patch_base_config(cuda_base, backend="mps")
    cpu_train = patch_training_config(cuda_train, backend="cpu")
    cpu_base = patch_base_config(cuda_base, backend="cpu")

    checks = [
        (mps_base["load_in_4bit"] is False,                  "mps base must disable load_in_4bit"),
        (mps_base["torch_dtype"] == "float16",               "mps dtype should be float16"),
        (mps_train["optim"] == "adamw_torch",                "mps optim must be adamw_torch"),
        (mps_train["fp16"] is True and mps_train["bf16"] is False, "mps must use fp16 not bf16"),
        (mps_train["per_device_train_batch_size"] == 1,      "mps batch size should be 1"),
        (mps_train["max_seq_length"] <= 1024,                "mps max_seq_length should be <= 1024"),
        (cpu_base["torch_dtype"] == "float32",               "cpu dtype should be float32"),
        (cpu_train["fp16"] is False and cpu_train["bf16"] is False, "cpu should not enable fp16/bf16"),
        # Untouched on CUDA
        (patch_base_config(cuda_base, backend="cuda")["load_in_4bit"] is True,
         "cuda base should keep load_in_4bit=true"),
    ]
    failures = [msg for ok, msg in checks if not ok]
    if failures:
        return False, "; ".join(failures)
    return True, f"{len(checks)} checks ok (mps + cpu + cuda passes)"


def main() -> None:
    tests = [
        ("device detection",           test_device_detection),
        ("mps/cpu config patches",     test_mps_config_patching),
        ("tool-call roundtrip",        test_tool_call_roundtrip),
        ("router accuracy",            test_routing),
        ("dataset sizes",              test_train_split_sizes),
        ("dataset builder",            test_dataset_builder),
        ("self-check all 3 models",    test_self_check_all_models),
    ]
    n_pass = 0
    for name, fn in tests:
        ok, msg = fn()
        tag = PASS if ok else FAIL
        print(f"{tag} {name}: {msg}")
        n_pass += int(ok)

    print(f"\n{n_pass}/{len(tests)} tests passed.")
    sys.exit(0 if n_pass == len(tests) else 1)


if __name__ == "__main__":
    main()
