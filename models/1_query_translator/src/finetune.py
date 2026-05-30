"""LoRA fine-tuning entry point for the query-translator model.

Usage:
    python models/1_query_translator/src/finetune.py \
        --config models/1_query_translator/training_config.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path.insert(0, str(REPO_ROOT))

from shared.training import FinetuneArgs, resolve_config, run_lora_finetune  # noqa: E402

# The model directory starts with a digit, so it can't be imported as a
# Python package. Load tool_definitions.py directly from disk.
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("tool_definitions", HERE / "tool_definitions.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
TOOLS = _mod.TOOLS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=str(REPO_ROOT / "models/1_query_translator/training_config.yaml"),
        help="Per-model training config. On Apple Silicon, pass "
             "models/1_query_translator/training_config.mps.yaml instead.",
    )
    parser.add_argument(
        "--base-config",
        default=None,
        help="Override the base-model config; pass "
             "config/qwen_base_config.mps.yaml on Apple Silicon.",
    )
    parser.add_argument(
        "--shared-config",
        default=None,
        help="Override the shared training-params file; pass "
             "config/training_params.mps.yaml on Apple Silicon.",
    )
    args_ns = parser.parse_args()

    base, train_cfg = resolve_config(
        args_ns.config,
        base_yaml=args_ns.base_config,
        shared_train_yaml=args_ns.shared_config,
    )

    finetune_args = FinetuneArgs(
        base_config=base,
        train_config=train_cfg,
        persona=train_cfg["system_persona"],
        tools=TOOLS,
        train_file=train_cfg["train_file"],
        eval_file=train_cfg["eval_file"],
        output_dir=train_cfg["output_dir"],
    )
    run_lora_finetune(finetune_args)


if __name__ == "__main__":
    main()
