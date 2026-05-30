"""Dataset loading for the query-translator model.

A thin wrapper around :func:`shared.training.build_chat_dataset` that
also exposes the persona + tools to other consumers (e.g. evaluation).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path.insert(0, str(REPO_ROOT))

from shared.training import build_chat_dataset  # noqa: E402
from shared.utils import load_yaml              # noqa: E402

import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("tool_definitions", HERE / "tool_definitions.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
TOOLS = _mod.TOOLS

CFG_PATH = HERE.parent / "training_config.yaml"


def get_persona() -> str:
    cfg = load_yaml(CFG_PATH)
    return cfg["system_persona"]


def get_tools() -> list[dict]:
    return TOOLS


def load_split(split: str, tokenizer, max_seq_length: int = 2048):
    """Load 'train' or 'eval' split as a tokenised HF dataset."""
    cfg = load_yaml(CFG_PATH)
    path = cfg["train_file"] if split == "train" else cfg["eval_file"]
    return build_chat_dataset(
        path,
        persona=cfg["system_persona"],
        tools=TOOLS,
        tokenizer=tokenizer,
        max_seq_length=max_seq_length,
    )
