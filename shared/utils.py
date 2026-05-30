"""Shared helpers used across data generation, training and evaluation."""

from __future__ import annotations

import json
import os
import random
import uuid
from pathlib import Path
from typing import Any, Iterable

import yaml


REPO_ROOT = Path(__file__).resolve().parent.parent


def load_yaml(path: str | os.PathLike) -> dict[str, Any]:
    """Load a YAML file into a plain ``dict``."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def merged_yaml(*paths: str | os.PathLike) -> dict[str, Any]:
    """Shallow-merge several YAML files; later files override earlier ones."""
    merged: dict[str, Any] = {}
    for p in paths:
        merged.update(load_yaml(p))
    return merged


def write_jsonl(records: Iterable[dict[str, Any]], path: str | os.PathLike) -> int:
    """Write an iterable of dicts to JSONL. Returns the number of rows."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | os.PathLike) -> list[dict[str, Any]]:
    """Load a JSONL file into a list of dicts."""
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def new_id() -> str:
    """Short readable example identifier."""
    return uuid.uuid4().hex[:12]


def seeded_random(seed: int | None = None) -> random.Random:
    """Return a ``random.Random`` instance seeded for reproducibility."""
    return random.Random(seed)


def split_train_eval(
    rows: list[dict[str, Any]],
    train_ratio: float = 0.9,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split rows into train/eval lists."""
    rng = random.Random(seed)
    shuffled = rows[:]
    rng.shuffle(shuffled)
    cut = int(len(shuffled) * train_ratio)
    return shuffled[:cut], shuffled[cut:]
