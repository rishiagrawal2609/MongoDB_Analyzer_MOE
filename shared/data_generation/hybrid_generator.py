"""Hybrid (synthetic + realistic) example mixer.

Each model has its own ``generate_data.py`` that knows how to convert a
*scenario context* + a *synthetic primitive* into a fully-formed
training example with instruction / context / tool-call output. This
module provides the glue that:

1. picks scenarios and complexity bands at the requested ratio,
2. annotates each row with shared metadata (``id``, ``model_type``,
   ``difficulty``, ``domain``, ``tags``),
3. writes the result to JSONL.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Callable, Iterator

from . import mongodb_scenarios as scenarios
from ..utils import new_id


@dataclass
class GenSpec:
    """Configuration for a single hybrid generation run."""

    model_type: str                   # "query_translator" | "optimizer" | "analyzer"
    n_examples: int                    # total rows to produce
    synthetic_ratio: float = 0.6       # share of purely-synthetic rows
    complexity_mix: tuple[float, float, float] = (0.4, 0.4, 0.2)
    seed: int = 42


COMPLEXITIES = ("beginner", "intermediate", "advanced")


def iter_complexities(rng: random.Random, mix: tuple[float, float, float]) -> Iterator[str]:
    """Infinite iterator yielding a difficulty per call following ``mix``."""
    while True:
        yield rng.choices(COMPLEXITIES, weights=mix, k=1)[0]


def iter_scenarios(rng: random.Random) -> Iterator[dict[str, Any]]:
    keys = scenarios.list_scenarios()
    while True:
        yield scenarios.get_scenario(rng.choice(keys))


def annotate(
    record: dict[str, Any],
    *,
    model_type: str,
    difficulty: str,
    domain: str,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    """Wrap a model-specific record in the shared envelope."""
    return {
        "id": new_id(),
        "model_type": model_type,
        "instruction": record["instruction"],
        "input": record.get("input"),
        "output": record["output"],
        "difficulty": difficulty,
        "domain": domain,
        "tags": tags or [],
    }


def generate(
    spec: GenSpec,
    synthetic_fn: Callable[[random.Random, str], dict[str, Any]],
    realistic_fn: Callable[[random.Random, dict[str, Any], str], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Drive a hybrid generation run.

    ``synthetic_fn(rng, complexity)`` produces a dict with at least
    ``instruction``, ``input``, ``output`` and ``domain`` keys. The
    realistic version receives the full scenario as its second argument.
    Both must return a record without the shared envelope keys; this
    function adds them.
    """
    rng = random.Random(spec.seed)
    diff_iter = iter_complexities(rng, spec.complexity_mix)
    scen_iter = iter_scenarios(rng)

    rows: list[dict[str, Any]] = []
    for _ in range(spec.n_examples):
        difficulty = next(diff_iter)
        if rng.random() < spec.synthetic_ratio:
            inner = synthetic_fn(rng, difficulty)
            domain = inner.pop("domain", "synthetic")
            tags = inner.pop("tags", []) + ["synthetic"]
        else:
            scenario = next(scen_iter)
            inner = realistic_fn(rng, scenario, difficulty)
            domain = inner.pop("domain", scenario["domain"])
            tags = inner.pop("tags", []) + ["realistic", scenario["name"]]
        rows.append(
            annotate(
                inner,
                model_type=spec.model_type,
                difficulty=difficulty,
                domain=domain,
                tags=tags,
            )
        )
    return rows
