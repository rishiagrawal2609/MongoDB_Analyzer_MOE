"""Generate training data for the query-translator model.

Hybrid (synthetic + realistic) generator. Produces ~8,000 examples by
default. Each example is a JSON object with the fields documented in
``shared/data_generation/hybrid_generator.py``.

Example
-------
    python models/1_query_translator/data/generate_data.py --n 8000

Outputs:
    data/raw/dataset.jsonl
    data/processed/train.jsonl
    data/processed/eval.jsonl
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Any

# Make ``shared`` importable when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from shared.data_generation import (        # noqa: E402
    sample_filter,
    sample_aggregation_pipeline,
)
from shared.data_generation.hybrid_generator import GenSpec, generate  # noqa: E402
from shared.data_generation.synthetic_templates import (                # noqa: E402
    _flatten_schema,
    sample_projection,
    sample_sort,
)
from shared.utils import split_train_eval, write_jsonl                  # noqa: E402


HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
PROCESSED = HERE / "processed"


# ---------------------------------------------------------------------------
# Natural-language framings
# ---------------------------------------------------------------------------

NL_FIND_TEMPLATES = [
    "Find {target} where {cond}.",
    "List all {target} matching {cond}.",
    "Get every {target} that satisfies {cond}.",
    "Show {target} with {cond}.",
    "Retrieve {target} where {cond}.",
    "Which {target} have {cond}?",
]

NL_AGG_TEMPLATES = [
    "Group {target} by {field} and report the count of each bucket.",
    "Build an aggregation that summarises {target} per {field}.",
    "Compute the top values of {field} from {target}.",
    "For each {field}, count how many {target} exist.",
]


def _humanise_filter(f: dict[str, Any]) -> str:
    """Turn a filter dict into a (rough) English description."""

    def _one(field: str, val: Any) -> str:
        if isinstance(val, dict):
            for op, v in val.items():
                op_word = {
                    "$eq": "equals",
                    "$ne": "is not",
                    "$gt": "is greater than",
                    "$gte": "is at least",
                    "$lt": "is less than",
                    "$lte": "is at most",
                    "$in": "is one of",
                    "$nin": "is not one of",
                    "$regex": "matches",
                }.get(op, op)
                return f"{field} {op_word} {v!r}"
        return f"{field} = {val!r}"

    if "$and" in f:
        return " AND ".join(_humanise_filter(b) for b in f["$and"])
    if "$or" in f:
        return " OR ".join(_humanise_filter(b) for b in f["$or"])
    field, val = next(iter(f.items()))
    return _one(field, val)


# ---------------------------------------------------------------------------
# Synthetic generator
# ---------------------------------------------------------------------------

SYNTHETIC_COLLECTIONS: list[tuple[str, dict[str, Any]]] = [
    ("users", {"_id": "ObjectId", "name": "string", "age": "int", "city": "string", "is_active": "bool"}),
    ("products", {"_id": "ObjectId", "sku": "string", "price": "double", "category": "string", "stock": "int"}),
    ("orders", {"_id": "ObjectId", "user_id": "ObjectId", "total": "double", "status": "string", "created_at": "date"}),
    ("articles", {"_id": "ObjectId", "title": "string", "tags": "array<string>", "published_at": "date", "view_count": "int"}),
    ("events", {"_id": "ObjectId", "user_id": "ObjectId", "event_type": "string", "ts": "date"}),
]


def _synthetic_record(rng: random.Random, complexity: str) -> dict[str, Any]:
    collection, schema = rng.choice(SYNTHETIC_COLLECTIONS)
    use_aggregation = complexity == "advanced" and rng.random() < 0.6

    if use_aggregation:
        pipeline = sample_aggregation_pipeline(schema, complexity=complexity, rng=rng)
        flat_fields = list(_flatten_schema(schema).keys())
        instr = rng.choice(NL_AGG_TEMPLATES).format(
            target=collection, field=rng.choice(flat_fields)
        )
        return {
            "instruction": instr,
            "input": f"collection: {collection}",
            "output": {
                "tool_use": "generate_aggregation_pipeline",
                "parameters": {"collection": collection, "stages": pipeline},
                "explanation": (
                    f"Aggregation pipeline against `{collection}` with "
                    f"{len(pipeline)} stages."
                ),
            },
            "domain": "synthetic",
            "tags": ["aggregation", complexity],
        }

    f = sample_filter(schema, complexity=complexity, rng=rng)
    sort = sample_sort(schema, rng) if rng.random() < 0.4 else {}
    proj = sample_projection(schema, rng) if rng.random() < 0.3 else {}
    limit = rng.choice([0, 10, 25, 50, 100]) if rng.random() < 0.3 else 0

    instr = rng.choice(NL_FIND_TEMPLATES).format(
        target=collection, cond=_humanise_filter(f)
    )

    return {
        "instruction": instr,
        "input": f"collection: {collection}",
        "output": {
            "tool_use": "generate_find_query",
            "parameters": {
                "collection": collection,
                "filter": f,
                "projection": proj,
                "sort": sort,
                "limit": limit,
            },
            "explanation": (
                f"find() on `{collection}` with a "
                f"{complexity} filter."
            ),
        },
        "domain": "synthetic",
        "tags": ["find", complexity],
    }


# ---------------------------------------------------------------------------
# Realistic generator (uses scenarios)
# ---------------------------------------------------------------------------

def _flatten_scenario_schema(spec: dict[str, Any]) -> dict[str, Any]:
    """Pull the ``fields`` dict out of a scenario collection spec."""
    return spec.get("fields", {})


def _realistic_record(
    rng: random.Random,
    scenario: dict[str, Any],
    complexity: str,
) -> dict[str, Any]:
    collection_name = rng.choice(list(scenario["collections"].keys()))
    schema = _flatten_scenario_schema(scenario["collections"][collection_name])

    # Bias hot queries -> aggregation, simple filters -> find.
    if complexity == "advanced" and rng.random() < 0.5:
        pipeline = sample_aggregation_pipeline(schema, complexity=complexity, rng=rng)
        hot = rng.choice(scenario["workload"]["hot_queries"])
        instr = (
            f"In the {scenario['domain']} system, build an aggregation that "
            f"{hot}."
        )
        return {
            "instruction": instr,
            "input": f"collection: {collection_name} (scenario: {scenario['name']})",
            "output": {
                "tool_use": "generate_aggregation_pipeline",
                "parameters": {"collection": collection_name, "stages": pipeline},
                "explanation": (
                    f"Pipeline targets the hot query path '{hot}' on the "
                    f"`{collection_name}` collection."
                ),
            },
            "tags": ["aggregation", "hot_query"],
        }

    f = sample_filter(schema, complexity=complexity, rng=rng)
    sort = sample_sort(schema, rng) if rng.random() < 0.5 else {}
    instr = (
        f"In our {scenario['domain']} application, find documents in "
        f"`{collection_name}` where {_humanise_filter(f)}."
    )
    return {
        "instruction": instr,
        "input": f"collection: {collection_name} (scenario: {scenario['name']})",
        "output": {
            "tool_use": "generate_find_query",
            "parameters": {
                "collection": collection_name,
                "filter": f,
                "projection": {},
                "sort": sort,
                "limit": 0,
            },
            "explanation": (
                f"find() against `{collection_name}` from the "
                f"{scenario['name']} workload."
            ),
        },
        "tags": ["find", "scenario"],
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=8000, help="number of examples to generate")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--synthetic-ratio", type=float, default=0.6)
    args = parser.parse_args()

    spec = GenSpec(
        model_type="query_translator",
        n_examples=args.n,
        synthetic_ratio=args.synthetic_ratio,
        seed=args.seed,
    )
    rows = generate(spec, _synthetic_record, _realistic_record)

    raw_path = RAW / "dataset.jsonl"
    n = write_jsonl(rows, raw_path)
    train, eval_ = split_train_eval(rows, train_ratio=0.9, seed=args.seed)
    write_jsonl(train, PROCESSED / "train.jsonl")
    write_jsonl(eval_, PROCESSED / "eval.jsonl")

    print(f"wrote {n} raw examples to {raw_path}")
    print(f"  train: {len(train)} -> {PROCESSED / 'train.jsonl'}")
    print(f"  eval : {len(eval_)} -> {PROCESSED / 'eval.jsonl'}")


if __name__ == "__main__":
    main()
