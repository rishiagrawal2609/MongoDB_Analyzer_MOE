"""Template-based synthetic data generation.

The functions here produce *parameterised* MongoDB constructs (filters,
projections, aggregation pipelines, deployment descriptions, execution
plans). The model-specific generators (``models/<n>/data/generate_data.py``)
combine these primitives with natural-language framings to build full
training examples.
"""

from __future__ import annotations

import random
from typing import Any


# ---------------------------------------------------------------------------
# Operator vocabulary
# ---------------------------------------------------------------------------

OPERATORS: dict[str, list[str]] = {
    "comparison": ["$eq", "$ne", "$gt", "$gte", "$lt", "$lte", "$in", "$nin"],
    "logical": ["$and", "$or", "$not", "$nor"],
    "element": ["$exists", "$type"],
    "evaluation": ["$regex", "$expr", "$mod"],
    "array": ["$all", "$elemMatch", "$size"],
    "geo": ["$near", "$geoWithin", "$geoIntersects"],
}

AGGREGATION_STAGES: list[str] = [
    "$match",
    "$project",
    "$group",
    "$sort",
    "$limit",
    "$skip",
    "$unwind",
    "$lookup",
    "$addFields",
    "$set",
    "$count",
    "$facet",
    "$bucket",
    "$sortByCount",
    "$replaceRoot",
    "$graphLookup",
]


# ---------------------------------------------------------------------------
# Filter sampling
# ---------------------------------------------------------------------------

def _random_value(field_type: str, rng: random.Random) -> Any:
    """Return a plausible random literal for a given (loose) field type."""
    if field_type in ("int", "double", "decimal"):
        return rng.choice([1, 5, 10, 25, 100, 250, 1000, 5000])
    if field_type == "date":
        return {"$date": rng.choice([
            "2024-01-01T00:00:00Z",
            "2024-06-01T00:00:00Z",
            "2025-01-01T00:00:00Z",
        ])}
    if field_type == "bool":
        return rng.choice([True, False])
    if field_type == "array<string>":
        return rng.sample(
            ["new", "sale", "featured", "premium", "archived", "draft", "active"],
            k=rng.randint(1, 3),
        )
    return rng.choice([
        "active", "pending", "shipped", "delivered",
        "bronze", "silver", "gold", "platinum",
        "electronics", "books", "clothing", "toys",
    ])


def sample_filter(
    schema: dict[str, Any],
    *,
    complexity: str = "simple",
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """Generate a random MongoDB filter against ``schema``.

    Parameters
    ----------
    schema:
        Mapping ``field -> type-string``. Nested objects are flattened
        with dotted notation.
    complexity:
        One of ``"simple"`` (1 condition), ``"intermediate"`` (2-3 with
        a comparison operator) or ``"advanced"`` (combines $and / $or
        and an array operator).
    """
    rng = rng or random.Random()
    flat = _flatten_schema(schema)
    field, ftype = rng.choice(list(flat.items()))

    if complexity == "simple":
        return {field: _random_value(ftype, rng)}

    if complexity == "intermediate":
        op = rng.choice(OPERATORS["comparison"])
        if op == "$in":
            return {field: {"$in": [_random_value(ftype, rng) for _ in range(2)]}}
        return {field: {op: _random_value(ftype, rng)}}

    # advanced: $and / $or with a nested condition
    field2, ftype2 = rng.choice(list(flat.items()))
    op2 = rng.choice(OPERATORS["comparison"])
    branch_a = {field: _random_value(ftype, rng)}
    branch_b = {field2: {op2: _random_value(ftype2, rng)}}
    junction = rng.choice(OPERATORS["logical"][:2])  # $and or $or
    return {junction: [branch_a, branch_b]}


def _flatten_schema(schema: dict[str, Any], prefix: str = "") -> dict[str, str]:
    """Flatten a possibly-nested schema description to dotted paths."""
    flat: dict[str, str] = {}
    for k, v in schema.items():
        path = f"{prefix}{k}" if not prefix else f"{prefix}.{k}"
        if isinstance(v, dict):
            flat.update(_flatten_schema(v, prefix=path))
        else:
            flat[path] = str(v)
    return flat


# ---------------------------------------------------------------------------
# Projection / sort / pagination
# ---------------------------------------------------------------------------

def sample_projection(schema: dict[str, Any], rng: random.Random) -> dict[str, int]:
    flat = list(_flatten_schema(schema).keys())
    rng.shuffle(flat)
    return {f: 1 for f in flat[: rng.randint(1, min(4, len(flat)))]}


def sample_sort(schema: dict[str, Any], rng: random.Random) -> dict[str, int]:
    flat = list(_flatten_schema(schema).keys())
    return {rng.choice(flat): rng.choice([1, -1])}


# ---------------------------------------------------------------------------
# Aggregation pipelines
# ---------------------------------------------------------------------------

def sample_aggregation_pipeline(
    schema: dict[str, Any],
    *,
    complexity: str = "simple",
    rng: random.Random | None = None,
) -> list[dict[str, Any]]:
    """Generate a small but plausible aggregation pipeline."""
    rng = rng or random.Random()
    pipeline: list[dict[str, Any]] = []

    # $match
    pipeline.append({"$match": sample_filter(schema, complexity="simple", rng=rng)})

    if complexity in ("intermediate", "advanced"):
        # group-by a flat field
        flat = list(_flatten_schema(schema).keys())
        group_field = rng.choice(flat)
        pipeline.append({
            "$group": {
                "_id": f"${group_field}",
                "count": {"$sum": 1},
            },
        })
        pipeline.append({"$sort": {"count": -1}})

    if complexity == "advanced":
        # $project followed by $limit; sometimes $lookup
        pipeline.append({"$project": {"_id": 1, "count": 1}})
        pipeline.append({"$limit": rng.choice([10, 25, 50, 100])})

    return pipeline


# ---------------------------------------------------------------------------
# Deployment / execution-plan synthesis (used by models 2 and 3)
# ---------------------------------------------------------------------------

def sample_deployment_state(rng: random.Random) -> dict[str, Any]:
    """Generate a random deployment description for the optimizer model."""
    return {
        "cluster_tier": rng.choice(["M10", "M30", "M60", "M140", "M300"]),
        "replica_set_members": rng.choice([3, 5, 7]),
        "sharded": rng.choice([True, False]),
        "data_size_gb": rng.choice([5, 50, 200, 800, 2500, 7500]),
        "qps": rng.choice([100, 500, 2000, 8000, 25_000]),
        "read_write_ratio": rng.choice(["95/5", "80/20", "50/50", "20/80", "10/90"]),
        "avg_doc_size_kb": rng.choice([2, 8, 24, 80, 200]),
        "open_connections": rng.choice([50, 250, 1000, 5000]),
    }


def sample_execution_plan(rng: random.Random) -> dict[str, Any]:
    """Generate a synthetic ``explain('executionStats')``-style summary."""
    stage = rng.choice(["COLLSCAN", "IXSCAN", "FETCH", "SORT", "PROJECTION"])
    n_returned = rng.choice([1, 10, 100, 1_000, 10_000])
    n_examined = (
        n_returned if stage == "IXSCAN"
        else n_returned * rng.choice([10, 100, 1_000, 10_000])
    )
    return {
        "winningPlan_stage": stage,
        "nReturned": n_returned,
        "totalDocsExamined": n_examined,
        "totalKeysExamined": n_examined if stage == "IXSCAN" else 0,
        "executionTimeMillis": rng.choice([2, 15, 80, 350, 1800, 9000]),
        "indexUsed": rng.choice([None, "user_1_ts_-1", "status_1", "category_1_price_1"]),
    }
