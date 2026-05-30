"""Evaluation metrics shared across the three models.

The most important metric for tool-using models is **tool-call validity**:
does the model emit a parseable ``<tool_call>`` block whose ``name`` is a
known tool and whose ``arguments`` satisfy the tool's JSON-schema?

We also compute:

- ``name_match``    -- top-1 accuracy of the chosen tool name
- ``param_overlap`` -- Jaccard similarity between predicted vs expected
                       argument keys
- ``param_exact``   -- whether the predicted argument *values* match
                       (only meaningful for deterministic fields)
"""

from __future__ import annotations

import json
from typing import Any


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------

def validate_against_tool_schema(call: dict[str, Any], tools: list[dict[str, Any]]) -> tuple[bool, str]:
    """Return ``(ok, reason)`` for a parsed tool-call against the tool list.

    Uses ``jsonschema`` if available, otherwise a minimal manual check
    of the ``required`` keys.
    """
    name = call.get("name")
    arguments = call.get("arguments", {})
    if not isinstance(arguments, dict):
        return False, "arguments must be an object"

    tool = next((t["function"] for t in tools if t["function"]["name"] == name), None)
    if tool is None:
        return False, f"unknown tool name: {name}"

    schema = tool.get("parameters", {})
    try:
        import jsonschema  # type: ignore
        try:
            jsonschema.validate(instance=arguments, schema=schema)
            return True, "ok"
        except jsonschema.ValidationError as e:
            return False, f"schema violation: {e.message}"
    except ImportError:
        required = schema.get("required", [])
        missing = [r for r in required if r not in arguments]
        if missing:
            return False, f"missing required keys: {missing}"
        return True, "ok (jsonschema not available; required-only check)"


# ---------------------------------------------------------------------------
# Aggregate metrics
# ---------------------------------------------------------------------------

def name_match(pred: dict[str, Any], gold: dict[str, Any]) -> float:
    return 1.0 if pred.get("name") == gold.get("tool_use") else 0.0


def param_key_overlap(pred: dict[str, Any], gold: dict[str, Any]) -> float:
    p_keys = set((pred.get("arguments") or {}).keys())
    g_keys = set((gold.get("parameters") or {}).keys())
    if not p_keys and not g_keys:
        return 1.0
    if not p_keys or not g_keys:
        return 0.0
    return len(p_keys & g_keys) / len(p_keys | g_keys)


def param_value_exact(pred: dict[str, Any], gold: dict[str, Any]) -> float:
    p = json.dumps(pred.get("arguments") or {}, sort_keys=True)
    g = json.dumps(gold.get("parameters") or {}, sort_keys=True)
    return 1.0 if p == g else 0.0


def evaluate_dataset(
    rows: list[dict[str, Any]],
    predict_fn,
    tools: list[dict[str, Any]],
) -> dict[str, float]:
    """Run ``predict_fn`` over every row and aggregate metrics.

    ``predict_fn(row) -> dict`` must return a parsed tool-call (with
    ``name`` and ``arguments``) or ``None`` if the model emitted nothing
    parseable.
    """
    n = len(rows)
    valid = 0
    name_hits = 0.0
    overlap_sum = 0.0
    exact_hits = 0.0

    for row in rows:
        pred = predict_fn(row)
        if pred is None:
            continue
        ok, _ = validate_against_tool_schema(pred, tools)
        if not ok:
            continue
        valid += 1
        gold = row["output"]
        name_hits += name_match(pred, gold)
        overlap_sum += param_key_overlap(pred, gold)
        exact_hits += param_value_exact(pred, gold)

    return {
        "n": n,
        "tool_call_validity": valid / n if n else 0.0,
        "name_accuracy": name_hits / n if n else 0.0,
        "param_key_overlap": overlap_sum / n if n else 0.0,
        "param_value_exact": exact_hits / n if n else 0.0,
    }
