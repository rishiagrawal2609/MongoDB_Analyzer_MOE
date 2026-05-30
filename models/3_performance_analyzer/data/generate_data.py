"""Generate training data for the performance-analyzer model.

Synthetic rows: random ``explain('executionStats')`` summaries paired
with the diagnosis they should produce. Realistic rows: anchor the
synthetic plan to one of the curated scenarios so the diagnosis can
reference real collection / index names.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from shared.data_generation.hybrid_generator import GenSpec, generate           # noqa: E402
from shared.data_generation.synthetic_templates import (                         # noqa: E402
    sample_execution_plan,
    sample_aggregation_pipeline,
    sample_filter,
)
from shared.utils import split_train_eval, write_jsonl                           # noqa: E402


HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
PROCESSED = HERE / "processed"


# ---------------------------------------------------------------------------
# Diagnosis logic
# ---------------------------------------------------------------------------

def _diagnose(plan: dict[str, Any]) -> dict[str, Any]:
    """Return ``(severity, issues, fixes)`` derived from a plan dict."""
    stage = plan["winningPlan_stage"]
    n_ret = plan["nReturned"]
    n_exam = plan["totalDocsExamined"]
    ms = plan["executionTimeMillis"]

    issues: list[str] = []
    fixes: list[str] = []
    severity = "low"

    if stage == "COLLSCAN":
        issues.append("COLLSCAN: full collection scan, no index used.")
        fixes.append("Create an index covering the query predicate.")
        severity = "high"
    if n_exam > max(n_ret * 100, 1):
        issues.append(
            f"totalDocsExamined ({n_exam}) >> nReturned ({n_ret}); index is unselective."
        )
        fixes.append("Switch to a more selective compound index ordered by ESR (Equality, Sort, Range).")
        severity = "high"
    if stage == "SORT":
        issues.append("Blocking SORT stage; no index supports the requested order.")
        fixes.append("Add an index whose suffix matches the sort key.")
        severity = max(severity, "medium", key=_sev_rank)
    if ms >= 1000:
        issues.append(f"executionTimeMillis={ms} exceeds 1s SLO.")
        severity = "critical" if ms >= 5000 else "high"

    if not issues:
        issues.append("Plan is well-formed and selective.")
        fixes.append("No action needed.")
        severity = "low"

    return {"severity": severity, "issues": issues, "fixes": fixes}


def _sev_rank(s: str) -> int:
    return {"low": 0, "medium": 1, "high": 2, "critical": 3}[s]


# ---------------------------------------------------------------------------
# Synthetic generator
# ---------------------------------------------------------------------------

ANALYZER_TOPICS = ("execution_plan", "missing_indexes", "aggregation_bottleneck", "rewrite")


def _synthetic_record(rng: random.Random, complexity: str) -> dict[str, Any]:
    topic = rng.choice(ANALYZER_TOPICS)

    if topic == "execution_plan":
        plan = sample_execution_plan(rng)
        diag = _diagnose(plan)
        return {
            "instruction": (
                "Diagnose this MongoDB execution plan and recommend fixes."
            ),
            "input": f"plan: {plan}",
            "output": {
                "tool_use": "analyze_query_execution_plan",
                "parameters": {
                    "execution_stats": plan,
                    "issues_found": diag["issues"],
                    "fixes": diag["fixes"],
                    "severity": diag["severity"],
                },
                "explanation": (
                    f"Severity {diag['severity']} -- {len(diag['issues'])} issue(s) found."
                ),
            },
            "domain": "synthetic",
            "tags": ["explain", complexity],
        }

    if topic == "missing_indexes":
        plan = sample_execution_plan(rng)
        plan["winningPlan_stage"] = "COLLSCAN"
        plan["totalDocsExamined"] = max(plan["nReturned"] * rng.choice([100, 1000, 10000]), plan["nReturned"] + 1)
        recs = [
            {
                "spec": {"status": 1, "created_at": -1},
                "kind": "compound",
                "rationale": "ESR ordering: equality on status, range on created_at, supports the dominant query.",
            }
        ]
        if rng.random() < 0.4:
            recs.append({
                "spec": {"user_id": 1},
                "kind": "single",
                "rationale": "Fallback single-field index when only user_id is filtered.",
            })
        return {
            "instruction": (
                "We see a slow query with a high scanned-to-returned ratio. "
                "Recommend missing indexes."
            ),
            "input": f"scanned={plan['totalDocsExamined']} returned={plan['nReturned']}",
            "output": {
                "tool_use": "identify_missing_indexes",
                "parameters": {
                    "scanned_objects": plan["totalDocsExamined"],
                    "returned_objects": plan["nReturned"],
                    "recommended_indexes": recs,
                },
                "explanation": (
                    f"COLLSCAN with {plan['totalDocsExamined']}:{plan['nReturned']} "
                    f"scan ratio motivates a compound index."
                ),
            },
            "domain": "synthetic",
            "tags": ["missing_index", complexity],
        }

    if topic == "aggregation_bottleneck":
        schema = {
            "_id": "ObjectId",
            "user_id": "ObjectId",
            "ts": "date",
            "amount": "double",
            "status": "string",
        }
        pipeline = sample_aggregation_pipeline(schema, complexity="advanced", rng=rng)
        bottlenecks = []
        # Heuristic: if $match is not first, flag it.
        for i, stg in enumerate(pipeline):
            op = list(stg.keys())[0]
            if op == "$match" and i > 0:
                bottlenecks.append({
                    "stage_index": i,
                    "operator": op,
                    "issue": "$match should be the first stage to leverage indexes and reduce downstream work.",
                })
            if op == "$sort" and i == len(pipeline) - 1:
                bottlenecks.append({
                    "stage_index": i,
                    "operator": op,
                    "issue": "Final $sort without an index produces a blocking SORT stage.",
                })
        if not bottlenecks:
            bottlenecks.append({
                "stage_index": 0,
                "operator": list(pipeline[0].keys())[0],
                "issue": "Pipeline could project unused fields earlier to reduce doc size in memory.",
            })

        return {
            "instruction": "Find the bottleneck stage(s) in this aggregation pipeline.",
            "input": f"pipeline_length: {len(pipeline)}",
            "output": {
                "tool_use": "detect_aggregation_bottlenecks",
                "parameters": {
                    "pipeline": pipeline,
                    "bottleneck_stages": bottlenecks,
                    "optimization": (
                        "Move $match to the head of the pipeline, project early, "
                        "and ensure $sort has an index-backed prefix."
                    ),
                },
                "explanation": f"Found {len(bottlenecks)} suboptimal stage(s).",
            },
            "domain": "synthetic",
            "tags": ["aggregation", complexity],
        }

    # rewrite
    schema = {"_id": "ObjectId", "name": "string", "tags": "array<string>"}
    orig = {"$where": "this.tags.length > 0"}
    alt = {"tags": {"$exists": True, "$ne": []}}
    return {
        "instruction": "Suggest a faster rewrite of this query.",
        "input": f"original: {orig}",
        "output": {
            "tool_use": "recommend_query_rewrite",
            "parameters": {
                "original_query": orig,
                "alternative_query": alt,
                "expected_gain_percent": 90,
                "reason": (
                    "$where evaluates JavaScript per document and cannot use "
                    "indexes. The standard operator form is index-friendly."
                ),
            },
            "explanation": "Replace $where with native operators to enable index use.",
        },
        "domain": "synthetic",
        "tags": ["rewrite", complexity],
    }


# ---------------------------------------------------------------------------
# Realistic generator
# ---------------------------------------------------------------------------

def _realistic_record(rng: random.Random, scenario: dict[str, Any], complexity: str) -> dict[str, Any]:
    topic = rng.choice(ANALYZER_TOPICS)
    collection = rng.choice(list(scenario["collections"].keys()))
    plan = sample_execution_plan(rng)

    if topic == "execution_plan":
        diag = _diagnose(plan)
        return {
            "instruction": (
                f"In our {scenario['domain']} deployment ({scenario['name']}), the "
                f"`{collection}` collection produced this explain() plan. "
                f"Diagnose it."
            ),
            "input": f"plan: {plan}",
            "output": {
                "tool_use": "analyze_query_execution_plan",
                "parameters": {
                    "execution_stats": plan,
                    "issues_found": diag["issues"],
                    "fixes": diag["fixes"],
                    "severity": diag["severity"],
                },
                "explanation": (
                    f"On `{collection}`: {len(diag['issues'])} issue(s), "
                    f"severity {diag['severity']}."
                ),
            },
            "tags": ["explain", "scenario"],
        }

    if topic == "missing_indexes":
        plan["winningPlan_stage"] = "COLLSCAN"
        plan["totalDocsExamined"] = max(plan["nReturned"] * 1000, 1000)
        existing = scenario["indexes"].get(collection, [])
        rec_field = rng.choice(["created_at", "user_id", "ts", "status", "tags"])
        recs = [{
            "spec": {rec_field: 1},
            "kind": "single",
            "rationale": (
                f"`{collection}` currently has {existing}; adding {{{rec_field}: 1}} "
                f"covers the hot query path: {scenario['workload']['hot_queries'][0]}."
            ),
        }]
        return {
            "instruction": (
                f"Slow query on `{collection}` in {scenario['name']}: scanned "
                f"{plan['totalDocsExamined']}, returned {plan['nReturned']}. "
                f"Recommend missing indexes."
            ),
            "input": f"existing_indexes: {existing}",
            "output": {
                "tool_use": "identify_missing_indexes",
                "parameters": {
                    "scanned_objects": plan["totalDocsExamined"],
                    "returned_objects": plan["nReturned"],
                    "recommended_indexes": recs,
                },
                "explanation": "Adds an index covering the unselective predicate.",
            },
            "tags": ["missing_index", "scenario"],
        }

    if topic == "aggregation_bottleneck":
        schema = scenario["collections"][collection]["fields"]
        pipeline = sample_aggregation_pipeline(schema, complexity="advanced", rng=rng)
        bottleneck = {
            "stage_index": 0,
            "operator": list(pipeline[0].keys())[0],
            "issue": (
                f"Stage runs over the full `{collection}` collection because no "
                "supporting index exists for the $match predicate."
            ),
        }
        return {
            "instruction": (
                f"Aggregation against `{collection}` in {scenario['name']} is slow. "
                f"Identify the bottleneck."
            ),
            "input": f"pipeline_length: {len(pipeline)}",
            "output": {
                "tool_use": "detect_aggregation_bottlenecks",
                "parameters": {
                    "pipeline": pipeline,
                    "bottleneck_stages": [bottleneck],
                    "optimization": (
                        f"Add an index on the $match field for `{collection}` "
                        "and project required fields early."
                    ),
                },
                "explanation": "Anchor the pipeline on an index, then narrow to required fields.",
            },
            "tags": ["aggregation", "scenario"],
        }

    # rewrite
    schema = scenario["collections"][collection]["fields"]
    orig = {"$match": sample_filter(schema, complexity="advanced", rng=rng)}
    alt = {"$match": sample_filter(schema, complexity="intermediate", rng=rng)}
    return {
        "instruction": (
            f"Suggest a faster rewrite for this `{collection}` query in "
            f"{scenario['name']}."
        ),
        "input": f"original: {orig}",
        "output": {
            "tool_use": "recommend_query_rewrite",
            "parameters": {
                "original_query": orig,
                "alternative_query": alt,
                "expected_gain_percent": rng.choice([30, 50, 75, 90]),
                "reason": (
                    "Simplifying the predicate enables a single-field index "
                    "lookup instead of a $or-driven scatter."
                ),
            },
            "explanation": "Index-friendlier rewrite.",
        },
        "tags": ["rewrite", "scenario"],
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--synthetic-ratio", type=float, default=0.6)
    args = parser.parse_args()

    spec = GenSpec(
        model_type="analyzer",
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
