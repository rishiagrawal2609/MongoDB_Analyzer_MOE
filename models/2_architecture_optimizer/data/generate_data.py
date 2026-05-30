"""Generate training data for the architecture-optimizer model.

Each example presents a deployment description and asks the model to
emit one of the four tool calls. Synthetic rows use random plausible
deployment states; realistic rows use the curated MongoDB scenarios in
``shared/data_generation/mongodb_scenarios.py``.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from shared.data_generation.hybrid_generator import GenSpec, generate           # noqa: E402
from shared.data_generation.synthetic_templates import sample_deployment_state  # noqa: E402
from shared.utils import split_train_eval, write_jsonl                           # noqa: E402


HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
PROCESSED = HERE / "processed"


# ---------------------------------------------------------------------------
# Helpers to derive an answer from a deployment state
# ---------------------------------------------------------------------------

def _classify_workload(read_write_ratio: str) -> str:
    read, _ = read_write_ratio.split("/")
    r = int(read)
    if r >= 80:
        return "read_heavy"
    if r <= 20:
        return "write_heavy"
    return "mixed"


def _index_advice(workload: str, rng: random.Random) -> dict[str, Any]:
    if workload == "read_heavy":
        return {
            "action": rng.choice(["create", "make_compound"]),
            "spec": {rng.choice(["created_at", "user_id", "status"]): -1},
            "reason": "Read-heavy workloads tolerate more indexes; compound key on the dominant query path reduces FETCH stage cost.",
        }
    if workload == "write_heavy":
        return {
            "action": rng.choice(["drop", "make_partial"]),
            "spec": {rng.choice(["legacy_field_1", "rarely_used_field"]): 1},
            "reason": "Write-heavy workloads pay an index-maintenance cost on every write; drop unused or convert to partial indexes.",
        }
    return {
        "action": "make_compound",
        "spec": {"user_id": 1, "ts": -1},
        "reason": "For mixed workloads a compound index covering the hot read path while staying narrow keeps writes fast.",
    }


def _shard_key(state: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    if state["read_write_ratio"].startswith("10/"):
        return {
            "shard_key": {"device_id": "hashed"},
            "growth_pattern": "monotonic",
            "access_pattern": "targeted",
            "rationale": "Hashed shard key on the high-cardinality device_id evenly distributes very high write throughput.",
        }
    if rng.random() < 0.5:
        return {
            "shard_key": {"user_id": 1, "_id": 1},
            "growth_pattern": "uniform",
            "access_pattern": "targeted",
            "rationale": "Compound shard key keeps user-scoped queries targeted while avoiding hot chunks on _id.",
        }
    return {
        "shard_key": {"region": 1, "created_at": 1},
        "growth_pattern": "skewed",
        "access_pattern": "range_scan",
        "rationale": "Region prefix lets time-range queries hit the right shards; trailing date supports range scans.",
    }


# ---------------------------------------------------------------------------
# Synthetic generator
# ---------------------------------------------------------------------------

SYNTHETIC_TOPICS = ("indexing", "sharding", "schema", "pooling")


def _synthetic_record(rng: random.Random, complexity: str) -> dict[str, Any]:
    topic = rng.choice(SYNTHETIC_TOPICS)
    state = sample_deployment_state(rng)
    workload = _classify_workload(state["read_write_ratio"])

    state_text = (
        f"Cluster: {state['cluster_tier']} ({state['replica_set_members']} members, "
        f"sharded={state['sharded']}). Data size: {state['data_size_gb']} GB, "
        f"avg doc {state['avg_doc_size_kb']} KB. Throughput: {state['qps']} qps "
        f"with {state['read_write_ratio']} read/write split. "
        f"Open connections: {state['open_connections']}."
    )

    if topic == "indexing":
        advice = _index_advice(workload, rng)
        record = {
            "instruction": (
                f"Review the indexing strategy for this deployment and "
                f"recommend changes. {state_text}"
            ),
            "input": f"workload: {workload}",
            "output": {
                "tool_use": "analyze_indexing_strategy",
                "parameters": {
                    "collection": rng.choice(["main_collection", "events", "primary"]),
                    "current_indexes": [{"_id": 1}, {"created_at": -1}],
                    "workload_pattern": workload,
                    "suggestions": [advice],
                },
                "explanation": advice["reason"],
            },
            "domain": "synthetic",
            "tags": ["indexing", workload],
        }
        return record

    if topic == "sharding":
        sk = _shard_key(state, rng)
        record = {
            "instruction": (
                f"Recommend a shard key for the primary collection in this "
                f"deployment. {state_text}"
            ),
            "input": "needs sharding recommendation",
            "output": {
                "tool_use": "recommend_sharding_key",
                "parameters": {
                    "collection": "primary",
                    "data_distribution": (
                        "monotonically increasing _id" if sk["growth_pattern"] == "monotonic"
                        else "uniformly distributed user_id"
                    ),
                    "growth_pattern": sk["growth_pattern"],
                    "access_pattern": sk["access_pattern"],
                    "shard_key": sk["shard_key"],
                    "rationale": sk["rationale"],
                },
                "explanation": sk["rationale"],
            },
            "domain": "synthetic",
            "tags": ["sharding", sk["growth_pattern"]],
        }
        return record

    if topic == "schema":
        opt = rng.choice([
            "embed", "reference", "bucket_pattern",
            "extended_reference", "computed_pattern", "schema_versioning",
            "convert_time_series",
        ])
        recs_map = {
            "embed": [
                "Embed frequently co-accessed sub-documents to avoid N+1 reads.",
                "Limit embedded array growth; switch to outlier pattern if size exceeds 1000.",
            ],
            "reference": [
                "Move large or rarely-used child documents to a separate collection.",
                "Use $lookup only for low-cardinality joins.",
            ],
            "bucket_pattern": [
                "Bucket high-frequency time-series writes (e.g. 1 hour per doc) to amortise overhead.",
            ],
            "extended_reference": [
                "Duplicate the small set of fields needed at read time alongside the foreign id.",
            ],
            "computed_pattern": [
                "Maintain pre-computed counts/sums to avoid expensive aggregations.",
            ],
            "schema_versioning": [
                "Add a 'schema_version' field and migrate documents lazily.",
            ],
            "convert_time_series": [
                "Convert telemetry to a time-series collection with the appropriate timeField/metaField.",
            ],
        }
        record = {
            "instruction": (
                f"Suggest schema-level optimizations for this deployment. {state_text}"
            ),
            "input": f"avg_doc_size_kb: {state['avg_doc_size_kb']}",
            "output": {
                "tool_use": "optimize_schema_design",
                "parameters": {
                    "collection": "primary",
                    "current_schema": {"placeholder": "schema description"},
                    "optimization_type": opt,
                    "recommendations": recs_map[opt],
                },
                "explanation": f"Schema pattern: {opt}.",
            },
            "domain": "synthetic",
            "tags": ["schema", opt],
        }
        return record

    # pooling
    conc = state["open_connections"]
    pool_config = {
        "minPoolSize": max(5, conc // 50),
        "maxPoolSize": max(50, conc // 5),
        "maxIdleTimeMS": 60_000,
        "waitQueueTimeoutMS": 5_000,
        "connectTimeoutMS": 10_000,
        "socketTimeoutMS": 30_000,
    }
    record = {
        "instruction": (
            f"Tune the driver connection-pool configuration for this "
            f"deployment. {state_text}"
        ),
        "input": f"connections: {conc}",
        "output": {
            "tool_use": "suggest_connection_pooling",
            "parameters": {
                "concurrency_level": conc,
                "workload_type": rng.choice(["transactional", "analytical", "mixed", "serverless"]),
                "pool_config": pool_config,
                "rationale": (
                    "Sized maxPoolSize ~ peak concurrent ops / 5 with headroom; "
                    "tight wait-queue timeout surfaces upstream pressure faster."
                ),
            },
            "explanation": "Pool sized to current concurrency with safe timeouts.",
        },
        "domain": "synthetic",
        "tags": ["pooling"],
    }
    return record


# ---------------------------------------------------------------------------
# Realistic generator
# ---------------------------------------------------------------------------

def _realistic_record(rng: random.Random, scenario: dict[str, Any], complexity: str) -> dict[str, Any]:
    workload = _classify_workload(scenario["workload"]["read_write_ratio"])
    topic = rng.choice(SYNTHETIC_TOPICS)

    deployment_text = (
        f"Workload: {scenario['domain']}, {scenario['workload']['read_write_ratio']} "
        f"read/write at {scenario['workload']['qps']} qps over "
        f"{scenario['workload']['size_gb']} GB. Hot queries: "
        f"{', '.join(scenario['workload']['hot_queries'])}. "
        f"Pain points: {'; '.join(scenario['pain_points'])}."
    )

    if topic == "indexing":
        collection = rng.choice(list(scenario["indexes"].keys()))
        current = scenario["indexes"][collection]
        advice = _index_advice(workload, rng)
        return {
            "instruction": f"Review indexes for `{collection}` in our {scenario['name']} deployment. {deployment_text}",
            "input": f"collection: {collection}",
            "output": {
                "tool_use": "analyze_indexing_strategy",
                "parameters": {
                    "collection": collection,
                    "current_indexes": current,
                    "workload_pattern": workload,
                    "suggestions": [advice],
                },
                "explanation": advice["reason"],
            },
            "tags": ["indexing", "scenario"],
        }

    if topic == "sharding":
        sk = _shard_key({"read_write_ratio": scenario["workload"]["read_write_ratio"]}, rng)
        return {
            "instruction": f"Pick a shard key for the dominant collection in {scenario['name']}. {deployment_text}",
            "input": "needs sharding recommendation",
            "output": {
                "tool_use": "recommend_sharding_key",
                "parameters": {
                    "collection": list(scenario["collections"].keys())[0],
                    "data_distribution": "see deployment description",
                    "growth_pattern": sk["growth_pattern"],
                    "access_pattern": sk["access_pattern"],
                    "shard_key": sk["shard_key"],
                    "rationale": sk["rationale"],
                },
                "explanation": sk["rationale"],
            },
            "tags": ["sharding", "scenario"],
        }

    if topic == "schema":
        # Drive optimisation type from pain points
        pain = "; ".join(scenario["pain_points"])
        if "unbounded array" in pain:
            opt, recs = "bucket_pattern", [
                "Replace unbounded arrays with bucketed sub-documents to keep parent docs small.",
                "Cap the maximum array length at ingest time and overflow into a child collection.",
            ]
        elif "16MB" in pain:
            opt, recs = "reference", [
                "Move large nested arrays to a separate collection referenced by id.",
            ]
        elif "time-series" in pain:
            opt, recs = "convert_time_series", [
                "Convert to a MongoDB time-series collection using ts as timeField and device_id as metaField.",
            ]
        else:
            opt, recs = "computed_pattern", [
                "Maintain pre-computed aggregates to avoid recomputing on hot reads.",
            ]
        return {
            "instruction": f"Recommend schema changes to address pain points in {scenario['name']}. {deployment_text}",
            "input": f"pain_points: {pain}",
            "output": {
                "tool_use": "optimize_schema_design",
                "parameters": {
                    "collection": list(scenario["collections"].keys())[0],
                    "current_schema": scenario["collections"][list(scenario["collections"].keys())[0]]["fields"],
                    "optimization_type": opt,
                    "recommendations": recs,
                },
                "explanation": f"Pattern '{opt}' targets the listed pain points.",
            },
            "tags": ["schema", opt],
        }

    # pooling
    conc = max(50, scenario["workload"]["qps"] // 10)
    return {
        "instruction": f"Tune the driver connection pool for {scenario['name']}. {deployment_text}",
        "input": f"qps: {scenario['workload']['qps']}",
        "output": {
            "tool_use": "suggest_connection_pooling",
            "parameters": {
                "concurrency_level": conc,
                "workload_type": "transactional" if workload == "mixed" else "analytical" if workload == "read_heavy" else "transactional",
                "pool_config": {
                    "minPoolSize": max(5, conc // 50),
                    "maxPoolSize": max(50, conc // 5),
                    "maxIdleTimeMS": 60_000,
                    "waitQueueTimeoutMS": 5_000,
                    "connectTimeoutMS": 10_000,
                    "socketTimeoutMS": 30_000,
                },
                "rationale": "Pool sized from observed qps; conservative timeouts surface backpressure quickly.",
            },
            "explanation": "Pool tuned for the deployment's observed concurrency.",
        },
        "tags": ["pooling", "scenario"],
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
        model_type="optimizer",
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
