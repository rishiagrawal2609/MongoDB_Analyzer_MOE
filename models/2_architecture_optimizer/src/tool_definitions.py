"""Tool schemas for the architecture-optimizer model."""

from __future__ import annotations

from typing import Any


TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "analyze_indexing_strategy",
            "description": (
                "Review the current set of indexes against the workload "
                "and produce concrete index add/remove/modify suggestions."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "collection": {"type": "string"},
                    "current_indexes": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "List of existing indexes as MongoDB key specs.",
                    },
                    "workload_pattern": {
                        "type": "string",
                        "enum": ["read_heavy", "write_heavy", "mixed", "analytical"],
                    },
                    "suggestions": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "action": {
                                    "type": "string",
                                    "enum": ["create", "drop", "modify", "make_partial", "make_compound"],
                                },
                                "spec": {"type": "object"},
                                "reason": {"type": "string"},
                            },
                            "required": ["action", "spec", "reason"],
                        },
                    },
                },
                "required": ["collection", "current_indexes", "workload_pattern", "suggestions"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recommend_sharding_key",
            "description": (
                "Recommend a shard key for a collection. Consider "
                "cardinality, write distribution and the dominant query "
                "shape."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "collection": {"type": "string"},
                    "data_distribution": {"type": "string"},
                    "growth_pattern": {
                        "type": "string",
                        "enum": ["monotonic", "uniform", "skewed"],
                    },
                    "access_pattern": {
                        "type": "string",
                        "enum": ["targeted", "scatter_gather", "range_scan"],
                    },
                    "shard_key": {
                        "type": "object",
                        "description": "Suggested shard key spec, e.g. {'user_id': 'hashed'}.",
                    },
                    "rationale": {"type": "string"},
                },
                "required": ["collection", "growth_pattern", "access_pattern", "shard_key", "rationale"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "optimize_schema_design",
            "description": (
                "Suggest schema-level changes: embed vs reference, "
                "extract subdocuments, introduce a bucketed time-series "
                "collection, add JSON-schema validation, etc."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "collection": {"type": "string"},
                    "current_schema": {"type": "object"},
                    "optimization_type": {
                        "type": "string",
                        "enum": [
                            "embed",
                            "reference",
                            "bucket_pattern",
                            "extended_reference",
                            "computed_pattern",
                            "schema_versioning",
                            "convert_time_series",
                        ],
                    },
                    "recommendations": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": ["collection", "optimization_type", "recommendations"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "suggest_connection_pooling",
            "description": (
                "Recommend driver-side connection-pool tuning given the "
                "concurrency level and workload type."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "concurrency_level": {"type": "integer"},
                    "workload_type": {
                        "type": "string",
                        "enum": ["transactional", "analytical", "mixed", "serverless"],
                    },
                    "pool_config": {
                        "type": "object",
                        "properties": {
                            "minPoolSize": {"type": "integer"},
                            "maxPoolSize": {"type": "integer"},
                            "maxIdleTimeMS": {"type": "integer"},
                            "waitQueueTimeoutMS": {"type": "integer"},
                            "connectTimeoutMS": {"type": "integer"},
                            "socketTimeoutMS": {"type": "integer"},
                        },
                    },
                    "rationale": {"type": "string"},
                },
                "required": ["concurrency_level", "workload_type", "pool_config", "rationale"],
            },
        },
    },
]
