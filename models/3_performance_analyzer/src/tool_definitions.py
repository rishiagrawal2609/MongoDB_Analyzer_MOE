"""Tool schemas for the performance-analyzer model."""

from __future__ import annotations

from typing import Any


TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "analyze_query_execution_plan",
            "description": (
                "Diagnose an explain('executionStats') output and return "
                "the most important issues + suggested fixes."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "execution_stats": {
                        "type": "object",
                        "description": "The relevant fields from explain.executionStats",
                    },
                    "issues_found": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "fixes": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "severity": {
                        "type": "string",
                        "enum": ["low", "medium", "high", "critical"],
                    },
                },
                "required": ["execution_stats", "issues_found", "fixes", "severity"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "identify_missing_indexes",
            "description": (
                "Recommend index(es) to add when the executed plan shows "
                "an unusually high ratio of totalDocsExamined to nReturned "
                "or a COLLSCAN."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "scanned_objects": {"type": "integer"},
                    "returned_objects": {"type": "integer"},
                    "recommended_indexes": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "spec": {"type": "object"},
                                "kind": {
                                    "type": "string",
                                    "enum": ["single", "compound", "partial", "hashed", "wildcard", "text", "geo"],
                                },
                                "rationale": {"type": "string"},
                            },
                            "required": ["spec", "kind", "rationale"],
                        },
                    },
                },
                "required": ["scanned_objects", "returned_objects", "recommended_indexes"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "detect_aggregation_bottlenecks",
            "description": (
                "Pinpoint the slow stage(s) in an aggregation pipeline "
                "and propose a reordering or restructuring."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pipeline": {"type": "array", "items": {"type": "object"}},
                    "bottleneck_stages": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "stage_index": {"type": "integer"},
                                "operator": {"type": "string"},
                                "issue": {"type": "string"},
                            },
                            "required": ["stage_index", "operator", "issue"],
                        },
                    },
                    "optimization": {"type": "string"},
                },
                "required": ["pipeline", "bottleneck_stages", "optimization"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recommend_query_rewrite",
            "description": (
                "Propose an alternative query formulation that should run "
                "significantly faster."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "original_query": {"type": "object"},
                    "alternative_query": {"type": "object"},
                    "expected_gain_percent": {"type": "integer"},
                    "reason": {"type": "string"},
                },
                "required": ["original_query", "alternative_query", "reason"],
            },
        },
    },
]
