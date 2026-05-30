"""Tool schemas for the query-translator model (native Qwen format).

Each entry follows the OpenAI/Qwen ``{"type": "function", "function": ...}``
shape. The model is fine-tuned to emit one tool call per response,
wrapped in ``<tool_call>...</tool_call>`` delimiters.
"""

from __future__ import annotations

from typing import Any


TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "generate_find_query",
            "description": (
                "Build a MongoDB find() query for the requested collection. "
                "Use this for single-collection retrievals where the user "
                "wants raw documents (optionally projected, sorted, "
                "limited)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "collection": {
                        "type": "string",
                        "description": "Collection name (e.g. 'orders', 'products').",
                    },
                    "filter": {
                        "type": "object",
                        "description": (
                            "MongoDB query document. May use any standard "
                            "operator: $eq, $gt, $lt, $in, $regex, $and, "
                            "$or, $exists, $elemMatch, etc."
                        ),
                    },
                    "projection": {
                        "type": "object",
                        "description": "Projection document. Empty {} means return all fields.",
                    },
                    "sort": {
                        "type": "object",
                        "description": "Sort spec, e.g. {'created_at': -1}. Empty {} = unsorted.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum documents to return; 0 = unbounded.",
                    },
                },
                "required": ["collection", "filter"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_aggregation_pipeline",
            "description": (
                "Build a MongoDB aggregation pipeline. Use this whenever "
                "the request involves grouping, joining ($lookup), "
                "transforming, faceting or computing derived fields."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "collection": {
                        "type": "string",
                        "description": "Collection the pipeline runs against.",
                    },
                    "stages": {
                        "type": "array",
                        "description": (
                            "Ordered array of pipeline stage objects. "
                            "Common stages: $match, $project, $group, "
                            "$sort, $limit, $skip, $unwind, $lookup, "
                            "$addFields, $facet, $bucket."
                        ),
                        "items": {"type": "object"},
                    },
                },
                "required": ["collection", "stages"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "suggest_indexing_for_query",
            "description": (
                "Recommend an index that would make the query efficient. "
                "Used when the user explicitly asks how to make a query "
                "fast or when the model decides indexing is the dominant "
                "answer."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "collection": {"type": "string"},
                    "fields": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "direction": {"type": "integer", "enum": [-1, 1]},
                            },
                            "required": ["name", "direction"],
                        },
                    },
                    "indexType": {
                        "type": "string",
                        "enum": ["single", "compound", "multikey", "text", "geo", "wildcard"],
                    },
                    "rationale": {"type": "string"},
                },
                "required": ["collection", "fields", "indexType"],
            },
        },
    },
]
