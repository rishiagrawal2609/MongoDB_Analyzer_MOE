"""Realistic MongoDB scenarios.

These mimic the kind of schemas, indexes and workload profiles you'd find
in MongoDB's official documentation (https://www.mongodb.com/docs) and
common production deployments. They are used both as a source of
*content* for synthetic generators and as ready-made deployment
descriptions for the architecture-optimizer / performance-analyzer
training data.

Every scenario provides:

    - ``name``        - short identifier
    - ``domain``      - high-level category (e-commerce, iot, cms, analytics, social)
    - ``collections`` - dict of collection_name -> schema description
    - ``workload``    - read/write mix and notable access patterns
    - ``indexes``     - existing indexes per collection
    - ``pain_points`` - common known anti-patterns that the optimizer/analyzer should detect
"""

from __future__ import annotations

from typing import Any


SCENARIOS: dict[str, dict[str, Any]] = {
    # --------------------------------------------------------------- #
    "ecommerce_orders": {
        "name": "ecommerce_orders",
        "domain": "e-commerce",
        "collections": {
            "users": {
                "fields": {
                    "_id": "ObjectId",
                    "email": "string (unique)",
                    "name": "string",
                    "address": {"city": "string", "country": "string", "zip": "string"},
                    "created_at": "date",
                    "loyalty_tier": "string (bronze|silver|gold|platinum)",
                },
            },
            "products": {
                "fields": {
                    "_id": "ObjectId",
                    "sku": "string (unique)",
                    "name": "string",
                    "price": "decimal",
                    "category": "string",
                    "tags": "array<string>",
                    "stock": "int",
                    "ratings": "array<{user_id, score, comment}>",
                },
            },
            "orders": {
                "fields": {
                    "_id": "ObjectId",
                    "user_id": "ObjectId",
                    "items": "array<{sku, qty, price}>",
                    "total": "decimal",
                    "status": "string (pending|paid|shipped|delivered|cancelled)",
                    "created_at": "date",
                    "shipped_at": "date|null",
                },
            },
        },
        "workload": {
            "read_write_ratio": "80/20",
            "hot_queries": [
                "orders by user_id sorted by created_at desc",
                "products by category and price range",
                "top-selling products in last 30 days",
            ],
            "qps": 1200,
            "size_gb": 220,
        },
        "indexes": {
            "users": [{"email": 1}],
            "products": [{"sku": 1}, {"category": 1}],
            "orders": [{"user_id": 1}, {"created_at": -1}],
        },
        "pain_points": [
            "no compound index on (user_id, created_at) -> slow user order history",
            "ratings array unbounded -> documents can exceed 16MB",
            "no index on orders.status -> frequent COLLSCAN for fulfilment dashboards",
        ],
    },
    # --------------------------------------------------------------- #
    "iot_telemetry": {
        "name": "iot_telemetry",
        "domain": "iot",
        "collections": {
            "devices": {
                "fields": {
                    "_id": "string (device serial)",
                    "model": "string",
                    "firmware": "string",
                    "owner_id": "ObjectId",
                    "last_seen": "date",
                },
            },
            "telemetry": {
                "fields": {
                    "_id": "ObjectId",
                    "device_id": "string",
                    "ts": "date",
                    "metrics": {"temp": "double", "humidity": "double", "battery": "int"},
                    "location": {"type": "Point", "coordinates": "[lng, lat]"},
                },
                "type": "time-series",
                "time_field": "ts",
                "meta_field": "device_id",
            },
        },
        "workload": {
            "read_write_ratio": "10/90",
            "hot_queries": [
                "latest telemetry for a device",
                "metric aggregations per device per hour",
                "geo-near queries to find devices in a region",
            ],
            "qps": 8500,
            "size_gb": 1800,
        },
        "indexes": {
            "devices": [{"owner_id": 1}],
            "telemetry": [{"device_id": 1, "ts": -1}, {"location": "2dsphere"}],
        },
        "pain_points": [
            "non-time-series collection used for telemetry -> high storage cost",
            "no TTL index -> unbounded growth on telemetry",
            "missing compound index on (device_id, ts) for older deployments",
        ],
    },
    # --------------------------------------------------------------- #
    "cms_articles": {
        "name": "cms_articles",
        "domain": "cms",
        "collections": {
            "authors": {
                "fields": {"_id": "ObjectId", "name": "string", "bio": "string"},
            },
            "articles": {
                "fields": {
                    "_id": "ObjectId",
                    "title": "string",
                    "slug": "string (unique)",
                    "author_id": "ObjectId",
                    "tags": "array<string>",
                    "body": "string",
                    "published_at": "date",
                    "view_count": "int",
                },
            },
            "comments": {
                "fields": {
                    "_id": "ObjectId",
                    "article_id": "ObjectId",
                    "author_id": "ObjectId",
                    "body": "string",
                    "parent_comment_id": "ObjectId|null",
                    "created_at": "date",
                },
            },
        },
        "workload": {
            "read_write_ratio": "95/5",
            "hot_queries": [
                "article by slug",
                "latest articles by tag",
                "comment tree for an article",
                "full-text search on title/body",
            ],
            "qps": 600,
            "size_gb": 35,
        },
        "indexes": {
            "articles": [{"slug": 1}, {"published_at": -1}, {"tags": 1}],
            "comments": [{"article_id": 1, "created_at": -1}],
        },
        "pain_points": [
            "no Atlas Search / text index -> regex on body is slow",
            "comment threading via parent_comment_id requires recursive $graphLookup",
            "view_count updated synchronously -> write contention on hot articles",
        ],
    },
    # --------------------------------------------------------------- #
    "analytics_events": {
        "name": "analytics_events",
        "domain": "analytics",
        "collections": {
            "events": {
                "fields": {
                    "_id": "ObjectId",
                    "user_id": "ObjectId",
                    "session_id": "string",
                    "event_type": "string",
                    "properties": "object",
                    "ts": "date",
                },
            },
            "sessions": {
                "fields": {
                    "_id": "string",
                    "user_id": "ObjectId",
                    "started_at": "date",
                    "ended_at": "date",
                    "device": "object",
                },
            },
        },
        "workload": {
            "read_write_ratio": "30/70",
            "hot_queries": [
                "funnel aggregations across event_type",
                "DAU / MAU rollups",
                "top events for a user in a session",
            ],
            "qps": 4500,
            "size_gb": 950,
        },
        "indexes": {
            "events": [{"user_id": 1, "ts": -1}, {"event_type": 1, "ts": -1}],
            "sessions": [{"user_id": 1, "started_at": -1}],
        },
        "pain_points": [
            "monolithic events collection without sharding -> hot shard on user_id",
            "aggregation pipelines do not project early -> excessive memory use",
            "missing time-series collection for events stream",
        ],
    },
    # --------------------------------------------------------------- #
    "social_feed": {
        "name": "social_feed",
        "domain": "social",
        "collections": {
            "users": {
                "fields": {
                    "_id": "ObjectId",
                    "handle": "string (unique)",
                    "followers_count": "int",
                    "following": "array<ObjectId>",
                },
            },
            "posts": {
                "fields": {
                    "_id": "ObjectId",
                    "author_id": "ObjectId",
                    "body": "string",
                    "likes": "int",
                    "created_at": "date",
                    "tags": "array<string>",
                },
            },
            "feed_cache": {
                "fields": {
                    "_id": "ObjectId",
                    "user_id": "ObjectId",
                    "post_ids": "array<ObjectId>",
                    "updated_at": "date",
                },
            },
        },
        "workload": {
            "read_write_ratio": "85/15",
            "hot_queries": [
                "feed for a user",
                "posts by tag in last 24h",
                "trending posts by likes",
            ],
            "qps": 9500,
            "size_gb": 410,
        },
        "indexes": {
            "users": [{"handle": 1}],
            "posts": [{"author_id": 1, "created_at": -1}, {"tags": 1, "created_at": -1}],
            "feed_cache": [{"user_id": 1}],
        },
        "pain_points": [
            "users.following unbounded array -> document rewrites on every follow",
            "no shard key on posts -> jumbo chunks on celebrity authors",
            "feed_cache.post_ids unbounded array can exceed 16MB",
        ],
    },
}


def list_scenarios() -> list[str]:
    """Return all scenario keys."""
    return list(SCENARIOS.keys())


def get_scenario(name: str) -> dict[str, Any]:
    """Return one scenario by name; raises if unknown."""
    return SCENARIOS[name]


def all_collections() -> list[tuple[str, str, dict[str, Any]]]:
    """Flatten scenarios to (scenario, collection, schema) triples."""
    out: list[tuple[str, str, dict[str, Any]]] = []
    for sc in SCENARIOS.values():
        for col, spec in sc["collections"].items():
            out.append((sc["name"], col, spec))
    return out
