"""Hybrid (synthetic + realistic) data generation for the three SLMs."""

from .mongodb_scenarios import SCENARIOS, get_scenario, list_scenarios
from .synthetic_templates import (
    OPERATORS,
    AGGREGATION_STAGES,
    sample_filter,
    sample_aggregation_pipeline,
)

__all__ = [
    "SCENARIOS",
    "get_scenario",
    "list_scenarios",
    "OPERATORS",
    "AGGREGATION_STAGES",
    "sample_filter",
    "sample_aggregation_pipeline",
]
