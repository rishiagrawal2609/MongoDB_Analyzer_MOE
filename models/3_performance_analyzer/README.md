# Model 3 - Query Performance Analyzer

Fine-tuned Qwen2.5 (~32B class) that takes an `explain('executionStats')`
output (or a profiler entry) and returns a diagnosis with concrete fixes.

## Tools

| Tool | Purpose |
|------|---------|
| `analyze_query_execution_plan` | Identify the dominant problem in an `explain()` plan. |
| `identify_missing_indexes` | Recommend indexes when scanned-vs-returned ratio is bad. |
| `detect_aggregation_bottlenecks` | Locate the slow stage(s) in a pipeline. |
| `recommend_query_rewrite` | Suggest a faster alternative formulation. |

Schemas in [`src/tool_definitions.py`](src/tool_definitions.py).

## Generate training data

```bash
python models/3_performance_analyzer/data/generate_data.py --n 8000
```

## Fine-tune

```bash
# CUDA
python models/3_performance_analyzer/src/finetune.py \
    --config models/3_performance_analyzer/training_config.yaml

# Apple Silicon
python models/3_performance_analyzer/src/finetune.py \
    --config        models/3_performance_analyzer/training_config.mps.yaml \
    --base-config   config/qwen_base_config.mps.yaml \
    --shared-config config/training_params.mps.yaml
```
