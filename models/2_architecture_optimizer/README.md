# Model 2 - Architecture Optimizer

Fine-tuned Qwen2.5 (~32B class) that **reviews a deployed MongoDB
architecture** and recommends optimizations across indexing, sharding,
schema design and connection pooling.

## Tools

| Tool | Purpose |
|------|---------|
| `analyze_indexing_strategy` | Recommend index additions / removals for the workload. |
| `recommend_sharding_key` | Pick a shard key based on data distribution + access pattern. |
| `optimize_schema_design` | Suggest embedding-vs-referencing changes. |
| `suggest_connection_pooling` | Tune the driver-level connection pool. |

Schemas live in [`src/tool_definitions.py`](src/tool_definitions.py).

## Generate training data

```bash
python models/2_architecture_optimizer/data/generate_data.py --n 8000
```

## Fine-tune

```bash
# CUDA
python models/2_architecture_optimizer/src/finetune.py \
    --config models/2_architecture_optimizer/training_config.yaml

# Apple Silicon
python models/2_architecture_optimizer/src/finetune.py \
    --config        models/2_architecture_optimizer/training_config.mps.yaml \
    --base-config   config/qwen_base_config.mps.yaml \
    --shared-config config/training_params.mps.yaml
```
