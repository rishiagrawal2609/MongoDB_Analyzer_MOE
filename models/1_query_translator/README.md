# Model 1 - Query Translator

Fine-tuned Qwen2.5 (~32B class) that converts **natural-language problem
statements** into **MongoDB queries** -- either `find()` calls or
aggregation pipelines.

## Tools the model is taught to call

| Tool | Purpose |
|------|---------|
| `generate_find_query` | Build a `db.collection.find(filter, projection)` with optional sort/limit. |
| `generate_aggregation_pipeline` | Build a multi-stage aggregation pipeline. |
| `suggest_indexing_for_query` | Suggest an index to make the query efficient. |

The full JSON schema for every tool lives in
[`src/tool_definitions.py`](src/tool_definitions.py).

## Generate training data

```bash
python models/1_query_translator/data/generate_data.py --n 8000
```

Outputs:

- `data/raw/dataset.jsonl`        - all generated examples
- `data/processed/train.jsonl`    - 90% (LoRA training)
- `data/processed/eval.jsonl`     - 10% held out for evaluation

## Fine-tune

```bash
# CUDA (Qwen2.5-32B + 4-bit + LoRA)
python models/1_query_translator/src/finetune.py \
    --config models/1_query_translator/training_config.yaml

# Apple Silicon (Qwen2.5-3B on MPS, no bitsandbytes)
python models/1_query_translator/src/finetune.py \
    --config        models/1_query_translator/training_config.mps.yaml \
    --base-config   config/qwen_base_config.mps.yaml \
    --shared-config config/training_params.mps.yaml
```

On CUDA the script loads `Qwen/Qwen2.5-32B` in 4-bit and attaches a rank-64
LoRA. On Apple Silicon it auto-skips bitsandbytes, picks fp16 + adamw_torch,
and defaults to a 3B base model that fits in unified memory.
