# MongoDB Mixture of SLM

A monorepo of three specialized small language models (SLMs) fine-tuned from
**Qwen2.5-35B** for MongoDB-related tasks. Each model is trained with
**LoRA adapters** (memory efficient) and uses **native Qwen tool-calling**.

## The Three Models

| # | Directory | Purpose |
|---|-----------|---------|
| 1 | `models/1_query_translator/` | Convert English problem statements to MongoDB query language (`find` + aggregation pipelines). |
| 2 | `models/2_architecture_optimizer/` | Suggest optimizations for a deployed MongoDB architecture (indexes, sharding, schema, connection pooling). |
| 3 | `models/3_performance_analyzer/` | Analyze MongoDB query performance (`explain()` plans, profiler output, aggregation bottlenecks). |

## Project Structure

```
mongodb-mixture-of-slm/
├── config/                          # Shared configs (base model + training params)
├── models/
│   ├── 1_query_translator/
│   ├── 2_architecture_optimizer/
│   └── 3_performance_analyzer/
├── shared/
│   ├── data_generation/             # Hybrid (real + synthetic) data generators
│   ├── tool_calling_formats.py      # Native Qwen tool-use format helpers
│   └── utils.py
├── evaluation/                      # Per-model evaluation scripts + metrics
├── notebooks/
├── requirements.txt
├── plan.md                          # Detailed plan
└── README.md
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate training data (large scale, ~8k samples per model)

```bash
python models/1_query_translator/data/generate_data.py
python models/2_architecture_optimizer/data/generate_data.py
python models/3_performance_analyzer/data/generate_data.py
```

### 3. Fine-tune a model with LoRA

```bash
# Query translator
python models/1_query_translator/src/finetune.py \
    --config models/1_query_translator/training_config.yaml

# Architecture optimizer
python models/2_architecture_optimizer/src/finetune.py \
    --config models/2_architecture_optimizer/training_config.yaml

# Performance analyzer
python models/3_performance_analyzer/src/finetune.py \
    --config models/3_performance_analyzer/training_config.yaml
```

Each script trains a LoRA adapter on top of `Qwen/Qwen2.5-32B` (the closest
open-weight Qwen 2.5 model in the 30B-class; swap to any compatible Qwen
checkpoint via `config/qwen_base_config.yaml`).

### 4. Evaluate

```bash
python evaluation/eval_query_translator.py
python evaluation/eval_optimizer.py
python evaluation/eval_performance_analyzer.py
```

## Tool Calling

All three models are trained to emit **native Qwen tool-use messages**:

```
<tool_call>
{"name": "<function_name>", "arguments": {...}}
</tool_call>
```

The exact tool schemas live in each model's `src/tool_definitions.py`.

See [`plan.md`](plan.md) for full architectural details, training-data
strategy, and success criteria.

## Hardware Notes

- LoRA fine-tuning of a ~32B model needs ~2x A100 80GB or 1x H100 80GB with
  4-bit quantization (`bitsandbytes`).
- Inference fits on a single 24GB GPU with 4-bit loading.
- For local experimentation you can swap the base model to `Qwen/Qwen2.5-7B`
  in `config/qwen_base_config.yaml` without changing any other code.

## Apple Silicon (M1 / M2 / M3 / M4) Support

The repo runs end-to-end on Apple Silicon via Metal Performance Shaders
(MPS). The runtime auto-detects the backend
([`shared/device.py`](shared/device.py)) and disables CUDA-only options
(`bitsandbytes` 4-bit weights, `paged_adamw_8bit`, `bf16`) without you
needing to touch any code.

### 1. Install (Mac path)

```bash
pip install -r requirements.txt
```

`bitsandbytes` is **not** in the default requirements; it's CUDA-only and
lives in [`requirements-cuda.txt`](requirements-cuda.txt) for NVIDIA boxes.

### 2. Pick a Mac-friendly base model

A ~32B Qwen will not fit in unified memory on any practical Mac. The
provided MPS configs default to `Qwen/Qwen2.5-3B`. If you have an M2/M3
Ultra/Max with 64GB+ unified memory, edit
[`config/qwen_base_config.mps.yaml`](config/qwen_base_config.mps.yaml)
and set `model_name` to a 7B variant.

### 3. Fine-tune

```bash
# Query translator on Apple Silicon
python models/1_query_translator/src/finetune.py \
    --config        models/1_query_translator/training_config.mps.yaml \
    --base-config   config/qwen_base_config.mps.yaml \
    --shared-config config/training_params.mps.yaml
```

The same pattern applies to the architecture-optimizer and
performance-analyzer models.

What the MPS path changes for you automatically:

| Setting              | CUDA default       | Apple Silicon (auto) |
|----------------------|--------------------|----------------------|
| Base model           | `Qwen2.5-32B`      | `Qwen2.5-3B`         |
| Quantization         | 4-bit (NF4)        | none (fp16 weights)  |
| Optimizer            | `paged_adamw_8bit` | `adamw_torch`        |
| Mixed precision      | `bf16=True`        | `fp16=True`          |
| Per-device batch     | 4                  | 1                    |
| Grad accumulation    | 4                  | 16                   |
| Max seq length       | 2048               | 1024                 |
| Gradient checkpoint  | on                 | off (autograd gaps)  |
| LoRA rank            | 64                 | 16                   |

### 4. Inference

```bash
python -m shared.ensemble "How do I find products with stock < 5?"
```

The ensemble auto-selects the right LoRA adapter and uses the right
device (`cuda` / `mps` / `cpu`).

### Troubleshooting

- **"Operator aten::… is not currently implemented for the MPS device"** -
  set `PYTORCH_ENABLE_MPS_FALLBACK=1` to fall back to CPU for the
  unsupported op:
  ```bash
  PYTORCH_ENABLE_MPS_FALLBACK=1 python models/1_query_translator/src/finetune.py ...
  ```
- **Out of memory** - decrease `max_seq_length` (e.g. 512) and / or
  switch to a 1.5B base model.
- **Slow training** - MPS LoRA throughput on a 3B model is ~10-30
  tokens/sec on M2 Pro; expect a few hours per epoch on 7,200 rows.
