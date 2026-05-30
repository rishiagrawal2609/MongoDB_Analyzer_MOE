# MongoDB Mixture of SLM Fine-tuning Architecture

## Overview

Build a monorepo with **3 specialized fine-tuned Qwen 35B models** for MongoDB
tasks: query translation, architecture optimization, and query performance
analysis. Each model uses **native Qwen tool-calling**, **LoRA adapters**, and
**hybrid synthetic + realistic training data** (~8,000 examples per model).

## Project Structure

```
mongodb-mixture-of-slm/
├── README.md
├── plan.md                          # This plan
├── requirements.txt                 # Python dependencies
├── config/
│   ├── qwen_base_config.yaml        # Shared Qwen 35B config
│   └── training_params.yaml         # Shared LoRA + training hyperparameters
│
├── models/
│   ├── 1_query_translator/          # English -> MongoDB Query DSL
│   │   ├── README.md
│   │   ├── training_config.yaml
│   │   ├── data/
│   │   │   ├── raw/                 # Raw training data
│   │   │   ├── processed/           # Cleaned/formatted data
│   │   │   └── generate_data.py     # Data generation script
│   │   ├── src/
│   │   │   ├── dataset.py           # Dataset loading/preprocessing
│   │   │   ├── tool_definitions.py  # Native tool schema
│   │   │   └── finetune.py          # Fine-tuning with LoRA
│   │   └── checkpoints/
│   │
│   ├── 2_architecture_optimizer/    # MongoDB Architecture Optimization
│   │   └── ... (same shape)
│   │
│   └── 3_performance_analyzer/      # Query Performance Analysis
│       └── ... (same shape)
│
├── shared/
│   ├── data_generation/
│   │   ├── mongodb_scenarios.py     # Realistic MongoDB patterns
│   │   ├── synthetic_templates.py   # Template-based generation
│   │   └── hybrid_generator.py      # Combines both
│   ├── utils.py
│   └── tool_calling_formats.py      # Native Qwen tool-use format
│
├── evaluation/
│   ├── eval_query_translator.py
│   ├── eval_optimizer.py
│   ├── eval_performance_analyzer.py
│   └── metrics.py
│
└── notebooks/
    └── exploration.ipynb
```

## Model Specifications

### Base Model
- **Model:** Qwen2.5 ~35B class (`Qwen/Qwen2.5-32B` is the closest open-weight
  drop-in; configurable via `config/qwen_base_config.yaml`).
- **Fine-tuning:** LoRA adapters (rank=64, alpha=16, dropout=0.1).
- **Framework:** Hugging Face Transformers + PEFT.
- **Tool Calling:** Native Qwen `<tool_call>...</tool_call>` format.

---

## Model 1: Query Translator (English -> MongoDB DSL)

**Purpose:** Translate natural language requests into MongoDB `find` queries
or aggregation pipelines.

**Tools:**
- `generate_find_query(filter, projection, sort, limit)`
- `generate_aggregation_pipeline(stages)`
- `suggest_indexing_for_query(fields, indexType)`

**Training Data:** ~8,000 examples (60% synthetic templates, 40% realistic
scenarios across e-commerce, IoT, CMS, analytics).

---

## Model 2: Architecture Optimizer

**Purpose:** Analyze a deployed MongoDB architecture and recommend
optimizations.

**Tools:**
- `analyze_indexing_strategy(current_indexes, workload_pattern, suggestions)`
- `recommend_sharding_key(dataDistribution, growthPattern, accessPattern)`
- `optimize_schema_design(currentSchema, optimization_type, recommendations)`
- `suggest_connection_pooling(concurrency_level, workload_type, pool_config)`

**Training Data:** ~8,000 examples (deployment scenarios with anti-patterns +
real architecture challenges).

---

## Model 3: Performance Analyzer

**Purpose:** Diagnose MongoDB query performance from `explain()` and profiler
output.

**Tools:**
- `analyze_query_execution_plan(executionStats, issues_found, fixes)`
- `identify_missing_indexes(scannedObjects, returnedObjects, recommended_indexes)`
- `detect_aggregation_bottlenecks(pipeline, bottleneck_stages, optimization)`
- `recommend_query_rewrite(original_query, alternative_query, performance_gain)`

**Training Data:** ~8,000 examples (synthetic execution plans + realistic
profiler outputs).

---

## Shared Data Generation

`shared/data_generation/` provides three building blocks:

1. **`mongodb_scenarios.py`** -- realistic schemas, indexes and workload
   profiles for e-commerce, IoT, CMS, analytics.
2. **`synthetic_templates.py`** -- parameterised templates over MongoDB
   operators (`$gt`, `$in`, `$regex`, `$elemMatch`, `$lookup`, ...).
3. **`hybrid_generator.py`** -- combines both at a configurable ratio
   (default 60% synthetic / 40% realistic).

All generated examples follow this canonical structure:

```python
{
  "id": "<uuid>",
  "model_type": "query_translator | optimizer | analyzer",
  "instruction": "<user's natural language request>",
  "input": "<context-specific input>",
  "output": {
    "tool_use": "<function name>",
    "parameters": { ... },
    "explanation": "<reasoning>"
  },
  "difficulty": "beginner | intermediate | advanced",
  "domain": "e-commerce | iot | cms | analytics",
  "tags": [...]
}
```

---

## Fine-tuning Configuration

Defaults in `config/training_params.yaml`:

```yaml
num_train_epochs: 3
per_device_train_batch_size: 4
gradient_accumulation_steps: 4
learning_rate: 1e-4
lr_scheduler_type: cosine
warmup_steps: 100
weight_decay: 0.01
max_seq_length: 2048
load_in_4bit: true
lora_rank: 64
lora_alpha: 16
lora_dropout: 0.1
lora_target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
```

Each model's `training_config.yaml` overrides only what differs (epochs,
output dir, system prompt).

---

## Implementation Phases

1. **Setup & Infrastructure** -- monorepo layout, configs, shared modules.
2. **Data Generation** -- hybrid generators producing ~8,000 samples per
   model.
3. **Fine-tuning** -- LoRA training scripts per model.
4. **Evaluation** -- per-model evaluation harnesses (tool-call validity,
   schema match, BLEU/ROUGE for explanations).
5. **Integration** -- ensemble inference pipeline that routes a request to
   the right model based on intent.

---

## Success Criteria

- Each model emits syntactically valid tool-calls 95%+ of the time.
- Query translator produces executable MongoDB queries for held-out
  scenarios.
- Optimizer suggestions cover indexing, sharding, schema and pooling axes.
- Performance analyzer correctly identifies the dominant bottleneck on
  synthetic profiler data.
- Inference latency < 2s per request on a single H100/A100 with 4-bit
  loading.
