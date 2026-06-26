# Evaluation scripts

`eval.sh` reproduces the held-out evaluation for the three Mixture-of-SLM
models and prints an accuracy summary. Results are written to
`logs/eval_<model>.json` (the `logs/` directory is gitignored).

## Quick start

```bash
# Score all three fine-tuned adapters via real generation (100 rows each)
scripts/eval.sh

# A single model
scripts/eval.sh query_translator

# Fast schema self-check of the gold eval data -- no model load, no GPU
scripts/eval.sh --self-check
```

Model keys: `query_translator`, `optimizer`, `performance_analyzer`.

## What it does

- **Inference mode** (default): loads each model's LoRA adapter from
  `models/<n>_<name>/checkpoints_fast` on top of the Qwen base model,
  generates a tool call for every eval row, and scores it.
- **Self-check mode** (`--self-check`): validates the gold tool-calls in the
  eval set against each tool's JSON schema. Should always be 100%.

## Metrics

| Metric | Meaning |
|---|---|
| `tool_call_validity` | emits a parseable, schema-valid `<tool_call>` |
| `name_accuracy` | picks the correct tool name (**this is the headline accuracy**) |
| `param_key_overlap` | Jaccard similarity of predicted vs. gold argument keys |
| `param_value_exact` | full argument-value JSON matches exactly (strict) |

## Environment overrides

| Variable | Default | Purpose |
|---|---|---|
| `MAX_EXAMPLES` | `100` | eval rows scored per model |
| `BASE_MODEL` | `Qwen/Qwen2.5-0.5B-Instruct` | HF base model id |
| `PYTHON` | repo `.venv`, else `python3` | interpreter |

```bash
# Full eval set, all rows
MAX_EXAMPLES=800 scripts/eval.sh
```
