#!/usr/bin/env bash
#
# Run held-out evaluation for the Mixture-of-SLM models and print accuracy.
#
# Each model is scored by loading its fine-tuned LoRA adapter
# (models/<n>_<name>/checkpoints_fast) on top of the Qwen base model and
# running real generation over the eval set. Metrics are written to
# logs/eval_<model>.json and summarised at the end.
#
# Usage:
#   scripts/eval.sh                      # inference-eval all three models
#   scripts/eval.sh query_translator     # eval a single model
#   scripts/eval.sh optimizer performance_analyzer
#   scripts/eval.sh --self-check         # fast schema self-check (no model load)
#
# Environment overrides:
#   MAX_EXAMPLES=200   number of eval rows to score per model (default 100)
#   BASE_MODEL=...     HF base model id (default from the adapter config)
#   PYTHON=...         python interpreter (default: repo .venv, else python3)
#
# Compatible with bash 3.2 (the macOS system bash) -- no associative arrays.
#
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# Pick an interpreter: explicit $PYTHON, then the repo venv, then python3.
if [ -n "${PYTHON:-}" ]; then
  PY="$PYTHON"
elif [ -x "$REPO_ROOT/.venv/bin/python" ]; then
  PY="$REPO_ROOT/.venv/bin/python"
else
  PY="python3"
fi

MAX_EXAMPLES="${MAX_EXAMPLES:-100}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"

ALL_MODELS="query_translator optimizer performance_analyzer"

# Map a model key to its eval script (prints to stdout, empty if unknown).
eval_script_for() {
  case "$1" in
    query_translator)     echo "evaluation/eval_query_translator.py" ;;
    optimizer)            echo "evaluation/eval_optimizer.py" ;;
    performance_analyzer) echo "evaluation/eval_performance_analyzer.py" ;;
    *)                    echo "" ;;
  esac
}

# Map a model key to its fine-tuned adapter directory.
checkpoint_for() {
  case "$1" in
    query_translator)     echo "models/1_query_translator/checkpoints_fast" ;;
    optimizer)            echo "models/2_architecture_optimizer/checkpoints_fast" ;;
    performance_analyzer) echo "models/3_performance_analyzer/checkpoints_fast" ;;
    *)                    echo "" ;;
  esac
}

SELF_CHECK=0
SELECTED=""
for arg in "$@"; do
  case "$arg" in
    --self-check) SELF_CHECK=1 ;;
    -h|--help) sed -n '2,19p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *)
      if [ -z "$(eval_script_for "$arg")" ]; then
        echo "error: unknown model '$arg' (choose from: $ALL_MODELS)" >&2
        exit 2
      fi
      SELECTED="$SELECTED $arg"
      ;;
  esac
done
[ -z "$SELECTED" ] && SELECTED="$ALL_MODELS"

mkdir -p logs

echo "interpreter : "$PY""
"$PY" --version
if [ "$SELF_CHECK" -eq 0 ]; then
  echo "base model  : $BASE_MODEL"
  echo "max examples: $MAX_EXAMPLES"
fi
echo "models      :$SELECTED"
echo

for key in $SELECTED; do
  script="$(eval_script_for "$key")"
  ckpt="$(checkpoint_for "$key")"
  out="logs/eval_${key}.json"
  echo "==================================================================="
  if [ "$SELF_CHECK" -eq 1 ]; then
    echo ">> self-check  $key"
    "$PY" "$script" | tee "$out"
  else
    echo ">> inference   $key  (adapter: $ckpt)"
    if [ ! -f "$ckpt/adapter_model.safetensors" ]; then
      echo "   skipped: no trained adapter at $ckpt" | tee "$out"
      continue
    fi
    "$PY" "$script" \
      --base-model "$BASE_MODEL" \
      --checkpoint "$ckpt" \
      --max-examples "$MAX_EXAMPLES" | tee "$out"
  fi
  echo
done

echo "==================================================================="
echo "Summary (accuracy = name_accuracy):"
"$PY" - $SELECTED <<'PY'
import json, sys
keys = sys.argv[1:]
hdr = f"{'model':<22} {'n':>5} {'validity':>9} {'name_acc':>9} {'key_ovlp':>9} {'val_exact':>10}"
print(hdr)
print("-" * len(hdr))
for k in keys:
    try:
        with open(f"logs/eval_{k}.json") as f:
            m = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        print(f"{k:<22} {'(no result)':>5}")
        continue
    print(f"{k:<22} {m['n']:>5} "
          f"{m['tool_call_validity']:>9.2%} {m['name_accuracy']:>9.2%} "
          f"{m['param_key_overlap']:>9.2%} {m['param_value_exact']:>10.2%}")
PY
