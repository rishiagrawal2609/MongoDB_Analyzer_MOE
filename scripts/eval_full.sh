#!/usr/bin/env bash
#
# Run the FULL 800-sample held-out evaluation (real generation) and print
# the accuracy summary. Thin wrapper around scripts/eval.sh that pins
# MAX_EXAMPLES=800.
#
# Usage:
#   scripts/eval_full.sh                       # all three models, 800 rows each
#   scripts/eval_full.sh performance_analyzer  # a single model
#   scripts/eval_full.sh optimizer performance_analyzer
#
# Each model's metrics are written to logs/eval_<model>.json and the combined
# run log to logs/eval_full_run.log.
#
# This is a long run (2400 generations on MPS ~ 45-60 min). To survive the
# terminal closing / disconnects, launch it detached:
#
#   nohup scripts/eval_full.sh > logs/eval_full_run.log 2>&1 &
#   tail -f logs/eval_full_run.log     # watch progress
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MAX_EXAMPLES=800

exec "$SCRIPT_DIR/eval.sh" "$@"
