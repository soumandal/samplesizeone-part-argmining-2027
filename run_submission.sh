#!/bin/bash
# Runs the submission pipeline on the three official test sets, merges the predictions and scores them.
# Run download_assets.sh first. Resumable: if it stops, run it again.
set -euo pipefail
cd "$(dirname "$0")"
export VLLM_USE_FLASHINFER_SAMPLER=0
for n in 1 2 3; do
  python3 -I frozen_pipeline/run.py --in data/argpart/data/part_test_set_${n}_1k.jsonl --out_dir results/submission/set$n "$@"
done
python3 -I make_submission.py
for n in 1 2 3; do
  echo "== test set $n"
  python3 -I frozen_pipeline/score.py results/submission/set$n/preds.jsonl data/argpart/data/part_test_set_${n}_1k.jsonl
done
