#!/bin/bash
# wd1 on Sudoku: official wd1 implementation (trainer wll_d1_neg) + shared-protocol patch, artifacts/baselines/wd1.
# Shared protocol: DGA's Sudoku rollout budget (45,568 rollouts); checkpoints every ~3k rollouts, each scored on the dev split
# by baselines/dev_watch.sh (runs/wd1_sudoku/dev_curve.jsonl); paper/select_checkpoints.py picks the test checkpoint.
# 2 GPUs as run (gradient accumulation 4 keeps the official global batch).
# usage: bash configs/baselines/wd1_sudoku.sh [GPUS=0,1] [PORT=29635]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
GPUS=${1:-0,1}; PORT=${2:-29635}
bash baselines/run_bl.sh wd1 sudoku "$GPUS" "$PORT" 45600 runs/wd1_sudoku
