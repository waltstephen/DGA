#!/bin/bash
# Diffu-GRPO on Sudoku: official d1 implementation + shared-protocol patch, artifacts/baselines/d1/diffu-grpo.
# Shared protocol: DGA's Sudoku rollout budget (45,568 rollouts); checkpoints every ~3k rollouts, each scored on the dev split
# by baselines/dev_watch.sh (runs/diffu_grpo_sudoku/dev_curve.jsonl); paper/select_checkpoints.py picks the test checkpoint.
# 2 GPUs as run (gradient accumulation 8 keeps the official global batch).
# usage: bash configs/baselines/diffu_grpo_sudoku.sh [GPUS=0,1] [PORT=29653]
# This run was interrupted once and continued with the same command and
# EXTRA_ARGS='--resume_from_checkpoint runs/diffu_grpo_sudoku/checkpoint-1984'.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
GPUS=${1:-0,1}; PORT=${2:-29653}
bash baselines/run_bl.sh d1 sudoku "$GPUS" "$PORT" 45600 runs/diffu_grpo_sudoku
