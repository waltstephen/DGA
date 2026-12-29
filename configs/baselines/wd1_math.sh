#!/bin/bash
# wd1 on MATH: official wd1 implementation (trainer wll_d1_neg) + shared-protocol patch, artifacts/baselines/wd1.
# Shared protocol: DGA's MATH rollout budget (52,736 rollouts); checkpoints every ~3k rollouts, each scored on the dev split
# by baselines/dev_watch.sh (runs/wd1_math/dev_curve.jsonl); paper/select_checkpoints.py picks the test checkpoint.
# 2 GPUs as run (gradient accumulation 4 keeps the official global batch).
# usage: bash configs/baselines/wd1_math.sh [GPUS=0,1] [PORT=29641]
# This run was interrupted once and continued with the same command and
# EXTRA_ARGS='--resume_from_checkpoint runs/wd1_math/checkpoint-6048'.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
GPUS=${1:-0,1}; PORT=${2:-29641}
bash baselines/run_bl.sh wd1 math "$GPUS" "$PORT" 52800 runs/wd1_math
