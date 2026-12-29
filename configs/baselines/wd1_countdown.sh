#!/bin/bash
# wd1 on Countdown: official wd1 implementation (trainer wll_d1_neg) + shared-protocol patch, artifacts/baselines/wd1.
# Shared protocol: DGA's Countdown rollout budget (38,400 rollouts); checkpoints every ~3k rollouts, each scored on the dev split
# by baselines/dev_watch.sh (runs/wd1_countdown/dev_curve.jsonl); paper/select_checkpoints.py picks the test checkpoint.
# 2 GPUs as run (gradient accumulation 4 keeps the official global batch).
# usage: bash configs/baselines/wd1_countdown.sh [GPUS=0,1] [PORT=29645]
# Training was stopped after checkpoint-12852 (51,408 rollouts), past the 38,400-rollout budget.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
GPUS=${1:-0,1}; PORT=${2:-29645}
bash baselines/run_bl.sh wd1 countdown "$GPUS" "$PORT" 60000 runs/wd1_countdown
