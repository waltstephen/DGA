#!/bin/bash
# wd1 on GSM8K: official wd1 implementation (trainer wll_d1_neg) + shared-protocol patch, artifacts/baselines/wd1.
# Shared protocol: DGA's GSM8K rollout budget (61,440 rollouts); checkpoints every ~3k rollouts, each scored on the dev split
# by baselines/dev_watch.sh (runs/wd1_gsm8k/dev_curve.jsonl); paper/select_checkpoints.py picks the test checkpoint.
# 2 GPUs as run (gradient accumulation 4 keeps the official global batch).
# usage: bash configs/baselines/wd1_gsm8k.sh [GPUS=0,1] [PORT=29649]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
GPUS=${1:-0,1}; PORT=${2:-29649}
bash baselines/run_bl.sh wd1 gsm8k "$GPUS" "$PORT" 61600 runs/wd1_gsm8k
