#!/bin/bash
# Diffu-GRPO on Countdown: official d1 implementation + shared-protocol patch, artifacts/baselines/d1/diffu-grpo.
# Shared protocol: DGA's Countdown rollout budget (38,400 rollouts); checkpoints every ~3k rollouts, each scored on the dev split
# by baselines/dev_watch.sh (runs/diffu_grpo_countdown/dev_curve.jsonl); paper/select_checkpoints.py picks the test checkpoint.
# 4 GPUs as run (gradient accumulation 4 keeps the official global batch).
# usage: bash configs/baselines/diffu_grpo_countdown.sh [GPUS=0,1,2,3] [PORT=29657]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
GPUS=${1:-0,1,2,3}; PORT=${2:-29657}
bash baselines/run_bl.sh d1 countdown "$GPUS" "$PORT" 38400 runs/diffu_grpo_countdown
