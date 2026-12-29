#!/bin/bash
# Diffu-GRPO on code: official d1 implementation + shared-protocol patch, artifacts/baselines/d1/diffu-grpo.
# Shared protocol: DGA's code rollout budget (15,360 rollouts); checkpoints every ~3k rollouts, each scored on the dev split
# by baselines/dev_watch.sh (runs/diffu_grpo_code/dev_curve.jsonl); paper/select_checkpoints.py picks the test checkpoint.
# 8 GPUs as run (gradient accumulation 2 keeps the official global batch).
# usage: bash configs/baselines/diffu_grpo_code.sh [GPUS=0,1,2,3,4,5,6,7] [PORT=29721]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
GPUS=${1:-0,1,2,3,4,5,6,7}; PORT=${2:-29721}
bash baselines/run_bl.sh d1 code "$GPUS" "$PORT" 15360 runs/diffu_grpo_code
