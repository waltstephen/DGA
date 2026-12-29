#!/bin/bash
# d-TreeRPO on MATH: official d-TreeRPO implementation + shared-protocol patch, artifacts/baselines/d-TreeRPO/dtreerpo.
# Shared protocol: DGA's MATH rollout budget (52,736 rollouts); checkpoints every ~3k rollouts, each scored on the dev split
# by baselines/dev_watch.sh (runs/dtreerpo_math/dev_curve.jsonl); paper/select_checkpoints.py picks the test checkpoint.
# 2 GPUs as run (gradient accumulation 4 keeps the official global batch).
# usage: bash configs/baselines/dtreerpo_math.sh [GPUS=0,1] [PORT=29634]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
GPUS=${1:-0,1}; PORT=${2:-29634}
bash baselines/run_bl.sh dtreerpo math "$GPUS" "$PORT" 52800 runs/dtreerpo_math
