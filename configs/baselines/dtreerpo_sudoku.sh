#!/bin/bash
# d-TreeRPO on Sudoku: official d-TreeRPO implementation + shared-protocol patch, artifacts/baselines/d-TreeRPO/dtreerpo.
# Shared protocol: DGA's Sudoku rollout budget (45,568 rollouts); checkpoints every ~3k rollouts, each scored on the dev split
# by baselines/dev_watch.sh (runs/dtreerpo_sudoku/dev_curve.jsonl); paper/select_checkpoints.py picks the test checkpoint.
# 2 GPUs as run (gradient accumulation 4 keeps the official global batch).
# usage: bash configs/baselines/dtreerpo_sudoku.sh [GPUS=0,1] [PORT=29631]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
GPUS=${1:-0,1}; PORT=${2:-29631}
bash baselines/run_bl.sh dtreerpo sudoku "$GPUS" "$PORT" 45600 runs/dtreerpo_sudoku
