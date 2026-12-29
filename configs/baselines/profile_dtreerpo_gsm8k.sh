#!/bin/bash
# Memory profile of d-TreeRPO on GSM8K (Table 3): official d-TreeRPO implementation + shared-protocol patch, artifacts/baselines/d-TreeRPO/dtreerpo;
# the GSM8K run's per-GPU batch, one tree-search cycle (512 leaf rollouts). Peak GPU memory is sampled with scripts/gpumem_sampler.py while it runs.
# usage: bash configs/baselines/profile_dtreerpo_gsm8k.sh [GPUS=0,1] [PORT=29975]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
GPUS=${1:-0,1}; PORT=${2:-29975}
bash baselines/launch_dtreerpo.sh gsm8k "$GPUS" "$PORT" 512 runs/profile_dtreerpo_gsm8k
