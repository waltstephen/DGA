#!/bin/bash
# Launch train.py with torchrun on the given GPUs (one rank per GPU): output runs/NAME, stdout logs/NAME.log.
# train.py appends to runs/NAME/{train,dev}.jsonl and resumes from runs/NAME/state.pt; a directory with logs but no
# state.pt holds the released logs of that run, so a new run refuses to start there until they are moved away.
# usage: bash scripts/run.sh NAME GPUS PORT [train.py flags ...]     e.g. configs/dga_gsm8k.sh
# Environment: DGA_VENV (optional) = python env with requirements.txt, activated here.
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
NAME=$1; GPUS=$2; PORT=$3; shift 3
if [ -n "${DGA_VENV:-}" ]; then source "$DGA_VENV/bin/activate"; fi
export TOKENIZERS_PARALLELISM=false
NG=$(awk -F, '{print NF}' <<<"$GPUS")
cd "$ROOT"
if [ -f "runs/$NAME/train.jsonl" ] && [ ! -f "runs/$NAME/state.pt" ]; then
  echo "runs/$NAME holds logs without a training state (the released logs of this run): move them away first," >&2
  echo "e.g. mv runs/$NAME runs/${NAME}_released" >&2
  exit 2
fi
mkdir -p "runs/$NAME" logs
CUDA_VISIBLE_DEVICES=$GPUS torchrun --nproc_per_node "$NG" --master_port "$PORT" train.py --out "runs/$NAME" "$@" \
  >> "logs/$NAME.log" 2>&1
RC=$?
echo "EXIT $RC" >> "logs/$NAME.log"
exit $RC
