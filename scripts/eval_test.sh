#!/bin/bash
# Test-set evaluation with the d1 harness (artifacts/baselines/d1/eval/eval.py via scripts/d1_eval_wrapper.py), identical for
# every method: greedy, block 32, steps = length / 2, always 4 ranks x batch 16 (greedy outputs depend on the batch
# composition, so it is kept fixed). With 4 GPUs: one rank per GPU; with 2 GPUs: 4 ranks, two per GPU (gloo backend),
# each rank processing exactly the batches of the 4-GPU layout.
# Generations -> $DGA_ARTIFACTS/test_generations/TAG/ (default artifacts/), per-item result rows ->
# results/test/TAG/ (scripts/score_generations.py).
# usage: [BASE_MODEL=hub/id] bash scripts/eval_test.sh TAG CKPT|none "TASKS" "LENS" GPUS [PORT]
#   e.g. bash scripts/eval_test.sh dga_gsm8k runs/dga_gsm8k/ckpt-220 gsm8k "256 512" 0,1,2,3
#   TASKS from gsm8k math countdown sudoku humaneval mbpp; BASE_MODEL default GSAI-ML/LLaDA-8B-Instruct
#   (GSAI-ML/LLaDA-1.5 = the VRPO row). Environment: DGA_VENV (optional) = python env with requirements.txt.
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [ -n "${DGA_VENV:-}" ]; then source "$DGA_VENV/bin/activate"; fi
export TOKENIZERS_PARALLELISM=false
TAG=$1; CKPT=$2; TASKS=$3; LENS=$4; GPUS=$5; PORT=${6:-29611}
NG=$(awk -F, '{print NF}' <<<"$GPUS")
SHARE=""
if [ "$NG" -eq 2 ]; then SHARE="DGA_NGPU=2 DGA_BACKEND=gloo"; NG=4; fi
[ "$NG" -eq 4 ] || { echo "eval_test.sh: needs 4 or 2 GPUs, got $GPUS" >&2; exit 2; }
cd "$ROOT"
OUT=${DGA_ARTIFACTS:-$ROOT/artifacts}/test_generations/$TAG
mkdir -p "$OUT" logs
CK=""; [ "$CKPT" != none ] && CK="--checkpoint_path $CKPT"
for task in $TASKS; do for L in $LENS; do
  env $SHARE CUDA_VISIBLE_DEVICES=$GPUS torchrun --nproc_per_node $NG --master_port "$PORT" scripts/d1_eval_wrapper.py \
     --dataset "$task" --batch_size 16 --gen_length "$L" --diffusion_steps $((L / 2)) --output_dir "$OUT" \
     --model_path "${BASE_MODEL:-GSAI-ML/LLaDA-8B-Instruct}" $CK > "logs/test_${TAG}_${task}_${L}.log" 2>&1 \
     || { echo "eval failed: $TAG $task $L (logs/test_${TAG}_${task}_${L}.log)" >&2; exit 1; }
done; done
python scripts/score_generations.py "$TAG"
