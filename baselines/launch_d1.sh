#!/bin/bash
# Official d1 Diffu-GRPO (LLaDA-8B-Instruct, no SFT) under the shared protocol.
# usage: launch_d1.sh TASK GPUS PORT ROLLOUTS OUTDIR      e.g. launch_d1.sh gsm8k 0,1,2,3 29651 61440 runs/diffu_grpo_gsm8k
# Official recipe: artifacts/baselines/d1/diffu-grpo/slurm_scripts/{gsm,math,countdown,sudoku,code}_base.sbatch + train.yaml
# (8 GPUs). Rollouts: per generation round the trainer samples global_batch = 6 x 8 x 2 = 96 completions
# (16 prompts x num_generations 6) and reuses them for num_iterations optimizer steps
#   => rollouts/step = 96 / num_iterations ; max_steps = num_iterations * ceil(ROLLOUTS / 96)
TASK=$1 GPUS=$2 PORT=$3 ROLLOUTS=$4 OUTDIR=$5
METHOD=d1
source "$(dirname "$(readlink -f "$0")")/_common.sh"
B=$TP/d1/diffu-grpo

GLOBAL=96 PER_DEV=6                                   # train.yaml: per_device 6 x 8 GPUs x grad_accum 2
case "$TASK" in gsm8k|math) NUM_ITER=12 ;; countdown|sudoku|code) NUM_ITER=8 ;; esac  # *_base.sbatch NUM_ITER
GA=$(grad_accum $GLOBAL $PER_DEV)
ROUNDS=$(ceil_div "$ROLLOUTS" $GLOBAL)
MAX_STEPS=$(( NUM_ITER * ROUNDS ))
SAVE_STEPS=$(( NUM_ITER * $(round_div_min1 "$SAVE_ROLLOUTS" $GLOBAL) ))

write_launch_info "\"grad_accum\": $GA, \"num_iterations\": $NUM_ITER, \"global_batch\": $GLOBAL,
 \"max_steps\": $MAX_STEPS, \"save_steps\": $SAVE_STEPS, \"rollouts_per_step\": $(python -c "print($GLOBAL/$NUM_ITER)"),
 \"rollouts_total\": $(( ROUNDS * GLOBAL )), \"rollouts_per_checkpoint\": $(( SAVE_STEPS / NUM_ITER * GLOBAL ))"

run_accelerate "$B/accelerate.yaml" "$B/diffu_grpo_train.py" \
  --config "$B/slurm_scripts/train.yaml" \
  --model_path "$MODEL_PATH" \
  --num_iterations $NUM_ITER \
  --dataset "$TASK" \
  --run_name "d1_${TASK}" \
  --output_dir "$OUTDIR" \
  --gradient_accumulation_steps $GA \
  --official_grad_accum 2 \
  --max_steps $MAX_STEPS \
  --save_steps $SAVE_STEPS \
  --report_to none
