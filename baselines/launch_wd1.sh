#!/bin/bash
# Official wd1 (RL-only row: artifacts/baselines/wd1/run/wll_NP_{task}.sh, trainer_type wll_d1_neg) under the shared protocol.
# usage: launch_wd1.sh TASK GPUS PORT ROLLOUTS OUTDIR
# Official recipe: wd1/train.yaml + wd1/accelerate.yaml on 4 GPUs: per_device 6 x 4 GPUs x grad_accum 2 = 48
# completions per generation round (8 prompts x num_generations 6), reused for num_iterations optimizer steps
#   => rollouts/step = 48 / num_iterations ; max_steps = num_iterations * ceil(ROLLOUTS / 48)
TASK=$1 GPUS=$2 PORT=$3 ROLLOUTS=$4 OUTDIR=$5
METHOD=wd1
source "$(dirname "$(readlink -f "$0")")/_common.sh"
B=$TP/wd1

GLOBAL=48 PER_DEV=6
# code: wd1 has no code task (d1's code data + reward ported by artifacts/baselines/patches/wd1.patch): wd1's own default,
# train.yaml num_iterations 12, also its value for gsm8k/math/countdown
case "$TASK" in gsm8k|math|countdown|code) NUM_ITER=12 ;; sudoku) NUM_ITER=8 ;; esac  # wll_NP_*.sh NUM_ITER
GA=$(grad_accum $GLOBAL $PER_DEV)
ROUNDS=$(ceil_div "$ROLLOUTS" $GLOBAL)
MAX_STEPS=$(( NUM_ITER * ROUNDS ))
SAVE_STEPS=$(( NUM_ITER * $(round_div_min1 "$SAVE_ROLLOUTS" $GLOBAL) ))

write_launch_info "\"grad_accum\": $GA, \"num_iterations\": $NUM_ITER, \"global_batch\": $GLOBAL,
 \"max_steps\": $MAX_STEPS, \"save_steps\": $SAVE_STEPS, \"rollouts_per_step\": $(python -c "print($GLOBAL/$NUM_ITER)"),
 \"rollouts_total\": $(( ROUNDS * GLOBAL )), \"rollouts_per_checkpoint\": $(( SAVE_STEPS / NUM_ITER * GLOBAL ))"

export PYTHONPATH=$B${PYTHONPATH:+:$PYTHONPATH}  # run_train.py imports the wd1 package (official: run from repo root)
run_accelerate "$B/wd1/accelerate.yaml" "$B/wd1/run_train.py" \
  --config "$B/wd1/train.yaml" \
  --model_path "$MODEL_PATH" \
  --num_iterations $NUM_ITER \
  --dataset "$TASK" \
  --trainer_type wll_d1_neg \
  --run_name "wd1_${TASK}" \
  --output_dir "$OUTDIR" \
  --gradient_accumulation_steps $GA \
  --official_grad_accum 2 \
  --max_steps $MAX_STEPS \
  --save_steps $SAVE_STEPS \
  --eval_strategy no \
  --save_total_limit 500 \
  --report_to none
