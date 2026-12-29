#!/bin/bash
# Official d-TreeRPO (LLaDA-8B-Instruct) under the shared protocol.
# usage: launch_dtreerpo.sh TASK GPUS PORT ROLLOUTS OUTDIR
# Official recipe: dtreerpo/run_llada_{task}_dtreerpo.sh + slurm_scripts/dtreerpo.yaml + accelerate.yaml (8 GPUs, GA 1).
# Rollouts: each GPU (here: each grad-accum slot = virtual GPU, V = 8 in total) runs a tree search on its per-device
# batch of P=4 prompt rows: root -> num_tree_samples S=4 children (steps 128->64) -> each tree_branch_factor T=4
# children (64->0), i.e. P*S*T = 64 complete leaf completions (+ P*S = 16 half-trajectories), packed into 1+S = 5
# parent segments. One segment is consumed per num_iterations=12 optimizer steps, so a slot re-runs the tree search
# every 5*12 = 60 optimizer steps:
#   => leaf rollouts/step = V*P*S*T / ((1+S)*12) = 512/60 = 8.53 ; max_steps = 60 * ceil(ROLLOUTS / 512)
# (Denoiser compute per tree = (S + S*T)*64 = 1280 steps per row = 10 full 128-step rollouts, i.e. 0.625 x leaves.)
TASK=$1 GPUS=$2 PORT=$3 ROLLOUTS=$4 OUTDIR=$5
METHOD=dtreerpo
source "$(dirname "$(readlink -f "$0")")/_common.sh"
B=$TP/d-TreeRPO/dtreerpo

V=8 P=4 S=4 T=4 NUM_ITER=12                            # dtreerpo.yaml: 8 GPUs x per_device 4, GA 1
GA=$(grad_accum $(( V * P )) $P)
LEAVES_PER_CYCLE=$(( V * P * S * T ))                  # 512 leaf completions per refill cycle (all slots)
CYCLE_STEPS=$(( (1 + S) * NUM_ITER ))                  # 60 optimizer steps per refill cycle
CYCLES=$(ceil_div "$ROLLOUTS" $LEAVES_PER_CYCLE)
MAX_STEPS=$(( CYCLE_STEPS * CYCLES ))
SAVE_STEPS=$(( CYCLE_STEPS * $(round_div_min1 "$SAVE_ROLLOUTS" $LEAVES_PER_CYCLE) ))

write_launch_info "\"grad_accum\": $GA, \"num_iterations\": $NUM_ITER, \"virtual_gpus\": $V,
 \"max_steps\": $MAX_STEPS, \"save_steps\": $SAVE_STEPS, \"rollouts_per_step\": $(python -c "print($LEAVES_PER_CYCLE/$CYCLE_STEPS)"),
 \"rollouts_total\": $(( CYCLES * LEAVES_PER_CYCLE )), \"rollouts_per_checkpoint\": $(( SAVE_STEPS / CYCLE_STEPS * LEAVES_PER_CYCLE )),
 \"self_distillation_T\": $MAX_STEPS"

# max_steps also sets the self-distillation schedule horizon T (official: max_steps 30000 in dtreerpo.yaml).
run_accelerate "$B/accelerate.yaml" "$B/dtreerpo_train.py" \
  --config "$B/slurm_scripts/dtreerpo.yaml" \
  --model_path "$MODEL_PATH" \
  --dataset "$TASK" \
  --run_name "dtreerpo_${TASK}" \
  --output_dir "$OUTDIR" \
  --mask_id 126336 \
  --gradient_accumulation_steps $GA \
  --max_steps $MAX_STEPS \
  --save_steps $SAVE_STEPS \
  --report_to none
