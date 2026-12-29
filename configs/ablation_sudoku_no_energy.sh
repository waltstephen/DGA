#!/bin/bash
# Sudoku ablation: w/o energy model (both stages).
# 178 iterations x 256 rollouts = 45,568 rollouts.
# Flags of configs/dga_sudoku.sh with --energy 0 (same seed, problem order and rollouts per iteration).
# usage: bash configs/ablation_sudoku_no_energy.sh [GPUS=0,1,2,3] [PORT=29500]   (exactly 4 GPUs: 4 prompts per GPU x K 16 = 256
#        rollouts per iteration)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
GPUS=${1:-0,1,2,3}; PORT=${2:-29500}
[ "$(awk -F, '{print NF}' <<<"$GPUS")" = 4 ] || { echo "ablation_sudoku_no_energy runs on 4 GPUs" >&2; exit 2; }
# stage 1 (format stage, iterations 0-19): ungated cell reward, strict-format bonus, no per-cell weights
bash scripts/run.sh ablation_sudoku_no_energy "$GPUS" "$PORT" \
  --task sudoku --seed 0 --iters 178 --stop_it 20 --prompts 4 --K 16 --temp 0.9 --early_stop 1 \
  --lr_end_frac 0.1 --patience_rollouts 20000 --fmt_strict 1 --ans_block_p 0.5 --loc_w 0.0 \
  --loc_neg 1.0 --sd_gate 0 --tree_B 4 --gen_len 256 --block 32 --mu 4 --micro 8 --num_t 2 \
  --p_clean 0.15 --lr 2e-05 --wd 0.1 --clip 0.2 --warmup 5 --lora_r 128 --lora_alpha 64 \
  --lora_dropout 0.05 --fmt_w 0.2 --eubo_beta 1.5 --mix_w 0.5 --sign_lock 1 --z_clip 2.5 --kl 0.0 \
  --energy 0 --lam_e 0.2 --e_r 32 --e_lr 2e-05 --e_steps 1 --e_tail 32 --e_pairs sibling --e_warm 10 \
  --dev_every 10 --dev_bs 32 --max_prompt_tokens 400 --resume 1
cp runs/ablation_sudoku_no_energy/args.json runs/ablation_sudoku_no_energy/args_stage1.json
# stage 2: resumes from runs/ablation_sudoku_no_energy/state.pt (iteration 20) with gated per-cell weights, through iteration 178
bash scripts/run.sh ablation_sudoku_no_energy "$GPUS" "$PORT" \
  --task sudoku --seed 0 --iters 178 --stop_it 0 --prompts 4 --K 16 --temp 0.9 --early_stop 1 \
  --lr_end_frac 0.1 --patience_rollouts 20000 --fmt_strict 1 --ans_block_p 0.5 --loc_w 1.0 \
  --loc_neg 0.0 --sd_gate 1 --tree_B 4 --gen_len 256 --block 32 --mu 4 --micro 8 --num_t 2 \
  --p_clean 0.15 --lr 2e-05 --wd 0.1 --clip 0.2 --warmup 5 --lora_r 128 --lora_alpha 64 \
  --lora_dropout 0.05 --fmt_w 0.2 --eubo_beta 1.5 --mix_w 0.5 --sign_lock 1 --z_clip 2.5 --kl 0.0 \
  --energy 0 --lam_e 0.2 --e_r 32 --e_lr 2e-05 --e_steps 1 --e_tail 32 --e_pairs sibling --e_warm 10 \
  --dev_every 10 --dev_bs 32 --max_prompt_tokens 400 --resume 1
