#!/bin/bash
# GSM8K ablation: w/o energy model.
# 240 iterations x 256 rollouts = 61,440 rollouts.
# Flags of configs/dga_gsm8k.sh with --energy 0 (same seed, problem order and rollouts per iteration).
# usage: bash configs/ablation_gsm8k_no_energy.sh [GPUS=0,1] [PORT=29500]   (exactly 2 GPUs: 16 prompts per GPU x K 8 = 256
#        rollouts per iteration)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
GPUS=${1:-0,1}; PORT=${2:-29500}
[ "$(awk -F, '{print NF}' <<<"$GPUS")" = 2 ] || { echo "ablation_gsm8k_no_energy runs on 2 GPUs" >&2; exit 2; }
bash scripts/run.sh ablation_gsm8k_no_energy "$GPUS" "$PORT" \
  --task gsm8k --seed 4 --iters 240 --stop_it 0 --prompts 16 --K 8 --temp 0.9 --early_stop 0 \
  --lr_end_frac 0.1 --patience_rollouts 0 --fmt_strict 0 --ans_block_p 0.0 --loc_w 0.0 --loc_neg 1.0 \
  --sd_gate 0 --tree_B 1 --gen_len 256 --block 32 --mu 4 --micro 8 --num_t 2 --p_clean 0.15 --lr 1e-05 \
  --wd 0.1 --clip 0.2 --warmup 5 --lora_r 128 --lora_alpha 64 --lora_dropout 0.05 --fmt_w 0.1 \
  --eubo_beta 1.5 --mix_w 0.5 --sign_lock 1 --z_clip 2.5 --kl 0.0 --energy 0 --lam_e 0.2 --e_r 32 \
  --e_lr 2e-05 --e_steps 1 --e_tail 0 --e_pairs group --e_warm 10 --dev_every 20 --dev_bs 32 \
  --max_prompt_tokens 400 --resume 1
