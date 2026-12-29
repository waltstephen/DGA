# Checkpoint selection

Rule (paper/common.py `select`): best dev accuracy (greedy, length 256; MATH: the 2,000-problem MATH selection set) among the run's checkpoints; baselines only among checkpoints within 1.01 x DGA's rollout budget for the task. Ties -> fewer rollouts.

| run | selected checkpoint | split | dev acc. | rollouts | candidates | tested checkpoint |
|---|---|---|---|---|---|---|
| dga_gsm8k | `runs/dga_gsm8k/ckpt-220` | dev | 87.00 | 56,320 | 12 | `runs/dga_gsm8k/ckpt-220` |
| dga_math | `runs/dga_math/ckpt-60` | math_dev2 | 36.60 | 15,360 | 10 | `runs/dga_math/ckpt-60` |
| dga_countdown | `runs/dga_countdown/ckpt-150` | dev | 66.02 | 38,400 | 15 | `runs/dga_countdown/ckpt-150` |
| dga_sudoku | `runs/dga_sudoku/ckpt-170` | dev | 98.74 | 43,520 | 18 | `runs/dga_sudoku/ckpt-170` |
| dga_code | `runs/dga_code/ckpt-60` | dev | 46.00 | 15,360 | 6 | `runs/dga_code/ckpt-60` |
| diffu_grpo_gsm8k | `runs/diffu_grpo_gsm8k/checkpoint-4464` | dev | 83.60 | 35,712 | 21 | `runs/diffu_grpo_gsm8k/checkpoint-4464` |
| diffu_grpo_math | `runs/diffu_grpo_math/checkpoint-5952` | math_dev2 | 35.00 | 47,616 | 18 | `runs/diffu_grpo_math/checkpoint-5952` |
| diffu_grpo_countdown | `runs/diffu_grpo_countdown/checkpoint-1488` | dev | 26.17 | 17,856 | 13 | `runs/diffu_grpo_countdown/checkpoint-1488` |
| diffu_grpo_sudoku | `runs/diffu_grpo_sudoku/checkpoint-1240` | dev | 17.84 | 14,880 | 16 | `runs/diffu_grpo_sudoku/checkpoint-1240` |
| diffu_grpo_code | `runs/diffu_grpo_code/checkpoint-496` | dev | 39.40 | 5,952 | 6 | `runs/diffu_grpo_code/checkpoint-496` |
| wd1_gsm8k | `runs/wd1_gsm8k/checkpoint-9828` | dev | 87.20 | 39,312 | 21 | `runs/wd1_gsm8k/checkpoint-9828` |
| wd1_math | `runs/wd1_math/checkpoint-9072` | math_dev2 | 35.00 | 36,288 | 18 | `runs/wd1_math/checkpoint-9072` |
| wd1_countdown | `runs/wd1_countdown/checkpoint-5292` | dev | 49.61 | 21,168 | 12 | `runs/wd1_countdown/checkpoint-5292` |
| wd1_sudoku | `runs/wd1_sudoku/checkpoint-7560` | dev | 54.90 | 45,360 | 16 | `runs/wd1_sudoku/checkpoint-7560` |
| wd1_code | `runs/wd1_code/checkpoint-756` | dev | 41.40 | 3,024 | 6 | `runs/wd1_code/checkpoint-756` |
| dtreerpo_gsm8k | `runs/dtreerpo_gsm8k/checkpoint-1800` | dev | 83.80 | 15,360 | 21 | `runs/dtreerpo_gsm8k/checkpoint-1800` |
| dtreerpo_math | `runs/dtreerpo_math/checkpoint-2160` | math_dev2 | 33.30 | 18,432 | 18 | `runs/dtreerpo_math/checkpoint-2160` |
| dtreerpo_countdown | `runs/dtreerpo_countdown/checkpoint-4320` | dev | 33.98 | 36,864 | 12 | `runs/dtreerpo_countdown/checkpoint-4320` |
| dtreerpo_sudoku | `runs/dtreerpo_sudoku/checkpoint-5040` | dev | 56.64 | 43,008 | 14 | `runs/dtreerpo_sudoku/checkpoint-5040` |
| ablation_gsm8k_no_energy | `runs/ablation_gsm8k_no_energy/ckpt-200` | dev | 87.00 | 51,200 | 12 | `runs/ablation_gsm8k_no_energy/ckpt-200` |
| ablation_gsm8k_kl | `runs/ablation_gsm8k_kl/ckpt-200` | dev | 85.40 | 51,200 | 12 | `runs/ablation_gsm8k_kl/ckpt-200` |
| ablation_gsm8k_no_clip | `runs/ablation_gsm8k_no_clip/ckpt-220` | dev | 87.20 | 56,320 | 12 | `runs/ablation_gsm8k_no_clip/ckpt-220` |
| ablation_countdown_no_energy | `runs/ablation_countdown_no_energy/ckpt-120` | dev | 61.72 | 30,720 | 15 | `runs/ablation_countdown_no_energy/ckpt-120` |
| ablation_sudoku_no_energy | `runs/ablation_sudoku_no_energy/ckpt-178` | dev | 97.53 | 45,568 | 18 | `runs/ablation_sudoku_no_energy/ckpt-178` |

Rollout budgets (DGA's completed rollouts per task): GSM8K 61,440, MATH 52,736, Countdown 38,400, Sudoku 45,568, code 15,360.
