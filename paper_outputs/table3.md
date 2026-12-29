Table 3: Computational efficiency on GSM8K (GPUs as used: Diffu-GRPO 4x, d-TreeRPO 2x, DGA 4x)

| Method | Time (h) | Rel. Cost | Memory (GB) | Throughput (tok/s/GPU) | Inference Protocol |
|---|:-:|:-:|:-:|:-:|:-:|
| Diffu-GRPO | 9.0 | 1.00x | 55.1 | 121 | direct (greedy) |
| d-TreeRPO | 14.5 | 0.80x | 84.5 (profile) | 152 | direct (greedy) |
| DGA | 7.4 | 0.82x | 73.5 (profile) | 148 | direct (greedy) |

Runs: Diffu-GRPO `runs/diffu_grpo_gsm8k`, d-TreeRPO `runs/dtreerpo_gsm8k`, DGA `runs/dga_gsm8k`. Memory from the runs' own samples, or '(profile)': the method's profiling run with the identical per-GPU batch.
