Table 2: Ablation on GSM8K

| Method Variant | GSM8K Acc. (test, len 512) | Δ Acc. | Reward Std (σ_R) | Mean ESS | Failure Mode |
|---|:-:|:-:|:-:|:-:|:-:|
| Full DGA | 83.40 | — | 0.048 | 93.5% | none |
| w/o Energy Model | 83.62 | +0.23 | 0.044 | 96.5% | none |
| + Masked KL (λ = 0.05) | 82.94 | -0.45 | 0.048 | 91.3% | none |
| w/o Weight Clipping | 82.34 | -1.06 | 0.049 | 93.4% | none |

Acc. in %, Δ Acc. = variant − Full DGA (points). σ_R = std of the per-iteration mean train reward, iterations 120-239. Mean ESS = mean over prompts of ESS/K (K = 8 samples per prompt). Selected checkpoints: `runs/dga_gsm8k/ckpt-220`, `runs/ablation_gsm8k_no_energy/ckpt-200`, `runs/ablation_gsm8k_kl/ckpt-200`, `runs/ablation_gsm8k_no_clip/ckpt-220`.
