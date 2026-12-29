<div align="center">

# DGA: Diffusion-Gibbs Alignment

*Reinforcement Learning for Diffusion LLMs via Energy-Based Gibbs Alignment* · ACL 2026

[![Checkpoints](https://img.shields.io/badge/HF-Checkpoints-yellow?logo=huggingface)](https://huggingface.co/YijiaFan/DGA-LLaDA-8B)
[![Artifacts](https://img.shields.io/badge/HF-Artifacts-yellow?logo=huggingface)](https://huggingface.co/datasets/YijiaFan/DGA-artifacts)
[![License: MIT](https://img.shields.io/badge/License-MIT-brightgreen)](LICENSE)
[![ACL 2026](https://img.shields.io/badge/ACL%202026-paper-0A66C2)](#citation)

</div>

**RL for diffusion LLMs without sequence likelihoods.** DGA aligns a masked diffusion LM to an energy-based Gibbs
target: on LLaDA-8B-Instruct it is best on Sudoku, Countdown, GSM8K, MATH500 (256) and MBPP, with **+34.2** on
Sudoku and **+17.6** on Countdown over the strongest baseline, and trains faster than Diffu-GRPO and d-TreeRPO.

![DGA overview: Phase 1 learns an energy model from verifier-ranked pairs; Phase 2 weights a masked diffusion loss with self-normalised Gibbs weights](docs/assets/pipeline.png)

## Method overview

RL for masked diffusion LMs is hard because the sequence likelihood that policy-gradient methods need is
intractable. DGA does not need it. It treats RL as matching a **Gibbs target**

$$\pi^*(x\mid q) \propto \pi_{\text{old}}(x\mid q)\,\exp\big(S(x,q)/\eta\big),\qquad S = R(x,q) + w_f F(x) - \lambda_E\, z\big(E_\phi(x,q)\big),$$

with $R$ the verifier reward, $F$ a small format term and $E_\phi$ a learned energy, and alternates two steps on every
batch of rollouts ($K$ samples per prompt):

- **Contrastive energy ranking.** $E_\phi$ is a second LoRA adapter (r = 32) on the shared LLaDA trunk plus an MLP
  head on pooled clean hidden states of the completion. A within-group Bradley-Terry loss on the verifier reward
  teaches it to give correct solutions low energy. It scores each rollout before its own update and enters $S$ after
  10 iterations, standardised and clipped ($z$, ±2.5).
- **Weighted diffusion alignment.** The policy matches the Gibbs target with self-normalised importance weights,
  in their group-relative first-order form $A = S - \mathrm{mean}_{\text{group}}(S)$, applied to block-wise
  masked sequence estimates: an ELBO for positive weights and an EUBO / ELBO mix for negative ones. The sequence
  likelihood is never computed.
- **Weight clipping.** The verifier keeps sign authority: a rollout the verifier rates above its group mean keeps a
  non-negative weight, one below a non-positive weight. The energy only reshapes magnitudes inside each verdict,
  including groups where all rewards are equal and the verifier alone gives no learning signal.
- **Structured rewards.** On Sudoku the reward is a mean of per-cell checks, so the Gibbs target factorises over cells
  and DGA assigns per-cell weights to the answer's digit tokens; shared-prefix tree rollouts give sibling-relative
  weights to the tokens after the branch point.

This repository holds the training code, one launch config per run, the training and dev logs of every run and the
per-item test results behind every number. The
trained checkpoints are in [YijiaFan/DGA-LLaDA-8B](https://huggingface.co/YijiaFan/DGA-LLaDA-8B); the baseline code
as we ran it, the shared training splits and the raw test generations are in
[YijiaFan/DGA-artifacts](https://huggingface.co/datasets/YijiaFan/DGA-artifacts).

## 📢 News

- **[2026/12]** 🔥 Code, training logs, per-item test results and the DGA checkpoints of all five tasks are released.

## Results

**Pass@1 (%)** of RL methods on LLaDA-8B-Instruct (generation length 256 for every task, plus 512 for GSM8K and
MATH500; greedy decoding with d1's evaluation harness). Best per column in bold; VRPO is the VRPO-trained checkpoint
GSAI-ML/LLaDA-1.5.

| Method | Sudoku 256 | Countdown 256 | GSM8K 256 | GSM8K 512 | MATH500 256 | MATH500 512 | HumanEval 256 | MBPP 256 |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| LLaDA-8B-Instruct | 6.9 | 17.6 | 76.6 | 80.0 | 33.0 | 35.8 | 32.9 | 40.5 |
| + Diffu-GRPO | 16.5 | 23.0 | 79.7 | 81.3 | 36.2 | **39.4** | 35.4 | 39.7 |
| + VRPO | 8.7 | 18.0 | 79.7 | 81.1 | 32.2 | 37.2 | 35.4 | 42.8 |
| + wd1 | 57.4 | 59.0 | 78.5 | 78.8 | 33.4 | 36.4 | **36.0** | 42.4 |
| + d-TreeRPO | 57.3 | 32.0 | 77.9 | 80.4 | 34.8 | 36.4 | – | – |
| **+ DGA (Ours)** | **91.6** | **76.6** | **82.9** | **83.4** | **36.6** | 38.2 | 34.8 | **45.9** |
| Improvement | (+84.7) | (+59.0) | (+6.3) | (+3.4) | (+3.6) | (+2.4) | (+1.8) | (+5.4) |

Every trained method starts from LLaDA-8B-Instruct with the same LoRA (r = 128), trains on the same problems with
the same rollout budget per task (GSM8K 61,440, MATH 52,736, Countdown 38,400, Sudoku 45,568, code 15,360 rollouts)
and is tested at its best dev checkpoint. Improvement = DGA minus LLaDA-8B-Instruct.

**Ablation on GSM8K** (test, length 512; each variant = the full run's flags, seed and schedule plus one change):

| Method Variant | GSM8K Acc. | Δ Acc. | Reward Std (σ_R) | Mean ESS | Failure Mode |
|---|:-:|:-:|:-:|:-:|:-:|
| **Full DGA** | 83.40 | — | 0.048 | 93.5% | none |
| w/o Energy Model | 83.62 | +0.23 | 0.044 | 96.5% | none |
| + Masked KL (λ = 0.05) | 82.94 | -0.45 | 0.048 | 91.3% | none |
| w/o Weight Clipping | 82.34 | -1.06 | 0.049 | 93.4% | none |

σ_R = std of the per-iteration mean training reward over iterations 120-239; Mean ESS = mean effective sample size of
the Gibbs weights per prompt, as a share of K = 8.

The same energy ablation on the other reasoning tasks (test Pass@1 at the Table 1 length; the last two columns are
shares of the full run's training groups):

| Task | Full DGA | w/o Energy | Δ | Groups with identical rewards | Groups with no correct rollout |
|---|:-:|:-:|:-:|:-:|:-:|
| GSM8K (512) | 83.4 | 83.6 | +0.2 | 60% | 4% |
| Countdown (256) | 76.6 | 71.1 | -5.5 | 47% | 32% |
| Sudoku (256) | 91.6 | 90.3 | -1.3 | 23% | 11% |

The drop is largest on Countdown, the task with the most training groups without a correct rollout; in such a group
the verifier rewards every sample alike, and the energy is what still separates them.

**Training efficiency on GSM8K** (full run at the shared 61,440-rollout budget, identical GPUs; Rel. Cost = GPU-hours
relative to Diffu-GRPO; memory = peak per GPU, "(profile)" from a short run with the identical per-GPU batch):

| Method | GPUs | Time (h) | Rel. Cost | Memory (GB) | Throughput (tok/s/GPU) | Inference |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Diffu-GRPO | 4 | 9.0 | 1.00× | 55.1 | 121 | direct (greedy) |
| d-TreeRPO | 2 | 14.5 | 0.80× | 84.5 (profile) | 152 | direct (greedy) |
| **DGA** | 4 | 7.4 | 0.82× | 73.5 (profile) | 148 | direct (greedy) |

**Training dynamics on GSM8K.** DGA's dev accuracy rises from 80.6 to 87.0 (Diffu-GRPO peaks at 83.6), and its
policy entropy falls from 0.282 to 0.101 nats/token while Diffu-GRPO's stays at 0.22-0.26:

<div align="center"><img src="docs/assets/fig2.png" width="65%" alt="Validation accuracy, policy entropy and normalized reward vs completed rollouts for Diffu-GRPO and DGA on GSM8K"></div>

**Learned energy.** On 2,000 GSM8K trajectories of the final policy (250 dev prompts × 8 samples), correct solutions
sit at mean energy 0.20 and incorrect ones at 3.88 (Pearson r = -0.67); the lowest-energy quarter is 100.0% correct:

<div align="center"><img src="docs/assets/fig3.png" width="55%" alt="Learned energy of incorrect and correct GSM8K trajectories"></div>

## Installation

```bash
git clone https://github.com/waltstephen/DGA.git && cd DGA
python3.10 -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.7.1
pip install -r requirements.txt
# baseline code + d1 evaluation harness, shared training splits, test generations -> ./artifacts
huggingface-cli download YijiaFan/DGA-artifacts --repo-type dataset --local-dir artifacts
```

The code reads `artifacts/` (set `DGA_ARTIFACTS` for another location): the d1 evaluation harness and task data
files from `artifacts/baselines/d1/`, the baselines from `artifacts/baselines/`, their training splits from
`artifacts/data` (`DGA_DATA`). LLaDA-8B-Instruct is downloaded into the Hugging Face cache on first use. The
baselines need their own environment: `requirements-baselines.txt` (point `DGA_BASELINE_VENV` to it).

## Quick Start

**1. Evaluate a released checkpoint**

```bash
huggingface-cli download YijiaFan/DGA-LLaDA-8B --include "gsm8k/*" --local-dir checkpoints
bash scripts/eval_test.sh gsm8k_released checkpoints/gsm8k/policy gsm8k "256 512" 0,1,2,3
```

This runs d1's harness exactly as for the paper (greedy, block 32, steps = length / 2, 4 ranks × batch 16; 4 GPUs,
or 2 with two ranks each), writes the generations to `artifacts/test_generations/gsm8k_released/` and the per-item
rows to `results/test/gsm8k_released/`, and prints the accuracy; the released rows of this checkpoint are in
`results/test/dga_gsm8k/`. Tasks: `gsm8k`, `math`, `countdown`, `sudoku` (checkpoint subfolders of the same names),
`humaneval`, `mbpp` (subfolder `code`).

**2. Train DGA on one task**

```bash
mv runs/dga_gsm8k runs/dga_gsm8k_released   # the released logs; scripts/run.sh never appends to them
bash configs/dga_gsm8k.sh 0,1,2,3
```

Each `configs/dga_<task>.sh` holds the exact flags of the released run (GPUs: GSM8K 4, MATH 2, Countdown 2, Sudoku 1,
code 2; Sudoku runs its two training stages in sequence). The run writes `runs/dga_gsm8k/` (`args.json`,
`train.jsonl` per iteration, `dev.jsonl`, `ckpt-<it>/` at every dev point, `state.pt` to resume) and
`logs/dga_gsm8k.log`; an interrupted run resumes from its last dev point with the same command. The learned energy
model is exported with `python scripts/export_energy.py --state runs/dga_gsm8k/state.pt --args
runs/dga_gsm8k/args.json --out runs/dga_gsm8k/energy`. The ablations are `configs/ablation_*.sh`, the baselines
`configs/baselines/<method>_<task>.sh`.

## Experiment logs

Every run of the paper has its launch config in `configs/` and its logs in `runs/<run>/`: for DGA the arguments,
the per-iteration training log and the dev evaluations, for the baselines their trainer log and dev curve. The
per-item test results behind every reported number are in `results/test/<tag>/`; the raw test generations, the
baseline code and the shared training splits are in
[YijiaFan/DGA-artifacts](https://huggingface.co/datasets/YijiaFan/DGA-artifacts).

## Repository layout

| Path | What it is |
|---|---|
| `train.py` | the DGA trainer (multi-GPU, torchrun): rollouts, energy ranking, weighted diffusion alignment, dev evaluation, checkpoints |
| `dga/` | `llada.py` (LLaDA loading, LoRA, block-wise generation with early stop and shared-prefix branching), `estimators.py` (block-wise masking, ELBO / EUBO estimates, Bradley-Terry loss, energy head, sign lock), `energy.py` (energy model on disk), `tasks.py` (prompts, splits, verifier rewards with d1's parsers, unit-test execution for code) |
| `configs/` | one launch script per run: `dga_<task>.sh`, `ablation_*.sh`, `profile_dga_gsm8k.sh`, `baselines/<method>_<task>.sh` |
| `scripts/` | `run.sh` (torchrun launcher), `eval_test.sh` + `d1_eval_wrapper.py` + `score_generations.py` (test evaluation and scoring), `eval_dev.py` (dev evaluation of checkpoints), `energy_analysis.py`, `export_energy.py`, `entropy_ckpts.py`, `gpumem_sampler.py` |
| `baselines/` | launchers of the official Diffu-GRPO, wd1 and d-TreeRPO trainers under the shared protocol (`run_bl.sh`, `launch_*.sh`), dev-checkpoint watcher (`dev_watch.sh`), export of the shared training splits (`export_train_splits.py`) |
| `runs/<run>/` | logs of every run: DGA `args.json`, `train.jsonl`, `dev.jsonl`; baselines `launch_info.json`, `trainer_log.jsonl`, `dev_curve.jsonl` |
| `results/` | per-item test rows and metadata (`test/<tag>/`), MATH selection scores, ESS, energy, entropy and GPU-memory records |
| `paper/`, `paper_outputs/` | table and figure scripts and their outputs |
| `tests/` | CPU tests: estimators, energy model format, rewards, configs vs recorded arguments, selection and Table 1 |
| `docs/assets/` | figures used in this README |

## For LLM agents

> 🤖 Guidance for LLM-based coding agents operating in this repository.

- **Entry points.** Training: `bash configs/<run>.sh [GPUS] [PORT]` (calls `scripts/run.sh`, which calls
  `train.py`). Test evaluation: `bash scripts/eval_test.sh TAG CKPT|none "TASKS" "LENS" GPUS`.
- **Invariants you must keep.**
  1. Rewards use d1's parsers (`dga/tasks.py`), and test numbers come only from `scripts/eval_test.sh` with 4 ranks ×
     batch 16 (greedy outputs depend on the batch composition).
  2. Checkpoints are selected on dev data only (`paper/common.py` `select`); test sets never enter training or
     selection.
  3. `configs/*.sh` must match `runs/<run>/args.json`; `tests/test_configs.py` checks every flag.
  4. Released logs in `runs/` and rows in `results/` are records; never rewrite them in place.
  5. Paths come from the repository root or environment variables (`DGA_ARTIFACTS`, `DGA_DATA`, `DGA_VENV`,
     `DGA_BASELINE_VENV`); never hard-code machine paths or tokens.
- **Checks before you finish.** `python -m pytest -q tests` (CPU, ~20 s; needs `artifacts/`).

## License

The code is released under the [MIT License](LICENSE). The baseline code in the Hugging Face dataset keeps the license
of its repository. Benchmark questions in the records and artifacts follow the licenses of their datasets.

## Citation

```bibtex
@inproceedings{fan2026dga,
  title     = {Reinforcement Learning for Diffusion {LLMs} via Energy-Based Gibbs Alignment},
  author    = {Fan, Yijia and Yang, Jing and Liu, Mingyu and Cai, Kaitong and Wang, Jian and Wang, Keze
               and Zhang, Jusheng},
  booktitle = {Proceedings of the Annual Meeting of the Association for Computational Linguistics (ACL)},
  year      = {2026}
}
```

Questions and issues: please open a GitHub issue.
