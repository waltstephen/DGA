# Provenance of every Table 1 cell

Test protocol: `scripts/eval_test.sh` runs the d1 evaluation harness (`artifacts/baselines/d1/eval/eval.py`) with 4 ranks x batch 16, greedy, block 32, steps = length / 2, and `scripts/score_generations.py` scores the generations with d1's parsers into the per-item rows below (generations: Hugging Face dataset YijiaFan/DGA-artifacts, `test_generations/<tag>/`). Checkpoint selection: `paper/select_checkpoints.py`. GPU ids and ports in the commands are free choices.

## LLaDA-8B-Instruct
- Sudoku 256: `results/test/llada_instruct/sudoku_256.jsonl` (model GSAI-ML/LLaDA-8B-Instruct, checkpoint `none`)
  - test: `bash scripts/eval_test.sh llada_instruct none sudoku '256' 0,1,2,3`
- Countdown 256: `results/test/llada_instruct/countdown_256.jsonl` (model GSAI-ML/LLaDA-8B-Instruct, checkpoint `none`)
  - test: `bash scripts/eval_test.sh llada_instruct none countdown '256' 0,1,2,3`
- GSM8K 256, GSM8K 512: `results/test/llada_instruct/gsm8k_256.jsonl`, `results/test/llada_instruct/gsm8k_512.jsonl` (model GSAI-ML/LLaDA-8B-Instruct, checkpoint `none`)
  - test: `bash scripts/eval_test.sh llada_instruct none gsm8k '256 512' 0,1,2,3`
- MATH500 256, MATH500 512: `results/test/llada_instruct/math_256.jsonl`, `results/test/llada_instruct/math_512.jsonl` (model GSAI-ML/LLaDA-8B-Instruct, checkpoint `none`)
  - test: `bash scripts/eval_test.sh llada_instruct none math '256 512' 0,1,2,3`
- HumanEval 256: `results/test/llada_instruct/humaneval_256.jsonl` (model GSAI-ML/LLaDA-8B-Instruct, checkpoint `none`)
  - test: `bash scripts/eval_test.sh llada_instruct none humaneval '256' 0,1,2,3`
- MBPP 256: `results/test/llada_instruct/mbpp_256.jsonl` (model GSAI-ML/LLaDA-8B-Instruct, checkpoint `none`)
  - test: `bash scripts/eval_test.sh llada_instruct none mbpp '256' 0,1,2,3`

## + Diffu-GRPO
- Sudoku 256: `results/test/diffu_grpo_sudoku/sudoku_256.jsonl` (model GSAI-ML/LLaDA-8B-Instruct, checkpoint `runs/diffu_grpo_sudoku/checkpoint-1240`)
  - train: `bash configs/baselines/diffu_grpo_sudoku.sh`
  - selection: best dev accuracy 17.84 over 16 checkpoints (`paper/select_checkpoints.py`)
  - test: `bash scripts/eval_test.sh diffu_grpo_sudoku runs/diffu_grpo_sudoku/checkpoint-1240 sudoku '256' 0,1,2,3`
- Countdown 256: `results/test/diffu_grpo_countdown/countdown_256.jsonl` (model GSAI-ML/LLaDA-8B-Instruct, checkpoint `runs/diffu_grpo_countdown/checkpoint-1488`)
  - train: `bash configs/baselines/diffu_grpo_countdown.sh`
  - selection: best dev accuracy 26.17 over 13 checkpoints (`paper/select_checkpoints.py`)
  - test: `bash scripts/eval_test.sh diffu_grpo_countdown runs/diffu_grpo_countdown/checkpoint-1488 countdown '256' 0,1,2,3`
- GSM8K 256, GSM8K 512: `results/test/diffu_grpo_gsm8k/gsm8k_256.jsonl`, `results/test/diffu_grpo_gsm8k/gsm8k_512.jsonl` (model GSAI-ML/LLaDA-8B-Instruct, checkpoint `runs/diffu_grpo_gsm8k/checkpoint-4464`)
  - train: `bash configs/baselines/diffu_grpo_gsm8k.sh`
  - selection: best dev accuracy 83.60 over 21 checkpoints (`paper/select_checkpoints.py`)
  - test: `bash scripts/eval_test.sh diffu_grpo_gsm8k runs/diffu_grpo_gsm8k/checkpoint-4464 gsm8k '256 512' 0,1,2,3`
- MATH500 256, MATH500 512: `results/test/diffu_grpo_math/math_256.jsonl`, `results/test/diffu_grpo_math/math_512.jsonl` (model GSAI-ML/LLaDA-8B-Instruct, checkpoint `runs/diffu_grpo_math/checkpoint-5952`)
  - train: `bash configs/baselines/diffu_grpo_math.sh`
  - selection: best math_dev2 accuracy 35.00 over 18 checkpoints (`paper/select_checkpoints.py`)
  - test: `bash scripts/eval_test.sh diffu_grpo_math runs/diffu_grpo_math/checkpoint-5952 math '256 512' 0,1,2,3`
- HumanEval 256: `results/test/diffu_grpo_code/humaneval_256.jsonl` (model GSAI-ML/LLaDA-8B-Instruct, checkpoint `runs/diffu_grpo_code/checkpoint-496`)
  - train: `bash configs/baselines/diffu_grpo_code.sh`
  - selection: best dev accuracy 39.40 over 6 checkpoints (`paper/select_checkpoints.py`)
  - test: `bash scripts/eval_test.sh diffu_grpo_code runs/diffu_grpo_code/checkpoint-496 humaneval '256' 0,1,2,3`
- MBPP 256: `results/test/diffu_grpo_code/mbpp_256.jsonl` (model GSAI-ML/LLaDA-8B-Instruct, checkpoint `runs/diffu_grpo_code/checkpoint-496`)
  - train: `bash configs/baselines/diffu_grpo_code.sh`
  - selection: best dev accuracy 39.40 over 6 checkpoints (`paper/select_checkpoints.py`)
  - test: `bash scripts/eval_test.sh diffu_grpo_code runs/diffu_grpo_code/checkpoint-496 mbpp '256' 0,1,2,3`

## + VRPO
- Sudoku 256: `results/test/vrpo/sudoku_256.jsonl` (model GSAI-ML/LLaDA-1.5, checkpoint `none`)
  - test: `BASE_MODEL=GSAI-ML/LLaDA-1.5 bash scripts/eval_test.sh vrpo none sudoku '256' 0,1,2,3`
- Countdown 256: `results/test/vrpo/countdown_256.jsonl` (model GSAI-ML/LLaDA-1.5, checkpoint `none`)
  - test: `BASE_MODEL=GSAI-ML/LLaDA-1.5 bash scripts/eval_test.sh vrpo none countdown '256' 0,1,2,3`
- GSM8K 256, GSM8K 512: `results/test/vrpo/gsm8k_256.jsonl`, `results/test/vrpo/gsm8k_512.jsonl` (model GSAI-ML/LLaDA-1.5, checkpoint `none`)
  - test: `BASE_MODEL=GSAI-ML/LLaDA-1.5 bash scripts/eval_test.sh vrpo none gsm8k '256 512' 0,1,2,3`
- MATH500 256, MATH500 512: `results/test/vrpo/math_256.jsonl`, `results/test/vrpo/math_512.jsonl` (model GSAI-ML/LLaDA-1.5, checkpoint `none`)
  - test: `BASE_MODEL=GSAI-ML/LLaDA-1.5 bash scripts/eval_test.sh vrpo none math '256 512' 0,1,2,3`
- HumanEval 256: `results/test/vrpo/humaneval_256.jsonl` (model GSAI-ML/LLaDA-1.5, checkpoint `none`)
  - test: `BASE_MODEL=GSAI-ML/LLaDA-1.5 bash scripts/eval_test.sh vrpo none humaneval '256' 0,1,2,3`
- MBPP 256: `results/test/vrpo/mbpp_256.jsonl` (model GSAI-ML/LLaDA-1.5, checkpoint `none`)
  - test: `BASE_MODEL=GSAI-ML/LLaDA-1.5 bash scripts/eval_test.sh vrpo none mbpp '256' 0,1,2,3`

## + wd1
- Sudoku 256: `results/test/wd1_sudoku/sudoku_256.jsonl` (model GSAI-ML/LLaDA-8B-Instruct, checkpoint `runs/wd1_sudoku/checkpoint-7560`)
  - train: `bash configs/baselines/wd1_sudoku.sh`
  - selection: best dev accuracy 54.90 over 16 checkpoints (`paper/select_checkpoints.py`)
  - test: `bash scripts/eval_test.sh wd1_sudoku runs/wd1_sudoku/checkpoint-7560 sudoku '256' 0,1,2,3`
- Countdown 256: `results/test/wd1_countdown/countdown_256.jsonl` (model GSAI-ML/LLaDA-8B-Instruct, checkpoint `runs/wd1_countdown/checkpoint-5292`)
  - train: `bash configs/baselines/wd1_countdown.sh`
  - selection: best dev accuracy 49.61 over 12 checkpoints (`paper/select_checkpoints.py`)
  - test: `bash scripts/eval_test.sh wd1_countdown runs/wd1_countdown/checkpoint-5292 countdown '256' 0,1,2,3`
- GSM8K 256, GSM8K 512: `results/test/wd1_gsm8k/gsm8k_256.jsonl`, `results/test/wd1_gsm8k/gsm8k_512.jsonl` (model GSAI-ML/LLaDA-8B-Instruct, checkpoint `runs/wd1_gsm8k/checkpoint-9828`)
  - train: `bash configs/baselines/wd1_gsm8k.sh`
  - selection: best dev accuracy 87.20 over 21 checkpoints (`paper/select_checkpoints.py`)
  - test: `bash scripts/eval_test.sh wd1_gsm8k runs/wd1_gsm8k/checkpoint-9828 gsm8k '256 512' 0,1,2,3`
- MATH500 256, MATH500 512: `results/test/wd1_math/math_256.jsonl`, `results/test/wd1_math/math_512.jsonl` (model GSAI-ML/LLaDA-8B-Instruct, checkpoint `runs/wd1_math/checkpoint-9072`)
  - train: `bash configs/baselines/wd1_math.sh`
  - selection: best math_dev2 accuracy 35.00 over 18 checkpoints (`paper/select_checkpoints.py`)
  - test: `bash scripts/eval_test.sh wd1_math runs/wd1_math/checkpoint-9072 math '256 512' 0,1,2,3`
- HumanEval 256: `results/test/wd1_code/humaneval_256.jsonl` (model GSAI-ML/LLaDA-8B-Instruct, checkpoint `runs/wd1_code/checkpoint-756`)
  - train: `bash configs/baselines/wd1_code.sh`
  - selection: best dev accuracy 41.40 over 6 checkpoints (`paper/select_checkpoints.py`)
  - test: `bash scripts/eval_test.sh wd1_code runs/wd1_code/checkpoint-756 humaneval '256' 0,1,2,3`
- MBPP 256: `results/test/wd1_code/mbpp_256.jsonl` (model GSAI-ML/LLaDA-8B-Instruct, checkpoint `runs/wd1_code/checkpoint-756`)
  - train: `bash configs/baselines/wd1_code.sh`
  - selection: best dev accuracy 41.40 over 6 checkpoints (`paper/select_checkpoints.py`)
  - test: `bash scripts/eval_test.sh wd1_code runs/wd1_code/checkpoint-756 mbpp '256' 0,1,2,3`

## + d-TreeRPO
- Sudoku 256: `results/test/dtreerpo_sudoku/sudoku_256.jsonl` (model GSAI-ML/LLaDA-8B-Instruct, checkpoint `runs/dtreerpo_sudoku/checkpoint-5040`)
  - train: `bash configs/baselines/dtreerpo_sudoku.sh`
  - selection: best dev accuracy 56.64 over 14 checkpoints (`paper/select_checkpoints.py`)
  - test: `bash scripts/eval_test.sh dtreerpo_sudoku runs/dtreerpo_sudoku/checkpoint-5040 sudoku '256' 0,1,2,3`
- Countdown 256: `results/test/dtreerpo_countdown/countdown_256.jsonl` (model GSAI-ML/LLaDA-8B-Instruct, checkpoint `runs/dtreerpo_countdown/checkpoint-4320`)
  - train: `bash configs/baselines/dtreerpo_countdown.sh`
  - selection: best dev accuracy 33.98 over 12 checkpoints (`paper/select_checkpoints.py`)
  - test: `bash scripts/eval_test.sh dtreerpo_countdown runs/dtreerpo_countdown/checkpoint-4320 countdown '256' 0,1,2,3`
- GSM8K 256, GSM8K 512: `results/test/dtreerpo_gsm8k/gsm8k_256.jsonl`, `results/test/dtreerpo_gsm8k/gsm8k_512.jsonl` (model GSAI-ML/LLaDA-8B-Instruct, checkpoint `runs/dtreerpo_gsm8k/checkpoint-1800`)
  - train: `bash configs/baselines/dtreerpo_gsm8k.sh`
  - selection: best dev accuracy 83.80 over 21 checkpoints (`paper/select_checkpoints.py`)
  - test: `bash scripts/eval_test.sh dtreerpo_gsm8k runs/dtreerpo_gsm8k/checkpoint-1800 gsm8k '256 512' 0,1,2,3`
- MATH500 256, MATH500 512: `results/test/dtreerpo_math/math_256.jsonl`, `results/test/dtreerpo_math/math_512.jsonl` (model GSAI-ML/LLaDA-8B-Instruct, checkpoint `runs/dtreerpo_math/checkpoint-2160`)
  - train: `bash configs/baselines/dtreerpo_math.sh`
  - selection: best math_dev2 accuracy 33.30 over 18 checkpoints (`paper/select_checkpoints.py`)
  - test: `bash scripts/eval_test.sh dtreerpo_math runs/dtreerpo_math/checkpoint-2160 math '256 512' 0,1,2,3`

## + DGA (Ours)
- Sudoku 256: `results/test/dga_sudoku/sudoku_256.jsonl` (model GSAI-ML/LLaDA-8B-Instruct, checkpoint `runs/dga_sudoku/ckpt-170`)
  - train: `bash configs/dga_sudoku.sh`
  - selection: best dev accuracy 98.74 over 18 checkpoints (`paper/select_checkpoints.py`)
  - test: `bash scripts/eval_test.sh dga_sudoku runs/dga_sudoku/ckpt-170 sudoku '256' 0,1,2,3`
- Countdown 256: `results/test/dga_countdown/countdown_256.jsonl` (model GSAI-ML/LLaDA-8B-Instruct, checkpoint `runs/dga_countdown/ckpt-150`)
  - train: `bash configs/dga_countdown.sh`
  - selection: best dev accuracy 66.02 over 15 checkpoints (`paper/select_checkpoints.py`)
  - test: `bash scripts/eval_test.sh dga_countdown runs/dga_countdown/ckpt-150 countdown '256' 0,1,2,3`
- GSM8K 256, GSM8K 512: `results/test/dga_gsm8k/gsm8k_256.jsonl`, `results/test/dga_gsm8k/gsm8k_512.jsonl` (model GSAI-ML/LLaDA-8B-Instruct, checkpoint `runs/dga_gsm8k/ckpt-220`)
  - train: `bash configs/dga_gsm8k.sh`
  - selection: best dev accuracy 87.00 over 12 checkpoints (`paper/select_checkpoints.py`)
  - test: `bash scripts/eval_test.sh dga_gsm8k runs/dga_gsm8k/ckpt-220 gsm8k '256 512' 0,1,2,3`
- MATH500 256, MATH500 512: `results/test/dga_math/math_256.jsonl`, `results/test/dga_math/math_512.jsonl` (model GSAI-ML/LLaDA-8B-Instruct, checkpoint `runs/dga_math/ckpt-60`)
  - train: `bash configs/dga_math.sh`
  - selection: best math_dev2 accuracy 36.60 over 10 checkpoints (`paper/select_checkpoints.py`)
  - test: `bash scripts/eval_test.sh dga_math runs/dga_math/ckpt-60 math '256 512' 0,1,2,3`
- HumanEval 256: `results/test/dga_code/humaneval_256.jsonl` (model GSAI-ML/LLaDA-8B-Instruct, checkpoint `runs/dga_code/ckpt-60`)
  - train: `bash configs/dga_code.sh`
  - selection: best dev accuracy 46.00 over 6 checkpoints (`paper/select_checkpoints.py`)
  - test: `bash scripts/eval_test.sh dga_code runs/dga_code/ckpt-60 humaneval '256' 0,1,2,3`
- MBPP 256: `results/test/dga_code/mbpp_256.jsonl` (model GSAI-ML/LLaDA-8B-Instruct, checkpoint `runs/dga_code/ckpt-60`)
  - train: `bash configs/dga_code.sh`
  - selection: best dev accuracy 46.00 over 6 checkpoints (`paper/select_checkpoints.py`)
  - test: `bash scripts/eval_test.sh dga_code runs/dga_code/ckpt-60 mbpp '256' 0,1,2,3`
