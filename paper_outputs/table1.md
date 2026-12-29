Table 1: Pass@1 (%) on logical, mathematical and coding benchmarks. All methods start from LLaDA-8B-Instruct; generation length 256 for every task plus 512 for GSM8K and MATH500. Best per column in bold. VRPO = the VRPO-trained checkpoint GSAI-ML/LLaDA-1.5, evaluated with the same harness. d-TreeRPO's implementation has no code-generation task.

| Method | Sudoku 256 | Countdown 256 | GSM8K 256 | GSM8K 512 | MATH500 256 | MATH500 512 | HumanEval 256 | MBPP 256 |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| LLaDA-8B-Instruct | 6.9 | 17.6 | 76.6 | 80.0 | 33.0 | 35.8 | 32.9 | 40.5 |
| + Diffu-GRPO | 16.5 | 23.0 | 79.7 | 81.3 | 36.2 | **39.4** | 35.4 | 39.7 |
| + VRPO | 8.7 | 18.0 | 79.7 | 81.1 | 32.2 | 37.2 | 35.4 | 42.8 |
| + wd1 | 57.4 | 59.0 | 78.5 | 78.8 | 33.4 | 36.4 | **36.0** | 42.4 |
| + d-TreeRPO | 57.3 | 32.0 | 77.9 | 80.4 | 34.8 | 36.4 | – | – |
| **+ DGA (Ours)** | **91.6** | **76.6** | **82.9** | **83.4** | **36.6** | 38.2 | 34.8 | **45.9** |
| Improvement | (+84.7) | (+59.0) | (+6.3) | (+3.4) | (+3.6) | (+2.4) | (+1.8) | (+5.4) |
