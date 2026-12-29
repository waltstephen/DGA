w/o Energy across tasks: test Pass@1 (%) of the final DGA run and of the identical run without the learned energy (--energy 0).

| Task | Length | Full DGA | w/o Energy | Δ | Groups with identical rewards (Full run) | Groups with no correct rollout (Full run) |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| GSM8K | 512 | 83.4 | 83.6 | +0.2 | 60% | 4% |
| Countdown | 256 | 76.6 | 71.1 | -5.5 | 47% | 32% |
| Sudoku | 256 | 91.6 | 90.3 | -1.3 | 23% | 11% |

Selection: best dev checkpoint of each run (paper/select_checkpoints.py). In a group with identical rewards the policy update has no reward contrast; there only the energy term can reweight the K samples (Sudoku's per-cell weights still act there).
