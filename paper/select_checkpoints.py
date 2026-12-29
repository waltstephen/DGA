"""Dev-only checkpoint selection of every training run (paper/common.py select): the checkpoint each run is tested
with, its selection score and the rollouts it was trained on, next to the checkpoint recorded in the run's test
results (results/test/<tag>/meta.json).
usage: python paper/select_checkpoints.py [--md paper_outputs/selection.md]"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

RUNS = [f"dga_{t}" for t in C.TASKS] + [f"{p}_{t}" for p in ("diffu_grpo", "wd1") for t in C.TASKS] + \
    [f"dtreerpo_{t}" for t in C.TASKS if t != "code"] + \
    ["ablation_gsm8k_no_energy", "ablation_gsm8k_kl", "ablation_gsm8k_no_clip", "ablation_countdown_no_energy",
     "ablation_sudoku_no_energy"]
TEST_SETUP = {"gsm8k": ("gsm8k", 512), "math": ("math", 256), "countdown": ("countdown", 256),
              "sudoku": ("sudoku", 256), "code": ("humaneval", 256)}


def tested(run):
    """Checkpoint recorded in the run's test results (test tag = run name)."""
    task = C.run_args(run)["task"] if os.path.exists(os.path.join(C.RUNS, run, "args.json")) else \
        C.json.load(open(os.path.join(C.RUNS, run, "launch_info.json")))["task"]
    t, L = TEST_SETUP[task]
    return C.test_meta(run, t, L)["checkpoint"]


def main():
    out = ["# Checkpoint selection", "",
           "Rule (paper/common.py `select`): best dev accuracy (greedy, length 256; MATH: the 2,000-problem MATH "
           "selection set) among the run's checkpoints; baselines only among checkpoints within 1.01 x DGA's rollout "
           "budget for the task. Ties -> fewer rollouts.", "",
           "| run | selected checkpoint | split | dev acc. | rollouts | candidates | tested checkpoint |",
           "|---|---|---|---|---|---|---|"]
    for run in RUNS:
        s = C.select(run)
        t = tested(run)
        out.append(f"| {run} | `{s['ckpt']}` | {s['split']} | {s['score']:.2f} | {s['rollouts']:,} | "
                   f"{s['candidates']} | `{t}`{'' if t == s['ckpt'] else ' (MISMATCH)'} |")
    out += ["", "Rollout budgets (DGA's completed rollouts per task): "
            + ", ".join(f"{C.TASK_NAME[t]} {C.budget(t):,}" for t in C.TASKS) + "."]
    txt = "\n".join(out)
    print(txt)
    if "--md" in sys.argv:
        C.write(sys.argv[sys.argv.index("--md") + 1], txt)


if __name__ == "__main__":
    main()
