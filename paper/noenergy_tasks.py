"""w/o Energy across tasks (companion of Table 2): each task's final DGA run vs the same run without the learned
energy (--energy 0; identical flags, seed, problem order, iteration schedule and rollouts per iteration), each selected
by its best dev checkpoint and tested at the task's Table 1 length (GSM8K: 512, the Table 2 column). Extra columns
from the Full run's training log (runs/<run>/train.jsonl, mean over iterations): share of groups (K rollouts of one
prompt) whose shaped rewards R = verifier + fmt_w * format are all identical ('zero_std'), and share of groups without
any correct rollout (1 - pass@K).
usage: python paper/noenergy_tasks.py [--md paper_outputs/noenergy_tasks.md]"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

ROWS = [("GSM8K", "gsm8k", 512, "dga_gsm8k", "ablation_gsm8k_no_energy"),
        ("Countdown", "countdown", 256, "dga_countdown", "ablation_countdown_no_energy"),
        ("Sudoku", "sudoku", 256, "dga_sudoku", "ablation_sudoku_no_energy")]


def contrast(run):
    L = C.jl(os.path.join(C.RUNS, run, "train.jsonl"))
    return 100 * sum(d["zero_std"] for d in L) / len(L), 100 * sum(1 - d["pass@K"] for d in L) / len(L)


def table():
    out = ["w/o Energy across tasks: test Pass@1 (%) of the final DGA run and of the identical run without the learned "
           "energy (--energy 0).", "",
           "| Task | Length | Full DGA | w/o Energy | Δ | Groups with identical rewards (Full run) | Groups with no "
           "correct rollout (Full run) |", "|---|:-:|:-:|:-:|:-:|:-:|:-:|"]
    res = {}
    for name, task, L, full, abl in ROWS:
        fr, ar = C.test_rows(full, task, L), C.test_rows(abl, task, L)
        assert set(fr) == set(ar)
        for run in (full, abl):
            assert C.test_meta(run, task, L)["checkpoint"] == C.select(run)["ckpt"], run
        fa, aa = C.accuracy(fr), C.accuracy(ar)
        z, w = contrast(full)
        res[task] = dict(full=fa, no_energy=aa, zero_std=z, no_correct=w)
        out.append(f"| {name} | {L} | {fa:.1f} | {aa:.1f} | {aa - fa:+.1f} | {z:.0f}% | {w:.0f}% |")
    out += ["", "Selection: best dev checkpoint of each run (paper/select_checkpoints.py). In a group with identical "
            "rewards the policy update has no reward contrast; there only the energy term can reweight the K samples "
            "(Sudoku's per-cell weights still act there)."]
    return out, res


def main():
    out, _ = table()
    txt = "\n".join(out)
    print(txt)
    if "--md" in sys.argv:
        C.write(sys.argv[sys.argv.index("--md") + 1], txt)


if __name__ == "__main__":
    main()
