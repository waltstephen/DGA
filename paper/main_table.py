"""Table 1: Pass@1 (%) on Sudoku 256, Countdown 256, GSM8K 256 / 512, MATH500 256 / 512, HumanEval 256, MBPP 256,
computed from the per-item test rows results/test/<tag>/<task>_<len>.jsonl (scripts/score_generations.py: d1's
parsers on the d1-harness generations). Best value per column in bold; Improvement = DGA minus LLaDA-8B-Instruct.
Also writes the provenance of every cell (rows file, model, checkpoint, train config, selection, test command).
usage: python paper/main_table.py [--md paper_outputs/table1.md] [--prov paper_outputs/table1_provenance.md]"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

COLS = [("sudoku", "Sudoku", 256), ("countdown", "Countdown", 256), ("gsm8k", "GSM8K", 256), ("gsm8k", "GSM8K", 512),
        ("math", "MATH500", 256), ("math", "MATH500", 512), ("humaneval", "HumanEval", 256), ("mbpp", "MBPP", 256)]
DASH = "–"
CAPTION = ("Table 1: Pass@1 (%) on logical, mathematical and coding benchmarks. All methods start from "
           "LLaDA-8B-Instruct; generation length 256 for every task plus 512 for GSM8K and MATH500. Best per column in "
           "bold. VRPO = the VRPO-trained checkpoint GSAI-ML/LLaDA-1.5, evaluated with the same harness. d-TreeRPO's "
           "implementation has no code-generation task.")


def values():
    v = {}
    for row, _, prefix in C.METHODS:
        for task, _, L in COLS:
            if (row, task) in C.NO_CELL:
                v[(row, task, L)] = None
                continue
            rows = C.test_rows(C.test_tag(row, prefix, task), task, L)
            assert rows is not None, (row, task, L)
            v[(row, task, L)] = C.accuracy(rows)
    return v


def table1():
    v = values()
    best = {(t, L): max(x for (r, t2, L2), x in v.items() if (t2, L2) == (t, L) and x is not None) for t, _, L in COLS}
    out = [CAPTION, "", "| Method | " + " | ".join(f"{n} {L}" for _, n, L in COLS) + " |",
           "|---|" + ":-:|" * len(COLS)]
    for row, name, _ in C.METHODS:
        cells = []
        for task, _, L in COLS:
            x = v[(row, task, L)]
            s = DASH if x is None else f"{x:.1f}"
            cells.append(f"**{s}**" if x is not None and x == best[(task, L)] else s)
        name = f"**{name}**" if row == "dga" else name
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    imp = []
    for task, _, L in COLS:
        base = v[(C.METHODS[0][0], task, L)]
        imp.append(f"({v[('dga', task, L)] - base:+.1f})")
    out.append("| Improvement | " + " | ".join(imp) + " |")
    return out, v


def provenance():
    out = ["# Provenance of every Table 1 cell", "",
           "Test protocol: `scripts/eval_test.sh` runs the d1 evaluation harness "
           "(`artifacts/baselines/d1/eval/eval.py`) with "
           "4 ranks x batch 16, greedy, block 32, steps = length / 2, and `scripts/score_generations.py` scores the "
           "generations with d1's parsers into the per-item rows below (generations: Hugging Face dataset "
           "YijiaFan/DGA-artifacts, `test_generations/<tag>/`). Checkpoint selection: `paper/select_checkpoints.py`. "
           "GPU ids and ports in the commands are free choices.", ""]
    for row, name, prefix in C.METHODS:
        out.append(f"## {name}")
        groups = {}
        for task, cname, L in COLS:
            if (row, task) in C.NO_CELL:
                continue
            groups.setdefault((C.test_tag(row, prefix, task), task), []).append((cname, L))
        for (tag, task), cells in groups.items():
            m = C.test_meta(tag, task, cells[0][1])
            label = ", ".join(f"{n} {L}" for n, L in cells)
            files = ", ".join(f"`results/test/{tag}/{task}_{L}.jsonl`" for _, L in cells)
            out.append(f"- {label}: {files} (model {m['model']}, checkpoint `{m['checkpoint'] or 'none'}`)")
            if m["checkpoint"]:
                run = m["checkpoint"].split("/")[1]
                cfg = f"configs/{run}.sh" if run.startswith("dga_") else f"configs/baselines/{run}.sh"
                s = C.select(run)
                out.append(f"  - train: `bash {cfg}`")
                out.append(f"  - selection: best {s['split']} accuracy {s['score']:.2f} over {s['candidates']} "
                           f"checkpoints (`paper/select_checkpoints.py`)")
            env = f"BASE_MODEL={m['model']} " if m["model"] != "GSAI-ML/LLaDA-8B-Instruct" else ""
            lens = " ".join(str(L) for _, L in cells)
            out.append(f"  - test: `{env}bash scripts/eval_test.sh {tag} {m['checkpoint'] or 'none'} {task} "
                       f"'{lens}' 0,1,2,3`")
        out.append("")
    return out


def main():
    t, _ = table1()
    txt = "\n".join(t)
    print(txt)
    if "--md" in sys.argv:
        C.write(sys.argv[sys.argv.index("--md") + 1], txt)
    if "--prov" in sys.argv:
        C.write(sys.argv[sys.argv.index("--prov") + 1], "\n".join(provenance()))


if __name__ == "__main__":
    main()
