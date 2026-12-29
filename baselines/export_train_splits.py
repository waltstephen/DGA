"""Export the shared TRAIN splits (dga.tasks.load_split(task, 'train')) with the raw fields the official
baselines (d1 / wd1 / d-TreeRPO) need, so every method trains on exactly the same problems.

Run in the DGA env (requirements.txt):  python baselines/export_train_splits.py [TASK ...]
(default: every task in dga.tasks.TASKS; existing files of tasks not named are left untouched).
Writes $DGA_DATA/{task}_train.jsonl (default <repo>/artifacts/data; the released files are in the Hugging Face dataset
YijiaFan/DGA-artifacts under data/):
  gsm8k:     {"question", "answer"}   (answer = full GSM8K solution string incl. '#### N')
  math:      {"problem", "solution"}  (prompts > 400 tokens under the shared eval prompt dropped, as train.py)
  countdown: {"nums", "target"}
  sudoku:    {"Puzzle", "Solution"}
  code:      {"question", "solution", "test"}  (KodCode-Light-RL-10K: d1's train part of train_test_split(0.1, seed=42),
             9,000 rows in d1's order, minus prompts > 400 tokens under the shared eval prompt (MBPP system prompt),
             as train.py --max_prompt_tokens 400: 5,985 rows. Dev = d1's held-out part, see dga.tasks._code_split)
"""
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from datasets import load_dataset  # noqa: E402

from dga import llada, tasks  # noqa: E402

MAX_PROMPT_TOKENS = 400  # train.py --max_prompt_tokens default (math and code only)
SUDOKU_PREFIX = "Solve the following Sudoku puzzle: "


def raw_pool(task):
    """(pool items exactly as dga.tasks builds them, raw records aligned index-by-index)."""
    if task == "gsm8k":
        pool = tasks._gsm_items("train")
        raw = [{"question": x["question"], "answer": x["answer"]}
               for x in load_dataset("gsm8k", "main", split="train")]
    elif task == "math":
        pool = tasks._math_train_items()
        raw = []
        for x in load_dataset("ankner/math-500", split="train"):
            try:
                ans = tasks.remove_boxed(tasks.last_boxed_only_string(x["solution"]))
            except Exception:
                ans = None
            if ans:
                raw.append({"problem": x["problem"], "solution": x["solution"]})
    elif task == "countdown":
        pool = tasks._countdown_train_items()[:200000]
        raw = [{"nums": list(it["gt"][0]), "target": int(it["gt"][1])} for it in pool]
    elif task == "sudoku":
        test_p = {it["question"] for it in tasks._sudoku_items(os.path.join(tasks.D1_DATA, "4x4_test_sudoku.csv"))}
        pool = [it for it in tasks._sudoku_items(os.path.join(tasks.D1_DATA, "4x4_sudoku_unique_puzzles.csv"))
                if it["question"] not in test_p][:300000]
        raw = []
        for it in pool:
            q = it["question"]
            assert q.startswith(SUDOKU_PREFIX) and q.endswith("\n")
            raw.append({"Puzzle": q[len(SUDOKU_PREFIX):-1], "Solution": it["gt"]})
    elif task == "code":
        sp = tasks.kodcode_split()["train"]
        pool = tasks._code_items(sp)
        raw = [{"question": q, "solution": s, "test": t} for q, s, t in zip(sp["question"], sp["solution"], sp["test"])]
    else:
        raise ValueError(task)
    assert len(pool) == len(raw), (task, len(pool), len(raw))
    return pool, raw


def main():
    out_dir = os.environ.get("DGA_DATA", os.path.join(os.environ.get("DGA_ARTIFACTS", os.path.join(ROOT, "artifacts")),
                                                      "data"))
    os.makedirs(out_dir, exist_ok=True)
    tok = llada.load_tokenizer()
    for task in sys.argv[1:] or tasks.TASKS:
        pool, raw = raw_pool(task)
        if task == "code":  # all of d1's train rows (in d1's order); the code dev split is d1's held-out part
            tr_idx = list(range(len(pool)))
        else:
            idx = list(range(len(pool)))
            random.Random(1234).shuffle(idx)  # identical to dga.tasks.load_split
            tr_idx = idx[tasks.DEV_SIZE[task]:]
        train = tasks.load_split(task, "train")
        dev_q = {(it["question"], str(it["gt"])) for it in tasks.load_split(task, "dev")}
        assert len(train) == len(tr_idx)
        for j, i in zip(train, tr_idx):
            assert j["question"] == pool[i]["question"] and j["gt"] == pool[i]["gt"], (task, i)
        rows = [raw[i] for i in tr_idx]
        if task == "gsm8k":
            for r, j in zip(rows, train):
                assert r["question"] == j["question"]
        if task in ("math", "code"):
            keep = [len(tok(tasks.build_prompt(tok, task, j["question"]), add_special_tokens=False).input_ids)
                    <= MAX_PROMPT_TOKENS for j in train]
            rows = [r for r, k in zip(rows, keep) if k]
            train = [j for j, k in zip(train, keep) if k]
        n_overlap = sum((j["question"], str(j["gt"])) in dev_q for j in train)
        path = os.path.join(out_dir, f"{task}_train.jsonl")
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"{task}: wrote {len(rows)} rows -> {path} (dev overlap by (question,gt): {n_overlap})", flush=True)


if __name__ == "__main__":
    main()
