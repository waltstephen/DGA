"""Shared helpers of the table / figure scripts: paths, record loaders, rollout budgets and checkpoint selection.
Every path is relative to the repository root."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "runs")
RESULTS = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "paper_outputs")
TASKS = ("gsm8k", "math", "countdown", "sudoku", "code")
TASK_NAME = {"gsm8k": "GSM8K", "math": "MATH", "countdown": "Countdown", "sudoku": "Sudoku", "code": "code"}
# Table 1 rows: (row id, label, run / test-tag prefix); base model rows use one test tag for every column
METHODS = [("base", "LLaDA-8B-Instruct", "llada_instruct"), ("d1", "+ Diffu-GRPO", "diffu_grpo"),
           ("vrpo", "+ VRPO", "vrpo"), ("wd1", "+ wd1", "wd1"), ("dtreerpo", "+ d-TreeRPO", "dtreerpo"),
           ("dga", "+ DGA (Ours)", "dga")]
BASE_ROWS = ("base", "vrpo")
CODE_TESTS = ("humaneval", "mbpp")
# d-TreeRPO's implementation has no code-generation task
NO_CELL = {("dtreerpo", t) for t in CODE_TESTS}
BL_LAUNCH = {"d1": "d1", "wd1": "wd1", "dtreerpo": "dtreerpo"}


def jl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def rel(path):
    return os.path.relpath(os.path.abspath(path), ROOT)


def run_args(run):
    return json.load(open(os.path.join(RUNS, run, "args.json")))


def rollouts_per_iteration(run):
    a = run_args(run)
    return a["prompts"] * a["K"] * a["world"]


def budget(task):
    """DGA's rollout budget for a task = completed rollouts of the final DGA run (shared by every method)."""
    a = run_args(f"dga_{task}")
    return (a["stop_it"] or a["iters"]) * rollouts_per_iteration(f"dga_{task}")


def test_tag(row, prefix, task):
    """results/test/<tag> of a Table 1 cell (task = gsm8k / math / countdown / sudoku / humaneval / mbpp)."""
    if row in BASE_ROWS:
        return prefix
    return f"{prefix}_code" if task in CODE_TESTS else f"{prefix}_{task}"


def test_rows(tag, task, length):
    """{item key: (num, den)} of one test setup, or None if absent."""
    p = os.path.join(RESULTS, "test", tag, f"{task}_{length}.jsonl")
    if not os.path.exists(p):
        return None
    return {r["key"]: (r["num"], r["den"]) for r in jl(p)}


def accuracy(rows):
    return 100.0 * sum(v[0] for v in rows.values()) / sum(v[1] for v in rows.values())


def test_meta(tag, task, length):
    return json.load(open(os.path.join(RESULTS, "test", tag, "meta.json")))["setups"][f"{task}_{length}"]


def math_dev2():
    return jl(os.path.join(RESULTS, "selection", "math_dev2.jsonl"))


def select(run):
    """Dev-only checkpoint selection of a training run. Returns {ckpt, score, split, rollouts, candidates}.
    DGA runs (args.json): best greedy dev accuracy (runs/<run>/dev.jsonl, it > 0), ties -> fewer iterations; MATH:
    best accuracy on the 2,000-problem MATH selection set (results/selection/math_dev2.jsonl).
    Baselines (launch_info.json): best dev accuracy at length 256 (runs/<run>/dev_curve.jsonl) among the checkpoints
    within 1.01 x DGA's rollout budget for the task (the 1% absorbs the baselines' generation-round granularity),
    ties -> fewer rollouts; MATH: best math_dev2 accuracy among those checkpoints."""
    d = os.path.join(RUNS, run)
    if os.path.exists(os.path.join(d, "args.json")):
        task, per_it = run_args(run)["task"], rollouts_per_iteration(run)
        if task == "math":
            cand = [(r["acc"], -int(r["ckpt"].rsplit("-", 1)[1]), r["ckpt"]) for r in math_dev2()
                    if r["ckpt"].startswith(f"runs/{run}/")]
            split = "math_dev2"
        else:
            cand = [(r["dev"], -r["it"], f"runs/{run}/ckpt-{r['it']}") for r in jl(os.path.join(d, "dev.jsonl"))
                    if r["it"] > 0]
            split = "dev"
        score, neg_it, ck = max(cand)
        return {"ckpt": ck, "score": score, "split": split, "rollouts": -neg_it * per_it, "candidates": len(cand)}
    info = json.load(open(os.path.join(d, "launch_info.json")))
    task, rps = info["task"], info["rollouts_per_step"]
    lim = 1.01 * budget(task)

    def step(ck):
        return int(ck.rsplit("-", 1)[1])

    if task == "math":
        cand = [(r["acc"], -step(r["ckpt"]), r["ckpt"]) for r in math_dev2()
                if r["ckpt"].startswith(f"runs/{run}/") and step(r["ckpt"]) * rps <= lim]
        split = "math_dev2"
    else:
        cand = [(r["acc"], -step(r["ckpt"]), r["ckpt"]) for r in jl(os.path.join(d, "dev_curve.jsonl"))
                if r.get("len", 256) == 256 and step(r["ckpt"]) * rps <= lim]
        split = "dev"
    score, neg_step, ck = max(cand)
    return {"ckpt": ck, "score": score, "split": split, "rollouts": round(-neg_step * rps), "candidates": len(cand)}


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text if text.endswith("\n") else text + "\n")
