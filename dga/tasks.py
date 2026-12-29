"""Task definitions: prompts (identical to d1's eval prompts), train/dev splits, rewards (d1 eval parsers).

Rewards are computed with the *same* parsing code that d1's parse_and_get_acc.py uses for test accuracy, so the
training signal equals per-item eval correctness (sudoku: per-item cell accuracy).
Dev splits are held-out *training* problems; test sets are never used for training or selection.
code (KodCode-Light-RL-10K, d1's code RL data): reward = every unit test passes, run with pytest in fresh python
subprocesses (_code_program / _run_code); its test sets (HumanEval, MBPP) are scored by the d1 harness, not here.
The d1 evaluation code and data files are read from the patched d1 code at $DGA_ARTIFACTS/baselines/d1 (default
<repo>/artifacts; Hugging Face dataset YijiaFan/DGA-artifacts).
"""
import builtins
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from datasets import load_dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACTS = os.environ.get("DGA_ARTIFACTS", os.path.join(ROOT, "artifacts"))
D1_EVAL = os.path.join(ARTIFACTS, "baselines", "d1", "eval")
D1_DATA = os.path.join(ARTIFACTS, "baselines", "d1", "dataset")
if not os.path.isdir(D1_EVAL):
    raise ImportError(f"d1 evaluation code not found at {D1_EVAL}: download YijiaFan/DGA-artifacts to artifacts/ "
                      "(README, Installation) or set DGA_ARTIFACTS")
if D1_EVAL not in sys.path:
    sys.path.insert(0, D1_EVAL)

from gsm8k import GSM_SYSTEM_PROMPT  # noqa: E402
from math500 import MATH500_SYSTEM_PROMPT  # noqa: E402
from countdown import CTD_SYSTEM_PROMPT  # noqa: E402
from sudoku import SUDOKU_SYSTEM_PROMPT  # noqa: E402
from mbpp import MBPP_SYSTEM_PROMPT  # noqa: E402
from parsers import Parser  # noqa: E402
import parse_and_get_acc as d1acc  # noqa: E402
from parser_helper import remove_boxed, last_boxed_only_string  # noqa: E402

TASKS = ("gsm8k", "math", "countdown", "sudoku", "code")
DEV_SIZE = {"gsm8k": 500, "math": 500, "countdown": 256, "sudoku": 256, "code": 500}
# [shared protocol] code prompts longer than this (LLaDA tokens, build_prompt) are dropped from the train pool
# (train.py --max_prompt_tokens, baselines/export_train_splits.py) and from the dev split, as for math
CODE_MAX_PROMPT_TOKENS = 400


def build_prompt(tokenizer, task, question):
    """Exactly d1's GSM8KDataset.create_prompt with add_reasoning=True, num_examples=0."""
    sp = {"gsm8k": GSM_SYSTEM_PROMPT, "math": MATH500_SYSTEM_PROMPT, "countdown": CTD_SYSTEM_PROMPT,
          "sudoku": SUDOKU_SYSTEM_PROMPT, "code": MBPP_SYSTEM_PROMPT}[task]
    messages = [{"role": "user", "content": sp + "\n\n" + question}]
    return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False) + "<reasoning>"


def _gsm_items(split):
    data = load_dataset("gsm8k", "main", split=split)
    return [{"question": x["question"], "gt": Parser.extract_answer_gsm8k(x["answer"])} for x in data]


def _math_train_items():
    data = load_dataset("ankner/math-500", split="train")
    out = []
    for x in data:
        try:
            ans = remove_boxed(last_boxed_only_string(x["solution"]))
        except Exception:
            ans = None
        if ans:
            out.append({"question": x["problem"], "gt": ans})
    return out


def _math_test_items():
    data = load_dataset("HuggingFaceH4/MATH-500", split="test")
    return [{"question": x["problem"], "gt": x["answer"]} for x in data]


def _math_dev2_items(n=2000):
    """Larger MATH selection set: n problems of the MATH test split minus MATH500 (the reported test set) minus any
    problem text in the training pool; never trained on by any method. Seeded sample."""
    cfgs = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra",
            "precalculus"]
    excl = {x["problem"].strip() for x in load_dataset("HuggingFaceH4/MATH-500", split="test")}
    excl |= {x["problem"].strip() for x in load_dataset("ankner/math-500", split="train")}
    out = []
    for c in cfgs:
        for x in load_dataset("EleutherAI/hendrycks_math", c, split="test"):
            if x["problem"].strip() in excl:
                continue
            try:
                ans = remove_boxed(last_boxed_only_string(x["solution"]))
            except Exception:
                ans = None
            if ans:
                out.append({"question": x["problem"], "gt": ans})
    random.Random(4321).shuffle(out)
    return out[:n]


def _ctd_q(nums, target):
    return f"Numbers: {list(nums)}\nTarget: {target}"


def _countdown_test_items():
    out = []
    with open(os.path.join(D1_DATA, "countdown_cd3_test.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            nums = [int(n) for n in r["input"].split(",")]
            out.append({"question": _ctd_q(nums, int(r["output"])), "gt": [nums, int(r["output"])]})
    return out


def _countdown_train_items():
    data = load_dataset("Jiayi-Pan/Countdown-Tasks-3to4", split="train")
    data = data.filter(lambda x: len(x["nums"]) == 3).shuffle(seed=42)
    test_keys = {(tuple(sorted(it["gt"][0])), it["gt"][1]) for it in _countdown_test_items()}
    out = []
    for x in data:
        if (tuple(sorted(x["nums"])), x["target"]) in test_keys:
            continue
        out.append({"question": _ctd_q(x["nums"], x["target"]), "gt": [list(x["nums"]), int(x["target"])]})
    return out


def _sudoku_items(path):
    df = pd.read_csv(path, dtype={"Puzzle": str, "Solution": str})
    return [{"question": f"Solve the following Sudoku puzzle: {p}\n", "gt": s} for p, s in zip(df.Puzzle, df.Solution)]


def kodcode_split():
    """d1's split of KodCode-Light-RL-10K (diffu-grpo data_utils.get_code_questions): train_test_split(test_size=0.1,
    seed=42). 'train' (9,000 rows) = d1's code RL data; 'test' (1,000 rows, unused by d1) = our dev pool."""
    return load_dataset("KodCode/KodCode-Light-RL-10K", split="train").train_test_split(test_size=0.1, seed=42)


def _code_items(data):
    return [{"question": q, "gt": {"tests": t}} for q, t in zip(data["question"], data["test"])]


def _code_split(split):
    """train: d1's 9,000 rows in d1's order, unfiltered (the <= CODE_MAX_PROMPT_TOKENS filter is applied by train.py
    --max_prompt_tokens and by export_train_splits.py, as for math). dev: the held-out 1,000 shuffled with
    random.Random(1234), then the first DEV_SIZE whose prompt has <= CODE_MAX_PROMPT_TOKENS tokens."""
    sp = kodcode_split()
    if split == "train":
        return _code_items(sp["train"])
    if split != "dev":
        raise ValueError(f"code has no '{split}' split here (test sets HumanEval/MBPP: scripts/eval_test.sh)")
    from dga import llada
    tok = llada.load_tokenizer()
    held = _code_items(sp["test"])
    idx = list(range(len(held)))
    random.Random(1234).shuffle(idx)
    dev = [held[i] for i in idx if len(tok(build_prompt(tok, "code", held[i]["question"]),
                                           add_special_tokens=False).input_ids) <= CODE_MAX_PROMPT_TOKENS]
    assert len(dev) >= DEV_SIZE["code"], len(dev)
    return dev[:DEV_SIZE["code"]]


def load_split(task, split):
    """split in {train, dev, test} (+ math: dev2, the 2,000-problem MATH selection set). dev = fixed held-out slice of
    the training pool (seeded); code: see _code_split (dev = d1's held-out KodCode rows)."""
    if task == "code":
        return _code_split(split)
    if task == "math" and split == "dev2":
        return _math_dev2_items()
    if split == "test":
        if task == "gsm8k":
            return _gsm_items("test")
        if task == "math":
            return _math_test_items()
        if task == "countdown":
            return _countdown_test_items()
        if task == "sudoku":
            return _sudoku_items(os.path.join(D1_DATA, "4x4_test_sudoku.csv"))
    if task == "gsm8k":
        pool = _gsm_items("train")
    elif task == "math":
        pool = _math_train_items()
    elif task == "countdown":
        pool = _countdown_train_items()
        pool = pool[:200000]
    elif task == "sudoku":
        test_p = {it["question"] for it in _sudoku_items(os.path.join(D1_DATA, "4x4_test_sudoku.csv"))}
        pool = [it for it in _sudoku_items(os.path.join(D1_DATA, "4x4_sudoku_unique_puzzles.csv"))
                if it["question"] not in test_p]
        pool = pool[:300000]
    else:
        raise ValueError(task)
    rng = random.Random(1234)
    idx = list(range(len(pool)))
    rng.shuffle(idx)
    n_dev = DEV_SIZE[task]
    if split == "dev":
        return [pool[i] for i in idx[:n_dev]]
    return [pool[i] for i in idx[n_dev:]]


_PARSE = {"gsm8k": d1acc.parse_gsm_answers, "math": d1acc.parse_math_answers,
          "countdown": d1acc.parse_countdown_answers, "sudoku": d1acc.parse_sudoku_answers}


class _Quiet:
    def __enter__(self):
        self._o = sys.stdout
        sys.stdout = open(os.devnull, "w")

    def __exit__(self, *a):
        sys.stdout.close()
        sys.stdout = self._o


# ---------------- code: unit-test execution ----------------
CODE_TIMEOUT = 10.0          # s per problem (all its tests in one pytest run); d1's eval test_solution: 10 s
CODE_MEM_BYTES = 8 << 30     # RLIMIT_AS of the test process (fresh interpreter; `import torch` alone maps ~4.3 GB)
CODE_FSIZE_BYTES = 256 << 20  # RLIMIT_FSIZE: largest file a test may write (in its temp cwd)
CODE_WORKERS = min(32, len(os.sched_getaffinity(0)))  # concurrent test processes per score() call
_FUTURE = re.compile(r"^from __future__ import[^\n]*", re.M)
_SOL_IMPORT = re.compile(r"^from solution import (?:\([^)]*\)|[^\n]*)", re.M)
_BUILTIN_NAMES = frozenset(dir(builtins))
_PYTEST_BOOT = (
    "import resource, sys\n"
    f"resource.setrlimit(resource.RLIMIT_AS, ({CODE_MEM_BYTES}, {CODE_MEM_BYTES}))\n"
    f"resource.setrlimit(resource.RLIMIT_FSIZE, ({CODE_FSIZE_BYTES}, {CODE_FSIZE_BYTES}))\n"
    "resource.setrlimit(resource.RLIMIT_CORE, (0, 0))\n"
    "import pytest\n"
    "sys.exit(pytest.main(['-q', '-x', '--tb=no', '-p', 'no:cacheprovider', '-c', 'pytest.ini', '--rootdir', '.',\n"
    "                      '--confcutdir', '.', 'test_solution.py']))\n")
_CHILD_ENV = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
              "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8",
              "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "CUDA_VISIBLE_DEVICES": "", "MPLBACKEND": "Agg",
              "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}


def _code_program(text, tests):
    """(solution.py, test_solution.py) sources for one generation; None without a ```python block.
    Follows d1's coding_reward_func: code = first ```python block (d1 eval Parser.extract_answer_code); target name =
    `from solution import (\\w+)`, else the first `assert f(`; the first `def` is renamed to the target; top-level
    `from solution import ...` lines are replaced by the code (no such line: code + tests). Deviations (so that correct
    programs pass): the rename happens only if the code does not define the target at top level (d1 renames whenever
    the first def differs, which breaks programs with a helper first), builtins (`assert isinstance(`) are skipped as
    assert targets, `from __future__` lines are hoisted, and the code is also saved as solution.py for imports inside
    test functions. d1's blocklist of substrings (' os', ' sys', ...) is not applied: the program runs in a separate
    process with resource limits, a temp cwd/HOME and no GPU."""
    code = Parser.extract_answer_code(text)
    if code is None:
        return None
    m = re.search(r"from solution import (\w+)", tests)
    target = m.group(1) if m else next((n for n in re.findall(r"assert\s+(\w+)\s*\(", tests)
                                        if n not in _BUILTIN_NAMES), None)
    if target and not re.search(rf"^(?:(?:async\s+)?def|class)\s+{target}\b|^{target}\s*[:=]", code, re.M):
        first = re.search(r"def (\w+)\(", code)
        if first:
            code = re.sub(rf"\bdef {first.group(1)}\b", f"def {target}", code)
    fut = "".join(dict.fromkeys(f + "\n" for f in _FUTURE.findall(code) + _FUTURE.findall(tests)))
    body, tbody = _FUTURE.sub("", code), _FUTURE.sub("", tests)
    prog = _SOL_IMPORT.sub(lambda _: body, tbody) if _SOL_IMPORT.search(tbody) else body + "\n\n" + tbody
    return code, fut + prog


def _run_code(job):
    """1.0 iff pytest passes every test of test_solution.py (fresh `python` process in a temp cwd, CODE_TIMEOUT wall
    clock, resource limits; the whole process group is killed afterwards)."""
    sol, prog = job
    d = tempfile.mkdtemp(prefix="dga_code_")
    try:
        for name, src in (("solution.py", sol), ("test_solution.py", prog), ("pytest.ini", "[pytest]\n")):
            with open(os.path.join(d, name), "w") as f:
                f.write(src)
        p = subprocess.Popen([sys.executable, "-s", "-c", _PYTEST_BOOT], cwd=d,
                             env=dict(_CHILD_ENV, HOME=d, TMPDIR=d, MPLCONFIGDIR=d), stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        deadline, nap, done = time.monotonic() + CODE_TIMEOUT, 0.002, False
        while True:  # wait without reaping: the unreaped leader keeps its process-group id from being reused
            done = os.waitid(os.P_PID, p.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
            if done or time.monotonic() > deadline:
                break
            time.sleep(nap)
            nap = min(nap * 2, 0.05)
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait()
        return 1.0 if done and p.returncode == 0 else 0.0
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _code_scores(items, generations):
    """Binary pass@1 per generation; identical (program, tests) pairs in a batch are executed once."""
    progs = [_code_program(g, it["gt"]["tests"]) for it, g in zip(items, generations)]
    res = dict.fromkeys(p for p in progs if p is not None)
    if res:
        jobs = list(res)
        with ThreadPoolExecutor(min(CODE_WORKERS, len(jobs))) as ex:
            res.update(zip(jobs, ex.map(_run_code, jobs)))
    return [0.0 if p is None else res[p] for p in progs]


def score(task, items, generations):
    """Per-item score with d1's parsers. gsm8k/math/countdown: 0/1 correctness; sudoku: cell accuracy in [0,1];
    code: 1 iff all unit tests pass (_code_program, _run_code).
    `generations` are decoded completion texts (skip_special_tokens=False, as in d1 eval)."""
    if task == "code":
        return _code_scores(items, generations)
    data = {"generations": [{"question": it["question"], "ground_truth": it["gt"], "generations": g}
                            for it, g in zip(items, generations)]}
    with _Quiet():
        _, _, processed, _ = _PARSE[task](json_data=data)
    if task == "sudoku":
        return [float(p["accuracy"]) for p in processed]
    return [1.0 if p["is_correct"] else 0.0 for p in processed]


def format_score(task, text, strict=False):
    """Light format signal (well-formed <answer>...</answer> after </reasoning>); used only as a small shaping term.
    strict (sudoku): half credit for the tags, full credit only if the answer is the format the prompt asks for
    (a complete 16-character string of digits 1-4)."""
    m = re.search(r"</reasoning>\s*<answer>(.*?)</answer>", text, re.DOTALL)
    if m is None:
        return 0.0
    if strict and task == "sudoku":
        body = re.sub(r"\s", "", m.group(1))
        return 1.0 if re.fullmatch(r"[1-4]{16}", body) else 0.5
    return 1.0
