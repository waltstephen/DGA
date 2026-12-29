"""Score d1-harness test generations with d1's own parsers and write the per-item result rows behind Table 1-3.

Input:  $DGA_ARTIFACTS/test_generations/TAG/<task>_<model>_<len>_<steps>_<rank>_generations.json (default artifacts/;
        the released generations are in the Hugging Face dataset YijiaFan/DGA-artifacts, test_generations/).
Output: results/test/TAG/<task>_<len>.jsonl, one row per test item:
          {"key", "num", "den", "tokens", ["gt", "pred"]}
        key = sha1(question, ground truth)[:16] (+ "#n" for the n-th repeat of an identical item), num / den = correct /
        1 (sudoku: correct / empty cells, as d1 aggregates), tokens = d1's effective token count, gt / pred = ground
        truth and extracted answer (not for code); and results/test/TAG/meta.json (model, checkpoint, files).
Scoring: gsm8k / math / countdown / sudoku = d1 parse_and_get_acc; humaneval / mbpp = d1 parser_json execution scorer
(program + tests in a fresh python subprocess, 10 s timeout, 1 GB RLIMIT_AS; Pass@1 = the greedy sample passes),
one item per worker process in a scratch working directory.
usage: score_generations.py TAG [TAG ...] [--gens DIR (default $DGA_ARTIFACTS/test_generations)]"""
import argparse
import collections
import glob
import hashlib
import json
import multiprocessing as mp
import os
import re
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.environ.get("DGA_ARTIFACTS", os.path.join(ROOT, "artifacts")), "baselines", "d1",
                                "eval"))
import parse_and_get_acc as P  # noqa: E402
import parser_json as J  # noqa: E402

CODE = {"humaneval": J.parse_humaneval_answers, "mbpp": J.parse_mbpp_answers}
TEXT = {"gsm8k": P.parse_gsm_answers, "math": P.parse_math_answers, "countdown": P.parse_countdown_answers,
        "sudoku": P.parse_sudoku_answers}
FILE_RE = re.compile(r"^(?P<task>[a-z0-9]+)_(?P<model>.+)_(?P<len>\d+)_(?P<steps>\d+)_(?P<rank>\d+)_generations\.json$")


def _score_code(args):
    kind, item = args
    return CODE[kind](json_data={"generations": [item]})[2]


def parse_file(path):
    """d1's per-item records of one generations file."""
    task = FILE_RE.match(os.path.basename(path)).group("task")
    if task in CODE:
        gens = json.load(open(path)).get("generations", [])
        cwd = tempfile.mkdtemp(prefix="d1code_")
        try:
            with mp.get_context("fork").Pool(min(16, os.cpu_count()), initializer=os.chdir, initargs=(cwd,)) as pool:
                res = pool.map(_score_code, [(task, it) for it in gens], chunksize=1)
        finally:
            shutil.rmtree(cwd, ignore_errors=True)
        return [it for r in res for it in r]
    return TEXT[task](json_path=path)[2]


def item_key(question, gt):
    return hashlib.sha1(f"{question}\x00{gt}".encode()).hexdigest()[:16]


def rows_of(task, items):
    out, seen = [], collections.Counter()
    for it in items:
        k = item_key(it["question"], str(it["ground_truth"]))
        seen[k] += 1
        if seen[k] > 1:
            k = f"{k}#{seen[k] - 1}"
        if task == "sudoku":
            r = {"key": k, "num": it["correct_cells"], "den": it["empty_cells"]}
        else:
            r = {"key": k, "num": int(bool(it["is_correct"])), "den": 1}
        r["tokens"] = it["effective_tokens"]
        if task not in CODE:
            r["gt"], r["pred"] = it["ground_truth"], it["extracted_answer"]
        out.append(r)
    return out


def score_tag(tag, gens_root):
    src = os.path.join(gens_root, tag)
    files = sorted(glob.glob(os.path.join(src, "*_generations.json")))
    assert files, f"no generation files in {src}"
    setups = collections.defaultdict(list)
    for f in files:
        m = FILE_RE.match(os.path.basename(f))
        setups[(m.group("task"), int(m.group("len")))].append(f)
    dst = os.path.join(ROOT, "results", "test", tag)
    os.makedirs(dst, exist_ok=True)
    meta = json.load(open(os.path.join(dst, "meta.json"))) if os.path.exists(os.path.join(dst, "meta.json")) else {}
    meta.setdefault("setups", {})
    for (task, L), fs in sorted(setups.items()):
        ranks = sorted(int(FILE_RE.match(os.path.basename(f)).group("rank")) for f in fs)
        assert ranks == list(range(len(ranks))), (tag, task, L, ranks)
        items = [it for f in fs for it in parse_file(f)]
        rows = rows_of(task, items)
        with open(os.path.join(dst, f"{task}_{L}.jsonl"), "w") as fo:
            for r in rows:
                fo.write(json.dumps(r) + "\n")
        head = json.load(open(fs[0]))
        meta["setups"][f"{task}_{L}"] = {
            "model": head["model_path"], "checkpoint": head["checkpoint_path"] or None,
            "gen_length": head["gen_length"], "diffusion_steps": head["diffusion_steps"],
            "block_length": head["block_length"], "n": len(rows), "files": [os.path.basename(f) for f in fs]}
        acc = 100.0 * sum(r["num"] for r in rows) / sum(r["den"] for r in rows)
        print(f"{tag:32s} {task:10s} {L:4d}  n={len(rows):5d}  acc={acc:6.2f}", flush=True)
    with open(os.path.join(dst, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
        f.write("\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tags", nargs="+")
    p.add_argument("--gens", default=os.path.join(os.environ.get("DGA_ARTIFACTS", os.path.join(ROOT, "artifacts")),
                                                  "test_generations"))
    a = p.parse_args()
    for tag in a.tags:
        score_tag(tag, a.gens)


if __name__ == "__main__":
    main()
