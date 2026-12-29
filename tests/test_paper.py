"""The released records give the paper's numbers: dev-only selection picks exactly the tested checkpoints, and the
per-item test rows give Table 1."""
import json
import os
import sys

import pytest
from conftest import ROOT

sys.path.insert(0, os.path.join(ROOT, "paper"))
import common as C  # noqa: E402
import main_table  # noqa: E402

TRAINED = sorted(t for t in os.listdir(os.path.join(C.RESULTS, "test")) if os.path.isdir(os.path.join(C.RUNS, t)))

# Table 1 of the paper: Sudoku 256, Countdown 256, GSM8K 256 / 512, MATH500 256 / 512, HumanEval 256, MBPP 256
PAPER_T1 = {
    "base": [6.9, 17.6, 76.6, 80.0, 33.0, 35.8, 32.9, 40.5],
    "d1": [16.5, 23.0, 79.7, 81.3, 36.2, 39.4, 35.4, 39.7],
    "vrpo": [8.7, 18.0, 79.7, 81.1, 32.2, 37.2, 35.4, 42.8],
    "wd1": [57.4, 59.0, 78.5, 78.8, 33.4, 36.4, 36.0, 42.4],
    "dtreerpo": [57.3, 32.0, 77.9, 80.4, 34.8, 36.4, None, None],
    "dga": [91.6, 76.6, 82.9, 83.4, 36.6, 38.2, 34.8, 45.9],
}


@pytest.mark.parametrize("tag", TRAINED)
def test_selection_picks_tested_checkpoint(tag):
    sel = C.select(tag)
    setups = json.load(open(os.path.join(C.RESULTS, "test", tag, "meta.json")))["setups"]
    assert {s["checkpoint"] for s in setups.values()} == {sel["ckpt"]}


def test_selection_within_rollout_budget():
    for tag in TRAINED:
        task = C.run_args(tag)["task"] if os.path.exists(os.path.join(C.RUNS, tag, "args.json")) else \
            json.load(open(os.path.join(C.RUNS, tag, "launch_info.json")))["task"]
        assert C.select(tag)["rollouts"] <= 1.01 * C.budget(task), tag


def test_table1_matches_paper():
    v = main_table.values()
    for row, nums in PAPER_T1.items():
        got = [None if v[(row, t, L)] is None else round(v[(row, t, L)], 1) for t, _, L in main_table.COLS]
        assert got == nums, row
