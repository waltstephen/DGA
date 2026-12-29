"""Every launch script in configs/ passes exactly the train.py arguments and GPU count recorded by its run
(runs/<name>/args.json; Sudoku: args_stage1.json for the format stage)."""
import glob
import json
import os
import re
import shlex

import pytest
from conftest import ROOT, require_d1

require_d1()

import train  # noqa: E402

CONFIGS = sorted(glob.glob(os.path.join(ROOT, "configs", "*.sh")))


def _launches(path):
    """[(run name, [train.py flags])] of the `bash scripts/run.sh NAME GPUS PORT flags...` calls, in order."""
    text = open(path).read().replace("\\\n", " ")
    out = []
    for line in text.splitlines():
        if line.startswith("bash scripts/run.sh "):
            tok = shlex.split(line)
            out.append((tok[2], tok[5:]))
    return out


@pytest.mark.parametrize("path", CONFIGS, ids=[os.path.basename(p) for p in CONFIGS])
def test_config_matches_recorded_args(path):
    launches = _launches(path)
    name = os.path.basename(path)[:-3]
    assert launches and all(n == name for n, _ in launches)
    recorded = ["args.json"] if len(launches) == 1 else ["args_stage1.json", "args.json"]
    assert len(launches) == len(recorded)
    gpus = int(re.search(r'= (\d+) \] \|\| \{ echo "' + name, open(path).read()).group(1))
    for (_, flags), fname in zip(launches, recorded):
        rec = json.load(open(os.path.join(ROOT, "runs", name, fname)))
        args = vars(train.get_args(["--out", f"runs/{name}"] + flags))
        assert args == {k: v for k, v in rec.items() if k != "world"}, fname
        assert rec["world"] == gpus
