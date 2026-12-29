"""Export the learned energy model (energy LoRA adapter + EnergyHead) from a run's training state.

train.py keeps the energy model in OUT/state.pt (all trainable parameters + optimizer states, rewritten at every dev
point); this writes it as a standalone directory (dga/energy.py format, no optimizer states) that
scripts/energy_analysis.py and dga.energy.load read. The released checkpoints (Hugging Face YijiaFan/DGA-LLaDA-8B,
<task>/energy/) were written with this script.
usage: export_energy.py --state runs/dga_gsm8k/state.pt --args runs/dga_gsm8k/args.json --out runs/dga_gsm8k/energy"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dga import energy  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--state", required=True)
p.add_argument("--args", required=True, help="the run's args.json (e_r, e_tail)")
p.add_argument("--out", required=True)
a = p.parse_args()
ra = json.load(open(a.args))
st = torch.load(a.state, map_location="cpu", weights_only=False)
lora = {n: v for n, v in st["params"].items() if f".{energy.NAME}." in n}
assert lora and "ehead" in st, f"{a.state} holds no energy model"
energy.save(a.out, lora, st["ehead"], ra["e_r"], ra.get("e_tail", 0), it=st["it"])
print(f"energy model of iteration {st['it']} ({len(lora)} LoRA tensors) -> {a.out}")
