"""Energy landscape analysis (Fig. 3; Table 2 mean ESS): learned energy vs correctness on trajectories of a DGA policy.
Samples K completions (temperature as in training) for each of the first N/K dev prompts with the policy adapter
(--ckpt), scores them with the verifier (tasks.score) and with the run's trained energy model (--energy, a directory
written by scripts/export_energy.py, e.g. the released <task>/energy/), exactly as train.py computes energies (pooled
clean hidden states of the completion content). --energy none: runs trained without the energy model (energy := 0).
Writes one JSON line per trajectory (prompt index, reward, format score, energy, length) to --out; the figure and
statistics come from paper/fig3_energy.py and paper/table2_ablation.py. Single GPU or torchrun.
usage: energy_analysis.py --ckpt runs/dga_gsm8k/ckpt-220 --energy runs/dga_gsm8k/energy --args runs/dga_gsm8k/args.json
       --num 2000 --K 8 --out results/fig3/energy_dga_gsm8k.jsonl
(--num, not --n: torchrun's own argparse rejects '--n' as an ambiguous abbreviation even after the script name)"""
import argparse
import json
import os
import sys

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dga import energy as energy_mod  # noqa: E402
from dga import estimators as est  # noqa: E402
from dga import llada, tasks  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--energy", required=True, help="energy model directory, or 'none'")
p.add_argument("--args", required=True, help="run args.json (task, temp, gen_len, block)")
p.add_argument("--num", type=int, default=2000, help="trajectories = prompts x K")
p.add_argument("--K", type=int, default=8)
p.add_argument("--prompts_per_batch", type=int, default=4)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", required=True)
a = p.parse_args()
ra = json.load(open(a.args))
lr_ = int(os.environ.get("LOCAL_RANK", 0))
torch.cuda.set_device(lr_)
dist.init_process_group("nccl", device_id=torch.device("cuda", lr_))
rank, world = dist.get_rank(), dist.get_world_size()
dev = torch.device("cuda", lr_)
torch.manual_seed(a.seed * 1000 + rank)

tok = llada.load_tokenizer()
items = tasks.load_split(ra["task"], "dev")[:a.num // a.K]
model = llada.load_base(dev)
model = llada.add_lora(model, ra["lora_r"], ra["lora_alpha"], 0.0, adapter_path=a.ckpt)
use_e = a.energy != "none"
energy_it, e_tail = None, 0
if use_e:
    ehead, ecfg = energy_mod.load(model, a.energy, dev)
    energy_it, e_tail = ecfg["it"], ecfg["e_tail"]
model.eval()

rows = []
my = list(range(len(items)))[rank::world]
for s in range(0, len(my), a.prompts_per_batch):
    idx = my[s:s + a.prompts_per_batch]
    texts = [tasks.build_prompt(tok, ra["task"], items[i]["question"]) for i in idx]
    ids = llada.left_pad(tok, [t for t in texts for _ in range(a.K)], dev)
    P = ids.shape[1]
    model.set_adapter("default")
    x, _ = llada.generate(model, ids, ra["gen_len"], ra["block"], ra["gen_len"] // 2, ra["temp"])
    comp = x[:, P:]
    gtxt = llada.decode(tok, comp)
    rep = [items[i] for i in idx for _ in range(a.K)]
    sc = tasks.score(ra["task"], rep, gtxt)
    fm = [tasks.format_score(ra["task"], g) for g in gtxt]
    cm = est.content_mask(comp)
    if use_e:
        model.set_adapter(energy_mod.NAME)
        with torch.no_grad():
            E = ehead(est.pooled_features(model, x, cm, P, e_tail)).tolist()
    else:
        E = [0.0] * len(rep)
    for j in range(len(rep)):
        rows.append({"prompt": idx[j // a.K], "reward": sc[j], "fmt": fm[j], "energy": E[j],
                     "len": int(cm[j].sum().item())})
allrows = [None] * world
dist.all_gather_object(allrows, rows)
if rank == 0:
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        for r in sorted((r for rs in allrows for r in rs), key=lambda r: r["prompt"]):
            r.update(ckpt=a.ckpt, energy_it=energy_it)
            f.write(json.dumps(r) + "\n")
    print(f"wrote {sum(len(r) for r in allrows)} trajectories to {a.out} (energy model of iteration {energy_it})")
dist.destroy_process_group()
