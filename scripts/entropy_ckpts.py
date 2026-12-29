"""Policy-entropy diagnostic for Fig. 2 (GSM8K training dynamics). For base and every given LoRA checkpoint:
greedy d1-identical decoding of the first N dev prompts (gen 256, block 32, 128 steps) and the mean entropy (nats) of
the model's predictive token distribution at the step each token is committed (llada.generate(ent=...)), plus dev
accuracy on those prompts. Single process per GPU set: torchrun --nproc_per_node G.
usage: entropy_ckpts.py --task gsm8k --num 256 --out results/fig2/entropy.jsonl [--base] --ckpts runs/X/ckpt-20 ...
Fig. 2: --base + every checkpoint of runs/dga_gsm8k and runs/diffu_grpo_gsm8k (paper/fig2_dynamics.py prints the
exact commands).
(--num, not --n: torchrun's own argparse rejects '--n' as an ambiguous abbreviation even after the script name)"""
import argparse
import json
import os
import sys

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dga import llada, tasks  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--task", default="gsm8k")
p.add_argument("--num", type=int, default=256, help="first N dev prompts")
p.add_argument("--bs", type=int, default=32)
p.add_argument("--gen_len", type=int, default=256)
p.add_argument("--ckpts", nargs="*", default=[])
p.add_argument("--base", action="store_true")
p.add_argument("--out", required=True)
a = p.parse_args()
lr_ = int(os.environ.get("LOCAL_RANK", 0))
torch.cuda.set_device(lr_)
dist.init_process_group("nccl", device_id=torch.device("cuda", lr_))
rank, world = dist.get_rank(), dist.get_world_size()
tok = llada.load_tokenizer()
items = tasks.load_split(a.task, "dev")[:a.num]
prompts = [tasks.build_prompt(tok, a.task, it["question"]) for it in items]
plen = [len(tok(q, add_special_tokens=False).input_ids) for q in prompts]
order = sorted(range(len(items)), key=lambda i: (plen[i], i))
batches = [order[s:s + a.bs] for s in range(0, len(order), a.bs)]
done = set()
if os.path.exists(a.out):
    done = {json.loads(l)["ckpt"] for l in open(a.out)}
base = llada.load_base(torch.device("cuda", lr_)).eval()
for ck in (["base"] if a.base else []) + a.ckpts:
    if ck in done:
        continue
    if ck == "base":
        model = base
    else:
        from peft import PeftModel
        model = PeftModel.from_pretrained(base, ck).eval()
    ent, sc_sum, n = [0.0, 0.0], 0.0, 0
    for idx in batches[rank::world]:
        ids = llada.left_pad(tok, [prompts[i] for i in idx], "cuda")
        x, _ = llada.generate(model, ids, a.gen_len, 32, a.gen_len // 2, 0.0, ent=ent)
        sc = tasks.score(a.task, [items[i] for i in idx], llada.decode(tok, x[:, ids.shape[1]:]))
        sc_sum += sum(sc)
        n += len(sc)
    t = torch.tensor([ent[0], ent[1], sc_sum, n], dtype=torch.float64, device="cuda")
    dist.all_reduce(t)
    if rank == 0:
        rec = {"ckpt": ck, "task": a.task, "n": int(t[3].item()), "gen_len": a.gen_len,
               "entropy": (t[0] / t[1]).item(), "acc": 100.0 * (t[2] / t[3]).item()}
        print(json.dumps(rec), flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
    if ck != "base":
        base = model.unload()
dist.destroy_process_group()
