"""Dev-split evaluation of LoRA checkpoints (greedy, d1-identical decoding, d1 parsers); the evaluator behind every
method's checkpoint selection (DGA runs evaluate in-loop with the same train.dev_eval). torchrun --nproc_per_node N.
usage: eval_dev.py --task gsm8k --lens 256 --ckpts runs/X/ckpt-50 runs/X/ckpt-100 [--base] [--split dev2] --out f.jsonl
(--split dev2: the 2,000-problem MATH selection set; records -> results/selection/math_dev2.jsonl)"""
import argparse
import json
import os
import sys

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dga import llada, tasks  # noqa: E402
from train import dev_eval  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--task", required=True)
p.add_argument("--lens", type=int, nargs="+", default=[256])
p.add_argument("--ckpts", nargs="*", default=[])
p.add_argument("--base", action="store_true")
p.add_argument("--bs", type=int, default=32)
p.add_argument("--split", default="dev")
p.add_argument("--out", required=True)
a = p.parse_args()
lr_ = int(os.environ.get("LOCAL_RANK", 0))
torch.cuda.set_device(lr_)
dist.init_process_group("nccl", device_id=torch.device("cuda", lr_))
rank, world = dist.get_rank(), dist.get_world_size()
tok = llada.load_tokenizer()
items = tasks.load_split(a.task, a.split)
base = llada.load_base(torch.device("cuda", lr_)).eval()
todo = (["base"] if a.base else []) + a.ckpts
for ck in todo:
    if ck == "base":
        model = base
    else:
        from peft import PeftModel
        model = PeftModel.from_pretrained(base, ck).eval()
    for L in a.lens:
        acc, per = dev_eval(model, tok, a.task, items, L, 32, a.bs, rank, world, per_item=True)
        if rank == 0:
            rec = {"ckpt": ck, "task": a.task, "split": a.split, "len": L, "acc": acc, "n": len(items),
                   "scores": per}
            print(json.dumps({k: v for k, v in rec.items() if k != "scores"}), flush=True)
            with open(a.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
    if ck != "base":
        base = model.unload()
dist.destroy_process_group()
