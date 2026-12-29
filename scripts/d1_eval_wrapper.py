"""Run d1's eval.py ($DGA_ARTIFACTS/baselines/d1/eval) unchanged except for three environment shims:
1. GSM8KDataset.__init__ accepts the `output_dir` argument that d1's HumanEval/MBPP dataset classes pass (otherwise
   they crash with a TypeError). No effect on math/logic tasks.
2. If DGA_BACKEND=gloo, torch.distributed uses gloo instead of NCCL; eval.py only uses collectives to broadcast LoRA
   weights, so results are unaffected.
3. If DGA_NGPU=n, LOCAL_RANK is mapped to LOCAL_RANK % n (several ranks share a GPU; needs DGA_BACKEND=gloo). eval.py
   uses LOCAL_RANK only to pick the device; data sharding and output file names use the global rank."""
import os
import runpy
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_DIR = os.path.join(os.environ.get("DGA_ARTIFACTS", os.path.join(ROOT, "artifacts")), "baselines", "d1", "eval")
sys.path.insert(0, EVAL_DIR)
if os.environ.get("DGA_NGPU"):
    os.environ["LOCAL_RANK"] = str(int(os.environ["LOCAL_RANK"]) % int(os.environ["DGA_NGPU"]))
import torch.distributed as dist  # noqa: E402

if os.environ.get("DGA_BACKEND", "nccl") != "nccl":
    _orig_init = dist.init_process_group

    def _init_pg(backend=None, *a, **k):
        return _orig_init(os.environ["DGA_BACKEND"], *a, **k)

    dist.init_process_group = _init_pg

import gsm8k  # noqa: E402

_orig = gsm8k.GSM8KDataset.__init__


def _init(self, tokenizer, num_examples=0, add_reasoning=True, system_prompt=gsm8k.GSM_SYSTEM_PROMPT, subsample=-1,
          output_dir=None):
    self.output_dir = output_dir
    _orig(self, tokenizer, num_examples, add_reasoning, system_prompt, subsample)


gsm8k.GSM8KDataset.__init__ = _init
sys.argv = [os.path.join(EVAL_DIR, "eval.py")] + sys.argv[1:]
runpy.run_path(os.path.join(EVAL_DIR, "eval.py"), run_name="__main__")
