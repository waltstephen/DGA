"""LLaDA helpers: loading (+LoRA), hidden/head split forward, fast block-wise low-confidence generation.

Generation follows d1's `generate` (semi-AR blocks of 32, low_confidence remasking, steps = len/2, Gumbel-max
sampling at temperature T, fp16 autocast like d1's `torch.autocast(device_type="cuda")`) but evaluates the LM head /
softmax only on the current block, and records for every completion token the denoising step at which it was
committed (the rollout trajectory).
"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

MASK_ID = 126336
EOS_ID = 126081  # <|endoftext|> (pad / eos)
EOT_ID = 126348  # <|eot_id|>
MODEL_ID = "GSAI-ML/LLaDA-8B-Instruct"
HIDDEN = 4096
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]  # d1's list


def model_path():
    """Local snapshot of LLaDA-8B-Instruct in the Hugging Face cache (downloaded on first use)."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    try:
        return snapshot_download(MODEL_ID, local_files_only=True)
    except LocalEntryNotFoundError:
        return snapshot_download(MODEL_ID)


def load_tokenizer():
    tok = AutoTokenizer.from_pretrained(model_path(), trust_remote_code=True)
    tok.pad_token = tok.eos_token
    return tok


def load_base(device):
    m = AutoModel.from_pretrained(model_path(), trust_remote_code=True, torch_dtype=torch.bfloat16)
    m.config.use_cache = False
    return m.to(device)


def add_lora(model, r=128, alpha=64, dropout=0.05, adapter_path=None, name="default"):
    from peft import LoraConfig, PeftModel, get_peft_model
    if adapter_path:
        return PeftModel.from_pretrained(model, adapter_path, is_trainable=True, adapter_name=name)
    cfg = LoraConfig(r=r, lora_alpha=alpha, target_modules=LORA_TARGETS, lora_dropout=dropout, task_type="CAUSAL_LM")
    return get_peft_model(model, cfg, adapter_name=name)


def _inner(model):
    """Return the LLaDAModel (has .transformer) under any peft wrapping."""
    m = model
    for _ in range(6):
        if hasattr(m, "transformer"):
            return m
        if hasattr(m, "base_model") and m.base_model is not m:
            m = m.base_model
        elif hasattr(m, "model"):
            m = m.model
    raise RuntimeError("LLaDAModel not found")


class _Identity(nn.Module):
    def forward(self, x):
        return x


def hidden_states(model, ids):
    """Final (post ln_f) hidden states (B, L, d) without computing full-vocab logits."""
    inner = _inner(model)
    head = inner.transformer.ff_out
    inner.transformer.ff_out = _Identity()
    try:
        h = model(input_ids=ids).logits
    finally:
        inner.transformer.ff_out = head
    return h


def lm_head(model):
    return _inner(model).transformer.ff_out


def num_transfer_tokens(mask_index, steps):
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps
    out = base.expand(-1, steps).clone()
    idx = torch.arange(steps, device=mask_index.device)
    out += (idx.unsqueeze(0) < remainder).long()
    return out


@torch.no_grad()
def generate(model, prompt_ids, gen_length=256, block_length=32, steps=None, temperature=0.0, amp_dtype=torch.float16,
             early_stop=False, branch=1, branch_block=None, ent=None):
    """prompt_ids: (B, P) left-padded (pad attends, as in d1). Returns (x (B,P+G), commit_step (B,G) int16).
    early_stop: rows whose last finished block is all <|endoftext|> are filled with it and dropped from later forwards
    (rollout speed-up; off for eval so greedy decoding stays token-identical to d1).
    branch > 1: at block `branch_block` (default: half way) every row is repeated `branch` times (row r -> rows
    r*branch .. r*branch+branch-1) and the copies continue independently (shared-prefix tree rollouts).
    ent: optional list [sum, count]; accumulates the entropy (nats) of the predictive distribution of every token at
    the step it is committed (policy-entropy diagnostic; does not change decoding)."""
    steps = steps or gen_length // 2
    B, P = prompt_ids.shape
    dev = prompt_ids.device
    x = torch.full((B, P + gen_length), MASK_ID, dtype=torch.long, device=dev)
    x[:, :P] = prompt_ids
    commit = torch.full((B, gen_length), -1, dtype=torch.int16, device=dev)
    nb = gen_length // block_length
    spb = max(1, steps // nb)
    if branch > 1 and branch_block is None:
        branch_block = nb // 2
    branched = branch <= 1
    head = lm_head(model)
    step = 0
    act = None  # active row indices (early_stop only)

    def _branch():
        nonlocal x, commit, act, B
        x = x.repeat_interleave(branch, 0)
        commit = commit.repeat_interleave(branch, 0)
        if act is not None:
            act = (act.unsqueeze(1) * branch + torch.arange(branch, device=dev)).flatten()
        B = B * branch

    with torch.autocast("cuda", dtype=amp_dtype):
        for b in range(nb):
            s, e = P + b * block_length, P + (b + 1) * block_length
            if not branched and b == branch_block:
                _branch()
                branched = True
            if early_stop and b > 0:
                rows = torch.arange(B, device=dev) if act is None else act
                done = (x[rows, s - block_length:s] == EOS_ID).all(dim=1)
                if done.any():
                    x[rows[done], s:] = EOS_ID
                    act = rows[~done]
                    if act.numel() == 0:
                        break
            xa = x if act is None else x[act]
            ca = commit if act is None else commit[act]
            Ba = xa.shape[0]
            ntt = num_transfer_tokens(xa[:, s:e] == MASK_ID, spb)
            for i in range(spb):
                h = hidden_states(model, xa)[:, s:e]
                logits = head(h)
                if temperature > 0:
                    l64 = logits.to(torch.float64)
                    noise = torch.rand_like(l64)
                    x0 = torch.argmax(l64.exp() / (-torch.log(noise)) ** temperature, dim=-1)
                else:
                    x0 = torch.argmax(logits, dim=-1)
                p = F.softmax(logits.float(), dim=-1)
                x0p = torch.gather(p, -1, x0.unsqueeze(-1)).squeeze(-1)
                blk = xa[:, s:e]
                m = blk == MASK_ID
                conf = torch.where(m, x0p, torch.full_like(x0p, -float("inf")))
                k = ntt[:, i]
                order = torch.argsort(conf, dim=1, descending=True)
                ranks = torch.empty_like(order)
                ranks.scatter_(1, order, torch.arange(block_length, device=dev).expand(Ba, -1))
                sel = (ranks < k.unsqueeze(1)) & m
                if ent is not None:
                    H = -(p * torch.log(p.clamp_min(1e-12))).sum(-1)
                    ent[0] += (H * sel).sum().item()
                    ent[1] += sel.sum().item()
                xa[:, s:e] = torch.where(sel, x0, blk)
                cb = ca[:, b * block_length:(b + 1) * block_length]
                ca[:, b * block_length:(b + 1) * block_length] = torch.where(sel, torch.full_like(cb, step), cb)
                step += 1
            if act is not None:
                x[act] = xa
                commit[act] = ca
    if not branched:  # every row finished (early_stop) before the branch block
        _branch()
    return x, commit


def left_pad(tokenizer, texts, device):
    enc = tokenizer(texts, padding_side="left", return_tensors="pt", padding="longest", add_special_tokens=False)
    return enc.input_ids.to(device)


def decode(tokenizer, comp_ids):
    return tokenizer.batch_decode(comp_ids, skip_special_tokens=False)


def save_adapter(model, path, adapter_name="default"):
    """Save one LoRA adapter (PEFT format); the config names the hub id of the base model."""
    os.makedirs(path, exist_ok=True)
    cfg = model.peft_config[adapter_name]
    local = cfg.base_model_name_or_path
    cfg.base_model_name_or_path = MODEL_ID
    try:
        model.save_pretrained(path, selected_adapters=[adapter_name])
    finally:
        cfg.base_model_name_or_path = local
