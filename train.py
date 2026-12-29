"""DGA trainer: Diffusion-Gibbs Alignment for LLaDA-8B-Instruct (multi-GPU, torchrun).

DGA matches the Gibbs target pi*(x|q) ∝ pi_old(x|q) exp(S(x,q)/eta), S = R(x,q) + fmt_w F(x) - lam_e z(E_phi(x,q)),
with R the verifier reward, F a small format term and E_phi a learned energy. Each iteration alternates two steps on
one batch of rollouts (K samples for each prompt):
1. Contrastive energy ranking: E_phi (a second LoRA adapter on the shared trunk + an MLP head on pooled clean hidden
   states, dga/energy.py) scores the rollouts out of sample, then takes one Bradley-Terry ranking step on the
   verifier reward within each prompt group (paper Eq. 9). The energy enters S after --e_warm iterations;
   z = group-centred energy / its global std, clipped to +-z_clip.
2. Weighted diffusion alignment: group-relative weights A = S - mean_group(S) (the first-order form of the
   self-normalised Gibbs weights K softmax_group(S/eta) - 1); with --sign_lock the verifier keeps sign authority and
   the energy only reshapes magnitudes inside each verdict. The policy LoRA is trained on block-wise masked sequence
   estimates: ELBO for positive weights, an EUBO/ELBO mix for negative ones (--eubo_beta, --mix_w); --kl adds a
   masked KL to the base model (0 for DGA).
Task-specific parts: Sudoku per-cell local weights (--loc_w, --loc_neg, --sd_gate), answer-block-focused masking
(--ans_block_p), shared-prefix tree rollouts (--tree_B) with sibling-relative suffix weights.

Writes OUT/args.json (flags + world size), OUT/train.jsonl (one record per iteration), OUT/dev.jsonl (greedy dev
accuracy every --dev_every iterations), OUT/ckpt-<it> (policy LoRA adapter at every dev point) and OUT/state.pt (all
trainable parameters incl. the energy model + optimizer states at the latest dev point; resumed from if present).
"""
import argparse
import json
import math
import os
import random
import re
import sys
import time

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dga import energy as energy_mod  # noqa: E402
from dga import estimators as est  # noqa: E402
from dga import llada, tasks  # noqa: E402


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="gsm8k", choices=tasks.TASKS)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--iters", type=int, default=240, help="iterations of the schedule (sets the lr decay horizon)")
    p.add_argument("--stop_it", type=int, default=0,
                   help="stop after the dev point / checkpoint at this iteration (0 = run all --iters); the lr "
                        "schedule still spans --iters. Must be a multiple of --dev_every")
    p.add_argument("--prompts", type=int, default=8, help="prompts per rank per iteration")
    p.add_argument("--K", type=int, default=8, help="rollouts per prompt")
    p.add_argument("--temp", type=float, default=0.9)
    p.add_argument("--early_stop", type=int, default=0, help="drop rows from rollout forwards once a block is all EOS")
    p.add_argument("--lr_end_frac", type=float, default=0.1, help="linear lr decay to lr*frac at the last iteration")
    p.add_argument("--patience_rollouts", type=int, default=0,
                   help="stop when the best dev score has not improved for this many rollouts (0 = off)")
    p.add_argument("--fmt_strict", type=int, default=0, help="sudoku: full format credit only for 16 digits in 1-4")
    p.add_argument("--ans_block_p", type=float, default=0.0,
                   help="probability that MC draw 0 masks the last content block (answer-focused estimator)")
    p.add_argument("--loc_w", type=float, default=0.0,
                   help="sudoku: weight of the per-cell local Gibbs weight term on answer digit tokens")
    p.add_argument("--loc_neg", type=float, default=1.0,
                   help="sudoku: scale of negative per-cell local weights (0 = reinforce correct cells only)")
    p.add_argument("--sd_gate", type=int, default=0,
                   help="sudoku: training reward gives cell credit only to answers in the requested 16-digit format")
    p.add_argument("--tree_B", type=int, default=1,
                   help="shared-prefix rollouts: K = (K/tree_B) prefixes x tree_B branches at half length; "
                        "suffix tokens get sibling-relative weights")
    p.add_argument("--gen_len", type=int, default=256)
    p.add_argument("--block", type=int, default=32)
    p.add_argument("--mu", type=int, default=4, help="optimizer steps per rollout batch")
    p.add_argument("--micro", type=int, default=8)
    p.add_argument("--num_t", type=int, default=2, help="MC masking draws per sequence")
    p.add_argument("--p_clean", type=float, default=0.15)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--clip", type=float, default=0.2, help="gradient-norm clip of the policy update")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--lora_r", type=int, default=128)
    p.add_argument("--lora_alpha", type=int, default=64)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--fmt_w", type=float, default=0.1, help="format bonus weight in R")
    # weighted diffusion alignment
    p.add_argument("--eubo_beta", type=float, default=1.5)
    p.add_argument("--mix_w", type=float, default=0.5, help="EUBO share of the negative-weight surrogate")
    p.add_argument("--sign_lock", type=int, default=1, help="energy never flips the verifier's weight sign")
    p.add_argument("--z_clip", type=float, default=2.5, help="clip of the standardized energy z; 0 = no clip")
    p.add_argument("--kl", type=float, default=0.0,
                   help="masked KL to the base model (k3 on the masked positions of each ELBO draw)")
    # energy
    p.add_argument("--energy", type=int, default=1)
    p.add_argument("--lam_e", type=float, default=0.2)
    p.add_argument("--e_r", type=int, default=32)
    p.add_argument("--e_lr", type=float, default=2e-5)
    p.add_argument("--e_steps", type=int, default=1)
    p.add_argument("--e_tail", type=int, default=0,
                   help="energy features also pool the last N content tokens (answer span); 0 = content mean only")
    p.add_argument("--e_pairs", default="group", choices=["group", "sibling"],
                   help="BT pairs within the prompt group, or only among tree siblings (shared prefix)")
    p.add_argument("--e_warm", type=int, default=10, help="iterations before the energy enters the score")
    # eval / io
    p.add_argument("--dev_every", type=int, default=20)
    p.add_argument("--dev_bs", type=int, default=32)
    p.add_argument("--max_prompt_tokens", type=int, default=400)
    p.add_argument("--resume", type=int, default=1, help="resume from OUT/state.pt if present (saved at dev points)")
    a = p.parse_args(argv)
    if a.stop_it:
        assert a.dev_every and a.stop_it % a.dev_every == 0, "--stop_it must be a multiple of --dev_every"
    if a.e_pairs == "sibling":
        assert a.tree_B > 1, "--e_pairs sibling needs --tree_B > 1"
    return a


def log0(*a):
    if dist.get_rank() == 0:
        print(time.strftime("%H:%M:%S"), *a, flush=True)


def allreduce_grads(params, world):
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
    grads = [p.grad for p in params]
    flat = torch._utils._flatten_dense_tensors(grads)
    dist.all_reduce(flat)
    flat /= world
    for g, s in zip(grads, torch._utils._unflatten_dense_tensors(flat, grads)):
        g.copy_(s)


def gather_list(obj):
    out = [None] * dist.get_world_size()
    dist.all_gather_object(out, obj)
    return [x for o in out for x in o]


_DIGIT_IDS = None


def sudoku_local_adv(tok, comp, rep_items, K, valid=None):
    """Per-cell local Gibbs weights for Sudoku (the verifier reward is a mean of independent per-cell checks, so the
    Gibbs target factorises over cells).
    A rollout is aligned only if its first `<answer>` (the span d1's parser reads) holds exactly 16 digit tokens
    before `</answer>` (and, if `valid` is given, valid[row] is True); its k-th digit token is cell k. For each
    originally empty cell i of the puzzle, the weight of the digit token is C_ki - mean over the group's aligned
    rollouts of C_i (group-relative, per cell).
    Returns (Aloc (B, G) float on comp.device, coverage = fraction of rollouts aligned)."""
    global _DIGIT_IDS
    if _DIGIT_IDS is None:
        _DIGIT_IDS = {tok.convert_tokens_to_ids(c): c for c in "0123456789"}
        _DIGIT_IDS = {i: c for i, c in _DIGIT_IDS.items() if i is not None and i != tok.unk_token_id}
    open_ids = tok("<answer>", add_special_tokens=False).input_ids
    close_first = tok("</answer>", add_special_tokens=False).input_ids[0]
    B, G = comp.shape
    rows = comp.tolist()
    cells = [None] * B  # per row: list of (position, cell index)
    for r, ids in enumerate(rows):
        if valid is not None and not valid[r]:
            continue
        j = -1
        for s in range(0, len(ids) - len(open_ids) + 1):
            if ids[s:s + len(open_ids)] == open_ids:
                j = s + len(open_ids)
                break
        if j < 0:
            continue
        pos = []
        for t in range(j, G):
            if ids[t] == close_first or ids[t] in (llada.EOS_ID, llada.EOT_ID):
                break
            if ids[t] in _DIGIT_IDS:
                pos.append(t)
        if len(pos) == 16:
            cells[r] = [(p, k) for k, p in enumerate(pos)]
    Aloc = torch.zeros(B, G, dtype=torch.float32)
    for g0 in range(0, B, K):
        it = rep_items[g0]
        puzzle = re.search(r"\d{16}", it["question"]).group(0)
        sol = str(it["gt"])
        empty = [i for i in range(16) if puzzle[i] == "0"]
        corr = {}  # (row, cell) -> 0/1
        for r in range(g0, g0 + K):
            if cells[r] is None:
                continue
            for p, k in cells[r]:
                if k in empty:
                    corr[(r, k)] = float(_DIGIT_IDS[rows[r][p]] == sol[k])
        for k in empty:
            vals = [v for (r, kk), v in corr.items() if kk == k]
            if len(vals) < 2:
                continue
            mu = sum(vals) / len(vals)
            for r in range(g0, g0 + K):
                if cells[r] is not None and (r, k) in corr:
                    p = dict((kk, pp) for pp, kk in cells[r])[k]
                    Aloc[r, p] = corr[(r, k)] - mu
    cov = sum(c is not None for c in cells) / max(B, 1)
    return Aloc.to(comp.device), cov


@torch.no_grad()
def dev_eval(model, tok, task, items, gen_len, block, bs, rank, world, per_item=False):
    """World-size-invariant greedy dev eval: prompts sorted by token length globally, fixed batches of `bs`
    (little padding, identical batch composition for any GPU count), batches dealt round-robin to ranks.
    per_item: also return the per-item scores in item order (gathered on every rank)."""
    model.eval()
    prompts = [tasks.build_prompt(tok, task, it["question"]) for it in items]
    plen = [len(tok(p, add_special_tokens=False).input_ids) for p in prompts]
    order = sorted(range(len(items)), key=lambda i: (plen[i], i))
    batches = [order[s:s + bs] for s in range(0, len(order), bs)]
    sc_sum, n, mine = 0.0, 0, []
    for idx in batches[rank::world]:
        ids = llada.left_pad(tok, [prompts[i] for i in idx], "cuda")
        x, _ = llada.generate(model, ids, gen_len, block, gen_len // 2, 0.0)
        txt = llada.decode(tok, x[:, ids.shape[1]:])
        sc = tasks.score(task, [items[i] for i in idx], txt)
        sc_sum += sum(sc)
        n += len(sc)
        mine += list(zip(idx, sc))
    tot = torch.tensor([sc_sum, n], dtype=torch.float64, device="cuda")
    dist.all_reduce(tot)
    acc = 100.0 * (tot[0] / tot[1]).item()
    if not per_item:
        return acc
    allp = dict(gather_list(mine))
    return acc, [allp[i] for i in range(len(items))]


def main():
    a = get_args()
    lr_ = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(lr_)
    dev = torch.device("cuda", lr_)
    backend = os.environ.get("DGA_BACKEND", "nccl")
    if backend == "nccl":
        dist.init_process_group("nccl", device_id=dev)
    else:  # e.g. DGA_BACKEND=gloo where NCCL initialisation is not available
        dist.init_process_group(backend)
    rank, world = dist.get_rank(), dist.get_world_size()
    random.seed(a.seed * 1000 + rank)
    torch.manual_seed(a.seed * 1000 + rank)
    os.makedirs(a.out, exist_ok=True)
    if rank == 0:
        json.dump(dict(vars(a), world=world), open(os.path.join(a.out, "args.json"), "w"), indent=1)

    tok = llada.load_tokenizer()
    train = tasks.load_split(a.task, "train")
    if a.task in ("math", "code"):  # [shared protocol] same filter as export_train_splits.py (code: 9,000 -> 5,985)
        train = [x for x in train if len(tok(tasks.build_prompt(tok, a.task, x["question"]),
                                             add_special_tokens=False).input_ids) <= a.max_prompt_tokens]
    dev_items = tasks.load_split(a.task, "dev")
    rng = random.Random(a.seed)
    order = list(range(len(train)))
    rng.shuffle(order)
    log0(f"task={a.task} train={len(train)} dev={len(dev_items)} world={world}")

    model = llada.load_base(dev)
    model = llada.add_lora(model, a.lora_r, a.lora_alpha, a.lora_dropout)
    if a.energy:
        ehead = energy_mod.add_energy(model, a.e_r, a.e_tail, dev)
    model.set_adapter("default")
    pol_params = [p for n, p in model.named_parameters() if "lora_" in n and ".default." in n]
    for p_ in pol_params:
        p_.data = p_.data.float()
    opt = torch.optim.AdamW(pol_params, lr=a.lr, betas=(0.9, 0.99), weight_decay=a.wd)
    if a.energy:
        e_params = [p for n, p in model.named_parameters() if "lora_" in n and ".energy." in n]
        for p_ in e_params:
            p_.data = p_.data.float()
        e_opt = torch.optim.AdamW(e_params + list(ehead.parameters()), lr=a.e_lr, betas=(0.9, 0.99), weight_decay=0.0)
        # sync energy head init
        for p_ in ehead.parameters():
            dist.broadcast(p_.data, 0)
    # sync LoRA init across ranks
    for n, p_ in model.named_parameters():
        if "lora_" in n:
            dist.broadcast(p_.data, 0)
    log0(f"policy lora params {sum(p.numel() for p in pol_params)/1e6:.1f}M")

    best_dev = -1
    step = 0
    start_it = 0
    state_path = os.path.join(a.out, "state.pt")
    if a.resume and os.path.exists(state_path):
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        named = dict(model.named_parameters())
        with torch.no_grad():
            for n, v in st["params"].items():
                named[n].copy_(v)
        opt.load_state_dict(st["opt"])
        if a.energy:
            ehead.load_state_dict(st["ehead"])
            e_opt.load_state_dict(st["e_opt"])
        start_it, step, best_dev = st["it"], st["step"], st["best_dev"]
        del st
        log0(f"resumed from {state_path}: it={start_it} step={step} best_dev={best_dev:.2f}")
    t_start = time.time()
    P_ = a.prompts
    best_seen, best_it, stopped = (best_dev if start_it > 0 else -1.0), start_it, False
    for it in range(start_it, a.iters):
        # ---------------- dev eval ----------------
        if a.dev_every and it % a.dev_every == 0 and not (it == start_it and it > 0):
            model.set_adapter("default")
            t0 = time.time()
            acc = dev_eval(model, tok, a.task, dev_items, a.gen_len, a.block, a.dev_bs, rank, world)
            log0(f"[dev] it={it} step={step} acc={acc:.2f} ({time.time()-t0:.0f}s)")
            if rank == 0:
                with open(os.path.join(a.out, "dev.jsonl"), "a") as f:
                    f.write(json.dumps({"it": it, "step": step, "dev": acc, "time": time.time() - t_start}) + "\n")
            if it > 0 and rank == 0:
                llada.save_adapter(model, os.path.join(a.out, f"ckpt-{it}"))
                if acc > best_dev:
                    best_dev = acc
                    with open(os.path.join(a.out, "best.txt"), "w") as f:
                        f.write(f"ckpt-{it} {acc:.2f}\n")
            if it > 0 and rank == 0:  # resumable state (all trainable params + optimizers), overwritten each time
                keep = (".default.", ".energy.") if a.energy else (".default.",)
                st = {"it": it, "step": step, "best_dev": best_dev, "opt": opt.state_dict(),
                      "params": {n: p_.detach().cpu() for n, p_ in model.named_parameters()
                                 if "lora_" in n and any(k in n for k in keep)}}
                if a.energy:
                    st["ehead"], st["e_opt"] = ehead.state_dict(), e_opt.state_dict()
                torch.save(st, state_path + ".tmp")
                os.replace(state_path + ".tmp", state_path)
                del st
            dist.barrier()
            if acc > best_seen:
                best_seen, best_it = acc, it
            if a.patience_rollouts and (it - best_it) * P_ * a.K * world >= a.patience_rollouts:
                log0(f"[early-stop] it={it}: no dev gain over {best_seen:.2f} (it={best_it}) for "
                     f"{(it - best_it) * P_ * a.K * world} rollouts")
                stopped = True
                break
        if a.stop_it and it >= a.stop_it:
            log0(f"[stop] it={it} (--stop_it {a.stop_it})")
            stopped = True
            break

        # ---------------- rollouts ----------------
        t0 = time.time()
        model.set_adapter("default")
        model.eval()
        base = (it * world + rank) * P_
        items = [train[order[(base + j) % len(train)]] for j in range(P_)]
        texts = [tasks.build_prompt(tok, a.task, x["question"]) for x in items]
        rep_items = [x for x in items for _ in range(a.K)]
        n_pre = a.K // a.tree_B
        ids = llada.left_pad(tok, [t for t in texts for _ in range(n_pre)], dev)
        P = ids.shape[1]
        x, commit = llada.generate(model, ids, a.gen_len, a.block, a.gen_len // 2, a.temp,
                                   early_stop=bool(a.early_stop), branch=a.tree_B)
        comp = x[:, P:]
        gtxt = llada.decode(tok, comp)
        sc = torch.tensor(tasks.score(a.task, rep_items, gtxt), device=dev)
        fmt = torch.tensor([tasks.format_score(a.task, g, strict=bool(a.fmt_strict)) for g in gtxt], device=dev)
        wf = None
        if a.task == "sudoku" and a.sd_gate:
            # cell credit only for answers in the requested format (16 digits 1-4): removes the chance-level credit
            # that d1's pad/truncate parser gives to misaligned digit strings
            wf = [tasks.format_score("sudoku", g, strict=True) >= 1.0 for g in gtxt]
            sc = sc * torch.tensor(wf, device=dev).float()
        R = sc + a.fmt_w * fmt
        cm = est.content_mask(comp)
        lens = cm.sum(1).float()
        group = torch.arange(P_, device=dev).repeat_interleave(a.K)
        if a.e_pairs == "sibling":
            egroup = torch.arange(P_ * n_pre, device=dev).repeat_interleave(a.tree_B)
        else:
            egroup = group
        Aloc = None
        if a.loc_w > 0 and a.task == "sudoku":
            Aloc, loc_cov = sudoku_local_adv(tok, comp, rep_items, a.K, valid=wf)
            loc_den = (Aloc != 0).sum().clamp(min=1).float()
            # negative cell weights act as linear unlikelihood on digit tokens: at full weight they drain digit mass
            # into non-digit tokens and break the answer format; --loc_neg scales them (0 = correct cells only)
            Aloc = torch.where(Aloc > 0, Aloc, Aloc * a.loc_neg)
        t_gen = time.time() - t0

        # ---------------- energy: score (out-of-sample) then update ----------------
        E = torch.zeros_like(R)
        e_loss_v, n_pairs = 0.0, 0
        if a.energy:
            model.set_adapter("energy")
            model.eval()
            with torch.no_grad():
                Es = []
                for s in range(0, x.shape[0], a.micro * 2):
                    Es.append(ehead(est.pooled_features(model, x[s:s + a.micro * 2], cm[s:s + a.micro * 2], P,
                                                        a.e_tail)))
                E = torch.cat(Es).detach()
            model.train()
            for _ in range(a.e_steps):
                e_opt.zero_grad(set_to_none=True)
                tot_loss = 0.0
                # BT needs all group members together: micro-batch by whole groups
                gpm = max(1, (a.micro * 2) // a.K)
                for g0 in range(0, P_, gpm):
                    sl = slice(g0 * a.K, min(P_, g0 + gpm) * a.K)
                    Em = ehead(est.pooled_features(model, x[sl], cm[sl], P, a.e_tail))
                    l, npair = est.bt_loss(Em, R[sl], egroup[sl])
                    l = l * (sl.stop - sl.start) / x.shape[0] + 1e-3 * (Em ** 2).mean() * (sl.stop - sl.start) / x.shape[0]
                    l.backward()
                    tot_loss += l.item()
                    n_pairs += npair
                allreduce_grads(e_params + list(ehead.parameters()), world)
                torch.nn.utils.clip_grad_norm_(e_params + list(ehead.parameters()), 1.0)
                e_opt.step()
                e_loss_v = tot_loss
            model.set_adapter("default")

        # ---------------- scores / weights ----------------
        Rg = R.view(P_, a.K)
        use_e = a.energy and it >= a.e_warm and a.lam_e > 0
        Eg = E.view(P_, a.K)
        dE = Eg - Eg.mean(1, keepdim=True)
        dEs = dE.flatten()
        tmp = torch.tensor([dEs.pow(2).sum().item(), dEs.numel()], device=dev, dtype=torch.float64)
        dist.all_reduce(tmp)
        e_std = math.sqrt(tmp[0].item() / max(tmp[1].item(), 1)) + 1e-6
        z = dE / e_std
        if a.z_clip > 0:
            z = z.clamp(-a.z_clip, a.z_clip)
        S = Rg - (a.lam_e * z if use_e else 0.0)
        A = S - S.mean(1, keepdim=True)
        if use_e and a.sign_lock:
            # verifier keeps sign authority: energy only modulates magnitudes within the verifier's verdict
            A = est.sign_lock(A, Rg, sc.view(P_, a.K))
        A_suf = None
        if a.tree_B > 1:
            # suffix (post-branch) tokens: baseline = mean over the tree_B siblings sharing the prefix (d-TreeRPO-style
            # step credit); prefix tokens keep the group-relative A (shared prefix copies sum to V(prefix) - V(root)).
            Ss = S.view(P_, n_pre, a.tree_B)
            Rs = Rg.view(P_, n_pre, a.tree_B)
            A_suf = Ss - Ss.mean(2, keepdim=True)
            if use_e and a.sign_lock:
                A_suf = est.sign_lock(A_suf, Rs, sc.view(P_, n_pre, a.tree_B))
            A_suf = A_suf.flatten()
        A = A.flatten()

        # energy diagnostics (out-of-sample: E scored before the energy update): within-group AUC of -E vs binary
        # correctness, and pair accuracy vs the continuous reward within the BT pair groups
        with torch.no_grad():
            same = egroup.unsqueeze(0) == egroup.unsqueeze(1)
            better = (R.unsqueeze(1) - R.unsqueeze(0)) > 1e-6
            pr = same & better
            pacc_num = float((pr & (E.unsqueeze(1) < E.unsqueeze(0))).sum().item())
            pacc_den = float(pr.sum().item())
            corr = (sc.view(P_, a.K) > 0.5)
            auc_num, auc_den = 0.0, 0.0
            for g in range(P_):
                pos, neg = Eg[g][corr[g]], Eg[g][~corr[g]]
                if len(pos) and len(neg):
                    auc_num += (pos.unsqueeze(1) < neg.unsqueeze(0)).float().sum().item()
                    auc_den += len(pos) * len(neg)

        # ---------------- policy update ----------------
        t1 = time.time()
        model.set_adapter("default")
        nseq = x.shape[0]
        model.train()
        stats = {"loss": 0.0, "gnorm": 0.0}
        for k in range(a.mu):
            opt.zero_grad(set_to_none=True)
            im, lm = est.block_random_masks(cm, P, a.num_t, a.block, a.p_clean, last_p=a.ans_block_p)
            denom = lens.sum()
            if a.tree_B > 1:
                gpos = torch.arange(cm.shape[1], device=dev)
                pre_r = gpos < (a.gen_len // a.block // 2) * a.block
                regions = [(pre_r, A), (~pre_r, A_suf)]
            else:
                regions = [(None, A)]
            for s in range(0, nseq, a.micro):
                sl = slice(s, s + a.micro)
                if a.kl <= 0 and all((Ar[sl].abs() < 1e-8).all() for _, Ar in regions) and (
                        Aloc is None or (Aloc[sl].abs() < 1e-8).all()):
                    continue
                lp = est.token_logps(model, x[sl], im[sl], P)
                loss = 0.0
                for reg, Ar in regions:
                    Am = Ar[sl]
                    lmr = lm[sl] if reg is None else lm[sl] & reg
                    cmr = cm[sl] if reg is None else cm[sl] & reg
                    nr = lens[sl] if reg is None else cmr.sum(1).float()
                    pos = est.seq_elbo(lp, lmr)
                    eu = est.seq_eubo(lp, lmr, cmr, a.eubo_beta)
                    negv = a.mix_w * eu + (1 - a.mix_w) * pos
                    ell = torch.where(Am > 0, pos, negv)
                    loss = loss - (Am * ell * nr).sum() / denom
                if Aloc is not None:
                    # per-cell local Gibbs term on answer digit tokens: masked-token log-prob averaged over the MC
                    # draws in which the token is masked, weighted by its cell-level weight
                    lmf = lm[sl].float()
                    cnt = lmf.sum(1)
                    lpm = (lp * lmf).sum(1) / cnt.clamp(min=1)
                    al = Aloc[sl] * (cnt > 0).float()
                    loss = loss - a.loc_w * (al * lpm).sum() / loc_den
                if a.kl > 0:  # masked KL to the base model (Table 2 '+ Masked KL' row)
                    with torch.no_grad(), model.disable_adapter():
                        lpr = est.token_logps(model, x[sl], im[sl], P)
                    lmf = lm[sl].float()
                    dlt = lpr - lp
                    k3 = (torch.exp(dlt) - dlt - 1) * lmf
                    loss = loss + a.kl * (k3.sum((1, 2)) / lmf.sum((1, 2)).clamp(min=1)).sum() / nseq
                loss.backward()
                stats["loss"] += loss.item()
            allreduce_grads(pol_params, world)
            gn = torch.nn.utils.clip_grad_norm_(pol_params, a.clip)
            stats["gnorm"] += gn.item() / a.mu
            decay = 1.0 - (1.0 - a.lr_end_frac) * min(1.0, step / max(1, a.iters * a.mu))
            lr_now = a.lr * min(1.0, (step + 1) / max(1, a.warmup)) * decay
            for gp in opt.param_groups:
                gp["lr"] = lr_now
            opt.step()
            step += 1
        t_train = time.time() - t1

        # ---------------- logging ----------------
        loc = torch.tensor([sc.sum().item(), sc.numel(), fmt.sum().item(), lens.sum().item(),
                            float((Rg.std(1) < 1e-6).sum().item()), P_, auc_num, auc_den, stats["loss"],
                            float(n_pairs), (sc.view(P_, a.K).max(1).values > 0.5).float().sum().item(),
                            pacc_num, pacc_den], device=dev, dtype=torch.float64)
        dist.all_reduce(loc)
        rec = {"it": it, "step": step, "reward": loc[0].item() / loc[1].item(), "fmt": loc[2].item() / loc[1].item(),
               "len": loc[3].item() / loc[1].item(), "zero_std": loc[4].item() / loc[5].item(),
               "pass@K": loc[10].item() / loc[5].item(),
               "e_auc": (loc[6] / loc[7]).item() if loc[7] > 0 else float("nan"),
               "e_pacc": (loc[11] / loc[12]).item() if loc[12] > 0 else float("nan"), "loss": loc[8].item() / world,
               "e_loss": e_loss_v, "gnorm": stats["gnorm"], "t_gen": t_gen, "t_train": t_train, "P": P}
        if Aloc is not None:
            rec["loc_cov"] = loc_cov
        if rank == 0:
            with open(os.path.join(a.out, "train.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
            if it % 5 == 0:
                log0(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))
                if it % 25 == 0:
                    print("SAMPLE:", gtxt[0][:800].replace("<|endoftext|>", ""), "| R=", R[0].item(), flush=True)

    if stopped:
        dist.destroy_process_group()
        return
    model.set_adapter("default")
    acc = dev_eval(model, tok, a.task, dev_items, a.gen_len, a.block, a.dev_bs, rank, world)
    log0(f"[dev] it={a.iters} step={step} acc={acc:.2f} (final)")
    if rank == 0:
        with open(os.path.join(a.out, "dev.jsonl"), "a") as f:
            f.write(json.dumps({"it": a.iters, "step": step, "dev": acc, "time": time.time() - t_start}) + "\n")
        llada.save_adapter(model, os.path.join(a.out, f"ckpt-{a.iters}"))
        if acc > best_dev:
            with open(os.path.join(a.out, "best.txt"), "w") as f:
                f.write(f"ckpt-{a.iters} {acc:.2f}\n")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
