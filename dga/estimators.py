"""Block-wise masked-diffusion likelihood surrogates (SPG-style block_random masking), the energy model and the
verifier sign lock of the Gibbs weights."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import llada


def content_mask(comp_ids):
    """1 for completion tokens up to and including the first EOS (d1/SPG completion_mask)."""
    is_eos = comp_ids == llada.EOS_ID
    G = comp_ids.shape[1]
    eos_idx = torch.where(is_eos.any(1), is_eos.int().argmax(1), torch.full_like(is_eos[:, 0], G, dtype=torch.long))
    ar = torch.arange(G, device=comp_ids.device).unsqueeze(0)
    return ar <= eos_idx.unsqueeze(1)


def block_random_masks(cm, P, num_t, block_length=32, p_clean=0.15, gen=None, last_p=0.0):
    """SPG `block_random` forward process, vectorised.
    cm: (B, G) bool content mask. Returns is_mask (B, num_t, P+G) bool, loss_mask (B, num_t, G) bool.
    A random block b (distinct across the num_t draws when possible) is partially masked (n ~ U[1, len]),
    later blocks fully masked, content tail (after first EOS) masked, earlier blocks/prompt masked w.p. p_clean.
    last_p: probability that draw 0 uses the last content block (where the final answer is written) instead of a
    uniform block (answer-focused estimator; no importance correction)."""
    B, G = cm.shape
    dev = cm.device
    nb = G // block_length
    Lc = cm.sum(1)  # >= 1
    nbc = (Lc - 1) // block_length + 1
    perm = torch.argsort(torch.rand(B, nb, device=dev, generator=gen), dim=1)[:, :num_t]
    blk = perm % nbc.unsqueeze(1)  # (B, T)
    if last_p > 0:
        use_last = torch.rand(B, device=dev, generator=gen) < last_p
        blk[:, 0] = torch.where(use_last, nbc - 1, blk[:, 0])
    ml = torch.clamp(Lc.unsqueeze(1) - block_length * blk, max=block_length)  # (B, T) >= 1
    n = 1 + (torch.rand(B, num_t, device=dev, generator=gen) * ml.float()).long()
    n = torch.minimum(n, ml)
    off = torch.arange(block_length, device=dev)
    sc = torch.rand(B, num_t, block_length, device=dev, generator=gen)
    sc = torch.where(off.view(1, 1, -1) < ml.unsqueeze(-1), sc, torch.full_like(sc, 2.0))
    rk = torch.argsort(torch.argsort(sc, dim=-1), dim=-1)
    chosen = rk < n.unsqueeze(-1)  # (B, T, bl)
    g = torch.arange(G, device=dev)
    gb = (g // block_length).view(1, 1, G)
    go = (g % block_length).view(1, 1, G).expand(B, num_t, G)
    in_blk = gb == blk.unsqueeze(-1)
    ch = torch.gather(chosen, 2, go)
    tail = ~cm.unsqueeze(1).expand(B, num_t, G)
    comp_mask = (gb > blk.unsqueeze(-1)) | (in_blk & ch) | tail
    clean_c = gb < blk.unsqueeze(-1)
    noise_c = clean_c & (torch.rand(B, num_t, G, device=dev, generator=gen) < p_clean)
    noise_p = torch.rand(B, num_t, P, device=dev, generator=gen) < p_clean
    is_mask = torch.cat([noise_p, comp_mask | noise_c], dim=2)
    loss_mask = comp_mask & cm.unsqueeze(1)
    return is_mask, loss_mask


def token_logps(model, ids, is_mask, P, chunk=8):
    """ids (B, L); is_mask (B, T, L). Returns per-token log p of the clean token at completion positions (B, T, G)."""
    B, T, L = is_mask.shape
    noisy = torch.where(is_mask, torch.full_like(is_mask, llada.MASK_ID, dtype=torch.long),
                        ids.unsqueeze(1).expand(B, T, L)).reshape(B * T, L)
    tgt = ids[:, P:].unsqueeze(1).expand(B, T, L - P).reshape(B * T, L - P)
    head = llada.lm_head(model)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = llada.hidden_states(model, noisy)[:, P:]
    out = []
    for i in range(0, B * T, chunk):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = head(h[i:i + chunk])
        lp = torch.log_softmax(lg.float(), dim=-1)
        out.append(torch.gather(lp, -1, tgt[i:i + chunk].unsqueeze(-1)).squeeze(-1))
    return torch.cat(out, 0).view(B, T, L - P)


def seq_elbo(logp, loss_mask):
    """Per-sequence mean masked-token log-prob averaged over MC draws with >= 1 loss token (SPG positive-trace
    estimator). (B,)"""
    lm = loss_mask.float()
    cnt = lm.sum(-1)
    per = (logp * lm).sum(-1) / cnt.clamp(min=1)
    valid = (cnt > 0).float()
    return (per * valid).sum(1) / valid.sum(1).clamp(min=1)


def seq_eubo(logp, loss_mask, cm, beta=1.5):
    """SPG EUBO surrogate: (1/beta) mean_i log mean_t [p^beta 1(masked)/t_emp]. (B,)"""
    lm = loss_mask.float()
    t_emp = lm.sum(-1) / cm.float().sum(-1, keepdim=True).clamp(min=1)  # (B, T)
    avg = (torch.exp(beta * logp) * lm / t_emp.unsqueeze(-1).clamp(min=1e-8)).mean(1)  # (B, G)
    valid = avg > 0
    lavg = torch.log(torch.where(valid, avg, torch.ones_like(avg)))
    return (lavg * valid).sum(-1) / valid.sum(-1).clamp(min=1) / beta


class EnergyHead(nn.Module):
    """MLP on pooled clean hidden states of the completion -> scalar energy E_phi(x, q) (low = preferred)."""

    def __init__(self, d=llada.HIDDEN, hidden=1024):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, pooled):
        return self.net(pooled.float()).squeeze(-1)


def pooled_features(model, ids, cm, P, tail=0):
    """Mean-pooled final hidden states over completion content tokens (clean sequence).
    tail > 0: concatenate the mean over the last `tail` content tokens (where the final answer is written), so the
    answer is not drowned by long reasoning text. Returns (B, d) or (B, 2d)."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = llada.hidden_states(model, ids)[:, P:]
    w = cm.float().unsqueeze(-1)
    feat = (h.float() * w).sum(1) / w.sum(1).clamp(min=1)
    if tail <= 0:
        return feat
    L = cm.sum(1, keepdim=True)  # content length (B, 1)
    pos = torch.arange(cm.shape[1], device=cm.device).unsqueeze(0)
    wt = (cm & (pos >= L - tail)).float().unsqueeze(-1)
    return torch.cat([feat, (h.float() * wt).sum(1) / wt.sum(1).clamp(min=1)], dim=-1)


def bt_loss(E, R, group, beta=1.0, margin=1e-6):
    """Bradley-Terry ranking loss within prompt groups: P(i > j) = sigmoid((E_j - E_i)/beta) for R_i > R_j."""
    same = group.unsqueeze(0) == group.unsqueeze(1)
    better = (R.unsqueeze(1) - R.unsqueeze(0)) > margin  # [i, j] : R_i > R_j
    pairs = same & better
    if pairs.sum() == 0:
        return E.sum() * 0.0, 0
    diff = (E.unsqueeze(0) - E.unsqueeze(1)) / beta  # [i, j] = E_j - E_i
    gap = (R.unsqueeze(1) - R.unsqueeze(0)).clamp(min=0)
    w = pairs.float() * (0.5 + gap)  # larger reward gaps weigh more
    loss = -(F.logsigmoid(diff) * w).sum() / w.sum()
    return loss, int(pairs.sum())


def sign_lock(A, R, sc):
    """Weight clipping by the verifier verdict, per group along the last dim: a rollout whose shaped reward R is above
    its group mean keeps A >= 0, one below keeps A <= 0; in a group without reward contrast, verified-correct rollouts
    (sc > 0.5) keep A >= 0 and the others A <= 0. The energy term thus only reshapes magnitudes inside a verdict."""
    Rbar = R.mean(-1, keepdim=True)
    flat = (R.max(-1, keepdim=True).values - R.min(-1, keepdim=True).values) < 1e-6
    good = torch.where(flat, sc > 0.5, R > Rbar + 1e-6)
    bad = torch.where(flat, sc <= 0.5, R < Rbar - 1e-6)
    return torch.where(good, A.clamp(min=0), torch.where(bad, A.clamp(max=0), A))
