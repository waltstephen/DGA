"""Masking estimator, Bradley-Terry energy loss and the verifier sign lock (dga/estimators.py)."""
import torch

from dga import estimators as est
from dga import llada

EOS = llada.EOS_ID


def _completions(lengths, G):
    comp = torch.randint(0, 1000, (len(lengths), G))
    for b, L in enumerate(lengths):
        comp[b, L:] = EOS
    return comp


def test_content_mask_includes_first_eos_only():
    comp = _completions([5, 64, 1], 64)
    cm = est.content_mask(comp)
    assert cm[0].tolist() == [True] * 6 + [False] * 58  # 5 tokens + the first EOS
    assert cm[1].all()  # no EOS: the whole completion is content
    assert cm[2].sum() == 2


def test_block_random_masks_structure():
    """Per draw: the chosen block is partly masked, later content blocks are fully masked, the tail after the first
    EOS is masked; the loss covers exactly the masked content tokens from the chosen block on (earlier blocks only get
    p_clean noise, outside the loss)."""
    G, P, T, bl = 256, 13, 2, 32
    torch.manual_seed(0)
    comp = _completions([3, 40, 100, 200, 256, 31, 32, 33], G)
    cm = est.content_mask(comp)
    is_mask, loss = est.block_random_masks(cm, P, T, block_length=bl, p_clean=0.15,
                                           gen=torch.Generator().manual_seed(1))
    assert is_mask.shape == (8, T, P + G) and loss.shape == (8, T, G)
    comp_mask = is_mask[..., P:]
    for b in range(8):
        Lc = int(cm[b].sum())
        for t in range(T):
            pos = loss[b, t].nonzero().flatten()
            assert len(pos) >= 1 and pos.max() < Lc
            start = int(pos.min()) // bl * bl  # first token of the chosen block
            assert start < Lc
            assert torch.equal(loss[b, t, start:], comp_mask[b, t, start:] & cm[b, start:])
            assert loss[b, t, start + bl:Lc].all()  # later content blocks fully masked
            assert comp_mask[b, t, Lc:].all()  # tail after the first EOS masked


def test_block_random_masks_answer_block():
    """last_p = 1: draw 0 always takes the last content block (the answer)."""
    G, bl = 256, 32
    comp = _completions([50, 130, 256, 7], G)
    cm = est.content_mask(comp)
    _, loss = est.block_random_masks(cm, 5, 2, block_length=bl, gen=torch.Generator().manual_seed(3), last_p=1.0)
    for b in range(4):
        last_blk = (int(cm[b].sum()) - 1) // bl
        assert int(loss[b, 0].nonzero().min()) // bl == last_blk


def test_bt_loss_prefers_low_energy_for_high_reward():
    R = torch.tensor([1.0, 0.0, 0.5, 1.0, 0.0])
    group = torch.tensor([0, 0, 0, 1, 1])
    good = torch.tensor([-1.0, 1.0, 0.0, -2.0, 2.0])  # lower energy for higher reward
    lg, n = est.bt_loss(good, R, group)
    lb, _ = est.bt_loss(-good, R, group)
    assert n == 4  # (0>1), (0>2), (2>1) in group 0; (3>4) in group 1; no cross-group pairs
    assert lg < lb
    zero, n0 = est.bt_loss(good, torch.ones(5), group)
    assert n0 == 0 and zero == 0


def test_sign_lock_keeps_verifier_verdict():
    # group 0: rewards differ; group 1: identical rewards, correctness from the verifier score
    R = torch.tensor([[1.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]])
    sc = torch.tensor([[1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 1.0, 0.0]])
    A = torch.tensor([[-0.3, 0.4, -0.2, 0.5], [-0.1, 0.2, 0.3, -0.4]])
    out = est.sign_lock(A, R, sc)
    assert torch.equal(out, torch.tensor([[0.0, 0.0, -0.2, 0.5], [0.0, 0.0, 0.3, -0.4]]))


def test_sign_lock_tree_layout_matches_flat_groups():
    """(P, n_pre, B) sibling groups are locked independently, exactly like flat groups of size B."""
    g = torch.Generator().manual_seed(0)
    R = torch.randint(0, 3, (3, 4, 4), generator=g).float() / 2
    sc = (R > 0.6).float()
    A = torch.randn(3, 4, 4, generator=g)
    tree = est.sign_lock(A, R, sc)
    flat = est.sign_lock(A.view(12, 4), R.view(12, 4), sc.view(12, 4)).view(3, 4, 4)
    assert torch.equal(tree, flat)


def test_seq_elbo_ignores_draws_without_loss_tokens():
    logp = torch.tensor([[[-1.0, -3.0, -5.0], [-2.0, -2.0, -2.0]]])
    loss = torch.tensor([[[True, True, False], [False, False, False]]])
    assert torch.allclose(est.seq_elbo(logp, loss), torch.tensor([-2.0]))
