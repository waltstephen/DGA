"""Energy model on-disk format (dga/energy.py; the released <task>/energy/ directories): save -> load restores the
exact adapter and head on a fresh policy model, without touching the policy adapter."""
import torch
import torch.nn as nn
from transformers import PretrainedConfig

from dga import energy, llada


class Toy(nn.Module):
    """Two-layer stand-in with LLaDA's LoRA target module names."""

    def __init__(self, d=16):
        super().__init__()
        self.config = PretrainedConfig()
        self.layers = nn.ModuleList(nn.ModuleDict({n: nn.Linear(d, d, bias=False) for n in llada.LORA_TARGETS})
                                    for _ in range(2))

    def prepare_inputs_for_generation(self, *a, **k):
        return k


def _policy(seed):
    torch.manual_seed(seed)
    return llada.add_lora(Toy(), r=4, alpha=4, dropout=0.0)


def test_save_load_roundtrip(tmp_path):
    src = _policy(0)
    head = energy.add_energy(src, r=8, e_tail=32, device="cpu")
    with torch.no_grad():
        for n, p in src.named_parameters():
            if ".energy." in n:
                p.copy_(torch.randn_like(p))
        for p in head.parameters():
            p.copy_(torch.randn_like(p))
    lora = {n: p for n, p in src.named_parameters() if ".energy." in n}
    energy.save(tmp_path, lora, head.state_dict(), e_r=8, e_tail=32, it=220)

    dst = _policy(1)
    default_before = {n: p.clone() for n, p in dst.named_parameters() if ".default." in n}
    head2, cfg = energy.load(dst, tmp_path, "cpu")
    assert cfg == {"e_r": 8, "e_tail": 32, "d": 2 * llada.HIDDEN, "it": 220}
    loaded = {n: p for n, p in dst.named_parameters() if ".energy." in n}
    assert loaded.keys() == lora.keys()
    for n in lora:
        assert torch.equal(loaded[n], lora[n]), n
    for n, p in dst.named_parameters():
        if ".default." in n:
            assert torch.equal(p, default_before[n]), n
    x = torch.randn(3, 2 * llada.HIDDEN)
    head.eval()
    assert torch.equal(head(x), head2(x))
