"""The learned energy model E_phi: a second LoRA adapter ("energy") on the shared LLaDA trunk plus an MLP head on
pooled clean hidden states of the completion (estimators.EnergyHead / pooled_features).

On disk (scripts/export_energy.py, the released checkpoints) an energy model is a directory with
  adapter_config.json, adapter_model.safetensors   LoRA weights of the energy adapter (PEFT format, float32)
  energy_head.safetensors                          EnergyHead state dict
  energy_config.json                               {"e_r", "e_tail", "d", "it"}
"""
import json
import os

import torch

from . import estimators as est
from . import llada

NAME = "energy"


def lora_config(r):
    from peft import LoraConfig
    return LoraConfig(r=r, lora_alpha=r, target_modules=llada.LORA_TARGETS, lora_dropout=0.0, task_type="CAUSAL_LM")


def add_energy(model, r, e_tail, device):
    """Add the (freshly initialised) energy adapter to a PEFT model and return a new EnergyHead on `device`."""
    model.add_adapter(NAME, lora_config(r))
    return est.EnergyHead(d=llada.HIDDEN * (2 if e_tail > 0 else 1)).to(device)


def save(path, lora_state, head_state, e_r, e_tail, it=None):
    """lora_state: {param name: tensor} of the energy adapter, names as in model.named_parameters() (".energy." in
    the LoRA module path) or already without the adapter name."""
    from safetensors.torch import save_file
    os.makedirs(path, exist_ok=True)
    lora = {n.replace(f".{NAME}.", "."): v.detach().cpu().contiguous() for n, v in lora_state.items()}
    save_file(lora, os.path.join(path, "adapter_model.safetensors"), metadata={"format": "pt"})
    save_file({k: v.detach().cpu().contiguous() for k, v in head_state.items()},
              os.path.join(path, "energy_head.safetensors"), metadata={"format": "pt"})
    cfg = lora_config(e_r)
    cfg.base_model_name_or_path = llada.MODEL_ID
    cfg.inference_mode = True
    cfg.save_pretrained(path)
    d = head_state["net.0.weight"].shape[0]
    with open(os.path.join(path, "energy_config.json"), "w") as f:
        json.dump({"e_r": e_r, "e_tail": e_tail, "d": d, "it": it}, f, indent=1)


def load(model, path, device):
    """Attach the energy model in `path` to a PEFT model (adapter "energy", weights copied exactly as saved) and
    return (EnergyHead in eval mode, energy_config dict)."""
    from safetensors.torch import load_file
    cfg = json.load(open(os.path.join(path, "energy_config.json")))
    ehead = add_energy(model, cfg["e_r"], cfg["e_tail"], device)
    lora = load_file(os.path.join(path, "adapter_model.safetensors"))
    named = {n: p for n, p in model.named_parameters() if f".{NAME}." in n}
    assert len(named) == len(lora), (len(named), len(lora))
    with torch.no_grad():
        for n, p in named.items():
            p.copy_(lora[n.replace(f".{NAME}.", ".")])
    ehead.load_state_dict(load_file(os.path.join(path, "energy_head.safetensors")))
    ehead.eval()
    return ehead, cfg
