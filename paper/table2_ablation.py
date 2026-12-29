"""Table 2: ablation on GSM8K. Every variant trains with dga_gsm8k's flags, seed and 240-iteration schedule (61,440
rollouts) plus one override (configs/ablation_gsm8k_*.sh); Full DGA = runs/dga_gsm8k. DGA has no KL term
(lambda = 0), so the KL row adds the masked KL (lambda = 0.05).
Selected checkpoint per run: best dev checkpoint (paper/common.py select).
Columns:
- GSM8K Acc. (test, len 512): results/test/<run>/gsm8k_512.jsonl of the selected checkpoint
- Delta Acc.: row accuracy - Full accuracy (points)
- Reward Std (sigma_R): std of the per-iteration mean train reward over iterations 120-239 (runs/<run>/train.jsonl)
- Mean ESS: mean over prompts of ESS/K = 1 / (K sum w^2), in %, from results/table2/ess_<run>.jsonl
  (scripts/energy_analysis.py: 250 dev prompts x 8 samples at the selected checkpoint); weights w = softmax_group(S),
  S = R + fmt_w * fmt - lam_e * z(E) with z = (E - group mean of E) / global std of that difference, clipped to
  +-z_clip unless the row removes clipping, as in train.py
- Failure Mode: 'diverged (it N)' if an iteration of runs/<run>/train.jsonl has a non-finite loss or grad norm; else
  'late decline (dev best B @it I -> final F)' if the final dev accuracy is more than 2.0 points below the run's best;
  else 'none'
usage: python paper/table2_ablation.py [--md paper_outputs/table2.md]"""
import collections
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

ROWS = [("dga_gsm8k", "Full DGA"), ("ablation_gsm8k_no_energy", "w/o Energy Model"),
        ("ablation_gsm8k_kl", "+ Masked KL (λ = 0.05)"), ("ablation_gsm8k_no_clip", "w/o Weight Clipping")]
LO, HI = 120, 240


def ess(run):
    a = C.run_args(run)
    g = collections.defaultdict(list)
    for r in C.jl(os.path.join(C.RESULTS, "table2", f"ess_{run}.jsonl")):
        g[r["prompt"]].append(r)
    use_e = a["energy"] and a["lam_e"] > 0
    dev_all = [r["energy"] - np.mean([q["energy"] for q in grp]) for grp in g.values() for r in grp]
    sd = math.sqrt(np.mean(np.square(dev_all))) + 1e-6
    out = []
    for grp in g.values():
        mE = np.mean([r["energy"] for r in grp])
        S = []
        for r in grp:
            z = (r["energy"] - mE) / sd
            if a["z_clip"] > 0:
                z = max(-a["z_clip"], min(a["z_clip"], z))
            S.append(r["reward"] + a["fmt_w"] * r["fmt"] - (a["lam_e"] * z if use_e else 0.0))
        w = np.exp(np.array(S) - max(S))
        w = w / w.sum()
        out.append(1.0 / (len(w) * np.square(w).sum()))
    return 100 * float(np.mean(out))


def reward_std(run):
    v = [r["reward"] for r in C.jl(os.path.join(C.RUNS, run, "train.jsonl")) if LO <= r["it"] < HI]
    return float(np.std(v))


def failure(run):
    for r in C.jl(os.path.join(C.RUNS, run, "train.jsonl")):
        if not (math.isfinite(r["loss"]) and math.isfinite(r["gnorm"])):
            return f"diverged (it {r['it']})"
    dv = C.jl(os.path.join(C.RUNS, run, "dev.jsonl"))
    best = max((d for d in dv if d["it"] > 0), key=lambda d: (d["dev"], -d["it"]))
    last = max(dv, key=lambda d: d["it"])
    if last["dev"] < best["dev"] - 2.0:
        return f"late decline (dev best {best['dev']:.1f} @it {best['it']} -> final {last['dev']:.1f})"
    return "none"


def table2():
    cells = {}
    for run, _ in ROWS:
        rows = C.test_rows(run, "gsm8k", 512)
        sel = C.select(run)
        assert C.test_meta(run, "gsm8k", 512)["checkpoint"] == sel["ckpt"], run
        cells[run] = dict(acc=C.accuracy(rows), keys=set(rows), rstd=reward_std(run), ess=ess(run),
                          fail=failure(run), ckpt=sel["ckpt"])
    full = cells["dga_gsm8k"]
    out = ["Table 2: Ablation on GSM8K", "",
           "| Method Variant | GSM8K Acc. (test, len 512) | Δ Acc. | Reward Std (σ_R) | Mean ESS | Failure Mode |",
           "|---|:-:|:-:|:-:|:-:|:-:|"]
    for run, name in ROWS:
        c = cells[run]
        assert c["keys"] == full["keys"]
        dl = "—" if run == "dga_gsm8k" else f"{c['acc'] - full['acc']:+.2f}"
        out.append(f"| {name} | {c['acc']:.2f} | {dl} | {c['rstd']:.3f} | {c['ess']:.1f}% | {c['fail']} |")
    out += ["", f"Acc. in %, Δ Acc. = variant − Full DGA (points). σ_R = std of the per-iteration mean train reward, "
            f"iterations {LO}-{HI - 1}. Mean ESS = mean over prompts of ESS/K (K = 8 samples per prompt). Selected "
            "checkpoints: " + ", ".join(f"`{cells[r]['ckpt']}`" for r, _ in ROWS) + "."]
    return out, cells


def main():
    out, _ = table2()
    txt = "\n".join(out)
    print(txt)
    if "--md" in sys.argv:
        C.write(sys.argv[sys.argv.index("--md") + 1], txt)


if __name__ == "__main__":
    main()
