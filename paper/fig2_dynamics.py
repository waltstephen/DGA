"""Fig. 2: GSM8K training dynamics of Diffu-GRPO (runs/diffu_grpo_gsm8k) and DGA (runs/dga_gsm8k) vs completed
rollouts (the budget unit shared by all methods; optimizer steps per rollout differ between methods).
- Validation accuracy: dev curve (held-out GSM8K train problems, greedy, length 256): DGA runs/dga_gsm8k/dev.jsonl;
  Diffu-GRPO runs/diffu_grpo_gsm8k/dev_curve.jsonl, whose rollout-0 point is the base model (DGA's it-0 dev point)
- Policy entropy: results/fig2/entropy.jsonl (scripts/entropy_ckpts.py: mean entropy of the predictive distribution
  at commit, greedy decoding of 256 dev prompts) for the base model and every saved checkpoint of both runs
- Normalized reward: fraction of training rollouts judged correct by the method's own training verifier, per
  iteration (DGA train.jsonl: reward - fmt_w * fmt; Diffu-GRPO trainer_log.jsonl: rewards/correctness_reward_func / 2,
  which requires the answer inside <answer> tags), averaged over a trailing 3k-rollout window
Writes .png / .pdf and a .json with the plotted series and the commands behind every input.
usage: python paper/fig2_dynamics.py [--out paper_outputs/fig2]"""
import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

DGA, D1 = "dga_gsm8k", "diffu_grpo_gsm8k"
COL = {"DGA (Ours)": "#e34a33", "Diffu-GRPO": "#9c8fd8"}
WIN = 3000


def smooth(x, y, win=WIN):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return x, np.array([y[(x > xi - win) & (x <= xi)].mean() for xi in x])


def series():
    per_it = C.rollouts_per_iteration(DGA)
    fmt_w = C.run_args(DGA)["fmt_w"]
    dv = C.jl(os.path.join(C.RUNS, DGA, "dev.jsonl"))
    tr = C.jl(os.path.join(C.RUNS, DGA, "train.jsonl"))
    ent = {r["ckpt"]: r["entropy"] for r in C.jl(os.path.join(C.RESULTS, "fig2", "entropy.jsonl"))}
    info = json.load(open(os.path.join(C.RUNS, D1, "launch_info.json")))
    cur = sorted((c for c in C.jl(os.path.join(C.RUNS, D1, "dev_curve.jsonl")) if c.get("len", 256) == 256),
                 key=lambda c: c["rollouts"])
    logs = [r for r in C.jl(os.path.join(C.RUNS, D1, "trainer_log.jsonl")) if "rewards/correctness_reward_func" in r]
    base_dev = dv[0]["dev"]
    assert dv[0]["it"] == 0

    def ent_curve(cks):
        pts = [(ro, ent[ck]) for ro, ck in cks]
        return [p[0] for p in pts], [p[1] for p in pts]

    s = {"DGA (Ours)": {
        "dev": ([d["it"] * per_it for d in dv], [d["dev"] for d in dv]),
        "entropy": ent_curve([(0, "base")] + [(d["it"] * per_it, f"runs/{DGA}/ckpt-{d['it']}") for d in dv
                                              if d["it"] > 0]),
        "reward": smooth([(r["it"] + 1) * per_it for r in tr], [r["reward"] - fmt_w * r["fmt"] for r in tr])},
        "Diffu-GRPO": {
        "dev": ([0] + [c["rollouts"] for c in cur], [base_dev] + [c["acc"] for c in cur]),
        "entropy": ent_curve([(0, "base")] + [(c["rollouts"], c["ckpt"]) for c in cur]),
        "reward": smooth([r["step"] * info["rollouts_per_step"] for r in logs],
                         [r["rewards/correctness_reward_func"] / 2.0 for r in logs])}}
    return s


def plot(s, out):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(6.4, 6.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.9], hspace=0.45, wspace=0.35)
    ax_dev = fig.add_subplot(gs[0, :])
    ax_ent, ax_rew = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    for name in ("Diffu-GRPO", "DGA (Ours)"):
        k = 1000.0
        lw = 2.2 if name.startswith("DGA") else 1.6
        x, y = s[name]["dev"]
        ax_dev.plot(np.array(x) / k, y, "-o", ms=4, lw=lw, color=COL[name], label=name)
        x, y = s[name]["entropy"]
        ax_ent.plot(np.array(x) / k, y, "-o", ms=4, lw=lw, color=COL[name], label=name)
        x, y = s[name]["reward"]
        ax_rew.plot(np.array(x) / k, y, "-", lw=lw, color=COL[name], label=name)
    ax_dev.set_title("Training Dynamics on GSM8K", fontweight="bold")
    ax_dev.set_ylabel("Validation Accuracy (%)", fontweight="bold")
    ax_dev.legend(loc="lower right")
    ax_ent.set_title("Policy Entropy", fontweight="bold")
    ax_ent.set_ylabel("Entropy (nats/token)")
    ax_rew.set_title("Avg. Normalized Reward", fontweight="bold")
    ax_rew.set_ylabel("Reward (0-1)")
    for ax in (ax_dev, ax_ent, ax_rew):
        ax.set_xlabel("Completed Rollouts (k)")
        ax.grid(alpha=0.3)
    fig.savefig(out + ".png", dpi=200, bbox_inches="tight")
    fig.savefig(out + ".pdf", bbox_inches="tight", metadata={"CreationDate": None})


def provenance():
    ck_dga = " ".join(f"runs/{DGA}/ckpt-{d['it']}" for d in C.jl(os.path.join(C.RUNS, DGA, "dev.jsonl")) if d["it"] > 0)
    ck_d1 = " ".join(c["ckpt"] for c in sorted(C.jl(os.path.join(C.RUNS, D1, "dev_curve.jsonl")),
                                                key=lambda c: c["rollouts"]))
    tr = "torchrun --nproc_per_node <NGPU> scripts/entropy_ckpts.py --task gsm8k --num 256 "
    return {"DGA": {"train": "bash configs/dga_gsm8k.sh",
                    "inputs": [f"runs/{DGA}/dev.jsonl", f"runs/{DGA}/train.jsonl", f"runs/{DGA}/args.json"],
                    "entropy": tr + f"--base --ckpts {ck_dga} --out results/fig2/entropy.jsonl"},
            "Diffu-GRPO": {"train": "bash configs/baselines/diffu_grpo_gsm8k.sh",
                           "inputs": [f"runs/{D1}/dev_curve.jsonl", f"runs/{D1}/trainer_log.jsonl",
                                      f"runs/{D1}/launch_info.json"],
                           "entropy": tr + f"--ckpts {ck_d1} --out results/fig2/entropy.jsonl"},
            "figure": "python paper/fig2_dynamics.py --out paper_outputs/fig2"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(C.OUT, "fig2"))
    a = p.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    s = series()
    plot(s, a.out)
    res = {k: {m: [list(map(float, v[0])), list(map(float, v[1]))] for m, v in d.items()} for k, d in s.items()}
    res["provenance"] = provenance()
    with open(a.out + ".json", "w") as f:
        json.dump(res, f, indent=1)
    for name, d in s.items():
        print(f"{name}: dev {d['dev'][1][0]:.1f} -> best {max(d['dev'][1]):.1f} / final {d['dev'][1][-1]:.1f}; "
              f"entropy {d['entropy'][1][0]:.3f} -> {d['entropy'][1][-1]:.3f}; reward {min(d['reward'][1]):.2f}-"
              f"{max(d['reward'][1]):.2f}")
    print("wrote", a.out + ".{png,pdf,json}")


if __name__ == "__main__":
    main()
