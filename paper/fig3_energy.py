"""Fig. 3: learned energy vs ground-truth correctness on 2,000 GSM8K trajectories (250 dev prompts x 8 samples,
temperature 0.9) of the final GSM8K policy (runs/dga_gsm8k/ckpt-220), scored by the run's learned energy model:
results/fig3/energy_dga_gsm8k.jsonl (scripts/energy_analysis.py). Class means, Pearson r(energy, reward) and the
accuracy of the lowest-energy quartile ('Top-25% Acc').
Writes .png / .pdf and a .json with the statistics and the commands behind the input.
usage: python paper/fig3_energy.py [--data results/fig3/energy_dga_gsm8k.jsonl] [--out paper_outputs/fig3]"""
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


def stats(rows):
    E = np.array([r["energy"] for r in rows])
    R = np.array([r["reward"] for r in rows], float)
    ok = R >= 0.5
    q = np.quantile(E, 0.25)
    return E, R, ok, {
        "n": len(rows), "prompts": len({r["prompt"] for r in rows}), "n_correct": int(ok.sum()),
        "n_incorrect": int((~ok).sum()), "mean_E_correct": float(E[ok].mean()), "mean_E_incorrect": float(E[~ok].mean()),
        "pearson_r": float(np.corrcoef(E, R)[0, 1]), "top25_lowest_energy_acc": float(100 * R[E <= q].mean()),
        "accuracy_all": float(100 * R.mean())}


def plot(E, ok, st, out):
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.5, 5.7))
    rng = np.random.default_rng(0)
    for x0, m, col in ((0, ~ok, "#4d5563"), (1, ok, "#ff7f0e")):
        ax.scatter(x0 + rng.uniform(-0.12, 0.12, m.sum()), E[m], s=22, alpha=0.5, color=col, edgecolors="none")
        mu = E[m].mean()
        ax.hlines(mu, x0 - 0.12, x0 + 0.12, colors="black", lw=3)
        ax.text(x0 + 0.15, mu, f"Mean: {mu:.2f}", va="center", fontsize=13, fontweight="bold")
    ax.text(0.97, 0.88, f"Correlation\nPearson $r = {st['pearson_r']:.2f}$\n"
                        f"Top-25% Acc $= {st['top25_lowest_energy_acc']:.1f}\\%$",
            transform=ax.transAxes, ha="right", va="top", fontsize=11,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="black"))
    ax.set_xticks([0, 1], ["Incorrect\n(Reward=0)", "Correct\n(Reward=1)"], fontweight="bold")
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(E.min() - 0.5, E.max() + 2.0)
    ax.set_xlabel("Ground Truth Reward", fontsize=14, fontweight="bold")
    ax.set_ylabel(r"Learned Energy $E_\phi(x, q)$", fontsize=14, fontweight="bold")
    ax.set_title("Energy vs. Solution Quality", fontsize=16, fontweight="bold")
    fig.savefig(out + ".png", dpi=200, bbox_inches="tight")
    fig.savefig(out + ".pdf", bbox_inches="tight", metadata={"CreationDate": None})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=os.path.join(C.RESULTS, "fig3", "energy_dga_gsm8k.jsonl"))
    p.add_argument("--out", default=os.path.join(C.OUT, "fig3"))
    a = p.parse_args()
    rows = C.jl(a.data)
    E, R, ok, st = stats(rows)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    plot(E, ok, st, a.out)
    ck, it = rows[0]["ckpt"], rows[0]["energy_it"]
    run = ck.split("/")[1]
    st["provenance"] = {
        "data": C.rel(a.data), "checkpoint": ck, "energy_model_iteration": it,
        "energy_export": f"python scripts/export_energy.py --state runs/{run}/state.pt --args runs/{run}/args.json "
                         f"--out runs/{run}/energy",
        "command": f"torchrun --nproc_per_node <NGPU> scripts/energy_analysis.py --ckpt {ck} --energy runs/{run}/energy "
                   f"--args runs/{run}/args.json --num {st['n']} --K {st['n'] // st['prompts']} --out {C.rel(a.data)}",
        "figure": "python paper/fig3_energy.py --out paper_outputs/fig3"}
    with open(a.out + ".json", "w") as f:
        json.dump(st, f, indent=1)
    print(json.dumps({k: v for k, v in st.items() if k != "provenance"}, indent=1))


if __name__ == "__main__":
    main()
