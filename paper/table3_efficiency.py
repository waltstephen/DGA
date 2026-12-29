"""Table 3: training efficiency on GSM8K of Diffu-GRPO, d-TreeRPO and DGA: each method's full GSM8K run at the shared
61.4k-rollout budget, on identical GPUs (per-run GPU count as used).
- Time (h): wall hours of the full run. Baselines: trainer 'train_runtime' (runs/<run>/trainer_log.jsonl; they share
  their GPUs with the dev-selection watcher); DGA: last 'time' of runs/dga_gsm8k/dev.jsonl (in-loop dev evals
  included)
- Rel. Cost: GPU-hours / Diffu-GRPO's GPU-hours
- Memory (GB): peak per-GPU memory of the trainer (results/table3/gpumem.jsonl, scripts/gpumem_sampler.py); for runs
  without samples, the method's short profiling run with the identical per-GPU batch (configs/profile_dga_gsm8k.sh,
  configs/baselines/profile_dtreerpo_gsm8k.sh), marked '(profile)'
- Throughput (tok/s/GPU): completed rollouts x 256 canvas tokens / (wall s x GPUs) (every method decodes all 256
  positions; d-TreeRPO rollouts = leaf completions)
- Inference Protocol: all three decode test prompts directly (greedy, d1 harness).
usage: python paper/table3_efficiency.py [--md paper_outputs/table3.md]"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

ORDER = [("Diffu-GRPO", "diffu_grpo_gsm8k", None), ("d-TreeRPO", "dtreerpo_gsm8k", "profile_dtreerpo_gsm8k"),
         ("DGA", "dga_gsm8k", "profile_dga_gsm8k")]


def peak_mem():
    mem = {}
    for r in C.jl(os.path.join(C.RESULTS, "table3", "gpumem.jsonl")):
        mem[r["run"]] = max(mem.get(r["run"], 0), r["mib"])
    return mem


def run_stats(run):
    """(GPUs, wall seconds, completed rollouts)."""
    d = os.path.join(C.RUNS, run)
    if os.path.exists(os.path.join(d, "args.json")):
        tr = C.jl(os.path.join(d, "train.jsonl"))
        return C.run_args(run)["world"], C.jl(os.path.join(d, "dev.jsonl"))[-1]["time"], \
            len(tr) * C.rollouts_per_iteration(run)
    info = json.load(open(os.path.join(d, "launch_info.json")))
    rt = [r for r in C.jl(os.path.join(d, "trainer_log.jsonl")) if "train_runtime" in r]
    return info["nproc"], rt[-1]["train_runtime"], info["max_steps"] * info["rollouts_per_step"]


def table():
    mem = peak_mem()
    rows = {}
    for name, run, prof in ORDER:
        g, s, ro = run_stats(run)
        if f"runs/{run}" in mem:
            pk, src = mem[f"runs/{run}"] / 1024, run
        else:
            pk, src = mem[f"runs/{prof}"] / 1024, prof
        rows[name] = dict(gpus=g, secs=s, rollouts=ro, mem=pk, mem_src=src)
    ref = rows["Diffu-GRPO"]
    gpus = ", ".join(f"{n} {rows[n]['gpus']}x" for n, _, _ in ORDER)
    out = [f"Table 3: Computational efficiency on GSM8K (GPUs as used: {gpus})", "",
           "| Method | Time (h) | Rel. Cost | Memory (GB) | Throughput (tok/s/GPU) | Inference Protocol |",
           "|---|:-:|:-:|:-:|:-:|:-:|"]
    for name, run, _ in ORDER:
        r = rows[name]
        rel = r["gpus"] * r["secs"] / (ref["gpus"] * ref["secs"])
        mtxt = f"{r['mem']:.1f}" + ("" if r["mem_src"] == run else " (profile)")
        out.append(f"| {name} | {r['secs'] / 3600:.1f} | {rel:.2f}x | {mtxt} | "
                   f"{r['rollouts'] * 256 / (r['secs'] * r['gpus']):.0f} | direct (greedy) |")
    out += ["", "Runs: " + ", ".join(f"{n} `runs/{run}`" for n, run, _ in ORDER) + ". Memory from the runs' own "
            "samples, or '(profile)': the method's profiling run with the identical per-GPU batch."]
    return out, rows


def main():
    out, _ = table()
    txt = "\n".join(out)
    print(txt)
    if "--md" in sys.argv:
        C.write(sys.argv[sys.argv.index("--md") + 1], txt)


if __name__ == "__main__":
    main()
