"""Table 3 support: every 30 s record the GPU memory of every process of this repository's runs (nvidia-smi) with the
process's run, so the peak memory per run can be read off for the efficiency table (paper/table3_efficiency.py).
Output (append): one JSON line per sample {"t", "gpu", "mib", "run"} where run = the --out / --output_dir /
--checkpoint_path / --ckpts argument found in the process's command line (relative to the repository root).
usage: python scripts/gpumem_sampler.py [--out results/table3/gpumem.jsonl] [--every 30]   (runs until killed)"""
import argparse
import json
import os
import re
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = argparse.ArgumentParser()
p.add_argument("--out", default=os.path.join(ROOT, "results", "table3", "gpumem.jsonl"))
p.add_argument("--every", type=float, default=30.0)
a = p.parse_args()
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
uuid2idx = {}
for line in subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True,
                           text=True).stdout.splitlines():
    i, u = [s.strip() for s in line.split(",")]
    uuid2idx[u] = int(i)
while True:
    t = time.time()
    rows = []
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout
    for line in q.splitlines():
        try:
            u, pid, mib = [s.strip() for s in line.split(",")]
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="ignore")
            cwd = os.readlink(f"/proc/{pid}/cwd")
        except (ValueError, OSError):
            continue
        m = re.search(r"--(?:out|output_dir|checkpoint_path|ckpts?) (\S+)", cmd)
        if not m:
            continue
        run = os.path.normpath(os.path.join(cwd, m.group(1)))
        if not run.startswith(ROOT + os.sep):
            continue
        rows.append({"t": round(t), "gpu": uuid2idx.get(u), "mib": int(mib), "run": os.path.relpath(run, ROOT)})
    if rows:
        with open(a.out, "a") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))
    time.sleep(max(1.0, a.every - (time.time() - t)))
