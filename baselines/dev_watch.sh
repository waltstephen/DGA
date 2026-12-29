#!/bin/bash
# Dev-selection watcher for a baseline run: evaluates every new OUTDIR/checkpoint-N on the shared dev split with DGA's
# dev evaluator (scripts/eval_dev.py: greedy, len 256, world-size invariant) on the SAME GPUs as the running trainer.
# usage: dev_watch.sh OUTDIR TASK GPUS PORT        (PORT = torchrun master port, must differ from the trainer's)
# Writes: OUTDIR/dev.jsonl       (eval_dev.py records, append mode: ckpt, task, split, len, acc, n, scores)
#         OUTDIR/dev_curve.jsonl (same + method, step, rollouts = step * rollouts_per_step from launch_info.json)
# Exits when the trainer is gone (no process with `--output_dir OUTDIR`, or OUTDIR/train_exit_code written by
# run_bl.sh) and every checkpoint present has been evaluated; normally that includes checkpoint-<max_steps>.
# Restartable: checkpoints already in dev.jsonl are skipped.
# Env: DGA_VENV (optional) = python env of the DGA code (requirements.txt), activated here; POLL (s between scans,
#      default 60); DEV_AFTER_TRAIN=1: evaluate only once the trainer is gone (GPUs whose memory cannot hold trainer +
#      evaluator; same records, just later).
OUTDIR=$1 TASK=$2 GPUS=$3 PORT=$4
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
POLL=${POLL:-60}
if [ -n "${DGA_VENV:-}" ]; then source "$DGA_VENV/bin/activate"; fi
export TOKENIZERS_PARALLELISM=false
set -uo pipefail
NG=$(awk -F, '{print NF}' <<<"$GPUS")
mkdir -p "$OUTDIR"
OUTDIR=$(cd "$OUTDIR" && pwd)
REL=${OUTDIR#"$ROOT"/}   # checkpoint paths are recorded relative to the repository root
cd "$ROOT"
log() { echo "[dev_watch $(date -u +%FT%TZ)] $*"; }

trainer_alive() { pgrep -f -- "--output_dir $OUTDIR( |\$)" >/dev/null; }

until [[ -f "$OUTDIR/launch_info.json" || -f "$OUTDIR/train_exit_code" ]]; do sleep 10; done
if [[ ! -f "$OUTDIR/launch_info.json" ]]; then log "trainer exited before writing launch_info.json"; exit 1; fi
read -r METHOD MAX_STEPS RPS < <(python -c "import json; d=json.load(open('$OUTDIR/launch_info.json')); \
print(d['method'], d['max_steps'], d['rollouts_per_step'])")
log "watching $OUTDIR (method $METHOD, task $TASK, max_steps $MAX_STEPS, rollouts/step $RPS) on GPUs $GPUS"

evaluated() {  # $1 ckpt path -> 0 if a len-256 record for it is already in dev.jsonl
  [[ -f "$OUTDIR/dev.jsonl" ]] && python -c "
import json, sys
recs = [json.loads(l) for l in open('$OUTDIR/dev.jsonl') if l.strip()]
sys.exit(0 if any(r['ckpt'] == '$1' and r['len'] == 256 for r in recs) else 1)"
}

declare -A FAILS=()
eval_new() {  # evaluate complete, not yet evaluated checkpoints in step order
  local ck n
  for n in $(ls "$OUTDIR" 2>/dev/null | sed -n 's/^checkpoint-\([0-9][0-9]*\)$/\1/p' | sort -n); do
    ck=$REL/checkpoint-$n
    [[ -f "$ck/trainer_state.json" && -f "$ck/adapter_model.safetensors" ]] || continue  # save still in progress
    evaluated "$ck" && continue
    (( ${FAILS[$ck]:-0} >= 3 )) && continue
    log "eval $ck (step $n)"
    if CUDA_VISIBLE_DEVICES=$GPUS torchrun --nproc_per_node "$NG" --master_port "$PORT" scripts/eval_dev.py \
        --task "$TASK" --lens 256 --ckpts "$ck" --out "$OUTDIR/dev.jsonl"; then
      python -c "
import json
recs = [json.loads(l) for l in open('$OUTDIR/dev.jsonl') if l.strip()]
with open('$OUTDIR/dev_curve.jsonl', 'a') as f:
    for r in recs:
        if r['ckpt'] == '$ck' and r['len'] == 256:
            r.update(method='$METHOD', step=$n, rollouts=round($n * $RPS))
            f.write(json.dumps(r) + '\n')
            print('[dev_watch] ' + json.dumps({k: v for k, v in r.items() if k != 'scores'}), flush=True)
            break"
    else
      FAILS[$ck]=$(( ${FAILS[$ck]:-0} + 1 ))
      log "eval of $ck failed (attempt ${FAILS[$ck]}/3)"
    fi
  done
}

seen=0
while true; do
  alive=0
  if [[ ! -f "$OUTDIR/train_exit_code" ]] && trainer_alive; then alive=1; seen=1; fi
  (( alive )) && [[ "${DEV_AFTER_TRAIN:-0}" == 1 ]] || eval_new
  if (( !alive )) && { (( seen )) || [[ -f "$OUTDIR/train_exit_code" || -d "$OUTDIR/checkpoint-$MAX_STEPS" ]]; }; then
    eval_new  # anything saved while the last eval ran
    if evaluated "$REL/checkpoint-$MAX_STEPS"; then log "done: final checkpoint-$MAX_STEPS evaluated"; exit 0; fi
    log "trainer gone; final checkpoint-$MAX_STEPS missing or its eval failed; all other checkpoints evaluated"; exit 1
  fi
  sleep "$POLL"
done
