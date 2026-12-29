#!/bin/bash
# One baseline run = launcher (foreground) + dev-selection watcher (background, same GPUs); waits for both.
# usage: run_bl.sh METHOD TASK GPUS PORT ROLLOUTS OUTDIR      METHOD in d1|wd1|dtreerpo
# Trainer uses PORT, the watcher's torchrun uses PORT+1000.
# Logs: logs/<run>.log (trainer) and logs/<run>.dev.log (watcher), <run> = basename of OUTDIR;
#       OUTDIR/train.log, OUTDIR/dev.jsonl, OUTDIR/dev_curve.jsonl (dev acc vs step and rollouts).
set -uo pipefail
METHOD=$1 TASK=$2 GPUS=$3 PORT=$4 ROLLOUTS=$5 OUTDIR=$6
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
S=$ROOT/baselines
case "$METHOD" in d1|wd1|dtreerpo) ;; *) echo "bad METHOD '$METHOD'" >&2; exit 2 ;; esac
mkdir -p "$OUTDIR" "$ROOT/logs"
OUTDIR=$(cd "$OUTDIR" && pwd)
RUN=$(basename "$OUTDIR")
LOG=$ROOT/logs/$RUN.log
DEVLOG=$ROOT/logs/$RUN.dev.log
rm -f "$OUTDIR/train_exit_code"

bash "$S/dev_watch.sh" "$OUTDIR" "$TASK" "$GPUS" $(( PORT + 1000 )) >> "$DEVLOG" 2>&1 &
WPID=$!
echo "[run_bl $(date -u +%FT%TZ)] $METHOD $TASK gpus=$GPUS port=$PORT rollouts=$ROLLOUTS out=$OUTDIR watcher pid=$WPID" | tee -a "$LOG"
bash "$S/launch_$METHOD.sh" "$TASK" "$GPUS" "$PORT" "$ROLLOUTS" "$OUTDIR" >> "$LOG" 2>&1
RC=$?
echo "$RC" > "$OUTDIR/train_exit_code"
echo "[run_bl $(date -u +%FT%TZ)] trainer exit $RC; waiting for dev watcher" | tee -a "$LOG"
wait "$WPID"
WRC=$?
echo "[run_bl $(date -u +%FT%TZ)] dev watcher exit $WRC" | tee -a "$LOG"
exit $(( RC != 0 ? RC : WRC ))
