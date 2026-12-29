# Shared launcher plumbing for baselines/launch_{d1,wd1,dtreerpo}.sh (sourced, not executed).
# Expects: TASK GPUS PORT ROLLOUTS OUTDIR METHOD set by the caller.
# Environment: DGA_BASELINE_VENV (optional) = python env with requirements-baselines.txt, activated here;
#              DGA_ARTIFACTS (default <repo>/artifacts, the Hugging Face dataset YijiaFan/DGA-artifacts): the baseline
#              code is read from $DGA_ARTIFACTS/baselines/; DGA_DATA (default $DGA_ARTIFACTS/data) = the shared train
#              splits (baselines/export_train_splits.py).
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ARTIFACTS=${DGA_ARTIFACTS:-$ROOT/artifacts}
TP=$ARTIFACTS/baselines
[[ -d "$TP" ]] || { echo "missing $TP: download YijiaFan/DGA-artifacts to artifacts/ (README, Installation)" >&2; exit 2; }
if [ -n "${DGA_BASELINE_VENV:-}" ]; then source "$DGA_BASELINE_VENV/bin/activate"; fi
export DGA_DATA=${DGA_DATA:-$ARTIFACTS/data}
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled WANDB_DISABLED=true WANDB_ERROR_REPORTING=false  # protocol: no wandb

case "$TASK" in gsm8k|math|countdown|sudoku|code) ;; *) echo "bad TASK '$TASK'" >&2; exit 2 ;; esac
# code: d1 (official KodCode path) and wd1 (port of d1's code data + reward); d-TreeRPO has no code task
[[ "$TASK" == code && "$METHOD" == dtreerpo ]] && { echo "d-TreeRPO has no code task" >&2; exit 2; }
[[ "$ROLLOUTS" =~ ^[0-9]+$ && "$ROLLOUTS" -gt 0 ]] || { echo "ROLLOUTS must be a positive integer" >&2; exit 2; }
[[ -f "$DGA_DATA/${TASK}_train.jsonl" ]] || { echo "missing $DGA_DATA/${TASK}_train.jsonl (run baselines/export_train_splits.py)" >&2; exit 2; }

NPROC=$(awk -F, '{print NF}' <<<"$GPUS")
SAVE_ROLLOUTS=${SAVE_ROLLOUTS:-3000}   # checkpoint roughly every this many generated rollouts
EXTRA_ARGS=${EXTRA_ARGS:-}             # appended verbatim to the training CLI (e.g. "--resume_from_checkpoint ...")
# 1 (default): LLaDA base in bf16, no bitsandbytes quantization (same LoRA); 0: official 4-bit NF4 base.
export BF16_BASE=${BF16_BASE:-1}
[[ "$BF16_BASE" == 0 || "$BF16_BASE" == 1 ]] || { echo "BF16_BASE must be 0 or 1" >&2; exit 2; }
MODEL_PATH=$(python -c "
from huggingface_hub import snapshot_download as s
try:
    print(s('GSAI-ML/LLaDA-8B-Instruct', local_files_only=True))
except Exception:
    print(s('GSAI-ML/LLaDA-8B-Instruct'))")
mkdir -p "$OUTDIR"
OUTDIR=$(cd "$OUTDIR" && pwd)

# grad_accum = official_global_batch / (per_device_batch * NPROC); must divide exactly
grad_accum() {  # $1 official global batch (sequences per optimizer step), $2 per-device batch
  local denom=$(( $2 * NPROC ))
  if (( $1 % denom != 0 )); then
    echo "official global batch $1 not divisible by per_device($2) x nproc($NPROC)" >&2; exit 2
  fi
  echo $(( $1 / denom ))
}

ceil_div() { echo $(( ($1 + $2 - 1) / $2 )); }

# round($1/$2) but at least 1
round_div_min1() { local r=$(( ($1 + $2 / 2) / $2 )); (( r < 1 )) && r=1; echo $r; }

write_launch_info() {  # $1 = json body (without braces)
  cat > "$OUTDIR/launch_info.json" <<EOF
{"method": "$METHOD", "task": "$TASK", "gpus": "$GPUS", "nproc": $NPROC, "port": $PORT,
 "rollouts_requested": $ROLLOUTS, "bf16_base": $BF16_BASE,
 $1}
EOF
  echo "[launch] $(tr -d '\n' < "$OUTDIR/launch_info.json")"
}

run_accelerate() {  # $1 accelerate config, $2 script, rest: script args
  local cfg=$1 script=$2; shift 2
  cd "$OUTDIR"  # d-TreeRPO writes tree dumps to ./logs/llada/<run_name>/
  set -x
  CUDA_VISIBLE_DEVICES=$GPUS accelerate launch --config_file "$cfg" --num_processes "$NPROC" \
    --main_process_port "$PORT" "$script" "$@" $EXTRA_ARGS 2>&1 | tee -a "$OUTDIR/train.log"
  { set +x; } 2>/dev/null
}
