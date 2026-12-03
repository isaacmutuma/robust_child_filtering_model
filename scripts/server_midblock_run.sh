#!/usr/bin/env bash
# Run Follow-up 6 (Middle-Block LoRA blocks 13-19 + Age-18 boundary loss) unattended on the GPU server.
#
#   bash scripts/server_midblock_run.sh <GPU_ID> [--resume] [--folds 0]
#   e.g. bash scripts/server_midblock_run.sh 4
#        bash scripts/server_midblock_run.sh 4 --folds 0     # time fold 0 first
#        bash scripts/server_midblock_run.sh 4 --resume      # resume after interruption
#
# Log: ~/midblock_run.log | Scratch (tokens_b13.f16 + fold ckpts, ~15 GB): ~/midblock_work (delete after run)
# Output (aggregate only): results/followups/midblock_lora.json
set -euo pipefail
GPU_ID="${1:?usage: server_midblock_run.sh <GPU_ID> [extra followup_midblock_lora.py args...]}"
shift
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY="$HOME/miniconda3/envs/crf/bin/python"
WORK="$HOME/midblock_work"
LOG="$HOME/midblock_run.log"

if [[ "${INNER:-0}" != "1" ]]; then
  INNER=1 setsid nohup bash "$0" "$GPU_ID" "$@" > "$LOG" 2>&1 < /dev/null &
  echo "started (PID $!); follow with: tail -f $LOG"
  exit 0
fi

export CUDA_VISIBLE_DEVICES="$GPU_ID"
echo "== $(date) start; GPU=$GPU_ID; repo $(git -C "$REPO" rev-parse --short HEAD), dirty: $(git -C "$REPO" status --porcelain -- . ':!results' ':!figures' | wc -l) files"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader -i "$GPU_ID"
mkdir -p "$WORK"

cd "$REPO"
"$PY" -u scripts/followup_midblock_lora.py --work "$WORK" "$@"
echo "== $(date) all done. Download results/followups/midblock_lora.json, then delete $WORK from the server."
