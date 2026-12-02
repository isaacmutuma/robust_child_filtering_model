#!/usr/bin/env bash
# Progress of scripts/server_submission_run.sh (aggregate only: counts and log lines, never images).
echo "run:   $(pgrep -f 'nbconvert.*202555404_IsaacMutuma' >/dev/null && echo running || echo 'not running')"
grep '^==\|^!!\|settings:\|cells with errors' ~/submission_run.log 2>/dev/null | tail -12
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null
