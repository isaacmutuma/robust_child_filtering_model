#!/usr/bin/env bash
# Full submission run on the course GPU server, unattended (one command, then log out of JupyterHub if you like).
#
#   bash scripts/server_submission_run.sh <GPU_ID> [--run-f]
#   e.g. bash scripts/server_submission_run.sh 4
#
# What it does (log: ~/submission_run.log; status: bash scripts/server_submission_status.sh):
#   1. builds notebooks/submission/DLP_term_project.ipynb from scripts/build_submission_notebook.py
#   2. patches GPU_ID, RUN["recheck"] = True (and RUN["F"] = True if --run-f is passed), keeping RUN["demo"] = True
#      (Section 10 UTKFace fixed random draw, docs/DEMO_FACES.md; ICCWD was dropped on 2026-11-26)
#   3. executes the notebook into ~/submission/202555404_IsaacMutuma.ipynb (OUTSIDE the repo: contains demo faces; never commit)
set -euo pipefail
GPU_ID="${1:?usage: server_submission_run.sh <GPU_ID> [--run-f]}"
RUN_F="${2:-}"
if [[ -n "$RUN_F" && "$RUN_F" != "--run-f" ]]; then
  echo "usage: server_submission_run.sh <GPU_ID> [--run-f]" >&2
  exit 2
fi
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY="$HOME/miniconda3/envs/crf/bin/python"
OUT="$HOME/submission"
LOG="$HOME/submission_run.log"

if [[ "${INNER:-0}" != "1" ]]; then          # relaunch detached so the run survives a closed terminal
  INNER=1 setsid nohup bash "$0" "$GPU_ID" "$RUN_F" > "$LOG" 2>&1 < /dev/null &
  echo "started (PID $!); follow with: tail -f $LOG"
  exit 0
fi

echo "== $(date) start; repo $(git -C "$REPO" rev-parse --short HEAD), dirty: $(git -C "$REPO" status --porcelain -- . ':!results' ':!figures' | wc -l) files"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader -i "$GPU_ID"
"$PY" -m pip -q install nbconvert nbformat >/dev/null
mkdir -p "$OUT"

# ---- 1. build and configure notebook -----------------------------------------------------------------
"$PY" "$REPO/scripts/build_submission_notebook.py" >/dev/null
"$PY" - "$REPO" "$OUT" "$GPU_ID" "$RUN_F" <<'EOF'
import json, sys
repo, out, gpu, run_f = sys.argv[1:]
with open(f"{repo}/notebooks/submission/DLP_term_project.ipynb") as f:
    nb = json.load(f)
want_f = run_f == "--run-f"
n = {"gpu": 0, "recheck": 0, "f": 0}
for c in nb["cells"]:
    if c["cell_type"] != "code":
        continue
    s = "".join(c["source"])
    if "GPU_ID = None" in s:
        s = s.replace("GPU_ID = None", f"GPU_ID = {gpu!r}", 1); n["gpu"] += 1
    if '"recheck": False' in s:
        s = s.replace('"recheck": False', '"recheck": True', 1); n["recheck"] += 1
    if want_f and '"F": False' in s:
        s = s.replace('"F": False', '"F": True', 1); n["f"] += 1
    c["source"] = s.splitlines(keepends=True)
assert n == {"gpu": 1, "recheck": 1, "f": int(want_f)}, n
dst = f"{out}/202555404_IsaacMutuma.ipynb"
with open(dst, "w") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("settings:", {"GPU_ID": gpu, "recheck": True, "F": want_f, "demo": True})
EOF

# ---- 2. execute notebook -----------------------------------------------------------------------------
export CRF_COMMIT="$(git -C "$REPO" rev-parse HEAD)"            # recorded in notebook_F_results.json
export CRF_DIRTY="$(git -C "$REPO" status --porcelain -- . ':!results' ':!figures' | wc -l | tr -d ' ')"
echo "== $(date) notebook start"
NB_EXIT=0
(cd "$OUT" && "$PY" -m jupyter nbconvert --to notebook --execute --inplace --allow-errors \
  --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=crf "$OUT/202555404_IsaacMutuma.ipynb") || NB_EXIT=$?
echo "== $(date) notebook done (exit $NB_EXIT)"

"$PY" - "$OUT/202555404_IsaacMutuma.ipynb" <<'EOF'
import json, sys
with open(sys.argv[1]) as f:
    nb = json.load(f)
errs = [(i, o.get("ename"), o.get("evalue", "")[:200]) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"
        for o in c.get("outputs", []) if o.get("output_type") == "error"]
print("cells with errors:", errs if errs else "none")
if errs:
    sys.exit(1)
EOF
echo "== $(date) all done. Download ~/submission/202555404_IsaacMutuma.ipynb (and ~/submission/work/notebook_F_results.json if --run-f), then delete ~/submission from the server."
exit "$NB_EXIT"
