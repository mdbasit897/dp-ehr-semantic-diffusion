#!/usr/bin/env bash
# Run the experiment matrix inside a tmux session, so it survives logout.
#
#   bash scripts/tmux_launch.sh                 # rows 1-8 (the paper)
#   bash scripts/tmux_launch.sh --rows 9        # optional eps = 3 runs, own window
#
# Session "dp-ehr-semantic-diffusion", windows:
#   tabddpm    rows 4-8  (TabDDPM, one-hot and semantic, with and without DP)
#   baselines  rows 1-3  (CTGAN, TVAE, DP-GAN)
#   rowsN      any extra --rows request
#   monitor    progress table, refreshed every 60 s
#
# Attach:  tmux attach -t dp-ehr-semantic-diffusion      Detach: Ctrl-b d
# Stop everything:  tmux kill-session -t dp-ehr-semantic-diffusion
# Finished runs are skipped, so re-running this script resumes after a failure.
set -euo pipefail

SESSION=dp-ehr-diffusion
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PILOT_PYTHON:-python}"
LOGS="$REPO/results/logs"
mkdir -p "$LOGS"

launch() {  # window-name  log-name  run_matrix args...
  local win="$1" log="$2"; shift 2
  if tmux list-windows -t "$SESSION" -F '#W' 2>/dev/null | grep -qx "$win"; then
    echo "window $win already exists in session $SESSION - not starting it twice"; return
  fi
  local cmd="cd '$REPO' && '$PY' scripts/run_matrix.py $* 2>&1 | tee -a '$LOGS/$log'; echo; echo '[window finished - press Enter to close]'; read"
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    tmux new-window -d -t "$SESSION" -n "$win" "bash -c \"$cmd\""
  else
    tmux new-session -d -s "$SESSION" -n "$win" "bash -c \"$cmd\""
  fi
  echo "started window $SESSION:$win  ($*)"
}

if [ "$#" -gt 0 ]; then
  name="rows$(echo "$*" | tr -cd '0-9')"
  launch "$name" "_matrix_${name}.out" "$@"
else
  launch tabddpm   _matrix_tabddpm.out   --rows 4 5 6 7 8 --cpu-budget 184
  launch baselines _matrix_baselines.out --rows 1 2 3     --cpu-budget 48
fi

if ! tmux list-windows -t "$SESSION" -F '#W' | grep -qx monitor; then
  tmux new-window -d -t "$SESSION" -n monitor \
    "bash -c \"cd '$REPO' && watch -n 60 '$PY' scripts/progress.py\""
fi
tmux list-windows -t "$SESSION" -F '  #I #W'
echo "attach with: tmux attach -t $SESSION"
