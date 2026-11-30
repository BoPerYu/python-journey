#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
epoch="${1:-1}"
case "$epoch" in 1|2|3) ;; *) echo 'Usage: bash train_background.sh 1|2|3'; exit 2;; esac
command -v tmux >/dev/null || { echo 'Install tmux first: apt-get update && apt-get install -y tmux'; exit 2; }
session=macbert_large
if tmux has-session -t "$session" 2>/dev/null; then
  echo 'Existing tmux session; inspect it instead of starting another process: tmux attach -t macbert_large'
  exit 2
fi
# Fixed relative command avoids injecting arbitrary paths or shell arguments into tmux.
tmux new-session -d -s "$session" -c "$PWD" "bash -c 'export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1; python -u runner.py train --until-epoch $epoch; result=\$?; echo TRAIN_PROCESS_EXIT=\$result; exec bash'"
echo "BACKGROUND_STARTED until_epoch=$epoch"
echo 'View: tmux attach -t macbert_large; detach: Ctrl+b then d'
echo 'After completion, close the idle session with exit before starting the next epoch.'
