#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [[ "${1:-}" == '--worker' ]]; then
  mkdir -p logs
  log="logs/test_$(date +%Y%m%d_%H%M%S)_$$.log"
  echo "PROCESS_LOG: $PWD/$log"
  set +e
  "$MACBERT_TEST_PYTHON" -u evaluate_test.py run 2>&1 | tee "$log"
  result=${PIPESTATUS[0]}
  echo "TEST_PROCESS_EXIT=$result" | tee -a "$log"
  exec bash
fi
command -v tmux >/dev/null || { echo 'tmux missing: apt-get update && apt-get install -y tmux'; exit 2; }
if tmux has-session -t macbert_test 2>/dev/null; then
  echo 'Existing test session: tmux attach -t macbert_test'
  exit 2
fi
test_python="$(command -v python)"
tmux new-session -d -s macbert_test -c "$PWD" -e "MACBERT_TEST_PYTHON=$test_python" 'bash test_background.sh --worker'
echo 'TEST_BACKGROUND_STARTED; view: tmux attach -t macbert_test'
echo 'Detach with Ctrl+b then d; do not shut down the instance while evaluating.'
