#!/usr/bin/env bash
# Wait for the 2k eval to finish, start the 20k run, and stop it after the first checkpoint saved after 22:00.
cd "${LITTLEBIT_DIR:-$HOME/LittleBit}"
echo "$(date +%T) waiting for the 2k eval to finish"
while pgrep -f "python eval.py --model_id ./outputs/qwen3-1.7b-lb2-0.55bpw-2k" >/dev/null; do sleep 30; done
echo "$(date +%T) eval done"; tail -c 2500 outputs/qwen3-1.7b-lb2-0.55bpw-2k-eval.log | tr '\r' '\n' | grep -av 'it/s\]' | tail -25
( while [ "$(date +%H%M)" -lt 2200 ]; do sleep 60; done; bash stop_after_next_ckpt.sh qwen3-1.7b-lb2-0.55bpw-20k ) > outputs/stop_tonight.log 2>&1 &
bash littlebit_run_long.sh
