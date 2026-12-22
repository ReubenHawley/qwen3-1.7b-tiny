#!/usr/bin/env bash
# Stop the LittleBit run once checkpoint-100 is fully written.
CK=${LITTLEBIT_DIR:-$HOME/LittleBit}/outputs/qwen3-1.7b-lb2-0.55bpw-2k/checkpoint-100
echo "$(date +%T) waiting for $CK"
until [ -f "$CK/trainer_state.json" ]; do sleep 30; done
# wait until the folder stops growing
prev=-1; while :; do cur=$(du -sb "$CK" | cut -f1); [ "$cur" = "$prev" ] && break; prev=$cur; sleep 20; done
echo "$(date +%T) checkpoint written ($(du -sh "$CK" | cut -f1)); stopping training"
for p in $(pgrep -f "deepspeed.launcher.launch.*0.55bpw" ; pgrep -f "python -u main.py.*0.55bpw"); do kill -INT "$p"; done
sleep 20
for p in $(pgrep -f "python -u main.py.*0.55bpw"; pgrep -f "deepspeed.launcher.launch.*0.55bpw"); do kill -9 "$p"; done
echo "$(date +%T) stopped"; ls "$CK"
