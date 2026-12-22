#!/usr/bin/env bash
# Usage: bash stop_after_next_ckpt.sh [run-name]   (default qwen3-1.7b-lb2-0.55bpw-20k)
RUN=${1:-qwen3-1.7b-lb2-0.55bpw-20k}
D=${LITTLEBIT_DIR:-$HOME/LittleBit}/outputs/$RUN
last=$(ls -d "$D"/checkpoint-* 2>/dev/null | sed 's/.*-//' | sort -n | tail -1); last=${last:-0}
echo "$(date +%T) last checkpoint: $last; waiting for a newer one"
while :; do
  n=$(ls -d "$D"/checkpoint-* 2>/dev/null | sed 's/.*-//' | sort -n | tail -1); n=${n:-0}
  [ "$n" -gt "$last" ] && [ -f "$D/checkpoint-$n/trainer_state.json" ] && break; sleep 30
done
CK=$D/checkpoint-$n
prev=-1; while :; do cur=$(du -sb "$CK" | cut -f1); [ "$cur" = "$prev" ] && break; prev=$cur; sleep 20; done
echo "$(date +%T) checkpoint-$n written ($(du -sh "$CK" | cut -f1)); stopping training"
for p in $(pgrep -f "deepspeed.launcher.launch.*$RUN"; pgrep -f "python -u main.py.*$RUN"); do kill -INT "$p"; done
sleep 20
for p in $(pgrep -f "python -u main.py.*$RUN"; pgrep -f "deepspeed.launcher.launch.*$RUN"); do kill -9 "$p"; done
echo "$(date +%T) stopped at step $n"
