#!/usr/bin/env bash
# Compress Qwen3-1.7B-Base with LittleBit-2 (0.55 bpw), then evaluate it with the same tasks as the baseline.
set -eo pipefail
cd "${LITTLEBIT_DIR:-$HOME/LittleBit}"
source .venv/bin/activate

RUN=qwen3-1.7b-lb2-0.55bpw-2k
SUBSET=./c4_wiki_subset_2k
OUT=./outputs/$RUN
LOG=./outputs/$RUN.log
mkdir -p outputs

# 1. A 2,000-sample (~4M token) slice of the cached c4_wiki training set.
if [ ! -d "$SUBSET" ]; then
python - <<'PY'
import glob
from datasets import load_from_disk
ds = load_from_disk(glob.glob("c4_wiki/*")[0]).shuffle(seed=42).select(range(2000))
ds.save_to_disk("c4_wiki_subset_2k")
print(ds)
PY
fi

# 2. Quantization-aware training on the RTX 3080 (GPU 0), teacher and optimizer offloaded to CPU.
deepspeed --include localhost:0 main.py \
  --model_id Qwen/Qwen3-1.7B-Base \
  --dataset_dir "$SUBSET" \
  --save_dir ./outputs --f_name "$RUN" \
  --ds_config_path configs/zero_nopin.json \
  --num_train_epochs 1.0 \
  --per_device_train_batch_size 1 --gradient_accumulation_steps 4 \
  --lr 4e-05 --warmup_ratio 0.02 --l2l_loss_scale 10.0 \
  --quant_func SmoothSign --quant_mod LittleBitLinear \
  --residual True --use_itq True \
  --eff_bit 0.55 --kv_factor 1.0 --min_split_dim 8 \
  --save_steps 100 --save_total_limit 2 \
  --resume True --report tensorboard 2>&1 | tee -a "$LOG"

# 3. Same evals as the FP baseline (only once training has saved the final model).
if [ ! -f "$OUT/littlebit_config.json" ] && ! ls "$OUT"/*.safetensors >/dev/null 2>&1; then echo "Training did not finish: no final model in $OUT; skipping eval."; exit 1; fi
CUDA_VISIBLE_DEVICES=0 python eval.py \
  --model_id "$OUT" --seqlen 2048 \
  --ppl_task wikitext2,c4 \
  --zeroshot_task piqa,hellaswag,winogrande,arc_easy,arc_challenge 2>&1 | tee "$OUT-eval.log"
