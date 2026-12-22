#!/usr/bin/env bash
# Baseline (BF16) and 4-bit NF4 evals with lm-evaluation-harness, zero-shot, on one GPU.
set -e
TASKS="wikitext arc_easy arc_challenge hellaswag piqa winogrande"
# 1. Full-precision baseline
CUDA_VISIBLE_DEVICES=0 uv run lm-eval run --model hf \
  --model_args pretrained=Qwen/Qwen3-1.7B-Base dtype=bfloat16 max_length=2048 \
  --tasks $TASKS --batch_size 8 --output_path results/base --log_samples
# 2. Quantize to 4-bit NF4 with bitsandbytes, then evaluate the saved model
CUDA_VISIBLE_DEVICES=0 uv run python quantize_bnb4.py
CUDA_VISIBLE_DEVICES=0 uv run lm-eval run --model hf \
  --model_args pretrained=models/qwen3-1.7b-bnb4-nf4 dtype=bfloat16 max_length=2048 \
  --tasks $TASKS --batch_size 8 --output_path results/bnb4 --log_samples
