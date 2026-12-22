# Shrinking Qwen3-1.7B on a home PC

A learning log, in steps, of compressing [Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base) as far as it will go on consumer hardware, and measuring what each step costs in quality.

**Hardware:** Windows 11 + WSL2 (Ubuntu), RTX 3080 10 GB (training and evals), RTX 3070 8 GB, 32 GB RAM.

| Step | What | Status |
|---|---|---|
| 1 | Baseline evals, 4-bit NF4, first LittleBit sub-1-bit run | Done (this README) |
| 2 | LittleBit 0.55 bpw with 10× the training data | Running |

## Step 1: baseline, 4-bit and a first try at 0.55 bits per weight

### Results

All zero-shot, evaluated at 2,048 tokens on the RTX 3080. Accuracy in %.

| Task | BF16 baseline | 4-bit NF4 | LittleBit 0.55 bpw (500 steps) | Random guessing |
|---|---|---|---|---|
| PIQA | 75.8 | 74.6 | 52.5 | 50 |
| HellaSwag | 49.4 | 48.0 | 25.9 | 25 |
| WinoGrande | 63.5 | 63.0 | 48.5 | 50 |
| ARC-Easy | 73.5 | 72.9 | 26.2 | 25 |
| ARC-Challenge | 41.6 | 40.2 | 21.0 | 25 |
| WikiText word perplexity (lm-eval) | 13.78 | 15.24 | | |
| WikiText2 / C4 token perplexity (LittleBit `eval.py`) | | | 3,141 / 1,965 | |

The two perplexity rows use different tools and definitions, so they can't be compared directly. The accuracy rows can.

**Takeaways**

- **4-bit NF4 is almost free.** One `BitsAndBytesConfig` and a few minutes of work cost about one point on each task.
- **0.55 bpw with a short training run is not.** 500 steps (about 4M tokens) of quantization-aware training produced a model at random-guess level on every task. Sub-1-bit methods recover quality through training, and this run had nowhere near enough.

### 1a. Baseline and 4-bit NF4 ([`baseline/`](baseline))

- Evals with [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness): [`run_evals.sh`](baseline/run_evals.sh).
- 4-bit quantization with bitsandbytes NF4: [`quantize_bnb4.py`](baseline/quantize_bnb4.py).
- Raw results: [`baseline/results/`](baseline/results).

### 1b. LittleBit at 0.55 bits per weight ([`littlebit/`](littlebit))

[LittleBit](https://github.com/SamsungLabs/LittleBit) (Samsung Labs) compresses weights below 1 bit each through low-rank factorization plus binarization, then recovers quality with quantization-aware training against the original model as a teacher. These scripts run it with the LittleBit-2 initialization (`--use_itq True`) on a single 10 GB GPU, with DeepSpeed offloading the optimizer and teacher to CPU RAM.

Settings: 2,000 samples of 2,048 tokens from the repo's C4/WikiText mix, 1 epoch = 500 steps, batch 1 × 4 gradient accumulation, learning rate 4e-5. About 70–110 s per step; it trained over two sessions using checkpoints.

Loss per step: [`lb2-0.55bpw-2k-loss.csv`](littlebit/results/lb2-0.55bpw-2k-loss.csv). Evals: [`lb2-0.55bpw-2k-eval.json`](littlebit/results/lb2-0.55bpw-2k-eval.json).

### What went wrong on the way (and the fixes)

1. **"CUDA error: out of memory" with a GPU that wasn't full.** DeepSpeed's CPU optimizer offload pins host memory by default, and WSL2 limits how much can be pinned. The failure is reported as a CUDA OOM. Fix: [`configs/zero_nopin.json`](littlebit/configs/zero_nopin.json), the repo's ZeRO config with `"pin_memory": false`.
2. **1.0 bpw was killed by Linux's OOM killer at step 1.** 1.0 bpw means about 1.36B trainable parameters. With Adam offloaded to CPU, that's roughly 22 GB of optimizer state, plus about 3.4 GB for the teacher, more than the 24 GB WSL had.
3. **Adding swap made it run, uselessly.** With WSL at 28 GB plus 24 GB swap ([`wsl/wslconfig.example`](wsl/wslconfig.example)), a step took 415 s and the GPU sat at 3% waiting on disk: 57 hours for 500 steps.
4. **0.55 bpw fits.** About 0.73B trainable parameters, about 25 GB of RAM, no swapping, GPU at 100%.
5. **Training only in the daytime.** HF Trainer resumes from the latest checkpoint (`--resume True` with a fixed run name). [`stop_after_next_ckpt.sh`](littlebit/stop_after_next_ckpt.sh) waits for the next checkpoint to finish writing, then stops training, so stopping loses nothing.
6. **An interrupted run still ran the evals** (on a model that didn't exist yet). The run scripts now check that the final model was saved first.

### Note on file size

The exported LittleBit model is 1.34 GB, about the same as the NF4 model (1.4 GB). The export keeps the trained factors in BF16 and the embeddings uncompressed. "0.55 bpw" is the effective bit budget of the compressed linear layers, not of this file. Packing it into a small deployable file is a later step.

## Step 2 (running): 10× the training data

[`littlebit_run_long.sh`](littlebit/littlebit_run_long.sh): 20,000 samples (about 41M tokens), 5,000 steps, same settings. That's about 4–6 days of GPU time, trained in evening and daytime sessions with checkpoints every 100 steps.

## Reproduce

1. Baseline: `cd baseline && uv sync && bash run_evals.sh` (Python 3.14, see `pyproject.toml`).
2. LittleBit: clone [SamsungLabs/LittleBit](https://github.com/SamsungLabs/LittleBit) and set it up per its README, then:
   ```bash
   cp littlebit/*.sh <LittleBit clone>/
   cp littlebit/configs/zero_nopin.json <LittleBit clone>/configs/
   cd <LittleBit clone> && LITTLEBIT_DIR=$PWD bash littlebit_run.sh        # Step 1 (2,000 samples)
   LITTLEBIT_DIR=$PWD bash littlebit_run_long.sh                           # Step 2 (N=20000 by default)
   ```
   The scripts slice the `c4_wiki/` training cache that LittleBit's `main.py` builds on its first run.

## Credits and licenses

- LittleBit is by Samsung Labs, under [CC BY-NC 4.0](https://github.com/SamsungLabs/LittleBit/blob/main/LICENSE). This repo doesn't include its code. `littlebit/configs/zero_nopin.json` is a modified copy of its DeepSpeed config and stays under CC BY-NC 4.0.
- Qwen3-1.7B-Base is by the Qwen team.
- Everything else here is MIT ([LICENSE](LICENSE)).
