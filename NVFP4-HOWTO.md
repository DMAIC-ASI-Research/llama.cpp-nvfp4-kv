# NVFP4 KV cache for llama.cpp: how to run it

This fork adds an **NVFP4 KV cache** to llama.cpp, with native FlashAttention kernels for consumer Blackwell GPUs
(RTX 50-series, `sm_120a`). The KV cache takes about a quarter of the memory of f16, so a 27B model fits a long
context on a 16 GB card.

It was built and tested with **Qwen3.8-27B-DMAIC_ASI-S16**
([Hugging Face](https://huggingface.co/DMAIC-ASI/Qwen3.8-27B-DMAIC_ASI-S16-GGUF)) on an RTX 5070 Ti 16 GB. On that
card it serves about **120k tokens of context** with multi-token-prediction speculative decoding.

**You need two things, from two places:**

| What | Where |
|---|---|
| The model (one 13.2 GB GGUF file) | Hugging Face: https://huggingface.co/DMAIC-ASI/Qwen3.8-27B-DMAIC_ASI-S16-GGUF |
| This llama.cpp build (NVFP4 KV cache) | GitHub: https://github.com/DMAIC-ASI-Research/llama.cpp-nvfp4-kv |

If you want an AI assistant to set this up for you, point it at [SETUP-AGENT.md](SETUP-AGENT.md).

## What you need

| | |
|---|---|
| GPU | NVIDIA RTX 50-series (Blackwell, compute capability 12.0). Tested: RTX 5070 Ti 16 GB |
| Driver | 570 or newer |
| CUDA toolkit | 12.8 or newer (tested 12.9) |
| Build tools | git, CMake 3.21+, a C++17 compiler |
| OS | Linux (tested Ubuntu 24.04) |
| Disk | about 14 GB for the model, about 2 GB for the build |

Other GPUs: the NVFP4 FlashAttention path is compiled for `sm_120a` only. On other cards this fork has not been
tested; use upstream llama.cpp and an ordinary KV cache type instead.

## 1. Build

```bash
git clone https://github.com/DMAIC-ASI-Research/llama.cpp-nvfp4-kv
cd llama.cpp-nvfp4-kv
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120a -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=$(command -v nvcc)
cmake --build build --config Release -j 4 --target llama-server llama-cli
```

`-DCMAKE_CUDA_COMPILER` makes sure CMake uses your CUDA 12.8+ `nvcc`, not an older one from the distro (check with
`command -v nvcc && nvcc --version`).

`-j 4` runs four compile jobs at once. Each CUDA job can take 4-5 GB of RAM, so keep jobs at or below your RAM in GB
divided by 5 (`-j 2` on 16 GB). Never use `-j` without a number: it starts unlimited jobs and can run the machine
out of memory.

The CUDA build takes a while (tens of minutes on a 10-thread CPU). When it ends, `build/bin/llama-server` exists.

## 2. Download the model

```bash
pip install -U huggingface_hub
hf download DMAIC-ASI/Qwen3.8-27B-DMAIC_ASI-S16-GGUF Qwen3.8-27B-DMAIC_ASI-S16-Q3_K_XL.gguf --local-dir models
```

## 3. Run

```bash
DMAIC_PREFILL_K=0 build/bin/llama-server -m models/Qwen3.8-27B-DMAIC_ASI-S16-Q3_K_XL.gguf \
  -ngl 99 -c 120064 --fit off -fa on -ctk nvfp4 -ctv nvfp4 -b 2048 -ub 256 -np 1 -kvu \
  --spec-type draft-mtp,ngram-simple -ctkd nvfp4 -ctvd nvfp4 --spec-draft-n-ubatch 64 \
  --host 127.0.0.1 --port 8080
```

Then open http://127.0.0.1:8080, or use the OpenAI-compatible API at `http://127.0.0.1:8080/v1`.

What the flags do:
- `DMAIC_PREFILL_K=0`: turns on the prefill split chooser (new 2026-12-02). On long contexts a prefill chunk has too
  few query tiles to fill the GPU; the chooser splits each tile's KV range across several thread blocks and merges
  the partial results, so every SM stays busy. Prefill at 98k context: 1,482 tok/s with it, 1,308 without (+13 %,
  RTX 5070 Ti). Unset, the kernel runs unsplit, as in the first release.
- `-ctk nvfp4 -ctv nvfp4`: the NVFP4 KV cache (the point of this fork). `-fa on` is required for it.
- `-c 120064`: the context that fits a 16 GB card with nothing else on it. If loading fails with an out-of-memory
  error (a desktop on the same GPU takes some memory), lower it in steps of 8192.
- `--spec-type draft-mtp,ngram-simple`: speculative decoding with the model's own multi-token-prediction head, plus
  n-gram lookup. `-ctkd/-ctvd nvfp4` keep the draft's cache in NVFP4 too. Remove these four flags to run without it.
- `--fit off`: use the settings as given (llama.cpp's auto-fit would otherwise warn and give up, since `-ngl` is set).
- `-ub 256`, `--spec-draft-n-ubatch 64`: the batch sizes that fit with the full context.

## Performance (measured 2026-12-02)

Measured with `llama-bench` (prefill = one 512-token chunk at the given depth, decode = 32 tokens; served settings:
`-fa on -ub 256 -b 2048`, `DMAIC_PREFILL_K=0`, no speculative decoding), on a Qwen3.8-27B quant of the same
architecture and size as the S16 model (13.2 GB, 3.9 bits per weight). Tokens per second.

**RTX 5090 32 GB** (the full 262,144-token window fits):

| Depth | Prefill, NVFP4 KV | Prefill, f16 KV | Decode, NVFP4 KV | Decode, f16 KV |
|---|---|---|---|---|
| 0 | 3,922 | 3,899 | 90.4 | 91.6 |
| 32k | 3,326 | | 86.3 | |
| 64k | 2,907 | | 83.2 | |
| 128k | 2,271 | 1,156 | 77.3 | 61.2 |
| 192k | 1,802 | | 71.3 | |
| 256k | **1,631** | 683 | **66.6** | 46.0 |

Filling a whole prompt in one go (llama-server, NVFP4 KV): 32k tokens in 9 s (3,750 tok/s), 128k in 45 s, 256k in
112 s (2,440 tok/s); with an f16 KV cache 256k takes 218 s.

**RTX 5070 Ti 16 GB:**

| Depth | Prefill, NVFP4 KV | Prefill, f16 KV | Decode, NVFP4 KV | Decode, f16 KV |
|---|---|---|---|---|
| 0 | 2,336 | 2,358 | 55.7 | 56.4 |
| 32k | 1,931 | 1,370 | 53.5 | 49.6 |
| 64k | 1,674 | does not fit | 51.5 | does not fit |
| 98k | 1,475 | does not fit | 49.6 | does not fit |

The NVFP4 cache takes 4.5/16 of the f16 cache's memory (18 KiB per token instead of 64 KiB for this model): 4.5 GiB
at 256k instead of 16 GiB.

**Accuracy against an f16 KV cache** (same weights, so only the cache differs; Python standard-library source as
text, every position from 1k to 256k scored): mean KL divergence 0.0049 and 0.0056 on two texts, the same top token
98.4 % and 98.1 % of the time; no 16k stretch of either text falls below 97.7 %. Depth barely matters: the error in
the last 16k (240k-256k) is 0.62x and 1.77x the error at 16k-32k on the two texts. An f16 cache against itself gives exactly 0. The same check at 32k on the 5070 Ti matches
the 5090 to rounding.

**Long-context retrieval** (many needles and decoys in one haystack, 32k to 256k, 300 paired questions): NVFP4 and
f16 caches answer the same in 293 of 300; the difference is not significant (exact sign test, p >= 0.375 in every
task family). Plain key lookup: 236 of 240 correct at depths up to 256k.

## Quality

The NVFP4 KV writer searches the per-16 scale (it keeps the best of the UE4M3 codes around amax/6, amax/5 and
amax/4), so it is never worse than plain rounding; on real KV data the attention-output error drops about 15 %.

## Credits

Built on [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT). The NVFP4 KV cache and its kernels are by
DMAIC ASI Research.
