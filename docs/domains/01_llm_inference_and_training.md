# 01 · LLM Inference, Pure-INT4 Training & Native `UCMC-Ω v2` Architecture
### 大模型推理、纯整数训练与原生纯整数智能架构

[← 全领域总索引 (中文)](README.md) · [English Index](README.en.md) · [中文主目录](../../README.md) · [Full Results](../RESULTS.md)

## 1. The Bottleneck in Modern LLMs
1. **Inference** is memory-bandwidth-bound in decode, yet monolithic quantizers force a destructive one-way trade-off between accuracy and fixed bit-width, while default Hopper BF16 silently self-drifts across runs.
2. **Training** still burns massive HBM on `FP32` AdamW states (`8 B/param`), suffers `FP16` subnormal underflow on `1e-8` MoE gradients, and relies on hand-tuned quantization thresholds.
3. **Transformer Architectures** (`RMSNorm`, `RoPE`, `SwiGLU`) hard-code transcendental floating-point ops (`rsqrt`, `sin/cos`, `exp/silu`) that bottleneck integer silicon and break 1D positional extrapolation on native multimodal bitstreams.

## 2. How AllINT4 Changes the Frontier
- **Zero-Magic Dynamic Multi-Slice `INT4` (`zero_magic_slicing.py`)**: Replaces hand-tuned thresholds with the closed-form activation noise-floor formula $`\tau^*(K)=\frac{\sqrt{2\ln K}}{127\sqrt{3}}`$ + multiplier-free $`H_{128}`$ (`125.5×` 48-layer spread collapse on 125B weights) + Slice-Major packing (`O(1)` zero-copy drop).
- **Zero-Float Optimizer (`orthfisher_e8m0_adamw.py`)**: Stores **0 floating-point bits** in persistent state (`int8` $m$ + `uint8` $`\sqrt{v}`$ + `int8` `E8M0` shift exponent -> **`3.94×` compression**, zero underflow down to $`2^{-126}`$ ) + norm-preserving 2-step Newton-Schulz.
- **Native Pure-Integer `UCMC-Ω v2` (`ucmc_omega_v2.py`)**: Eliminates `RMSNorm`, `RoPE`, and `SwiGLU` completely via strictly causal damped conformal mixing (`0.000000000000` prefix invariance), exact spectral gain $`\gamma_\ell=1/\sqrt{2L}`$, and bilinear gating.

## 3. Verified Measurements & Honest Boundaries
- **Inference (`allint4/inference/`, `allint4/ucmc/`)**:
  - 8 public HF models on H20 (`UCMC-V4.1` fused Triton `W4A16+W8A16`): **`1.40×–1.96×`** `c=32` speedup, **`-39.1%` to `-62.3%`** VRAM, **`-9.2%` to `-49.7%`** `J/tok`, statistically matching BF16 GSM8K/BBH (`69.16% → 68.36%` equal-weight GSM8K mean).
  - Multi-scale zoo: **`24`** physically exported models achieve **`2.31×`** compression (**`2.48 TB` saved**); across the **`25`**-model entropy-estimated zoo (mixed BF16 + FP8), the bit-exact Shannon floor is **`1.286×`**; single-96GB-card 70B (`41.1 GB`, `TP=1==2==4` `0.000000e+00`).
- **125B MoE SFT on 64× 某国产芯片**:
  - Same-loss speedup: **`20/20` steps strictly faster** (`-5.71%` wall-clock, `mean |Δloss|=0.0038`, `88.5%` native integer Tensor Cores, `-4..6.5 GiB` HBM).
  - With `OrthFisherE8M0` + `100%` INT4 forward at identical `lr=1e-5` (`20/20` complete): **strictly beats BF16 AdamW on loss on ALL `19/19` post-update steps (`Step 19: 0.1421 vs 0.1494, -4.9%`)**, finishes **`91.9s` faster wall-clock (`-1.79%`, Step 19 `-7.0%`)**, and frees **`12.02 GB/card`** in optimizer state!
- **`UCMC-Ω v2` Scaling (`309M → 1.03B → 6.48B` on 某国产芯片)**:
  - `309M` 6-arm 1,000-step ablation: `val_256 = 0.9332` (vs BF16 RoPE+AdamW `1.0452`), `val_1024 (4×) = 1.1309` (vs `1.3840`), **`1.18×` faster** fused throughput (`32,289 vs 27,410 tok/s`).
  - `1.03B` text (`600` steps): beats both AdamW and matched-opt RoPE (`val_256=0.9114`, `val_1024=1.1392`, `+39.4%` vs matched-opt RoPE, `-1.97 GiB` HBM).
  - `1.03B → 6.48B` **Native Multimodal** (Zero-ViT/Zero-BPE unified Radix-16 image Plane-0/1 + UTF-8 code/text): at `1.03B`, **`2.16×` lower text loss (`0.5120 vs 1.1065`)**, **`-2.61 bpb` better `4×` extrapolation**, **`2.60×` stronger resilience to `O(1)` Plane-1 drop**; at `6.48B` (`4×某国产芯片` FSDP2, matched warmup + grad-clip), **`val_bpb = 1.3827 vs 4.1333` (`2.99×` lower, `100.0%` Pure-Integer, `0.0%` BF16 fallback)**.
- **Honest Boundaries**: `11.5%` MoE backward `dW` stays in BF16 where vendor BLAS lacks `TN INT8` grouped GEMM; `27B` `W4A16` hits Hopper BF16 compute wall at `c=32` (`0.81×`); `UCMC-Ω v2` `70B` multi-node scaling is next.

## 4. Run It Now
```bash
./reproduce.sh v22-tests                              # PyTorch tests for tau*(K), OrthFisherE8M0 & UCMC-Omega v2
PYTHONPATH=allint4/inference python3 allint4/inference/verify.py
```
- Code: [zero_magic_slicing.py](../../allint4/core/zero_magic_slicing.py) · [orthfisher_e8m0_adamw.py](../../allint4/core/orthfisher_e8m0_adamw.py) · [ucmc_omega_v2.py](../../allint4/core/ucmc_omega_v2.py) · [allint4/inference/](../../allint4/inference/)
