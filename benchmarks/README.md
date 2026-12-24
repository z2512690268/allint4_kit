# All-INT4 Training, Post-IEEE-754 Super-FP64 HPC, BP-Net & Surprise-Driven Plasticity Benchmarks

> [⬅️ Repository Home](../README.md) · [📊 Measured Results & Scope Boundaries](../docs/RESULTS.md) · [📒 Master Data Ledger](../docs/MASTER_DATA_LEDGER.md) · [🗄️ 196 Sanitized Raw JSON Archive](../data/archive/README.md)

Self-contained GPU/CPU research benchmark scripts accompanying **"INT4 Is All You Need"**: unified signed INT4 multi-slice arithmetic (`[-7, 7]` / `[-8, 7]` + E5M3 shared scales + FWHT-128).

> **Verification & Scope Note:** For instant zero-dependency laptop verification of the audited v3.0 library (`104` pure-stdlib tests + `7` BitPlane-3DGS tests; plus `11` NumPy Super-FP64/FP128 HPC tests that run automatically when `NumPy` is installed and are **skipped when `NumPy` is absent**), run `./reproduce.sh all-cpu-tests` from the repository root. To inspect the `196` archived raw JSON files independently, run `./reproduce.sh archive-query`. For the latest post-audit exact figures (including explicit Staged-kernel vs E2E splits and honest boundaries), always consult [`docs/RESULTS.md`](../docs/RESULTS.md) and [`docs/MASTER_DATA_LEDGER.md`](../docs/MASTER_DATA_LEDGER.md).

---

## Quick Start & Prerequisites

> **Prerequisites & Runtime Notes:**
> - **Python dependencies:** Core/HF/benchmark dependencies (including optional `scipy` for `exp_hpc5_universal_func_approx.py` and `soundfile` for `sili_omni_server.py`) are declared in [`requirements.txt`](../requirements.txt).
> - **Compiled toolchain (`hpc6_7_8_quad_fsm_bitplane.py`):** Requires `GCC`, `NumPy`, and an `sm_90`-capable `NVCC` in addition to an NVIDIA GPU.
> - **Local datasets & output directories:** `t2_allint4_train_engine.py` (and other GSM8K scripts matching `reproduce.sh:189`) require local GSM8K JSONL files at `./datasets/gsm8k/train/train-00000-of-00001.jsonl` and `./datasets/gsm8k/eval/test-00000-of-00001.jsonl` plus a local Hugging Face model directory (`--src`). Several scripts default to writing under `./outputs/`, `./train/`, or `./hpc/`, so create those directories (`mkdir -p ./outputs ./train ./hpc`) before running from a clean checkout.

```bash
# 1) <5s CPU/GPU Smoke Test (from repository root):
python3 benchmarks/smoke_test.py

# 2) STE Float-Simulated INT4 Embodied Physics World (1 GPU, ~2 min):
mkdir -p ./outputs
python3 benchmarks/surprise_and_kkt/s3_embodied_int4_world.py --out ./outputs/exp_s3.json

# 3) Quad-FP128 S=29 + 1M FSM Scan + Bit-Plane HBM Bandwidth (1 NVIDIA GPU + GCC + NumPy + sm_90 NVCC, ~10s):
python3 benchmarks/hpc/hpc6_7_8_quad_fsm_bitplane.py

# 4) All-INT4 Curriculum Training (needs local GSM8K train/eval JSONLs under ./datasets/gsm8k/ and --src HF model):
mkdir -p ./outputs
python3 benchmarks/train/t2_allint4_train_engine.py --src ./models/Qwen3-4B-Instruct-2507 --mode allint4_curriculum_sr_ema --steps 400 --out ./outputs/t2.json
```

---

## 0. Smoke Test & Local Companion Servers (`benchmarks/`)

- `smoke_test.py`: Zero-external-dataset CPU/GPU smoke test verifying 2-slice signed INT4 + E5M3 SNR (`> 38 dB`), Abelian `int64` Split-K exactness (`diff = 0`), and Positional-INT4 `S=15` GEMM accuracy (`< 1e-13` vs FP64).
- `sili_ultra_server.py` (mirrored in `surprise_and_kkt/sili_ultra_server.py`): Local companion HTTP server bound to loopback (`127.0.0.1`, permissive `CORS: *` for local browser demos; `POST /sili`, `POST /sili/tts`, `GET /health`) supporting CUDA, Apple Silicon MPS, and CPU. *Privacy boundary:* when optional `edge_tts` is installed, `POST /sili/tts` sends reply text to the online `edge_tts` TTS service; otherwise it falls back to local browser speech synthesis.
- `sili_omni_server.py`: Native end-to-end multimodal All-INT4 (`PackedSignedINT4Linear`, `g=32`) audio-in / 24 kHz voice-out companion server for Qwen2.5-Omni checkpoints (requires optional `soundfile`).

---

## 1. End-to-End All-INT4 Training & Zero-Drift Distributed RL (`train/`)

- `train/t1_grad_crossing_x.py`: Gradient Crossing-X analysis (`dY/dX/dW` SNR flip via Bulk-FWHT128 + Hot-2-Slice).
- `train/t2_allint4_train_engine.py`: Zero-sync `QuantLinear`, `SR + EMA`, Ramp/U Curriculum, and `PureIntAdamW` (`12b W + 8b m + E5M3 v`); requires local GSM8K train/eval JSONLs (`./datasets/gsm8k/...`) and `--src` HF checkpoint.
- `train/t3_exact_i64_nccl_ddp.py`: Bit-exact multi-GPU DDP via `NCCL_SUM(ncclInt64)` (`0.000e+00` drift across `DP=1/2/4`).
- `train/t4_moe_grad_crossing_x.py`: 128-Expert MoE gradient Crossing-X audit (`Qwen3-Coder-30B-A3B-Instruct`).
- `train/t5_grpo_zero_drift.py`: Batch-invariant Exact-i64 GRPO/RLVR audit comparing **recomputed `B=4` vs `B=1` logits** (`use_cache=False` after `generate()`, `0.000%` drift between those two recomputed passes; does not directly test cached decode logits against the learner). Its Exact-i64 control arm uses **FP64 exact integer emulation** (`torch.matmul` in `float64` cast to `int64`, exact up to the $`2^{53}`$ FP64 exact-integer mantissa limit) rather than a custom CUDA Q32/i128 integer kernel.
- `train/t6_train_kernel_bench.py`: Disjoint Hot (`[:k_hot]`, 2-slice upper-triangular with exact `* (1.0 / 16.0)` radix-16 recombination) + Cold (`[k_hot:]`, 1-slice) INT8 Tensor Core (`torch._int_mm`) slice timing & optimizer memory footprint benchmark, where both the timed `_run` path and the `triphase_split_mm` oracle share the exact same `_triphase_presliced_mm` arithmetic kernel.
- `train/t7_moe_30b_e2e_train.py`: End-to-end 128-Expert MoE training benchmark.
- `train/t8_scratch_pretrain.py`: From-scratch 125M / 350M pretraining + live `grad_snr` logging.

---

## 2. Post-IEEE-754 Pure-INT4 Super-FP64 & FP128 HPC (`hpc/`)

> **Staged vs. E2E Provenance Note:** In the audited dual-hardware silicon ledger ([`docs/MASTER_DATA_LEDGER.md`](../docs/MASTER_DATA_LEDGER.md)), staged kernel throughput is explicitly separated from end-to-end throughput including host/Python slice encoding: **both** `N=8192` throughput peaks come from the **`int8_7b_S9_lt_fp64`** (`7-bit, S=9`) regime (H20 `N=8192`: `0.848 TFLOPS` staged [`1.43×` vs native `0.594` at `72×` lower error] / `0.017 TFLOPS` E2E; 某国产芯片 `N=8192`: `1.753 TFLOPS` staged / `0.025 TFLOPS` E2E), whereas full-matrix `0 / 262,144` IEEE-754 bit-exact FP64 is achieved at `7-bit, S=12` on `N=512`. For the production pure-`int64` library, see `allint4/hpc/allint4_hpc.py`.

- `hpc/int4_hpc_core.py`: Standalone v1 GPU balanced base-16 Positional-INT4 slicer (`S <= 16`) and `int64` diagonal accumulator harness used by `exp_hpc1..3`.
- `hpc/exp_hpc1_int4_dgemm_superfp64.py`: Positional-INT4 **`S=6, 14`** DGEMM, catastrophic cancellation (`kappa = 10^4..10^16`), and Split-K order invariance (note: `S=15` is verified separately in `benchmarks/smoke_test.py`).
- `hpc/exp_hpc2_hpl_int4_lu_ir.py`: HPL-style dense linear solver (`INT4-LU-IR`, low-precision `S_in` LU + `S_out=14` INT4 residual).
- `hpc/exp_hpc3_pde_equilibration.py`: 2D Poisson PDE (`Ruiz-CG` + adaptive precision law across `kappa in [10^2, 10^10]`).
- `hpc/exp_hpc4_chaos_nbody_repro.py`: Chaotic N-body symplectic integration **single-device (`cuda:0`) logical `1/4` sharding** using `hybrid_fp64_rsqrt_plus_exact_q44_int64_abelian_sum`, reproducing the archived `10,000/10,000` zero-drift reduction-order result in [`sc27_p1_3_h20_audit_closures_hpc456.json`](../data/archive/03_hpc_super_fp64_fp128/sc27_p1_3_h20_audit_closures_hpc456.json) (not multi-GPU physical NCCL and not `S=14` slice multiplication).
- `hpc/exp_hpc5_universal_func_approx.py`: **Historical v1 float-simulated quantized-tensor harness** for elementary functions (`div / rsqrt / sqrt / exp / pow`, 256-entry float64 ROM, `bits >= 53` passthrough, requires optional `scipy`); by contrast, the archived pure-integer closure in [`sc27_p1_3_h20_audit_closures_hpc456.json`](../data/archive/03_hpc_super_fp64_fp128/sc27_p1_3_h20_audit_closures_hpc456.json) (`:278–282`) used the separate 16-entry integer ROM, 3-limb Q60 (`float_fallback_removed=true`) implementation.
- `hpc/exp_hpc_dom_accel_true_fp64_unlock.py`: Unlocks true FP64 DGEMM & HPL on FP64-less accelerators via `S=14` INT4 slicing (**`118` diagonal slice GEMMs** across `k=0..14`). *Implementation note:* uses a host CPU `float64` `ldexp`/`rint` slice encoder (not bitwise `uint64` unpacking) and device **FP32-emulated exact small-integer `torch.matmul`** (`|sum d_i d_j| <= 64*K << 2^24`, exact inside the FP32 significand rather than native hardware INT4 Tensor Core instructions).
- `hpc/hpc6_7_8_quad_fsm_bitplane.py`: Requires `GCC`, `NumPy`, and `sm_90`-capable `NVCC`; evaluates `S=29` **`116-bit` slice encoding capacity** (vs IEEE FP128's 113-bit significand) with `0` Split-K drift on default `N=1024` (archived H20 `S=29` errors: ill-conditioned true-value `rel_err = 3.793e-13`, input-scale normalized `3.595e-36`, well-conditioned `3.793e-36`), `L=1,048,576` GPU Blelloch FSM prefix scan vs `gcc -O3` serial C, and Bit-Plane-First HBM bandwidth verification.

---

## 3. Surprise-Driven Adaptive Precision, Sparse Plasticity, KKT & Sili Suite (`surprise_and_kkt/`)

- `surprise_and_kkt/s1_surprise_fwd_elastic.py`: Forward bifurcation-margin gated in-place `4.56b <-> 8.06b` bit-plane escalation.
- `surprise_and_kkt/s2a_surprise_sparse_bwd.py`: Token-level NLL surprise-gated sparse backward plasticity Pareto sweep.
- `surprise_and_kkt/s2b_continual_sleep_replay.py`: Continual domain shift + Top-5% Surprise Hippocampal Sleep Consolidation.
- `surprise_and_kkt/s3_embodied_int4_world.py`: **STE float-simulated signed INT4** (`[-7, 7]` + E5M3 scale STE) embodied agent in `B=256` GPU physics worlds with mid-life world shift.
- `surprise_and_kkt/g1_zero_magic_kkt.py`: Theorem 6 Zero-Magic Variational KKT bit allocator.
- `surprise_and_kkt/g2_auto_snr_curriculum.py`: Theorem T3 Closed-Loop Online Auto-SNR curriculum (zero preset schedule).
- `surprise_and_kkt/exp_intuition_4species.py`: Four-species cognitive-silicon evolution (`S=0` dark silicon + surprise habit stiffness + `S=14` slow thinking + Ep 260 `S=14 -> S=1` sleep distillation + EIG curiosity) under strict $`P \le P_{\max}`$.
- `surprise_and_kkt/exp_id_p2_p4_dynamics.py`: Intelligence dynamics falsification suite — Prediction P2 static habit Pareto vs dynamic surprise-breaker + 5-domain cognitive aging/synaptic decay, and Prediction P4 4-module cross-boundary sparsity $`f_0^{\mathrm{cross}}`$ inverted-U test.
- `surprise_and_kkt/exp_l1_unified_learning_5term.py`: 6-arm incremental causal ablation of the 5-Term Unified Learning Law (pure signed INT4, 3 seeds × 4 phases).
- `surprise_and_kkt/train_sili_int4_companion.py`: Trains **Sili Mini** (小硅), a browser-ready 60 FPS pure signed `INT4 [-8,+7]` embodied companion brain (`24->64->48->16`) + bilingual ZH/EN intent micro-encoder (`64->32->8`), `3.75 KB` total 4-bit weights.
- `surprise_and_kkt/train_sili_pro_int4.py`: **Sili-Pro v2** (~200 KB pure INT4 Base64 JSON) with Dynamic Bit-Width Curriculum (`8.06b -> 4.56b`), 5-term loss, 4-head 16-slot Bang-Bang episodic attention (`Softmax <-> Zero-exp Sparsemax`), and 16-intent bilingual encoder.
- `surprise_and_kkt/train_sili_ultra_4b.py`: **Sili-Ultra 4B** full-parameter All-INT4 embodied companion trainer (`Qwen3-4B-Instruct-2507`, Dynamic Bit-Width Curriculum + `Exp-S2a` 50% zero-surprise gating + physical `uint8` INT4 packing + Exact-i64 audit).
- `surprise_and_kkt/sili_ultra_server.py`: Mirror of `sili_ultra_server.py` alongside the Sili training scripts.

---

## 4. Third-Stream `BP-Net`, Zero-State Principle & Beyond-Softmax Attention (`bpnet/`)

- `bpnet/exp_net1_bpnet_llm.py`: Congestion-resilient LLM inference (`p ∈ {0..50%}` byte-drop) and 100-step lossy-link gradient fine-tuning (`p = 10%, 25%`) + 10-permutation out-of-order Abelian `int64` invariance.
- `bpnet/exp_net2_wdm_kkt_uep.py`: **AWGN channel simulation** of a 4-bit ENOB / PAM-16 noisy channel → Super-FP64 via Theorem U6 closed-form KKT unequal error protection (UEP) vs Analog / FP64 / Uniform WDM + `N=2048` noisy-channel DGEMM.
- `bpnet/exp_net3_nccl_anytime_bw.py`: Multi-GPU `ncclAllReduce` elastic bit-plane bandwidth sweep (`4.0b` → `8.0b` vs `BF16 16b` across `16M/64M/256M` elements) + 10-permutation out-of-order `ncclInt64` bit-exact invariance.
- `bpnet/exp_net4_pet_bpnet_lossless.py`: `PET-BP-Net` exact $`\mathrm{GF}(256)`$ Cauchy MDS erasure coding (`0x11d`, $`N=100, K_0=50, K_1=90`$, `12.444 bits/param`, `-22.22%` vs BF16) on real LLM weights and 14-plane FP64 matrix blocks, verifying zero-retransmission bit-exactness (`p <= 10%`), graceful exact `Plane 0` fallback (`10% < p <= 50%`), and rank-deficit fountain top-up closure.
- `bpnet/exp_u7_zero_state_principle.py`: Theorem U7 (The Zero-State Principle, $`S \in \lbrace 0, 1, 2, 3 \rbrace`$ ) real-LLM verification — activation-weighted channel spectrum $`\alpha_i`$, sub-4-bit barrier breaking ( $`\bar{b} \in \lbrace 1, 2 \rbrace`$ bit), and equal-thermal-budget ( $`\bar{e}/c(1) \in \lbrace 0.25, 0.50, 0.75, 1.00 \rbrace`$ ) Lagrangian multi-state evaluation.
- `bpnet/exp_u7b_fisher_corrected.py`: Theorem U7 Fisher-corrected diagnostic ( $`\alpha_i^{(F)}`$ + per-channel empirical $`d_{1,i}`$ under triangular Ozaki cost), comparing `Pure_S01_Fisher`, `U7_Euclidean_Old`, `U7_Fisher_Corrected` (per-layer), and `U7_Fisher_Global`.
- `bpnet/exp_u7_clean_2x2x2.py`: Exact Integer-Programming DP vs Everett KKT (`M=16`) + clean `2x2x2` factorial decoupling of Theorem U7 (`Qwen3-4B` & `Llama-3.1-8B`).
- `bpnet/exp_u8_coupling_bitplane_decoupling.py`: Theorem U8 unified coupling-strength bit-plane decoupling law $`S^*(i,j)=\max(0,\lceil(B+\log_2(\lVert K_{ij}\rVert/K_{i,\max}))/4\rceil)`$ — Part A multi-scale physics (`B=56` FP64 & `B=128` zero-float pure-integer Q160 Super-FP128) and Part B real LLM Attention Value-KV adaptive reading.
- `bpnet/exp_u8_highprec_audit.py`: 80-digit `Decimal` Q240 exact truth audit of Theorem U8 (`Yukawa N=4096` & `Gravity N=2048`, `0` per-edge exceedances under the $`+\log_2(8/7)`$ balanced-INT4 correction for source-only truncation and the $`+\log_2(8/7) + 1\text{ bit}`$ margin for joint `K` & `v` truncation, see lines `207–210, 380–382`).
- `bpnet/exp_u9_attention_renorm.py`: Theorem U9 variational attention ( $`\alpha`$-Entmax / zero-`exp()` Sparsemax horizon laws up to $T=262,144$ + diffuse multi-target falsification + real `Qwen3-4B` zero-shot & 200-step adaptation + continuous bit-plane KV renormalization at $L=2048$ ).
- `bpnet/exp_u9b_dynamic_alpha_falsification.py`: Strict falsification of continuous dynamic $`\alpha(t)`$ vs discrete 2-mode switch vs static heterogeneous per-head $`\alpha_h`$ (Part 1 zero-oracle mixed-regime stream $T=4096$; Part 2 real `Qwen3-4B` with exact implicit-function `dL/dz` & `dL/dalpha` autograd).
- `bpnet/exp_u9_causal_online_kv.py`: Strictly causal online monotone bit-plane KV compression (`Dual-Suffix = 0.000000` zero future leak) vs `StreamingLLM`, uniform causal `g=32`, and offline oracle across `L=2048` PPL & `N=64` multi-depth NIAH with Clopper-Pearson 95% CIs.
- `bpnet/exp_u10_grand_attention_sweep.py`: Grand 10-family attention mechanism sweep (Softmax, Dyn-Tau Softmax, 1-bit Bang-Bang, Convex Mix, Zero-exp Dyn-Tau Sparsemax, Joint $`(\alpha, \tau)`$ Entmax, Dark-Silicon Truncated Softmax, Zero-exp $`\mathrm{ReLU}^2`$, Differential Attention, Partition-free Sigmoid) across both real `Qwen3-4B` and $T=4096$ zero-oracle 3-regime stream.
