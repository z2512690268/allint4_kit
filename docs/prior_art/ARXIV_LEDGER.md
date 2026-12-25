# arXiv Prior-Art Ledger（按 README 大纲归档）

生成时间 2026-12-25T21:17:53。共 **649** 篇去重论文，来自 **102** 组已执行查询（全部经 `literature-search-arxiv` 技能取自 arXiv 官方 API，仅元数据）。

先查本地：`python3 docs/prior_art/query_ledger.py <关键词...>`。只有本表“覆盖情况”里没有的主题才需要重新查询 arXiv。

> 注意：README 第五节提到的“430 篇四库文献对标”由 `scripts/exhaustive_lit_survey.py` 生成，但其输出数据库没有归档进仓库，目前无法从仓库复现那 430 条记录。

## 覆盖情况（README 大纲 × 论文数 × 查询数）

| README 小节 | 论文数 | 查询数 |
| :--- | ---: | ---: |
| 二、Layer 0 · 公理 I：Q32 精确结合律累加 / 确定性 | 23 | 5 |
| 二、Layer 0 · 公理 II：无洞 Radix-16 位平面 + H128 + E8M0（嵌套精度 / MX） | 33 | 8 |
| 三、Layer 1 · Term 1：微观格式相变（INT4 vs FP4） | 14 | 4 |
| 三、Layer 1 · Term 2：Fisher 注水与位宽分配 | 35 | 4 |
| 三、Layer 1 · Term 3：决策翻转律 / 长程 CoT | 19 | 4 |
| 四、主枝 A · 大模型推理与生产服务（低比特核 / MoE 外存 / Megakernel） | 63 | 7 |
| 四、主枝 A · 长上下文 KV Cache 与内存分配 | 42 | 7 |
| 四、主枝 A · 计算机网络、RDMA 与集合通信 | 35 | 5 |
| 四、主枝 A · 数据库与向量检索（ANN） | 8 | 1 |
| 四、主枝 A · 计算机图形学（3DGS） | 13 | 2 |
| 四、主枝 A · 虚拟现实（XR）/ 注视点渲染 | 14 | 2 |
| 四、主枝 B · 操作系统、存储、VMM 与审计（含无损存储压缩） | 19 | 3 |
| 四、主枝 B · 编程语言与精度类型系统 | 21 | 5 |
| 四、主枝 B · 密码学：零知识证明（ZKML） | 9 | 2 |
| 四、主枝 B · 密码学：全同态加密（FHE） | 8 | 1 |
| 四、主枝 C · 体系结构、RTL 与芯片（含 FP4/INT4 硬件格式） | 54 | 9 |
| 四、主枝 C · 高性能科学计算（FP64 仿真 / 迭代精化 / SR） | 28 | 4 |
| 四、主枝 D · 零浮点 / 低比特训练 | 47 | 8 |
| 四、主枝 D · 训练优化器（OrthFisherE8M0SRAdamW 对照：Muon / Shampoo / K-FAC / Lion / 低精度优化器） | 32 | 4 |
| 四、主枝 D · 缩放律、知识容量与智能密度 | 16 | 2 |
| 四、主枝 D · 世界模型 / JEPA 与惊奇门控 RL（第 19–20 篇） | 16 | 2 |
| 今日智能规律：智能密度反幂律 / 单位参数智力上限 / 冷事实香农上界 / 压缩即智能 / 精度缩放律 | 49 | 7 |
| 五、5.1-① Fisher 非加性 / 跨层与层内耦合（PTQ 理论） | 55 | 5 |
| 五、5.1-③ E8 / 格向量量化 | 10 | 2 |
| 五、5.1-④ 纯整数非线性与全栈纯整数推理 | 44 | 4 |
| 五、5.1-⑤ UCMC-Ω + 外置 KV 新架构（IntRLS L1 状态 + 位平面 L2 外置 KV / 线性注意力召回 / 混合记忆 / 去归一化） | 48 | 10 |
| 五、5.1-⑤ 存量 RoPE 模型的长上下文 KV 选择 | 8 | 1 |
| 无损整合多模型并以统一方式推理（模型合并 / 异构知识融合 / 词表迁移 / 统一 IR / 架构转换） | 40 | 5 |
| 仓库既有引用（docs/代码中已出现的 arXiv 编号） | 19 | 1 |

## 编号核对：引用错误的 arXiv 编号（禁止再用）

- `2402.10925`：Cited as "Any-Precision LLM"; resolves to a gadolinium thin-film paper. Correct ID: 2402.10517.
- `2511.07370`：Cited (web summary) as "FlashMoE"; resolves to an astronomy paper on Quaoar. Correct ID not verified.
- `2504.04781`：Cited (web summary) as "MiLo"; resolves to an occlusion-recognition MLLM paper. Correct ID not verified.
- `2612.11219`：Cited (web summary) as "FEED router calibration"; resolves to a Helmholtz-equation math paper. Correct ID not verified.

仓库文档中引用、但 arXiv API 查不到的编号（需人工核对出处）：`2310.74066`、`2610.95424`

## 关键先驱与反证（人工标注）

| arXiv | 标题 | 对应我们的哪条主张 |
| :--- | :--- | :--- |
| [1204.3391](https://arxiv.org/abs/1204.3391) | Rateless Codes with Progressive Recovery for Layered Multimedia Delivery | Prior art: rateless codes with progressive recovery for layered delivery (UEP). |
| [1410.0198](https://arxiv.org/abs/1410.0198) | Towards a Compiler for Reals | Prior art (Rosa, POPL 2014 / TOPLAS 2017): sound compiler for reals synthesizing fixed/FP implementations with roundoff bounds. |
| [1505.05571](https://arxiv.org/abs/1505.05571) | Fast exact summation using small and large superaccumulators | Prior art: fast exact summation with superaccumulators. |
| [1707.02118](https://arxiv.org/abs/1707.02118) | Sound Mixed-Precision Optimization with Rewriting | Prior art (Daisy/ICCPS 2018): sound mixed-precision fixed-point & floating-point optimization with rewriting. |
| [2009.13108](https://arxiv.org/abs/2009.13108) | NITI: Training Integer Neural Networks Using Integer-only Arithmetic | Prior art: integer-only training (NITI, CNN). |
| [2101.01321](https://arxiv.org/abs/2101.01321) | I-BERT: Integer-only BERT Quantization | Prior art: integer-only BERT incl. integer softmax/GELU/LayerNorm (I-BERT). |
| [2212.02781](https://arxiv.org/abs/2212.02781) | QEBVerif: Quantization Error Bound Verification of Neural Networks | Prior art (QEBVerif, CAV 2023): formal quantization error-bound verification of neural networks. |
| [2306.11975](https://arxiv.org/abs/2306.11975) | DGEMM on Integer Matrix Multiplication Unit | Prior art: DGEMM (FP64) on integer matrix multiplication units (Ozaki on INT8, 2023). |
| [2306.12929](https://arxiv.org/abs/2306.12929) | Quantizable Transformers: Removing Outliers by Helping Attention Heads Do Nothin | Prior art: softmax/attention-induced outliers hurt quantization. |
| [2306.14048](https://arxiv.org/abs/2306.14048) | H$_2$O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language | Prior art: H2O heavy-hitter KV eviction. |
| [2307.13304](https://arxiv.org/abs/2307.13304) | QuIP: 2-Bit Quantization of Large Language Models With Guarantees | Prior art (QuIP, NeurIPS 2023): 2-bit LLM quantization with incoherence processing. |
| [2308.13504](https://arxiv.org/abs/2308.13504) | A2Q: Accumulator-Aware Quantization with Guaranteed Overflow Avoidance | Prior art (A2Q, ICCV 2023): accumulator-aware quantization with exact signed two's-complement overflow-avoidance bound. |
| [2308.14352](https://arxiv.org/abs/2308.14352) | EdgeMoE: Empowering Sparse Large Language Models on Mobile Devices | Prior art: expert-wise bit-width adaptation for MoE offload (EdgeMoE). |
| [2309.01507](https://arxiv.org/abs/2309.01507) | Memory Efficient Optimizers with 4-bit States | Prior art: 4-bit optimizer states. |
| [2310.10537](https://arxiv.org/abs/2310.10537) | Microscaling Data Formats for Deep Learning | Prior art: OCP MX formats incl. MXINT8 (int8 + shared E8M0) - our S=2 ~ MXINT8 with block 128. |
| [2310.19102](https://arxiv.org/abs/2310.19102) | Atom: Low-bit Quantization for Efficient and Accurate LLM Serving | Prior art: low-bit LLM serving (Atom). |
| [2312.04927](https://arxiv.org/abs/2312.04927) | Zoology: Measuring and Improving Recall in Efficient Language Models | Counter-evidence for UCMC conformal mixer: non-content-addressable gated models fail associative recall. |
| [2312.07950](https://arxiv.org/abs/2312.07950) | CBQ: Cross-Block Quantization for Large Language Models | Prior art: cross-block PTQ dependencies (CBQ). |
| [2312.12456](https://arxiv.org/abs/2312.12456) | PowerInfer: Fast Large Language Model Serving with a Consumer-grade GPU | Prior art: hot/cold neuron split GPU/CPU (PowerInfer). |
| [2401.10432](https://arxiv.org/abs/2401.10432) | A2Q+: Improving Accumulator-Aware Weight Quantization | Prior art (A2Q+): improved accumulator-aware weight quantization. |
| [2401.10491](https://arxiv.org/abs/2401.10491) | Knowledge Fusion of Large Language Models | Prior art: knowledge fusion of heterogeneous LLMs (FuseLLM). |
| [2401.18079](https://arxiv.org/abs/2401.18079) | KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantizat | Prior art: KV cache quantization (KVQuant). |
| [2402.02750](https://arxiv.org/abs/2402.02750) | KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache | Prior art: 2-bit KV cache (KIVI). |
| [2402.04396](https://arxiv.org/abs/2402.04396) | QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebo | Deep-read (pp.1-27, ICML 2024): QuIP# introduces randomized Hadamard transform incoherence processing + hardware-efficient E8P (E8 lattice) codebook + fine-tuning for <=4-bit LLM PTQ; direct foundational prior for Hadamard + E8 lattice quantization. |
| [2402.10517](https://arxiv.org/abs/2402.10517) | Any-Precision LLM: Low-Cost Deployment of Multiple, Different-Sized LLMs | Prior art: single-file nested bit-plane any-precision LLM (3-8 bit). |
| [2402.18096](https://arxiv.org/abs/2402.18096) | No Token Left Behind: Reliable KV Cache Compression via Importance-Aware Mixed P | Prior art: importance-aware mixed-precision KV (MiKV). |
| [2403.12422](https://arxiv.org/abs/2403.12422) | Jetfire: Efficient and Accurate Transformer Pretraining with INT8 Data Flow and  | Prior art: INT8 data-flow transformer pretraining (Jetfire). |
| [2403.14530](https://arxiv.org/abs/2403.14530) | HAC: Hash-grid Assisted Context for 3D Gaussian Splatting Compression | Prior art: HAC 3DGS compression. |
| [2403.19887](https://arxiv.org/abs/2403.19887) | Jamba: A Hybrid Transformer-Mamba Language Model | Prior art: hybrid Transformer-Mamba (Jamba). |
| [2404.05405](https://arxiv.org/abs/2404.05405) | Physics of Language Models: Part 3.3, Knowledge Capacity Scaling Laws | Prior art: knowledge capacity scaling (~2 bits/param) - prior for cold-fact Shannon ceiling. |
| [2404.07143](https://arxiv.org/abs/2404.07143) | Leave No Context Behind: Efficient Infinite Context Transformers with Infini-att | Prior art: compressive memory + local attention (Infini-attention) - same idea as IntRLS L1 state + exact KV fallback. |
| [2404.09937](https://arxiv.org/abs/2404.09937) | Compression Represents Intelligence Linearly | Prior art: compression represents intelligence linearly. |
| [2405.04437](https://arxiv.org/abs/2405.04437) | vAttention: Dynamic Memory Management for Serving LLMs without PagedAttention | Prior art: vAttention dynamic GPU virtual memory for LLM serving. |
| [2405.04532](https://arxiv.org/abs/2405.04532) | QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving | Prior art: W4A8 INT8-TC large-batch serving (QServe). |
| [2405.04612](https://arxiv.org/abs/2405.04612) | Numerical Fuzz: A Type System for Rounding Error Analysis | Prior art (Numerical Fuzz, PLDI 2024): linear + graded-monad type system for sound forward rounding error analysis. |
| [2405.12497](https://arxiv.org/abs/2405.12497) | RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for A | Prior art: RaBitQ - quantized vector search with theoretical error bound (bound-based pruning). |
| [2405.17849](https://arxiv.org/abs/2405.17849) | I-LLM: Efficient Integer-Only Inference for Fully-Quantized Low-Bit Large Langua | Prior art: integer-only LLM inference (I-LLM). |
| [2407.09141](https://arxiv.org/abs/2407.09141) | Accuracy is Not All You Need | Prior art: accuracy parity hides large answer flips under compression - core observation behind Term 3. |
| [2408.14823](https://arxiv.org/abs/2408.14823) | LapisGS: Layered Progressive 3D Gaussian Splatting for Adaptive Streaming | Prior art: layered progressive 3DGS (LapisGS). |
| [2409.11321](https://arxiv.org/abs/2409.11321) | SOAP: Improving and Stabilizing Shampoo using Adam | Prior art: SOAP (Shampoo + Adam) preconditioned optimizer. |
| [2409.17870](https://arxiv.org/abs/2409.17870) | Efficient Arbitrary Precision Acceleration for Large Language Models on GPU Tens | Prior art: arbitrary-precision LLM acceleration on GPU tensor cores (bit-level decomposition). |
| [2410.09426](https://arxiv.org/abs/2410.09426) | FlatQuant: Flatness Matters for LLM Quantization | Prior art: rotation/flatness for quantization (FlatQuant). |
| [2411.01433](https://arxiv.org/abs/2411.01433) | HOBBIT: A Mixed Precision Expert Offloading System for Fast MoE Inference | Prior art: gating-guided mixed-precision expert offload (HOBBIT). |
| [2411.04330](https://arxiv.org/abs/2411.04330) | Scaling Laws for Precision | Prior art: scaling laws for precision. |
| [2411.11745](https://arxiv.org/abs/2411.11745) | BitMoD: Bit-serial Mixture-of-Datatype LLM Acceleration | Prior art: bit-serial mixture-of-datatype LLM accelerator (BitMoD). |
| [2411.13676](https://arxiv.org/abs/2411.13676) | Hymba: A Hybrid-head Architecture for Small Language Models | Prior art: hybrid attention + SSM heads (Hymba). |
| [2411.18065](https://arxiv.org/abs/2411.18065) | FlexiBit: Fully Flexible Precision Bit-parallel Accelerator Architecture for Arb | Prior art: flexible-precision bit-parallel accelerator (FlexiBit). |
| [2412.04315](https://arxiv.org/abs/2412.04315) | Densing Law of LLMs | Prior art: capability density / Densing Law - the concept of intelligence density per parameter predates our Theorem S9. |
| [2412.04787](https://arxiv.org/abs/2412.04787) | Direct Quantized Training of Language Models with Stochastic Rounding | Prior art: direct quantized training with stochastic rounding, no FP master. |
| [2412.09764](https://arxiv.org/abs/2412.09764) | Memory Layers at Scale | Prior art: memory layers (sparse key-value knowledge capacity). |
| [2412.10663](https://arxiv.org/abs/2412.10663) | Memory-Efficient 4-bit Preconditioned Stochastic Optimization | Prior art: 4-bit preconditioned stochastic optimization. |
| [2501.00663](https://arxiv.org/abs/2501.00663) | Titans: Learning to Memorize at Test Time | Prior art: long-term neural memory + attention short-term memory (Titans). |
| [2501.12255](https://arxiv.org/abs/2501.12255) | HAC++: Towards 100X Compression of 3D Gaussian Splatting | Prior art: HAC++ ~100x 3DGS compression. |
| [2501.14550](https://arxiv.org/abs/2501.14550) | Bean: A Language for Backward Error Analysis | Prior art (Bean, 2025): linear + graded-coeffect type system for sound backward rounding error analysis. |
| [2501.14598](https://arxiv.org/abs/2501.14598) | Type-Based Approaches to Rounding Error Analysis | Prior art (Kellison dissertation, 2025): type-based approaches to forward & backward rounding error analysis (NumFuzz + Bean). |
| [2502.04420](https://arxiv.org/abs/2502.04420) | KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for  | Prior art: layer-wise mixed-precision KV (KVTuner). |
| [2502.06786](https://arxiv.org/abs/2502.06786) | Matryoshka Quantization | Prior art: Matryoshka int8 nesting int4/int2 (MatQuant) - direct prior for O(1) precision scaling. |
| [2502.09720](https://arxiv.org/abs/2502.09720) | NestQuant: Nested Lattice Quantization for Matrix Products and LLMs | Deep-read (pp.1-23, App.C-E): NestQuant uses Gosset E8/qE8 Voronoi codes (q=14/16) + multi-beta union + real integer 2E8 q=16 __dp4a CUDA kernel (NestQuantM, 60us vs 97us FP16) for W4A4KV4 up to Llama-3-70B. Direct prior to Carry-E8 (our narrow delta: bottom-up multi-slice carry with single block-128 E8M0 scale, simulation-only). |
| [2502.20566](https://arxiv.org/abs/2502.20566) | Stochastic Rounding for LLM Training: Theory and Practice | Prior art: stochastic rounding theory for LLM training (Adam). |
| [2503.01901](https://arxiv.org/abs/2503.01901) | Identifying Sensitive Weights via Post-quantization Integral | Prior art: 2nd-order Taylor radius too small for quantization; numerical path integral (PQI). |
| [2503.08511](https://arxiv.org/abs/2503.08511) | PCGS: Progressive Compression of 3D Gaussian Splatting | Prior art: progressive compression of 3DGS (PCGS). |
| [2503.10622](https://arxiv.org/abs/2503.10622) | Transformers without Normalization | Prior art: normalization-free transformers via tanh (DyT). |
| [2504.08009](https://arxiv.org/abs/2504.08009) | Ozaki Scheme II: A GEMM-oriented emulation of floating-point matrix multiplicati | Prior art: Ozaki Scheme II (FP64 emulation via integer modular technique). |
| [2505.14669](https://arxiv.org/abs/2505.14669) | Quartet: Native FP4 Training Can Be Optimal for Large Language Models | Counter-evidence: native FP4 training can be optimal (Quartet). |
| [2506.06607](https://arxiv.org/abs/2506.06607) | Training-Free Tokenizer Transplantation via Orthogonal Matching Pursuit | Prior art: training-free tokenizer transplantation. |
| [2506.08018](https://arxiv.org/abs/2506.08018) | KVmix: Gradient-Based Layer Importance-Aware Mixed-Precision Quantization for KV | Prior art: gradient-based mixed-precision KV (KVmix). |
| [2507.04147](https://arxiv.org/abs/2507.04147) | A3FR: Agile 3D Gaussian Splatting with Incremental Gaze Tracked Foveated Renderi | Prior art: gaze-tracked foveated 3DGS rendering in VR (A3FR). |
| [2507.11017](https://arxiv.org/abs/2507.11017) | First-Order Error Matters: Accurate Compensation for Quantized Large Language Mo | Prior art: first-order term matters in PTQ compensation (FOEM). |
| [2508.00441](https://arxiv.org/abs/2508.00441) | DGEMM without FP64 Arithmetic - Using FP64 Emulation and FP8 Tensor Cores with O | Prior art: DGEMM via FP8 tensor cores + Ozaki. |
| [2508.19263](https://arxiv.org/abs/2508.19263) | Lossless Compression of Neural Network Components: Weights, Checkpoints, and K/V | Prior art: lossless compression of weights/checkpoints/KV in low-precision formats. |
| [2509.01229](https://arxiv.org/abs/2509.01229) | LiquidGEMM: Hardware-Efficient W4A8 GEMM Kernel for High-Performance LLM Serving | Prior art: W4A8 GEMM kernel (LiquidGEMM). |
| [2509.03377](https://arxiv.org/abs/2509.03377) | TRACE: Unlocking Effective CXL Bandwidth via Lossless Compression and Precision  | Prior art: CXL bandwidth via lossless compression + precision scaling (TRACE). |
| [2509.11807](https://arxiv.org/abs/2509.11807) | EyeNexus: Adaptive Gaze-Driven Quality and Bitrate Streaming for Seamless VR Clo | Prior art: gaze-driven quality/bitrate VR streaming (EyeNexus). |
| [2509.25149](https://arxiv.org/abs/2509.25149) | Pretraining Large Language Models with NVFP4 | Counter-evidence: NVFP4 (E2M1) pretraining works at scale. |
| [2510.10467](https://arxiv.org/abs/2510.10467) | AnyBCQ: Hardware Efficient Flexible Binary-Coded Quantization for Multi-Precisio | Prior art: hardware-efficient flexible multi-precision BCQ (AnyBCQ). |
| [2511.04214](https://arxiv.org/abs/2511.04214) | Block Rotation is All You Need for MXFP4 Quantization | Prior art: block rotation for MXFP4. |
| [2511.17826](https://arxiv.org/abs/2511.17826) | Deterministic Inference across Tensor Parallel Sizes That Eliminates Training-In | Prior art: deterministic inference across TP sizes (FP). |
| [2511.20621](https://arxiv.org/abs/2511.20621) | DiFR: Inference Verification Despite Nondeterminism | Prior art: inference verification despite nondeterminism (DiFR). |
| [2512.10938](https://arxiv.org/abs/2512.10938) | Stronger Normalization-Free Transformers | Prior art: stronger normalization-free transformers. |
| [2512.22219](https://arxiv.org/abs/2512.22219) | MPK: A Compiler and Runtime for Mega-Kernelizing Tensor Programs | Prior art: persistent megakernel compiler (MPK). |
| [2512.23852](https://arxiv.org/abs/2512.23852) | Trellis: Learning to Compress Key-Value Memory in Attention Models | Prior art: learned compression of KV memory with bounded memory (Trellis). |
| [2602.03537](https://arxiv.org/abs/2602.03537) | MatGPTQ: Efficient and Accurate Inference over Nested Quantized Models | Prior art: inference over nested quantized models (MatGPTQ). |
| [2603.02470](https://arxiv.org/abs/2603.02470) | Video TokenCom: Textual Intent-Guided Multi-Rate Video Token Communications with | Prior art: UEP-based adaptive source-channel coding for token communications. |
| [2604.24715](https://arxiv.org/abs/2604.24715) | Long-Context Aware Upcycling: A New Frontier for Hybrid LLM Scaling | Prior art: long-context aware upcycling to hybrids. |
| [2604.24827](https://arxiv.org/abs/2604.24827) | Incompressible Knowledge Probes: Estimating Black-Box LLM Parameter Counts via F | Prior art: incompressible knowledge probes estimate parameter counts from factual capacity. |
| [2605.06675](https://arxiv.org/abs/2605.06675) | RateQuant: Optimal Mixed-Precision KV Cache Quantization via Rate-Distortion The | Prior art: rate-distortion optimal mixed-precision KV (RateQuant). |
| [2605.08317](https://arxiv.org/abs/2605.08317) | RDKV: Rate-Distortion Bit Allocation for Joint Eviction and Quantization of the  | Prior art: rate-distortion bit allocation for joint KV eviction+quantization (RDKV). |
| [2605.17231](https://arxiv.org/abs/2605.17231) | FishBack: Pullback Fisher Geometry for Optimal Activation Steering in Transforme | Prior art: pullback Fisher geometry (local 2nd order). Our S=1 Comp-16 test does NOT falsify it. |
| [2605.20868](https://arxiv.org/abs/2605.20868) | Runtime-Certified Bounded-Error Quantized Attention | Deep-read (pp.1-12): runtime-certified per-head per-step attention error E_key+E_val (incl. INT8-key softmax TV bound + ranking check + 4-rung CPU FP16 fallback up to 128K). Strictly stronger than our ICML Thm 2 on keys; our delta is finite-precision zero-log2 binary64 bounds for fixed-A value reading. |
| [2606.00371](https://arxiv.org/abs/2606.00371) | How Much Orthogonalization Does Muon Need? | Prior art: how much Newton-Schulz orthogonalization Muon needs - prior for 2-step NS in OrthFisherE8M0. |
| [2606.17781](https://arxiv.org/abs/2606.17781) | MIVE: A Minimalist Integer Vector Engine for Softmax LayerNorm and RMSNorm Accel | Prior art: minimalist integer vector engine for softmax/LayerNorm/RMSNorm (MIVE). |
| [2606.20381](https://arxiv.org/abs/2606.20381) | Rethinking Shrinkage Bias in LLM FP4 Pretraining: Geometric Origin, Systemic Imp | Supporting (one vote): uniform 4-bit grids beat E2M1 in long pretraining (UFP4; still FP scales). |
| [2607.01478](https://arxiv.org/abs/2607.01478) | Boundary-Aware Quantization: Finite-Scale Decision Geometry of Neural Classifier | Deep-read (pp.1-7): input-space 2D slice boundary-mask Jaccard & multiclass junctions on small vision CNNs (Digits/MNIST/CIFAR-10); no KL flip scaling law or BF16 margin-density prefactor. |
| [2607.02303](https://arxiv.org/abs/2607.02303) | A Hippocampus for Linear Attention: An Exact Memory for What the Recurrent State | Prior art: exact memory for what the linear-attention recurrent state forgets (hippocampus for linear attention) - closest prior to IntRLS L1+L2. |
| [2607.08734](https://arxiv.org/abs/2607.08734) | The Illusion of Equivalency: Statistical Characterization of Quantization Effect | Related: empirical Correctness Agreement behavioral shift metric under LLM quantization; no analytical sqrt(KL) flip law. |
| [2608.02032](https://arxiv.org/abs/2608.02032) | DART: Decoded Attention over Recurrent States for Efficient Long-Context Sequenc | Prior art: decoded attention over recurrent states (DART). |
| [2608.04048](https://arxiv.org/abs/2608.04048) | Recurrent Residual Quantization: A Progressive Multi-Precision Representation fo | Prior art: recurrent residual quantization as progressive multi-precision representation. |
| [2608.06564](https://arxiv.org/abs/2608.06564) | Which Decisions Low-Bit Quantization Breaks, and How to Predict Them | Deep-read (pp.1-12): fits 3-param per-condition linear shrinkage+offset m'=cm+b+eps on 50% paired data (2-4b RTN/AWQ/GPTQ/GGUF); does NOT derive F~sqrt(KL) or zero-param BF16 margin-density prefactor, but defines the severe-damage breakdown boundary (c<0.7, b!=0) of our local isotropic Term 3. |
| [2608.06812](https://arxiv.org/abs/2608.06812) | DGEMM with Ozaki Scheme I/II on FP4 Tensor Cores: A Base-13 E2M1 Limb Representa | Prior art: DGEMM on FP4 tensor cores via Ozaki. |
| [2608.09595](https://arxiv.org/abs/2608.09595) | From Sweep to Seam: Interleaved Cross-Block Post-Training Quantization | Prior art: interleaved cross-block PTQ. |
| [2608.11693](https://arxiv.org/abs/2608.11693) | Spec Sheets Are Not Kernels: An ISA- and Source-Level Audit of INT8 Availability | Counter-evidence (hardware trend): B300 FP8:INT8 ~30:1; INT8 TC path withdrawn. |
| [2609.04244](https://arxiv.org/abs/2609.04244) | MonoMoE: An Efficient Fused Mega-kernel for Quantized MoE Decoding | Prior art: persistent megakernel for quantized MoE decode (MonoMoE, FP8). |
| [2609.37717](https://arxiv.org/abs/2609.37717) | Predictive Geometry of Hidden Trajectories in Transformers | Prior art: pullback Fisher operator, prediction-null subspace (local). |
| [2609.38981](https://arxiv.org/abs/2609.38981) | Vosti: Specifying, Implementing, and Verifying Deterministic LLM Inference | Prior art: verified deterministic LLM inference (Vosti). |
| [2610.02713](https://arxiv.org/abs/2610.02713) | WakeKV: Reactive, Reversible KV Residency for Heads That Change Their Minds | Prior art: reversible KV residency (WakeKV). |
| [2610.11245](https://arxiv.org/abs/2610.11245) | Read What Matters: Query-Adaptive Quantization for KV Caches | Prior art (ReadKV): query-adaptive progressive KV prefix reading with separate storage vs read budgets and attention-output error analysis. |
| [2610.15384](https://arxiv.org/abs/2610.15384) | E8 Lattice Key Quantization for Low-Bit KV-Cache Compression | Prior art: E8 lattice key quantization for KV cache. |
| [2610.16298](https://arxiv.org/abs/2610.16298) | Memory-Efficient Integer-Only Training of Deep Neural Networks | Prior art: INT8 integer-only training incl. optimizer (CNN/ViT). |
| [2610.19645](https://arxiv.org/abs/2610.19645) | MFSA: A Multi-Format Systolic Array with Native Micro Scaling Support | Prior art: multi-format systolic array with native MX (MFSA). |
| [2610.27699](https://arxiv.org/abs/2610.27699) | E8-QAT: Efficient 2-Bit Quantization-Aware Training with Implicit Lattice Codebo | Prior art: E8 lattice QAT. |
| [2610.36587](https://arxiv.org/abs/2610.36587) | Efficient Quantization Training with Stochastic Rounding via Structured Subspace | Prior art: INT8 training with structured SR (S3R, TPU). |
| [2610.41073](https://arxiv.org/abs/2610.41073) | bf16 Rounding Silently Discards Most RL Policy Updates: A Hidden Training-Infere | Prior art: BF16 rounding discards RL policy updates (training-inference mismatch). |
| [2611.10611](https://arxiv.org/abs/2611.10611) | Detent: Batch-Invariant LLM Serving and RL Rollouts at Near-Stock Speed | Prior art: batch-invariant serving near stock speed (Detent, FP). |
| [2611.13545](https://arxiv.org/abs/2611.13545) | Closing the BF16-FP16 Convergence Speed Gap in RL Post-Training with Stochastic  | Prior art: stochastic rounding closes BF16 convergence gap in RL post-training. |
| [2611.17526](https://arxiv.org/abs/2611.17526) | User-Schedulable Approximations for Quantized Tensor Programs | Prior art (2026): user-schedulable Halide codecs for quantized tensor programs with contract checks. |
| [2611.21584](https://arxiv.org/abs/2611.21584) | CertiSum: Bitwise-Identical MXFP4 Training Across Platforms and Parallelism Layo | Prior art: bitwise-identical MXFP4 training across platforms (CertiSum). |
| [2611.28171](https://arxiv.org/abs/2611.28171) | RefineKV: Query-Adaptive KV Cache Compression via Attention-Error Bounds | Prior art (RefineKV): query-adaptive KV compression driven by attention-output error upper bounds (up to 7.6x attention speedup). |
| [2611.37472](https://arxiv.org/abs/2611.37472) | Prompt Geometry: Pullback Fisher Metrics for LLM Interpretability | Prior art: pullback Fisher metrics for LLM interpretability. |
| [2611.41862](https://arxiv.org/abs/2611.41862) | Sampler Replay: Train The Sampler Not The Trainer in Reinforcement Learning with | Prior art: sampler replay in RLVR (sampler/learner drift). |
| [2612.08359](https://arxiv.org/abs/2612.08359) | Canonifier: Byzantine Fault-Tolerant, Deterministic LLM Inference Across Heterog | Prior art: deterministic inference across heterogeneous GPUs (Canonifier). |
| [2612.11575](https://arxiv.org/abs/2612.11575) | SamePath: Full-Stack Deterministic LLM Inference Across GPU Generations and Vend | Prior art: full-stack deterministic LLM inference across GPU vendors (SamePath). |
| [2612.12468](https://arxiv.org/abs/2612.12468) | Certunda: Certified Rounding for Bit-Identical LLM Inference Across Independent  | Prior art: certified rounding, bit-identical across implementations (Certunda). |
| [2612.14014](https://arxiv.org/abs/2612.14014) | BitExact LLM: Cross-Hardware Bit-Identical BF16 Inference with Cryptographic Exe | Prior art: cross-hardware bit-identical BF16 inference (BitExact LLM). |
| [2612.15109](https://arxiv.org/abs/2612.15109) | Poppins: Why Move So Many Bytes? Accelerating Serverless LLM Cold Starts with Lo | Prior art: lossless compression to accelerate serverless LLM cold starts (Poppins). |
| [2612.18060](https://arxiv.org/abs/2612.18060) | Downshift: Dynamic KV Cache Quantization to Avoid Preemption in LLM Serving | Prior art (Downshift): nested INT8->INT4->INT2 in-place KV bit-plane dropping on vLLM 0.26 with CUDA graphs. |
| [2612.18111](https://arxiv.org/abs/2612.18111) | Gordian: Cutting the Knot to Upcycle Transformers into Position-Free Long-Contex | Prior art: upcycle transformers into position-free long-context hybrids (Gordian) - prior for zero-training structural absorption. |
| [2612.18371](https://arxiv.org/abs/2612.18371) | Discrete Weight Updates for Extreme Low-Bit Training without Master Weights | Prior art: discrete weight updates without master weights. |
| [2612.21497](https://arxiv.org/abs/2612.21497) | Page Parcels: Reducing Memory Storage and Traffic Requirements for Lossless LLM  | Prior art: bit-exact compact storage of weights/KV in memory system (Page Parcels). |
| [2612.34098](https://arxiv.org/abs/2612.34098) | INT4 Is All You Need: A Unified Theory of Computing | OUR OWN paper (INT4 Is All You Need) - not prior art. |
| [2612.39491](https://arxiv.org/abs/2612.39491) | TensorBridge: Bridging Microscaled FP4 Weights to FP8 Tensor Cores for LLM Servi | Related: FP4 weights on FP8 tensor cores (TensorBridge). |

## 全部论文（按 README 大纲）

### 二、Layer 0 · 公理 I：Q32 精确结合律累加 / 确定性

- [1401.0248](https://arxiv.org/abs/1401.0248) (2014-01-01) Twofold fast summation
- [1505.05571](https://arxiv.org/abs/1505.05571) (2015-05-21) Fast exact summation using small and large superaccumulators
- [2101.11738](https://arxiv.org/abs/2101.11738) (2021-01-27) Probabilistic Error Analysis For Sequential Summation of Real Floating Point Numbers
- [2105.05482](https://arxiv.org/abs/2105.05482) (2021-05-12) On the reproducibility of fully convolutional neural networks for modeling time-space evolving physical systems
- [2202.08361](https://arxiv.org/abs/2202.08361) (2022-02-16) Vectorization of a thread-parallel Jacobi singular value decomposition method
- [2211.04402](https://arxiv.org/abs/2211.04402) (2022-11-08) Summation Problem Revisited -- More Robust Computation
- [2312.11209](https://arxiv.org/abs/2312.11209) (2023-12-18) Quantized Decoder in Learned Image Compression for Deterministic Reconstruction
- [2511.17826](https://arxiv.org/abs/2511.17826) (2025-11-21) Deterministic Inference across Tensor Parallel Sizes That Eliminates Training-Inference Mismatch
- [2511.20621](https://arxiv.org/abs/2511.20621) (2025-11-25) DiFR: Inference Verification Despite Nondeterminism
- [2601.07239](https://arxiv.org/abs/2601.07239) (2026-01-12) Stochastic CHAOS: Why Deterministic Inference Kills, and Distributional Variability Is the Heartbeat of Artifical Cognition
- [2601.21824](https://arxiv.org/abs/2601.21824) (2026-01-29) DASH: Deterministic Attention Scheduling for High-throughput Reproducible LLM Training
- [2603.28040](https://arxiv.org/abs/2603.28040) (2026-03-30) Bit-Identical Medical Deep Learning via Structured Orthogonal Initialization
- [2606.08430](https://arxiv.org/abs/2606.08430) (2026-06-07) Accuracy-Configurable Floating-Point Multiplier Design for SRAM-Based Compute-in-Memory
- [2606.16059](https://arxiv.org/abs/2606.16059) (2026-06-14) Mojo: A Promising Tool for Scalable Financial AI Efficiency
- [2606.23698](https://arxiv.org/abs/2606.23698) (2026-05-28) FP8 is All You Need (Part 2): Full-FP64 3-D FFT on FP8-Generation Tensor CoresThe Integer-Epilogue Wall and the Minimal Hardware That Would Remove It
- [2608.14376](https://arxiv.org/abs/2608.14376) (2026-08-14) CoRun: Padding is Simple and Efficient for Deterministic LLM Inference
- [2609.13243](https://arxiv.org/abs/2609.13243) (2026-09-03) GzDRL: Reproducible and Scalable Deep Reinforcement Learning with Gazebo
- [2609.17380](https://arxiv.org/abs/2609.17380) (2026-09-15) OPEN-1B: A Fully Auditable Training Run
- [2609.25624](https://arxiv.org/abs/2609.25624) (2026-09-22) Accelerating the Mitigation of LLM Inference Nondeterminism Across GPU Architectures
- [2609.38981](https://arxiv.org/abs/2609.38981) (2026-09-30) Vosti: Specifying, Implementing, and Verifying Deterministic LLM Inference
- [2611.10611](https://arxiv.org/abs/2611.10611) (2026-11-07) Detent: Batch-Invariant LLM Serving and RL Rollouts at Near-Stock Speed
- [2611.20579](https://arxiv.org/abs/2611.20579) (2026-11-16) Language Models Meet Vibration Testing for LEO Constellation Satellites with Calibrated Response Prediction from Few-show Sweeps
- [2612.12468](https://arxiv.org/abs/2612.12468) (2026-12-08) Certunda: Certified Rounding for Bit-Identical LLM Inference Across Independent Implementations

### 二、Layer 0 · 公理 II：无洞 Radix-16 位平面 + H128 + E8M0（嵌套精度 / MX）

- [1711.02213](https://arxiv.org/abs/1711.02213) (2017-11-06) Flexpoint: An Adaptive Numerical Format for Efficient Training of Deep Neural Networks
- [1812.09443](https://arxiv.org/abs/1812.09443) (2018-12-22) Learned Scalable Image Compression with Bidirectional Context Disentanglement Network
- [1909.13271](https://arxiv.org/abs/1909.13271) (2019-09-29) AdaptivFloat: A Floating-point based Data Type for Resilient Deep Learning Inference
- [2110.15456](https://arxiv.org/abs/2110.15456) (2021-10-28) FAST: DNN Training Under Variable Precision Block Floating Point with Stochastic Rounding
- [2306.11987](https://arxiv.org/abs/2306.11987) (2023-06-21) Training Transformers with 4-bit Integers
- [2307.13304](https://arxiv.org/abs/2307.13304) (2023-07-25) QuIP: 2-Bit Quantization of Large Language Models With Guarantees
- [2310.10537](https://arxiv.org/abs/2310.10537) (2023-10-16) Microscaling Data Formats for Deep Learning
- [2312.12456](https://arxiv.org/abs/2312.12456) (2023-12-16) PowerInfer: Fast Large Language Model Serving with a Consumer-grade GPU
- [2402.04396](https://arxiv.org/abs/2402.04396) (2024-02-06) QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks
- [2402.10517](https://arxiv.org/abs/2402.10517) (2024-02-16) Any-Precision LLM: Low-Cost Deployment of Multiple, Different-Sized LLMs
- [2410.09426](https://arxiv.org/abs/2410.09426) (2024-10-12) FlatQuant: Flatness Matters for LLM Quantization
- [2412.00648](https://arxiv.org/abs/2412.00648) (2024-12-01) DFRot: Achieving Outlier-Free and Massive Activation-Free for Rotated LLMs with Refined Rotation
- [2412.09764](https://arxiv.org/abs/2412.09764) (2024-12-12) Memory Layers at Scale
- [2412.19821](https://arxiv.org/abs/2412.19821) (2024-12-15) Nanoscaling Floating-Point (NxFP): NanoMantissa, Adaptive Microexponents, and Code Recycling for Direct-Cast Compression of Large Language Models
- [2502.06786](https://arxiv.org/abs/2502.06786) (2025-02-10) Matryoshka Quantization
- [2504.13989](https://arxiv.org/abs/2504.13989) (2025-04-18) Gradual Binary Search and Dimension Expansion : A general method for activation quantization in LLMs
- [2504.15721](https://arxiv.org/abs/2504.15721) (2025-04-22) BBAL: A Bidirectional Block Floating Point-Based Quantisation Accelerator for Large Language Models
- [2505.03810](https://arxiv.org/abs/2505.03810) (2025-05-02) Grouped Sequency-arranged Rotation: Optimizing Rotation Transformation for Quantization for Free
- [2506.05413](https://arxiv.org/abs/2506.05413) (2025-06-04) SmoothRot: Combining Channel-Wise Scaling and Rotation for Quantization-Friendly LLMs
- [2506.22396](https://arxiv.org/abs/2506.22396) (2025-06-27) QuickSilver -- Speeding up LLM Inference through Dynamic Token Halting, KV Skipping, Contextual Token Fusion, and Adaptive Matryoshka Quantization
- [2508.01782](https://arxiv.org/abs/2508.01782) (2025-08-03) Joint Lossless Compression and Steganography for Medical Images via Large Language Models
- [2509.23202](https://arxiv.org/abs/2509.23202) (2025-09-27) Bridging the Gap Between Promise and Performance for Microscaling FP4 Quantization
- [2510.01863](https://arxiv.org/abs/2510.01863) (2025-10-02) Microscaling Floating Point Formats for Large Language Models
- [2510.14557](https://arxiv.org/abs/2510.14557) (2025-10-16) MX+: Pushing the Limits of Microscaling Formats for Efficient Large Language Model Serving
- [2512.03673](https://arxiv.org/abs/2512.03673) (2025-12-03) ConvRot: Rotation-Based Plug-and-Play 4-bit Quantization for Diffusion Transformers
- [2512.24124](https://arxiv.org/abs/2512.24124) (2025-12-30) OptRot: Mitigating Weight Outliers via Data-Free Rotations for Post-Training Quantization
- [2602.20191](https://arxiv.org/abs/2602.20191) (2026-02-21) MoBiQuant: Mixture-of-Bits Quantization for Token-Adaptive Any-Precision LLM
- [2603.04359](https://arxiv.org/abs/2603.04359) (2026-03-04) Dissecting Quantization Error: A Concentration-Alignment Perspective
- [2605.15551](https://arxiv.org/abs/2605.15551) (2026-05-15) Characterizing Learning in Deep Neural Networks using Tractable Algorithmic Complexity Analysis
- [2605.19561](https://arxiv.org/abs/2605.19561) (2026-05-19) TORQ: Two-Level Orthogonal Rotation for MXFP4 Quantization
- [2606.20381](https://arxiv.org/abs/2606.20381) (2026-06-18) Rethinking Shrinkage Bias in LLM FP4 Pretraining: Geometric Origin, Systemic Impact, and UFP4 Recipe
- [2608.15369](https://arxiv.org/abs/2608.15369) (2026-08-15) AudioTQ: A Data-Oblivious 6-Bit CPU Audio Codec via Randomized Hadamard Rotation and Lloyd-Max Quantization
- [2611.16502](https://arxiv.org/abs/2611.16502) (2026-11-12) SignRot: LLM Quantization with Massive Outlier-Aware Sign-Adjusted Rotation

### 三、Layer 1 · Term 1：微观格式相变（INT4 vs FP4）

- [2305.12356](https://arxiv.org/abs/2305.12356) (2023-05-21) Integer or Floating Point? New Outlooks for Low-Bit Quantization on Large Language Models
- [2307.09782](https://arxiv.org/abs/2307.09782) (2023-07-19) ZeroQuant-FP: A Leap Forward in LLMs Post-Training W4A8 Quantization Using Floating-Point Formats
- [2408.06995](https://arxiv.org/abs/2408.06995) (2024-08-13) Low-Bitwidth Floating Point Quantization for Efficient High-Quality Diffusion Models
- [2505.14669](https://arxiv.org/abs/2505.14669) (2025-05-20) Quartet: Native FP4 Training Can Be Optimal for Large Language Models
- [2508.02343](https://arxiv.org/abs/2508.02343) (2025-08-04) MicroMix: Efficient Mixed-Precision Quantization with Microscaling Formats for Large Language Models
- [2509.23202](https://arxiv.org/abs/2509.23202) (2025-09-27) Bridging the Gap Between Promise and Performance for Microscaling FP4 Quantization
- [2509.25149](https://arxiv.org/abs/2509.25149) (2025-09-29) Pretraining Large Language Models with NVFP4
- [2511.04214](https://arxiv.org/abs/2511.04214) (2025-11-06) Block Rotation is All You Need for MXFP4 Quantization
- [2606.20381](https://arxiv.org/abs/2606.20381) (2026-06-18) Rethinking Shrinkage Bias in LLM FP4 Pretraining: Geometric Origin, Systemic Impact, and UFP4 Recipe
- [2609.31177](https://arxiv.org/abs/2609.31177) (2026-09-25) Floating-Point Microformat Quantization and Pruning for Efficient MU-MIMO Neural Receivers
- [2610.19645](https://arxiv.org/abs/2610.19645) (2026-10-14) MFSA: A Multi-Format Systolic Array with Native Micro Scaling Support
- [2610.41112](https://arxiv.org/abs/2610.41112) (2026-10-30) Calibration of Large Model Quantization based on HiFloat4 Format
- [2611.22019](https://arxiv.org/abs/2611.22019) (2026-11-17) Computed Permutation Trellis Coding: Near-Optimal Quantization from Two Multiplications and a 64-Byte Table
- [2612.20546](https://arxiv.org/abs/2612.20546) (2026-12-13) Fisher-Hessian Based Mixed-Format Quantization

### 三、Layer 1 · Term 2：Fisher 注水与位宽分配

- [1001.2423](https://arxiv.org/abs/1001.2423) (2010-01-14) The Electroweak Model based on the Nonlinearly realized Gauge Group. Theoretical Foundations and Phenomenological Prospects
- [1905.08318](https://arxiv.org/abs/1905.08318) (2019-05-15) DeepCABAC: Context-adaptive binary arithmetic coding for deep neural network compression
- [2006.05210](https://arxiv.org/abs/2006.05210) (2020-06-09) Neural Network Activation Quantization with Bitwise Information Bottlenecks
- [2009.01174](https://arxiv.org/abs/2009.01174) (2020-09-02) Transform Quantization for CNN (Convolutional Neural Network) Compression
- [2009.13108](https://arxiv.org/abs/2009.13108) (2020-09-28) NITI: Training Integer Neural Networks Using Integer-only Arithmetic
- [2110.06554](https://arxiv.org/abs/2110.06554) (2021-10-13) Towards Mixed-Precision Quantization of Neural Networks via Constrained Optimization
- [2305.19185](https://arxiv.org/abs/2305.19185) (2023-05-30) Compression with Bayesian Implicit Neural Representations
- [2308.14352](https://arxiv.org/abs/2308.14352) (2023-08-28) EdgeMoE: Empowering Sparse Large Language Models on Mobile Devices
- [2312.07950](https://arxiv.org/abs/2312.07950) (2023-12-13) CBQ: Cross-Block Quantization for Large Language Models
- [2402.14866](https://arxiv.org/abs/2402.14866) (2024-02-21) APTQ: Attention-aware Post-Training Mixed-Precision Quantization for Large Language Models
- [2405.17849](https://arxiv.org/abs/2405.17849) (2024-05-28) I-LLM: Efficient Integer-Only Inference for Fully-Quantized Low-Bit Large Language Models
- [2408.08437](https://arxiv.org/abs/2408.08437) (2024-08-15) PQV-Mobile: A Combined Pruning and Quantization Toolkit to Optimize Vision Transformers for Mobile Applications
- [2411.01433](https://arxiv.org/abs/2411.01433) (2024-11-03) HOBBIT: A Mixed Precision Expert Offloading System for Fast MoE Inference
- [2412.04787](https://arxiv.org/abs/2412.04787) (2024-12-06) Direct Quantized Training of Language Models with Stochastic Rounding
- [2503.01901](https://arxiv.org/abs/2503.01901) (2025-02-28) Identifying Sensitive Weights via Post-quantization Integral
- [2505.03031](https://arxiv.org/abs/2505.03031) (2025-05-05) Radio: Rate-Distortion Optimization for Large Language Model Compression
- [2507.11017](https://arxiv.org/abs/2507.11017) (2025-07-15) First-Order Error Matters: Accurate Compensation for Quantized Large Language Models
- [2508.04753](https://arxiv.org/abs/2508.04753) (2025-08-06) InfoQ: Mixed-Precision Quantization via Global Information Flow
- [2509.02512](https://arxiv.org/abs/2509.02512) (2025-09-02) MoPEQ: Mixture of Mixed Precision Quantized Experts
- [2511.10004](https://arxiv.org/abs/2511.10004) (2025-11-13) LampQ: Towards Accurate Layer-wise Mixed Precision Quantization for Vision Transformers
- [2512.22219](https://arxiv.org/abs/2512.22219) (2025-12-22) MPK: A Compiler and Runtime for Mega-Kernelizing Tensor Programs
- [2605.02086](https://arxiv.org/abs/2605.02086) (2026-05-03) GETA-3DGS: Automatic Joint Structured Pruning and Quantization for 3D Gaussian Splatting
- [2605.08317](https://arxiv.org/abs/2605.08317) (2026-05-08) RDKV: Rate-Distortion Bit Allocation for Joint Eviction and Quantization of the KV Cache
- [2605.17231](https://arxiv.org/abs/2605.17231) (2026-05-17) FishBack: Pullback Fisher Geometry for Optimal Activation Steering in Transformers
- [2608.09595](https://arxiv.org/abs/2608.09595) (2026-08-10) From Sweep to Seam: Interleaved Cross-Block Post-Training Quantization
- [2608.12239](https://arxiv.org/abs/2608.12239) (2026-08-12) HAMP-LIC: Hessian-Aware Mixed-Precision Post-Training Quantization for Learned Image Compression
- [2608.24945](https://arxiv.org/abs/2608.24945) (2026-08-24) FAMPWQ: Fisher Information-based Adaptive Mixed Precision Weight Quantization for Effective LLM Inference
- [2609.04244](https://arxiv.org/abs/2609.04244) (2026-08-19) MonoMoE: An Efficient Fused Mega-kernel for Quantized MoE Decoding
- [2609.34564](https://arxiv.org/abs/2609.34564) (2026-09-28) GLF-Q: Global-Local Feature-based Quantization for Vision Transformers
- [2609.37717](https://arxiv.org/abs/2609.37717) (2026-09-29) Predictive Geometry of Hidden Trajectories in Transformers
- [2610.16298](https://arxiv.org/abs/2610.16298) (2026-10-12) Memory-Efficient Integer-Only Training of Deep Neural Networks
- [2610.30339](https://arxiv.org/abs/2610.30339) (2026-10-21) Spike-Aware Gradient-Based Mixed-Precision Quantization of Spiking Neural Networks for Vision Applications
- [2610.36587](https://arxiv.org/abs/2610.36587) (2026-10-27) Efficient Quantization Training with Stochastic Rounding via Structured Subspace Randomness
- [2611.13707](https://arxiv.org/abs/2611.13707) (2026-11-10) Joint Activation and Weight Quantization for Learned Image Compression
- [2611.37472](https://arxiv.org/abs/2611.37472) (2026-11-27) Prompt Geometry: Pullback Fisher Metrics for LLM Interpretability

### 三、Layer 1 · Term 3：决策翻转律 / 长程 CoT

- [2407.03051](https://arxiv.org/abs/2407.03051) (2024-07-03) Improving Conversational Abilities of Quantized Large Language Models via Direct Preference Alignment
- [2407.09141](https://arxiv.org/abs/2407.09141) (2024-07-12) Accuracy is Not All You Need
- [2501.14598](https://arxiv.org/abs/2501.14598) (2025-01-24) Type-Based Approaches to Rounding Error Analysis
- [2505.18610](https://arxiv.org/abs/2505.18610) (2025-05-24) PM-KVQ: Progressive Mixed-precision KV Cache Quantization for Long-CoT LLMs
- [2511.10645](https://arxiv.org/abs/2511.10645) (2025-11-13) ParoQuant: Pairwise Rotation Quantization for Efficient Reasoning LLM Inference
- [2603.16382](https://arxiv.org/abs/2603.16382) (2026-03-17) Rotated Robustness: A Training-Free Defense against Bit-Flip Attacks on Large Language Models
- [2606.00206](https://arxiv.org/abs/2606.00206) (2026-05-29) Quantized Reasoning Models Think They Need to Think Longer, but They Do Not
- [2606.03330](https://arxiv.org/abs/2606.03330) (2026-06-02) FLIPS: Instance-Fingerprinting for LLMs via Pseudo-random Sequences
- [2606.15682](https://arxiv.org/abs/2606.15682) (2026-06-14) ReQAT: Achieving Full-Precision Reasoning Accuracy with 4-bit Floating-Point Quantization-Aware Training
- [2606.25519](https://arxiv.org/abs/2606.25519) (2026-06-24) Quantization Inflates Reasoning: Token Inflation as a Hidden Cost of Low-Bit Reasoning Models
- [2607.08734](https://arxiv.org/abs/2607.08734) (2026-07-09) The Illusion of Equivalency: Statistical Characterization of Quantization Effects in LLMs
- [2608.06564](https://arxiv.org/abs/2608.06564) (2026-08-06) Which Decisions Low-Bit Quantization Breaks, and How to Predict Them
- [2610.06404](https://arxiv.org/abs/2610.06404) (2026-10-05) Quantifying the Stability of Multi-Step Reasoning via Error Amplification
- [2610.15259](https://arxiv.org/abs/2610.15259) (2026-10-11) RECAP: Calibrating Low-Bit Reasoning Models on the History They Read
- [2611.00631](https://arxiv.org/abs/2611.00631) (2026-10-31) TopoQuant: Topological Framework to Characterize Behavioral Shifts in Quantized Large Language Models
- [2611.17526](https://arxiv.org/abs/2611.17526) (2026-11-12) User-Schedulable Approximations for Quantized Tensor Programs
- [2611.25670](https://arxiv.org/abs/2611.25670) (2026-11-19) Efficient Latent Reasoning for Vision-Language Model via Dynamics-Aware Quantization and Distillation
- [2612.01389](https://arxiv.org/abs/2612.01389) (2026-12-01) Less Random, More Incoherent: Greedy Hadamard Alignment for LLM Quantization
- [2612.15379](https://arxiv.org/abs/2612.15379) (2026-12-09) FR-FP4: Designing a Fault-Resilient FP4 Quantization for LLMs

### 四、主枝 A · 大模型推理与生产服务（低比特核 / MoE 外存 / Megakernel）

- [2009.13108](https://arxiv.org/abs/2009.13108) (2020-09-28) NITI: Training Integer Neural Networks Using Integer-only Arithmetic
- [2308.14352](https://arxiv.org/abs/2308.14352) (2023-08-28) EdgeMoE: Empowering Sparse Large Language Models on Mobile Devices
- [2310.10537](https://arxiv.org/abs/2310.10537) (2023-10-16) Microscaling Data Formats for Deep Learning
- [2310.19102](https://arxiv.org/abs/2310.19102) (2023-10-29) Atom: Low-bit Quantization for Efficient and Accurate LLM Serving
- [2311.00502](https://arxiv.org/abs/2311.00502) (2023-11-01) Efficient LLM Inference on CPUs
- [2312.03788](https://arxiv.org/abs/2312.03788) (2023-12-06) SmoothQuant+: Accurate and Efficient 4-bit Post-Training WeightQuantization for LLM
- [2312.07950](https://arxiv.org/abs/2312.07950) (2023-12-13) CBQ: Cross-Block Quantization for Large Language Models
- [2312.12456](https://arxiv.org/abs/2312.12456) (2023-12-16) PowerInfer: Fast Large Language Model Serving with a Consumer-grade GPU
- [2401.18079](https://arxiv.org/abs/2401.18079) (2024-01-31) KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization
- [2402.00025](https://arxiv.org/abs/2402.00025) (2024-01-05) Accelerating a Triton Fused Kernel for W4A16 Quantized Inference with SplitK work decomposition
- [2402.02750](https://arxiv.org/abs/2402.02750) (2024-02-05) KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache
- [2402.10517](https://arxiv.org/abs/2402.10517) (2024-02-16) Any-Precision LLM: Low-Cost Deployment of Multiple, Different-Sized LLMs
- [2402.10925](https://arxiv.org/abs/2402.10925) (2024-01-29) Anomalous thermal oxidation of gadolinium thin films deposited on silicon by high pressure sputtering ⚠
- [2402.18096](https://arxiv.org/abs/2402.18096) (2024-02-28) No Token Left Behind: Reliable KV Cache Compression via Importance-Aware Mixed Precision Quantization
- [2405.04532](https://arxiv.org/abs/2405.04532) (2024-05-07) QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving
- [2405.17849](https://arxiv.org/abs/2405.17849) (2024-05-28) I-LLM: Efficient Integer-Only Inference for Fully-Quantized Low-Bit Large Language Models
- [2406.09904](https://arxiv.org/abs/2406.09904) (2024-06-14) QQQ: Quality Quattuor-Bit Quantization for Large Language Models
- [2408.11743](https://arxiv.org/abs/2408.11743) (2024-08-21) MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models
- [2410.12168](https://arxiv.org/abs/2410.12168) (2024-10-16) COMET: Towards Partical W4A4KV4 LLMs Serving
- [2411.01433](https://arxiv.org/abs/2411.01433) (2024-11-03) HOBBIT: A Mixed Precision Expert Offloading System for Fast MoE Inference
- [2411.07240](https://arxiv.org/abs/2411.07240) (2024-11-11) UTMath: Math Evaluation with Unit Test via Reasoning-to-Coding Thoughts
- [2411.07762](https://arxiv.org/abs/2411.07762) (2024-11-12) ASER: Activation Smoothing and Error Reconstruction for Large Language Model Quantization
- [2412.04787](https://arxiv.org/abs/2412.04787) (2024-12-06) Direct Quantized Training of Language Models with Stochastic Rounding
- [2412.09764](https://arxiv.org/abs/2412.09764) (2024-12-12) Memory Layers at Scale
- [2502.00158](https://arxiv.org/abs/2502.00158) (2025-01-31) Resolving Editing-Unlearning Conflicts: A Knowledge Codebook Framework for Large Language Model Updating
- [2502.16963](https://arxiv.org/abs/2502.16963) (2025-02-24) Make LLM Inference Affordable to Everyone: Augmenting GPU Memory with NDP-DIMM
- [2502.20566](https://arxiv.org/abs/2502.20566) (2025-02-27) Stochastic Rounding for LLM Training: Theory and Practice
- [2504.04781](https://arxiv.org/abs/2504.04781) (2025-04-07) OCC-MLLM-CoT-Alpha: Towards Multi-stage Occlusion Recognition Based on Large Language Models via 3D-Aware Supervision and Chain-of-Thoughts Guidance ⚠
- [2506.11543](https://arxiv.org/abs/2506.11543) (2025-06-13) FIMA-Q: Post-Training Quantization for Vision Transformers by Fisher Information Matrix Approximation
- [2508.12094](https://arxiv.org/abs/2508.12094) (2025-08-16) Error Propagation Mechanisms and Compensation Strategies for Quantized Diffusion
- [2509.01229](https://arxiv.org/abs/2509.01229) (2025-09-01) LiquidGEMM: Hardware-Efficient W4A8 GEMM Kernel for High-Performance LLM Serving
- [2509.10334](https://arxiv.org/abs/2509.10334) (2025-09-12) I-Segmenter: Integer-Only Vision Transformer for Efficient Semantic Segmentation
- [2511.07370](https://arxiv.org/abs/2511.07370) (2025-11-10) Orbital Characterization of a Newly Discovered Small Satellite Around Quaoar ⚠
- [2511.15369](https://arxiv.org/abs/2511.15369) (2025-11-19) IPTQ-ViT: Post-Training Quantization of Non-linear Functions for Integer-only Vision Transformers
- [2512.22219](https://arxiv.org/abs/2512.22219) (2025-12-22) MPK: A Compiler and Runtime for Mega-Kernelizing Tensor Programs
- [2601.16536](https://arxiv.org/abs/2601.16536) (2026-01-23) W4A16 Mixed-Precision Matrix Multiplication on Decoupled Architecture: Kernel Design and Memory Bottleneck Analysis for Ascend NPUs
- [2602.02047](https://arxiv.org/abs/2602.02047) (2026-02-02) Dissecting Outlier Dynamics in LLM NVFP4 Pretraining
- [2604.05248](https://arxiv.org/abs/2604.05248) (2026-04-06) Improving Sparse Memory Finetuning
- [2604.19241](https://arxiv.org/abs/2604.19241) (2026-04-21) UniEP: Unified Expert-Parallel MoE MegaKernel for LLM Training
- [2605.11581](https://arxiv.org/abs/2605.11581) (2026-05-12) Ada-MK: Adaptive MegaKernel Optimization via Automated DAG-based Search for LLM Inference
- [2605.15572](https://arxiv.org/abs/2605.15572) (2026-05-15) Measuring Maximum Activations in Open Large Language Models
- [2605.17231](https://arxiv.org/abs/2605.17231) (2026-05-17) FishBack: Pullback Fisher Geometry for Optimal Activation Steering in Transformers
- [2606.03463](https://arxiv.org/abs/2606.03463) (2026-06-02) DMF: A Deterministic Memory Framework for Conversational AI Agents
- [2606.11357](https://arxiv.org/abs/2606.11357) (2026-06-09) TileFuse: A Fused Mixed-Precision Kernel Library for Efficient Quantized LLM Inference on AMD NPUs
- [2607.27591](https://arxiv.org/abs/2607.27591) (2026-07-30) Prox: Training-Free FFN Activation Sparsity via Approximate Intermediate-Channel Salience in LLMs
- [2608.09595](https://arxiv.org/abs/2608.09595) (2026-08-10) From Sweep to Seam: Interleaved Cross-Block Post-Training Quantization
- [2608.11693](https://arxiv.org/abs/2608.11693) (2026-08-12) Spec Sheets Are Not Kernels: An ISA- and Source-Level Audit of INT8 Availability on NVIDIA Blackwell Ultra
- [2609.00049](https://arxiv.org/abs/2609.00049) (2026-08-30) REAL-Q: E2E LLM Quantization via Dynamic Gradient Descent
- [2609.04244](https://arxiv.org/abs/2609.04244) (2026-08-19) MonoMoE: An Efficient Fused Mega-kernel for Quantized MoE Decoding
- [2609.21483](https://arxiv.org/abs/2609.21483) (2026-09-18) Weave: Fine-Grained Dynamic SM Scheduling in an MoE Megakernel for Compute-Communication Overlap
- [2609.34680](https://arxiv.org/abs/2609.34680) (2026-09-28) QuantForge: Discovering Residual Decompositions for MXFP4 Post-Training Quantization
- [2609.36070](https://arxiv.org/abs/2609.36070) (2026-09-28) Mixture-of-Kittens: MoE Megakernel for NVL72s
- [2609.37717](https://arxiv.org/abs/2609.37717) (2026-09-29) Predictive Geometry of Hidden Trajectories in Transformers
- [2610.00671](https://arxiv.org/abs/2610.00671) (2026-09-30) MegaFlux: Skew-Resilient MoE Megakernels via Pipelined Expert Replication
- [2610.09969](https://arxiv.org/abs/2610.09969) (2026-10-07) TR-PTQ: High-Accuracy Integer-Only Transformer Post Training Quantization via Taylor Region Reformulation
- [2610.16298](https://arxiv.org/abs/2610.16298) (2026-10-12) Memory-Efficient Integer-Only Training of Deep Neural Networks
- [2610.36587](https://arxiv.org/abs/2610.36587) (2026-10-27) Efficient Quantization Training with Stochastic Rounding via Structured Subspace Randomness
- [2610.38210](https://arxiv.org/abs/2610.38210) (2026-10-28) GAAC: Lossless KV Compression for Bandwidth-Efficient LLM Inference on Personal Devices
- [2611.00495](https://arxiv.org/abs/2611.00495) (2026-10-31) Understanding GPU Megakernels: Why Residency Can Mislead
- [2611.27765](https://arxiv.org/abs/2611.27765) (2026-11-20) Weave: Routing-Adaptive Runtime Warp Scheduling for MoE Megakernels
- [2611.37472](https://arxiv.org/abs/2611.37472) (2026-11-27) Prompt Geometry: Pullback Fisher Metrics for LLM Interpretability
- [2612.11219](https://arxiv.org/abs/2612.11219) (2026-12-07) Extension properties of solutions to the Helmholtz equation in $\mathbb{R}^3$ and approximation by rescaled toral eigenfunctions ⚠
- [2612.39491](https://arxiv.org/abs/2612.39491) (2026-12-23) TensorBridge: Bridging Microscaled FP4 Weights to FP8 Tensor Cores for LLM Serving

### 四、主枝 A · 长上下文 KV Cache 与内存分配

- [2306.14048](https://arxiv.org/abs/2306.14048) (2023-06-24) H$_2$O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models
- [2310.19102](https://arxiv.org/abs/2310.19102) (2023-10-29) Atom: Low-bit Quantization for Efficient and Accurate LLM Serving
- [2401.18079](https://arxiv.org/abs/2401.18079) (2024-01-31) KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization
- [2402.02750](https://arxiv.org/abs/2402.02750) (2024-02-05) KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache
- [2402.06082](https://arxiv.org/abs/2402.06082) (2024-02-08) SubGen: Token Generation in Sublinear Time and Memory
- [2402.10925](https://arxiv.org/abs/2402.10925) (2024-01-29) Anomalous thermal oxidation of gadolinium thin films deposited on silicon by high pressure sputtering ⚠
- [2402.18096](https://arxiv.org/abs/2402.18096) (2024-02-28) No Token Left Behind: Reliable KV Cache Compression via Importance-Aware Mixed Precision Quantization
- [2404.04793](https://arxiv.org/abs/2404.04793) (2024-04-07) SqueezeAttention: 2D Management of KV-Cache in LLM Inference via Layer-wise Optimal Budget
- [2405.04532](https://arxiv.org/abs/2405.04532) (2024-05-07) QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving
- [2405.04612](https://arxiv.org/abs/2405.04612) (2024-05-07) Numerical Fuzz: A Type System for Rounding Error Analysis
- [2409.16546](https://arxiv.org/abs/2409.16546) (2024-09-25) AlignedKV: Reducing Memory Access of KV-Cache with Precision-Aligned Quantization
- [2411.07240](https://arxiv.org/abs/2411.07240) (2024-11-11) UTMath: Math Evaluation with Unit Test via Reasoning-to-Coding Thoughts
- [2412.13649](https://arxiv.org/abs/2412.13649) (2024-12-18) SCOPE: Optimizing Key-Value Cache Compression in Long-context Generation
- [2501.14550](https://arxiv.org/abs/2501.14550) (2025-01-24) Bean: A Language for Backward Error Analysis
- [2502.04420](https://arxiv.org/abs/2502.04420) (2025-02-06) KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference
- [2502.15304](https://arxiv.org/abs/2502.15304) (2025-02-21) SVDq: 1.25-bit and 410x Key Cache Compression for LLM Attention
- [2502.17599](https://arxiv.org/abs/2502.17599) (2025-02-24) MEDA: Dynamic KV Cache Allocation for Efficient Multimodal Long-Context Inference
- [2504.09936](https://arxiv.org/abs/2504.09936) (2025-04-14) KeepKV: Achieving Periodic Lossless KV Cache Compression for Efficient LLM Inference
- [2506.08018](https://arxiv.org/abs/2506.08018) (2025-05-18) KVmix: Gradient-Based Layer Importance-Aware Mixed-Precision Quantization for KV Cache
- [2506.15969](https://arxiv.org/abs/2506.15969) (2025-06-19) LazyEviction: Lagged KV Eviction with Attention Pattern Observation for Efficient Long Reasoning
- [2509.00388](https://arxiv.org/abs/2509.00388) (2025-08-30) GraphKV: Breaking the Static Selection Paradigm with Graph-Based KV Cache Eviction
- [2509.08315](https://arxiv.org/abs/2509.08315) (2025-09-10) EvolKV: Evolutionary KV Cache Compression for LLM Inference
- [2511.11106](https://arxiv.org/abs/2511.11106) (2025-11-14) AccKV: Towards Efficient Audio-Video LLMs Inference via Adaptive-Focusing and Cross-Calibration KV Cache Optimization
- [2512.00504](https://arxiv.org/abs/2512.00504) (2025-11-29) G-KV: Decoding-Time KV Cache Eviction with Global Attention
- [2512.14946](https://arxiv.org/abs/2512.14946) (2025-12-16) EVICPRESS: Joint KV-Cache Compression and Eviction for Efficient LLM Serving
- [2602.02197](https://arxiv.org/abs/2602.02197) (2026-02-02) Hierarchical Adaptive Eviction for KV Cache Management in Multimodal Language Models
- [2603.11564](https://arxiv.org/abs/2603.11564) (2026-03-12) Where Matters More Than What: Decoding-aligned KV Cache Compression via Position-aware Pseudo Queries
- [2604.12452](https://arxiv.org/abs/2604.12452) (2026-04-14) Latent-Condensed Transformer for Efficient Long Context Modeling
- [2605.17170](https://arxiv.org/abs/2605.17170) (2026-05-16) TriAxialKV: Toward Extreme Low-Precision KV-Cache Quantization for Agentic Inference Tasks
- [2605.20868](https://arxiv.org/abs/2605.20868) (2026-05-20) Runtime-Certified Bounded-Error Quantized Attention
- [2606.24467](https://arxiv.org/abs/2606.24467) (2026-06-23) CompressKV: Semantic-Retrieval-Guided KV-Cache Compression for Resource-Efficient Long-Context LLM Inference
- [2607.01520](https://arxiv.org/abs/2607.01520) (2026-07-01) The risk of KV cache compression
- [2609.03235](https://arxiv.org/abs/2609.03235) (2026-09-03) SGD-KV: Summarization Guided KV Cache Compression
- [2610.11245](https://arxiv.org/abs/2610.11245) (2026-10-08) Read What Matters: Query-Adaptive Quantization for KV Caches
- [2610.18642](https://arxiv.org/abs/2610.18642) (2026-10-13) MultiAlloc: Budget-Aware Precision Allocation for KV Cache Quantization
- [2610.19605](https://arxiv.org/abs/2610.19605) (2026-10-14) PN-Mix: Pair-Norm Guided Mixed-Precision Key Cache Quantization for Efficient Long-Output LLM Inference
- [2610.25431](https://arxiv.org/abs/2610.25431) (2026-10-18) MOSAIC: Multi-Objective Search for Allocating Inference Cache Across LLM Decoder Layers
- [2611.11319](https://arxiv.org/abs/2611.11319) (2026-11-08) Verify Before You Fetch: Reliable KV Cache Compression for LLM Inference
- [2611.28171](https://arxiv.org/abs/2611.28171) (2026-11-20) RefineKV: Query-Adaptive KV Cache Compression via Attention-Error Bounds
- [2612.04377](https://arxiv.org/abs/2612.04377) (2026-11-26) Dovetail: Enabling FP4 KV Cache for Efficient LLM Serving on FP8-Capable GPUs
- [2612.18060](https://arxiv.org/abs/2612.18060) (2026-12-11) Downshift: Dynamic KV Cache Quantization to Avoid Preemption in LLM Serving
- [2612.22714](https://arxiv.org/abs/2612.22714) (2026-12-14) DEFECT: Query-Calibrated Mixed-Precision KV Cache Compression for Long-Context LLM Serving

### 四、主枝 A · 计算机网络、RDMA 与集合通信

- [1103.2690](https://arxiv.org/abs/1103.2690) (2011-03-14) Scheduled-PEG construction of LDPC codes for Upper-Layer FEC
- [1204.3391](https://arxiv.org/abs/1204.3391) (2012-04-16) Rateless Codes with Progressive Recovery for Layered Multimedia Delivery
- [1411.1841](https://arxiv.org/abs/1411.1841) (2014-11-07) Random Linear Network Coding for Wireless Layered Video Broadcast: General Design Methods for Adaptive Feedback-free Transmission
- [1501.03311](https://arxiv.org/abs/1501.03311) (2015-01-14) Optimized Network-coded Scalable Video Multicasting over eMBMS Networks
- [1502.00087](https://arxiv.org/abs/1502.00087) (2015-01-31) On Optimization of Network-coded Scalable Multimedia Service Multicasting
- [1610.07387](https://arxiv.org/abs/1610.07387) (2016-10-24) QoE-aware Scalable Video Transmission in MIMO~Systems
- [1710.07032](https://arxiv.org/abs/1710.07032) (2017-10-19) SLING: A framework for frame semantic parsing
- [1808.06722](https://arxiv.org/abs/1808.06722) (2018-08-20) Mechanisms for Resilient Video Transmission
- [1812.09443](https://arxiv.org/abs/1812.09443) (2018-12-22) Learned Scalable Image Compression with Bidirectional Context Disentanglement Network
- [2005.07777](https://arxiv.org/abs/2005.07777) (2020-05-15) ConcealNet: An End-to-end Neural Network for Packet Loss Concealment in Deep Speech Emotion Recognition
- [2104.13629](https://arxiv.org/abs/2104.13629) (2021-04-28) Packet-Loss-Tolerant Split Inference for Delay-Sensitive Deep Learning in Lossy Wireless Networks
- [2110.02140](https://arxiv.org/abs/2110.02140) (2021-10-05) S2 Reducer: High-Performance Sparse Communication to Accelerate Distributed Deep Learning
- [2203.01944](https://arxiv.org/abs/2203.01944) (2022-03-03) A multi-stream convolutional neural network for classification of progressive MCI in Alzheimer's disease using structural MRI images
- [2207.10155](https://arxiv.org/abs/2207.10155) (2022-07-20) Analysis of the Effect of Low-Overhead Lossy Image Compression on the Performance of Visual Crowd Counting for Smart City Applications
- [2208.06710](https://arxiv.org/abs/2208.06710) (2022-08-13) Progressive Multi-scale Light Field Networks
- [2208.12596](https://arxiv.org/abs/2208.12596) (2022-08-26) Veritas: Answering Causal Queries from Video Streaming Traces
- [2306.10209](https://arxiv.org/abs/2306.10209) (2023-06-16) ZeRO++: Extremely Efficient Collective Communication for Giant Model Training
- [2312.02493](https://arxiv.org/abs/2312.02493) (2023-12-05) Flexible Communication for Optimal Distributed Learning over Unpredictable Networks
- [2403.06802](https://arxiv.org/abs/2403.06802) (2024-03-11) Joint Source-and-Channel Coding for Small Satellite Applications
- [2407.00513](https://arxiv.org/abs/2407.00513) (2024-06-29) Dynamic Optimization of Video Streaming Quality Using Network Digital Twin Technology
- [2409.16733](https://arxiv.org/abs/2409.16733) (2024-09-25) The Effect of Lossy Compression on 3D Medical Images Segmentation with Deep Learning
- [2411.08446](https://arxiv.org/abs/2411.08446) (2024-11-13) LSH-MoE: Communication-efficient MoE Training via Locality-Sensitive Hashing
- [2505.01043](https://arxiv.org/abs/2505.01043) (2025-05-02) Low-Precision Training of Large Language Models: Methods, Challenges, and Opportunities
- [2506.17615](https://arxiv.org/abs/2506.17615) (2025-06-21) EQuARX: Efficient Quantized AllReduce in XLA for Distributed Machine Learning Acceleration
- [2506.21263](https://arxiv.org/abs/2506.21263) (2025-06-26) DiLoCoX: A Low-Communication Large-Scale Training Framework for Decentralized Cluster
- [2508.01782](https://arxiv.org/abs/2508.01782) (2025-08-03) Joint Lossless Compression and Steganography for Medical Images via Large Language Models
- [2511.16450](https://arxiv.org/abs/2511.16450) (2025-11-20) Optimizing Federated Learning in the Era of LLMs: Message Quantization and Streaming
- [2511.16983](https://arxiv.org/abs/2511.16983) (2025-11-21) Feature Partitioning and Semantic Equalization for Intrinsic Robustness in Semantic Communication under Packet Loss
- [2603.02470](https://arxiv.org/abs/2603.02470) (2026-03-02) Video TokenCom: Textual Intent-Guided Multi-Rate Video Token Communications with UEP-Based Adaptive Source-Channel Coding
- [2603.03040](https://arxiv.org/abs/2603.03040) (2026-03-03) cPNN: Continuous Progressive Neural Networks for Evolving Streaming Time Series
- [2605.09013](https://arxiv.org/abs/2605.09013) (2026-05-09) Semantic Communication for Multi-Satellite Massive MIMO Transmission: A Mixture of Cooperative Modes Framework
- [2605.15551](https://arxiv.org/abs/2605.15551) (2026-05-15) Characterizing Learning in Deep Neural Networks using Tractable Algorithmic Complexity Analysis
- [2607.17916](https://arxiv.org/abs/2607.17916) (2026-07-20) Packet-Loss Robust 3D Gaussian Compression via Atomic Packaging and GNN-based Error Concealment
- [2611.02042](https://arxiv.org/abs/2611.02042) (2026-11-01) SANAI: Secure ECC Distributed Keyed Parity Embedded in Weights for Protecting Neural Networks against Bit-Flip Attacks
- [2611.22215](https://arxiv.org/abs/2611.22215) (2026-11-17) Communicate the Change: Efficient Expert Parallelism via Activation Compression

### 四、主枝 A · 数据库与向量检索（ANN）

- [2405.12497](https://arxiv.org/abs/2405.12497) (2024-05-21) RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search
- [2409.09913](https://arxiv.org/abs/2409.09913) (2024-09-16) Practical and Asymptotically Optimal Quantization of High-Dimensional Vectors in Euclidean Space for Approximate Nearest Neighbor Search
- [2510.00566](https://arxiv.org/abs/2510.00566) (2025-10-01) Panorama: Fast-Track Nearest Neighbors
- [2511.16921](https://arxiv.org/abs/2511.16921) (2025-11-21) δ-EMG: A Monotonic Graph Index for Approximate Nearest Neighbor Search
- [2603.05180](https://arxiv.org/abs/2603.05180) (2026-03-05) CRISP: Correlation-Resilient Indexing via Subspace Partitioning
- [2604.01960](https://arxiv.org/abs/2604.01960) (2026-04-02) BBC: Improving Large-k Approximate Nearest Neighbor Search with a Bucket-based Result Collector
- [2605.17415](https://arxiv.org/abs/2605.17415) (2026-05-17) IVF-TQ: Calibration-Free Streaming Vector Search via a Codebook-Free Residual Layer
- [2610.02652](https://arxiv.org/abs/2610.02652) (2026-10-02) RaBitQ-SSD: Split Codes and Pipelined I/O for SSD-Resident Vector Search

### 四、主枝 A · 计算机图形学（3DGS）

- [2403.14530](https://arxiv.org/abs/2403.14530) (2024-03-21) HAC: Hash-grid Assisted Context for 3D Gaussian Splatting Compression
- [2408.14823](https://arxiv.org/abs/2408.14823) (2024-08-27) LapisGS: Layered Progressive 3D Gaussian Splatting for Adaptive Streaming
- [2411.18473](https://arxiv.org/abs/2411.18473) (2024-11-27) HEMGS: A Hybrid Entropy Model for 3D Gaussian Splatting Data Compression
- [2501.12255](https://arxiv.org/abs/2501.12255) (2025-01-21) HAC++: Towards 100X Compression of 3D Gaussian Splatting
- [2503.08511](https://arxiv.org/abs/2503.08511) (2025-03-11) PCGS: Progressive Compression of 3D Gaussian Splatting
- [2601.04348](https://arxiv.org/abs/2601.04348) (2026-01-07) SCAR-GS: Spatial Context Attention for Residuals in Progressive Gaussian Splatting
- [2604.05366](https://arxiv.org/abs/2604.05366) (2026-04-07) 3DTurboQuant: Training-Free Near-Optimal Quantization for 3D Reconstruction Models
- [2604.11685](https://arxiv.org/abs/2604.11685) (2026-04-13) Unfolding 3D Gaussian Splatting via Iterative Gaussian Synopsis
- [2605.11427](https://arxiv.org/abs/2605.11427) (2026-05-12) PD-4DGS:Progressive Decomposition of 4D Gaussian Splatting for Bandwidth-Adaptive Dynamic Scene Streaming
- [2607.17916](https://arxiv.org/abs/2607.17916) (2026-07-20) Packet-Loss Robust 3D Gaussian Compression via Atomic Packaging and GNN-based Error Concealment
- [2607.25971](https://arxiv.org/abs/2607.25971) (2026-07-28) SplatStream: Fine Granular Scalable Gaussian Splatting for Adaptive 3D Scene Streaming
- [2609.23005](https://arxiv.org/abs/2609.23005) (2026-09-19) Compressing 3D Gaussian Splatting via Cross-Representation Priors
- [2609.34367](https://arxiv.org/abs/2609.34367) (2026-09-28) Rate-Distortion Adaptive Primitive Selection for Omnidirectional Gaussian Splatting

### 四、主枝 A · 虚拟现实（XR）/ 注视点渲染

- [1802.03450](https://arxiv.org/abs/1802.03450) (2018-02-09) Minimizing Latency to Support VR Social Interactions over Wireless Cellular Systems via Bandwidth Allocation
- [2008.12086](https://arxiv.org/abs/2008.12086) (2020-08-27) Towards Ultra-Low-Latency mmWave Wi-Fi for Multi-User Interactive Virtual Reality
- [2110.02653](https://arxiv.org/abs/2110.02653) (2021-10-06) Proactive Scheduling and Caching for Wireless VR Viewport Streaming
- [2304.07908](https://arxiv.org/abs/2304.07908) (2023-04-16) Traffic Characteristics of Extended Reality
- [2309.04548](https://arxiv.org/abs/2309.04548) (2023-09-08) Poster: Enabling Flexible Edge-assisted XR
- [2403.07210](https://arxiv.org/abs/2403.07210) (2024-03-11) Evaluation of Eye Tracking Signal Quality for Virtual Reality Applications: A Case Study in the Meta Quest Pro
- [2405.15872](https://arxiv.org/abs/2405.15872) (2024-05-24) Extended Reality (XR) Codec Adaptation in 5G using Multi-Agent Reinforcement Learning with Attention Action Selection
- [2408.12238](https://arxiv.org/abs/2408.12238) (2024-08-22) VR Cloud Gaming UX: Exploring the Impact of Network Quality on Emotion, Presence, Game Experience and Cybersickness
- [2412.10456](https://arxiv.org/abs/2412.10456) (2024-12-12) FovealNet: Advancing AI-Driven Gaze Tracking Solutions for Optimized Foveated Rendering System Performance in Virtual Reality
- [2502.14947](https://arxiv.org/abs/2502.14947) (2025-02-20) NeSt-VR: An Adaptive Bitrate Algorithm for Wireless Virtual Reality Streaming
- [2507.04147](https://arxiv.org/abs/2507.04147) (2025-07-05) A3FR: Agile 3D Gaussian Splatting with Incremental Gaze Tracked Foveated Rendering in Virtual Reality
- [2508.13546](https://arxiv.org/abs/2508.13546) (2025-08-19) GazeProphet: Software-Only Gaze Prediction for VR Foveated Rendering
- [2509.11807](https://arxiv.org/abs/2509.11807) (2025-09-15) EyeNexus: Adaptive Gaze-Driven Quality and Bitrate Streaming for Seamless VR Cloud Gaming Experiences
- [2601.18372](https://arxiv.org/abs/2601.18372) (2026-01-26) Gaze Prediction in Virtual Reality Without Eye Tracking Using Visual and Head Motion Cues

### 四、主枝 B · 操作系统、存储、VMM 与审计（含无损存储压缩）

- [2405.04437](https://arxiv.org/abs/2405.04437) (2024-05-07) vAttention: Dynamic Memory Management for Serving LLMs without PagedAttention
- [2407.21255](https://arxiv.org/abs/2407.21255) (2024-07-31) AQUA: Network-Accelerated Memory Offloading for LLMs in Scale-Up GPU Domains
- [2411.15664](https://arxiv.org/abs/2411.15664) (2024-11-23) Enabling Efficient Serverless Inference Serving for LLM (Large Language Model) in the Cloud
- [2503.17707](https://arxiv.org/abs/2503.17707) (2025-03-22) PipeBoost: Resilient Pipelined Architecture for Fast Serverless LLM Scaling
- [2508.19263](https://arxiv.org/abs/2508.19263) (2025-08-20) Lossless Compression of Neural Network Components: Weights, Checkpoints, and K/V Caches in Low-Precision Formats
- [2512.01357](https://arxiv.org/abs/2512.01357) (2025-12-01) Tangram: Accelerating Serverless LLM Loading through GPU Memory Reuse and Affinity
- [2512.19720](https://arxiv.org/abs/2512.19720) (2025-12-16) Per-Axis Weight Deltas for Frequent Model Updates
- [2512.20210](https://arxiv.org/abs/2512.20210) (2025-12-23) Predictive-LoRA: A Proactive and Fragmentation-Aware Serverless Inference System for LLMs
- [2602.03537](https://arxiv.org/abs/2602.03537) (2026-02-03) MatGPTQ: Efficient and Accurate Inference over Nested Quantized Models
- [2603.15589](https://arxiv.org/abs/2603.15589) (2026-03-16) LEXI: Lossless Exponent Coding for Efficient Inter-Chiplet Communication in Hybrid LLMs
- [2604.06664](https://arxiv.org/abs/2604.06664) (2026-04-08) Foundry: Template-Based CUDA Graph Context Materialization for Fast LLM Serving Cold Start
- [2605.01708](https://arxiv.org/abs/2605.01708) (2026-05-03) SplitZip: Ultra Fast Lossless KV Compression for Disaggregated LLM Serving
- [2608.04048](https://arxiv.org/abs/2608.04048) (2026-08-04) Recurrent Residual Quantization: A Progressive Multi-Precision Representation for LLMs
- [2610.09916](https://arxiv.org/abs/2610.09916) (2026-10-07) NeuralZip: Reusable Setup for Fast Lossless Compression
- [2610.25219](https://arxiv.org/abs/2610.25219) (2026-10-18) gKSM: GPU Memory Deduplication at Driver Layer for Serverless LLM Inference
- [2611.40469](https://arxiv.org/abs/2611.40469) (2026-11-30) KVSeal: Serving Long-Context LLMs with Losslessly Compressed KV Caches
- [2612.15109](https://arxiv.org/abs/2612.15109) (2026-12-09) Poppins: Why Move So Many Bytes? Accelerating Serverless LLM Cold Starts with Lossless Compression
- [2612.21497](https://arxiv.org/abs/2612.21497) (2026-12-14) Page Parcels: Reducing Memory Storage and Traffic Requirements for Lossless LLM Inference
- [2612.32038](https://arxiv.org/abs/2612.32038) (2026-12-19) FlashUVM: Rethinking Unified Virtual Memory on CPU-GPU Superchips

### 四、主枝 B · 编程语言与精度类型系统

- [1004.0202](https://arxiv.org/abs/1004.0202) (2010-04-01) Interval Slopes as Numerical Abstract Domain for Floating-Point Variables
- [1006.3159](https://arxiv.org/abs/1006.3159) (2010-06-16) Abstract Fixpoint Computations with Numerical Acceleration Methods
- [1309.5138](https://arxiv.org/abs/1309.5138) (2013-09-20) Modular Construction of Shape-Numeric Analyzers
- [1410.0198](https://arxiv.org/abs/1410.0198) (2014-10-01) Towards a Compiler for Reals
- [1707.02118](https://arxiv.org/abs/1707.02118) (2017-07-07) Sound Mixed-Precision Optimization with Rewriting
- [1802.08927](https://arxiv.org/abs/1802.08927) (2018-02-24) Evaluating Design Tradeoffs in Numeric Static Analysis for Java
- [1806.09761](https://arxiv.org/abs/1806.09761) (2018-06-26) Discovering Flaws in Security-Focused Static Analysis Tools for Android using Systematic Mutation
- [2212.02781](https://arxiv.org/abs/2212.02781) (2022-12-06) QEBVerif: Quantization Error Bound Verification of Neural Networks
- [2308.13504](https://arxiv.org/abs/2308.13504) (2023-08-25) A2Q: Accumulator-Aware Quantization with Guaranteed Overflow Avoidance
- [2401.10432](https://arxiv.org/abs/2401.10432) (2024-01-19) A2Q+: Improving Accumulator-Aware Weight Quantization
- [2405.04612](https://arxiv.org/abs/2405.04612) (2024-05-07) Numerical Fuzz: A Type System for Rounding Error Analysis
- [2410.00282](https://arxiv.org/abs/2410.00282) (2024-09-30) Smart Contract Vulnerability Detection based on Static Analysis and Multi-Objective Search
- [2501.14550](https://arxiv.org/abs/2501.14550) (2025-01-24) Bean: A Language for Backward Error Analysis
- [2501.14598](https://arxiv.org/abs/2501.14598) (2025-01-24) Type-Based Approaches to Rounding Error Analysis
- [2607.08734](https://arxiv.org/abs/2607.08734) (2026-07-09) The Illusion of Equivalency: Statistical Characterization of Quantization Effects in LLMs
- [2610.11245](https://arxiv.org/abs/2610.11245) (2026-10-08) Read What Matters: Query-Adaptive Quantization for KV Caches
- [2611.17526](https://arxiv.org/abs/2611.17526) (2026-11-12) User-Schedulable Approximations for Quantized Tensor Programs
- [2611.28171](https://arxiv.org/abs/2611.28171) (2026-11-20) RefineKV: Query-Adaptive KV Cache Compression via Attention-Error Bounds
- [2612.18060](https://arxiv.org/abs/2612.18060) (2026-12-11) Downshift: Dynamic KV Cache Quantization to Avoid Preemption in LLM Serving
- [cs/0701122](https://arxiv.org/abs/cs/0701122) (2007-01-19) Applications of Polyhedral Computations to the Analysis and Verification of Hardware and Software Systems
- [cs/0703073](https://arxiv.org/abs/cs/0703073) (2007-03-15) A New Numerical Abstract Domain Based on Difference-Bound Matrices

### 四、主枝 B · 密码学：零知识证明（ZKML）

- [2212.05428](https://arxiv.org/abs/2212.05428) (2022-12-11) ezDPS: An Efficient and Zero-Knowledge Machine Learning Inference Pipeline
- [2402.02675](https://arxiv.org/abs/2402.02675) (2024-02-05) Verifiable evaluations of machine learning models using zkSNARKs
- [2502.18535](https://arxiv.org/abs/2502.18535) (2025-02-25) A Survey of Zero-Knowledge Proof Based Verifiable Machine Learning
- [2510.06784](https://arxiv.org/abs/2510.06784) (2025-10-08) Bionetta: Efficient Client-Side Zero-Knowledge Machine Learning Proving
- [2510.21024](https://arxiv.org/abs/2510.21024) (2025-10-23) JSTprove: Pioneering Verifiable AI for a Trustless Future
- [2511.19902](https://arxiv.org/abs/2511.19902) (2025-11-25) Zero-Knowledge Proof Based Verifiable Inference of Models
- [2511.20621](https://arxiv.org/abs/2511.20621) (2025-11-25) DiFR: Inference Verification Despite Nondeterminism
- [2607.08095](https://arxiv.org/abs/2607.08095) (2026-07-09) zkComposer: Decomposing Proof Construction to Scale zkML
- [2611.39602](https://arxiv.org/abs/2611.39602) (2026-11-29) ZKCache: Cache Side-Channel Attacks on Zero-Knowledge Machine Learning Systems

### 四、主枝 B · 密码学：全同态加密（FHE）

- [2412.09642](https://arxiv.org/abs/2412.09642) (2024-12-09) A Practical Exercise in Adapting SIFT Using FHE Primitives
- [2508.11575](https://arxiv.org/abs/2508.11575) (2025-08-15) Activate Me!: Designing Efficient Activation Functions for Privacy-Preserving Machine Learning with Fully Homomorphic Encryption
- [2509.22857](https://arxiv.org/abs/2509.22857) (2025-09-26) PAPER: Privacy-Preserving Convolutional Neural Networks using Low-Degree Polynomial Approximations and Structural Optimizations on Leveled FHE
- [2604.04783](https://arxiv.org/abs/2604.04783) (2026-04-06) GPU Acceleration of TFHE-Based High-Precision Nonlinear Layers for Encrypted LLM Inference
- [2607.04819](https://arxiv.org/abs/2607.04819) (2026-07-06) Layer-Parallel Inference Reduces Encrypted Nonlinear Depth in Transformers
- [2607.15750](https://arxiv.org/abs/2607.15750) (2026-07-17) Ciphertext- and Polynomial-Level Optimization for Fully Homomorphic Encryption
- [2607.23478](https://arxiv.org/abs/2607.23478) (2026-07-26) ATLAS: Automated Approximation of Transformers for Efficient Homomorphic Inference in One Hour
- [2609.12378](https://arxiv.org/abs/2609.12378) (2026-09-11) An Open-Source End-to-End FHE Implementation for Privacy-Preserving Llama 3 8B Inference

### 四、主枝 C · 体系结构、RTL 与芯片（含 FP4/INT4 硬件格式）

- [1706.00504](https://arxiv.org/abs/1706.00504) (2017-06-01) Dynamic Stripes: Exploiting the Dynamic Precision Requirements of Activation Values in Neural Networks
- [1712.01507](https://arxiv.org/abs/1712.01507) (2017-12-05) Bit Fusion: Bit-Level Dynamically Composable Architecture for Accelerating Deep Neural Networks
- [2007.07759](https://arxiv.org/abs/2007.07759) (2020-07-15) Enabling Mixed-Precision Quantized Neural Networks in Extreme-Edge Devices
- [2011.13000](https://arxiv.org/abs/2011.13000) (2020-11-25) Ax-BxP: Approximate Blocked Computation for Precision-Reconfigurable Deep Neural Network Acceleration
- [2101.04354](https://arxiv.org/abs/2101.04354) (2021-01-12) Activation Density based Mixed-Precision Quantization for Energy Efficient Neural Networks
- [2103.04808](https://arxiv.org/abs/2103.04808) (2021-03-08) Scaling up HBM Efficiency of Top-K SpMV for Approximate Embedding Similarity on FPGAs
- [2108.04773](https://arxiv.org/abs/2108.04773) (2021-08-10) Taxonomy and Benchmarking of Precision-Scalable MAC Arrays Under Enhanced DNN Dataflow Representation
- [2108.11430](https://arxiv.org/abs/2108.11430) (2021-08-25) Towards Memory-Efficient Neural Networks via Multi-Level in situ Generation
- [2109.05223](https://arxiv.org/abs/2109.05223) (2021-09-11) 2-in-1 Accelerator: Enabling Random Precision Switch for Winning Both Adversarial Robustness and Efficiency
- [2209.12982](https://arxiv.org/abs/2209.12982) (2022-09-26) Going Further With Winograd Convolutions: Tap-Wise Quantization for Efficient Inference on 4x4 Tile
- [2306.16298](https://arxiv.org/abs/2306.16298) (2023-06-28) ReDy: A Novel ReRAM-centric Dynamic Quantization Approach for Energy-efficient CNN Inference
- [2307.09782](https://arxiv.org/abs/2307.09782) (2023-07-19) ZeroQuant-FP: A Leap Forward in LLMs Post-Training W4A8 Quantization Using Floating-Point Formats
- [2405.04532](https://arxiv.org/abs/2405.04532) (2024-05-07) QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving
- [2405.17849](https://arxiv.org/abs/2405.17849) (2024-05-28) I-LLM: Efficient Integer-Only Inference for Fully-Quantized Low-Bit Large Language Models
- [2407.11041](https://arxiv.org/abs/2407.11041) (2024-07-06) Integer-only Quantized Transformers for Embedded FPGA-based Time-series Forecasting in AIoT
- [2409.05227](https://arxiv.org/abs/2409.05227) (2024-09-08) BBS: Bi-directional Bit-level Sparsity for Deep Learning Acceleration
- [2409.17870](https://arxiv.org/abs/2409.17870) (2024-09-26) Efficient Arbitrary Precision Acceleration for Large Language Models on GPU Tensor Cores
- [2410.03294](https://arxiv.org/abs/2410.03294) (2024-10-04) Resource-aware Mixed-precision Quantization for Enhancing Deployability of Transformers for Time-series Forecasting on Embedded FPGAs
- [2410.12168](https://arxiv.org/abs/2410.12168) (2024-10-16) COMET: Towards Partical W4A4KV4 LLMs Serving
- [2411.05845](https://arxiv.org/abs/2411.05845) (2024-11-06) Neural Precision Polarization: Simplifying Neural Network Inference with Dual-Level Precision
- [2411.07762](https://arxiv.org/abs/2411.07762) (2024-11-12) ASER: Activation Smoothing and Error Reconstruction for Large Language Model Quantization
- [2411.11745](https://arxiv.org/abs/2411.11745) (2024-11-18) BitMoD: Bit-serial Mixture-of-Datatype LLM Acceleration
- [2411.15982](https://arxiv.org/abs/2411.15982) (2024-11-24) Anda: Unlocking Efficient LLM Inference with a Variable-Length Grouped Activation Data Format
- [2411.18065](https://arxiv.org/abs/2411.18065) (2024-11-27) FlexiBit: Fully Flexible Precision Bit-parallel Accelerator Architecture for Arbitrary Mixed Precision AI
- [2501.18861](https://arxiv.org/abs/2501.18861) (2025-01-31) QPRAC: Towards Secure and Practical PRAC-based Rowhammer Mitigation using Priority Queues
- [2502.15260](https://arxiv.org/abs/2502.15260) (2025-02-21) LightMamba: Efficient Mamba Acceleration on FPGA with Quantization and Hardware Co-design
- [2503.23817](https://arxiv.org/abs/2503.23817) (2025-03-31) MVDRAM: Enabling GeMV Execution in Unmodified DRAM for Low-Bit LLM Acceleration
- [2504.15377](https://arxiv.org/abs/2504.15377) (2025-04-21) SCALE-Sim v3: A modular cycle-accurate systolic accelerator simulator for end-to-end system analysis
- [2505.17662](https://arxiv.org/abs/2505.17662) (2025-05-23) Automating Versatile Time-Series Analysis with Tiny Transformers on Embedded FPGAs
- [2507.12444](https://arxiv.org/abs/2507.12444) (2025-07-16) BitWave: Exploiting Column-Based Bit-Level Sparsity for Deep Learning Acceleration
- [2508.02343](https://arxiv.org/abs/2508.02343) (2025-08-04) MicroMix: Efficient Mixed-Precision Quantization with Microscaling Formats for Large Language Models
- [2508.02977](https://arxiv.org/abs/2508.02977) (2025-08-05) Mamba-X: An End-to-End Vision Mamba Accelerator for Edge Computing Devices
- [2508.10370](https://arxiv.org/abs/2508.10370) (2025-08-14) eMamba: Efficient Acceleration Framework for Mamba Models in Edge Computing
- [2508.13905](https://arxiv.org/abs/2508.13905) (2025-08-19) Automated Energy-Aware Time-Series Model Deployment on Embedded FPGAs for Resilient Combined Sewer Overflow Management
- [2509.01229](https://arxiv.org/abs/2509.01229) (2025-09-01) LiquidGEMM: Hardware-Efficient W4A8 GEMM Kernel for High-Performance LLM Serving
- [2509.03377](https://arxiv.org/abs/2509.03377) (2025-09-03) TRACE: Unlocking Effective CXL Bandwidth via Lossless Compression and Precision Scaling
- [2509.23202](https://arxiv.org/abs/2509.23202) (2025-09-27) Bridging the Gap Between Promise and Performance for Microscaling FP4 Quantization
- [2510.10467](https://arxiv.org/abs/2510.10467) (2025-10-12) AnyBCQ: Hardware Efficient Flexible Binary-Coded Quantization for Multi-Precision LLMs
- [2511.04214](https://arxiv.org/abs/2511.04214) (2025-11-06) Block Rotation is All You Need for MXFP4 Quantization
- [2511.06313](https://arxiv.org/abs/2511.06313) (2025-11-09) Precision-Scalable Microscaling Datapaths with Optimized Reduction Tree for Efficient NPU Integration
- [2511.23203](https://arxiv.org/abs/2511.23203) (2025-11-28) GAVINA: flexible aggressive undervolting for bit-serial mixed-precision DNN acceleration
- [2512.07004](https://arxiv.org/abs/2512.07004) (2025-12-07) Accurate Models of NVIDIA Tensor Cores
- [2605.01935](https://arxiv.org/abs/2605.01935) (2026-05-03) ViM-Q: Scalable Algorithm-Hardware Co-Design for Vision Mamba Model Inference on FPGA
- [2606.26488](https://arxiv.org/abs/2606.26488) (2026-06-25) What Survives When You Compress a Recursive Reasoner for the Edge?
- [2606.27884](https://arxiv.org/abs/2606.27884) (2026-06-26) SEADA: An efficient methodology for optimizing mixed-precision DNNs on multi-precision spatial architectures
- [2607.19431](https://arxiv.org/abs/2607.19431) (2026-07-20) BRIM: Workload-Balanced Dual-Sided Bit-Serial Sparse Inference Accelerator
- [2608.11693](https://arxiv.org/abs/2608.11693) (2026-08-12) Spec Sheets Are Not Kernels: An ISA- and Source-Level Audit of INT8 Availability on NVIDIA Blackwell Ultra
- [2609.04724](https://arxiv.org/abs/2609.04724) (2026-09-04) FlexPosit: Tunable Fractional Precision for LLM Inference Accelerators
- [2609.17555](https://arxiv.org/abs/2609.17555) (2026-07-20) REQAP: Resilient Weight Packing and Quantization for Edge DNN Acceleration
- [2610.16261](https://arxiv.org/abs/2610.16261) (2026-10-12) Hardware-Friendly Token-Group Activation Quantization for Low-Bit Mamba Super-Resolution
- [2610.19645](https://arxiv.org/abs/2610.19645) (2026-10-14) MFSA: A Multi-Format Systolic Array with Native Micro Scaling Support
- [2610.41112](https://arxiv.org/abs/2610.41112) (2026-10-30) Calibration of Large Model Quantization based on HiFloat4 Format
- [2611.25971](https://arxiv.org/abs/2611.25971) (2026-11-19) Kameleo: In-Situ Activation-Precision Selection for Bit-Serial LLM Accelerators
- [2612.39491](https://arxiv.org/abs/2612.39491) (2026-12-23) TensorBridge: Bridging Microscaled FP4 Weights to FP8 Tensor Cores for LLM Serving

### 四、主枝 C · 高性能科学计算（FP64 仿真 / 迭代精化 / SR）

- [1307.8116](https://arxiv.org/abs/1307.8116) (2013-07-30) A new code for orbit analysis and Schwarzschild modelling of triaxial stellar systems
- [1904.11263](https://arxiv.org/abs/1904.11263) (2019-04-25) Stochastic rounding and reduced-precision fixed-point arithmetic for solving neural ordinary differential equations
- [2001.09208](https://arxiv.org/abs/2001.09208) (2020-01-24) A random-walk model for dark matter halo spins
- [2007.07539](https://arxiv.org/abs/2007.07539) (2020-07-15) Accelerating Geometric Multigrid Preconditioning with Half-Precision Arithmetic on GPUs
- [2107.06200](https://arxiv.org/abs/2107.06200) (2021-07-13) Multistage Mixed Precision Iterative Refinement
- [2201.09827](https://arxiv.org/abs/2201.09827) (2022-01-24) Mixed Precision GMRES-based Iterative Refinement with Recycling
- [2310.03675](https://arxiv.org/abs/2310.03675) (2023-10-05) Hadamard Domain Training with Integers for Class Incremental Quantized Learning
- [2310.06067](https://arxiv.org/abs/2310.06067) (2023-10-09) Data-Driven Modeling and Forecasting of Chaotic Dynamics on Inertial Manifolds Constructed as Spectral Submanifolds
- [2408.03069](https://arxiv.org/abs/2408.03069) (2024-08-06) Probabilistic error analysis of limited-precision stochastic rounding
- [2409.08335](https://arxiv.org/abs/2409.08335) (2024-09-12) Mixed precision iterative refinement for linear inverse problems
- [2502.20586](https://arxiv.org/abs/2502.20586) (2025-02-27) Training LLMs with MXFP4
- [2503.03038](https://arxiv.org/abs/2503.03038) (2025-03-04) Generative assimilation and prediction for weather and climate
- [2504.08009](https://arxiv.org/abs/2504.08009) (2025-04-10) Ozaki Scheme II: A GEMM-oriented emulation of floating-point matrix multiplication using an integer modular technique
- [2507.05664](https://arxiv.org/abs/2507.05664) (2025-07-08) PINNs Study for the Bekki-Nozaki Chaos in the Non-linear Schrödinger equation
- [2508.00441](https://arxiv.org/abs/2508.00441) (2025-08-01) DGEMM without FP64 Arithmetic - Using FP64 Emulation and FP8 Tensor Cores with Ozaki Scheme
- [2602.14450](https://arxiv.org/abs/2602.14450) (2026-02-16) Mixed precision solvers with half-precision floating point numbers for Lattice QCD on A64FX processor
- [2606.20195](https://arxiv.org/abs/2606.20195) (2026-06-18) On the Robustness of Sparse Randomized Sketching to FP16 Rounding on GPUs
- [2606.23698](https://arxiv.org/abs/2606.23698) (2026-05-28) FP8 is All You Need (Part 2): Full-FP64 3-D FFT on FP8-Generation Tensor CoresThe Integer-Epilogue Wall and the Minimal Hardware That Would Remove It
- [2606.28463](https://arxiv.org/abs/2606.28463) (2026-06-26) Limitations of Classical Force Fields for Metal Coordination Modes in Proteins: A Multilevel Study of Ca$^{2+}$ in Integrin $α_Vβ_3$
- [2607.12430](https://arxiv.org/abs/2607.12430) (2026-07-14) A mixed precision algorithm for the matrix square root
- [2608.06812](https://arxiv.org/abs/2608.06812) (2026-08-07) DGEMM with Ozaki Scheme I/II on FP4 Tensor Cores: A Base-13 E2M1 Limb Representation
- [2609.04663](https://arxiv.org/abs/2609.04663) (2026-09-04) BF16 Component-Product Emulation of FP32 and FP64 GEMM on Intel AMX
- [2610.00053](https://arxiv.org/abs/2610.00053) (2026-09-04) Format-Aware Fusion for Fast FP4 Pretraining
- [2610.10819](https://arxiv.org/abs/2610.10819) (2026-10-07) Analysis and Detection of Stagnation in Floating-Point Summation
- [2610.36587](https://arxiv.org/abs/2610.36587) (2026-10-27) Efficient Quantization Training with Stochastic Rounding via Structured Subspace Randomness
- [2611.13332](https://arxiv.org/abs/2611.13332) (2026-11-09) FP64 Performance and the Limits of Ozaki Emulation on HPC Systems
- [2611.33703](https://arxiv.org/abs/2611.33703) (2026-11-25) CAMPS: Composable Adapters for Mixed-Precision Solvers
- [2612.31671](https://arxiv.org/abs/2612.31671) (2026-12-18) Just Enough Accuracy for Iterative Refinement

### 四、主枝 D · 零浮点 / 低比特训练

- [2009.13108](https://arxiv.org/abs/2009.13108) (2020-09-28) NITI: Training Integer Neural Networks Using Integer-only Arithmetic
- [2305.14152](https://arxiv.org/abs/2305.14152) (2023-05-23) Memory-Efficient Fine-Tuning of Compressed Large Language Models via sub-4-bit Integer Quantization
- [2306.11987](https://arxiv.org/abs/2306.11987) (2023-06-21) Training Transformers with 4-bit Integers
- [2308.14352](https://arxiv.org/abs/2308.14352) (2023-08-28) EdgeMoE: Empowering Sparse Large Language Models on Mobile Devices
- [2309.01507](https://arxiv.org/abs/2309.01507) (2023-09-04) Memory Efficient Optimizers with 4-bit States
- [2312.07950](https://arxiv.org/abs/2312.07950) (2023-12-13) CBQ: Cross-Block Quantization for Large Language Models
- [2403.12422](https://arxiv.org/abs/2403.12422) (2024-03-19) Jetfire: Efficient and Accurate Transformer Pretraining with INT8 Data Flow and Per-Block Quantization
- [2405.17849](https://arxiv.org/abs/2405.17849) (2024-05-28) I-LLM: Efficient Integer-Only Inference for Fully-Quantized Low-Bit Large Language Models
- [2410.09426](https://arxiv.org/abs/2410.09426) (2024-10-12) FlatQuant: Flatness Matters for LLM Quantization
- [2411.01433](https://arxiv.org/abs/2411.01433) (2024-11-03) HOBBIT: A Mixed Precision Expert Offloading System for Fast MoE Inference
- [2412.04787](https://arxiv.org/abs/2412.04787) (2024-12-06) Direct Quantized Training of Language Models with Stochastic Rounding
- [2503.08040](https://arxiv.org/abs/2503.08040) (2025-03-11) Accurate INT8 Training Through Dynamic Block-Level Fallback
- [2503.10622](https://arxiv.org/abs/2503.10622) (2025-03-13) Transformers without Normalization
- [2504.14945](https://arxiv.org/abs/2504.14945) (2025-04-21) Learning to Reason under Off-Policy Guidance
- [2505.14669](https://arxiv.org/abs/2505.14669) (2025-05-20) Quartet: Native FP4 Training Can Be Optimal for Large Language Models
- [2505.20890](https://arxiv.org/abs/2505.20890) (2025-05-27) CoDA: Frequency-Asymmetric Co-Design for Adaptive Quantized Edge CNNs
- [2509.23202](https://arxiv.org/abs/2509.23202) (2025-09-27) Bridging the Gap Between Promise and Performance for Microscaling FP4 Quantization
- [2509.25149](https://arxiv.org/abs/2509.25149) (2025-09-29) Pretraining Large Language Models with NVFP4
- [2510.27527](https://arxiv.org/abs/2510.27527) (2025-10-31) TetraJet-v2: Accurate NVFP4 Training for Large Language Models with Oscillation Suppression and Outlier Control
- [2512.22219](https://arxiv.org/abs/2512.22219) (2025-12-22) MPK: A Compiler and Runtime for Mega-Kernelizing Tensor Programs
- [2601.14243](https://arxiv.org/abs/2601.14243) (2026-01-20) Jet-RL: Enabling On-Policy FP8 Reinforcement Learning with Unified Training and Rollout Precision Flow
- [2601.22813](https://arxiv.org/abs/2601.22813) (2026-01-30) Quartet II: Accurate LLM Pre-Training in NVFP4 by Improved Unbiased Gradient Estimation
- [2603.24840](https://arxiv.org/abs/2603.24840) (2026-03-25) Prune as You Generate: Online Rollout Pruning for Faster and Better RLVR
- [2605.11396](https://arxiv.org/abs/2605.11396) (2026-05-12) MuonQ: Enhancing Low-Bit Muon Quantization via Directional Fidelity Optimization
- [2605.17231](https://arxiv.org/abs/2605.17231) (2026-05-17) FishBack: Pullback Fisher Geometry for Optimal Activation Steering in Transformers
- [2605.17570](https://arxiv.org/abs/2605.17570) (2026-05-17) How Off-Policy Can GRPO Be? Mu-GRPO for Efficient LLM Reinforcement Learning
- [2606.14598](https://arxiv.org/abs/2606.14598) (2026-06-12) Realizing Native INT8 Compute for Diffusion Transformers on Consumer GPUs: A Fused INT8 GEMM Kernel for Ideogram 4.0
- [2606.20381](https://arxiv.org/abs/2606.20381) (2026-06-18) Rethinking Shrinkage Bias in LLM FP4 Pretraining: Geometric Origin, Systemic Impact, and UFP4 Recipe
- [2606.23406](https://arxiv.org/abs/2606.23406) (2026-06-22) HyperQuant: A Rate-Distortion-Optimal Quantization Pipeline for Large Language and Diffusion Models
- [2607.07494](https://arxiv.org/abs/2607.07494) (2026-07-08) GeoFP8: Geometry-Aware FP8 Gradient Compression for Distributed LLM Training
- [2608.09595](https://arxiv.org/abs/2608.09595) (2026-08-10) From Sweep to Seam: Interleaved Cross-Block Post-Training Quantization
- [2608.15369](https://arxiv.org/abs/2608.15369) (2026-08-15) AudioTQ: A Data-Oblivious 6-Bit CPU Audio Codec via Randomized Hadamard Rotation and Lloyd-Max Quantization
- [2609.04244](https://arxiv.org/abs/2609.04244) (2026-08-19) MonoMoE: An Efficient Fused Mega-kernel for Quantized MoE Decoding
- [2609.37717](https://arxiv.org/abs/2609.37717) (2026-09-29) Predictive Geometry of Hidden Trajectories in Transformers
- [2609.37868](https://arxiv.org/abs/2609.37868) (2026-09-29) Learning Beyond What You Sample: Off-Policy-Aware Cross-Model Trajectory Exchange for RLVR
- [2610.10630](https://arxiv.org/abs/2610.10630) (2026-10-07) Phase-HDC: Replacing Optimizer History with Gradient Thresholds in Discrete Phase Learning
- [2610.12444](https://arxiv.org/abs/2610.12444) (2026-10-08) Rounding in Preconditioner Space: Redesigning 4-bit AdamW Optimizer-State Quantization
- [2610.16298](https://arxiv.org/abs/2610.16298) (2026-10-12) Memory-Efficient Integer-Only Training of Deep Neural Networks
- [2610.18738](https://arxiv.org/abs/2610.18738) (2026-10-13) Enabling Token-wise Importance Sampling in Off-Policy RLVR with Proximal KL Regularization
- [2610.36587](https://arxiv.org/abs/2610.36587) (2026-10-27) Efficient Quantization Training with Stochastic Rounding via Structured Subspace Randomness
- [2610.36849](https://arxiv.org/abs/2610.36849) (2026-10-27) When All Rollouts Fail: Policy-Compatible Joint Decoding for Hard-Problem Reasoning
- [2611.08924](https://arxiv.org/abs/2611.08924) (2026-11-06) ResQAdam: Residual-Preserving Adaptive Optimization for Memory-Efficient Quantization Aware Training
- [2611.16502](https://arxiv.org/abs/2611.16502) (2026-11-12) SignRot: LLM Quantization with Massive Outlier-Aware Sign-Adjusted Rotation
- [2611.37472](https://arxiv.org/abs/2611.37472) (2026-11-27) Prompt Geometry: Pullback Fisher Metrics for LLM Interpretability
- [2611.41862](https://arxiv.org/abs/2611.41862) (2026-11-30) Sampler Replay: Train The Sampler Not The Trainer in Reinforcement Learning with Verifiable Rewards
- [2612.08976](https://arxiv.org/abs/2612.08976) (2026-12-05) Transport KL: Sampler-Side Regularization for Off-Policy Language Model Reinforcement Learning
- [2612.29311](https://arxiv.org/abs/2612.29311) (2026-12-17) ReAdam: Reformulating Adam for Low-bit Quantization

### 四、主枝 D · 训练优化器（OrthFisherE8M0SRAdamW 对照：Muon / Shampoo / K-FAC / Lion / 低精度优化器）

- [1808.10340](https://arxiv.org/abs/1808.10340) (2018-08-30) A Coordinate-Free Construction of Scalable Natural Gradient
- [2011.00573](https://arxiv.org/abs/2011.00573) (2020-11-01) Two-Level K-FAC Preconditioning for Deep Learning
- [2101.00218](https://arxiv.org/abs/2101.00218) (2021-01-01) An iterative K-FAC algorithm for Deep Learning
- [2202.12276](https://arxiv.org/abs/2202.12276) (2022-02-24) On the influence of stochastic roundoff errors and their bias on the convergence of the gradient descent method with low-precision floating-point computation
- [2312.00407](https://arxiv.org/abs/2312.00407) (2023-12-01) CoLLiE: Collaborative Training of Large Language Models in an Efficient Way
- [2409.11321](https://arxiv.org/abs/2409.11321) (2024-09-17) SOAP: Improving and Stabilizing Shampoo using Adam
- [2411.16085](https://arxiv.org/abs/2411.16085) (2024-11-25) Cautious Optimizers: Improving Training with One Line of Code
- [2412.10663](https://arxiv.org/abs/2412.10663) (2024-12-14) Memory-Efficient 4-bit Preconditioned Stochastic Optimization
- [2507.08472](https://arxiv.org/abs/2507.08472) (2025-07-11) Pre-Training LLMs on a budget: A comparison of three optimizers
- [2509.14562](https://arxiv.org/abs/2509.14562) (2025-09-18) LiMuon: Light and Fast Muon Optimizer for Large Models
- [2510.11168](https://arxiv.org/abs/2510.11168) (2025-10-13) ELMO: Efficiency via Low-precision and Peak Memory Optimization in Large Output Spaces
- [2601.14603](https://arxiv.org/abs/2601.14603) (2026-01-21) Variance-Adaptive Muon: Pre-Orthogonalization Variance Modulation for Efficient Language Model Pretraining
- [2602.01105](https://arxiv.org/abs/2602.01105) (2026-02-01) OLion: Approaching the Hadamard Ideal by Intersecting Spectral and $\ell_{\infty}$ Implicit Biases
- [2602.09006](https://arxiv.org/abs/2602.09006) (2026-02-09) ARO: A New Lens On Matrix Optimization For Large Models
- [2603.20527](https://arxiv.org/abs/2603.20527) (2026-03-20) RMNP: Row-Momentum Normalized Preconditioning for Scalable Matrix-Based Optimization
- [2605.04230](https://arxiv.org/abs/2605.04230) (2026-05-05) Layerwise LQR for Geometry-Aware Optimization of Deep Networks
- [2605.19282](https://arxiv.org/abs/2605.19282) (2026-05-19) Rethinking Muon Beyond Pretraining: Spectral Failures and High-Pass Remedies for VLA and RLVR
- [2606.00371](https://arxiv.org/abs/2606.00371) (2026-05-29) How Much Orthogonalization Does Muon Need?
- [2606.17526](https://arxiv.org/abs/2606.17526) (2026-06-16) MGUP: A Momentum-Gradient Alignment Update Policy for Stochastic Optimization
- [2606.21514](https://arxiv.org/abs/2606.21514) (2026-06-19) Towards Understanding the Power and Limits of the Muon Optimizer: A River-Valley Perspective
- [2606.23357](https://arxiv.org/abs/2606.23357) (2026-06-22) SOAP-Bubbles: Structured Weight Uncertainty for Neural Networks
- [2606.27153](https://arxiv.org/abs/2606.27153) (2026-06-25) DMuon: Efficient Distributed Muon Training with Near-Adam Overhead
- [2606.27216](https://arxiv.org/abs/2606.27216) (2026-06-25) Hierarchical Muon: Tiled Newton-Schulz Updates for Efficient Muon Optimization
- [2607.09800](https://arxiv.org/abs/2607.09800) (2026-07-09) Predicting Lost Updates Is Not Enough to Choose a Rounding Policy
- [2607.10611](https://arxiv.org/abs/2607.10611) (2026-07-12) M+Adam: Low-Precision Training via Additive-Multiplicative Optimization
- [2608.26288](https://arxiv.org/abs/2608.26288) (2026-08-26) Muon with Finite Newton-Schulz: The Smoothing Benefit in Nonsmooth Nonconvex Optimization
- [2610.03432](https://arxiv.org/abs/2610.03432) (2026-10-02) OptiSelect: How does the Optimizer Shape Data Curriculum?
- [2610.36587](https://arxiv.org/abs/2610.36587) (2026-10-27) Efficient Quantization Training with Stochastic Rounding via Structured Subspace Randomness
- [2610.41073](https://arxiv.org/abs/2610.41073) (2026-10-29) bf16 Rounding Silently Discards Most RL Policy Updates: A Hidden Training-Inference Mismatch and an Unbiased One-Line Fix
- [2611.13545](https://arxiv.org/abs/2611.13545) (2026-11-10) Closing the BF16-FP16 Convergence Speed Gap in RL Post-Training with Stochastic Rounding
- [2611.16905](https://arxiv.org/abs/2611.16905) (2026-11-12) Factored One-sided Adam-Moment for Practical and Scalable SOAP
- [2612.18371](https://arxiv.org/abs/2612.18371) (2026-12-11) Discrete Weight Updates for Extreme Low-Bit Training without Master Weights

### 四、主枝 D · 缩放律、知识容量与智能密度

- [2306.03078](https://arxiv.org/abs/2306.03078) (2023-06-05) SpQR: A Sparse-Quantized Representation for Near-Lossless LLM Weight Compression
- [2401.06118](https://arxiv.org/abs/2401.06118) (2024-01-11) Extreme Compression of Large Language Models via Additive Quantization
- [2405.05927](https://arxiv.org/abs/2405.05927) (2024-05-09) On the Effect of Geometry on Scaling Laws for a Class of Martensitic Phase Transformations
- [2405.14852](https://arxiv.org/abs/2405.14852) (2024-05-23) PV-Tuning: Beyond Straight-Through Estimation for Extreme LLM Compression
- [2411.04330](https://arxiv.org/abs/2411.04330) (2024-11-07) Scaling Laws for Precision
- [2411.10115](https://arxiv.org/abs/2411.10115) (2024-11-15) Memorization in Attention-only Transformers
- [2411.17691](https://arxiv.org/abs/2411.17691) (2024-11-26) Low-Bit Quantization Favors Undertrained LLMs: Scaling Laws for Quantized LLMs with 100T Training Tokens
- [2501.06218](https://arxiv.org/abs/2501.06218) (2025-01-06) Dissecting Bit-Level Scaling Laws in Quantizing Vision Generative Models
- [2502.08141](https://arxiv.org/abs/2502.08141) (2025-02-12) LowRA: Accurate and Efficient LoRA Fine-Tuning of LLMs under 2 Bits
- [2505.24832](https://arxiv.org/abs/2505.24832) (2025-05-30) How much do language models memorize?
- [2508.18609](https://arxiv.org/abs/2508.18609) (2025-08-26) Task-Stratified Knowledge Scaling Laws for Post-Training Quantized Large Language Models
- [2602.19241](https://arxiv.org/abs/2602.19241) (2026-02-22) Scaling Laws for Precision in High-Dimensional Linear Regression
- [2603.28765](https://arxiv.org/abs/2603.28765) (2026-03-30) Adaptive Block-Scaled Data Types
- [2609.35465](https://arxiv.org/abs/2609.35465) (2026-09-28) Tetra: Serving Leech-Lattice Quantized LLMs at 2.7 Bits per Parameter
- [2610.17637](https://arxiv.org/abs/2610.17637) (2026-10-13) Mixed Precision Scaling Laws for Quantized Pretraining
- [2612.05551](https://arxiv.org/abs/2612.05551) (2026-12-03) Bit-Aware Scaling Laws for Memory-Bounded Dense Retrieval

### 四、主枝 D · 世界模型 / JEPA 与惊奇门控 RL（第 19–20 篇）

- [2501.14622](https://arxiv.org/abs/2501.14622) (2025-01-24) ACT-JEPA: Novel Joint-Embedding Predictive Architecture for Efficient Policy Representation Learning
- [2602.11389](https://arxiv.org/abs/2602.11389) (2026-02-11) Causal-JEPA: Learning World Models through Object-Level Latent Masking
- [2603.02650](https://arxiv.org/abs/2603.02650) (2026-03-03) Improving Diffusion Planners by Self-Supervised Action Gating with Energies
- [2603.20521](https://arxiv.org/abs/2603.20521) (2026-03-20) Delightful Policy Gradient under Distributed Friction
- [2603.20526](https://arxiv.org/abs/2603.20526) (2026-03-20) Does This Gradient Spark Joy?
- [2606.19236](https://arxiv.org/abs/2606.19236) (2026-06-17) STARE: Surprisal-Guided Token-Level Advantage Reweighting for Policy Entropy Stability
- [2607.16858](https://arxiv.org/abs/2607.16858) (2026-07-18) Principled Direction-Free Intrinsic Motivation through Model-Free Epistemic Free-Energy Estimators
- [2608.18673](https://arxiv.org/abs/2608.18673) (2026-08-19) DynCur-Geo: Dynamic Curiosity Reward Shaping for Multimodal Active Geo-Localization
- [2608.29093](https://arxiv.org/abs/2608.29093) (2026-08-29) Titans-QFWP: A Regime-Aware Hybrid Quantum Fast Weight Programmer for Portfolio Optimization
- [2609.22674](https://arxiv.org/abs/2609.22674) (2026-09-19) Mask-Aware Execution for Efficient JEPA Training
- [2609.34085](https://arxiv.org/abs/2609.34085) (2026-09-28) AD-E2E-JEPA: A Joint-Embedding Predictive Architecture For End-to-End Autonomous Driving
- [2609.34375](https://arxiv.org/abs/2609.34375) (2026-09-28) LRC-JEPA: Disentangling Dynamics and Residual Context for Efficient World Models
- [2610.13353](https://arxiv.org/abs/2610.13353) (2026-10-09) EmoGavel: Grounding-Aware Reinforcement Learning with Verifiable Rewards for Multimodal Emotion Preference Learning
- [2611.10806](https://arxiv.org/abs/2611.10806) (2026-11-07) WARP-JEPA: World-Model-in-the-Loop Amortized Rollout Planning for Frozen Hierarchical Joint-Embedding Predictive Architectures
- [2611.25927](https://arxiv.org/abs/2611.25927) (2026-11-19) Fast-JEPA: Advancing the Success-Latency Frontier for Latent World Models
- [2612.29441](https://arxiv.org/abs/2612.29441) (2026-12-17) MEO-WM: Multi-view Efficiency-Oriented World Model for Better Zero-Shot Robotic Planning

### 今日智能规律：智能密度反幂律 / 单位参数智力上限 / 冷事实香农上界 / 压缩即智能 / 精度缩放律

- [2202.13529](https://arxiv.org/abs/2202.13529) (2022-02-28) KMIR: A Benchmark for Evaluating Knowledge Memorization, Identification and Reasoning Abilities of Language Models
- [2305.13673](https://arxiv.org/abs/2305.13673) (2023-05-23) Physics of Language Models: Part 1, Learning Hierarchical Language Structures
- [2305.14152](https://arxiv.org/abs/2305.14152) (2023-05-23) Memory-Efficient Fine-Tuning of Compressed Large Language Models via sub-4-bit Integer Quantization
- [2306.10933](https://arxiv.org/abs/2306.10933) (2023-06-19) Towards Open-World Recommendation with Knowledge Augmentation from Large Language Models
- [2309.14316](https://arxiv.org/abs/2309.14316) (2023-09-25) Physics of Language Models: Part 3.1, Knowledge Storage and Extraction
- [2309.14402](https://arxiv.org/abs/2309.14402) (2023-09-25) Physics of Language Models: Part 3.2, Knowledge Manipulation
- [2310.05177](https://arxiv.org/abs/2310.05177) (2023-10-08) Do Large Language Models Know about Facts?
- [2402.16902](https://arxiv.org/abs/2402.16902) (2024-02-24) PRoLoRA: Partial Rotation Empowers More Parameter-Efficient LoRA
- [2404.03623](https://arxiv.org/abs/2404.03623) (2024-04-04) Unveiling LLMs: The Evolution of Latent Representations in a Dynamic Knowledge Graph
- [2404.05405](https://arxiv.org/abs/2404.05405) (2024-04-08) Physics of Language Models: Part 3.3, Knowledge Capacity Scaling Laws
- [2404.09937](https://arxiv.org/abs/2404.09937) (2024-04-15) Compression Represents Intelligence Linearly
- [2407.20311](https://arxiv.org/abs/2407.20311) (2024-07-29) Physics of Language Models: Part 2.1, Grade-School Math and the Hidden Reasoning Process
- [2408.12188](https://arxiv.org/abs/2408.12188) (2024-08-22) Reasoning Factual Knowledge in Structured Data with Large Language Models
- [2409.00119](https://arxiv.org/abs/2409.00119) (2024-08-28) 3-in-1: 2D Rotary Adaptation for Efficient Finetuning, Efficient Batching and Composability
- [2409.19390](https://arxiv.org/abs/2409.19390) (2024-09-28) Efficient Federated Intrusion Detection in 5G ecosystem using optimized BERT-based model
- [2410.06722](https://arxiv.org/abs/2410.06722) (2024-10-09) Scaling Laws For Mixed Quantization
- [2410.07168](https://arxiv.org/abs/2410.07168) (2024-10-09) Sylber: Syllabic Embedding Representation of Speech from Raw Audio
- [2410.12119](https://arxiv.org/abs/2410.12119) (2024-10-15) Scaling Laws for Post Training Quantized Large Language Models
- [2411.04330](https://arxiv.org/abs/2411.04330) (2024-11-07) Scaling Laws for Precision
- [2411.08278](https://arxiv.org/abs/2411.08278) (2024-11-13) Knowledge Bases in Support of Large Language Models for Processing Web News
- [2412.04315](https://arxiv.org/abs/2412.04315) (2024-12-05) Densing Law of LLMs
- [2501.02423](https://arxiv.org/abs/2501.02423) (2025-01-05) Scaling Laws for Floating Point Quantization Training
- [2502.01524](https://arxiv.org/abs/2502.01524) (2025-02-03) Efficiently Integrate Large Language Models with Visual Perception: A Survey from the Training Paradigm Perspective
- [2504.04151](https://arxiv.org/abs/2504.04151) (2025-04-05) STEP: Staged Parameter-Efficient Pre-training for Large Language Models
- [2505.11441](https://arxiv.org/abs/2505.11441) (2025-05-16) Is Compression Really Linear with Code Intelligence?
- [2505.13963](https://arxiv.org/abs/2505.13963) (2025-05-20) Through a Compressed Lens: Investigating The Impact of Quantization on Factual Knowledge Recall
- [2505.14669](https://arxiv.org/abs/2505.14669) (2025-05-20) Quartet: Native FP4 Training Can Be Optimal for Large Language Models
- [2505.15065](https://arxiv.org/abs/2505.15065) (2025-05-21) The Pursuit of Empathy: Evaluating Small Language Models for PTSD Dialogue Support
- [2506.04374](https://arxiv.org/abs/2506.04374) (2025-06-04) A Statistical Physics of Language Model Reasoning
- [2506.08669](https://arxiv.org/abs/2506.08669) (2025-06-10) Enhancing Reasoning Capabilities of Small Language Models with Blueprints and Prompt Template Search
- [2507.19909](https://arxiv.org/abs/2507.19909) (2025-07-26) The Impact of Fine-tuning Large Language Models on Automated Program Repair
- [2508.19667](https://arxiv.org/abs/2508.19667) (2025-08-27) Survey of Specialized Large Language Model
- [2510.00490](https://arxiv.org/abs/2510.00490) (2025-10-01) Has the Two-Decade-Old Prophecy Come True? Artificial Bad Intelligence Triggered by Merely a Single-Bit Flip in Large Language Models
- [2512.13292](https://arxiv.org/abs/2512.13292) (2025-12-15) Information-Theoretic Limits of Integrated Sensing and Communication with Finite Learning Capacity
- [2512.17351](https://arxiv.org/abs/2512.17351) (2025-12-19) Physics of Language Models: Part 4.1, Architecture Design and the Magic of Canon Layers
- [2602.14236](https://arxiv.org/abs/2602.14236) (2026-02-15) Dual-Signal Adaptive KV-Cache Optimization for Long-Form Video Understanding in Vision-Language Models
- [2602.19241](https://arxiv.org/abs/2602.19241) (2026-02-22) Scaling Laws for Precision in High-Dimensional Linear Regression
- [2603.13644](https://arxiv.org/abs/2603.13644) (2026-03-13) StatePlane: A Cognitive State Plane for Long-Horizon AI Systems Under Bounded Context
- [2603.23516](https://arxiv.org/abs/2603.23516) (2026-03-06) MSA: Memory Sparse Attention for Efficient End-to-End Memory Model Scaling to 100M Tokens
- [2604.17827](https://arxiv.org/abs/2604.17827) (2026-04-20) Local-First Intelligence via Proactive SLM Collaborating with Feedback-Providing LLM
- [2604.24432](https://arxiv.org/abs/2604.24432) (2026-04-27) Kwai Summary Attention Technical Report
- [2604.24827](https://arxiv.org/abs/2604.24827) (2026-04-27) Incompressible Knowledge Probes: Estimating Black-Box LLM Parameter Counts via Factual Capacity
- [2605.29223](https://arxiv.org/abs/2605.29223) (2026-05-28) Inferring the Size of Large Language Models From Popular Text Memorization
- [2608.05956](https://arxiv.org/abs/2608.05956) (2026-08-06) Certifying Collective Reasoning in Multi-Agent Systems via Koopman Spectral Analysis
- [2608.18581](https://arxiv.org/abs/2608.18581) (2026-08-19) From Storage to Access: Verifiable Activation of Parametric Knowledge in LLMs via Explicit Priming and Implicit Reasoning
- [2610.17637](https://arxiv.org/abs/2610.17637) (2026-10-13) Mixed Precision Scaling Laws for Quantized Pretraining
- [2610.35164](https://arxiv.org/abs/2610.35164) (2026-10-26) Accelerating SO(2)-Equivariant Materials Models through Low-Precision Emulation
- [2611.17918](https://arxiv.org/abs/2611.17918) (2026-11-13) Condensing Law of Security Information
- [2611.40586](https://arxiv.org/abs/2611.40586) (2026-11-30) SelfQuant: How Language Models Quantize Themselves Under a Fixed Memory Budget

### 五、5.1-① Fisher 非加性 / 跨层与层内耦合（PTQ 理论）

- [1001.2423](https://arxiv.org/abs/1001.2423) (2010-01-14) The Electroweak Model based on the Nonlinearly realized Gauge Group. Theoretical Foundations and Phenomenological Prospects
- [2009.13108](https://arxiv.org/abs/2009.13108) (2020-09-28) NITI: Training Integer Neural Networks Using Integer-only Arithmetic
- [2102.05426](https://arxiv.org/abs/2102.05426) (2021-02-10) BRECQ: Pushing the Limit of Post-Training Quantization by Block Reconstruction
- [2306.04879](https://arxiv.org/abs/2306.04879) (2023-06-08) Augmenting Hessians with Inter-Layer Dependencies for Mixed-Precision Post-Training Quantization
- [2306.12929](https://arxiv.org/abs/2306.12929) (2023-06-22) Quantizable Transformers: Removing Outliers by Helping Attention Heads Do Nothing
- [2308.14352](https://arxiv.org/abs/2308.14352) (2023-08-28) EdgeMoE: Empowering Sparse Large Language Models on Mobile Devices
- [2309.11531](https://arxiv.org/abs/2309.11531) (2023-09-20) EPTQ: Enhanced Post-Training Quantization via Hessian-guided Network-wise Optimization
- [2312.07950](https://arxiv.org/abs/2312.07950) (2023-12-13) CBQ: Cross-Block Quantization for Large Language Models
- [2402.08958](https://arxiv.org/abs/2402.08958) (2024-02-14) Towards Next-Level Post-Training Quantization of Hyper-Scale Transformers
- [2402.10517](https://arxiv.org/abs/2402.10517) (2024-02-16) Any-Precision LLM: Low-Cost Deployment of Multiple, Different-Sized LLMs
- [2405.17849](https://arxiv.org/abs/2405.17849) (2024-05-28) I-LLM: Efficient Integer-Only Inference for Fully-Quantized Low-Bit Large Language Models
- [2406.11022](https://arxiv.org/abs/2406.11022) (2024-06-16) Outlier Reduction with Gated Attention for Improved Post-training Quantization in Large Sequence-to-sequence Speech Foundation Models
- [2406.13474](https://arxiv.org/abs/2406.13474) (2024-06-19) BoA: Attention-aware Post-training Quantization without Backpropagation
- [2408.08437](https://arxiv.org/abs/2408.08437) (2024-08-15) PQV-Mobile: A Combined Pruning and Quantization Toolkit to Optimize Vision Transformers for Mobile Applications
- [2411.01433](https://arxiv.org/abs/2411.01433) (2024-11-03) HOBBIT: A Mixed Precision Expert Offloading System for Fast MoE Inference
- [2412.04787](https://arxiv.org/abs/2412.04787) (2024-12-06) Direct Quantized Training of Language Models with Stochastic Rounding
- [2502.20566](https://arxiv.org/abs/2502.20566) (2025-02-27) Stochastic Rounding for LLM Training: Theory and Practice
- [2503.01901](https://arxiv.org/abs/2503.01901) (2025-02-28) Identifying Sensitive Weights via Post-quantization Integral
- [2504.04781](https://arxiv.org/abs/2504.04781) (2025-04-07) OCC-MLLM-CoT-Alpha: Towards Multi-stage Occlusion Recognition Based on Large Language Models via 3D-Aware Supervision and Chain-of-Thoughts Guidance ⚠
- [2506.11543](https://arxiv.org/abs/2506.11543) (2025-06-13) FIMA-Q: Post-Training Quantization for Vision Transformers by Fisher Information Matrix Approximation
- [2507.11017](https://arxiv.org/abs/2507.11017) (2025-07-15) First-Order Error Matters: Accurate Compensation for Quantized Large Language Models
- [2508.12094](https://arxiv.org/abs/2508.12094) (2025-08-16) Error Propagation Mechanisms and Compensation Strategies for Quantized Diffusion
- [2509.10334](https://arxiv.org/abs/2509.10334) (2025-09-12) I-Segmenter: Integer-Only Vision Transformer for Efficient Semantic Segmentation
- [2510.09017](https://arxiv.org/abs/2510.09017) (2025-10-10) Value-State Gated Attention for Mitigating Extreme-Token Phenomena in Transformers
- [2511.07370](https://arxiv.org/abs/2511.07370) (2025-11-10) Orbital Characterization of a Newly Discovered Small Satellite Around Quaoar ⚠
- [2511.15369](https://arxiv.org/abs/2511.15369) (2025-11-19) IPTQ-ViT: Post-Training Quantization of Non-linear Functions for Integer-only Vision Transformers
- [2512.22219](https://arxiv.org/abs/2512.22219) (2025-12-22) MPK: A Compiler and Runtime for Mega-Kernelizing Tensor Programs
- [2602.02047](https://arxiv.org/abs/2602.02047) (2026-02-02) Dissecting Outlier Dynamics in LLM NVFP4 Pretraining
- [2603.08747](https://arxiv.org/abs/2603.08747) (2026-03-05) Diagnosing FP4 inference: a layer-wise and block-wise sensitivity analysis of NVFP4 and MXFP4
- [2604.19241](https://arxiv.org/abs/2604.19241) (2026-04-21) UniEP: Unified Expert-Parallel MoE MegaKernel for LLM Training
- [2605.11581](https://arxiv.org/abs/2605.11581) (2026-05-12) Ada-MK: Adaptive MegaKernel Optimization via Automated DAG-based Search for LLM Inference
- [2605.15572](https://arxiv.org/abs/2605.15572) (2026-05-15) Measuring Maximum Activations in Open Large Language Models
- [2605.17231](https://arxiv.org/abs/2605.17231) (2026-05-17) FishBack: Pullback Fisher Geometry for Optimal Activation Steering in Transformers
- [2607.03652](https://arxiv.org/abs/2607.03652) (2026-07-04) ELiTeFormer: An Efficient Transformer for FPGAs
- [2607.07964](https://arxiv.org/abs/2607.07964) (2026-07-08) KronQ: LLM Quantization via Kronecker-Factored Hessian
- [2607.27591](https://arxiv.org/abs/2607.27591) (2026-07-30) Prox: Training-Free FFN Activation Sparsity via Approximate Intermediate-Channel Salience in LLMs
- [2608.09595](https://arxiv.org/abs/2608.09595) (2026-08-10) From Sweep to Seam: Interleaved Cross-Block Post-Training Quantization
- [2609.00049](https://arxiv.org/abs/2609.00049) (2026-08-30) REAL-Q: E2E LLM Quantization via Dynamic Gradient Descent
- [2609.02451](https://arxiv.org/abs/2609.02451) (2026-09-02) Scalable Kronecker-Fisher Approximation: Efficient Hessian Analysis for Billion-Parameter Language Models Compression
- [2609.04098](https://arxiv.org/abs/2609.04098) (2026-09-03) Why Gated DeltaNet Survives 4-Bit Quantization: NVFP4 W4A4 for the Recurrent Half of a Hybrid 27B LLM
- [2609.04244](https://arxiv.org/abs/2609.04244) (2026-08-19) MonoMoE: An Efficient Fused Mega-kernel for Quantized MoE Decoding
- [2609.21483](https://arxiv.org/abs/2609.21483) (2026-09-18) Weave: Fine-Grained Dynamic SM Scheduling in an MoE Megakernel for Compute-Communication Overlap
- [2609.34564](https://arxiv.org/abs/2609.34564) (2026-09-28) GLF-Q: Global-Local Feature-based Quantization for Vision Transformers
- [2609.34680](https://arxiv.org/abs/2609.34680) (2026-09-28) QuantForge: Discovering Residual Decompositions for MXFP4 Post-Training Quantization
- [2609.36070](https://arxiv.org/abs/2609.36070) (2026-09-28) Mixture-of-Kittens: MoE Megakernel for NVL72s
- [2609.37717](https://arxiv.org/abs/2609.37717) (2026-09-29) Predictive Geometry of Hidden Trajectories in Transformers
- [2610.00671](https://arxiv.org/abs/2610.00671) (2026-09-30) MegaFlux: Skew-Resilient MoE Megakernels via Pipelined Expert Replication
- [2610.09969](https://arxiv.org/abs/2610.09969) (2026-10-07) TR-PTQ: High-Accuracy Integer-Only Transformer Post Training Quantization via Taylor Region Reformulation
- [2610.16298](https://arxiv.org/abs/2610.16298) (2026-10-12) Memory-Efficient Integer-Only Training of Deep Neural Networks
- [2610.36587](https://arxiv.org/abs/2610.36587) (2026-10-27) Efficient Quantization Training with Stochastic Rounding via Structured Subspace Randomness
- [2611.00495](https://arxiv.org/abs/2611.00495) (2026-10-31) Understanding GPU Megakernels: Why Residency Can Mislead
- [2611.27765](https://arxiv.org/abs/2611.27765) (2026-11-20) Weave: Routing-Adaptive Runtime Warp Scheduling for MoE Megakernels
- [2611.37472](https://arxiv.org/abs/2611.37472) (2026-11-27) Prompt Geometry: Pullback Fisher Metrics for LLM Interpretability
- [2612.10105](https://arxiv.org/abs/2612.10105) (2026-12-06) GALA: Global Amortized Latent Attention for KV Cache Compression
- [2612.11219](https://arxiv.org/abs/2612.11219) (2026-12-07) Extension properties of solutions to the Helmholtz equation in $\mathbb{R}^3$ and approximation by rescaled toral eigenfunctions ⚠

### 五、5.1-③ E8 / 格向量量化

- [2307.13304](https://arxiv.org/abs/2307.13304) (2023-07-25) QuIP: 2-Bit Quantization of Large Language Models With Guarantees
- [2402.04396](https://arxiv.org/abs/2402.04396) (2024-02-06) QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks
- [2410.16926](https://arxiv.org/abs/2410.16926) (2024-10-22) Pyramid Vector Quantization for LLMs
- [2502.09720](https://arxiv.org/abs/2502.09720) (2025-02-13) NestQuant: Nested Lattice Quantization for Matrix Products and LLMs
- [2603.11021](https://arxiv.org/abs/2603.11021) (2026-03-11) Leech Lattice Vector Quantization for Efficient LLM Compression
- [2606.10520](https://arxiv.org/abs/2606.10520) (2026-06-09) UniSVQ: 2-bit Unified Scalar-Vector Quantization
- [2606.23406](https://arxiv.org/abs/2606.23406) (2026-06-22) HyperQuant: A Rate-Distortion-Optimal Quantization Pipeline for Large Language and Diffusion Models
- [2610.15384](https://arxiv.org/abs/2610.15384) (2026-10-11) E8 Lattice Key Quantization for Low-Bit KV-Cache Compression
- [2610.27699](https://arxiv.org/abs/2610.27699) (2026-10-20) E8-QAT: Efficient 2-Bit Quantization-Aware Training with Implicit Lattice Codebooks
- [2611.22721](https://arxiv.org/abs/2611.22721) (2026-11-17) HADVQ: Hessian Aware Directional Vector Quantization

### 五、5.1-④ 纯整数非线性与全栈纯整数推理

- [1905.05702](https://arxiv.org/abs/1905.05702) (2019-05-14) Sparse Sequence-to-Sequence Models
- [1909.00015](https://arxiv.org/abs/1909.00015) (2019-08-30) Adaptively Sparse Transformers
- [2004.02644](https://arxiv.org/abs/2004.02644) (2020-04-06) Sparse Text Generation
- [2006.07214](https://arxiv.org/abs/2006.07214) (2020-06-12) Sparse and Continuous Attention Mechanisms
- [2101.01321](https://arxiv.org/abs/2101.01321) (2021-01-05) I-BERT: Integer-only BERT Quantization
- [2108.01988](https://arxiv.org/abs/2108.01988) (2021-08-04) Sparse Continuous Distributions and Fenchel-Young Losses
- [2207.01405](https://arxiv.org/abs/2207.01405) (2022-07-04) I-ViT: Integer-only Quantization for Efficient Vision Transformer Inference
- [2402.10517](https://arxiv.org/abs/2402.10517) (2024-02-16) Any-Precision LLM: Low-Cost Deployment of Multiple, Different-Sized LLMs
- [2405.17849](https://arxiv.org/abs/2405.17849) (2024-05-28) I-LLM: Efficient Integer-Only Inference for Fully-Quantized Low-Bit Large Language Models
- [2411.17847](https://arxiv.org/abs/2411.17847) (2024-11-26) SoftmAP: Software-Hardware Co-design for Integer-Only Softmax on Associative Processors
- [2502.12082](https://arxiv.org/abs/2502.12082) (2025-02-17) AdaSplash: Adaptive Sparse Flash Attention
- [2502.20566](https://arxiv.org/abs/2502.20566) (2025-02-27) Stochastic Rounding for LLM Training: Theory and Practice
- [2504.04781](https://arxiv.org/abs/2504.04781) (2025-04-07) OCC-MLLM-CoT-Alpha: Towards Multi-stage Occlusion Recognition Based on Large Language Models via 3D-Aware Supervision and Chain-of-Thoughts Guidance ⚠
- [2505.14201](https://arxiv.org/abs/2505.14201) (2025-05-20) FLASH-D: FlashAttention with Hidden Softmax Division
- [2506.11543](https://arxiv.org/abs/2506.11543) (2025-06-13) FIMA-Q: Post-Training Quantization for Vision Transformers by Fisher Information Matrix Approximation
- [2506.16640](https://arxiv.org/abs/2506.16640) (2025-06-19) Long-Context Generalization with Sparse Attention
- [2508.12094](https://arxiv.org/abs/2508.12094) (2025-08-16) Error Propagation Mechanisms and Compensation Strategies for Quantized Diffusion
- [2509.10334](https://arxiv.org/abs/2509.10334) (2025-09-12) I-Segmenter: Integer-Only Vision Transformer for Efficient Semantic Segmentation
- [2511.07370](https://arxiv.org/abs/2511.07370) (2025-11-10) Orbital Characterization of a Newly Discovered Small Satellite Around Quaoar ⚠
- [2511.15369](https://arxiv.org/abs/2511.15369) (2025-11-19) IPTQ-ViT: Post-Training Quantization of Non-linear Functions for Integer-only Vision Transformers
- [2511.21513](https://arxiv.org/abs/2511.21513) (2025-11-26) IntAttention: A Fully Integer Attention Pipeline for Efficient Edge Inference
- [2601.22766](https://arxiv.org/abs/2601.22766) (2026-01-30) Sparse Attention as Compact Kernel Regression
- [2602.02047](https://arxiv.org/abs/2602.02047) (2026-02-02) Dissecting Outlier Dynamics in LLM NVFP4 Pretraining
- [2604.02292](https://arxiv.org/abs/2604.02292) (2026-04-02) Taming the Exponential: A Fast Softmax Surrogate for Integer-Native Edge Inference
- [2604.19241](https://arxiv.org/abs/2604.19241) (2026-04-21) UniEP: Unified Expert-Parallel MoE MegaKernel for LLM Training
- [2604.25306](https://arxiv.org/abs/2604.25306) (2026-04-28) QFlash: Bridging Quantization and Memory Efficiency in Vision Transformer Attention
- [2605.11581](https://arxiv.org/abs/2605.11581) (2026-05-12) Ada-MK: Adaptive MegaKernel Optimization via Automated DAG-based Search for LLM Inference
- [2605.15572](https://arxiv.org/abs/2605.15572) (2026-05-15) Measuring Maximum Activations in Open Large Language Models
- [2607.01798](https://arxiv.org/abs/2607.01798) (2026-07-02) Approximate Attention Weighting for Sustainable FPGA-Based Vision Transformer Inference
- [2607.24981](https://arxiv.org/abs/2607.24981) (2026-07-27) Enabling Fully Integer-Only Inference for Lightweight Detection Transformers
- [2607.27591](https://arxiv.org/abs/2607.27591) (2026-07-30) Prox: Training-Free FFN Activation Sparsity via Approximate Intermediate-Channel Salience in LLMs
- [2609.00049](https://arxiv.org/abs/2609.00049) (2026-08-30) REAL-Q: E2E LLM Quantization via Dynamic Gradient Descent
- [2609.09721](https://arxiv.org/abs/2609.09721) (2026-09-09) EFQ-Softmax: Exp-Free Quantization for Softmax
- [2609.21483](https://arxiv.org/abs/2609.21483) (2026-09-18) Weave: Fine-Grained Dynamic SM Scheduling in an MoE Megakernel for Compute-Communication Overlap
- [2609.34680](https://arxiv.org/abs/2609.34680) (2026-09-28) QuantForge: Discovering Residual Decompositions for MXFP4 Post-Training Quantization
- [2609.36070](https://arxiv.org/abs/2609.36070) (2026-09-28) Mixture-of-Kittens: MoE Megakernel for NVL72s
- [2610.00671](https://arxiv.org/abs/2610.00671) (2026-09-30) MegaFlux: Skew-Resilient MoE Megakernels via Pipelined Expert Replication
- [2610.09969](https://arxiv.org/abs/2610.09969) (2026-10-07) TR-PTQ: High-Accuracy Integer-Only Transformer Post Training Quantization via Taylor Region Reformulation
- [2610.16298](https://arxiv.org/abs/2610.16298) (2026-10-12) Memory-Efficient Integer-Only Training of Deep Neural Networks
- [2611.00495](https://arxiv.org/abs/2611.00495) (2026-10-31) Understanding GPU Megakernels: Why Residency Can Mislead
- [2611.07496](https://arxiv.org/abs/2611.07496) (2026-11-05) ZYFA: Speed and Accuracy of FP8 FlashAttention on AMD CDNA4
- [2611.27765](https://arxiv.org/abs/2611.27765) (2026-11-20) Weave: Routing-Adaptive Runtime Warp Scheduling for MoE Megakernels
- [2612.00943](https://arxiv.org/abs/2612.00943) (2026-12-01) Spike and Stop Early: Neuromorphic-Friendly End-to-End Driving with Risk-Aware Adaptive Ticks
- [2612.11219](https://arxiv.org/abs/2612.11219) (2026-12-07) Extension properties of solutions to the Helmholtz equation in $\mathbb{R}^3$ and approximation by rescaled toral eigenfunctions ⚠

### 五、5.1-⑤ UCMC-Ω + 外置 KV 新架构（IntRLS L1 状态 + 位平面 L2 外置 KV / 线性注意力召回 / 混合记忆 / 去归一化）

- [2203.07239](https://arxiv.org/abs/2203.07239) (2022-03-14) TransCAM: Transformer Attention-based CAM Refinement for Weakly Supervised Semantic Segmentation
- [2305.18281](https://arxiv.org/abs/2305.18281) (2023-05-29) HyperConformer: Multi-head HyperMixer for Efficient Speech Recognition
- [2309.14758](https://arxiv.org/abs/2309.14758) (2023-09-26) Exploring RWKV for Memory Efficient and Low Latency Streaming ASR
- [2310.10537](https://arxiv.org/abs/2310.10537) (2023-10-16) Microscaling Data Formats for Deep Learning
- [2312.04927](https://arxiv.org/abs/2312.04927) (2023-12-08) Zoology: Measuring and Improving Recall in Efficient Language Models
- [2312.12456](https://arxiv.org/abs/2312.12456) (2023-12-16) PowerInfer: Fast Large Language Model Serving with a Consumer-grade GPU
- [2403.19887](https://arxiv.org/abs/2403.19887) (2024-03-28) Jamba: A Hybrid Transformer-Mamba Language Model
- [2404.07143](https://arxiv.org/abs/2404.07143) (2024-04-10) Leave No Context Behind: Efficient Infinite Context Transformers with Infini-attention
- [2406.06484](https://arxiv.org/abs/2406.06484) (2024-06-10) Parallelizing Linear Transformers with the Delta Rule over Sequence Length
- [2407.09577](https://arxiv.org/abs/2407.09577) (2024-07-12) FlashNorm: Fast Normalization for Transformers
- [2408.12570](https://arxiv.org/abs/2408.12570) (2024-08-22) Jamba-1.5: Hybrid Transformer-Mamba Models at Scale
- [2411.03493](https://arxiv.org/abs/2411.03493) (2024-11-05) LASER: Attention with Exponential Transformation
- [2411.13676](https://arxiv.org/abs/2411.13676) (2024-11-20) Hymba: A Hybrid-head Architecture for Small Language Models
- [2412.09764](https://arxiv.org/abs/2412.09764) (2024-12-12) Memory Layers at Scale
- [2501.00663](https://arxiv.org/abs/2501.00663) (2024-12-31) Titans: Learning to Memorize at Test Time
- [2502.00158](https://arxiv.org/abs/2502.00158) (2025-01-31) Resolving Editing-Unlearning Conflicts: A Knowledge Codebook Framework for Large Language Model Updating
- [2502.15260](https://arxiv.org/abs/2502.15260) (2025-02-21) LightMamba: Efficient Mamba Acceleration on FPGA with Quantization and Hardware Co-design
- [2502.16963](https://arxiv.org/abs/2502.16963) (2025-02-24) Make LLM Inference Affordable to Everyone: Augmenting GPU Memory with NDP-DIMM
- [2503.10622](https://arxiv.org/abs/2503.10622) (2025-03-13) Transformers without Normalization
- [2508.02977](https://arxiv.org/abs/2508.02977) (2025-08-05) Mamba-X: An End-to-End Vision Mamba Accelerator for Edge Computing Devices
- [2508.08289](https://arxiv.org/abs/2508.08289) (2025-08-05) Attention as Conditioning: What Classical Learning Theory Predicts About Linear Transformers
- [2508.10370](https://arxiv.org/abs/2508.10370) (2025-08-14) eMamba: Efficient Acceleration Framework for Mamba Models in Edge Computing
- [2511.13644](https://arxiv.org/abs/2511.13644) (2025-11-17) CacheFlow: Compressive Streaming Memory for Efficient Long-Form Video Understanding
- [2512.10938](https://arxiv.org/abs/2512.10938) (2025-12-11) Stronger Normalization-Free Transformers
- [2512.23852](https://arxiv.org/abs/2512.23852) (2025-12-29) Trellis: Learning to Compress Key-Value Memory in Attention Models
- [2512.23862](https://arxiv.org/abs/2512.23862) (2025-12-29) Probing the Limits of Compressive Memory: A Study of Infini-Attention in Small-Scale Pretraining
- [2604.05248](https://arxiv.org/abs/2604.05248) (2026-04-06) Improving Sparse Memory Finetuning
- [2604.11890](https://arxiv.org/abs/2604.11890) (2026-04-13) Subcritical Signal Propagation at Initialization in Normalization-Free Transformers
- [2604.19021](https://arxiv.org/abs/2604.19021) (2026-04-21) FG$^2$-GDN: Enhancing Long-Context Gated Delta Networks with Doubly Fine-Grained Control
- [2604.21100](https://arxiv.org/abs/2604.21100) (2026-04-22) Preconditioned DeltaNet: Curvature-aware Sequence Modeling for Linear Recurrences
- [2605.01935](https://arxiv.org/abs/2605.01935) (2026-05-03) ViM-Q: Scalable Algorithm-Hardware Co-Design for Vision Mamba Model Inference on FPGA
- [2605.14047](https://arxiv.org/abs/2605.14047) (2026-05-13) Evolving Layer-Specific Scalar Functions for Hardware-Aware Transformer Adaptation
- [2606.03463](https://arxiv.org/abs/2606.03463) (2026-06-02) DMF: A Deterministic Memory Framework for Conversational AI Agents
- [2606.20381](https://arxiv.org/abs/2606.20381) (2026-06-18) Rethinking Shrinkage Bias in LLM FP4 Pretraining: Geometric Origin, Systemic Impact, and UFP4 Recipe
- [2606.26488](https://arxiv.org/abs/2606.26488) (2026-06-25) What Survives When You Compress a Recursive Reasoner for the Edge?
- [2607.02303](https://arxiv.org/abs/2607.02303) (2026-07-02) A Hippocampus for Linear Attention: An Exact Memory for What the Recurrent State Forgets
- [2607.24788](https://arxiv.org/abs/2607.24788) (2026-06-26) GLIDE: Guided Layerwise Hybrid Attention for Efficient LLM Inference
- [2608.02032](https://arxiv.org/abs/2608.02032) (2026-08-03) DART: Decoded Attention over Recurrent States for Efficient Long-Context Sequence Modeling
- [2609.07816](https://arxiv.org/abs/2609.07816) (2026-09-07) Kalman Delta Networks: Uncertainty-aware Associative Memory
- [2609.08659](https://arxiv.org/abs/2609.08659) (2026-09-08) TriCCOT: Tri-part Convolutional Conformal Transformer for Onboard Space Object Detection
- [2610.10114](https://arxiv.org/abs/2610.10114) (2026-10-07) Mechanics of Long-Context Hybrid Models Part 1.1: From Hybrid Attention to Hybrid Position
- [2610.15185](https://arxiv.org/abs/2610.15185) (2026-10-10) DeltaNet-PC: Test-Time Memory Without Backpropagation Through Time
- [2610.16261](https://arxiv.org/abs/2610.16261) (2026-10-12) Hardware-Friendly Token-Group Activation Quantization for Low-Bit Mamba Super-Resolution
- [2610.26834](https://arxiv.org/abs/2610.26834) (2026-10-19) Kronecker Delta Rule for Long Context Linear Attention
- [2610.36668](https://arxiv.org/abs/2610.36668) (2026-10-27) A Quantitative Approach to Asch Conformity in Frontier Large Language Models
- [2610.37779](https://arxiv.org/abs/2610.37779) (2026-10-27) Selective and Hybrid-State Communication for Latent Multi-Agent Systems
- [2611.34985](https://arxiv.org/abs/2611.34985) (2026-10-28) Interference-Aware DeltaNet for Streaming Data
- [2612.18111](https://arxiv.org/abs/2612.18111) (2026-12-11) Gordian: Cutting the Knot to Upcycle Transformers into Position-Free Long-Context Hybrids

### 五、5.1-⑤ 存量 RoPE 模型的长上下文 KV 选择

- [2502.12665](https://arxiv.org/abs/2502.12665) (2025-02-18) A$^2$ATS: Retrieval-Based KV Cache Reduction via Windowed Rotary Position Embedding and Query-Aware Vector Quantization
- [2503.01586](https://arxiv.org/abs/2503.01586) (2025-03-03) EliteKV: Scalable KV Cache Compression via RoPE Frequency Selection and Joint Low-Rank Projection
- [2506.18879](https://arxiv.org/abs/2506.18879) (2025-06-23) CommVQ: Commutative Vector Quantization for KV Cache Compression
- [2512.15550](https://arxiv.org/abs/2512.15550) (2025-12-17) CTkvr: KV Cache Retrieval for Long-Context LLMs via Centroid then Token Indexing
- [2602.02599](https://arxiv.org/abs/2602.02599) (2026-02-01) RAP: KV-Cache Compression via RoPE-Aligned Pruning
- [2610.02953](https://arxiv.org/abs/2610.02953) (2026-10-02) SlimKV: Joint Token-Feature KV Cache Compression with Reconstruction-Free Beacon Attention
- [2610.28385](https://arxiv.org/abs/2610.28385) (2026-10-20) RACE: RoPE-Aligned Attention Compression Based on Query-Key Activation Energies
- [2612.22714](https://arxiv.org/abs/2612.22714) (2026-12-14) DEFECT: Query-Calibrated Mixed-Precision KV Cache Compression for Long-Context LLM Serving

### 无损整合多模型并以统一方式推理（模型合并 / 异构知识融合 / 词表迁移 / 统一 IR / 架构转换）

- [2304.05973](https://arxiv.org/abs/2304.05973) (2023-04-12) HiPrompt: Few-Shot Biomedical Knowledge Fusion via Hierarchy-Oriented Prompting
- [2401.10491](https://arxiv.org/abs/2401.10491) (2024-01-19) Knowledge Fusion of Large Language Models
- [2404.05188](https://arxiv.org/abs/2404.05188) (2024-04-08) Have You Merged My Model? On The Robustness of Large Language Model IP Protection Methods Against Model Merging
- [2404.12715](https://arxiv.org/abs/2404.12715) (2024-04-19) Ensemble Learning for Heterogeneous Large Language Models with Deep Parallel Collaboration
- [2404.15247](https://arxiv.org/abs/2404.15247) (2024-04-23) XFT: Unlocking the Power of Code Instruction Tuning by Simply Merging Upcycled Mixture-of-Experts
- [2407.19807](https://arxiv.org/abs/2407.19807) (2024-07-29) Cool-Fusion: Fuse Large Language Models without Training
- [2408.07990](https://arxiv.org/abs/2408.07990) (2024-08-15) FuseChat: Knowledge Fusion of Chat Models
- [2408.09568](https://arxiv.org/abs/2408.09568) (2024-08-18) MergeRepair: An Exploratory Study on Merging Task-Specific Adapters in Code LLMs for Automated Program Repair
- [2410.01610](https://arxiv.org/abs/2410.01610) (2024-10-02) Upcycling Instruction Tuning from Dense to Mixture-of-Experts via Parameter Merging
- [2410.08371](https://arxiv.org/abs/2410.08371) (2024-10-10) Merging in a Bottle: Differentiable Adaptive Merging (DAM) and the Path from Averaging to Automation
- [2410.13699](https://arxiv.org/abs/2410.13699) (2024-10-17) Unconstrained Model Merging for Enhanced LLM Reasoning
- [2502.03009](https://arxiv.org/abs/2502.03009) (2025-02-05) Scaling Laws for Upcycling Mixture-of-Experts Language Models
- [2502.15434](https://arxiv.org/abs/2502.15434) (2025-02-21) Mixup Model Merge: Enhancing Model Merging Performance through Randomized Linear Interpolation
- [2503.13505](https://arxiv.org/abs/2503.13505) (2025-03-13) Ensemble Learning for Large Language Models in Text and Code Generation: A Survey
- [2503.20083](https://arxiv.org/abs/2503.20083) (2025-03-25) Universal Cross-Tokenizer Distillation via Approximate Likelihood Matching
- [2505.03780](https://arxiv.org/abs/2505.03780) (2025-04-30) GPU Performance Portability needs Autotuning
- [2505.18502](https://arxiv.org/abs/2505.18502) (2025-05-24) Knowledge Fusion of Large Language Models Via Modular SkillPacks
- [2506.06607](https://arxiv.org/abs/2506.06607) (2025-06-07) Training-Free Tokenizer Transplantation via Orthogonal Matching Pursuit
- [2508.03148](https://arxiv.org/abs/2508.03148) (2025-08-05) Frontier: Simulating the Next Generation of LLM Inference Systems
- [2508.19268](https://arxiv.org/abs/2508.19268) (2025-08-22) MultiPL-MoE: Multi-Programming-Lingual Extension of Large Language Models through Hybrid Mixture-of-Experts
- [2509.09848](https://arxiv.org/abs/2509.09848) (2025-09-11) Towards an AI-based knowledge assistant for goat farmers based on Retrieval-Augmented Generation
- [2509.16443](https://arxiv.org/abs/2509.16443) (2025-09-19) LightCode: Compiling LLM Inference for Photonic-Electronic Systems
- [2510.01185](https://arxiv.org/abs/2510.01185) (2025-10-01) Dirichlet-Prior Shaping: Guiding Expert Specialization in Upcycled MoEs
- [2511.02451](https://arxiv.org/abs/2511.02451) (2025-11-04) Merging Continual Pretraining Models for Domain-Specialized LLMs: A Case Study in Finance
- [2511.11581](https://arxiv.org/abs/2511.11581) (2025-10-07) The Anatomy of a Triton Attention Kernel
- [2511.21703](https://arxiv.org/abs/2511.21703) (2025-11-16) Evaluating Embedding Generalization: How LLMs, LoRA, and SLERP Shape Representational Geometry
- [2601.11865](https://arxiv.org/abs/2601.11865) (2026-01-17) CTPD: Cross Tokenizer Preference Distillation
- [2603.04743](https://arxiv.org/abs/2603.04743) (2026-03-05) DARE: Aligning LLM Agents with the R Statistical Ecosystem via Distribution-Aware Retrieval
- [2604.24715](https://arxiv.org/abs/2604.24715) (2026-04-27) Long-Context Aware Upcycling: A New Frontier for Hybrid LLM Scaling
- [2605.13429](https://arxiv.org/abs/2605.13429) (2026-05-13) TokAlign++: Advancing Vocabulary Adaptation via Better Token Alignment
- [2605.26496](https://arxiv.org/abs/2605.26496) (2026-05-26) Dense2MoE: Pushing the Pareto Frontier of On-Device LLMs via Unified Pruning and Upcycling
- [2606.09456](https://arxiv.org/abs/2606.09456) (2026-06-08) Breaking the Tokenizer Barrier: On-Policy Distillation across Model Families
- [2608.18733](https://arxiv.org/abs/2608.18733) (2026-08-19) Flama: a Python framework for development and deployment of production-ready APIs, machine learning, and LLM services
- [2608.29662](https://arxiv.org/abs/2608.29662) (2026-08-30) ACTD: Anchor-Based Cross-Tokenizer Distillation with Residual Regularization
- [2611.06513](https://arxiv.org/abs/2611.06513) (2026-11-04) HELIX: HEterogeneous LLM Inference with FleXible and Fine-Grained Partitioning
- [2611.08508](https://arxiv.org/abs/2611.08508) (2026-09-20) MeshRT: Compile-Time Governed Wafer-Scale Runtime for Low-Latency High-Throughput Inference
- [2612.16905](https://arxiv.org/abs/2612.16905) (2026-12-10) Improved Cross Tokenizer Distillation via Sequence Alignment Maximization
- [2612.18111](https://arxiv.org/abs/2612.18111) (2026-12-11) Gordian: Cutting the Knot to Upcycle Transformers into Position-Free Long-Context Hybrids
- [2612.28156](https://arxiv.org/abs/2612.28156) (2026-12-17) IMPACT: Importance-Aware Prefix Alignment for Cross-Tokenizer Knowledge Distillation
- [2612.36251](https://arxiv.org/abs/2612.36251) (2026-12-22) LLM-PTP: A Transparent and Adaptive GPU+PIM Co-Design for LLM Inference

### 仓库既有引用（docs/代码中已出现的 arXiv 编号）

- [2306.11975](https://arxiv.org/abs/2306.11975) (2023-06-21) DGEMM on Integer Matrix Multiplication Unit
- [2407.09141](https://arxiv.org/abs/2407.09141) (2024-07-12) Accuracy is Not All You Need
- [2603.11021](https://arxiv.org/abs/2603.11021) (2026-03-11) Leech Lattice Vector Quantization for Efficient LLM Compression
- [2604.13440](https://arxiv.org/abs/2604.13440) (2026-04-15) A KL Lens on Quantization: Fast, Forward-Only Sensitivity for Mixed-Precision SSM-Transformer Models
- [2605.06675](https://arxiv.org/abs/2605.06675) (2026-04-22) RateQuant: Optimal Mixed-Precision KV Cache Quantization via Rate-Distortion Theory
- [2606.00206](https://arxiv.org/abs/2606.00206) (2026-05-29) Quantized Reasoning Models Think They Need to Think Longer, but They Do Not
- [2606.17781](https://arxiv.org/abs/2606.17781) (2026-06-16) MIVE: A Minimalist Integer Vector Engine for Softmax LayerNorm and RMSNorm Acceleration
- [2607.01478](https://arxiv.org/abs/2607.01478) (2026-07-01) Boundary-Aware Quantization: Finite-Scale Decision Geometry of Neural Classifiers
- [2607.04422](https://arxiv.org/abs/2607.04422) (2026-07-05) Full-Stack FP4: Stable LLM Pretraining with Quantized Projections, Optimizers, and Attention
- [2608.13756](https://arxiv.org/abs/2608.13756) (2026-08-13) The Integer Alibi: Localizing Cross-Kernel Divergence in INT8-Quantized LLM Inference
- [2609.25916](https://arxiv.org/abs/2609.25916) (2026-09-22) Beyond Scalar Sensitivity: Activation-Aware Mixed-Precision LLM Quantization with Cross-Layer Refinement
- [2610.02713](https://arxiv.org/abs/2610.02713) (2026-10-02) WakeKV: Reactive, Reversible KV Residency for Heads That Change Their Minds
- [2610.15384](https://arxiv.org/abs/2610.15384) (2026-10-11) E8 Lattice Key Quantization for Low-Bit KV-Cache Compression
- [2610.27699](https://arxiv.org/abs/2610.27699) (2026-10-20) E8-QAT: Efficient 2-Bit Quantization-Aware Training with Implicit Lattice Codebooks
- [2611.21584](https://arxiv.org/abs/2611.21584) (2026-11-16) CertiSum: Bitwise-Identical MXFP4 Training Across Platforms and Parallelism Layouts
- [2612.08359](https://arxiv.org/abs/2612.08359) (2026-12-04) Canonifier: Byzantine Fault-Tolerant, Deterministic LLM Inference Across Heterogeneous GPUs
- [2612.11575](https://arxiv.org/abs/2612.11575) (2026-12-07) SamePath: Full-Stack Deterministic LLM Inference Across GPU Generations and Vendors
- [2612.14014](https://arxiv.org/abs/2612.14014) (2026-12-08) BitExact LLM: Cross-Hardware Bit-Identical BF16 Inference with Cryptographic Execution Receipts
- [2612.34098](https://arxiv.org/abs/2612.34098) (2026-12-21) INT4 Is All You Need: A Unified Theory of Computing

## 已执行查询清单

- `prior_art_exact.json` [L1-T2, A-serving, D-train, S5-crosslayer] (14 条)：`id_list: 2605.17231,2609.37717,2611.37472,2512.22219,2609.04244,2405.17849,2009.13108,2412.04787,2610.16298,2610.36587,2312.07950,2608.09595,2411.01433,2308.14352`
- `theory_taylor_quant.json` [S5-crosslayer, L1-T2] (5 条)：`abs:quantization AND abs:Taylor AND (abs:KL OR abs:divergence OR abs:Hessian) AND (abs:transformer OR abs:LLM)`
- `theory_swiglu_attn.json` [S5-crosslayer] (10 条)：`abs:quantization AND (abs:SwiGLU OR abs:"gating") AND abs:attention AND (abs:LLM OR abs:transformer)`
- `claim_check_ids.json` [A-KV, A-serving] (7 条)：`id_list: 2402.10925,2405.04532,2402.02750,2401.18079,2402.18096,2310.19102,2411.07240`
- `claim_kv_mixed.json` [A-KV] (6 条)：`abs:"KV cache" AND (abs:"mixed-precision" OR abs:"mixed precision") AND abs:quantization AND abs:importance`
- `claim_batchinv.json` [L0-I] (6 条)：`(abs:"batch invariant" OR abs:"batch-invariant" OR abs:nondeterminism) AND (abs:LLM OR abs:inference) AND (abs:reinforcement OR abs:RL OR abs:deterministic)`
- `claim_w4a8.json` [A-serving, C-arch] (6 条)：`(abs:W4A8 OR abs:"INT8 tensor core") AND (abs:serving OR abs:"large batch") AND abs:LLM`
- `claim_anyprec.json` [L0-II] (2 条)：`ti:"Any-Precision LLM"`
- `hw_fp4_vs_int4.json` [L1-T1, C-arch] (6 条)：`(abs:MXFP4 OR abs:NVFP4 OR abs:FP4) AND (abs:INT4 OR abs:INT8) AND (abs:area OR abs:energy OR abs:hardware OR abs:accelerator) AND abs:LLM`
- `hw_bitserial_llm.json` [C-arch] (6 条)：`(abs:"bit-plane" OR abs:"bit-serial" OR abs:"integer-only") AND (abs:accelerator OR abs:ASIC OR abs:hardware) AND (abs:transformer OR abs:LLM)`
- `ucmc_hadamard_asic.json` [L0-II, D-train] (6 条)：`(abs:Hadamard OR abs:butterfly) AND (abs:INT4 OR abs:quantization) AND (abs:systolic OR abs:accelerator OR abs:ASIC) AND (abs:LLM OR abs:transformer)`
- `ucmc_linear_asic.json` [C-arch, S5-mem] (6 条)：`(abs:"linear attention" OR abs:"state space" OR abs:Mamba OR abs:DeltaNet) AND (abs:INT4 OR abs:"integer-only" OR abs:quantized) AND (abs:accelerator OR abs:ASIC OR abs:hardware)`
- `ucmc_conformal.json` [S5-mem] (6 条)：`abs:conformal AND (abs:mixer OR abs:attention) AND (abs:transformer OR abs:LLM OR abs:hardware)`
- `ucmc_nonorm.json` [S5-mem] (5 条)：`(abs:"without normalization" OR abs:"DyT" OR abs:"no LayerNorm") AND (abs:transformer OR abs:LLM) AND (abs:tanh OR abs:hardware OR abs:quantization)`
- `ucmc_shift_attn.json` [C-arch] (0 条)：`(abs:RetNet OR abs:RWKV OR abs:"linear attention") AND (abs:"shift-only" OR abs:"multiplier-free" OR abs:"integer-only" OR abs:"zero floating") AND (abs:hardware OR abs:accelerator OR abs:ASIC) [0 hits]`
- `ucmc_ufp4_dyt.json` [D-train, S5-mem] (2 条)：`id_list: 2606.20381,2503.10622`
- `pos_zoology.json` [S5-mem] (1 条)：`ti:Zoology AND ti:recall`
- `pos_nvfp4train.json` [D-train, L1-T1] (1 条)：`ti:"Pretraining Large Language Models with NVFP4"`
- `pos_quartet.json` [D-train, L1-T1] (1 条)：`ti:Quartet AND abs:FP4 AND abs:training`
- `det_3dgs.json` [A-3DGS] (8 条)：`(abs:"Gaussian Splatting") AND (abs:progressive OR abs:"level of detail" OR abs:layered OR abs:scalable) AND (abs:compression OR abs:streaming OR abs:bitstream)`
- `det_ids.json` [L0-II, A-serving, S5-mem] (3 条)：`id_list: 2312.12456,2310.10537,2412.09764`
- `det_hotcold.json` [A-serving, S5-mem] (5 条)：`(abs:"hot neurons" OR abs:"cold neurons" OR abs:"memory layer" OR abs:"knowledge storage") AND (abs:offload OR abs:CPU OR abs:sparse OR abs:"product key") AND abs:LLM`
- `d2_matq.json` [L0-II] (2 条)：`ti:"Matryoshka Quantization"`
- `d2_fovea.json` [A-XR] (6 条)：`(abs:foveated OR abs:"eye tracking" OR abs:gaze) AND (abs:"Gaussian Splatting" OR abs:rendering OR abs:streaming) AND (abs:VR OR abs:"virtual reality")`
- `d2_bitplane.json` [A-net, L0-II] (3 条)：`(abs:"bit-plane" OR abs:bitplane) AND (abs:progressive OR abs:embedded OR abs:scalable) AND (abs:weights OR abs:"neural network" OR abs:LLM) AND (abs:compression OR abs:transmission)`
- `d2_lossless.json` [B-OS] (6 条)：`(abs:lossless) AND (abs:compression) AND (abs:LLM OR abs:"model weights") AND (abs:BF16 OR abs:exponent OR abs:entropy OR abs:Huffman)`
- `app_repro_chaos.json` [C-HPC] (6 条)：`(abs:reproducible OR abs:"bit-identical" OR abs:"bit-reproducible") AND (abs:chaotic OR abs:climate OR abs:"molecular dynamics" OR abs:"N-body" OR abs:BLAS) AND (abs:"fixed-point" OR abs:integer OR abs:Kulisch OR abs:accumulator OR abs:Ozaki) [no relevant hits]`
- `app_ozaki_int8.json` [C-HPC] (6 条)：`(abs:"Ozaki" OR abs:"INT8 Tensor Core") AND (abs:FP64 OR abs:"scientific computing" OR abs:"emulation" OR abs:GEMM)`
- `app_zkml_llm.json` [B-ZK, L0-I] (1 条)：`(abs:zkML OR abs:"verifiable inference") AND (abs:"fixed-point" OR abs:"integer-only" OR abs:quantization) AND abs:LLM`
- `early_urllib_refetch.json` [A-serving, S5-nonlin, S5-crosslayer] (22 条)：`id_list re-fetch of hits first seen via raw arXiv API / web-search summaries`
- `mem_hybrid.json` [S5-mem] (8 条)：`(abs:"compressive memory" OR abs:"long-term memory" OR abs:hybrid) AND (abs:"linear attention" OR abs:recurrent OR abs:"state space") AND (abs:"KV cache" OR abs:"local attention" OR abs:"sliding window") AND abs:"language model"`
- `mem_named.json` [S5-mem] (6 条)：`ti:"Infini-attention" OR ti:"Titans: Learning to Memorize" OR ti:Jamba OR ti:Hymba`
- `repo_cited_ids.json` [REPO] (19 条)：`id_list: every arXiv ID cited in repo docs/code not otherwise archived`
- `arxiv_pl_core.json` [B-PL] (4 条)：`(ti:NumFuzz OR ti:"Numerical Fuzz" OR (ti:Bean AND abs:"backward error") OR (au:Darulova AND (ti:Daisy OR ti:Rosa OR abs:"fixed-point")) OR ti:FPTaylor OR ti:Precimonious)`
- `arxiv_pl_more.json` [B-PL] (3 条)：`(ti:"Sound Mixed Fixed-Point" OR ti:"A2Q:" OR ti:QEBVerif OR ti:CertQuant OR ti:POPiX)`
- `arxiv_kv_more.json` [A-KV] (2 条)：`(ti:ReadKV OR ti:RefineKV OR (ti:Downshift AND abs:KV))`
- `arxiv_extra_ids.json` [L1-T3, B-PL] (3 条)：`id_list: 2501.14598,2611.17526,2607.08734`
- `arxiv_kv_pl_verify.json` [A-KV, B-PL] (5 条)：`id_list: 2610.11245,2611.28171,2612.18060,2405.04612,2501.14550`
- `arxiv_quip_sharp.json` [S5-E8, L0-II] (2 条)：`id_list: 2402.04396,2307.13304 (filtered from arxiv_extra_lookup.json)`
- `readme_00.json` [L0-I] (8 条)：`(abs:reproducible OR abs:"exact") AND (abs:summation OR abs:accumulation OR abs:reduction) AND (abs:"floating-point" OR abs:superaccumulator OR abs:Kulisch)`
- `readme_01.json` [L0-I] (8 条)：`(abs:deterministic OR abs:"bitwise reproducible") AND (abs:GPU) AND (abs:training OR abs:"deep learning") AND (abs:reduction OR abs:nondeterminism)`
- `readme_02.json` [L0-II] (8 条)：`(abs:Hadamard OR abs:rotation) AND abs:outlier AND abs:quantization AND (abs:LLM OR abs:"large language")`
- `readme_03.json` [L0-II] (8 条)：`(abs:"block floating point" OR abs:"shared exponent" OR abs:microscaling) AND (abs:"deep learning" OR abs:"neural network" OR abs:LLM)`
- `readme_04.json` [L1-T1] (8 条)：`(abs:INT4 OR abs:"integer") AND (abs:FP4 OR abs:"floating-point") AND abs:"4-bit" AND (abs:comparison OR abs:study OR abs:format) AND abs:quantization`
- `readme_05.json` [L1-T2] (8 条)：`(abs:Fisher OR abs:Hessian) AND (abs:"mixed-precision" OR abs:"bit allocation" OR abs:"bit-width") AND abs:quantization`
- `readme_06.json` [L1-T2] (8 条)：`(abs:"rate-distortion" OR abs:"water-filling" OR abs:"reverse water") AND abs:quantization AND (abs:"neural network" OR abs:LLM OR abs:weights)`
- `readme_07.json` [L1-T3] (8 条)：`(abs:flips OR abs:agreement OR abs:"answer changes" OR abs:"prediction flip") AND abs:quantization AND (abs:LLM OR abs:"language model")`
- `readme_08.json` [L1-T3] (8 条)：`abs:quantization AND (abs:reasoning OR abs:"chain-of-thought" OR abs:"long generation") AND (abs:degrad* OR abs:inflat* OR abs:error)`
- `readme_09.json` [A-serving] (8 条)：`(abs:"weight-only" OR abs:W4A16 OR abs:Marlin) AND abs:kernel AND (abs:LLM OR abs:inference)`
- `readme_10.json` [A-KV] (8 条)：`(abs:"KV cache") AND (abs:eviction OR abs:"token importance" OR abs:"heavy hitter" OR abs:compression) AND abs:LLM`
- `readme_11.json` [A-KV] (8 条)：`(abs:"KV cache") AND (abs:budget OR abs:knapsack OR abs:allocation OR abs:"layer-wise") AND (abs:LLM OR abs:"long context")`
- `readme_12.json` [A-net] (8 条)：`(abs:progressive OR abs:"bit-plane" OR abs:scalable) AND (abs:transmission OR abs:streaming OR abs:download) AND (abs:"neural network" OR abs:"model weights" OR abs:LLM)`
- `readme_13.json` [A-net] (8 条)：`(abs:"all-to-all" OR abs:allreduce OR abs:"reduce-scatter" OR abs:collective) AND (abs:quantiz* OR abs:compression OR abs:"low-precision") AND (abs:LLM OR abs:MoE OR abs:training)`
- `readme_14.json` [A-net] (8 条)：`(abs:"unequal error protection" OR abs:"priority encoding transmission" OR abs:"erasure code" OR abs:"forward error correction") AND (abs:progressive OR abs:layered OR abs:"neural network" OR abs:video)`
- `readme_15.json` [A-net] (8 条)：`(abs:"packet loss" OR abs:lossy) AND (abs:transmission OR abs:network) AND (abs:"neural network" OR abs:"split inference" OR abs:"model weights" OR abs:LLM)`
- `readme_16.json` [A-ANN] (8 条)：`(abs:"vector search" OR abs:"nearest neighbor" OR abs:ANN) AND (abs:quantization OR abs:RaBitQ OR abs:"bit-plane") AND (abs:bound OR abs:pruning OR abs:"error bound")`
- `readme_17.json` [A-3DGS] (8 条)：`(abs:"Gaussian Splatting") AND (abs:quantization OR abs:compression) AND (abs:"hash grid" OR abs:anchor OR abs:entropy OR abs:codebook)`
- `readme_18.json` [A-XR] (8 条)：`(abs:VR OR abs:"virtual reality" OR abs:XR) AND (abs:wireless OR abs:streaming) AND (abs:"packet loss" OR abs:latency OR abs:deadline)`
- `readme_19.json` [B-OS] (8 条)：`(abs:"cold start" OR abs:"model loading" OR abs:"virtual memory" OR abs:paging) AND (abs:LLM OR abs:"GPU memory") AND (abs:serving OR abs:inference)`
- `readme_20.json` [B-PL] (8 条)：`(abs:"type system" OR abs:"refinement type" OR abs:"static analysis") AND (abs:"fixed-point" OR abs:precision OR abs:overflow) AND (abs:numerical OR abs:quantiz*)`
- `readme_21.json` [B-ZK] (8 条)：`(abs:"zero-knowledge" OR abs:zkSNARK OR abs:zkML) AND (abs:"neural network" OR abs:LLM OR abs:inference)`
- `readme_22.json` [B-FHE] (8 条)：`(abs:"homomorphic encryption" OR abs:CKKS OR abs:FHE) AND (abs:"neural network" OR abs:transformer OR abs:LLM) AND (abs:depth OR abs:polynomial OR abs:approximation)`
- `readme_23.json` [C-arch] (8 条)：`(abs:composable OR abs:"bit-level" OR abs:"precision-scalable" OR abs:"bit fusion") AND (abs:MAC OR abs:multiplier OR abs:accelerator) AND (abs:"mixed-precision" OR abs:"variable precision")`
- `readme_24.json` [C-arch] (6 条)：`(abs:"integer-only" OR abs:"FPU-free" OR abs:"without floating") AND (abs:accelerator OR abs:ASIC OR abs:FPGA) AND (abs:transformer OR abs:softmax OR abs:LLM)`
- `readme_25.json` [C-HPC] (8 条)：`(abs:"iterative refinement") AND (abs:"mixed precision" OR abs:"low precision" OR abs:"tensor core") AND (abs:"linear system" OR abs:FP64 OR abs:solver)`
- `readme_26.json` [C-HPC] (8 条)：`(abs:"stochastic rounding") AND (abs:"numerical linear algebra" OR abs:"error analysis" OR abs:"matrix multiplication" OR abs:ODE)`
- `readme_27.json` [D-train] (8 条)：`(abs:INT8 OR abs:FP8) AND (abs:pretraining OR abs:"training") AND (abs:transformer OR abs:LLM) AND (abs:"data flow" OR abs:"end-to-end" OR abs:"fully quantized")`
- `readme_28.json` [D-train] (8 条)：`(abs:"optimizer state" OR abs:"8-bit Adam" OR abs:"4-bit optimizer") AND (abs:quantiz* OR abs:"low-bit")`
- `readme_29.json` [D-scale] (8 条)：`(abs:"knowledge capacity" OR abs:"bits per parameter" OR abs:"memorization capacity") AND (abs:"language model" OR abs:scaling)`
- `readme_30.json` [D-scale] (8 条)：`(abs:"scaling law" OR abs:"scaling laws") AND (abs:quantization OR abs:precision OR abs:"low-bit")`
- `readme_31.json` [S5-E8] (8 条)：`(abs:E8 OR abs:lattice) AND (abs:"vector quantization" OR abs:quantization) AND (abs:LLM OR abs:"language model" OR abs:"KV cache")`
- `readme_32.json` [S5-nonlin] (8 条)：`(abs:"integer-only" OR abs:"integer arithmetic") AND (abs:softmax OR abs:GELU OR abs:LayerNorm OR abs:exponential) AND (abs:transformer OR abs:BERT OR abs:LLM)`
- `readme_33.json` [S5-mem] (8 条)：`(abs:"linear attention" OR abs:DeltaNet OR abs:"delta rule" OR abs:"recurrent state") AND (abs:recall OR abs:capacity OR abs:"associative memory")`
- `readme_34.json` [S5-KVsel] (8 条)：`(abs:RoPE OR abs:"rotary") AND (abs:"KV cache" OR abs:"long context") AND (abs:compression OR abs:retrieval OR abs:needle)`
- `readme_35.json` [S5-crosslayer] (8 条)：`(abs:"block reconstruction" OR abs:"cross-layer" OR abs:"off-diagonal" OR abs:"inter-layer") AND abs:quantization AND (abs:Hessian OR abs:dependency OR abs:interaction)`
- `readme_36.json` [D-intel] (8 条)：`(abs:"capability density" OR abs:"densing law" OR abs:"parameter efficiency") AND (abs:LLM OR abs:"language model")`
- `readme_37.json` [D-intel] (8 条)：`(abs:compression) AND (abs:intelligence OR abs:"bits per character" OR abs:"bits per byte") AND (abs:"language model" OR abs:LLM) AND (abs:linear OR abs:correlat*)`
- `readme_38.json` [D-intel] (8 条)：`ti:"Physics of Language Models" OR (abs:"knowledge capacity" AND abs:"bits per parameter")`
- `readme_39.json` [D-intel] (8 条)：`ti:"Scaling Laws for Precision" OR (abs:"scaling laws" AND abs:"low precision" AND abs:training)`
- `readme_40.json` [D-intel] (8 条)：`(abs:"factual knowledge" OR abs:memorization) AND (abs:reasoning) AND (abs:parameters OR abs:capacity OR abs:separation OR abs:disentangl*) AND (abs:"language model" OR abs:LLM)`
- `readme_41.json` [D-intel] (8 条)：`(abs:"small language model" OR abs:"model size") AND (abs:"capability" OR abs:"intelligence") AND (abs:limit OR abs:ceiling OR abs:"lower bound" OR abs:"information-theoretic")`
- `readme_42.json` [U-merge] (8 条)：`(abs:"model merging" OR abs:"weight merging" OR abs:"model soup" OR abs:TIES OR abs:DARE) AND (abs:LLM OR abs:"language model")`
- `readme_43.json` [U-merge] (8 条)：`(abs:"knowledge fusion" OR abs:FuseLLM OR abs:"heterogeneous") AND (abs:"large language models") AND (abs:fuse OR abs:fusion OR abs:ensemble)`
- `readme_44.json` [U-merge] (8 条)：`(abs:tokenizer OR abs:vocabulary) AND (abs:transfer OR abs:transplant* OR abs:adaptation OR abs:"cross-tokenizer") AND (abs:LLM OR abs:"language model")`
- `readme_45.json` [U-merge] (8 条)：`(abs:"intermediate representation" OR abs:compiler OR abs:runtime OR abs:"unified framework") AND (abs:"LLM inference" OR abs:"model serving") AND (abs:architectures OR abs:heterogeneous OR abs:portable)`
- `readme_46.json` [U-merge] (8 条)：`(abs:upcycling OR abs:"architecture conversion" OR abs:"lossless conversion" OR abs:distill* ) AND (abs:"linear attention" OR abs:MoE OR abs:hybrid OR abs:"state space") AND (abs:"pretrained transformer" OR abs:LLM)`
- `readme_47.json` [D-world] (8 条)：`(abs:JEPA OR abs:"world model") AND (abs:quantiz* OR abs:"low-precision" OR abs:integer OR abs:efficient)`
- `readme_48.json` [D-world] (8 条)：`(abs:surprise OR abs:curiosity OR abs:"prediction error") AND (abs:gating OR abs:gated) AND (abs:"reinforcement learning" OR abs:policy)`
- `readme_49.json` [D-intel] (1 条)：`ti:"Compression Represents Intelligence Linearly"`
- `readme_50.json` [L1-T3] (2 条)：`ti:"Accuracy is Not All You Need" OR ti:"Which Decisions Low-Bit Quantization Breaks"`
- `readme_51.json` [D-opt] (8 条)：`(abs:Muon OR abs:"Newton-Schulz" OR abs:orthogonaliz*) AND (abs:optimizer) AND (abs:LLM OR abs:training OR abs:"language model")`
- `readme_52.json` [D-opt] (8 条)：`(abs:Shampoo OR abs:SOAP OR abs:"K-FAC" OR abs:"natural gradient") AND (abs:optimizer OR abs:preconditioner) AND (abs:transformer OR abs:LLM OR abs:"deep learning")`
- `readme_53.json` [D-opt] (8 条)：`(abs:Lion OR abs:Sophia OR abs:"faster than Adam" OR abs:"outperforms AdamW") AND abs:optimizer AND (abs:LLM OR abs:pretraining)`
- `readme_54.json` [D-opt] (8 条)：`(abs:optimizer) AND (abs:"stochastic rounding" OR abs:"low-precision" OR abs:"BF16" OR abs:"integer") AND (abs:"master weights" OR abs:states OR abs:update)`
- `readme_55.json` [D-train] (8 条)：`(abs:GRPO OR abs:RLVR OR abs:"reinforcement learning") AND (abs:mismatch OR abs:"off-policy" OR abs:"numerical" OR abs:"log-probability") AND (abs:rollout OR abs:inference OR abs:sampler)`
- `readme_56.json` [A-KV] (8 条)：`(abs:attention) AND (abs:certif* OR abs:"error bound" OR abs:"provable" OR abs:guarantee) AND (abs:quantiz* OR abs:"KV cache" OR abs:pruning)`
- `readme_57.json` [C-arch] (8 条)：`(abs:"memory controller" OR abs:"data layout" OR abs:"bit-plane" OR abs:transpos*) AND (abs:precision OR abs:"variable bit-width" OR abs:quantiz*) AND (abs:accelerator OR abs:DRAM OR abs:HBM)`
- `readme_58.json` [B-OS] (8 条)：`(abs:"model loading" OR abs:checkpoint OR abs:"weight streaming" OR abs:offload*) AND (abs:progressive OR abs:tier* OR abs:precision OR abs:"cold start") AND (abs:LLM OR abs:serving)`
- `readme_59.json` [S5-nonlin] (8 条)：`(abs:softmax) AND (abs:"online" OR abs:"shift" OR abs:"base-2" OR abs:"power-of-two" OR abs:integer) AND (abs:exponential OR abs:exp) AND (abs:hardware OR abs:attention OR abs:transformer)`
- `readme_60.json` [S5-nonlin] (8 条)：`(abs:"softmax-free" OR abs:"ReLU attention" OR abs:"polynomial attention" OR abs:"sparsemax" OR abs:entmax) AND (abs:attention OR abs:transformer)`
- `readme_61.json` [L0-I] (1 条)：`(abs:ExBLAS OR abs:ReproBLAS OR abs:"reproducible BLAS" OR abs:"numerical reproducibility") AND (abs:summation OR abs:"dot product" OR abs:BLAS)`
- `readme_62.json` [C-arch] (8 条)：`(abs:"Bit Fusion" OR abs:"bit-level flexibility" OR abs:"precision-scalable" OR abs:"bit-serial") AND (abs:accelerator) AND (abs:"deep neural" OR abs:DNN OR abs:quantized)`
