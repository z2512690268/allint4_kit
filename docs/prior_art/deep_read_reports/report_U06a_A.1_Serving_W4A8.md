# 深度精读审计报告：`U06a_A.1_Serving_W4A8`

- **任务单元**：`U06a_A.1_Serving_W4A8`
- **对应主张编号**：`A.1`（W4A16/W4A8 推理服务加速）
- **核心对标论文**（共 3 篇，全部全文精读、零漏页）：
  1. **QServe**（`arXiv:2405.04532v3`，MLSys 2025，全 19 页，已读 `p.1–19`）
  2. **LiquidGEMM**（`arXiv:2509.01229v1`，2025-09，全 12 页，已读 `p.1–12`）
  3. **Atom**（`arXiv:2310.19102v3`，MLSys 2024，全 14 页，已读 `p.1–14`）
- **我方核对文档与源码**：
  - `README.md`、`docs/prior_art/CLAIMS_VS_PRIOR_ART.md`、`docs/MASTER_DATA_LEDGER.md`、`docs/articles/04_silicon_1350gbs_and_64gpu_196k.md`
  - 实测归档：`data/archive/06_production_serving_and_dom_accel/01_dom_accel_unified_kernel_bench.json`、`03_prod_349task_high_concurrency_summary.json`
  - 内核源码：`hardware/kernels/fused_triton_w4a16_w8a16.py`、`hardware/kernels/cuda_dp4a_g128_gemm.cu`
  - *注：任务清单中提及的 `docs/articles/07_inference_and_sglang_serving.md` 在当前仓库中不存在（`docs/articles/07_*` 实际为 `07_pure_integer_architecture_and_ablation.md`），本审计严格基于上述实际存在的生产推理文档、内核源码与原始 JSON 归档进行核对。*

---

## 一、论文 1 精读：QServe（`arXiv:2405.04532v3`，MLSys 2025）

> **标题**：*QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving*  
> **作者**：Yujun Lin*, Haotian Tang*, Shang Yang*, Zhekai Zhang, Guangxuan Xiao, Chuang Gan, Song Han（MIT、UMass Amherst、MIT-IBM Watson AI Lab、NVIDIA）  
> **精读范围**：`p.1–19`（正文 `§1–§8` + 参考文献 + Appendix A Artifact Evaluation 全文）

### (1) 核心问题与适用前提
- **核心问题**：现有 INT4 量化方案（W4A16 权重量化、W4A4 分组量化）仅在低 batch 边缘端有效，在大 batch 云端 LLM 服务中无法兑现理论吞吐（甚至 Atom W4A4 在 A100 上比 TensorRT-LLM W8A8/W4A16 慢 20–25%，`p.1–2, Fig.2b`）。论文揭示的根因是：**现有 GPU 上权重或部分和的反量化运行在低吞吐 CUDA Core 上，带来 20%–90% 的主循环运行时开销**（`p.1–2, Fig.18`）。在 A100 上，FP16 / INT8 / INT4 Tensor Core 峰值算力为 `312 / 624 / 1248 TOPS`、DRAM 带宽 `2 TB/s`（`p.3 fn.1`），而 FP32 CUDA Core 峰值仅为 INT4 Tensor Core 的 ~2%（1 次 CUDA Core 运算 ≈ 50 次 INT4 TC MAC，`p.2, p.4`；比 INT8 TC 慢 32×，`p.8`）。
- **适用前提**：
  - 具备原生 **INT8 Tensor Core** 的云端 GPU（实验覆盖 Ampere A100-80G 与 Ada L40S-48G；未在 Hopper H100/H800 测试）。
  - 解码主导的批量推理负载（1024 输入 / 512 输出，解码耗时约为预填充的 6×，`p.3`），其中 GEMM 与 Attention 占绝大部分耗时（`batch=64` 时 Attention 占比超过 50%，`Fig.2a, p.3`）。
  - A100 Roofline 拐点（`Fig.3, p.3`）：`m < 78` 时 W4A16 优于 W8A8，`m > 78` 时 W8A8 优于 W4A16；若 W4A8 全部落在 INT8 Tensor Core 执行，则在全 batch 区间支配 W4A16 与 W8A8；KV4 将解码 Attention（计算强度恒为 1 MAC/elem）的等效带宽翻倍。

### (2) 数学原理、精确公式/定理与证明深度
- **标准非对称/对称量化**（`Eq.(2)–(3), p.3`）：
  $$Q_X = \left\lfloor \frac{X}{s} + z \right\rceil,\quad s = \frac{X_{\max}-X_{\min}}{q_{\max}-q_{\min}},\quad z = \left\lfloor q_{\min}-\frac{X_{\min}}{s} \right\rceil,\quad \hat{X}=(Q_X - z)\cdot s$$
- **渐进分组量化（Progressive Group Quantization）**（`Eq.(4)–(5), p.5`）：
  - Level 1（逐通道对称 INT8）：$\hat{W} = Q^{(0)}_{W_{s8}} \cdot s^{(0)}_{fp16}$
  - Level 2（逐组非对称 UINT4）：$Q^{(0)}_{W_{s8}} = (Q_{W_{u4}} - z_{u4}) \cdot s^{(1)}_{u8}$
- **保护量化范围（Protective Quantization Range）推导**（`p.5–6`）：
  - 若直接使用 $[-128,127]$，反量化可能溢出到 `128`（例如组范围 $[-113,120]$ 时 $s=16, z=7, q=15 \Rightarrow (15-7)\times 16 = 128 > 127$）。若开启硬件饱和指令，吞吐暴跌高达 **67%**（`p.5`）。
  - 误差上界推导：$\hat{q}_{s8} = \lfloor q_{s8}/s_{u8}\rceil \cdot s_{u8} \le q_{s8} + \frac{1}{2}s_{u8}$。因 $s_{u8} = \frac{q_{s8\max}-q_{s8\min}}{15-0} \le \frac{127-(-128)}{15} = 17$，欲使 $\hat{q}_{s8} \le 127$，需 $q_{s8} \le 127 - \frac{1}{2}s_{u8} \le 119.5$。因此将 Level 1 对称 INT8 范围收缩至 **`[-119, 119]`**。
  - *审计注*：该推导保证了最终结果 $\hat{q}_{s8} \in [-128,127]$，但“先乘后减”的中间积 $Q_{W_{u4}} \cdot s^{(1)}_{u8}$ 可达 $15\times 16=240$（处于 UINT8 而非 SINT8），因此减法仍依赖 PTX `vadd4`（`Fig.14b, p.9`，注：`Fig.14b` 图注把 `z=-16` 对应的十六进制误标为 `0xF8F8F8F8`）。这一隐藏瓶颈在 2025 年被 LiquidGEMM 直接打穿。
- **先乘后减外积融合（Per-Channel W4A8）**（`Eq.(11)–(13), p.9`）：
  $$O = (Q_X Q_W)\odot(s_W \times s_X) - (Q_X \odot S_X) Z_{SW},\quad X(Z_{SW}) = t_X \times (z_W \odot s_W),\quad t_X = X\mathbf{1}_k$$
  从而将逐通道零点减法完全移出主循环、合并至 epilogue。
- **SmoothAttention（与 RoPE 可交换的 KV4 平滑）**（`Eq.(7)–(9), p.6`）：
  - $Z = (Q\Lambda)(K\Lambda^{-1})^T$，$\Lambda = \mathrm{diag}(\lambda)$。因 Query 不量化，取 $\lambda_i = \max(|K_i|)^\alpha$（$\alpha=0.5$）。
  - 为与 RoPE（配对通道 $i$ 与 $i + D/2$）可交换，施加约束：
    $$\lambda_i = \lambda_{i+D/2} = \max\!\big(\max(|K_i|),\, \max(|K_{i+D/2}|)\big)^\alpha$$
    从而可离线无开销融合进前序线性层：$W_Q \leftarrow \Lambda W_Q,\; W_K \leftarrow \Lambda^{-1} W_K$。
- **块 MSE 权重裁剪**（`Eq.(10), p.7`）：对 `q_proj` 与 `k_proj` 最小化整块输出误差 $\arg\min_\alpha \|\mathrm{Block}(X;W)-\mathrm{Block}(X;Q(W;\alpha))\|$。
- **证明深度评价**：仅有初等数值界推导（4 行不等式）与线性代数恒等变换；无统计量化理论、无跨层最优比特分配、无决策翻转率界，也无累加溢出形式化证明。

### (3) 数值格式、编码、尺度与比特开销
- **权重（W4）**：支持逐通道（A100 默认）与逐组 `g=128`（L40S 默认，`p.12`）。`g=128` 下每组存 UINT4 权重 + UINT8 尺度 $s^{(1)}_{u8}$ + 零点项（`z_u4` 或预乘 `z*s` 8-bit），有效约 `4.094–4.125 bit/elem`（加可忽略的逐通道 FP16 尺度 $s^{(0)}_{fp16}$）。对比 DoubleQuant/VSQuant（`Eq.(6), p.6`），QServe 直接用整数尺度把 W4 反量化成 SINT8 进 INT8 TC，而非反量化为浮点。
- **激活（A8）**：动态逐 token 对称 INT8（配 FP16 scale）。
- **KV Cache（KV4）**：动态逐 head 非对称 INT4，在每个 PagedAttention KV page 中紧随量化 KV 存放每 head 的 FP16 scale 与 zero-point（`p.8`）；$D=128$ 时附加 `32/128 = 0.25 bit/elem`，有效 `4.25 bit/elem`。
- **中间计算与非线性层**：GEMM 在 INT8 TC 产出 INT32 后于 epilogue 反量化为 **FP16**；LayerNorm、激活函数、Attention 全在 **FP16/FP32** 运行（`Fig.11, p.7–8, p.10`）。

### (4) 核心算法、在线/离线开销与复杂度
- **离线开销**：
  1. 块输入模块（QKV、FFN1）应用缩放 Hadamard 旋转并吸收到前一层权重（`Fig.8, p.6–7`），**无在线 Hadamard 变换**；
  2. 块输出模块（O-proj、FFN2）平滑（$\alpha \approx 0$，由权重主导，`Fig.9, p.7`）并吸收；
  3. 激活感知通道重排（按 $\max(|X|)$ 排序使显著通道同组，`Fig.10, p.7`）；
  4. 网格搜索权重裁剪（`Eq.(10)`）；
  5. SmoothAttention 融合进 $W_Q, W_K$（零运行时开销）；
  6. **计算感知权重重排（Compute-Aware Weight Reorder）**（`§5.2.1, Fig.12c, p.8–9`）：因 storage(INT4) 与 compute(INT8) 位宽不匹配导致 `ldmatrix` 失效（`Fig.12b`），离线按 `32×32` tile 重排，使每个线程所需 32 个通道（128-bit）连续存储，并按 `w0,w16,w1,w17,...` 交错排布（`Fig.13, p.9`），零在线开销。
- **在线开销与复杂度**：
  - 激活量化融合进前序 LayerNorm / 激活核（`o_proj` 前插入独立量化核，`Fig.11`）；per-channel 模式的 $t_X = X\mathbf{1}_k$ 融合进前序内存受限算子。
  - 主循环解包：3 条逻辑指令将 32 个 UINT4 4-way 寄存器并行解包为 UINT8（`Fig.13`）；per-group 模式下执行 32-bit 模拟 4-way 乘 + `vadd4`（`Fig.14b`）。
  - KV4 Attention 优化（`§5.3, p.10, p.14`）：指出 A100 FP32 CUDA Core Roofline 拐点仅 `9.8 Ops/Byte`，朴素 5-op KV4 反量化直接撞算力墙（比 TRT-LLM KV8 慢 `1.1–1.2×`，`Table 1`）。通过**双管齐下**：(i) 将 FP32 替换为 FP16 抬高拐点 2×；(ii) 用位技巧（Kim et al. 2022）将反量化从 5 op 降至 **2 op/elem**，叠加简化控制流与异步预取 scale/zero，将 64×1024 A100 延迟从 `0.48 ms` 压至 `0.28 ms`（**1.7×**，`p.14`）。

### (5) 硬件/内核/系统实现与真实吞吐延迟
- **技术栈**：手写 CUDA + PTX 汇编核 + PyTorch 前端（PyTorch 2.2.0 / CUDA 12.2），集成 PagedAttention 与 in-flight batching，开源于 `mit-han-lab/omniserve`（Apache 2.0，`p.1, p.11, p.18`）。支持多级软件流水、异步拷贝、SMEM swizzle、L2 块重排、小 $m$ 下 Split-K（`§5.2.4, p.10`）。
- **核心微基准实测**：
  - Per-group W4A8 GEMM 比 cuBLAS W8A8 GEMM 快 **`1.5×`**（`p.6`）。
  - KV4 Attention（A100，`Table 1, p.10`）：seq 128..1536，TRT-LLM KV8 `0.09..0.62 ms`，朴素 KV4 `0.10..0.69 ms`（`0.86–0.90×` 退化），QServe KV4 `0.07..0.41 ms`（**`1.29×–1.51×`** 提速）。
- **端到端峰值吞吐实测**（`Table 4, p.13` & `Fig.15, p.11`，输入 1024 / 输出 512，同显存预算对比 TRT-LLM v0.9.0 最佳精度）：
  - **A100-80G（per-channel）**：Llama-3-8B `3005 tok/s`（`1.20×`）、Llama-2-7B `2908`（`1.25×`）、Mistral-7B `2970`（`1.22×`）、Llama-2-13B `1741`（`1.36×`）、Llama-30B `749`（`2.07×`）、Yi-34B `797`（`1.23×`）、Llama-2-70B `419`（`1.17×`）、Qwen1.5-72B `340`（`2.38×`）；几何均值 **`1.68×`** vs TRT-LLM（`Fig.15`），**`2.5–2.9×`** vs Atom/QuaRot（`p.2`）。
  - **L40S-48G（per-group）**：Llama-3-8B `3656`（`1.39×`）、Llama-2-7B `2394`（`1.88×`）、Mistral-7B `3774`（`1.47×`）、Llama-2-13B `1327`（`3.02×`）、Llama-30B `504`（`3.41×`）、Yi-34B `869`（`2.39×`）、Llama-2-70B `286`（`2.40×`）、Qwen1.5-72B `59`（`3.47×`）；几何均值 **`2.36×`** vs TRT-LLM。6/8 模型在 \$8K L40S 上吞吐反超 \$25K A100 上的 TRT-LLM（3× 成本下降，`Fig.1, Table 4`）。
  - 同 batch 拆解（`Fig.17, p.14`）：L40S 上 Llama-2-7B 的 `1.88×` 拆分为同 batch 加速 `1.45×` × 扩容 batch 加速 `1.3×`。

### (6) 实验规模、模型、基准与精确量化结果
- **模型覆盖**：精度测 10 款（Llama-3-8B、Llama-2-7B/13B/70B、Llama-1-7B/13B/30B、Mistral-7B、Mixtral-8x7B、Yi-34B，`Table 2`）+ Llama-3.1-8B-Instruct（LongBench，`Table 5`）；吞吐测 8 款（含 Qwen1.5-72B，缺 Mixtral-8x7B，`Table 4`）。
- **WikiText2 PPL（seq 2048，`Table 2, p.11`）**：
  - Llama-3-8B：FP16 `6.14` → W8A8 SQ `6.28` → W4A16 AWQ `6.54` → W4A4 QuaRot-g128 `7.32` → Atom `7.57` → QoQ per-ch `6.81` → **QoQ g128 `6.70`**（+0.56）。
  - Llama-2-7B：FP16 `5.47` → QoQ `5.75` → **QoQ g128 `5.67`**（+0.20）。
  - Llama-2-70B：FP16 `3.32` → QoQ `3.50` → **QoQ g128 `3.46`**（+0.14）。
  - Mixtral-8x7B：FP16 `3.84` → QoQ `4.17` → **QoQ g128 `4.13`**（+0.29）。
- **5 项零样本常识平均准确率（PIQA/ARC-e/ARC-c/HS/WG，`Table 3, p.12`）**：
  - Llama-2-7B：FP16 `68.98` → QuaRot `64.69` → Atom `59.73` → QoQ `67.57` → **QoQ g128 `67.95`**（-1.03 pp）。
  - Llama-2-13B：FP16 `71.72` → **QoQ g128 `70.83`**（-0.89 pp）。
  - Llama-2-70B：FP16 `76.57` → **QoQ g128 `76.40`**（-0.17 pp；正文 `p.12` 误述为 0.40%，表内差值实为 0.17 pp）。
- **LongBench 10 任务（Llama-3.1-8B-Instruct，`Table 5, p.13`）**：BF16 `38.52` → QoQ g128 `38.38`（-0.14）。
- **消融（Llama-2-7B L40S，`Fig.16, p.13–14`）**：W8A8KV8 (`5.58`, `1367 tok/s`) → W4A8KV8 (`6.00`, `1538 tok/s`) → +Rotation/Smooth (`5.82`) → +Block-MSE Clip (`5.66`) → +KV4 (`5.80`, `2254 tok/s`, `1.47×`) → +SmoothAttention (`5.75`) → +Progressive Group (`5.70`, `2190 tok/s`) → +Channel Reorder (`5.67`)。

### (7) 对方方案的已知局限与盲区
1. **Hopper/大 batch 下的 `vadd4` 性能塌陷**：`vadd4` 非原生 SASS 硬件指令，编译展开为十余条低级指令。LiquidGEMM（`2509.01229, p.4, p.10`）在 H800 上 Nsight 实测 QServe `vadd` 导致 **21% warp 停顿**，在 $M \ge 128$ 时比 W8A8 慢近 **2×**，甚至慢于 FP16/W4A16；即使在 A100 上，QServe 也被迫退回 per-channel（牺牲 g128 精度，`p.12`）。
2. **混合浮点路径与零确定性**：epilogue、LayerNorm、Softmax、Attention 全走 FP16/FP32，无跨 batch/TP 逐比特确定性，无纯整数累加防溢出充要条件。
3. **固定单一精度布局，无渐进位平面能力**：无法在不重打包/不存双份的情况下动态将高敏层从 4-bit 升至 8-bit 或对 KV/权重做 $O(1)$ 零拷贝截断。
4. **评测盲区**：未测 MMLU 全集、GSM8K 多步推理或逐样本决策翻转率；基线为旧版 TRT-LLM v0.9.0，未在 Hopper 上与 FP8 对比，也未测 MoE 端到端吞吐。

### (8) 与我方对应方案（Claim A.1）的硬核逐维对照
- **QServe 明显碾压/领先我方之处**：
  1. **商用 NVIDIA GPU 端到端 W4A8KV4 服务系统工程**：在 A100/L40S 上对 TensorRT-LLM 实测 `1.20×–3.47×` 加速，拥有手写 PTX `32×32` 计算感知重排、epilogue 零点融合与 2-op FP16 KV4 Attention 核；我方在 NVIDIA GPU 上仅有 Triton W4A16/W8A16（`fused_triton_w4a16_w8a16.py`，Hopper `27B c=32` 甚至退化至 `0.81×`）及无 Hopper/Ampere 生产流水线的 `cuda_dp4a_g128_gemm.cu`，**从未与 TRT-LLM/QServe 同场竞速**。
  2. **RoPE 可交换 SmoothAttention KV4 算法与融合核**：无运行时开销压平 Key 离群并直接兑现 A100 `1.51×` Attention 加速。
- **我方领先或具备真实窄增量之处**：
  1. **单份列式渐进位平面（Radix-16 + `E8M0`）与零副本 `W4→W8` 原地解包**：同一份物理权重支持 $O(1)$ 增删位平面（国产芯片 `1,227–1,658 GB/s`，8 卡省 `27.4 GiB`），并结合 Term 2/3 Fisher 注水把 MMLU/GSM8K 压至无显著掉点（`5.93–6.33b`），克服 QServe 固定 W4 无法按层升精度的问题。
  2. **跨 batch/TP/设备 `0 ULP` 确定性（`Q32`）与全栈纯整数闭环**：QServe 无法提供审计/RL 级位精确确定性。
  3. **国产 512-bit SIMD 加速器生产落地**：125B MoE 349 题长周期 Agent 基准（`c=32` `3.67 h` 对比传统 W4A8 `5.08 h` 快 `1.39×`）。
- **本质重叠**：W4A16 vs W8A8 vs W4A8 的 Roofline 动机、`G=128` 分组 INT4、寄存器内 nibble 解包避免 HBM 物化、Hadamard 旋转压离群。

### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定与方向 A 的可执行启示
- **判定修正**：Claim A.1 维持 **`P`**，且应增补 **`V`（基线缺口警告）** 变为 **`P / V`**——我方 H20 加速仅对比 BF16，未对标 TRT-LLM/QServe，不能声称在 NVIDIA GPU 推理服务速度上具备领先。
- **方向 A 启示**：QServe 证明商用 GPU 标量 CUDA Core 反量化（`vadd4` / 饱和降速 67%）是核心死穴；我方下一代芯片（`rtl_ucmc_npu` / `rtl_bitplane_dma`）采用 **纯 2 的幂 `E8M0` + 无零点平衡有符号位平面**，在 DMA/Load 通路直接硬件解包送入原生 `INT4×INT4` 阵列、末端移位进 `Q32` 累加器，从硅片层面彻底消灭 QServe 必须引入的 `[-119,119]` 保护域、二级 `s_u8` 乘法与 `vadd4` 减法。

---

## 二、论文 2 精读：LiquidGEMM（`arXiv:2509.01229v1`，2025-09）

> **标题**：*LiquidGEMM: Hardware-Efficient W4A8 GEMM Kernel for High-Performance LLM Serving*  
> **作者**：Huanqi Hu*, Bowen Xiao*, Shixuan Sun†, Jianian Yin, Zhexi Zhang, Xiang Luo, Chengquan Jiang, Weiqi Xu, Xiaoying Jia, Xin Liu, Minyi Guo（上海交通大学、字节跳动 Seed）  
> **精读范围**：`p.1–12`（全文 `§1–§9` + 参考文献，无附录）

### (1) 核心问题与适用前提
- **核心问题**：在 Hopper 架构（H800/H100）上实测打脸既有 W4A8 Roofline 预期：SOTA W4A8（QServe）在内存受限小 batch（$M \le 64$）并未领先 W8A8，在大 batch（$M \ge 128$，如 LLaMA2-7B `bs=256`）甚至**比 W8A8 慢近 2×，还不如 FP16 和 W4A16**（`p.1–2, p.4, Fig.5`）。根因在于：(i) Hopper 的 INT8 Tensor Core（`1978.9 TOPS`）与 INT32 CUDA Core（`33.5 TOPS`）算力鸿沟达 **59×**（`Fig.1a, p.2`），QServe `vadd` 展开指令导致 21% warp 停顿（`p.4`）；(ii) 缺乏面向 TMA / CUDA Core / WGMMA 异构硬件单元的细粒度无同步流水重叠。
- **适用前提**：NVIDIA Hopper 架构（H800/H100，支持 TMA、`WGMMA.m64nNk32/64`、128 线程 Warp Group、`LDS.128`；注意 Hopper **无原生 INT4 Tensor Core**，`Fig.1a` 标为 `NA`）；云端中高并发密集与 MoE LLM 生产服务。

### (2) 数学原理、精确公式/定理与证明深度
- **流水线 W4A8 GEMM 解析代价模型**（`Eq.(3)–(6), p.4–5`）：
  - 单次迭代：$T_{\mathrm{LD}} \approx \frac{N_t K_t}{\phi^x_{\mathrm{BD}}}$，$T_{\mathrm{COMP}} = \frac{\alpha N_t K_t}{\phi_{\mathrm{CUDA}}} + \frac{2\min(M_t, M) N_t K_t}{\phi^y_{\mathrm{TC}}}$，其中 $\alpha$ 为单权重元素反量化所需 CUDA Core 指令数。
  - 全 GPU 执行时间（`Eq.(6), p.5`）：
    $$T = \left\lceil\frac{M}{M_t}\right\rceil \cdot \max\!\left(\underbrace{\frac{NK}{\Phi^x_{\mathrm{BD}}}}_{T_{\mathrm{LD}}},\; \underbrace{\alpha \frac{NK}{\Phi_{\mathrm{CUDA}}}}_{T_{\mathrm{DQ}}} + \underbrace{\min(M_t, M)\frac{2NK}{\Phi^y_{\mathrm{TC}}}}_{T_{\mathrm{MMA}}}\right)$$
  - **定量硬件边界推导**（`p.5`）：
    - 访存-计算拐点（$T_{\mathrm{LD}} = T_{\mathrm{MMA}}$）：H100 上 W4A8 为 $M = 150$，W8A8 为 $M = 300$（A100 上 W8A8 为 $156$）。
    - 反量化完全隐藏的硬指令预算：内存受限区要求 $T_{\mathrm{DQ}} \le T_{\mathrm{LD}} \Rightarrow \mathbf{\alpha \le 5.07}$ **条/元素**；计算受限区（$M=150$）要求 $T_{\mathrm{DQ}} \le T_{\mathrm{MMA}} \Rightarrow \mathbf{\alpha \le 5.05}$ **条/元素**。且批大小 $M$ 增大无法无限摊薄 $T_{\mathrm{DQ}}$，因有效计算强度受 SMEM 限制锁死在 $\min(M_t, M)$！
- **LiquidQuant（LQQ）二补数同余无溢出反量化定理与证明**（`Eq.(7)–(12), p.5–6`）：
  - Level 1：沿用 QServe 逐通道对称 INT8 保护域 $Q_{i8} \in [-119, 119]$。
  - Level 2 离线平移至无符号域（`Eq.(7)`）：$Q_{u8} = Q_{i8} - \min(Q_{i8})$，$s_{u8} = \max(Q_{u8})/15$，$Q_{u4} = \lfloor Q_{u8}/s_{u8} \rceil$（省去零点 $z_{u8}=0$），目标反量化式为 $\hat{Q}_{i8} = Q_{u4}\cdot s_{u8} + \min(Q_{i8})$（`Eq.(8)`）。
  - 利用 SINT8 与 UINT8 在 $\bmod 2^8$ 下二进制位模式恒等（$i \equiv j \pmod{2^8}$），重写为（`Eq.(9)–(10)`）：
    $$\hat{q}_i \equiv \underbrace{\lfloor q_u/s_{u8}\rceil \cdot s_{u8}}_{\hat{q}_u \in [0,255]} + \underbrace{(2^7 + \min(Q_{i8}))}_{a \in [0,255]} + \underbrace{(2x-1)\cdot 2^7}_{b} \pmod{2^8}$$
  - **严格无溢出证明**（`Eq.(11), p.6`）：因 $s_{u8} \le \lfloor 238/15 \rceil = 16$ 且 $q_u \le \max(Q_{i8})-\min(Q_{i8})$，
    $$\hat{q}_u + a \le q_u + \frac{s_{u8}}{2} + a \le (\max(Q_{i8})-\min(Q_{i8})) + 8 + (128+\min(Q_{i8})) = \max(Q_{i8}) + 136 \le 119 + 136 = 255$$
    （注意 $\min(Q_{i8})$ 精确相消，无论组内最小值正负均成立；且 $\min(Q_{i8}) \ge -119 \Rightarrow a \ge 9 > 0$，绝不下溢）。随后取 $x=0$（当 $\hat{q}_u+a \ge 128$）或 $x=1$（当 $<128$），代数上严格等价于翻转最高位（MSB）：
    $$\hat{Q}_{i8} = (Q_{u4} \cdot s_{u8} + a) \oplus \mathrm{0x80} \quad (\text{Eq.(12), p.6})$$
  - **硬件效应**：每字节中间和 $\hat{q}_u + a \in [0, 255]$ **严格零跨字节进位**，因此 32 位寄存器内打包的 4 个元素可直接用 **1 条原生 32-bit `IMAD` + 1 条原生 32-bit `XOR (0x80808080)`** 完成无溢出反量化（含解包 8 元素共仅 7 条指令，**$\alpha = 7/8 = 0.875 \ll 5.05$**，`p.8, Fig.8`）！
- **证明深度评价**：二补数同余无进位证明与解析流水线代价模型非常干净、紧致、直击 SASS 指令层；但完全属于微架构算术技巧，无任何量化误差/精度理论。

### (3) 数值格式、编码、尺度与比特开销
- **权重（W4）**：默认分组 `g=64`（`p.9`），Level 1 逐通道 FP16 scale（`[-119, 119]`），Level 2 逐组 UINT4 + UINT8 $s_{u8}$ + UINT8 偏置 $a = 128 + \min(Q_{i8})$。每 64 权重附加 16 bit 参数（+0.25 bit/elem），有效 **`4.25 bit/elem`**。
- **激活（A8）**：SmoothQuant + OutlierSuppression+ 离线网格搜索平滑因子 + 在线动态逐 token INT8（`p.8`）。
- **KV Cache**：静态逐通道 **INT8**（沿用 TRT-LLM，未做 KV4，`p.8–9`）。
- **输出与非线性**：GEMM epilogue 输出 FP16；Attention 走 FlashAttention-2 FP16/INT8 KV（未用 FA-3，因其面向 FP8，`p.8`）。

### (4) 核心算法、在线/离线开销与复杂度
- **离线开销**：SmoothQuant/OutlierSuppression+ 网格搜索 + 两级 LQQ 量化 + **Dual-MMA 1D 打包布局**（`§5.2, Fig.7b, p.7–8`）：单次 `WGMMA.m64nNk32` 每线程需 16 个 UINT4，而 `LDS.128` 一次加载 32 个 UINT4；离线将每线程连续两次 MMA 所需 32 个 UINT4 紧邻排列为一维布局，直接用 `LDG.128` / `LDS.128` 加载，彻底消除 SMEM bank conflict、无需 swizzle 与 `ldmatrix`。同时利用 $Y = (WX^T)^T$ 转置技巧（`§5.4, p.6, p.8`），把批大小 $M$ 映射到 WGMMA 可变维度 $N \in [8..256]$（而非固定 $m=64$），大幅提升小 batch 利用率。
- **在线流水线**：**隐式细粒度流水线（ImFP）**（`§5.1, Fig.6b, p.6–7`）：对比显式粗粒度 3-WG 流水线（ExCP：Load WG → Dequant WG 写回 SMEM → MMA WG，存在 RF↔SMEM 往返与软件屏障开销），ImFP 采用 **1 Load WG（TMA）+ 2 Compute WGs** 的单生产者多消费者 ping-pong 模式——每个 Compute WG 在寄存器内完成 `LDS.128` → `IMAD+XOR` 反量化 → 原地 WGMMA，零 SMEM 写回，通过两 Compute WG 交错执行由硬件调度隐式重叠反量化与 MMA，零软件同步。

### (5) 硬件/内核/系统实现与真实吞吐延迟
- **技术栈**：CUDA + PTX + CUTLASS/CuTe（WGMMA/TMA/barrier 由 PTX+CUTLASS 封装，LQQ 反量化为 CUDA，`p.8`）；已部署于字节跳动 Seed 生产 LLM 推理基础设施（未开源）。端到端系统 `LiquidServe` 集成 FlashAttention-2 + PagedAttention，测于 **NVIDIA H800 80GB**（PyTorch 2.4.0, CUDA 12.4），对比 QServe（commit `5106921`）与 **TensorRT-LLM v0.16.0**（FP16/W4A16/W8A8/FP8，`p.9`）。
- **孤立 GEMM 核实测**（`Fig.12, p.10`，batch 4..256）：
  - `bs=256` 对比 QServe：LLaMA2-7B 快 **`2.75×`**、13B 快 **`2.87×`**、70B 快 **`2.90×`**。
  - Mixtral-8x7B（$M > 32$）：比 TRT-FP8 快 **`1.41–1.84×`**，比 TRT-W4A16 快 **`1.12–2.53×`**（注：$M < 32$ 时 TRT 专用 GEMV 核更快）。
  - 消融（`Fig.13, p.11`）：单开 LQQ 在计算受限区提速最高 `1.29×`；ExCP 在小 batch 反降速；ImFP 全 batch 区间一致提速。
- **端到端 H800 峰值吞吐实测**（`Table 1, p.9`，1024 in / 512 out，括号内为最优 batch）：
  - LLaMA1-30B：`1,607` (53) vs QServe `1,478`（`1.09×`）、TRT-W4A16 `1,170`。
  - LLaMA2-7B：`6,721` (194) vs TRT-FP8 `5,913`（`1.14×`）、QServe `5,402`。
  - LLaMA2-13B：`4,105` (119) vs TRT-FP8 `3,402`（`1.21×`）、QServe `3,311`。
  - LLaMA2-70B：`3,695` (184) vs TRT-W4A16 `2,266`（**`1.63×`**）、TRT-W8A8 `1,166`（`3.16×`）、QServe `871`（`4.24×`）。
  - LLaMA3-8B：`16,694` (256) vs TRT-FP8 `16,820`（`0.99×`）、QServe `5,240`（`3.19×`）。
  - Mistral-7B：`17,011` (256) vs TRT-FP8 `17,433`（`0.98×`）、QServe `5,361`。
  - Yi-34B：`6,999` (256) vs TRT-W4A16 `4,645`（`1.51×`）、QServe `1,415`（**`4.95×`**，即摘要所称 `4.94x`）。
  - Mixtral-8x7B：`10,745` (256) vs TRT-FP8 `8,296`（`1.30×`）、TRT-W4A16 `5,712`。
  - 同框架换核对照（`LiquidServe` vs 替换为 QServe GEMM 的 `LiquidServe/wo`）：端到端净提速 **`1.13×–1.98×`**（`Table 1, p.9–10`）。

### (6) 实验规模、模型、基准与精确量化结果
- **系统吞吐**：8 款模型（7B–70B 含 MoE）完整 H800 80GB 实测（见上）。
- **模型精度（重大缺失！）**：`§7.1 (p.9)` 仅用两句话宣称测试了 WikiText2 PPL 与 PIQA/ARC/HellaSwag/WinoGrande 并“preserves accuracy”，称 *"Due to space constraints, detailed results will be released in a full-version technical report"*——**全篇 12 页论文中没有任何一张精度表格或任何一个 PPL/准确率实测数字！** 考虑到其仅用 SmoothQuant + OutlierSuppression+ + 两级 LQQ（未用 Hadamard 旋转也未用 GPTQ），在 Llama-3-8B 等敏感模型上的真实精度损失完全不可核验。

### (7) 对方方案的已知局限与盲区
1. **精度结果零披露**：无任何 PPL、零样本、MMLU、GSM8K 或翻转率实测数字，属于严重的学术可复现性缺口（且代码闭源）。
2. **高度绑定 Hopper 微架构**：依赖 WGMMA、TMA、Warp-Group Ping-Pong 与 `LDS.128`，无法直接迁移到非 Hopper/非 NVIDIA 芯片；且在 MoE $M < 32$ 时仍输给 TRT-LLM 专用 GEMV（`p.10`）。
3. **未攻克 KV4 与小模型 FP8 注意力**：采用静态 INT8 KV + FA-2，导致在 LLaMA3-8B / Mistral-7B 上小幅输给 TRT-FP8（`0.98–0.99×`）。
4. **仍为混合浮点非确定性系统、固定 W4 布局**：无法零拷贝动态升降位宽，无 `0-ULP` 批不变确定性，无精度/翻转理论界。

### (8) 与我方对应方案（Claim A.1）的硬核逐维对照
- **LiquidGEMM 碾压/领先我方之处**：
  1. **Hopper W4A8 核微架构工程的绝对天花板**：`IMAD+XOR`（0.875 inst/elem）+ Dual-MMA 1D `LDS.128` + ImFP 无同步 ping-pong 流水线 + 解析代价模型（`Eq.6`），在 H800 上单卡把 LLaMA2-70B 推到 `3,695 tok/s`、Mixtral-8x7B 推到 `10,745 tok/s`，比 TRT-LLM v0.16.0 还快 `1.14×–1.63×`。我方 Hopper/H20 仅实现了 W4A16/W8A16 Triton 核（受限 FP16 TC，27B `c=32` 退化到 `0.81×`）以及面向 `sm_80` 的 `cuda_dp4a_g128_gemm.cu`（逐组浮点 scale 乘法，无 WGMMA/TMA/ImFP），在商用 NVIDIA GPU W4A8 吞吐上被 LiquidGEMM 降维打击。
  2. **系统代价建模深度**：`Eq.(6)` 清晰揭示为何增大 $M$ 无法绕过 $M_t$ 上限摊薄 $T_{\mathrm{DQ}}$，给出 $\alpha \le 5.05$ 精确硬边界。
- **我方领先或具备真实窄增量之处**：
  1. **完整的精度-翻转理论与透明大样本实测**：我方公开了 6 模型 × 14,042 MMLU（674,016 次评测）与 2,638 题配对 GSM8K，且严格记录负结果；而 LiquidGEMM 全篇零精度数据且闭源。
  2. **单份渐进位平面（可 $O(1)$ 零拷贝切 4b/8b）与全栈纯整数 `0 ULP` 确定性**：LiquidGEMM 锁死在不可升级的 W4A8 非确定性浮点融合流水线中。
  3. **跨架构裸机适配（国产 512-bit SIMD 加速器）**：但需诚实指出，我方原始 JSON（`01_dom_accel_unified_kernel_bench.json`）显示在国产芯片上：`op2_w4_to_w8_zero_dup + w8a8`（`(18432,7168)` `472.12 µs`）比纯 `w8a8`（`328.07 µs`）**慢 44%**（收益是省 `27.4 GiB` 显存而非比 W8A8 更快），且 `op3_fused_w4a16_gemv`（`M=1` `160.59 µs`）慢于硬件 `dom_accel_w4a8`（`69.93 µs`，比值 `0.44×`）。这从反面印证了 LiquidGEMM 的核心论断：**非融合独立解包无法击败原生 W8A8/W4A8 算子延迟**。
- **本质重叠**：W4A8 兼顾低 batch 带宽与高 batch INT8 TC 算力的核心动机、两级量化结构、离线权重重排消除地址开销。

### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定与方向 A 的可执行启示
- **判定修正**：LiquidGEMM 彻底锁死了 Claim A.1 在 Hopper GPU W4A8 推理加速方向的先驱覆盖，强烈支持将 A.1 修正为 **`P / V`**（核心思路与工程极限均已被先驱覆盖，且我方缺 SOTA 服务基线对比）。
- **方向 A 启示**：LiquidGEMM 的代价模型 `Eq.(6)`（$\alpha \le 5.05$）是写好我方硬件芯片（`rtl_ucmc_npu` / `rtl_bitplane_dma`）顶会论文的**绝佳第一性原理弹药**：即便做到 LiquidGEMM 这样极致的 `IMAD+XOR`（$\alpha = 0.875$），软件反量化仍依赖 `[-119,119]` 截断损失、`g=64` 静态绑定和复杂的 Hopper 专属 WGMMA 布局；而在原生列式位平面芯片中，DMA/PE 硬件直接消费 4-bit nibble 并用 `E8M0` 移位累加，实现 **$\alpha \equiv 0$** 且天然支持 $S=1/2$ 混合位宽无损切换。

---

## 三、论文 3 精读：Atom（`arXiv:2310.19102v3`，MLSys 2024）

> **标题**：*Atom: Low-Bit Quantization for Efficient and Accurate LLM Serving*  
> **作者**：Yilong Zhao, Chien-Yu Lin, Kan Zhu, Zihao Ye, Lequn Chen, Size Zheng, Luis Ceze, Arvind Krishnamurthy, Tianqi Chen, Baris Kasikci（SJTU、UW、PKU、OctoAI、CMU）  
> **精读范围**：`p.1–14`（全文 `§1–§8` + 参考文献，无附录）

### (1) 核心问题与适用前提
- **核心问题**：W8A8 无法利用 GPU 的 **INT4 Tensor Core**（A100 峰值 `1248 TOPS` INT4 vs `624` INT8 vs `312` FP16，`p.2`）且权/KV 显存占用仍大；W4A16 仅省权重带宽，在大 batch 计算受限密集层仍走 FP16 MMA 且不压缩 KV Cache（`§3, Fig.4, p.3–4`）；早期 W4A4（SmoothQuant、OmniQuant、QLLM）在 4-bit 激活下 PPL 严重崩盘（`Fig.2, p.2`）。
- **适用前提**：必须运行在具备**原生 INT4 Tensor Core MMA 指令**的 GPU 上（如 Ampere A100、Ada RTX 4090）；云端批处理服务场景（Dense + Self-Attention 占总耗时 >90%，`Fig.3, p.3`）。*关键失效前提*：NVIDIA 在 Hopper（H100/H800）架构上**移除了 INT4 Tensor Core**，直接导致 Atom 的硬件前提在 Hopper 世代失效（LiquidGEMM `p.2–3`）。

### (2) 数学原理、精确公式/定理与证明深度
- **带裁剪因子的均匀量化公式**（`Eq.(1), p.3`）：
  - 非对称：$s = \frac{\max(X)-\min(X)}{2^n-1}\cdot c$，$z = \lfloor -\min(X)/s \rceil$，$\bar{X} = \mathrm{clamp}(\lfloor X/s \rceil + z, 0, 2^n-1)$。
  - 对称：$s = \frac{2\max(|X|)}{2^n-1}\cdot c$，$\bar{X} = \mathrm{clamp}(\lfloor X/s \rceil, -2^{n-1}, 2^{n-1}-1)$。
  - 说明为何 W×A 选用对称量化（`p.3`）：非对称 $W\cdot X = s_W(\bar{W}-z_W)\cdot s_X(\bar{X}-z_X)$ 会引入 3 个额外交叉项，拖累低比特乘加单元。
- **等效比特率公式**（`p.6 fn.1`）：对 $K=4096$、保留 128 个 INT8 离群通道、3968 个 INT4 普通通道、组大小 128 + 每组 16-bit scale：
  $$b_{\mathrm{eff}} = \frac{(4096-128)\times 4 + 128\times 8}{4096} + \frac{16}{128} = 4.25\text{ bits}$$
- **证明深度评价**：**零定理、零数学证明、零解析代价模型**。仅给出定性 Roofline 示意图（`Fig.4, p.4`）与经验设计消融（`Table 3, p.10`）。

### (3) 数值格式、编码、尺度与比特开销
- **权重与激活（混合精度 W4A4）**：128 个离群通道用对称 **INT8**，其余通道用对称 **INT4**（精度实验另测 W3A3），**权重与激活双侧均采用 `g=128` 细粒度分组量化**，每组配 FP16 scale（Llama-7B 有效 `4.25 bit/elem`）。裁剪系数网格搜索固定为：激活 `c=0.9`、权重 `c=0.85`（`p.7`）。
- **KV Cache**：逐注意力头 **非对称 INT4**（认为 Softmax 归一化缓和 K 误差且 V 离群少，`§4.4, Fig.9, p.6–7`）。
- **GEMM 累加路径**：每组用 INT4 TC（普通通道）与 INT8 TC（128 离群通道）产出 INT32 局部点积后，**在 MMA 主循环内通过 CUDA Core 反量化为 FP16/FP32 并累加**（`Fig.8, p.6` 标注为 FP16；QServe `p.4–5` 源码剖析指出其实际在主循环中同时维护 INT32 与 FP32 两套部分和寄存器）。

### (4) 核心算法、在线/离线开销与复杂度
- **离线开销**（`§4.1, §5.1, p.5, p.7`）：用 128 条随机 WikiText2 句子校准（注：用 WikiText2 校准并测 WikiText2 PPL 存在校准集泄露风险，QServe `Table 2` 专门做了灰标区分）；选平方和最大的 128 个通道为离群通道；静态重排权重列将离群通道移至矩阵末尾；权重执行 GPTQ（Llama-65B 在单张 RTX Ada 6000 上约耗时 **4 小时**，`p.7`）。
- **在线开销**（`§4.1–4.5, Fig.6–8, p.5–7`）：
  - 激活在线动态通道重排（沿用 RPTQ 思路重排使访存规整）+ 动态逐组对称量化，融合进前序 LayerNorm / 激活算子，重排开销 `< 0.5%`（`p.5`）。
  - 融合混合精度分组 GEMM 核（主循环内含每组 INT32→FP 反量化与累加，`Fig.8`）。
  - KV4 反量化融合进 **FlashInfer** + PagedAttention。

### (5) 硬件/内核/系统实现与真实吞吐延迟
- **实验平台重大限定**：所有效率基准仅测于单张 **24 GB 消费级 RTX 4090**（CUDA 11.3，`p.9`），集成于 **Punica** 框架 + FlashInfer + PagedAttention + Orca 连续批处理（ShareGPT 负载）；对比基线为作者自行在 Punica 中实现的 W4A16/W8A8/FP16（**未对标 TensorRT-LLM**）。且当大 batch 超出 24 GB 显存时，Atom 通过**复用小 batch 的 KV Cache 进行仿真估算**（`Fig.10` 虚线，`p.9`）！
- **核级实测（RTX 4090，Llama-7B 配置，NVBench，`§5.3.1, §5.4.2, p.9–10`）**：
  - GEMM 消融（`bs=4096`）：纯 INT4 GEMM `~980 TOPS` → +128 离群 INT8 通道 `900 TOPS`（-8%）→ +主循环分组反量化 `770 TOPS`（总降 21.4%，仍比 RTX 4090 INT8 理论峰值高 ~18%，`p.10`）。
  - `bs=512` GEMM：比 FP16 快 **`3.4×`**，比 INT8 快 **`1.9×`**（`Fig.11a`）。
  - Self-Attention（FlashInfer KV4，`bs=128, seq=1024`）：比 INT8 KV 快 **`1.8×`**，比 FP16 快 **`3.5×`**（`Fig.11b`）。
  - 融合重排 vs LLM.int8() 矩阵分解：快 **`25%–35%`**（`p.10`）。
- **端到端实测（RTX 4090 固定显存，`Fig.10c, p.9–10`）**：比 FP16 快 **`7.73×`**、比 W4A16 (AWQ) 快 **`5.5×`**、比 W8A8 (SmoothQuant) 快 **`2.53×`**；即使在 `bs=256`（仿真）单 token 延迟仍 `< 100 ms`。
- **独立第三方交叉实测（来自 QServe `2405.04532` 与 LiquidGEMM `2509.01229`）**：
  - 在数据中心 **A100** 上，QServe（`p.1–2, Fig.2b, Fig.18`）实测 Atom 吞吐仅为 `1,468 tok/s`（Llama-2-7B），**比 TensorRT-LLM W8A8（`2,104 tok/s`）慢 30%（摘要称比 W4A16/W8A8 慢 20–25%）**，主循环反量化开销高达 **90%**（因 A100 CUDA Core/INT4 TC 算力比远低于消费级 RTX 4090，且双份部分和寄存器压垮 warp 占用率）。
  - 在 **H800** 上，因无 INT4 TC，Atom 完全落败被直接剔除（LiquidGEMM `p.3`）。

### (6) 实验规模、模型、基准与精确量化结果
- **主精度结果（Llama-1 7B/13B/30B/65B，`Table 1–2, p.8`）**：
  - **WikiText2 / PTB / C4 PPL**：
    - 7B：FP16 `5.68 / 8.80 / 7.08` → Atom W4A4 `6.16 / 9.62 / 7.70`（WT2 +0.48）；W3A3 `11.77 / 20.84 / 15.43`。
    - 13B：FP16 `5.09 / 8.07 / 6.61` → Atom W4A4 `5.46 / 8.60 / 7.03`（+0.37）。
    - 30B：FP16 `4.10 / 7.30 / 5.98` → Atom W4A4 `4.54 / 7.69 / 6.35`（+0.44）。
    - 65B：FP16 `3.53 / 6.91 / 5.62` → Atom W4A4 `3.89 / 7.22 / 5.92`（+0.36）。
  - **6 项零样本平均准确率（PIQA/ARC-e/ARC-c/BoolQ/HS/WG，`Table 1`）**：7B `64.04 → 61.78`（-2.26 pp）、13B `66.39 → 64.66`（-1.73 pp）、30B `67.46 → 67.07`（-0.39 pp）、65B `70.97 → 69.57`（-1.40 pp）。
- **Llama-7B 消融（WikiText2 PPL，`Table 3, p.10`）**：FP16 `5.68` → W4A4 RTN `2315.52` → +128 离群 FP16 `11.34` → +离群 INT8 `11.39` → +`g=128` `6.22` → +裁剪 `6.13` → +GPTQ `6.04` → +KV4 `6.16`。
- **扩展模型与 FP4 对比（WikiText2 PPL，`Table 4, p.11`）**：Llama2-7B `5.47 → 6.03` (INT) / `6.14` (FP)；Llama2-13B `4.88 → 5.27`；Llama2-70B `3.32 → 3.68`；Mixtral-8x7B `3.84 → 4.41` (INT) / `4.50` (FP)。*交叉审计注*：QServe `Table 3 (p.12)` 独立复测显示 Atom 在 Llama-2-7B/13B/70B 上 5 项零样本均值暴跌 **9.25 / 8.21 / 9.05 pp**（ARC-e 从 `74.58` 掉至 `52.99`），且 Llama-3-8B WT2 PPL 涨至 `7.57/7.76`（+1.43–1.62，`QServe Table 2`）。

### (7) 对方方案的已知局限与盲区
1. **数据中心 GPU 严重反杀与硬件代际脱节**：仅在消费级 24 GB RTX 4090 上对自研 Punica 基线评测（大 batch 靠仿真），在数据中心 A100 上因主循环部分和反量化（高达 90% 开销）与双寄存器压榨占用率反而慢于 TRT-LLM W8A8/W4A16；在 Hopper 上因 INT4 TC 被砍彻底失效。
2. **新世代模型与真实任务精度脆弱**：4-bit 激活在 Llama-2/3 上掉点严重（QServe 独立复测掉 8–9 pp），且仅用固定静态离群通道索引，离线 GPTQ 预处理耗时 4 小时（65B）。
3. **生态与模型支持极窄**：开源实现仅完整支持 Llama-2-7B（QServe `Fig.15` 中其余 7 款模型全为 `N.S.`）。
4. **非纯整数、非确定性、无渐进位平面**：主循环内直接转浮点累加，无结合律保障，无法原位动态升精度。

### (8) 与我方对应方案（Claim A.1）的硬核逐维对照
- **Atom 领先我方之处**：
  1. 在具备原生 INT4 TC 的消费级 GPU（RTX 4090）上打通了 **W4A4 + INT8 离群通道融合 GEMM 核**（`770 TOPS`）与 **FlashInfer KV4 融合解码**，实现端到端连续批处理服务。
  2. 较早给出离群通道静态/动态重排（<0.5% 开销）解决混合精度非规整访存的系统范式。
- **我方领先或具备真实窄增量之处**：
  1. **架构前瞻性与理论严格性**：我方用 $H_{128}$ 哈达玛旋转清掉离群波峰（而非脆性的离线 128 离群通道索引，避免 Llama-2/3 掉 8–9 pp），并用 Term 2/3（Fisher 注水 + 边界翻转律）在 6 款现代模型（Llama-3.1/Qwen2.5/Qwen3）14,042 题 MMLU 与 GSM8K 上精确刻画 T1 掉点与混合 `T1/T2` 无损阈值。
  2. **彻底避免 Atom 式主循环部分和浮点反量化**：我方 `Q32` 架构在硬件/RTL 设计中用纯 2 的幂 `E8M0` 移位对齐进 `int64` 累加器，而非每组转 FP16/FP32 累加（注：诚实自查显示，我方商用 GPU `cuda_dp4a_g128_gemm.cu` 第 94–99 行目前仍在按组乘 `float` scale 累加进 `y_acc`，与 Atom 犯了同类“商用 GPU 逐组浮点缩放”妥协；真正的无浮点移位版本在 `cuda_dp4a_g128_i64_exact.cu` 与 `rtl_ucmc_npu`）。
  3. **多规模真机验证**：我方在 H20 与 8–64 卡国产芯片上实测了 0.8B–125B MoE，无大 batch KV 复用仿真水分。
- **本质重叠**：低比特权重+激活+KV 联合压缩的 Roofline 动机、`g=128` 细粒度分组量化、算子融合隐藏在线量化开销。

### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定与方向 A 的可执行启示
- **判定修正**：支持 Claim A.1 保持 **`P / V`**。Atom 虽在 A100/H800 上被 QServe/LiquidGEMM 淘汰，但已在 MLSys 2024 覆盖了 W4A4KV4 融合服务与分组重排范式。
- **方向 A 启示**：Atom 在 `§6 (p.11)` 精准预言了硬件趋势——**Blackwell 通过硬件原生微缩放（MXFP4）消除 Atom 主循环分组反量化税**。这提醒我方方向 A 芯片与体系结构论文：**切勿只拿“对比 A100/H100 软件反量化”当护城河，必须正面迎战硬件 MXFP4 + FP32 累加器**，以“无洞 Radix-16 双切片覆盖全部 256 格点（`Prop 4-FP4`）+ 单一均质 `INT4×INT4` 阵列支持 $S=1/2$ 渐进注水 + `Q32` 零漂移结合律”为核心差异化，并用真实 Blackwell/7nm 同面积同功耗基线证明胜出边界。

---

## 四、对 `CLAIMS_VS_PRIOR_ART.md` 中 Claim A.1 的修订建议汇总

| 审计项 | 原判定 | 建议修订判定 | 核心依据（全部来自一手原文与我方归档 JSON） |
| :--- | :---: | :---: | :--- |
| **A.1：推理服务 W4A16/W4A8 提速** | **P** | **P / V**（先驱强覆盖 + 商用 GPU 对比基线不公平） | 1. **先驱碾压确认**：QServe（A100/L40S 胜 TRT-LLM `1.20–3.47×`）与 LiquidGEMM（H800 `IMAD+XOR` 0.875 inst/elem + ImFP 胜 TRT-LLM v0.16.0 FP8/W4A16 `1.14–1.63×`、胜 QServe `2.90×` 核/`4.95×` 端到端）在商用 NVIDIA GPU W4A8 服务上显著领先我方。<br>2. **基线缺口（V）**：我方 H20 `1.40–1.96×` 仅对比未量化 BF16（且大部分层为 W8A16 而非 W4），未对标 TRT-LLM/Marlin/QServe/LiquidGEMM；Hopper `27B c=32` W4A16 已自承退化至 `0.81×`。<br>3. **我方国产芯片 JSON 诚实核验**：`01_dom_accel_unified_kernel_bench.json` 显示 `W4→W8` 独立解包+W8A8（`472 µs`）慢于纯 W8A8（`328 µs`），`M=1` 融合 W4A16（`160.6 µs`）慢于硬件 W4A8（`69.9 µs`）；我方真实增量仅限于**单份列式渐进位平面省 `27.4 GiB` 零副本显存 + 125B MoE 349 题国产卡系统落地 + `Q32` 0-ULP 确定性**，不应笼统宣称“W4A16/W4A8 推理服务提速”。 |

---

## 五、横向对比总表（我方 A.1 方案 × QServe × LiquidGEMM × Atom）

| 对比维度 | **我方 AllINT4（Claim A.1 相关实现）** | **QServe (`2405.04532`, MLSys'25)** | **LiquidGEMM (`2509.01229`, 2025)** | **Atom (`2310.19102`, MLSys'24)** |
| :--- | :--- | :--- | :--- | :--- |
| **核心精度方案** | 列式多片 Radix-16 `INT4`（$S=1/2$ 渐进混合）+ `E8M0`；H20 测 W4A16/W8A16，国产卡测 W4→W8/W4A16 | **W4A8KV4**（两级渐进分组：SINT8 `[-119,119]` → UINT4 `g=128`/per-ch） | **W4A8KV8**（LQQ：SINT8 `[-119,119]` 平移 UINT8 → UINT4 `g=64`） | **W4A4KV4** 混合精度（128 离群通道 INT8 + 其余 INT4，`g=128` 双侧分组） |
| **反量化/计算核心机制** | Triton 寄存器解包 `W4→BF16`；`cuda_dp4a_g128` (`__dp4a`/`m16n8k32`+float scale)；国产卡 512-bit SIMD 独立 `W4→W8` | 4-way RLP 解包 + 先乘后减（per-ch 融 epilogue；per-group 用 `mul`+`vadd4`）+ 计算感知 `32×32` 重排 | 二补数同余无溢出 **`IMAD + XOR 0x80`**（**0.875 inst/elem**）+ Dual-MMA 1D `LDS.128` + **ImFP 隐式细粒度流水** | 主循环内 INT4/INT8 TC 产出 INT32 后**逐组转 FP16/FP32 累加** + 离群通道静态/动态重排 |
| **数学理论与证明深度** | 三项主方程（微观鸽笼+Fisher 注水+宏观 $\sqrt{\mathrm{KL}}$ 翻转律）+ `Thm 7-Exact` 无溢出充要条件 | 4 行保护域 `[-119,119]` 界推导 + RoPE 可交换 SmoothAttention 恒等式 | 解析流水线代价模型 `Eq.(6)`（$\alpha \le 5.05$）+ 二补数无跨字节进位证明 `Eq.(9–11)` | 无定理、无证明、无解析代价模型（仅定性 Roofline） |
| **有效权重比特开销** | `T1`: `4.0625b`（`E8M0` 8b/128）；`T2`: `8.0625b`；支持 $O(1)$ 同文件零拷贝增删切片 | `~4.094–4.125b`（`g=128`）或 `4.0b`（per-ch）；固定单精度不可原位升位宽 | `4.25b`（`g=64`，含 `s_u8` + `a` 共 16b/64）；固定单精度不可原位升位宽 | `4.25b`（Llama-7B：`128` INT8 通道 + 16b/128 scale）；固定混合精度 |
| **KV Cache 与 Attention** | 国产卡 Bit-Plane INT4 KV 编解码 `500.7/860.7 GB/s`（未融合对比 TRT-LLM）；另有纯整数 `E8M0` 在线 Softmax | **KV4** 动态逐 head + SmoothAttention + 2-op FP16 融合核（A100 胜 TRT-KV8 **`1.29–1.51×`**） | 静态逐通道 **INT8 KV** + FlashAttention-2（未做 KV4，小模型略输 TRT-FP8） | **KV4** 逐 head 非对称 + FlashInfer 融合（RTX 4090 胜 INT8 KV **`1.8×`**） |
| **硬件目标与实测平台** | NVIDIA H20（8 公开模型 0.8B–9B）+ 某国产 AI 芯片（单卡算子 + 8 卡 125B MoE） | **NVIDIA A100-80G & L40S-48G**（7B–72B 8 款模型） | **NVIDIA H800-80G**（7B–70B 含 Mixtral-8x7B 共 8 款模型） | **单张 RTX 4090 24GB**（Llama-7B，大 batch 靠 KV 复用仿真） |
| **端到端峰值吞吐与最强基线对比** | H20 `c=32` 胜 **BF16** `1.40–1.96×`（27B 退化 `0.81×`）；国产卡 125B 349 题胜传统 W4A8 `1.39×`；**无 TRT-LLM 对比** | A100 胜 TRT-LLM v0.9.0 **`1.17–2.38×`**（均值 `1.68×`）；L40S 胜 **`1.39–3.47×`**（均值 `2.36×`）；但在 H800 大 batch 崩塌 | H800 胜 TRT-LLM v0.16.0 **`0.98–1.63×`**（70B `3,695 tok/s`, MoE `10,745 tok/s`）；胜 QServe 核 **`2.90×`**、端到端 **`4.95×`** | RTX 4090 胜自研 Punica FP16 `7.73×` / W8A8 `2.53×`；但在 **A100 比 TRT-W8A8 慢 20–30%**、**Hopper 不可用** |
| **精度验证深度** | 6 模型 × 14,042 MMLU（674K 次）+ 2,638 题配对 GSM8K + 125B 349 题 Agent（含翻转率与负结果） | 10 模型 WikiText2 PPL + Llama-2 5 项零样本（-0.17~-1.03 pp）+ LongBench（-0.14） | **零精度数据披露**（全篇无任何 PPL/准确率表格，代码闭源） | Llama-1 7B–65B PPL/6 项零样本（-0.4~-2.3 pp）；第三方测 Llama-2 暴跌 8–9 pp |
| **确定性与纯整数闭环** | **`Q32` 跨 batch/TP/设备 `0 ULP` 确定性** + 全栈零浮点推理/训练（商用 GPU 吞吐慢） | 无（混合 FP16/FP32，非确定性） | 无（混合 FP16/FP32，非确定性） | 无（主循环内 FP16/FP32 累加，非确定性） |
| **对我方方向 A（芯片/理论）的核心价值** | 需将核心叙事从“商用 GPU W4A8 速度”转向“硬件原生 $\alpha=0$ 可组合位平面芯片 + 精度翻转理论” | 实证标量 CUDA Core 反量化墙（20–90% 开销）与 RoPE 可交换平滑 | 提供最硬的 Hopper 级解析代价模型 `Eq.(6)`（$\alpha \le 5.05$）反衬原生位平面硬件必要性 | 警示 INT4 TC 在商用 GPU 的代际风险及必须正面迎战 Blackwell MXFP4 硬件微缩放 |
