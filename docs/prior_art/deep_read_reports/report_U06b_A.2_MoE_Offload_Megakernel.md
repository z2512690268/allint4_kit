# 深度精读审计报告：`U06b_A.2_MoE_Offload_Megakernel`

- **对应主张编号**：`A.2`（30.5B MoE `<2 GiB` 冷外存 + 0-FP CUDA-Graph/Megakernel）、`A.3`（按路由权重分配精度的逐 token 因果对照与 $g_k^2$ 可加模型证伪）
- **精读文献清单（5/5 全部全文通读，0 漏读）**：
  1. **HOBBIT** (`arXiv:2411.01433v2`, 15/15 页全读)
  2. **EdgeMoE** (`arXiv:2308.14352v2` / IEEE TMC, 16/16 页全读)
  3. **PowerInfer** (`arXiv:2312.12456v2` / SOSP '24, 17/17 页全读)
  4. **MPK** (`arXiv:2512.22219v2` / OSDI '26 AE, 18/18 页全读)
  5. **MonoMoE** (`arXiv:2609.04244v1`, 14/14 页全读)
- **我方核对基线源码与文档**：
  - [qwen3_moe_pure_int_megakernel.cu](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/hardware/kernels/qwen3_moe_pure_int_megakernel.cu)（全 1280 行）
  - [02_intelligence_density_and_honest_boundaries.md](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/science/02_intelligence_density_and_honest_boundaries.md)（全 110 行）
  - [CLAIMS_VS_PRIOR_ART.md](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/prior_art/CLAIMS_VS_PRIOR_ART.md)（全 126 行）

---

## 0. 我方实现与主张现状审计基线（自审快照）

在逐篇对照 5 篇先驱前，先据源码与文档锁定我方真实能力边界（避免任何自我美化）：

1. **架构定位**：[qwen3_moe_pure_int_megakernel.cu](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/hardware/kernels/qwen3_moe_pure_int_megakernel.cu) 通过**单次 `cudaLaunchCooperativeKernel`** 运行 `Qwen3-Coder-30B-A3B`（`L=48, H=2048, N_Q=32, N_KV=4, HD=128, N_INTER=768, E=128, Top-8, V=151936`）的完整 48 层单 token (`B=1`) 解码；全部计算经 `cuobjdump -ptx/-sass` 验证为 **`Kernels=1 | PTX dp4a=144 | SASS IDP=144 | PTX FP=0 | SASS FP/SFU=0`**（含精确 0-ULP 整数倒数 `mk_inv_q30_unit`、恢复余数 `mk_isqrt64`、纯 `int64` Q24 Horner `mk_exp_neg_q24`、无 `__int128` 注意力在线 softmax，以及跨子批次 `__int128` 累加器 `moe_acc_lo/hi`）。
2. **冷外存与位平面嵌套机制**：稠密主干（`QKV/O/Router/LM-Head`）打包为 `int8 + E8M0 (G128)` 常驻显存，MoE 专家存为**单份嵌套平衡 Radix-16 位平面**（`P0` 4-bit + `E8M0` 尺度 + 独立 `P1` 4-bit 残差）；通过主机固定内存零拷贝邮箱 `MegakernelMailbox`（GPU 侧 `__threadfence_system()` + `ld.acquire.sys.global.s32` + `nanosleep.u32`；CPU 侧自旋代理线程运行逐层 `MKLayerLRU` + `cudaMemcpyAsync` 双流 H2D + `cudaEventQuery` 轮询）实现 `Hits 计算 / Miss DMA` 重叠与 L2 一致性 `__ldcg` 读取。关键特性：**若某专家以 `P0` (4-bit) 命中缓存但本次需升精至 `S=2` (8-bit)，主机端仅额外搬运 `P1`（`bytes_p1`）并标记 `slot_has_p1[slot]=1`**（L1236–1242），无需双份存储或整专家重载。
3. **当前实测数字与硬伤（来自 [02_intelligence_density_and_honest_boundaries.md](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/science/02_intelligence_density_and_honest_boundaries.md)）**：
   - `K_hot=0` 纯冷外存峰值显存压至 **`1.91 GiB`（12-kernel CUDA-Graph）/ `1.93 GiB`（Megakernel）**，对比同构 FP16 Megakernel（`73.19 ms`, `3.05 GiB`），`Top-4` 达 `40.78 ms`（`1.79×`）；同显存 `LRU K_hot=32`（`8.73 GiB`）`Top-2` 达 `20.79 ms`（`1.73×`，PCIe 压降 `4.69×`）。
   - **已暴露的系统短板**：(a) 全驻留 `K_hot=128` 底噪下，Megakernel（`20.48 ms`）比 12-kernel CUDA-Graph（`16.14 ms`）反而慢 **`4.34 ms`**，根源在于源码每层插入了 **12–16 次全网格 `grid.sync()` 协同栅栏**（48 层累计 ~600+ 次全网屏障）且仅使用 SIMT `__dp4a`（未使用 Tensor Core / TMA / Warp 专业化）；(b) 严格限死 `B=1` 解码、不支持 Prefill 与 `B>1`；(c) 无跨层专家预取、仅用逐层简单 LRU + 固定秩截断 `r < k_hi`；(d) 子批次舍入 bug（曾导致不同 `K_hot` 下 `59/64–64/64` 漂移）源码虽已改为跨子批次 `__int128` 累加，但待 H20 重测，且仅做单题 64-token 冒烟测试（Step-0 最大 logit 误差 `0.81`），未做 GSM8K/MMLU 完整下游精度评测，也未与 HOBBIT / FP8 / MonoMoE / MPK 实测对比。
4. **A.3 实测结论**：512 题 MMLU 逐题复核、等带宽反向因果对照：等 `6.0b` 下高权 4 专家高精度中位 KL `0.0016` vs 低权 4 专家 `0.0097`（低 `6.0×`，均值 `0.0229` vs `0.1258`，95% CI 不重叠）；等 `5.0b` 下中位 `0.0026` vs `0.0084`（低 `3.3×`）；给低权重专家升精度仅消除 **`2.6%`** 的差距，远低于按 $g_k^2$ 独立可加误差模型预测的 **`15.7%`**。

---

## 1. 论文精读：HOBBIT (`arXiv:2411.01433v2`)

> **论文信息**：Peng Tang, Jiacheng Liu, Xiaofeng Hou, Yifei Pu, Jing Wang, Pheng-Ann Heng, Chao Li, Minyi Guo (SJTU & CUHK). *HOBBIT: A Mixed Precision Expert Offloading System for Fast MoE Inference*. `arXiv:2411.01433v2`, 2024-11-06. 已精读页码：**1–15 / 15（全文）**。

### (1) 核心问题与适用前提
- **核心问题**：解决内存受限边缘设备（边缘服务器 RTX 4090 24GB + PCIe 4.0、端侧 Jetson AGX Orin 32GB 统一内存 + NVMe SSD）运行大规模稀疏 MoE LLM（Mixtral-8x7B 87GB、Phi-MoE 78GB）时，**专家缺失加载延迟占总推理时间 85.5%（RTX 4090）至 94.5%（Jetson Orin）**（Fig. 3a, p. 3）的核心瓶颈。
- **适用前提**：
  - 单批次（`batch size = 1`）边缘连续推理场景（§5.1, p. 9）；
  - 稀疏 MoE 架构，非专家权重（占模型约 4%，Fig. 2b）可常驻 GPU 显存，专家权重驻留 CPU RAM 或 SSD；
  - 依赖“不同专家对当前 token 的门控权重差异显著”以及“相邻层门控输入存在高余弦相似度”（Fig. 7a, p. 5）两个经验前提；
  - 实测仅覆盖粗粒度 `Top-2` MoE（8 专家 / 16 专家）。

### (2) 数学原理、精确公式/定理与证明深度
- **无形式化定理与数学证明**，属经验统计驱动的系统启发式设计。
- **核心公式**：
  - **MoE 聚合**（Eq. 1, p. 2）：$y = \sum_{i=1}^K G(x)_{e_i} E_{e_i}(x)$。
  - **动态重要性代理**：在 Mixtral-8x7B 上统计 $\|G(x)\|$ 与 $\|G(x)E(x)\|$ 的归一化 Pearson 相关系数为 **`0.99`**（Fig. 5a, p. 4–5），据此用门控权重幅值近似专家输出贡献。
  - **Token 级不重要度分数**（Eq. 2, p. 5）：将选中的 $K$ 个专家按归一化 $\|G(x)_{e_i}\|$ 降序排列（$e_0$ 最大），定义
    $$s_{e_i}(x) = \begin{cases} \sum_{j=0}^{i-1} \|G(x)_{e_j}\|, & i > 0 \\ 0, & i = 0 \end{cases}$$
    设置双阈值 $0 \le T_1 \le T_2 \le 1$：$s_{e_i} \le T_1$ 加载高精度版；$T_1 < s_{e_i} \le T_2$ 加载低精度版；$s_{e_i} > T_2$ 直接跳过。注意 Top-1（$e_0$）恒有 $s_{e_0}=0$，永远保持高精度。Mixtral-8x7B 上取 $T_1=0.6, T_2=0.9$，对应 67% 高精度、30% 低精度、3% 跳过（Fig. 5b, p. 5）。
  - **混合精度缺失代价模型**（§3.4, p. 7）：高精度缺失代价为 $C$，低精度缺失代价为 $\frac{B_l}{B_h} C$（如 INT4 替代 FP16 代价为 $\frac{1}{4}C$）。
  - **序列级多维缓存优先级**（Eq. 3, p. 8）：
    $$p_t = w_{\text{lru}} p_t^{\text{lru}} + w_{\text{lfu}} p_t^{\text{lfu}} + w_{\text{lhu}} p_t^{\text{lhu}} + w_{\text{fld}} p_t^{\text{fld}}, \qquad w_{\text{lru}} + w_{\text{lfu}} + w_{\text{lhu}} + w_{\text{fld}} = 1$$
    其中 $p_t^{\text{lru}} = R_t / T$（最近使用时间戳）、$p_t^{\text{lfu}} = F_t / T$（当前序列总频次）、$p_t^{\text{lhu}} = H_t / T$（当前序列**高精度**使用频次，即新提出的 LHU 策略）、$p_t^{\text{fld}} = 1 - \frac{(l_t - l_i + l_n) \bmod l_n}{l_n}$（最远层距离 FLD）。每条新序列开始时重置 LRU/LFU/LHU 记录。

### (3) 数值格式、编码、尺度与比特开销
- **格式与精度档位**（Table 2, p. 9）：复用 `llama.cpp` 现有量化格式，在 RTX 4090 上使用 **`Float16` + `Int4`** 混合替代；在 Jetson AGX Orin 上因 SSD 读速受限使用 **`Int8` + `Int2`** 混合替代。
- **存储与缓存结构开销（关键弱点）**：
  - 在 CPU RAM / SSD 中需**分别独立存放高精度与低精度两套专家副本**（即 `FP16 + INT4` 带来约 **1.25×** 的外存冗余，无单文件嵌套位平面）；
  - GPU 显存侧维护**两个分离的专家缓存区**（高精缓存通常大于低精缓存，Fig. 12, p. 8），无法通过增量拉取低位平面实现原地升精。

### (4) 核心算法、在线/离线开销与复杂度
- **三层联动算法**（§3.1–3.4）：
  1. **Token 级动态专家加载器**（Dynamic Expert Loader）：缓存未命中时由 Expert Scorer 按 Eq. (2) 分档（高精/低精/跳过），推入任务队列由调度线程通过 `read(...)` / `cudaMemcpy()` 异步加载。在线开销极小，复杂度 $O(K \log K)$。
  2. **层间自适应专家预取器**（Adaptive Expert Predictor, §3.3）：利用残差流隐状态在相邻层的高相似性（Next-1 层 Top-1 预测准确率平均 **96%**，Next-2/3 仍约 **90%**，Fig. 7b），将后续 $p$ 层的门控权重矩阵堆叠为一个矩阵通过 **Stacking Computer** 一次性并行前向（耗时几乎不随 $p$ 增长，Fig. 17a；推荐 $p \in [1,3]$）。关键洞察：因 `cudaMemcpy()` 不可中途取消，高精度预取一旦预测错误惩罚极大（Fig. 9c），而预取低精度版本可将误预测惩罚缩减至 $\sim 1/4$（Fig. 9e），并对预测出的专家加 mask 防止被驱逐。
  3. **序列级多维缓存管理器**（Multidimensional Cache Manager, §3.4）：按 Eq. (3) 计算综合优先级驱逐最低者，重点用 LHU 保护高频高精度专家（在单层示例 Fig. 11b 中比 LFU 降 15% 缺失惩罚）。
- **离线开销**：需在校准集上统计不重要度分布确定阈值 $T_1, T_2$，并最小化混合精度缓存缺失惩罚以拟合 4 个超参权重 $(w_{\text{lru}}, w_{\text{lfu}}, w_{\text{lhu}}, w_{\text{fld}})$；需离线量化并持久化第二份低精度权重文件。

### (5) 硬件/内核/系统实现
- **代码实现**：基于 `llama.cpp` 扩展约 **8,000 行 C++/C 代码**（§4, p. 8），非专家权重常驻 GPU，全部专家放 CPU RAM 或 SSD。
- **双执行模式**（Fig. 13, p. 8–9）：
  - **GPU-centric 模式**（主力）：主线程 GPU 算，调度线程通过 PCIe/SSD 加载缺失专家；
  - **CPU-GPU cooperative 模式**：缺失时主线程将激活传给 CPU helper 线程直接用 CPU 算完再传回输出（借鉴 Fiddler）。
- **底层核特征**：完全依赖 `llama.cpp` 逐算子发射的传统浮点/混合量化 CUDA 核与主机 `cudaMemcpy()`，无 CUDA-Graph、无持久化 Megakernel、无纯整数零浮点保证。

### (6) 实验规模、模型、基准与精确量化结果
- **硬件平台**（§5.1, p. 9）：(1) RTX 4090 (24GB VRAM, 256GB RAM, 64 核 CPU, PCIe 4.0 32GB/s)；(2) Jetson AGX Orin (32GB 统一内存, 12 核 CPU, Samsung 980 PRO NVMe SSD 实测读速 ~3,000 MB/s)。
- **模型**（Table 1, p. 9）：`Mixtral-8x7B`（45B 总参 / 14B 激活, 87GB, 32L, 8 专家, Top-2）与 `Phi-MoE`（42B 总参 / 6.6B 激活, 78GB, 32L, 16 专家, Top-2）。
- **速度结果**（Alpaca 60 样本，输入/输出 `[16,32], [16,128], [128,32], [128,128]`, `B=1`，Fig. 14–15, p. 10–11）：
  - **Jetson AGX Orin (`Int8+Int2`)**：解码速度平均比 `Llama.cpp` 快 **`13.0×`**（Mixtral）/ **`18.9×`**（Phi-MoE），Prefill 延迟降 `79%` / `80%`；比 `MoE-Infinity` 快 **`3.64×`** / **`9.93×`**，Prefill 降 `60%` / `72%`。
  - **RTX 4090 (`Float16+Int4`)**：解码速度比 `MoE-Offloading` 快 **`3.21×`** / **`3.29×`**（Prefill 降 `51%` / `54%`）；比 `MoE-Infinity` 快 **`2.30×`** / **`3.92×`**（Prefill 降 `14%` / `29%`）。
  - **RTX 4090 + CPU 协同模式**：解码比 `Llama.cpp` 快 `1.31×` / `1.42×`（Prefill 降 `25%` / `40%`）；比 `Fiddler` 为 **`0.99×`**（Mixtral 略慢因 llama.cpp CPU 算单专家 5ms vs Fiddler PyTorch 3ms）与 **`1.46×`**（Phi-MoE，Prefill 降 `42%` / `85%`）。
- **精度结果**（Table 3, p. 10，均下降 ≤ 1%）：
  - `Mixtral-8x7B`：FP16 GSM8K `0.52` / TruthfulQA `(0.49, 0.94)` → FP16+Int4 `0.51` / `(0.49, 0.93)`；Int8 `0.52` / `(0.50, 0.91)` → Int8+Int2 `0.51` / `(0.52, 0.90)`。
  - `Phi-MoE`：FP16 `0.83` / `(0.82, 0.92)` → FP16+Int4 `0.82` / `(0.82, 0.93)`；Int8 `0.83` / `(0.82, 0.93)` → Int8+Int2 `0.83` / `(0.82, 0.93)`。
- **消融实验**（§5.5, Fig. 16–18, p. 11–12）：
  - 动态加载机制单独提速：**`1.19×–1.57×`**（Orin 最高，4090+CPU 最低）；
  - 自适应预取：Prefill 降延迟 `~10%`；Decode 在纯 FP16 下仅 `1.01×`（Mixtral）甚至拖慢 Phi-MoE，叠加动态低精后提速约 **`1.05×`**；
  - 多维缓存策略：总缺失惩罚比 LRU 降 **`4.69%–8.68%`**，比 LFU 降 **`2.13%–4.19%`**；序列级 LFU 比模型级 LFU 命中率高 `4.5%`。

### (7) 对方方案的已知局限与盲区
1. **双副本存储与分离缓存浪费**：必须同时存储高低精度两套独立专家文件并划分两个分离 GPU 缓存区，既增加 25%–50% 存储/内存开销，也无法像嵌套位平面那样在低精命中时仅增量传输 `P1`。
2. **仅验证粗粒度 `Top-2` 模型与 `B=1`**：未测试现代细粒度 MoE（如 Qwen3-30B-A3B / DeepSeek-V3 的 128–256 专家、`Top-8`）；在 `Top-2` 下 $e_0$ 恒高精、仅 $e_1$ 可降精，无法揭示多专家间的非线性误差耦合。
3. **缺乏严格的因果对照与机理分析**：仅以相关性 `r=0.99` 与宏观任务均值（GSM8K/TruthfulQA）佐证，未做等带宽反向分配对照（高权低精 vs 低权高精），未报告逐 token KL 分布长尾，也未检验 $g_k^2$ 误差可加性是否成立。
4. **超参依赖离线校准且未做深度算子融合**：阈值 $T_1, T_2$ 与缓存权重 $w$ 需每模型离线调参；底层仍是逐算子发射与浮点反量化核，未报告 `<2 GiB` 极限显存压榨能力，且论文正文中缺失绝对 `tok/s` 精确数值表（仅以小柱状图 Fig. 14–15 呈现）。

### (8) 与我方对应方案的硬核逐维对照
- **对方明显领先/碾压我方之处**：
  1. **系统完整性与边缘实测广度**：完整支持 Prefill + Decode、SSD/RAM 多级存储、CPU-GPU 协同计算，并在真实边缘设备（RTX 4090 / Jetson Orin）对比了 6 个 SOTA 系统（Transformers, DeepSpeed, Llama.cpp, MoE-Offloading, MoE-Infinity, Fiddler），还报告了完整的 GSM8K 与 TruthfulQA 精度评测（Table 3）；而我方仅测 H20 `B=1` Decode 对同构 FP16，缺外部竞品对标与完整下游基准。
  2. **跨层预取与缓存策略**：HOBBIT 拥有 Stacking Computer 跨层预取（96% Top-1 准确率）和 LHU+FLD+LRU+LFU 四维序列级缓存策略；我方仅实现最基础的逐层 LRU，无任何跨层预取，也无 LHU 区分高/低精缓存价值。
  3. **动态门控质量阈值 vs 固定秩截断**：HOBBIT Eq. (2) 根据实际累积门控概率质量 $s_{e_i}(x) \le T_1$ 自适应决定每 token 高精度专家个数（甚至支持跳过极低权专家）；我方内核源码 `const bool need_s2 = (r < k_hi);` 是写死的静态秩截断（如固定 Top-2 / Top-4）。
- **我方真实领先 / 窄增量之处**：
  1. **单份嵌套位平面 + 增量升精 (`P1`-only DMA)**：我方只存一份 `P0+P1` 嵌套位平面，当缓存中 `P0` (4-bit) 命中但当前 token 需要 8-bit 时，仅搬运 `P1` 残差平面并就地升级该槽位（[qwen3_moe_pure_int_megakernel.cu](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/hardware/kernels/qwen3_moe_pure_int_megakernel.cu#L1236-L1242)），彻底消除了 HOBBIT 的双副本存储冗余与分离缓存碎片。
  2. **极限显存压缩与单核零浮点确定性**：我方在 `Qwen3-Coder-30B-A3B`（128 专家 Top-8）上将峰值显存压至 **`1.91–1.93 GiB`**，且全 48 层解码达成 **`PTX/SASS FP=0`** 机器码级纯整数执行与单核持久化零驱动邮箱同步。
  3. **主张 A.3 的严格因果证伪**：我方在 `Top-8` 细粒度 MoE 上用等带宽反向对照（512 题 MMLU + 95% CI）证明高权高精度中位 KL 低 `6.0×`（6.0b）/ `3.3×`（5.0b），且证伪了 $g_k^2$ 可加模型（低权升精仅消 2.6% 差距 vs 理论 15.7%），这是 HOBBIT 完全未触及的定量因果发现。
- **本质重叠**：**核心思想“在 MoE 专家外存场景下，依据当前 token 的门控权重动态决定专家加载精度以压缩 PCIe/IO 带宽”与 HOBBIT 本质完全重叠**（HOBBIT 于 2024 年 11 月发表在先）。

### (9) 判定修正与对方向 A 的可执行启示
- **对 `CLAIMS_VS_PRIOR_ART.md` 的影响**：
  - **A.2**：维持 **`P`**，且必须**补标 `V`**（变为 `P / V`），同时把我们的增量描述从笼统的“机器码 0-FP 性质”精确化为“**单份嵌套位平面增量升精 (`P1`-only DMA) + 全模型持久化核内零驱动邮箱外存 (`<2 GiB`) + 全栈 `PTX/SASS FP=0`**”，并如实注明未与 HOBBIT 实测对标、无跨层预取/LHU。
  - **A.3**：维持 **`N`（窄而真实）**。精读确认 HOBBIT 仅报告相关性 `0.99` 与宏观精度，未做等带宽反向因果对照，也未做 $g_k^2$ 可加性检验。
- **方向 A 可执行启示**：
  1. 在我方 CPU 代理与 Megakernel 中，将硬编码 `r < k_hi` 升级为 HOBBIT 式累积门控质量阈值 $s_{e_i}(x) \le T_1$，并在缓存替换中引入 **LHU + 位平面降级驱逐**（优先先驱逐某槽位的 `P1` 释放 50% 显存而非整专家驱逐——这是单份嵌套位平面独有、HOBBIT 双缓存做不到的协同创新！）。
  2. 理论发文切入点：把 A.3 的 `2.6% vs 15.7%` 非可加性现象扩展至多模型（Top-2 Mixtral + Top-8 Qwen3/DeepSeek），用高阶交叉项/残差流几何解释为何低权专家量化噪声几乎不进入主表征子空间，形成区别于 HOBBIT 启发式工程的硬核理论论文。

---

## 2. 论文精读：EdgeMoE (`arXiv:2308.14352v2` / IEEE TMC)

> **论文信息**：Rongjie Yi, Liwei Guo, Shiyun Wei, Ao Zhou, Shangguang Wang, Mengwei Xu (BUPT, UESTC, ZGC Lab). *EdgeMoE: Empowering Sparse Large Language Models on Mobile Devices*. `arXiv:2308.14352v2` (IEEE TMC), 2025-03-07. 已精读页码：**1–16 / 16（全文）**。

### (1) 核心问题与适用前提
- **核心问题**：在内存极度受限（1.5–3 GB 预算）的移动端/嵌入式设备（Jetson TX2 8GB、树莓派 4B 8GB、小米 14 手机 16GB）上，从外部存储（SSD / HDD / SD 卡）按需换入 MoE 专家时，解决参数膨胀导致的 OOM 与磁盘 I/O 延迟高达计算 3.2×–4.1× 的瓶颈（§II-B, Fig. 3, p. 3–4）。
- **适用前提（论文明确自承的硬边界，§III-A, p. 5）**：
  - **仅适用于单请求自回归解码阶段（单步 token 数 = 1）**；明确声明**不适用于 Prefill 阶段和多请求批处理（`tokens > 1`）**；
  - 兼容动态路由（Switch Transformers, GLaM）与静态路由（Hash layer, Expert Choice）；
  - 假设用户可指定软性精度容忍度 $P$（如 2% Rouge-2 损失）和内存预算 $M$，并允许在多 GPU 服务器上执行约 8–29 分钟的离线校准与剖析。

### (2) 数学原理、精确公式/定理与证明深度
- **无形式化定理与数学证明**，属统计剖析 + 启发式流水线调度。
- **核心观察与公式**：
  - **激活路径幂律分布**（§II-B(5), Fig. 4, p. 4）：尽管训练均衡损失使单个专家的边际激活频率几乎均匀，但跨所有层的完整“专家激活路径”服从强幂律——**前 20% 高频路径覆盖超过 99% 的 token 激活**（ST-base-8/16 on SAMsum, GLUE）。
  - **跨层条件概率预测**（§III-C1, Fig. 8, p. 6–7）：利用跨层非独立性估计 $P(E_n = i \mid E_0, E_1, \dots, E_{n-1})$，实践中截断为前两层条件统计字典（如 $P(E_3=5 \mid E_1=3, E_2=1) = 87.1\%$；已知前 3 层时 Decoder Top-2 累积命中率达 `93.1%`）。
  - **层距离加权频次驱逐策略**（§III-C2, p. 7）：对第 $i$ 个 MoE 层的第 $j$ 个专家定义驱逐得分
    $$L_{i,j} = -\frac{f_{i,j}}{(S - i + I) \bmod S}$$
    其中 $I$ 为当前 MoE 层号，$S$ 为 Decoder MoE 总层数，$f_{i,j}$ 为历史激活频次（Encoder 专家置 $f_{i,j}=0$ 以便立刻驱逐）。$L_{i,j}$ 越大（频次越低或离当前层循环距离越远）越优先驱逐。

### (3) 数值格式、编码、尺度与比特开销
- **专家权重**：离线静态逐专家混合精度**逐通道线性量化**（`INT2 / INT4 / INT8` + 每通道 `float16` 缩放因子，§III-B, p. 5）。不直接以整数执行，**每次加载后必须先反量化回 `FP32` 再计算**（Jetson TX2 上 GPU 反量化反而更慢，故改在 CPU 上反量化，耗时占纯 I/O 的 `2.7%`，p. 5 & p. 8）。
- **非专家权重**：Jetson/RPi 端实测枚举 GPTQ（INT4/INT8/FP16/FP32）后倾向保留高精度（如 FP16/FP32，§III-B p. 6）；手机端（MiniCPM-MoE-8x2B）采用每 32 元素分组的 INT4 量化（§IV-B, p. 11）。
- **存储压缩**（Table II, p. 10）：ST-base-8 从 `2.43 GB` 压至 **`0.81 GB`**（`3.03×` vs IO-FREE，`1.11×` vs IO-QEXP）；ST-base-16 从 `4.12 GB` 压至 **`0.95 GB`**。

### (4) 核心算法、在线/离线开销与复杂度
- **离线阶段（在 8×A40 上耗时 `7.7–28.7 分钟`，Table I p. 8）**：
  1. **逐专家灵敏度热图剖析**：将全部专家置为 INT4，逐一将单个专家降为 INT2 并在验证集（410 条 Xsum + 409 条 SAMsum）测 Rouge-2 损失（Fig. 7a），按灵敏度排序；
  2. **迭代位宽搜寻**：先确定全局上下界位宽，再从最不敏感的 Top-$K$ 专家开始逐步降位宽至 INT2，反复验证全模型精度直至逼近容忍阈值 $P$（复杂度与专家总数 $L \times E$ 呈线性验证成本）；
  3. **马尔可夫激活字典构建**：多数据集跑推理记录前两层专家 ID → 下一层专家概率分布字典。
- **在线阶段**：
  - 独立 I/O 线程绑定 CPU 小核，按前两层已激活专家查字典，按概率降序机会主义预取 1–3 个专家并与当前层计算流水重叠（Fig. 9）；若预测失败，重新按需加载正确专家（**预测失败不引入精度损失**，最坏退化为按需加载，p. 7 & p. 10）。

### (5) 硬件/内核/系统实现
- **原型 1（嵌入式）**：约 **1,000 行 Python 代码** 构建于 HuggingFace `transformers` + PyTorch + CUDA 之上（§IV-A, p. 7–8），用 Python dict/map 管理专家缓冲区，独立线程预取，Jetson TX2 上用 CPU 做反量化。
- **原型 2（手机端）**：集成于团队自研 C++ 引擎 `mllm` [92]，运行于小米 14（Snapdragon 8Gen3, 4 大核 CPU 多线程, 16GB RAM）。
- **底层短板**：完全无自定义融合 CUDA/INT 算子，无 CUDA-Graph，无持久化核，实测延迟处于百毫秒至数秒级。

### (6) 实验规模、模型、基准与精确量化结果
- **模型**（Table I, p. 8）：6 个 Switch Transformers Encoder-Decoder 模型（`ST-b-8/16/32/64/128` 0.4B–7.1B 与 `ST-l-128` 26B，均 `Top-1`）+ `GPTSAN`（0.6B, 16 专家, `Top-2` Decoder-only）+ 手机端 `MiniCPM-MoE-8x2B`（Table IIIb 总专家数 320，即 40 层×8 专家）。
- **硬件与存储**（§IV-A, p. 8）：Jetson TX2（SSD 550/520 MB/s 或 HDD 50/20 MB/s）、Raspberry Pi 4B（SanDisk Ultra SD 卡）、Xiaomi 14。
- **内存占用**（Fig. 10, p. 8–9；Table III, p. 11）：
  - 比 `IO-FREE` 节省 **`2.1×–38.6×`** 内存，比 `IO-QFREE` 节省 **`0.8×–24.3×`**（注：论文第 2 页引言误写为 `1.05×–1.18×`，与第 8 页实测正文矛盾）；
  - 典型运行预算 `1.6–3.5 GB`（如 ST-base-16 在 `1.8 / 2.0 / 2.2 GB` 缓存 `11 / 22 / 33` 个专家；MiniCPM-8x2B q4 在 `4 / 5 / 6 GB` 缓存 `40 / 80 / 120` 个专家）。
- **端到端解码延迟 TPOT**（Fig. 11, p. 9–10）：
  - **Jetson TX2 (SSD)**：比 `IO-EXP` 快 **`2.64×–3.03×`**，比 `IO-QEXP` 快 **`1.19×–2.12×`**，比 `STI` 快 **`1.22×–2.77×`**；绝对延迟 `ST-b-8` 为 **`0.245 s/tok`**，`ST-l-128` 约 `0.7–1.2 s/tok`。
  - **Jetson TX2 (HDD)**：比 `IO-EXP` 提速放大至 **`4.49×–4.76×`**。
  - **Raspberry Pi 4B**：比 `IO-EXP` 快 **`2.55×–3.25×`**（绝对延迟约 `1–6 s/tok`）。
  - **Xiaomi 14 (`MiniCPM-8x2B q4`, Fig. 15, p. 11)**：省 `63%` 内存（vs IO-FREE），提速 `25%`（vs IO-QEXP）。
- **精度结果**：
  - Table II（Rouge-2）：`ST-b-8` `0.221 → 0.219`（-0.89%）；`ST-b-16` `0.245 → 0.240`（-1.95%）；相比 `STI` 暴跌 20%–25.1%。
  - Table IV（`MiniCPM-8x2B`, 离线用 refinedweb / c4）：Winogrande `66.0 → 65.8 / 64.8`、HellaSwag `75.1 → 74.8 / 74.3`、MMLU `50.2 → 49.1 / 48.9`、PIQA `77.3 → 77.2 / 77.1`。
- **能耗与消融**：能耗比 `IO-FREE` 平均增加 `17%`（最低 `1.1%`，Fig. 13）；消融（ST-b-8 on TX2, §IV-D p. 12）：Baseline `0.789s / 2.5GB` → `+Q` `0.392s / 1.21GB` → `+Q+P` `0.305s / 0.78GB` → `+Q+P+C` **`0.245s / 0.81GB`**。

### (7) 对方方案的已知局限与盲区
1. **静态专家位宽无法随输入动态调整**：论文明确放弃运行时动态位宽选择（§III-A, p. 4），导致同一专家在不同 token 扮演核心角色或边缘角色时被迫使用相同比特数；且依赖离线数据集敏感度剖析，跨领域泛化受限。
2. **马尔可夫路径字典在现代细粒度 `Top-8` MoE 上组合爆炸**：对 `Top-1`（8–16 专家）建两层历史字典可行，但对 `128` 专家 `Top-8` 模型（单层 $\binom{128}{8} \approx 1.4\times 10^{12}$ 种组合），精确路径字典完全不可行。
3. **计算侧严重落后**：在 PyTorch/Python 中执行 CPU 反量化→FP32 矩阵乘，吞吐仅 `1–4 tok/s`，远未触及硬件带宽/算力极限，且不支持 `B>1` 与 Prefill。
4. **评估偏重早期架构**：7 个主力模型中 6 个是 2021 年的 `Switch Transformers`（Encoder-Decoder `Top-1`），仅在修订版手机实验补了 `MiniCPM-MoE-8x2B`。

### (8) 与我方对应方案的硬核逐维对照
- **对方领先我方之处**：
  1. 面向真实低功耗端侧（Jetson TX2、树莓派、安卓手机）与极慢外部存储（SSD/HDD/SD 卡）完成了含能耗测量的完整系统验证；
  2. 提出基于循环层距离的驱逐公式 $L_{i,j}$ 与跨层专家预取流水线（虽然其字典法难迁至 Top-8）；
  3. 报告了多数据集跨域校准敏感度（Table IV：MMLU/HellaSwag/Winogrande/PIQA）。
- **我方明显领先 / 窄增量之处**：
  1. **动态逐 token 位平面按需精化 vs 静态离线固定位宽**：我方能在每个 token 上依据路由结果动态决定拉取 `P0` (4-bit) 或 `P0+P1` (8-bit)，且无需 30 分钟离线敏感度搜索与特定下游数据集绑定；
  2. **原生纯整数融合执行 vs CPU 反量化回 FP32**：我方在 `30.5B` 现代 `Top-8` MoE 上以全纯整数 `__dp4a` 单核/CUDA-Graph 达到 `24–52 tok/s`（`19–41 ms/tok`），且在 `<2 GiB` 显存下运行的是 30.5B 现代模型（EdgeMoE 在 1.8–2.2 GB 下跑的是 0.4B–0.9B Switch Transformer）；
  3. **A.3 因果验证**：EdgeMoE 仅做离线单专家静态扰动热图，完全没有 token 级路由权重精度的因果验证。
- **本质重叠**：非专家常驻高速内存 + 专家冷外存按需换入 + 差异化专家量化降 I/O 的宏观架构思想（EdgeMoE 2023 年 8 月提出，是该方向最早先驱之一）。

### (9) 判定修正与对方向 A 的可执行启示
- **对 `CLAIMS_VS_PRIOR_ART.md` 的影响**：
  - **A.2**：确认 `P`（EdgeMoE 已确立“非专家常驻 + 专家外存 + 混合精度降 I/O”范式）。
  - **A.3**：EdgeMoE 是静态专家敏感度，未涉足 token 级路由权重动态分级，不影响 A.3 的 `N` 判定。
- **方向 A 可执行启示**：
  - 结合 EdgeMoE 的“静态专家敏感度异质性”与我方/HOBBIT 的“动态路由权重异质性”——未来芯片与系统可将静态最冷/最鲁棒专家在存储侧直接裁去 `P1`（只存 4-bit），而对高频关键专家保留嵌套 `P0+P1`，同时在跨层驱逐中引入 EdgeMoE 的循环层距离项 $(S - i + I) \bmod S$（在全模型共享统一显存池而非每层固定 `K_hot` 槽位时尤为有效！）。

---

## 3. 论文精读：PowerInfer (`arXiv:2312.12456v2` / SOSP '24)

> **论文信息**：Yixin Song, Zeyu Mi, Haotong Xie, Haibo Chen (SJTU IPADS). *PowerInfer: Fast Large Language Model Serving with a Consumer-grade GPU*. SOSP '24 / `arXiv:2312.12456v2`, 2024-12-12. 已精读页码：**1–17 / 17（全文）**。

### (1) 核心问题与适用前提
- **核心问题**：在配备单张消费级 GPU（RTX 4090 24GB 或 RTX 2080Ti 11GB）的个人电脑上，以低延迟本地推理超出显存容量的**稠密大语言模型**（7B–175B），解决 GPU-centric 卸载被 PCIe 带宽（>99.5% 耗时）拖死与层切分混合卸载（`llama.cpp`）被 CPU 计算（98% 耗时）拖死的“局部性失配”问题（§2.2, Fig. 3, p. 4）。
- **适用前提（强依赖激活稀疏度！）**：
  - 面向 **稠密 Transformer 的神经元级激活稀疏性**（非显式 MoE）；
  - 高度依赖 **ReLU / ReGLU / dReLU** 激活函数带来的 **70%–98% 神经元稀疏度**（Table 3, p. 10）；在主流 **SwiGLU** 模型（稀疏度仅 40%–53%）上收益大幅缩水；
  - 适用于小批次（`B < 32`，特别是 `B=1`）本地延迟敏感场景，且主机配备多核支持 AVX2 的桌面 CPU 与充足主存（64–192 GB）。

### (2) 数学原理、精确公式/定理与证明深度
- **两项核心经验洞察**：
  - **Insight-1（神经元激活幂律与跨任务稳定性，§3.1, Fig. 4–5, p. 4–5）**：在 1M Wikipedia token 上统计，单层 MLP 中 `26%`（OPT-30B ReLU）、`43%`（LLaMA2-ReGLU-70B）、`69%`（LLaMA2-SwiGLU-70B）的神经元贡献了 **80%** 的总激活；全模型维度分别为 `17%`、`26%`、`75%`。不同下游任务（PIQA / ARC-easy / TruthfulQA / BoolQ）中 Top-20% 热神经元重合度 **`>90%`**。
  - **Insight-2（小批冷神经元 CPU 直算快于 PCIe 搬运，§3.2, Fig. 6, p. 5）**：当 `B < 32` 且仅需计算少量冷神经元（10% MLP / 60% Attn）时，CPU AVX2 直接计算快于 PCIe 传权重到 RTX 4090 再算。
- **离线神经元放置整数线性规划（ILP）模型**（§6.2–6.3, Table 2, Eqs. 1–8, p. 8–9）：
  - 神经元影响度量（Eq. 1）：$v_i = f_i$（离线统计激活频次）；
  - 目标函数（Eq. 2）与唯一归属约束（Eq. 3）：
    $$\max \sum_{e \in N} a_{\text{GPU}, e} v_e, \qquad \text{s.t. } \sum_{i \in \{\text{CPU}, \text{GPU}\}} a_{in} = 1\;\;(\forall n \in N)$$
  - 通信收益平衡约束（Ineq. 4 & Eq. 5）：
    $$C_l \cdot T_l^{\text{GPU}} + T_{\text{sync}} \le C_l \cdot T_l^{\text{CPU}}, \qquad T_i^j = \frac{M_i}{\text{Bandwidth}_j}$$
  - 内存容量约束（Ineq. 6）与每层要么全放 CPU 要么至少放 $C_l$ 个神经元上 GPU 的二值大-$K$ 约束（Ineqs. 7–8）：
    $$\sum_{n \in N} a_{jn} M_n < M\text{Cap}_j, \qquad C_l y_l \le \sum_{e \in N_l} a_{\text{GPU}, e} \le K y_l \quad (y_l \in \{0,1\})$$
- **数学深度**：标准组合优化建模（ILP 为 NP-complete，工程上将每层 64 个相近影响力的神经元打包成一个 batch，使变量规模从数百万降至数万，~10 秒内求解近似解，§6.3.3 p. 9）；无收敛或误差界定理。

### (3) 数值格式、编码、尺度与比特开销
- **模型格式**（§8.1, p. 10）：支持 `FP16` 与 `INT4`（沿用 `llama.cpp` 量化格式），中间激活保持 **`FP32`**。
- **额外存储/显存开销**：
  - **自适应在线稀疏预测器（常驻 GPU 显存）**：单隐层 MLP，占原模型总参数量的 **`4.88%–8.68%`**（平均 **`7.09%`**，Table 6 p. 13：OPT-13B 占 `0.88B / 6.71%`，OPT-66B 占 `3.23B / 4.88%`，Falcon-40B 占 `3.63B / 8.68%`，LLaMA-70B 占 `5.66B / 8.08%`）；
  - **神经元索引映射表**：将切分后神经元映射回原矩阵位置，OPT-175B 仅占 ~`9 MB`（§5.2, p. 7）；
  - **KV Cache 放在 CPU 内存**（§7, p. 9），以腾出更多 GPU 显存存放热神经元。

### (4) 核心算法、在线/离线开销与复杂度
- **离线阶段**：
  1. 在通用语料（C4 / Wikipedia）上插桩剖析各层神经元激活频次；
  2. **自适应预测器迭代训练**（§5.1, Fig. 9, p. 6–7）：按各层稀疏度与偏斜度动态调节预测器隐层维度，迭代缩小尺寸直至 WikiText-2 困惑度误差 `<0.1%`（准确率 `>95%`）。**离线训练需在多 GPU 上耗费数小时**（§7, p. 9）；
  3. 求解 64-神经元分批 ILP 放置策略（~10 秒）。
- **在线阶段**：
  - 静态分配热神经元常驻 GPU、冷神经元常驻 CPU（**运行时不搬运权重！**）；
  - 构建全局算子 DAG 队列，由主机侧 GPU Executor 与 CPU Executor 两个 pthread 调度并发计算：在线预测器先判活，GPU 算激活热神经元、CPU 用 AVX2 算激活冷神经元，仅回传极小的激活向量结果至 GPU 合并（§5.3, Fig. 8）；
  - **神经元感知稀疏算子**（§5.4, p. 7–8）：直接按预测掩码跳过非活跃行/列做向量-向量计算，免去 cuSPARSE/Flash-LLM 的稀疏格式转换开销。在线预测器耗时占比 **`<10%`**（Fig. 17, p. 13）。

### (5) 硬件/内核/系统实现
- **代码实现**：在 `llama.cpp` 上新增 **4,200 行 C++/CUDA**（含 10 个 CPU/GPU 神经元感知稀疏算子：GPU 每 thread block 独立处理一组神经元免跨块同步，CPU 多核 AVX2 向量化）+ **400 行 Python**（基于 `transformers` 的离线剖析与 ILP 求解器）（§7, p. 9）。
- **Prefill 策略**：长输入时所有神经元几乎全被激活，PowerInfer 在 Prefill 退回稠密 GPU 计算，仅在 Decode 阶段启用稀疏混合执行（§8.2, p. 11）。

### (6) 实验规模、模型、基准与精确量化结果
- **硬件**（§8.1, p. 9）：`PC-High`（i9-13900K 8 核 5.4GHz, 192GB RAM 67.2 GB/s, RTX 4090 24GB, PCIe 4.0）；`PC-Low`（i7-12700K, 64GB RAM 38.4 GB/s, RTX 2080Ti 11GB, PCIe 3.0）。
- **模型**（Table 3, p. 10）：`OPT-7B/13B/30B/66B/175B` (ReLU 96–98%)、`Bamboo-7B` (dReLU 90%)、`Falcon-ReLU-40B` (95%)、`LLaMA2-ReGLU-7B/13B/70B` (70–82%)、`Qwen1.5-4B` / `LLaMA2-13B` / `Yi-34B` (SwiGLU 40–53%)。
- **FP16 端到端速度**（Fig. 10–11, p. 10）：
  - `PC-High`：平均 **`8.32 tok/s`**，最高 **`16.06 tok/s`**，平均比 `llama.cpp` 快 **`7.23×`**（Falcon-40B 最高 **`11.69×`**），比 `SpecInfer` 快 **`6.19×`**；GPU 承担活跃神经元比例从 `20%` 升至 **`70%`**（Fig. 12）；
  - `PC-Low`：平均快 **`4.71×`**（最高 `7.06×` vs llama.cpp；`5.97× / 7.47×` vs SpecInfer）；
  - 对标 A100 vLLM（Fig. 18, p. 13）：`OPT-30B` 在 input=1 时达 A100 速度的 **`82%`**（仅慢 18%；input=64 慢 28%），`Falcon-40B` 慢 23%（input=1）/ 29%（input=64）。
- **INT4 端到端速度**（Fig. 13, p. 11）：`PC-High` 平均 **`13.20 tok/s`**、峰值 **`29.08 tok/s`**（平均 `2.89×`、最高 `4.28×` vs llama.cpp；`OPT-175B INT4` 约 **`1.9–2.0 tok/s`**, `2.66×`）；`PC-Low` 平均 `5.01×`、最高 **`8.00×`**。
- **Batching 与长输入**：Falcon-40B 从 `B=1` (`11.69×`) 降至 `B=32` (`4.38×`, Fig. 14)；1.5K 输入 / 256 输出下仍保持 `2.50×–5.69×`（Table 4, p. 11）。
- **SwiGLU 真实降幅**（Table 8, p. 13）：`Yi-SwiGLU-34B` (`PC-High`) 仅 **`1.7 tok/s` (`1.7×`)**，`LLaMA2-SwiGLU-13B` (`PC-Low`) 仅 **`3.1 tok/s` (`1.5×`)**（对比 `OPT-30B ReLU` `12.0 tok/s / 10.9×`）。
- **精度结果**（Table 7, p. 13，5 项基准平均）：`OPT-7B` `39.69% → 39.67%`；`OPT-13B` `40.21% → 40.48%`；`LLaMA-ReGLU-13B` `51.73% → 50.79%`（GSM8K `25.40% → 23.90%`, `-1.50%`）；`Falcon-40B` `56.23% → 55.95%`（GSM8K `21.99% → 20.45%`, `-1.54%`）；`LLaMA-ReGLU-70B` `66.99% → 66.57%`。OPT-7B 误预测输出余弦偏差约 `0.4%`（§8.5, p. 14）。

### (7) 对方方案的已知局限与盲区
1. **非 MoE 架构，且被激活函数强绑定**：在主流非 ReLU（SwiGLU）稠密模型上，激活幂律急剧平缓（75% 神经元才覆 80% 激活），加速比骤降至 `1.5×–1.7×`；若直接套用于 MoE，因 MoE 训练均衡损失使专家边际频次均匀，静态热/冷切分策略会严重失灵（这正是 HOBBIT/EdgeMoE 必须做动态缓存与按需换入的根本原因）。
2. **数小时多 GPU 预测器离线训练 + 5%–9% GPU 显存税**：每换一个模型或微调版本都要重训几十层 MLP 预测器，且预测器常驻显存本身就吃掉数 GB（如 70B 模型预测器占 `5.66B` 参数）。
3. **近似跳过带来不可控精度抖动**：预测器漏判活跃神经元直接丢弃计算，导致 GSM8K 下降达 `1.5%`，无精确回退机制，也不支持逐比特确定性。
4. **CPU 计算瓶颈与无 Megakernel 融合**：KV Cache 放 CPU 内存，在长上下文注意力与大 batch 下 CPU 成为死瓶颈；仍使用逐算子浮点/FP32 激活执行。

### (8) 与我方对应方案的硬核逐维对照
- **对方领先我方之处**：
  1. **零 PCIe 权重搬运的 CPU-GPU 协同计算范式**：对极度稀疏的冷权重，PowerInfer 验证了小批下 CPU 直接算冷权重并仅传回激活向量（KB 级）可彻底消除 GB 级 PCIe 权重传输，这对 `B=1` 冷外存极具启发（类似 Fiddler/HOBBIT 协同模式，而我方当前纯 GPU-centric 仍通过 PCIe 搬运全部缺失专家）；
  2. **离线 ILP 带宽-容量联合建模**与 **SOSP 级别的完备评估**（涵盖 `B=1..32`、175B 规模、P95/P99 尾延迟、5 大下游精度基准、A100 跨代性价比对标）。
- **我方领先 / 差异化之处**：
  1. **零离线预测器训练、零显存税、零架构改造**：MoE 天然拥有显式轻量 Router，我方直接利用原生路由结果，无需像 PowerInfer 那样耗数小时训练并常驻 `5%–9%` 额外预测器参数，也不要求模型改成 ReLU；
  2. **极限 `<2 GiB` 显存 + 单份嵌套位平面 + 全栈 0-FP 单核**：PowerInfer 在 11GB/24GB GPU 上必须把大量热神经元和 5%–9% 预测器塞满 GPU 显存（11GB 上 GPU 负载即跌至 42%），且不涉及位平面变精度与纯整数机器码零浮点。
- **本质重叠**：仅在“消费级/低显存 GPU 利用模型激活稀疏性与主机内存协同服务大模型”的宏观问题域上有交集；**技术机制（稠密 ReLU 静态热/冷神经元切分+CPU 直算 vs 稀疏 MoE 动态路由位平面 GPU 冷流/LRU+0-FP Megakernel）几乎正交、并非直接替代关系**。

### (9) 判定修正与对方向 A 的可执行启示
- **对 `CLAIMS_VS_PRIOR_ART.md` 的影响**：PowerInfer 与 A.2 属同赛道相关先驱（已列于 A.2），但不覆盖我方的 MoE 位平面增量外存与 0-FP Megakernel，亦与 A.3 无关；无需因 PowerInfer 额外降级。
- **方向 A 可执行启示**：
  - 结合 PowerInfer Insight-2 与我方冷外存框架：对于极低路由权重的冷缺失专家（或低速 PCIe Gen3/Gen4 边缘机），在 `B=1` 下可评估“**CPU 用 AVX-VNNI/INT8 直接算 `P0` 4-bit 专家并仅传回 2048 维 Q24 整数激活**”vs“PCIe 传 `P0` 到 GPU 算”的精确带宽临界点（仿 PowerInfer Eq. 4–5 建立纯整数硬件代价模型），且因我方整数累加满足严格结合律（`__int128` 精确求和），**CPU 算冷专家 + GPU 算热专家可做到跨异构设备 0-ULP 逐比特一致**——这是浮点混合计算（PowerInfer / Fiddler）无法天然保证的独特优势！

---

## 4. 论文精读：MPK (`arXiv:2512.22219v2` / OSDI '26 AE)

> **论文信息**：Xinhao Cheng, Zhihao Zhang, Yu Zhou, Jianan Ji, ..., Tianqi Chen, Zhihao Jia (CMU, Tsinghua, NVIDIA, UMich, PKU). *MPK: A Compiler and Runtime for Mega-Kernelizing Tensor Programs*. `arXiv:2512.22219v2` (OSDI '26 AE), 2026-06-10. 已精读页码：**1–18 / 18（全文）**。

### (1) 核心问题与适用前提
- **核心问题**：解决传统逐算子核函数（kernel-per-operator）执行模式在 GPU 推理中的三大根本限制——(1) 隐式流内 kernel barrier 阻断跨算子软件流水线（pipeline bubbles, Fig. 2a）；(2) 粗粒度算子依赖阻断细粒度计算-通信重叠（Fig. 3a）；(3) 高频核启动与 CPU 侧请求调度/页分配同步开销（即使使用 CUDA Graphs 也受限于静态图且仍有 `0.8 µs/kernel` 切换与跨核屏障）。提出首个将多 GPU PyTorch 张量程序**自动编译**为单一高性能持久化 Megakernel 的编译器与运行时。
- **适用前提（关键边界！）**：
  - **纯 GPU HBM 常驻推理，零 CPU 外存卸载**：Appendix A (p. 18) 明确要求 `Qwen3-30B-A3B` 至少运行于 **80 GB A100、H100 或 B200**；
  - 面向数据中心级高带宽 NVIDIA GPU（A100/H100/B200），多卡依赖 NVLink + NVSHMEM；
  - 针对固定离散化批大小集合（2 的幂次，如 `1,2,4,8,16`）预编译多份 `tGraph`。

### (2) 数学原理、精确公式/定理与证明深度
- **SM 级任务依赖图 `tGraph` 形式化定义与图变换**（§3 & §4.1, p. 4–7）：
  - `tGraph` 是任务节点（SM 级计算/通信单元）与事件节点（同步计数器）交替的二分 DAG。对每个事件 $e$ 定义前驱任务集 $\text{InTasks}(e)$ 与后继任务集 $\text{OutTasks}(e)$。
  - **Definition 4.1（后继集融合 / Successor-set fusion, p. 6）**：若 $\text{OutTasks}(e_1) = \text{OutTasks}(e_2)$，则合并为单事件 $e'$，令 $\text{InTasks}(e') = \text{InTasks}(e_1) \cup \text{InTasks}(e_2)$、$\text{OutTasks}(e') = \text{OutTasks}(e_1)$。
  - **Definition 4.2（前驱集融合 / Predecessor-set fusion, p. 6）**：若 $\text{InTasks}(e_1) = \text{InTasks}(e_2)$，则合并为单事件 $e'$，令 $\text{InTasks}(e') = \text{InTasks}(e_1)$、$\text{OutTasks}(e') = \text{OutTasks}(e_1) \cup \text{OutTasks}(e_2)$。
  - **tGraph 规范化（Normalization, Fig. 6, p. 6）**：当某任务 $T_0$ 触发 $k>1$ 个事件或依赖 $k>1$ 个事件时，插入 1 个新事件 $e'$ 与 $k$ 个空任务 $T_1 \dots T_k$，保证规范化后**每个任务至多有 1 个依赖事件和 1 个触发事件**（固定描述符大小，无间接变长索引；实测开销 `<1%`，且在编译后的顺序融合 LLM 图中插入 0 个分叉/汇合组，§6.7 p. 13）。
  - **Algorithm 1（tGraph 线性化 / Linearization, p. 6–7）**：基于 BFS 拓扑排序，保证被同一事件 $e$ 触发的所有任务在最终任务数组 $T$ 中占据**严格连续的下标区间 `[First task ID, Last task ID]`**，每个任务与事件精确入队一次，从而无需存储显式出边列表。
- **证明深度**：给出清晰的编译图语义等价重写与 Algorithm 1 连续性/完备性保证，属系统/编译领域高水准形式化工程（非 Coq 机械化证明）。

### (3) 数值格式、编码、尺度与比特开销
- **纯 `bfloat16` 浮点精度**（§6.3, p. 10）：未涉及任何低比特量化（FP8/INT4）、位平面编码或纯整数算术。
- **元数据开销**：每个任务描述符 `352 bytes`（§5.3, p. 9）；经线性化后，`Qwen3-8B` 后继表显存从 `110,932 B` 压至 **`18,928 B`**（`5.9×`），`Qwen3-30B-A3B` 压降 **`15.0×`**（Table 2, p. 13）。

### (4) 核心算法、在线/离线开销与复杂度
- **离线编译流水线**（§4, Fig. 5, p. 5–7）：
  1. **算子切分**：按输出张量切分为与 SM 数成比例的 SM 级任务，目标最小化 HBM→SHM 数据加载；
  2. **细粒度依赖分析**：枚举共享张量的任务对输出/输入区域重叠区间生成事件；
  3. **事件融合 + 规范化 + 线性化**：在 `Qwen3-30B-A3B` 上将 `533` 个算子拆为每算子均 `32.2` 个任务，事件融合把 69K–162K 对任务依赖压缩 **`118×`** 至仅 **`1,142` 个事件**（Table 2, p. 13）；
  4. **线程块级超优化代码生成**：调用 Mirage 超优化器 [41] 为每个任务自动搜索线程块级 CUDA 实现（软件流水、寄存器复用、消 bank 冲突）。
- **核内并行运行时（In-Kernel Parallel Runtime, §5, p. 7–9）**：
  - **SM 静态角色划分**（Table 1, p. 10）：固定 4 个 SM 作为调度器（每 SM 4 个 scheduler warp = 共 **16 个调度器 warp**），其余全为 Worker SM（A100 104W / H100 128W / B200 144W）。队列用 GPU 显存环形缓冲 + `atomicAdd` 去中心化调度，调度器开销仅占总运行时间 **`0.28%`**（§6.6, p. 12）。
  - **JIT / AOT 混合发射**（§5.2, Fig. 8, p. 8）：对时长数据相关的算子（如变长 Attention）及其下游至下一个全局屏障前采用 **JIT**（2 次同步跳：Worker→Scheduler→Worker，实现动态负载均衡）；其余负载均衡算子采用 **AOT** 轮询预入队（仅 1 次事件触发同步，减半发射延迟）。Worker 优先消费 JIT 队列。
  - **分页共享内存抽象（Paged Shared Memory, §5.3, p. 9）**：按 32 KB 分页（A100/H100/B200 每 SM 5/7/7 页），单调“只申请不释放→一旦释放不再申请”规则，支持**跨任务软件流水线**（T1 发完所有加载指令并释放页后，立刻在同一 SM 上预加载 T2 的数据）。
  - **MoE 专项优化**（§6.4, p. 11–12）：(1) **混合负载均衡器**：编译期按专家拆任务，运行期读取 `topk-softmax` 元张量动态均分负载；(2) **融合 Gather-GEMM**：将独立 TMA token gather（占 SGLang `B=1` MoE 耗时的 `11%`）替换为 GEMM 加载阶段内的异步逐 token 拷贝。
  - **动态服务支持**（§6.1, p. 10）：将 Continuous Batching 请求接纳/退出与 PagedAttention KV 页表更新直接作为 `tGraph` 起始任务塞入 Megakernel，消除 CPU 侧调度往返。

### (5) 硬件/内核/系统实现
- **工程规模**：约 **96,000 行代码**（44K C++ + 42K CUDA + 10K Python，§6.1 p. 9），以 `torch.compile(backend=MPK)` 无缝接入 PyTorch；使用设备内存信号量协调 Worker/Scheduler，使用 `NVSHMEM`（`nvshmem_signal_wait_until`）把多卡 AllReduce / EP All-to-All 直接融合进 Megakernel。
- **典型绝对延迟**：A100 上 `Qwen3-8B` (`B=1`, BF16) 从 vLLM/SGLang 的 `14.5 ms/tok` 降至 **`12.5 ms/tok`**（逼近 `16 GB / 1.6 TB/s = 10 ms` 硬件物理下界，§6.3 p. 10）；B200 上 `Qwen3-30B-A3B` 单层 MoE 运行时间仅 **`~25–100 µs`**（Fig. 10, p. 11）。

### (6) 实验规模、模型、基准与精确量化结果
- **硬件与模型**：NVIDIA A100 (80GB)、H100 (含 8 卡 DGX)、B200；5 个模型（`Qwen3-0.6B`, `Llama-3.2-1B-Instruct`, `Qwen3-1.7B`, `Qwen3-8B`, **`Qwen3-30B-A3B`**），`BS ∈ {1,2,4,8,16}`，Prompt=64, Output=1024, BF16，对标 PyTorch / vLLM / SGLang。
- **单卡端到端提速**（Fig. 9, p. 10–11，vs 最强基线 vLLM/SGLang）：
  - 总体 **`1.0×–1.7×`**（相对原生 PyTorch `>10×`），小模型与新卡收益最大（如 H100 `Qwen3-0.6B` 达 `1.5×–1.7×`，B200 `Llama-3.2-1B` 达 `1.2×–1.5×`）；
  - **`Qwen3-30B-A3B`**：B200 上 **`1.1×, 1.1×, 1.1×, 1.2×, 1.0×`**（BS=1..16）；H100 上全档 **`1.1×`**；A100 上 **`1.1×, 1.1×, 1.1×, 1.1×, 1.0×`**。
- **MoE 单模块消融**（`Qwen3-30B-A3B` on B200, Fig. 10, p. 11）：`MPK-Hybrid-MoE` 相对 `SGLang-MoE` 提速 **`1.14×` (B=1)、`1.07×` (B=2)、`1.17×` (B=4)、`1.18×` (B=8)、`1.15×` (B=16)**。
- **多卡 TP 扩展**（`Qwen3-1.7B` on H100, Fig. 11, p. 12）：2 卡 `1.2×`、4 卡 `1.2×–1.3×`、8 卡 `1.0×–1.2×`（正文称 1.1–1.4×）vs vLLM/SGLang。
- **核心机制消融**（§6.6–6.7, p. 12–13）：
  - 跨任务软件流水线（Qwen3-8B 最后线性层 on B200, Fig. 12）：**`1.14×–1.29×`**（且超过 cuBLAS）；
  - 细粒度计算-通信重叠（Qwen3-1.7B on 4×H100, Fig. 13）：稳定 **`1.1×`**；
  - 核启动消除：Qwen3-8B 每 token 293 次核启动（Eager `1.1 ms` / CUDA Graph `0.2 ms`）归零。

### (7) 对方方案的已知局限与盲区
1. **无任何外存卸载能力**：要求全模型常驻 HBM（30B MoE 必须 80GB+ 高端数据中心卡），完全无法解决 `<2 GiB` 或消费级 GPU 部署问题。
2. **仅限 `bfloat16`，无量化/位平面/零浮点设计**：未探讨 W4A8/FP8/嵌套位平面，也无纯整数确定性或无 FPU 硬件映射意义。
3. **寄存器上限绑定与 SM 损耗**：所有融合任务共享单个 Megakernel 的最大每线程寄存器数（§7, p. 13），可能压低并发度；固定占用 4 个 SM 专门跑调度器。
4. **在大参数内存受限 MoE 上增量收窄**：对 `Qwen3-30B-A3B` 全模型提速仅 `1.0×–1.1×`（B=16 时 `1.0×`），因 HBM 带宽墙主导。

### (8) 与我方对应方案的硬核逐维对照
- **对方全面碾压我方之处（必须直面差距）**：
  1. **持久化 Megakernel 架构代差**：MPK 采用 SM 级事件驱动去中心化任务图（`tGraph` + JIT/AOT 混合调度 + 分页共享内存跨任务流水），**彻底消除了全局同步屏障**；而我方 `qwen3_moe_pure_int_megakernel.cu` 依赖粗暴的 `cudaLaunchCooperativeKernel` + 每层 **12–16 次全网格 `grid.sync()`**，不仅无跨算子软件流水，而且自身 Megakernel 在全驻留 `K_hot=128` 下（`20.48 ms`）比我方 12-kernel CUDA-Graph（`16.14 ms`）还慢了 **`4.34 ms`**！
  2. **自动编译泛化 vs 单模型手写硬编码**：MPK 仅需数行代码即可将任意 PyTorch 模型自动编译为跨 A100/H100/B200 和 1–8 卡 NVSHMEM 的 Megakernel，并内嵌 Continuous Batching + PagedAttention 支持 `B=1..16`；我方是针对单一模型尺寸（`H=2048, N_INTER=768, E=128`）手写死 `B=1` 专用 CUDA 文件。
  3. **硬件利用率**：MPK 利用 Tensor Core + TMA 逼近 HBM 带宽物理天花板；我方仅用 CUDA Core SIMT `__dp4a`。
- **我方真实领先 / 互补增量之处**：
  1. **解决 MPK 完全无法触及的内存墙问题**：同样是 `Qwen3-30B-A3B`，MPK 必须 `≥80 GB` HBM，而我方把全模型推理显存压到了 **`1.93 GiB`**（`>40×` 显存差），并在单一持久化核内部通过零驱动 PCIe 映射邮箱与 CPU DMA 代理协同完成按需嵌套位平面流式外存；
  2. **机器码级 `PTX/SASS FP=0` 零浮点纯整数栈 + 动态嵌套位平面精度缩放**，服务于下一代无 FPU 原生整数芯片验证，而非数据中心 BF16 GPU 极限刷分。
- **本质重叠**：都在同一模型 `Qwen3-30B-A3B` 上实现了“单次启动覆盖完整 48 层解码的持久化 Megakernel”，因此“把 48 层 MoE 融合成单个 Megakernel 消除核启动开销”本身已有 MPK（且工程深度远超我方）先行覆盖。

### (9) 判定修正与对方向 A 的可执行启示
- **对 `CLAIMS_VS_PRIOR_ART.md` 的影响**：
  - **A.2**：进一步坐实 **`P / V`**——切忌在论文中把“单核持久化 48 层 Megakernel”包装成通用 GPU 性能突破（一碰 MPK 就被碾压，且自身 Megakernel 目前还慢于 CUDA-Graph）；必须收束定位为“**极低显存 (`<2 GiB`) 冷外存 + 嵌套位平面增量 DMA + 全栈 `PTX/SASS FP=0` 协同原型**”。
- **方向 A 可执行启示**：
  1. **重构我方 Megakernel 消除 `grid.sync()` 瓶颈**：直接借鉴 MPK 的**细粒度事件计数器 + 分页共享内存**（或 MonoMoE 的 readiness flag），把每层 12–16 次全网格 `grid.sync()` 替换为局部任务事件触发（如 Attention 各 head 完成后立即触发对应 O-proj tile，QKV 各行完成后立即启动 QK-Norm/RoPE），有望直接砍掉当前多出的 `4.34 ms` 屏障税并反超 CUDA-Graph！
  2. **长期可把我们的 0-FP 纯整数算子作为 Task Device Function 接入 MPK**（MPK §7 p. 13–14 明确支持以统一调用约定插入手写 CUDA device function），从而零成本继承其自动图编译、多卡与 `B>1` 动态批处理能力。

---

## 5. 论文精读：MonoMoE (`arXiv:2609.04244v1`)

> **论文信息**：Yu Gong, Kailash Budhathoki, Taeho Kim, Haipeng Li, Ashish Khetan (Amazon AGI). *MonoMoE: An Efficient Fused Mega-kernel for Quantized MoE Decoding*. `arXiv:2609.04244v1`, 2026-08-19 (arXiv ID 2609.04244). 已精读页码：**1–14 / 14（全文）**。

### (1) 核心问题与适用前提
- **核心问题**：在 H200 GPU 的量化（块级 FP8）MoE 自回归小批解码（`B ≤ 8`）中，现有 Token-major Grouped/Batched GEMM 存在三大结构性低效：(1) 每专家接收 token 数 $B_e \ll \text{BLOCK\_M}$，造成高达 `93.75%` 的计算填充和显存预处理往返；(2) 短生命周期 GEMM 网格内存流水线 `63%` 时间耗在 fill/drain 瞬态（Fig. 4b, p. 6），在 `B=1` 时 HBM 带宽利用率仅 `17%–22%`（Fig. 1, p. 3）；(3) 路由、动态量化、SiLU、归约等低带宽辅助核（合计 ~`23–28 µs`）被核边界串行暴露在关键路径上。
- **适用前提**：
  - **纯 GPU HBM 常驻（无 CPU 外存）**，单卡 141GB H200 或 8 卡 TP=8 H200；
  - 明确限定**低 token 解码区间 `B ≤ 8`**（§5.1, p. 12–13），不面向 Prefill 或大 batch；
  - 依赖 Hopper WGMMA（`N = 8, 16, ..., 256` 细粒度 8 倍数形状）与 TMA 异步搬运（Blackwell UMMA/tcgen05 同理）；
  - 融合范围为**单个 routed-MoE 层**（不是全模型 48 层，层间仍走 vLLM CUDA Graph）。

### (2) 数学原理、精确公式/定理与证明深度
- **保守收益上界分析（Entitlement Analysis, §2.1, Eqs. 1–6, p. 2–3）**：
  - 可回收延迟分解（Eq. 1）：$E_{\text{total}} = E_{\text{boundary}} + E_{\text{throughput}}$；
  - 核间空隙（Eq. 2）：$E_{\text{boundary}} = \sum_{l=1}^L \sum_{i \in \text{block}_l} \max(0, t_{\text{start}}^{(i+1)} - t_{\text{end}}^{(i)})$；
  - 带宽恢复收益（Eqs. 3–6）：$E_{\text{throughput}} = \max(0, T_{\text{baseline}} - T_{\text{mono}})$，$T_{\text{mono}} = T_{\text{routing}} + \frac{W}{BW_{\text{mono}}}$，其中
    $$W = L \times U(E,K,B) \times (H \cdot 2I + I \cdot H) \times b, \qquad U(E,K,B) = E\left(1 - \left(1 - \frac{K}{E}\right)^B\right)$$
    $$BW_{\text{mono}} = \min(\beta_{\text{target}} BW_{\text{peak}}, \; BW_{\text{baseline}} \alpha_{\text{max}}), \quad \beta_{\text{target}}=0.8,\; \alpha_{\text{max}}=1.5$$
    据此测算 `Qwen3.5-35B-A3B-FP8` (H200) 在 `B=1..8` 可回收 `31.9%–35.5%` ITL，而在 `B=32` 仅剩 `8.0%`（Table 1, p. 4）。
- **Token-major 填充模型与 SwapAB Weight-major 映射**（§2.2.1 & §3.1, Eqs. 7–10, p. 4 & 7）：
  - Token-major 调度行数（Eq. 7）：$M_{\text{sched}} = \sum_{e \in A} \lceil B_e / \text{BLOCK\_M} \rceil \times \text{BLOCK\_M}$；
  - 输出 tile 数（Eq. 8）：$T = \sum_{e \in A} \lceil B_e / \text{BLOCK\_M} \rceil \times \lceil O / \text{BLOCK\_N} \rceil$；
  - **SwapAB 权重优先分解（Eq. 9）**：将常规 $(M,N,K)_{\text{std}} = (B_e, O, D)$ 转为
    $$\tilde{Y}_e^\top = W_e^\top \tilde{X}_e^\top : (M,N,K)_{\text{SwapAB}} = (O, B, D)$$
    将整个解码步的 token 瓦片 $B$ 放到 Hopper WGMMA 的细粒度 $N$ 轴（最小 $N_{\text{hw}} = 8$），而由大尺寸专家权重输出条带 $O$ 提供 CTA 级并行度！
  - 计算量对比（Eq. 10）：$C_{\text{token}} \propto \sum_{e \in A} \lceil B_e / \text{BLOCK\_M} \rceil \text{BLOCK\_M}\, DO$ vs $C_{\text{weight}} \propto |A| N_{\text{hw}}(B) DO$。当 $N_{\text{hw}}=8$ vs $\text{BLOCK\_M}=16$ 时直接减半填充 Tensor Core 算力，且彻底免去显存内 token 排序与重排拷贝。

### (3) 数值格式、编码、尺度与比特开销
- **块级 `E4M3 FP8` 量化**（§4.1, p. 10）：专家权重为 `E4M3 FP8` + **`128×128` 块缩放因子**；`BF16` 输入激活在核内动态量化为 `E4M3 FP8` + **`128` 元素粒度缩放因子**；WGMMA 内部使用 FP32 累加，Down-proj 输出通过 `atomicAdd` 归约。
- **矩阵级数值精度**（§4.2, p. 11）：在标准高斯与重尾 Student-$t$ ($\nu=3$) 分布下，相对 FP32 参考的余弦相似度均 **`≥ 0.998`**。

### (4) 核心算法、在线/离线开销与复杂度
- **无协同启动的持久化单核执行**（§3.2, Fig. 5–6, p. 7–8）：
  - **1 CTA/SM**（`GRID=128` on H200 132 SMs，通过 `__launch_bounds__` + 动态 SHM 保证物理常驻），**刻意使用普通 CUDA launch 而非 `cudaLaunchCooperativeKernel`，以便无缝被 vLLM CUDA Graph 捕获！**
  - **CTA 专家分组与无栅栏就绪标志（Readiness Flags）**：Up 与 Down 投影独立配置每专家 CTA 组大小（$G_{\text{up}}, G_{\text{down}}$，如 DeepSeek-V3.1 取 $G_{\text{up}}=2, G_{\text{down}}=28$，Table 2），各组按步长轮询遍历活跃专家；生产者完成切片后置位点对点 readiness flag，消费者等待对应 flag，**完全消除全网格阶段栅栏**。
- **动态 Warp 专业化与四重异步重叠**（§3.3, Fig. 7, p. 8–9）：
  - 每 CTA 384 线程（12 warps）分为 **8 个计算 Warp** + **4 个预取/尾处理 Warp**，随流水阶段切换角色：
    1. 输入瓦片 TMA 加载 ∥ 路由器 logit 计算；
    2. 紧凑路由元数据构建（1 warp）∥ 共享内存内输入动态 FP8 量化；
    3. 权重 TMA 多级前瞻预取（$D_{\text{up}}, D_{\text{down}}$ 步，且**跨越专家边界预热下一个专家的首个权重瓦片**！）∥ WGMMA 矩阵乘；
    4. **延迟尾处理重叠**：上一个专家的 `Gate+Up SiLU + 动态再量化` 以及 `Down 部分和累加` 交由空闲的 4 个预取 Warp 在**下一个专家的前几次迭代中并行执行**，仅最后一个专家的尾处理暴露在流水线排空期！
  - **生命周期感知共享内存复用**：路由输入、Up 权重、Down 权重三者生命周期不重叠，复用同一 SHM 区域。
- **离线开销**（§3.4, p. 9–10）：声明式形状表编译生成 `(GRID, G_up, K_up, G_down, K_down, D_up, D_down)` 候选集，离线过滤数值校验失败项并按 CUDA-Graph 延迟择优固化入分发表。

### (5) 硬件/内核/系统实现
- **实现与生态**：原生 Hopper CUDA 内核（WGMMA + TMA），完整集成至 **vLLM** CUDA-Graph 解码路径并开源合并至 **FlashInfer** 仓库（Abstract, p. 1）。
- **分布式通信权衡实证**（§5.2, p. 13）：实测实现了基于对称对等显存的核内融合 EP dispatch/combine，但证实单节点小批 (`B≤8`) 下 NVLink 传输极短、核内自旋反与带宽受限的权重流争抢资源，性能仅持平；因此单机小批下保持独立通信 + 融合本地 MoE 是更优解。

### (6) 实验规模、模型、基准与精确量化结果
- **硬件**：NVIDIA H200（132 SMs, 141 GB HBM3e, 4.8 TB/s 峰值带宽）。
- **4 个现代 256 专家 `Top-8` FP8 模型**（Table 2, p. 11）：`Qwen3.5-35B-A3B` (TP=1, H=2048, N=512, softmax)、`Qwen3.5-122B-A10B` (TP=1, H=3072, N=1024, softmax)、`GLM-5.2` (TP=8, H=6144, N=256, sigmoid+bias)、`DeepSeek-V3.1` (TP=8, H=7168, N=256, sigmoid+bias)。
- **单层 MoE 核级提速**（200 次 CUDA-Graph 重放均值，Fig. 8 & §4.2–4.3, p. 11–12）：
  - **vs `vLLM Triton Grouped GEMM`** (`B=1,2,4,8`)：
    - `Qwen3.5-35B`：**`1.54×, 1.46×, 1.27×, 1.17×`**（绝对耗时 **`20.44, 22.27, 31.53, 43.01 µs`**；消除预处理省 `5.34–5.66 µs` 占 `13.2%–26.7%`；有效 DRAM 带宽从 `10.62%→21.20%` [`2.00×` at B=1] 升至 `45.07%→57.99%` [`1.29×` at B=8]）；
    - `Qwen3.5-122B`：`1.20×, 1.15×, 1.10×, 1.02×`；
    - `GLM-5.2`：`1.19×, 1.19×, 1.14×, 1.05×`；
    - `DeepSeek-V3.1`：`1.30×, 1.25×, 1.20×, 1.03×`。
  - **vs `FlashMoE-FP8`**：全部测试点快 **`2.20×–3.84×`**（FlashMoE-FP8 在 `Qwen3.5-122B B=8` 与 `DeepSeek-V3.1 B=4,8` 因超 132 SM 调度上限直接报错 `cap` 无法运行）。
- **vLLM 端到端解码 TPOT**（Sonnet 1600 输入 / 200 输出，Fig. 9 & §4.4, p. 11–13）：
  - `Qwen3.5-35B (TP=1)`：`4.4, 4.5, 5.0, 5.8 ms` → **`3.5, 3.9, 4.3, 5.2 ms`**（降 **`18.7%, 13.0%, 12.3%, 9.9%`** vs vLLM；降 `35.1%–21.8%` vs FlashMoE-FP8）；
  - `Qwen3.5-122B (TP=1)`：`6.9–12.1 ms` → **`6.1–11.0 ms`**（降 `11.5%–9.1%`）；
  - `GLM-5.2 (TP=8)`：`14.1–19.0 ms` → **`11.7–18.4 ms`**（降 `16.7%–2.9%`）；
  - `DeepSeek-V3.1 (TP=8)`：`10.3–14.4 ms` → **`8.98–13.90 ms`**（§4.4 报告降 `12.8%–3.5%`；注：Abstract p. 2 另称 `-1.2% regression to 3.7% reduction` 且总输出吞吐最高增 `31.8%`，存在摘要与正文口径差异）。
- **下游任务精度**（Table 3, p. 12，B=1，GSM8K 5-shot / HumanEval 0-shot）：全部 4 模型在统计误差内无损（如 `Qwen3.5-35B` GSM8K `.750→.790`、HumanEval `.890→.870`；`DeepSeek-V3.1` GSM8K `.953→.959`、HumanEval `.732→.768`）。

### (7) 对方方案的已知局限与盲区
1. **无外存支持**：完全依赖 141GB H200 / 8×H200 HBM3e，无法应对显存受限场景。
2. **仅融单层 MoE 且窄区 `B ≤ 8`**：跨层仍靠 CUDA Graph，且 $B=8$ 时核级提速已衰减至 `1.02×–1.17×`，大 batch 与 Prefill 需回退 Grouped GEMM。
3. **非确定性浮点 `atomicAdd` 与 Hopper/Blackwell 强绑定**：Down-proj 部分和采用浮点 `atomicAdd` 累加，不具备批不变/逐比特确定性；深度绑定 `E4M3 FP8` WGMMA/TMA，不支持 4-bit 或可组合位平面，无零浮点纯整数路线。

### (8) 与我方对应方案的硬核逐维对照
- **对方在 GPU 核工程上大幅碾压我方**：
  1. **单层 MoE 绝对微秒级速度**：同样是 30–35B 级 Top-8 MoE（`H=2048`），MonoMoE 在 H200 FP8 下单层完整 MoE 仅 **`20.44 µs`**（全模型端到端 **`3.5 ms/tok`**！）；我方在 H20 上实验 2B 批融合核单层 `S=2` 为 `57.6–60.9 µs`（`Top-2` `44.6–46.7 µs`），全驻留 `K_hot=128` 端到端为 `16.14 ms`（CUDA-Graph）/ `20.48 ms`（Megakernel）。即便扣除 H200 vs H20 带宽差（4.8 vs ~4.0 TB/s），MonoMoE 凭借 **WGMMA + TMA 跨专家前瞻 + 动态 Warp 专业化延迟尾处理 + 无 `grid.sync()` readiness flags + CUDA-Graph 兼容**，微架构工程水准领先我方整整一代！
  2. **支持 `B=1..8` 且已合入工业生产库（vLLM / FlashInfer）**，并有完备的 GSM8K/HumanEval 精度背书。
- **我方真实领先 / 互补增量之处**：
  1. **显存压缩 `>70×` 场景差异**：MonoMoE 需要全权重驻留 H200 141GB HBM，而我方把 30.5B MoE 压入 **`1.91–1.93 GiB`** 冷外存显存，并支持单份 `P0/P1` 嵌套位平面动态按需传输；
  2. **严格结合律确定性与 `PTX/SASS FP=0`**：MonoMoE 的浮点 `atomicAdd` 破坏顺序确定性；我方全整数栈 + 跨子批次精确 `__int128` 累加（修复后）可做到跨 `K_hot`、跨执行顺序的 0-ULP 逐比特一致，并面向无 FPU 整数芯片范式。
- **本质重叠**：都在“低 batch (`B=1`) 细粒度 Top-8 MoE 解码中，通过 Weight-major 权重条带切分（我方每 warp 负责一行输出权重 `row`，同样不按 token 维度做 M-tile 填充！）并将路由、动态 G128 量化、Gate/Up+SiLU+再量化、Down+加权归约融合进持久化核”这一思想上高度重合（我方是纯整数 SIMT `__dp4a` 版，MonoMoE 是 FP8 Hopper WGMMA/TMA 工业顶配版）。

### (9) 判定修正与对方向 A 的可执行启示
- **对 `CLAIMS_VS_PRIOR_ART.md` 的影响**：
  - **A.2**：与 MPK 共同封堵了“MoE 持久化 Megakernel 加速”的新颖性空间，确认必须定性为 **`P / V`**，诚实声明我方 Megakernel 在纯 GPU 算子速度上远落后于 MonoMoE（FP8 WGMMA+TMA），仅在“**`<2 GiB` 嵌套位平面冷外存 + 机器码 0-FP 确定性**”交集上保有窄增量。
- **方向 A 可执行启示（立即可落地的 3 项高 ROI 工程升级）**：
  1. **用 MonoMoE 的 Readiness Flags 替代我方 `dev_run_moe_subbatch` 中的 3 次 `grid.sync()`**，并将普通启动（1 CTA/SM）替换 `cudaLaunchCooperativeKernel`，使持久化核可与 CUDA Graph 兼容并消除 `4.34 ms` 全网栅栏税；
  2. **引入 MonoMoE 的跨专家延迟尾处理**：在 `dev_run_moe_subbatch` 处理多个专家时，把前一个专家的整数 SiLU + G128 再量化隐藏在下一个专家的权重读取中；
  3. **硬件架构启示**：MonoMoE 证明 `B≤8` 权重优先的 `SwapAB` + 细粒度 `N=8` Tensor Core 是现代 MoE 解码的关键硬件原语——若方向 A 设计下一代原生整数芯片（UCMC-Silicon），其可组合 INT4 脉动阵列/矩阵引擎应原生支持 **`N=8` 小宽条带 Weight-major 乘加** 与 **片上嵌套位平面 `P0/P1` 硬件解包引擎**，才能在硬件层面正面击败 Hopper/Blackwell FP8！

---

## 6. 本单元判定修正汇总（对 `CLAIMS_VS_PRIOR_ART.md` 的精确修订建议）

| 主张 | 当前判定 | 建议修订判定 | 修订依据（基于 5 篇全文精读 + 源码核对） |
| :--- | :---: | :---: | :--- |
| **A.2** | `P`（增量：机器码 0-FP 性质） | **`P / V`**（保留 `P`，补标 `V` 并精确重述窄增量与硬伤） | 1. **为何维持 `P`**：路由混合精度冷外存已被 HOBBIT (`2411.01433`) 与 EdgeMoE (`2308.14352`) 覆盖；单核全模型/MoE 持久化 Megakernel 已被 MPK (`2512.22219`) 与 MonoMoE (`2609.04244`) 在工程深度与绝对延迟上全面领先。<br>2. **为何补标 `V`**：当前仅在 `B=1` 对比自写同构 FP16 基线，**从未对标 HOBBIT / FP8 / MonoMoE / MPK**；子批次 `__int128` 舍入修复后待 H20 重测且缺 GSM8K/MMLU 端到端精度评估（仅 64-tok 冒烟）；且我方 Megakernel 因每层 12–16 次 `grid.sync()`，在全驻留 `K_hot=128` 下比自身 CUDA-Graph 还慢 `4.34 ms`。<br>3. **需补充的真实窄增量**：除 `PTX/SASS FP=0` 外，源码实际拥有两项先驱未同时具备的窄增量——(i) **单份嵌套 Radix-16 位平面增量升精（缓存 `P0` 命中仅传 `P1`）**，消除 HOBBIT 双副本与双缓存开销；(ii) **全模型持久化核内零驱动映射邮箱外存，将 30.5B MoE 峰值显存压至 `1.91–1.93 GiB`**（MPK/MonoMoE 需 80–141 GB HBM）。 |
| **A.3** | `N`（窄而真实） | **`N`**（维持不变，但**补充 2 条适用边界与未完验证**） | 1. **确认未见先驱**：HOBBIT 仅给 `r=0.99` 相关性与宏观精度（且仅测 `Top-2`）；EdgeMoE 仅做静态单专家敏感度；PowerInfer/MPK/MonoMoE 均不涉路由分级精度。无一做过等带宽反向因果对照或证伪 $g_k^2$ 可加模型。<br>2. **必须补充的边界**：(i) 目前仅测单模型（`Qwen3-Coder-30B-A3B` Top-8 softmax 路由）× 512 题 MMLU × 静态秩切分，尚未跨 `Top-2`（Mixtral）与 `sigmoid+bias`（DeepSeek-V3）泛化；(ii) `2.6% vs 15.7%` 目前是经验因果证伪，尚未给出第一性原理的机理推导（误差相关性 / SwiGLU 门控饱和 / 残差流子空间投影）。 |

---

## 7. 横向对比总表（我方方案 + 5 篇先驱 × 核心维度）

| 维度 | **我方方案 (`A.2 / A.3`)** | **HOBBIT (`2411.01433`)** | **EdgeMoE (`2308.14352`)** | **PowerInfer (`2312.12456`)** | **MPK (`2512.22219`)** | **MonoMoE (`2609.04244`)** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **定位与场景** | `<2 GiB` 冷外存 30.5B MoE + 全栈 0-FP 单核原型 | 边缘 24–32GB 设备混合精度 MoE 外存 | 移动端 1.5–3GB 极端内存 MoE 磁盘换入 | 消费级 GPU (11–24GB) 稠密 LLM 稀疏混算 | 数据中心多卡全模型自动编译 Megakernel | H200 小批 FP8 MoE 单层权重优先 Megakernel |
| **目标架构与路由** | 细粒度 MoE (`E=128, Top-8` softmax) | 粗粒度 MoE (`E=8/16, Top-2`) | 早期 `Top-1` En-De Switch / `Top-2` GPTSAN / 8×2B | **稠密 LLM**（强依赖 ReLU/ReGLU 激活稀疏） | 通用稠密 + MoE (`Qwen3-30B-A3B` 等) | 现代细粒度 MoE (`E=256, Top-8` softmax/sigmoid) |
| **外存卸载 & 最低显存** | **支持（CPU RAM→GPU）**，最低 **`1.91–1.93 GiB`** (30.5B) | **支持（RAM/SSD→GPU）**，24GB 4090 / 32GB Orin | **支持（SSD/HDD/SD→RAM）**，`1.6–3.5 GB` (0.4B–26B) | **静态切分（CPU 直算冷神经元，不搬权重）**，11–24GB | **不支持**（纯 HBM，30B 需 `≥80 GB`） | **不支持**（纯 HBM，需 `141 GB` H200 × 1–8） |
| **数值格式与位平面** | **嵌套平衡 Radix-16 (`P0+P1` 4/8-bit) + `E8M0` + 全栈 `0-FP`** | 独立双副本：`FP16+INT4` 或 `INT8+INT2`（llama.cpp） | 静态每专家 `INT2/4/8` + FP16 scale（**CPU 反量化→FP32**） | `FP16` / `INT4` 权重 + `FP32` 激活（+5–9% 预测器） | 纯 **`BF16`** | 块级 **`E4M3 FP8`** (`128×128` 权重 / `128` 激活) + FP32 累加 |
| **动态分级精度 & 因果对照** | 动态按路由秩分 `S=2/S=1` + **`P1` 增量升精**；**已做等带宽反向因果证伪 (`A.3`)** | 动态按累积门控质量 Eq.(2) 分高/低/跳过；**无因果反向对照** | 仅**静态离线**逐专家敏感度分配；无动态分级 | 无混合精度（二元跳过非活跃神经元） | 无混合精度 | 无混合精度 |
| **缓存与预取策略** | 逐层简单 LRU + Hits/Miss 双流重叠；**无跨层预取** | **Stacking Computer 跨层预取 (96% Top-1)** + 序列级 **LRU+LFU+LHU+FLD** | 马尔可夫前 2 层字典预取 + 循环层距离频次驱逐 $L_{i,j}$ | 离线 **ILP** 静态热/冷放置 + 在线 MLP 稀疏预测器 | GPU HBM 全驻留 + 核内 PagedAttention | GPU HBM 全驻留 + **TMA 跨专家权重前瞻** |
| **内核架构与同步机制** | 12-kernel CUDA-Graph 或 1-kernel Cooperative MK（**SIMT `__dp4a`**，每层 12–16 次 `grid.sync()`）+ Pinned 邮箱 | `llama.cpp` 逐算子核 + 主机调度线程 `cudaMemcpy`（+8K LoC） | Python/PyTorch 逐算子 + CPU 小核 I/O 线程（1K Py / `mllm` C++） | `llama.cpp` + 10 个 CPU/GPU 神经元感知稀疏算子（+4.2K LoC） | **自动编译 SM 级 `tGraph`** + Worker/Scheduler 队列 + JIT/AOT + 分页 SHM + NVSHMEM（96K LoC） | **1 CTA/SM 非协同持久单核** + SwapAB WGMMA + 8 算/4 预取 Warp 专业化 + **Readiness Flags**（合入 FlashInfer） |
| **批大小与阶段支持** | 仅 **`B=1` Decode**（无 Prefill） | `B=1` Prefill + Decode | 明确仅 **`B=1` Decode**（不支持 Prefill/`B>1`） | `B=1..32` Decode（Prefill 退回稠密） | `B=1..16` Continuous Batching（Prefill+Decode） | 专攻 **`B=1..8` Decode**（大 B/Prefill 回退 Grouped GEMM） |
| **核心实测性能** | H20 `30.5B`: `K_hot=0` `40.8 ms` (`1.79×` vs FP16 MK)；`K_hot=32` `20.8 ms` (`1.73×`)；全驻留 `16.1 / 20.5 ms` | Orin `3.64×–9.93×` vs MoE-Inf (`13–19×` vs llama.cpp)；4090 `2.30×–3.92×` | TX2 SSD `2.64×–3.03×` vs IO-EXP (`0.245s/tok` ST-b-8)；小米 14 `+25%` 省 63% 内存 | 4090 FP16 均 `8.32 tok/s` (`7.23×`, 最高 `11.69×`)；INT4 `13.2 tok/s`；**SwiGLU 仅 `1.5×–1.7×`** | `1.0×–1.7×` vs vLLM/SGLang；`Qwen3-30B-A3B` **`1.1×–1.2×`** (B200 MoE ~25 µs) | H200 FP8 单层 **`20.44 µs`** (`1.54×` vs Triton, `2.2–3.84×` vs FlashMoE)；`Qwen3.5-35B` TPOT **`3.5 ms`** (`-18.7%`) |
| **确定性与下游精度验证** | **0-FP 确定性**（子批次 `__int128` 修复待重测）；**缺下游基准**（仅 64-tok 冒烟，Step-0 max err `0.81`） | 浮点非确定；GSM8K & TruthfulQA 降 **`≤1%`** | 浮点非确定；Rouge-2 降 `<2%`，MiniCPM 4 基准降 `~1–2%` | 浮点近似跳过；5 基准均值降 `<1%`（GSM8K 最高降 `1.54%`） | BF16 精确等价 | FP8 `atomicAdd` 非确定；GSM8K & HumanEval **统计无损** |
| **对方向 A 最大价值** | 完整 0-FP + 嵌套位平面端到端基座 | 动态质量阈值 Eq.(2) + Stacking 跨层预取 + LHU | 静态敏感度分级 + 循环层距离驱逐 $L_{i,j}$ | 冷权重 CPU 整数直算代价平衡方程（Eq. 4–5） | SM 级事件图消全局 `grid.sync()` + 自动编译 | SwapAB `N=8` Weight-major 硬件原语 + 无栅栏 Readiness Flags + 延迟尾处理 |

---

## 8. 方向 A（下一代原生整数芯片与理论发文）综合行动路线

1. **止血与补齐实验债务（消除 A.2 的 `V` 标签）**：
   - 在 H20 恢复后立即重跑修复后的跨子批次 `__int128` 代码，加上 **`K_hot ∈ {0, 16, 32, 128}` 逐比特一致硬断言**，并在 GSM8K + MMLU 跑完端到端精度（对照原 FP16 与 HOBBIT 同构策略）；
   - 将我方 Megakernel 内的 12–16 次全网格 `grid.sync()` 改造为 **MonoMoE 式 Readiness Flags + 非协同 1 CTA/SM 启动**，先在自研体系内让 Megakernel 稳定快于 12-kernel CUDA-Graph。
2. **放大我方独有系统壁垒（嵌套位平面 × HOBBIT 策略融合）**：
   - 实现 HOBBIT 无法做到的 **“位平面级部分驱逐（先逐 `P1` 留 `P0`）+ 累积路由质量阈值 $s_{e_i}(x) \le T_1$ + 跨层 Stacking 预取（仅预取 `P0` 降误预测惩罚）+ LHU”**，并在 `Qwen3-30B-A3B` 与 `HOBBIT` 开源实现做公平同机同显存对标。
3. **冲刺理论发文与原生整数芯片定义**：
   - **理论侧（放大 A.3）**：将 A.3 的等带宽反向因果证伪扩展到 `Top-2`（Mixtral）与 `Top-8 sigmoid`（DeepSeek），从数学上拆解 `2.6% vs 15.7%` 背后多专家输出的非独立/残差投影机制，补齐从“经验发现”到“第一性原理定律”的最后一公里；
   - **芯片侧（吸收 MonoMoE）**：在下一代无 FPU 原生整数芯片（UCMC-Silicon）微架构规范中，将 **`N=8` 小宽条带 Weight-major 可组合 INT4 脉动阵列** + **片上 `P0/P1` 硬件位平面流解包** + **整数确定性 `atomicAdd` 归约树** 写入硬件 ISA，直接解决 MonoMoE 在 FP8/浮点下无法兼顾 4-bit 弹性带宽与精确结合律确定性的结构天花板。
