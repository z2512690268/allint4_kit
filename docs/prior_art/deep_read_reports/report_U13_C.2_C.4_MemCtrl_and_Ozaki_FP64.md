# 单元 U13 全文精读对比审计报告：`C.2` 位平面槽式存储控制器 & `C.4` 无 FP64 芯片合成 FP64

> **任务单元**：`U13_C.2_C.4_MemCtrl_and_Ozaki_FP64`  
> **对应主张**：`C.2`（`11_ISCA2027_BitPlaneMemCtrl` — `BitPlane-DMA`）、`C.4`（`03_SC27_SuperFP64_HPC` — `Tile-Scaled Dynamic Bit-Plane Arithmetic`）  
> **精读完成度**：本单元 6 篇指定 PDF **全部 100% 逐页全文精读**（无漏页、无摘要猜测、所有公式/定理/表格数字/页码均直接核自原文）。  
> **核对我方源码**：`11_ISCA2027_BitPlaneMemCtrl/paper/main.tex` + `tables_auto.tex`、`03_SC27_SuperFP64_HPC/paper/main.tex`、`docs/prior_art/CLAIMS_VS_PRIOR_ART.md`。

---

## 0. 执行摘要与判定修订总览

### 0.1 本单元精读文献清单（6/6 全文精读完成）

| arXiv ID | 简称与完整标题 | 作者与版本日期 | 页数 / 已读范围 | 对应我方主张 |
| :--- | :--- | :--- | :---: | :---: |
| `2509.03377` | **TRACE**: *Unlocking Effective CXL Bandwidth via Lossless Compression and Precision Scaling* | Rui Xie, Tong Zhang 等 (RPI), v3 (2026-01-30) | 14 / 1–14 | **C.2**（最核心近邻） |
| `2612.21497` | **Page Parcels**: *Reducing Memory Storage and Traffic Requirements for Lossless LLM Inference* | M. Michalec, S. Tannu, G. S. Sohi (UW-Madison), v1 (2026-12-14) | 26 / 1–26 | **C.2**（无损变长块内存组织近邻） |
| `2503.23817` | **MVDRAM**: *Enabling GeMV Execution in Unmodified DRAM for Low-Bit LLM Acceleration* | T. Kubo, T. Cao, S. Takamaeda-Yamazaki 等 (U. Tokyo/MSR/Tsinghua), v2 (2025-09-23) | 15 / 1–15 | **C.2**（实际属正交 PUD 存内计算范式） |
| `2306.11975` | **INT8 DGEMM (`ozIMMU`)**: *DGEMM on Integer Matrix Multiplication Unit* | H. Ootomo, K. Ozaki, R. Yokota (Tokyo Tech / Shibaura IT), v4 (2024-03-30, IJHPCA'24) | 12 / 1–12 | **C.4**（整数 Ozaki-I 奠基先驱） |
| `2504.08009` | **Ozaki Scheme II (`GEMMul8`)**: *A GEMM-oriented emulation of floating-point matrix multiplication using an integer modular technique* | K. Ozaki, Y. Uchino, T. Imamura (Shibaura IT / RIKEN), v4 (2026-09-16) | 15 / 1–15 | **C.4**（CRT 模算术稠密加速碾压先驱） |
| `2508.00441` | **FP8 Ozaki + No-FP64**: *DGEMM without FP64 Arithmetic – Using FP64 Emulation and FP8 Tensor Cores with Ozaki Scheme* | Daichi Mukunoki (Nagoya U.), v3 (2025-09-25) | 9 / 1–9 | **C.4**（真·零 FP64 指令 GPU 实现先驱） |

### 0.2 对 `CLAIMS_VS_PRIOR_ART.md` 判定的硬核修订结论

1. **`C.2`（维持 `P`，解除“需精读 TRACE 定位差异”悬念，修正先驱归类）**：
   - **维持 `P`**：硬件位平面拆分存储 + 片上元数据索引 SRAM + 按精度掩码选择性读位平面 + 位平面感知 DRAM 调度，已被 **TRACE (`2509.03377`)** 在 ASAP7 7 nm @ 2 GHz 完整 SystemVerilog 综合验证（且 TRACE 原生保留未修改 `CXL.mem` 协议与 BF16/FP8 无损压缩）。
   - **先驱列表修正**：`MVDRAM [2503.23817]` 实际是商用 DDR4 模拟时序违例存内计算（PUD `RowCopy`/`MAJX`），与 `BitPlane-DMA`（HBM3E 外置位平面存储控制器）范式正交，不应作为 C.2 主先驱；C.2 的真正近邻群是 `TRACE [2509.03377]`、`SmartQuant [xie2024smartquant]`、`Page Parcels [2612.21497]`、`Coffee [chen2026coffee]`、`DPS [nguyen2026dps]`、`PagedWeight`。
   - **定位我方真实窄增量**：(a) HBM3E 32-PC 面向可组合 INT4 脉动阵列的 **12-bit 动态稀疏残差槽压紧 + 4 KiB 空闲链表块池 + 脏置换表追踪 + 冷加载写通旁路**；(b) **48-bit 双射逆 XOR PC 不变聚合器 + 跨切片半字交织**；(c) **有界误差预算比较器（Theorem 1 / 外扩舍入在线 KV Proposition 2）与 3W 信用自动冲刷亚 3 μs 硬件 RCU 层范围回收**；(d) **3-桶波调度器解决异构精度脉动锁步分化**。
2. **`C.4`（由 `P` 修订为 `P / V`，强烈收紧“增量”口径，指出 2 处重大自我幻觉与 1 处基线硬伤）**：
   - **重大纠偏 1（“无 FP64 芯片实测”并非独有且实现劣于先驱）**：`2508.00441`（Mukunoki 2025）已在 GPU 端用 32/64-bit 纯整数完整模拟 FP64 切片与累加（逐比特等价 IEEE RN-even），实现真正的 **0 条硬件 FP64 指令 DGEMM**（RTX 5060 Ti 上开销极小）。反观我方 `03_SC27_SuperFP64_HPC`：P800 实测其实是 **CPU 辅助的宿主机编码 + XPU FP32 精确块乘 + CPU FP64 `TwoSum`**，端到端慢了 **218×**（9.26 s vs 42.5 ms），并非真·设备端零 FP64 闭环；而我方 H20 融合 WMMA 核仍大量依赖硬件 FP64 双字算术（`fma()`/`__dadd_rn`）。因此“无 FP64 芯片实测”不能夸大为领先增量，只能定位为“无可靠 FP64 芯片上的正确性恢复验证”。
   - **重大纠偏 2（稠密 DGEMM 已被 Ozaki-II 碾压，缺失关键基线 -> 标为 `P / V`）**：`2504.08009`（Ozaki Scheme II，CRT 中国剩余定理）将矩阵乘次数从 Ozaki-I 的 $O(s^2)$（36–66 次，或我方 INT4 的 105–151 次）骤降至 **$O(s)$（14–18 次）**，在 GH200 上跑出 **56.6–80.2 TFLOPS**（超过原生 FP64 Tensor Core 的 61.9 TFLOPS！），RTX 4090 上达 **7.41–9.81 TFLOPS**（15.8× 原生 FP64），且无需缓存全部切片。同时 `2306.11975` 早于 2023/2024 年即从理论证明 INT4-INT32 在 Ozaki-I 下比 INT8-INT32 多约 6× GEMM 而不具吞吐优势。我方 SC27 稿件未与 Ozaki-II (`GEMMul8`/cuBLAS Ozaki-II) 及 `EmuGEMM` 实测对标，属于明显基线缺口。
   - **定位我方真正站得住脚的窄增量**：仅限于**强空间衰减算子（如 Yukawa $\xi=0.25$、Clustered RBF、$10^6\times$ 异方差核）且严格要求超 FP64（$B=56$）预截断双字（DD）精度证书**的场景下，将 **Tile 级前缀安全平衡编码 + 联合 $S=0$ 剪枝与可变三角深度 $S_{m,t}$ + 可执行定向舍入（`FE_UPWARD`/`FE_DOWNWARD`）行级认证 + 贪心聚合调度 + $2^e$ 精确行均衡 + 带类型回退契约** 融合进单启动 CUDA WMMA 核。

---

## 第一部分：C.2 先驱精读（存储控制器与内存组织）

### 1. 论文精读：`2509.03377` — TRACE（RPI, arXiv v3, 2026-01）

#### (1) 核心问题与适用前提
- **核心问题**：长上下文 LLM 推理中，当权重或 KV Cache 溢出 HBM 进入 CXL Type-3 内存扩展层时，CXL 链路（PCIe 7.0 x16 单向 256 GB/s）与设备侧 DDR（DDR5-6400 51.2 GB/s、DDR6-12800 102.4 GB/s）带宽远低于 HBM（~1 TB/s/stack），导致解码严重受限于 CXL 带宽（p.1–2）。
- **两大根本障碍**（p.1–2）：(i) 传统按字（word-major）交错存储符号/指数/尾数，且 KV 按 token-major 写入，导致直接跑 LZ4/ZSTD 几乎无效（Table I, p.2：KV 上 LZ4 全为 0.0%，ZSTD 仅 0.9%–6.5%）；(ii) 传统固定字宽缓存行读取使软件层的细粒度精度分级（如 Top-5 页 BF16 + 下 3 页 FP8 + 下 2 页 FP4）无法转化为物理 DRAM 字节与行激活节省。
- **适用前提**：CXL Type-3（`CXL.mem`）设备侧近数据控制器架构；保持主机可见 `CXL.mem` 负载/存储接口和标准字格式不变，要求无损路径透明、弹性降精度路径通过驱动/分配器映射到不同虚拟地址别名（opt-in，p.6）。

#### (2) 数学原理、精确公式/定理与证明深度
本文属体系结构工程论文，**无形式化误差定理或收敛证明**，核心为确定性数据变换恒等式：
- **位平面转置（Eq. 1–2, p.4）**：对 $m$ 个 $B$-bit 数值组成的块，字主序矩阵 $X[j, i] = \mathrm{bit}(x_j, i)$（$m \times B$），物理存储其转置 $P = X^T$（$B$ 个连续位平面 $P_{B-1}, \dots, P_0$）。
- **KV 跨 Token 通道主序分组与指数差分（Eq. 3–5, p.5）**：缓冲 $n$ 个 token，对通道 $j$ 构成时间序列 $G_j = \{k_{t,j} \mid t=0,\dots,n-1\}$；缓冲 SRAM 需求 $S_{\mathrm{buf}} = n \cdot C \cdot b + S_{\mathrm{ovhd}}$（Eq. 4）；取基准指数 $\beta_j$ 做差分 $\delta_{t,j} = \mathrm{Exponent}(k_{t,j}) - \beta_j$（Eq. 5），将通道内时间平滑性转化为高位平面长连零。
- **弹性精度位平面掩码与保护平面（Eq. 6, p.6）**：对目标格式 $N_i = 1 + r_E + r_M$，精确选取平面集合：
  $$S_{\mathrm{req}} = \{P^{\mathrm{sgn}}\} \cup \{P^{\mathrm{exp}}_{E-r_E, \dots, E-1}\} \cup \{P^{\mathrm{man}}_{M-r_M, \dots, M-1}\}$$
  可选多读保护平面 $(d_E, d_M)$（共 $1+(r_E+d_E)+(r_M+d_M)$ 平面）在片上执行 round-to-nearest 舍入以抑制截断误差。
- **重建流水线（Eq. 7–8, p.7）**：$X_{\mathrm{out}} = (T^{-1} \circ R \circ D)(S_{\mathrm{req}})$，其中 $D$ 为解压（LZ4/ZSTD）、$R$ 为算术重建（含保护位舍入与缺失 LSB 补零回 16-bit 容器）、$T^{-1}$ 对权重为恒等映射、对 KV 为转置恢复。
- **HBM 划分模型（Eq. 9, p.8）**：$H_w = \alpha H_{\mathrm{user}}, H_{kv} = (1-\alpha)H_{\mathrm{user}}$。

#### (3) 数值格式、编码、尺度与比特开销
- **支持格式**：原生 IEEE/AI 浮点与整数格式（BF16、FP8 `E4M3`、INT4），不改变外部算术契约；弹性别名可切出 FP12/FP8/FP6/FP4/FP0/INT2 视图（Fig. 17, p.11）。
- **编码与块粒度**：以 **4 KB** 对齐 DRAM 行作为位平面转置与压缩块单元；采用通用商用无损编解码器 **LZ4 / ZSTD**（p.5–6）。
- **元数据与比特开销**（§III-D, p.7）：设备 DRAM 保留区存储完整 **Plane Index**，每 4 KB 块占 **64 B**（**1.56% 容量开销**），记录 plane-bundle 基址、各平面压缩长度与 codec/bypass 标志；片上 SRAM 缓存热点 Plane Index（Table V 占 0.83 mm²）；KV 每流维持常量级基准指数 $\beta$ 与窗口索引。

#### (4) 核心算法、在线/离线开销与复杂度
- **权重写/读路径**：权重离线/静态无需跨 token 缓冲和指数差分，直接转置为位平面并按平面压缩；读路径前端解码地址别名生成平面掩码 → 查片上 Plane Index 缓存（命中 2 周期；缺失多付 1 次 DRAM 读，不重读数据平面）→ 按平面掩码过滤 RAS 行激活 → 流式解压与重构（与 DRAM 传输重叠，p.7, 12）。
- **KV 在线写路径**：缓存行写入在片上 SRAM 暂存缓冲聚合满 4 KB 窗口 → 跨 token 通道主序转置 → 指数差分 $\delta_{t,j}$ → 位平面打包 → 32 通道 LZ4 压缩后提交 DRAM（p.5–6）。
- **旁路机制**：不可压缩块或未压缩区直接绕过 codec，延迟降至 76 周期（38.0 ns，p.12–13）。

#### (5) 硬件/内核/系统实现
- **RTL 与工艺**（§IV-E, Table V, p.12）：完整 SystemVerilog 实现，**ASAP7 7 nm @ 2 GHz, 0.7 V** 综合，设计匹配 **256 GB/s** 设备侧 DDR 吞吐。
- **面积与功耗对比（Table V, p.12）**：
  - `CXL-Plain`：3.91 mm²，9.0 W，71 周期（35.5 ns）；
  - `CXL-GComp`（通用 4 KB 内联 LZ4 基线）：6.66 mm²，21.4 W，84 周期（42.0 ns）；
  - `TRACE`：**7.14 mm²**（比 GComp +0.48 mm² / **+7.2%**；其中 PHY 3.50、32-lane LZ4 Codec 1.92、Codec SRAM 0.62、Metadata 0.83 vs 0.42、Scheduler 0.03 vs 0.02、Transpose/Recon 0.06、Other 0.18）、**22.4 W**（+4.7%）、**89 周期（44.5 ns）** load-to-use 延迟（+5 周期 / +6.0%；压缩率 3× 时降至 85 周期 / 42.5 ns，旁路 76 周期 / 38.0 ns，Fig. 22–23, p.12–13）。
- **系统与 DRAM 仿真**：DRAMSim3（4 通道、每通道 10×4 DDR5-4800）+ Python 一阶带宽系统吞吐模型（假设 512 GB/s 单向 CXL 链路、256 GB/s 设备 DDR、76 GB 可用 HBM）。

#### (6) 实验规模、模型、基准与精确量化结果
- **模型与数据集**：LLaMA 3.1 8B/70B、Gemma 2 2B、Mistral 7B、OPT 1.3B/13B/30B、Mixtral 8×7B、LLaMA-MoE-3.5B、GPT-OSS-120B（BF16 与 MXFP4）；数据集 WikiText、BookSum (LongBench)、C4、UltraChat、PIQA/WinoGrande/LAMBADA/MMLU。
- **无损压缩效率（§IV-C, Table IV & Fig. 15–16, p.9–10）**：
  - **BF16 权重（ZSTD）**：LLaMA 3.1 8B **1.34×（−25.2%）**、70B **1.34×（−25.6%）**、Mixtral 8×7B **1.32×（−24.4%）**、LLaMA-MoE-3.5B **1.33×（−24.9%）**；
  - **已量化权重叠加无损增益**：FP8 仅剩 **8.0%–9.9%**（1.09–1.11×）；**INT4 仅剩 0.9%–2.1%**（1.01–1.02×）；
  - **BF16 KV Cache（LLaMA 3.1 8B, ZSTD）**：WikiText 全局 **1.81×（−44.8%）**（峰值层 2.69× ZSTD / 2.31× LZ4，vs CXL-GComp 1.21×）；BookSum 全局 **1.88×（−46.9%）**（峰值层 2.10× ZSTD / 1.93× LZ4，vs CXL-GComp 1.33×）。
- **端到端系统建模吞吐（§IV-B, Fig. 12–14, p.8–9）**：
  - `GPT-OSS-120B-MXFP4`（60 GB 权重驻留 HBM，KV 溢出）：128k 时 **68.99 vs 16.28 tok/s（4.24×）**；196k 时 **32.03 vs ~8.21（3.90×）**；256k 时 **16.28 vs 5.49（2.97×）**；
  - `GPT-OSS-120B` BF16（权重与 KV 均溢出，$\alpha=0.8$）：4k 时 42.02 vs 36.97 (GComp) / 33.61 (Plain)；128k 时 **40.29 vs 10.97–11.30（~3.6×）**；最优 $\alpha$ 峰值 41.51 tok/s ($\alpha=0.771$) vs Plain 30.89 ($\alpha=0.592$)。
- **弹性精度 DRAM 能耗与延迟（DRAMSim3 关闭压缩，§IV-D, Fig. 18–21, p.10–11）**：
  - **Per-expert（MoDE）**：BF16 权重读能耗降 **25.9%–29.9%**（Mixtral 最高 29.9%），FP8 降 19.6%，INT4 降 17.9%（Mixtral）；模型加载延迟最高降 **30.0%**（Mixtral 705.90→495.06 ms；LLaMA 70B 910.58→674.73 ms 降 25.9%；INT4 70B 251.03→214.11 ms）；
  - **Per-head / Per-neuron（OPT 30B）**：整模单次加载 DRAM 总能耗最高降 **40.3%**；Attention Head 在 1.6/4.8/8.0 b/w 目标下降 **30.5%/40.4%/40.9%**（49.6→34.5、118.9→70.8、238.9→141.2 pJ/w），MLP Neuron 降 **19.4%/20.3%/33.9%**。

#### (7) 对方方案的已知局限与盲区
1. **端到端吞吐仅为 Python 一阶带宽上限模型**：未考虑排队、片上元数据 cache miss 拖尾、KV 写回反压、多流并发冲突或真实 CXL 链路协议延迟（§IV-B 明确承认只隔离 bytes-per-token，p.8）。
2. **两大机制割裂评测**：§IV-B 仅测压缩路径，§IV-D 为隔离测试关闭了压缩，未评测“压缩 + 弹性精度 + KV 并发写入”的联合耦合性能（§V p.13 自承留待未来工作）。
3. **对低比特 INT4 几乎无压缩红利**：INT4 权重无损压缩仅 0.9%–2.1%（Table IV），且其位平面面向 IEEE 浮点拆字段（Sign/Exp/Mantissa），无法解决稀疏块级残差动态升级导致的碎片问题。
4. **无容量回收与无计算阵列耦合**：地址别名共享全部 $L \cdot N_1$ 物理位平面，**不能**将低精度不用的低位平面物理容量实时回收给 KV Cache；也不处理脉动阵列混合精度锁步分化或形式化误差界控制。
5. **硬件绝对开销高**：包含 32 通道 LZ4 引擎与大元数据缓存，总面积达 **7.14 mm²**、功耗 **22.4 W**（仅适合 256 GB/s 级独立 CXL 控制器芯片，无法按 tile 复制 32 份放进 HBM3E 片上通道）。

#### (8) 与我方 `BitPlane-DMA` (`C.2`) 的硬核逐维对照
- **TRACE 碾压/领先我方之处**：(1) **透明兼容性**（保留未改 `CXL.mem` 与原生 BF16/FP8 计算核，不强制换全芯片 INT4 阵列）；(2) **零精度损失压缩**（BF16 KV −46.9%、权重 −25.2% 完全无损）；(3) **更高综合频率与更大模型评估范围**（ASAP7 7 nm 达 **2.0 GHz** vs 我方 **584.7 MHz**；评测涵盖 70B/120B 级模型 vs 我方仅 Qwen2.5-0.5B 与 GPT-2 真实检查点）；(4) **KV 通道主序 + 指数差分预处理**有效挖掘了跨 token 相关性。
- **本质重叠之处**：硬件位平面拆分 DRAM 布局、片上索引目录 SRAM、按精度需求选择性跳过低位平面 DRAM 激活（`RAS`/行过滤）、位平面感知 DRAM 调度器。
- **我方 `BitPlane-DMA` 领先或具备真实窄增量之处**：
  1. **面向 HBM3E 32-PC 的极简硬件开销**：完整 32-tile 集成库存仅 **0.252 mm²**（每 tile 7,863.6 μm²，含 17.5 KiB 6T SRAM 与 128 B 重组/CDC FF，仅占 1 MiB 暂存器 2.24%），能耗仅占 HBM3E 的 0.60%–0.70%，比 TRACE 的 7.14 mm² / 22.4 W 低一个半数量级（因摒弃重型 LZ4 codec）；
  2. **动态稀疏残差压紧与 4 KiB 块池**：TRACE 是静态 4 KB 压缩流索引，我方用 12-bit SoA 目录 + 4 KiB 空闲链表将稀疏动态升级碎片从 87.5% 降至 **19.63%**（4.46×），并有冷加载写通旁路（`INIT_STREAM_BYPASS`）解决单口 SRAM 带宽瓶颈；
  3. **HBM3E 48-bit 双射逆 XOR 地址映射 + 跨切片半字交织**：在 1,228.8 GB/s HBM3E 栈上实现 0/147,456 冲突、79.3%–85.7% 峰值带宽与 48-credit 闭环耦合；
  4. **形式化误差比较器 + 亚 3 μs 零拷贝 RCU 回收 + 3-桶波调度器**：TRACE 完全无误差上界保证（Theorem 1 / 在线 KV Proposition 2）、无物理容量权重→KV 瞬时回收（我方 0.56 μs 典型 / 2.82 μs 5,700-CK 最坏界）、无混合精度脉动阵列去分化调度（92.3%–96.8% vs 锁步 35.8%–68.2%）。

#### (9) 判定修订建议与方向 A 启示
- **判定修订**：`C.2` 维持 **`P`**，将原备注“需精读 TRACE 定位差异”更新为明确差异边界（“核心位平面选择性取数与片上索引架构已被 TRACE [2509.03377] 覆盖；我方窄增量为面向 HBM3E 可组合 INT4 阵列的轻量无 Codec 动态 4 KiB 残差槽压紧、双射逆 XOR 跨切片交织、亚 3 μs 硬件 RCU 容量回收与 3-桶波调度”）。
- **方向 A 启示**：下一代原生整数芯片若接 CXL 扩展层，可直接将 TRACE 的“KV 跨 token 通道主序 + 指数差分”移植到我方的 `E5M3`/`E8M0` 块尺度与 `P0/P1/P2` 位平面上（对 `E8M0` 尺度平面做差分压榨无损压缩）；同时我方 `BitPlane-DMA` 综合主频（585 MHz）明显偏低（受限于 `bp_dma_engine_sram_top` 1,710 ps 关键路径），需加 1 级流水线冲向 ≥1.5 GHz 以匹配先进 7 nm 控制器水准。

---

### 2. 论文精读：`2612.21497` — Page Parcels（UW-Madison, arXiv v1, 2026-12）

#### (1) 核心问题与适用前提
- **核心问题**：LLM 推理中权重和长上下文 KV Cache 占据巨大内存容量与解码带宽（Table 1, p.4：32K 上下文下 KV 占总容量 >20%，batch 8 时占解码流量 >50%）。现有软件无损压缩方案（如 DFloat11）虽缩容至 ~70%，但 GPU 端解压开销巨大导致推理反而慢 1.3×–3.6×（Fig. 9, p.19），且不覆盖动态生成的 KV Cache。
- **适用前提**：**严格无损**保留原生 BF16 / FP8 浮点比特与现有计算核；目标访问模型限定为**只读权重 + 一次写入后流式读取（write-once, streaming read）的 KV 块**；明确排除原地覆写、一致性可写别名、跨帧单块迁移与细粒度回收（§6.1, p.12–13）；需要 OS/运行时系统调用支持（`load_recoded()`, `recode_init()`, `malloc_recoded()`）。

#### (2) 数学原理、精确公式/定理与证明深度
无数学定理，采用信息论熵分析 + 确定性变长对齐核算 + Roofline 灵敏度界：
- **零阶香农熵分析（Table 2–4, p.5–6）**：以 Llama3.1 权重为例（Table 3），符号位熵 0.999、尾数熵仅比位宽少 0.1 bit（BF16 6.912/7，FP8 2.978/3），而指数熵远低于位宽（BF16 2.583/8 省 5.4 bit，FP8 2.582/4 省 1.4 bit）。Top-7 指数覆盖 BF16 权重 96.6%–97.4% 与 KV 93.4%–96.8%，Top-3 覆盖 FP8 权重 69.2%–73.8%。
- **对齐块大小公式（Eq. 1, p.7）**：对 1 KB（512 个 BF16 值）块，3-bit 指数码占 192 B + $X$ 个离群原始指数占 $X$ B + 未改符号尾数占 512 B，64 B 缓存行对齐后：
  $$B_{\mathrm{chunk}}(X) = 64 \left\lceil \frac{704 + X}{64} \right\rceil \text{ bytes}$$
  仅当至少节省 1 个缓存行（此例 $X \le 256$）才编码，否则回退原生块。
- **带宽-解码器吞吐下界与开销灵敏度界（Eq. 2–3, p.20）**：
  $$T_{\mathrm{data}} \ge \max\left(\frac{r D_0}{B}, \frac{D_0}{Q}\right), \qquad S_{\mathrm{real}} = \frac{1}{1/S_{\mathrm{ideal}} + \Delta / T_{\mathrm{native}}}$$
  要达到流量上限必须满足解码器重建吞吐 $Q \ge B/r$；对投影加速 1.26–1.40×，未隐藏开销容忍盈亏平衡线 $\Delta / T_{\mathrm{native}} < 20.6\%\text{–}28.6\%$。

#### (3) 数值格式、编码、尺度与比特开销
- **定宽指数重编码 + 显式离群流（§3.2, §3.4, p.6–8）**：
  - **BF16**：$N_{\mathrm{enc}}=3$，`000–110` 映射 Top-7 指数，`111` 为逃逸码 + 原始 8-bit 指数写入有序离群表；平均 11.24 bit（vs 16 bit）。
  - **FP8 (`E4M3`)**：$N_{\mathrm{enc}}=2$，`00–10` 映射 Top-3 指数，`11` 为逃逸码 + 原始 4-bit 指数；平均 7.2 bit（vs 8 bit）。
  - 块内物理布局顺序：**[重编码指数流] → [有序离群指数表] → [未改 Sign+Mantissa 数组]**，允许解码器先解指数同时流式预取尾数。
- **三层元数据与开销核算（§4, Table 6, p.8–10, 16）**：
  - **PPT（Page Parcel Table）**：替代末级页表，64-bit PPTE 含 `V`、`R`（是否重编码）、`F`（是否跨两个物理帧）、`T`（数据类型）、`8-bit metaID`、起始缓存行偏移、结束物理帧 `PFN`（相对常规 PTE 零额外空间，但暂未完整编码权限位，p.13）；
  - **CVT（Chunk Vector Table）**：按 VPN 索引，每 64 B 缓存行 1 bit（**0.195%** = $N/512$，与页大小 4 KB/64 KB/2 MB 无关），用 `10` 标编码块起始、`11` 标未编码原生块起始（要求编码块 $\ge 2$ 行以消除歧义）；
  - **RDT（Recoding Dictionary Table）**：片上共享字典表，每条目 7 B（BF16），评估中最大配置仅需 143 项（**≤1 KB**，Llama3.1 全部 390 万权重页仅共享 26 项字典！）；每活跃解码流约 16 B 状态；
  - **64 B 对齐打包浪费**：代表值 **0.820%**（每 4 KB 块 28–36 B）；加上 CVT 总计明确核算开销仅 **1.02%**（注：不含块级 SRAM 缓冲与分配器碎片）。

#### (4) 核心算法、在线/离线开销与复杂度
- **静态权重离线重编码（§5.1, p.12, 17）**：按虚拟页统计指数直方图、跨页去重合并 `metaID` 并落盘，16 核 Xeon 耗时 **24–110 分钟**。
- **动态 KV 在线重编码（§5.2, §6.4, p.12–14）**：不在线统计直方图，改用**离线 profiled 每层 K/V 固定映射**下发至片上 RDT（跨不同领域/长度最高 12× 提示词迁移时，value-stream MDR 漂移 $\le 0.06$ 百分点，Fig. 8, p.16）；写入凑满一个块（512 B–4 KB）后硬件编码器判断能否省 ≥1 行并更新 CVT/PPTE。
- **跨帧打包寻址（§4.1, p.8–9）**：包裹（Parcel）按缓存行对齐紧密连续拼接，最多跨越 2 个物理帧；当 `F=1` 时需结合前驱 PPTE 定位起始帧（离线静态权重可连续分配物理帧用 `PFN-1` 避免查前驱）。

#### (5) 硬件/内核/系统实现
- **无 RTL 综合、无原型硅片**（§6.5, §7.4 诚实披露，p.14, 20）：仅给出概念微架构（Fig. 5–6）与吞吐预算测算——对 51.2 GB/s 64-bit HBM3 通道、500 MHz 解码器与 MDR=70，每通道需至少 **74 个指数/周期**的解码与编码吞吐（估算每通道 2–4 个编解码器，未经 RTL 综合验证面积/时序/功耗/反压）。
- **仿真与校准**：Ramulator 2.0（64 B 事务，2 层调度回放 HBM3 与 DDR5，最多 16 路交织）+ NVIDIA A100-80GB 上 vLLM 与 Transformers (DFloat11 0.5.0) 实测校准的 Roofline 模型。

#### (6) 实验规模、模型、基准与精确量化结果
- **模型与基准**：Gemma2-9B、Llama3.1-8B、Qwen3-4B、DeepSeek-Coder-V2-Lite (16B MLA+MoE)；全 BF16 及混合精度（Attn/MLP FP8 + 其余与 KV 为 BF16）；LongBench MultiNews、GovReport（含 32,768 token）、RepoBench-P + 128 步贪心解码。
- **净物理占用（Fig. 7, p.15，含对齐浪费与 CVT）**：
  - **全 BF16**：**70.9%–71.2%**（Gemma2 70.9%、Llama3.1 71.1%、DSv2 71.1%、Qwen3 71.2%，接近 ZipNN 66.2% 与 DFloat11 ~70%，远优于 BΔI 99.9%）；
  - **混合 FP8+BF16 KV**：**84.4%–88.2%**（Qwen3 84.4%、Llama3.1 84.9%、Gemma2 86.1%、DSv2 88.2%）；
  - 原生块回退率：BF16 权重 $<10^{-5}$，FP8 权重 0.02%–0.48%，KV $\le 0.003\%$（p.17）。
- **Ramulator 2.0 2 层回放（Table 7, p.18）**：BF16 流量降 **24.7%–28.7%**（因子 0.713–0.753），DRAM 排空周期与流量因子吻合在 0.05 百分点内（0.713–0.754），行缓冲命中率不变（HBM3 0.968、DDR5 0.983）；Llama3.1 32K 模拟 DRAM 能耗 36.8 → 26.6 mJ/step（不含 codec 能耗）。
- **KV 覆盖消融（§7.2, Fig. 9, p.18–19）**：Llama3.1 32K 下仅压权重（`Parcels-W`）流量节省随 batch 从 22% (B=1) 塌缩至 8% (B=8)、5% (B=16)；全压权重+KV（`Parcels-WK`）维持 **27%/26%/25%**。
- **A100 校准 Roofline 投影加速（§7.3, p.19）**：Llama3.1 **1.38–1.40×**、Gemma2 **1.31–1.37×**、Qwen3 **1.26–1.31×**（DSv2 因校准误差 14.7% > 10% 被排除）；软件基线 DFloat11 在 A100 上每步增加 56.5 ms (Llama3.1) / 25.7 ms (Qwen3)，反比原生慢 **1.7–3.6× / 1.3–2.3×**。

#### (7) 对方方案的已知局限与盲区
1. **严重缺乏硬件落地验证**：未做 RTL 综合，编解码器面积、功耗、chunk 级 SRAM 缓冲、74 exp/cyc 的离群索引前缀和硬件开销、系统净能耗收益全部未知（作者在 Table 5 和 §7.4 高度诚实地自我标注）。
2. **仅 2 层回放与离线 Roofline 投影**：不含 TLB/PPTE 缓存缺失开销、CVT 访存冲突、codec 反压与真实多请求调度。
3. **绝对无损导致压缩天花板偏低**：BF16 最多省 ~29%、FP8 仅省 12%–16%，无法像低比特/弹性位平面那样提供 2×–4× 带宽倍增。
4. **跨帧前驱依赖阻塞动态内存管理**：`F=1` 依赖前驱 PPTE 导致单个 parcel 难以独立重映射、迁移或原地容量回收（§6.1 自承）。

#### (8) 与我方 `BitPlane-DMA` (`C.2`) 的硬核逐维对照
- **Page Parcels 领先我方之处**：(1) **100% 比特精确无损**且完全保留原生 BF16/FP8 算子与虚拟页抽象；(2) **虚拟页层共享字典（RDT ≤ 1 KB）与极低目录开销（CVT 0.195%）**架构设计非常优雅，且对跨提示词分布漂移（41 组 LongBench 矩阵）与证据层级边界（Table 5）的科学克制堪称典范；(3) 评测了 4 个主流 4B–16B 模型（含 MLA+MoE DSv2）至 32K 上下文。
- **本质重叠之处**：均在存储子系统通过紧凑元数据表（PPT+CVT vs SoA 目录+Chunk 页表）将逻辑张量解耦为紧致物理存储，覆盖静态权重与在线 KV，并强调绕过重型软件解压以保行缓冲局部性。
- **我方 `BitPlane-DMA` 领先或具备真实窄增量之处**：(1) **可综合门级 RTL + 双 PDK PPA + 4 组 0-mismatch 门级协同验证**（对方 0 RTL）；(2) **物理带宽倍增 1.95×–4.00× vs BF16**（远高于无损 1.26–1.40× 理论天花板）；(3) **支持动态稀疏升级与亚 3 μs 零拷贝 RCU 物理容量回收**（对方严格受限于只读/写一次，无法回收/重映射）；(4) **全系统 48-credit 耦合闭环仿真与脉动阵列波调度**。

#### (9) 判定修订建议与方向 A 启示
- **判定修订**：Page Parcels 与 `BitPlane-DMA` 目标契约不同（无损固定 BF16/FP8 虚拟页组织 vs 有损渐进 INT4 位平面硬件控制器），是 C.2 的**弱近邻/互补参考**，不改变 C.2 的 `P` 判定。
- **方向 A 启示**：Page Parcels 的 **CVT（1 bit/64 B 行）+ 跨帧紧凑打包** 非常值得借鉴到我方下一代芯片的片上/片外非均匀残差流索引中，以进一步压低我方目前 17.0 KiB 目录的元数据占比（1.66% of 1 MiB）；此外其 Table 5“严格分层隔离证据效力”的写法应作为我方顶会投稿的标杆规范。

---

### 3. 论文精读：`2503.23817` — MVDRAM（U. Tokyo / MSR / Tsinghua, arXiv v2, 2025-09）

#### (1) 核心问题与适用前提
- **核心问题**：端侧低比特（1–4 bit）LLM 解码受限于单 batch GeMV 的内存墙。Processing-Using-DRAM (PUD) 可利用商用未修改 DRAM 阵列的模拟特性并行执行高达 65,536 列位串行计算，但受限于子阵列内“列间无法移动数据”的物理缺陷，传统 PUD 做 $M \times N$ GeMV 必须：(1) 将处理器算出的激活向量复制 $M$ 份写回 DRAM（搬运开销与矩阵同量级）；(2) 垂直布局（vertical layout）导致列并行度浪费、未用列被破坏（容量开销）及输出需高能耗位转置（SIMDRAM 报告高达 91% 额外延迟，p.2, 4, 6）。
- **适用前提**：商用未修改 DDR3/DDR4 芯片（实测筛选出支持可靠 `RowCopy` 和最高 `MAJ15` 的特定型号 SK Hynix DDR4-2400）；需扩展处理器内存控制器发出违背 JEDEC 时序的 PUD 命令；低比特权重（2–4 bit）与低比特激活（1–8 bit）单 batch GeMV，非线性算子（Softmax/LayerNorm）仍在处理器侧浮点执行。

#### (2) 数学原理、精确公式/定理与证明深度
核心为布尔多数表决全加器 + MAC 线性位分解交换求和序（无复杂误差定理，严格整数精确）：
- **PUD 全加器（§II-C1, p.3）**：$s_1 = \mathrm{MAJ}(x_0, x_1, x_2)$，$s_0 = \mathrm{MAJ}(x_0, x_1, x_2, \bar{s}_1, \bar{s}_1)$。因未改 DRAM 缺跨子阵列原生 `NOT`，采用**双轨（Dual-Track）**同时存原码与反码（§VII, p.8）。
- **MAC 按权重位分解与行主序重解释（§VI-B–C, Fig. 8–9, p.7）**：对 $q$-bit 权重 $w_{m,n} = \sum_{i=0}^{q-1} 2^i w_{m,n}^{(i)}$，令第 $i$ 位部分和 $o_{m,i} = \sum_{j=1}^N a_j w_{m,j}^{(i)}$（$r$-bit 宽），则：
  $$o_m = \sum_{i=0}^{q-1} 2^i o_{m,i} = \sum_{i=0}^{q-1} 2^i \sum_{j=0}^{r-1} 2^j o_{m,i}^{(j)} = \sum_{j=0}^{r-1} 2^j \underbrace{\left(\sum_{i=0}^{q-1} 2^i o_{m,i}^{(j)}\right)}_{\text{单行中相邻 } q \text{ 列直接构成 } q\text{-bit 整数！}}$$
  交换 $(i, j)$ 求和次序后，处理器按 DRAM 天然行主序读出 $r$ 行并做移位累加即可恢复 $o_m$，**彻底消除位转置**，同时列并行度扩大 $q$ 倍（$qM$ 列并行）。

#### (3) 数值格式、编码、尺度与比特开销
- **数据格式**：1–8 bit 激活 × 2–8 bit 权重（主攻 $\le 4$-bit，支持补码有符号运算，p.3）；未讨论浮点或动态分组缩放细节（沿用 `ggml` / `llama.cpp` 量化权重）。
- **内存区域与容量开销（§IV, §VII, Fig. 15, p.5, 8–9）**：每子阵列划分 4 区：2 行常量行（全 0/全 1）、矩阵行、计算行、输出行；子阵列内 $N \le 128$。由于采用**双轨法（Dual-Track）**，需额外存储一份完整的反码矩阵（Inverted Matrix Rows，Fig. 15 显示矩阵存储容量近似翻倍！），而计算行和输出行占比很小。
- **可靠性剔除开销（Table I, p.8）**：4 条 DDR4 模组中每行 65,536 列里可靠列数为 **54,365–62,925**（损失 ~4%–17% 列），仅在连续 $q$ 个可靠列上映射。

#### (4) 核心算法、在线/离线开销与复杂度
- **在线向量编码（On-the-Fly Vector Encoding, §V, Fig. 6, p.5–6）**：利用 GeMV 全部 $M$ 行共享同一激活向量 $a$ 的特性，不再把 $a$ 写入 DRAM，而是把部分积 $w \land a$ 替换为处理器按 $a$ 的比特值动态修改预制 PUD 命令模板中的源行地址——$a=1$ 时发 `RowCopy(w_row -> target)`，$a=0$ 时**直接跳过该操作及后续全加器**（比特稀疏优化）。
- **编码复杂度**：$O(n)$ 相对激活向量长度；DDR4-2400 约每 1.5 ns 处理 1 条命令，单线程 CPU 即可实时生成并与 DRAM 执行完全重叠（p.6）。

#### (5) 硬件/内核/系统实现
- **真实硬件原型（§VII, Fig. 11, Table II, p.8）**：Host PC（Intel Core i7-9700K）+ **Xilinx Alveo U200 FPGA** 运行开源 **DRAM Bender** 内存控制器 + **4 条商用 SK Hynix DDR4-2400 (`HMA851U6CJR6N-UHN0`)**（从 16 款模组中筛选出唯一高可靠支持 RowCopy + MAJ15 的型号），77 GB/s 总带宽。
- **软件栈集成**：集成至 `llama.cpp` / `ggml`，替换 `mulmat_op` 算子。
- **对比基线与功耗工具**：CPU（i7-9700K + 同款 DDR4-2400，Intel RAPL 测功耗）、GPU（Jetson Orin Nano, LPDDR5 68 GB/s, 8 GB 显存，`tegrastats` 测功耗并按 DDR4 归一化）；MVDRAM 自身能耗用 **CACTI** 估算（非实测功率计！）。

#### (6) 实验规模、模型、基准与精确量化结果
- **GeMV 微基准（32000×4096, 50% 激活比特稀疏, 1,000 次均值, §VIII-B, Fig. 12–14, p.9）**：
  - 1-bit 激活 × 2-bit 权重：MVDRAM **0.19 ms**（0.14 ms 存内计算 + 0.05 ms 聚合）vs CPU 1.44 ms（**7.29×**）与 GPU 1.70 ms（**8.55×**）；能效 **30.5×** vs CPU、**8.87×** vs GPU；
  - 大矩阵（32768×32768, 2-bit）：**3.38×** vs CPU、**3.74×** vs GPU；
  - 高位宽衰减明显（Fig. 12）：当向量与矩阵位宽升至 4–8 bit 时，MVDRAM 相对 CPU/GPU 优势迅速收窄甚至在更高位宽趋近/落后。
- **端到端 LLM 推理（`llama.cpp`, 生成 256 tokens, 10 次均值, Fig. 16–17, p.10）**：模型 Llama2-7B、Llama2-13B、Llama3-8B、Phi-4：
  - **2-bit Llama2-13B**：吞吐 **2.18×** vs CPU、**3.33×** vs GPU；每 token 能效 **3.04×** vs CPU、**1.83×** vs GPU；
  - **4-bit Llama2-13B**：吞吐 **1.31×** vs CPU，能效 **2.35×** vs CPU（GPU 因 8 GB 显存限制省略大图部分配置）。

#### (7) 对方方案的已知局限与盲区
1. **严重依赖特定商用 DDR4 芯片的未定义模拟行为**：16 款模组中仅筛选出 1 款 SK Hynix DDR4-2400，且仍存在 4%–17% 不可靠列；对 HBM/LPDDR5 仅为“纸面外推”（§IX p.10），无任何 HBM 实证，无法直接用于数据中心高可靠 HBM3E。
2. **双轨法导致权重容量翻倍**：为规避无 `NOT` 门需存原码 + 反码（Fig. 15），在 4-bit 下几乎抵消一半容量压缩红利。
3. **仅适合极低比特（1–2 bit）与 batch=1 GeMV**：位串行时间随 $(q_{\mathrm{act}} \times q_{\mathrm{wt}})$ 平方增长，超过 4-bit 或 batch > 1（GeMM）时吞吐迅速崩塌，且无法执行动态精度升级/降级或 KV 写入计算。
4. **基线偏弱与能耗估算不对称**：仅对比老旧桌面 CPU（i7-9700K）与低端嵌入式 GPU（Jetson Orin Nano, 68 GB/s），且 MVDRAM 能耗来自 CACTI 仿真而非像 CPU/GPU 一样实测芯片/板卡功耗（忽略 FPGA/定制控制器功耗）。

#### (8) 与我方 `BitPlane-DMA` (`C.2`) 的硬核逐维对照
- **范式本质差异（正交而非替代）**：MVDRAM 是**商用 DDR4 模拟存内计算（PUD）加速器**（把 DRAM 阵列本身当 ALU，面向端侧 1–2 bit batch=1 GeMV），而 `BitPlane-DMA` 是**数据中心 HBM3E 精确数字存储控制器**（服务于片上 128×128 可组合 INT4 脉动阵列，面向 4/8/12-bit 动态精度与高带宽 batch 推理）。
- **MVDRAM 领先我方之处**：(1) **真实硬件原型验证**（真实 DDR4 模组 + Alveo U200 FPGA 跑通端到端 `llama.cpp` Llama2-13B/Llama3-8B/Phi-4 生成 256 tokens，而我方 C.2 目前为 Yosys 综合 + Ramulator 级仿真 + 0.5B/GPT-2 质量评估）；(2) 在极低比特（W2A1）下通过“彻底消除权重搬运”实现 7.29× 加速与 30.5× 能效。
- **我方 `BitPlane-DMA` 领先之处**：(1) **100% 确定性数字可靠（0 模拟错误、不挑颗粒）**，支持 HBM3E-9.6 Gbps 1.23 TB/s 级高带宽与任意 batch GeMM；(2) **支持 4/8/12-bit 动态精度自适应升级与亚 3 μs RCU 物理容量回收**；(3) **无双轨容量翻倍惩罚**。

#### (9) 判定修订建议与方向 A 启示
- **判定修订**：建议在 `CLAIMS_VS_PRIOR_ART.md` 中**将 `MVDRAM [2503.23817]` 从 C.2 的直接竞品清单中降级标注为“正交 PUD 存内范式”**，替换为更精准的直接先驱（`TRACE [2509.03377]`、`SmartQuant`、`Coffee`、`DPS`、`PagedWeight`）。
- **方向 A 启示**：MVDRAM 的**“求和次序交换实现免转置行主序重组”**思想极具启发性——在我方下一代芯片若探索近存/存内位平面聚合（Near-HBM Base-Die 累加），可借鉴其行向多比特自然解释，避免额外位转置电路；此外，C.2 稿件目前最大短板是**缺乏 FPGA/真机控制器原型与 7B–13B 端到端系统评测**，可参考 MVDRAM 的 FPGA 验证思路补强硬件可信度。

---

## 第二部分：C.4 先驱精读（整数/低精度合成 FP64 与 Ozaki 体系）

### 4. 论文精读：`2306.11975` — DGEMM on Integer Matrix Multiplication Unit (`ozIMMU`, Tokyo Tech / Shibaura IT, 2024)

#### (1) 核心问题与适用前提
- **核心问题**：AI 处理器与消费级 GPU（如 TITAN RTX、RTX A6000、RTX 6000 Ada）普遍配备极高吞吐的整数矩阵乘法单元（IMMU，如 INT8-INT32 Tensor Core），但原生 FP64 吞吐极弱。此前 Mukunoki et al. (2020) 已用 FP16 Tensor Core 跑通 Ozaki 方案模拟 DGEMM，本文首次系统论证并实现**用整数矩阵乘法单元（INT8-INT32 IMMU）运行 Ozaki 方案**，在精度、访存、GEMM 次数与吞吐上全面超越 FP16 Tensor Core（p.1–2）。
- **适用前提**：目标矩阵尺寸 $2^{11} \le m, n, k \le 2^{20}$（称为“target range”，p.5）；输入矩阵指数分布不太宽（$\phi$ 较小时少切片即达标）；硬件具备 INT8×INT8→INT32 矩阵引擎（如 NVIDIA TC、AMD Matrix Core、Intel AMX-INT8、TPU v1 等，Table 1, p.5），**且仍假设设备具备硬件 FP64 累加能力**（Algorithm 3 第 7 行）。

#### (2) 数学原理、精确公式/定理与证明深度
基于 Ozaki 原始无误差变换（Ozaki et al. 2012/2013），重点建立了**块浮点整数切片的理论分析模型**（§3.2, p.5–7）：
- **每切片有效尾数比特数（BPS, Eq. 3–5, p.3, 6）**：为确保长度 $k$ 的内积在累加器有效尾数位宽 $\ell_{\mathrm{acc}}$ 下零舍入误差/零溢出，每片最多承载：
  $$\alpha = \left\lfloor \frac{\ell_{\mathrm{acc}} - \log_2 k}{2} \right\rfloor, \qquad \mathrm{BPS} = \min(\alpha, \ell_{\mathrm{in}})$$
  其中对 INT8-INT32：$\ell_{\mathrm{in}}=7, \ell_{\mathrm{acc}}=31$，故在 **$k < 2^{18}$** 整个目标区间内保持满载 $\mathrm{BPS}=7$（而 FP16-FP32 的 $\ell_{\mathrm{acc}}=24$ 随 $k$ 增大迅速退化，如 $k=4096$ 时 $\alpha=6$）；对 INT4-INT32：$\ell_{\mathrm{in}}=3, \ell_{\mathrm{acc}}=31$，虽无浪费位但 $\mathrm{BPS}=3$ 过小（Table 2, p.6）。
- **关键负结论（直击 INT4 痛点，§3.2.4 & Fig. 4, p.6–7）**：维持 70-bit 尾数空间时，切片数 $s \propto 1/\mathrm{BPS}$，GEMM 次数为 $s(s+1)/2 \propto 1/\mathrm{BPS}^2$。**INT4-INT32 所需 GEMM 次数约为 INT8-INT32 的 6 倍**！即便硬件 INT4 TC 理论峰值是 INT8 TC 的 2 倍，用 INT4 TC 跑 Ozaki-I 依然比 INT8 TC 慢得多。论文明确得出核心结论：**在 INT32 累加的 IMMU 家族中，INT8-INT32 是最适合 Ozaki 方案的硬件原语**（§3.4, p.7）。

#### (3) 数值格式、编码、尺度与比特开销
- **切片格式（Algorithm 4 `SplitInt`, Fig. 3, p.5–6）**：行主序（$A$）或列主序（$B$）共享一个 2 的幂指数偏移 $e_i = \max_j 2^{\lceil \log_2 |R_{i,j}| \rceil}$，将 FP64 尾数按 $\alpha$ bit 一段直接通过位操作切分为 $s$ 个有符号 `int8` 切片矩阵 $M^{(1)}, \dots, M^{(s)}$（每片 1 Byte/元素，消除 FP16 切片中每元素重复存储 5-bit 指数的冗余）。
- **内存开销对比（§3.2.3, Fig. 4[C], p.6–7）**：在中等至大规模矩阵上，比 FP16-FP32 节省 **50%–75%** 工作内存（但依然线性正比于切片数 $s$，在量子模拟中仍需 2.7–7.9 GB 工作内存，Table 3, p.10）。

#### (4) 核心算法、在线/离线开销与复杂度
- **Algorithm 3（p.5）**：(1) `SplitInt` 生成 $s$ 份 INT8 切片与共享指数向量 $e_A, e_B$；(2) 双重三角循环 $i=1..s, j=1..(s-i+1)$ 调用 $s(s+1)/2$ 次 INT8 GEMM（`cublasGemmEx`）得精确 INT32 中间矩阵 $C_{\mathrm{tmp}}$；(3) FP64 缩放累加 $C \leftarrow C + C_{\mathrm{tmp}} \odot (2^{-(i+j)\alpha} e_A e_B^T)$。
- **自适应切片选择 `INT8-AUTO`（§4.4, p.10）**：计算前扫描输入矩阵全部元素，选最小切片数使平均尾数截断损失 $\le T$ bit（$T=0$ 选 12–13 片无损失；$T=1$ 选 8–9 片）。
- **瓶颈剖析（Fig. 9, p.9）**：Nsight Compute 剖析显示，在 $m \ge 2^{12}$ 时 **FP64 累加核已打满 ~90% 显存带宽**，占比远高于 FP16 Ozaki（因 INT8 TC 算得太快），指出后续优化核心在于减少 FP64 累加次数。

#### (5) 硬件/内核/系统实现
- **开源库 `ozIMMU`**（CUDA + `cublasGemmEx` + `LD_PRELOAD` 透明劫持 cuBLAS DGEMM/ZGEMM）。
- **测试平台（4 款 NVIDIA GPU）**：A100 40GB SXM4（FP64 TC 19.5 TF）、TITAN RTX（Turing）、RTX A6000（Ampere）、RTX 6000 Ada（Ada Lovelace, INT8 TC 峰值 737 TOPS）；另用 NVML 100 ms 采样测 10 s 持续功耗计算 GFlops/W。

#### (6) 实验规模、模型、基准与精确量化结果
- **精度测试（§4.2, Fig. 6–7, p.7–8）**：
  - 指数分布宽度扫描（Eq. 6, $\phi \in \{0.1, 1, 2, 4\}$）：$\phi=0.1$ 时 `INT8x9` 优于 DGEMM；$\phi=1..4$ 时 `INT8x9` 误差恶化，需 `INT8x11` / `INT8x13` 维持优于或持平 DGEMM；
  - 零抵消测试（$A \cdot A^\dagger$）：`INT8x9/11/13` 全部显著优于原生 DGEMM（最高位数块精确抵消）。
- **吞吐与能效（§4.3, Fig. 8, p.8–9）**：
  - **A100**：`INT8xX` 比 19.5 TF 原生 FP64 TC 慢 **3–5×**（因 INT8 TC 峰值仅为其 32× 而需 45–91 次 GEMM）；
  - **消费/工作站 GPU**：全面超越 cuBLAS DGEMM 与 `ozBLAS-TC` (FP16)，最高提速 **~6×**（RTX 6000 Ada 上 `INT8x9` 达 ~6 TFLOPS、~20 GFlops/W）；全卡均稳定跑在接近 TDP 功耗，能效正比于吞吐。
- **真实科学应用——量子电路态矢量模拟（§4.4, Fig. 10 & Table 3, p.10, RTX 6000 Ada）**：
  - 电路 A（$N=27, d=13, \text{depth}=15$）：cuBLAS ZGEMM 198.5 s → `INT8-AUTO(T=0)` 101.5 s（**1.96×**, 7.9 GB）→ `INT8-AUTO(T=1)` 45.88 s（**4.33×**, 6.3 GB），平均相对误差 $1.3\times 10^{-13}$ 与 cuBLAS 持平；
  - 电路 B（$N=26, d=12, \text{depth}=50$）：164.5 s → 88.10 s（**1.87×**）→ 42.57 s（**3.86×**, 2.7 GB，误差 $3.9\times 10^{-13}$ vs cuBLAS $2.8\times 10^{-13}$）。

#### (7) 对方方案的已知局限与盲区
1. **对宽指数分布敏感**：共享整行最大指数导致大动态范围下切片数暴涨，内存与 $O(s^2)$ 计算双重爆炸（§2.3.4, §6）。
2. **`INT8-AUTO` 启发性策略无形式化误差保证**：作者在 §6 坦承平均尾数损失阈值 $T$ 既未考虑内积长度 $k$，也无法处理跨矩阵极端尺度耦合（如 $a=[1, 10^{20}], b=[1, 10^{-20}]$ 时截断 $10^{-20}$ 导致灾难性误差）。
3. **无空间局部性/分块自适应**：整矩阵统一固定切片数 $s$，浪费在大量近似零或衰减远场块上；且每次调用独立 `cublasGemmEx` 未融合核，FP64 累加受显存带宽瓶颈制约。
4. **依赖硬件 FP64 累加**：无法直接运行在完全无 FP64 指令的纯整数芯片上。

#### (8) 与我方 `SC27 SuperFP64` (`C.4`) 的硬核逐维对照
- **`2306.11975` 领先/已覆盖我方之处**：(1) **完全奠定了 INT8-INT32 Ozaki-I 的算法、BPS 理论与开源生态**，并早已从第一性原理指出 **INT4-INT32 需要 ~6× GEMM 而不如 INT8-INT32**（我方 SC27 Table 2/3 稠密测试实际重复验证了这一已知结论）；(2) 已落地 `LD_PRELOAD` 透明接管复数 ZGEMM 与 27-qubit 真实量子电路模拟（4.33× 实测端到端加速）。
- **我方 `SC27` 真实窄增量之处**：(1) **从整矩阵共享尺度下沉至 $32\times 32$ Tile 级动态尺度 + 联合 $S=0$ 剪枝与可变三角深度 $S_{m,t}$**，突破了对方宽指数/空间衰减矩阵的效率瓶颈（在强衰减核上比均匀认证 `Ozaki-10` 快 1.32–1.56×）；(2) **从无保证启发式 `INT8-AUTO` 升级为可执行定向舍入（`FE_UPWARD`/`FE_DOWNWARD`）整行预截断 DD 认证契约**（Theorem 5 + Prop. 1 + Cor. 1，0/100,000 误接收，含精确 $2^e$ 行均衡处理 $10^6\times$ 异方差）；(3) **单启动融合 WMMA 核**消除 `cublasGemmEx` 中间矩阵全局显存往返，直接发射 DD 对 $(Y_{\mathrm{hi}}, Y_{\mathrm{lo}})$。

#### (9) 判定修订建议与方向 A 启示
- **判定修订**：强化 `C.4` 判定 **`P`** 的事实依据——稠密整数 Ozaki-I（含 INT4 vs INT8 权衡）已完全由 `2306.11975` 覆盖；我方 SC27 不应再宣称“用 INT4/INT8 做稠密 DGEMM”为主要贡献，而应彻底聚焦于**空间衰减算子的可执行 Tile 级认证自适应调度**。
- **方向 A 启示**：直接印证了原生整数芯片的硬件微架构选型铁律——若芯片只提供纯 INT4 乘法，必须能无缝低开销组合为 **INT8×INT8→INT32**（$\mathrm{BPS}=7$），否则在 HPC 高精度仿真中将承受不可接受的 6× 算力惩罚。

---

### 5. 论文精读：`2504.08009` — Ozaki Scheme II (`GEMMul8`, Shibaura IT / RIKEN, arXiv v4, 2026-09)

#### (1) 核心问题与适用前提
- **核心问题**：传统 Ozaki Scheme I 有两大死穴：(1) 所需低精度 GEMM 次数按切片数呈**平方增长** $k(k+1)/2$（FP64 需 28–55 次 INT8 GEMM），导致在 GH200/H100 等自带强 FP64 Tensor Core 的数据中心 GPU 上仍慢于原生 DGEMM；(2) 必须同时在显存中常驻全部切片矩阵 $A_1..A_k, B_1..B_k$，工作内存消耗巨大（p.3–6）。
- **适用前提**：面向常规有限浮点矩阵乘法（不支持 NaN/Inf/signed-zero，需检测并回退原生例程，p.8）；硬件具备高吞吐 INT8 Tensor Core（或 CPU AVX2/AVX512 FP64 用于四倍精度模拟）；支持高动态范围时需搭配紧致上界估计（`OS II-accu`）。

#### (2) 数学原理、精确公式/定理与证明深度
基于经典**中国剩余定理（CRT / 剩余数系 RNS）**重构浮点矩阵乘法的精确整数模拟（§2.3, §3, p.4–8）：
- **对称取模（Eq. 1, p.3）**：$r = a \bmod m \triangleq a - m \lfloor a/m + 1/2 \rfloor \in [-m/2, m/2]$。
- **2 的幂对角缩放整数化（Eq. 10–11, p.5）**：构造 $D, E$ 使 $C = AB = D^{-1}(DA)(BE)E^{-1} \approx D^{-1} A' B' E^{-1}$，其中 $A' \in \mathbb{Z}_{k_A}^{p\times q}, B' \in \mathbb{Z}_{k_B}^{q\times r}$。
- **CRT 模乘与唯一重建充要条件（Eq. 8–9, 12–18, p.4–6）**：选取 $s$ 个两两互素模数 $m_1, \dots, m_s$，记 $M = \prod_{i=1}^s m_i$，$M_i = M/m_i$，$M_i y_i \equiv 1 \pmod{m_i}$。对每个模数 $t=1..s$ 算 $A'_t = A' \bmod m_t, B'_t = B' \bmod m_t$，在低精度引擎上**零误差**算 $C'_t = A'_t B'_t$，归约 $C''_t = C'_t \bmod m_t$，最后重建：
  $$C''' \equiv \sum_{t=1}^s C''_t M_t y_t \pmod M$$
  只要满足唯一性条件 $2 c_{\max} < M$（Eq. 14–15，其中 $c_{\max} = \max_{i,j}(|A'||B'|)_{ij}$），就能从唯一区间 $(-M/2, M/2)$ 精确恢复 $A'B'$！由此反推可保留的比特预算：
  $$k_A + k_B = \left\lfloor \log_2 \frac{M/2 - 1}{q} \right\rfloor \quad (\text{Eq. 17–18})$$
- **复杂度革命**：精度（比特数 $\approx \log_2 M$）随 GEMM 次数 $s$ 呈**线性增长**，而非 Ozaki-I 的 $\sqrt{\text{GEMM}}$ 增长！对数误差图（Fig. 8, p.12）直观展现 Ozaki-II 随 GEMM 次数线性下降并在高精区彻底反超 Ozaki-I。
- **证明深度**：本论文给出代数唯一性推导与充分条件，严格舍入误差分析归入后续伴随论文 `2602.02549`（Appendix p.13）。

#### (3) 数值格式、编码、尺度与比特开销
- **INT8 TC 模数表（Eq. 19, p.7）**：取不超过 256 的最大两两互素集，例如 $s=16$：
  $$\mathbf{m} = (256, 255, 253, 251, 247, 239, 233, 229, 227, 223, 217, 211, 199, 197, 193, 191)^T$$
  余数落在 $[-128, 127]$（$m_1=256$ 时 $128 \equiv -128 \pmod{256}$ 借补码回绕无缝落入 INT8！），当 $q < 2^{17}$ 时 `cublasGemmEx` 的 INT32 累加绝对无溢出。仅需 **$s = 14\text{–}16$ 次 INT8 GEMM** 即可达到 $k_A = k_B \approx 53$ bit（FP64 等价，Fig. 3, p.7）！
- **CPU FP64 模拟四倍精度模数表（Eq. 20–22, p.7–8）**：取素数满足 $q m_i^2 \le 4 u^{-1}$（如 $q=2^{10}$ 时 $m_i \approx 4.19 \times 10^6$），$s=16\text{–}20$ 达三倍字（$k \approx 160$），$s=21\text{–}25$ 达四倍字（$k \approx 210$，Fig. 4, p.8）。
- **内存开销革命（p.6）**：Part 2 串行循环计算每个模数 $t$，算出 $C'_t$ 并累加至 CRT 缓冲后**立刻丢弃 $A'_t, B'_t$**，工作内存从 $O(s)$ 降至 $O(1)$！

#### (4) 核心算法、在线/离线开销与复杂度
- **Algorithm 1（GPU INT8 TC 版, p.7）**：(1) 确定对角移位 $D, E$；(2) $A'=\mathrm{trunc}(DA), B'=\mathrm{trunc}(BE)$；(3) 模归约生成 INT8 矩阵 $A'_t, B'_t$；(4) INT8 TC 算 $C'_t = A'_t B'_t$；(5) 转 UINT8 余数 $C''_t = C'_t \bmod m_t$；(6) 高精度（GPU 上用 **pseudo-Double-Double**，CPU 上用 6-word）累加 $C''' = (\sum C''_t M_t y_t) \bmod M$；(7) 逆缩放 $C = D^{-1} C''' E^{-1}$。
- **两种上界估计变体（§4.1, p.9）**：
  - `OS II-fast-s`：用 Cauchy–Schwarz 上界 $(|A||B|)_{ij} \le \|A(i,:)\|_2 \|B(:,j)\|_2$ 反推 $D_{ii}, E_{jj}$（开销极低，但过估计大时截断误差略大）；
  - `OS II-accu-s`：额外执行 1 次 INT8 TC 矩阵乘 $A'' B''$ 紧致上界 $|A||B|$，抗宽指数分布 $\phi$ 能力明显更强（Fig. 5, p.10）。
- **可扩展至多矩阵连乘 $ABC$（p.8）**：满足 $qr 2^{k_A+k_B+k_C} < M/2$ 即可直接三连乘。

#### (5) 硬件/内核/系统实现
- **GPU 实现（开源 `GEMMul8`）**：CUDA Toolkit 12.8.61 + `cublasGemmEx` (INT8 TC) + 自定义转换/取模/CRT 累加核；评测平台为 **NVIDIA GH200 Grace Hopper**（原生 FP64 TC 67 TF / 实测 ~61.9 TF，INT8 TC 1,979 TOPS）与 **NVIDIA GeForce RTX 4090**（原生 FP64 1.29 TF / 实测 0.62 TF，INT8 TC 660.6 TOPS）。
- **CPU 实现**：MATLAB 2024b MEX + Visual Studio 2022 OpenMP + AVX2（Core i7-8665U, 4 核）/ AVX512（Core i9-10980XE, 18 核）。

#### (6) 实验规模、模型、基准与精确量化结果
- **GPU FP64 模拟吞吐（Table 3–4, p.9–10）**：
  - **GH200（$N=16384$）**：原生 cuBLAS DGEMM = **60.9 TFLOPS**（峰值 62.0 @ 8192）；`OS II-fast-14` = **80.2 TFLOPS（1.32× 原生 FP64 TC！）**、`OS II-fast-16` = **70.4 TF**、`OS II-fast-18` = **62.6 TF**；`OS II-accu-14` = **71.1 TF**、`OS II-accu-16` = **63.3 TF**、`OS II-accu-18` = **56.6 TF**。
  - **RTX 4090（$N=8192$）**：原生 cuBLAS DGEMM = **0.62 TFLOPS**；`OS II-fast-14` = **9.81 TFLOPS（15.8×！）**、`OS II-fast-16` = **8.76 TF**、`OS II-accu-14` = **9.23 TF**、`OS II-accu-18` = **7.41 TF（12.0×！）**。
- **精度对比（Fig. 5, p.10）**：$\phi=0.5$ 时 $s=14\text{–}15$ 即达原生 DGEMM 精度；`OS II-accu` 在更大 $\phi$ 下仍保持高精度；上限受限于 CRT 累加所用的 pseudo-DD 精度。
- **CPU 四倍精度模拟（Table 5–6, p.13）**：`OS II-22` 与 `OS I-10`（55 次 GEMM）精度相当，但速度达 Core i7 ($n=8000$) 3.47 vs 1.51 GFLOPS（**2.29×**），Core i9 ($n=8000$) 26.3 vs 12.4 GFLOPS（**2.12×**），$n=15000$ 28.8 vs 15.1 GFLOPS（1.91×）。

#### (7) 对方方案的已知局限与盲区
1. **小矩阵开销严重**（Table 3, Fig. 6–7, p.9–11）：在 GH200 上 $N=2048$ 时 `OS II-fast-14` 仅 16.5 TF（远低于原生 56.9 TF），$N=4096$ 仍低于原生（48.6 vs 61.3 TF），受核启动、FP64→INT8 转换与取模主导。
2. **INT8 模数随 $s$ 递减导致超深精度边际收益下降**：$m_{16}/m_1 = 191/256 = 0.74$（p.8），如需超过 100-bit 有效位，互素 INT8 模数会迅速耗尽（小于 256 的互素数总量有限！）。
3. **非渐进式（All-or-Nothing）**：CRT 重建必须集齐全部 $s$ 个模数才能解除模折叠，**无法像位平面（Ozaki-I）那样实现按前缀截断、渐进精化或按 Tile 局部减片**（少算一个模数整个余数系统直接解错，而非优雅降精度！）。
4. **宽动态范围与无形式化舍入界**：在本文 v4 中尚未完成严格舍入误差证明（移至 2602.02549），且仍需 FP64/pseudo-DD 硬件做 CRT 重建与逆缩放；同样不处理 NaN/Inf/signed-zero。

#### (8) 与我方 `SC27 SuperFP64` (`C.4`) 的硬核逐维对照
- **Ozaki-II 碾压我方之处**：
  1. **稠密 DGEMM 绝对吞吐降维打击**：$s=14\text{–}16$ 次 INT8 GEMM vs 我方 Ozaki-I `S=10` 55 次、INT4 `S=15/16` 120–151 次！在 GH200 上直接**反超原生 67 TF FP64 Tensor Core 跑到 80.2 TF**；按 H20（296 TOPS INT8 TC / 0.61 TF FP64）估算，Ozaki-II 理论/实测可轻松突破 **4–8+ TFLOPS**，而我方 SC27 Table 3 在 H20 $N=16384$ 上静态 Ozaki-I `S=10` 仅 **0.916 TF**（`S=8` 1.948 TF），静态 INT4 甚至掉到 **0.487–0.609 TF**（比原生 FP64 还慢）！
  2. **常量级工作内存**：$O(1)$ 切片缓存 vs 我方 Ozaki-I $O(S)$ 预打包切片缓存；
  3. **已获工业界采纳**：NVIDIA `cuBLAS` / `cuEST` 已直接部署 Ozaki-II（论文 Appendix p.13 明确提及）。
- **我方 `SC27` 的结构性差异与窄增量之处**：
  1. **渐进前缀安全 vs CRT 不可截断性**：Ozaki-II 的 CRT 模数没有“高位/低位”之分，因此无法自然支持按 Tile 空间衰减做前缀剪枝与共享打包前缀截断；我方基于平衡位平面的 $S_{m,t}$ 可变三角深度 + $S=0$ 剪枝在强空间衰减算子（83% 剪枝率）下具有独特结构优势；
  2. **严格可执行整行 DD 误差证书（$B=56$）**：我方提供零违规定向舍入认证、$2^e$ 精确行均衡应对 $10^6\times$ 异方差和带类型回退契约，而 Ozaki-II 面对极端动态范围会面临 $2 c_{\max} \ge M$ 折叠失败风险且未提供带 DD 证书的 Tile 自适应框架；
  3. **严肃警告（审稿必问漏洞）**：我方 SC27 论文在 §5 仅把 `cuBLAS Ozaki-II` / `GEMMul8` 写进 Related Work 称 "future work"，**未在 H20 上实测对比 Ozaki-II（哪怕是 Pruned Ozaki-II）**。在 H20 上，`Pruned Ozaki-II` 对 $\xi=0.25$ 仅需对保留的 16.8% 非零块跑 14–16 次 INT8 GEMM，极有可能大幅快于我方 `AdpOz-Agg`（28.4 ms, 1.17 TF）！这是 SC27 投稿前**必须正面补测的生死基线**。

#### (9) 判定修订建议与方向 A 启示
- **判定修订**：`C.4` 修订为 **`P / V`**——在稠密及剪枝对比中缺失已开源的 Ozaki-II (`GEMMul8` / `cuBLAS` Ozaki-II)，若不补测则“比固定深度快 1.32–1.56×”的实测结论在顶会审稿中极具脆弱性。
- **方向 A 启示（极其关键！）**：对于下一代**原生纯整数芯片**而言，**Ozaki-II (CRT) 是纯整数芯片在稠密 HPC 领域打败 FP64 芯片的真正杀手锏**！我方硬件架构应当：**推理/KV/空间衰减用位平面渐进 INT4/INT8，稠密 FP64 科学计算直接把硬件可组合 INT8 模式喂给 CRT Ozaki-II**，并在片上 DMA/后处理单元加入廉价的常数模归约（`mod m_i`）与 CRT 整数累加支持——用单一整数阵列同时拿下 AI 与超算！

---

### 6. 论文精读：`2508.00441` — DGEMM without FP64 Arithmetic (`OzBLAS-FP8 / FP64emu`, Nagoya U., arXiv v3, 2025-09)

#### (1) 核心问题与适用前提
- **核心问题**：直面 2024–2025 年 AI 芯片架构的两大剧烈转向（§1, Table 1, p.1–2）：
  1. **INT8 退潮、FP8/FP4 接管**：NVIDIA GB300 NVL72 规划中 INT8 Tensor Core 算力暴跌至 12 POps/s（仅为 GB200 360 POps/s 的 1/30、FP8 360 PFlops/s 的 1/30！），Hopper 已砍掉 Tensor Core 的 INT4，AMD MI350 发布会亦只强调低精度浮点；
  2. **FP64 停滞乃至彻底移除**：FP64:FP16 比例从 A100 的 1:16 恶化至 H100 的 1:29.5、GB200 的 1:125（GB300 FP64 更从 2,880 跌至 100 TFlops/s），越来越多专用 AI 芯片甚至完全移除硬件 FP64 单元。
  因此本文重新审视 **FP8 Tensor Core 跑 Ozaki 方案**，并首次实现**彻底零硬件 FP64 指令的 GPU DGEMM**（用 32/64-bit 整数模拟切片与累加中的全部 FP64 运算）。
- **适用前提**：目标硬件具备 FP8 (`E4M3`) 或 FP16 Tensor Core（配 FP32 累加）以及常规 32/64-bit 整数标量单元（地址计算标配）；目前实现要求矩阵维数为 16 的倍数（FP8 内存对齐要求，p.4），且整数模拟 FP64 暂略去溢出/下溢/非规格化数处理（p.5）。

#### (2) 数学原理、精确公式/定理与证明深度
采用混合精度 Ozaki-I 无误差内积分解（§3, Eq. 1–11, p.3）：
- **切片移位参数（Eq. 1–3, p.3）**：给定输入格式 Type1（FP64, $m_1=53$）、Tensor Core 输入格式 Type2（FP8 `E4M3` $m_2=4$ 或 FP16 $m_2=11$）、累加格式 Type3（FP32 $m_3=24$）：
  $$\gamma = \left\lceil m_{\text{Type1}} - \frac{m_{\text{Type3}} - \log_2 k}{2} \right\rceil, \quad \xi = m_{\text{Type1}} - m_{\text{Type2}}, \quad \rho = \max(\gamma, \xi)$$
- **递归切片（Eq. 4–9, p.3）**：$c_x^{(p)} = \lceil \mathrm{fl}_{\text{Type1}}(\log_2 \max_i |x_i^{(p)}|) \rceil$，$\sigma = 0.75 \cdot 2^{\rho + c_x^{(p)}}$，$v_i = \mathrm{fl}((x_i^{(p)} + \sigma) - \sigma)$，$x_i^{(p+1)} = \mathrm{fl}(x_i^{(p)} - v_i)$，转换 $x_i^{(p)} \leftarrow \mathrm{cvt}_{\text{Type2}}(2^{-c_x^{(p)}} v_i)$，确保每片点积在 Type3（FP32）中零舍入误差（Eq. 11）。
- **关键量化权衡（Table 3, p.4）**：在满 53-bit 尾数下（采用全 $s^2$ 次而非三角 GEMM）：
  - `FP8 (E4M3) + FP32 accum`：从 $k=8$ 到 $k=65536$ 恒需 **$s=11 \Rightarrow 121$ 次 GEMM**（$k=131072$ 升至 196 次）；
  - `FP16 + FP32 accum`：$k=8..16$ 需 25 次，$k=32..256$ 需 36 次，$k=512..1024$ 需 49 次，$k=2048..4096$ 需 64 次，$k=8192..16384$ 需 81 次，$k=32768..65536$ 需 121 次。
  - 当 $k \ge 8192$ 时，FP8 仅比 FP16 多 $121/81 \approx 1.49\times$ GEMM，但硬件 FP8 TC 吞吐是 FP16 TC 的 **2.0×**，故 FP8 反超 FP16！

#### (3) 数值格式、编码、尺度与比特开销
- **Tensor Core 格式**：选用 **FP8 `E4M3`**（比 `E5M2` 多 1 bit 尾数，避免 `E5M2`/FP6 `E3M2` 需要 196 次 GEMM）；FP4 因尾数过短（仅 2 bit 含隐含位）被认为在传统 Ozaki 中不实用（p.4）。
- **纯整数模拟 FP64（`FP64emu`, §4.2, Listing 1, p.4–5）**：将 FP64 53-bit 尾数拆成两个 `uint32_t`，通过 4 次 `uint64_t` 乘法（`p00, p01, p10, p11`）和进位链实现 128-bit 精确中间积，指数独立整数计算，按 **round-to-nearest-even** 舍入，结果与硬件 FP64 **逐比特完全一致**！相比用三字 FP32 模拟（会受限 FP32 指数范围且仍需少量 FP64），纯整数模拟完整保留 FP64 11-bit 指数域并实现 **100% 零 FP64 指令**。

#### (4) 核心算法、在线/离线开销与复杂度
- **预转置优化（§4, p.4）**：先用 `cublasDgeam` 转置 $A$ 使沿 $k$ 维切片连续访存，后续调用 TN-kernel GEMM（注：若彻底去 FP64，转置仅为 64-bit 比特搬运）。
- **内积维分块（Inner-product-wise blocking, §4.3, p.5）**：沿 $k$ 维切为块长 $k_{bk}$（手动调参测试 1024/4096/8192/16384），对每块独立跑 Ozaki 并在 FP64 中累加。可有效限制 FP16+FP32 的切片膨胀并将工作内存从 8 GB 压至 1 GB，代价是块间累加引入少量 FP64 舍入误差与额外写回带宽（且对 FP8 无减片收益，因 FP8 在 $k \le 65536$ 切片数恒为 11）。

#### (5) 硬件/内核/系统实现
- **代码基**：扩展开源 `OzBLAS`，FP8 调用 `cublasLtMatmul`，FP16 调用 `cublasGemmEx`，`FP64emu` 以内联 CUDA `__device__` 整数函数实现（Listing 1, p.5）。
- **测试平台（Table 2, p.4）**：**NVIDIA GeForce RTX 5060 Ti**（RTX Blackwell 第 5 代 TC，16 GB GDDR7 448 GB/s，CUDA 12.9）：FP4TC 189.48 TF、FP8TC 94.74 TF、FP16TC 47.37 TF、FP32 23.69 TF、FP64 仅 **0.3701 TF**（FP8:FP64 达 256:1）。

#### (6) 实验规模、模型、基准与精确量化结果
- **测试负载**：方阵 $m=n=k \in [128, 16384]$，元素为 $(1, 10)$ 伪均匀随机数（窄指数分布，使 GEMM 占比处于理想下界，p.5），取 3 次最优值（不含预分配 8 GB / 1 GB 工作内存时间）。
- **吞吐结果（§5.4, Fig. 2, p.6）**：
  - `DGEMM-FP8TC` 在 $m \ge 8192$ 反超 `DGEMM-FP16TC`，在 $m=16384$ 时快约 **1.26×**（~0.60–0.65 TFlops/s vs FP16TC ~0.48–0.50 TFlops/s，均显著超越原生 cuBLAS DGEMM ~0.35–0.37 TFlops/s，约 **1.6×–1.8×**）；
  - **`FP64emu` 纯整数模拟几乎零性能惩罚**：在 $m=8192, 16384$ 时 `DGEMM-FP8TC-FP64emu` 与 `DGEMM-FP16TC-FP64emu` 曲线紧贴硬件 FP64 版本（Fig. 2 & Fig. 4, p.6, 8），因为大矩阵下切片与累加仅占极小比例且本身为显存带宽受限。
- **精度验证（Fig. 3, p.7）**：对照 128-bit MPFR 舍入至 FP64，所有变体最大相对误差均等于或优于 cuBLAS DGEMM（$\sim 10^{-16}$ 量级），且 `FP64emu` 与硬件 FP64 **逐比特完全一致**；内积维分块 $k_{bk}=1024$ 误差略升但仍与 cuBLAS 同量级。
- **内积维分块权衡（Fig. 5, p.8）**：$m=16384$ 下（无论 8 GB 还是 1 GB 工作内存），`DGEMM-FP16TC-FP64emu` 在 $k_{bk}=4096$（64 次 GEMM）达到最优总耗时（比 $k_{bk}=16384$ 的 81 次更快，而 $k_{bk}=1024$ 因累加成本暴增反而变慢）。

#### (7) 对方方案的已知局限与盲区
1. **未做上三角截断，跑满 $s^2=121$ 次 GEMM**：作者使用全 $s^2$ 组合（连高阶尾项都算），若改用三角截断 $s(s+1)/2=66$ 次可近乎翻倍，但本文未实现。
2. **窄测试分布与静态基准**：仅测试 $(1, 10)$ 均匀随机方阵，未测宽指数分布、病态抵消、稀疏/衰减矩阵或真实科学应用。
3. **`FP64emu` 缺少 IEEE 异常完备性**：明确略去溢出、下溢、非规格化数及 NaN/Inf 处理（p.5）。
4. **小矩阵性能差与无自动分块调参**：$m \le 2048$ 显著慢于原生 cuBLAS DGEMM（甚至低至 $<0.1$ TF，Fig. 2）；`k_bk` 依赖手动指定，且 FP8 强制 16 对齐。

#### (8) 与我方 `SC27 SuperFP64` (`C.4`) 的硬核逐维对照
- **`2508.00441` 领先/打脸我方之处**：
  1. **真·GPU 端零 FP64 指令闭环**：Mukunoki 用纯 32/64-bit 整数在 GPU 设备端实现了逐比特等价 IEEE FP64 的切片和累加，在 $m=16384$ 下做到几乎零额外耗时；反观我方 SC27 论文在 H20 上仍大量使用硬件 FP64 做 DD 重建（`fma()`, `__dadd_rn`），而在国产无可靠 FP64 芯片（昆仑芯 P800）上退化为 **CPU 宿主机编码 + XPU FP32 乘 + CPU FP64 `TwoSum`**，端到端耗时暴增至 **9.26 s（比原生 42.5 ms 慢 218×）**！
  2. **敏锐捕捉硬件工业大趋势**：揭示 GB300 削减 INT8 转向 FP8/FP4 的产业现实，提醒我们不可盲目假设未来商用 GPU 永远保留高速 INT8 TC。
- **我方 `SC27` 领先之处**：(1) **上三角截断 + Tile 级空间自适应（$S=0$ 剪枝 + 可变深度）+ 严格可执行误差证书**（对方跑全 $s^2=121$ 稠密 GEMM 且无误差证书、仅测 $(1,10)$ 均匀矩阵）；(2) **溢出/下溢/极端动态范围完整防护**（Prop. 1 带类型回退契约 + `SCALED_DD` + $2^e$ 精确行均衡，而对方直接跳过溢出/下溢/非规格化数）；(3) **包含迭代精化（IR）与 10,000 步位精确 N-body 混沌轨迹验证**。

#### (9) 判定修订建议与方向 A 启示
- **判定修订**：必须在 `CLAIMS_VS_PRIOR_ART.md` 的 `C.4` 条目中**删除或大幅降格“无 FP64 芯片实测”作为领先增量的表述**！因为 `2508.00441` 已实现设备端零 FP64 指令且几乎无损性能的 GPU DGEMM，而我方 P800 实测依赖 CPU 辅助且有 218× E2E 惩罚。`C.4` 的判定修订为 **`P / V`**，增量精确收缩为：“空间衰减算子的可执行 Tile 级定向舍入 DD 认证自适应位平面调度（及在无可靠 FP64 芯片上通过 FP32 精确块乘实现正确性恢复）”。
- **方向 A 启示**：
  1. **狗食自查（Dogfooding）立刻可执行**：我方 H20 融合 WMMA 核与 P800 路径均未真正摆脱硬件/CPU FP64；借鉴 `2508.00441` Listing 1 的整数模拟思路，在我方纯整数/无 FP64 芯片设计中，应直接用 **片上整数超累加器（Kulisch/Q60+）或纯整数 FP64/DD 模拟电路** 完成尺度恢复与累加，彻底封堵“计算用整数、累加偷偷回退 FP64”的架构自洽裂缝；
  2. **生态风险预警**：商用 GPU（如 GB300）正在砍 INT8 拥抱 FP8/FP4，这反而从反面强化了方向 A 自研**原生可组合整数芯片（INT4/INT8 统一底座 + 硬件 CRT/位平面支持）**的差异化战略价值——前提是芯片必须原生兼顾 AI 推理（位平面 INT4）与科学计算（CRT INT8），避免重蹈单纯堆 151 次 INT4 Ozaki-I 的覆辙。

---

## 第三部分：横向全景对比总表（我方方案 + 本单元 6 篇论文 × 核心维度）

| 方案 / 论文 | 归属主张 & 定位 | 核心数学/系统机制 | 数据格式与存储组织 | 硬件/软件实现与验证层级 | 关键量化结果（原文实测/仿真） | 已知局限 / 盲区 | 对我方判定的直接影响 |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **我方 `BitPlane-DMA`** (`11_ISCA2027`) | **C.2**（HBM3E 控制器 + 脉动调度） | 无洞 Radix-16 位平面 + Thm1/Prop2 误差预算 + 4 KiB 块池压紧 + 双射逆 XOR + 3W 信用 RCU + 3-桶波调度 | 4/8/12-bit 平衡 P0/无符号 P1,P2 + `E5M3` 尺度 + 17.5 KiB 片上 6T SRAM 目录 | Verilog-2001, Yosys+ABC ASAP7 7nm (**584.7 MHz**, 0.252 mm²/32-tile) + Sky130; 48-credit HBM3E 仿真; Qwen-0.5B/GPT-2 | HBM3E 79.3–85.7% 峰值带宽; **1.34–4.00×** vs BF16; 碎片 **19.6% vs 87.5%**; RCU 回收 **0.56/2.82 μs** (0 B 拷贝); 增量能耗 0.60–0.70% HBM | 预布线综合主频偏低(585 MHz); 无真机/FPGA 原型; 仅 0.5B/GPT-2 实测; 静态预压紧流上与软件 `SW-PermBG` 打平、落后 16-entry FR-FCFS 3–12% | **维持 `P`**（核心位平面取数已被 TRACE 覆盖，但 4 KiB 动态压紧 + RCU + 波调度构成窄增量） |
| **TRACE** (`2509.03377`) | **C.2 直接强先驱**（CXL Type-3 近存压缩+弹性取数） | 1-bit 粒度位平面转置 $P=X^T$ + KV 跨 token 通道主序/指数差分 + 地址别名弹性掩码 + 保护位舍入 | 原生 BF16/FP8/INT4; 4 KB 块 LZ4/ZSTD 压缩; DRAM Plane Index (1.56%) + 片上索引缓存 | SystemVerilog ASAP7 7nm (**2 GHz**, **7.14 mm²**, 22.4 W, 89 cyc/44.5 ns); DRAMSim3 DDR5-4800 + Python 吞吐模型 | BF16 权重无损 **−25.2%**, KV **−46.9%** (峰值 2.69×); 120B-MXFP4 128k **4.24×**; DRAM 能耗最高 **−40.3%**, 延迟 **−30.0%** | 端到端为 Python 一阶带宽模型; 压缩与弹性取数割裂测试; INT4 无损增益仅 0.9–2.1%; 不能回收物理容量; 面积功耗大(7.14 mm²/22.4 W) | 解除 C.2 “需精读 TRACE”悬念，坐实 **`P`**，精准划清“CXL 压缩 vs HBM 压紧/RCU/波调度”边界 |
| **Page Parcels** (`2612.21497`) | **C.2 互补近邻**（无损变长块虚拟内存组织） | 虚拟页拆多行变长块 + 定宽 Top-k 指数重编码 + 离群流 + 跨物理帧紧密打包 (PPT+CVT+RDT) | 严格无损 BF16 (Top-7, 11.24b) / FP8 (Top-3, 7.2b); CVT 0.195% + 64B 打包 0.82% = 1.02%; RDT ≤1 KB | **0 RTL 综合**; 4 模型 checkpoint/KV 精确核算 + Ramulator 2.0 2 层回放 + A100 Roofline 投影 | BF16 净占用 **70.9–71.2%**, 混合 **84.4–88.2%**; 流量降 **24.7–28.7%**; A100 Roofline 投影 **1.26–1.40×** (vs DFloat11 慢 1.3–3.6×) | 无 RTL/面积/功耗/延迟实测; 仅限只读/写一次流，不支持原地修改或细粒度回收; 无损压缩带宽天花板低 | 互补参考，不改变 C.2 判定；其 0.195% CVT 与分层证据纪律值得借鉴 |
| **MVDRAM** (`2503.23817`) | **C.2 正交先驱**（商用 DDR4 模拟 PUD 存内 GeMV） | 违背时序 `RowCopy`/`MAJX` + 在线向量编码（激活比特驱动命令+0跳过）+ 水平布局交换求和序免转置 | 1–8 bit 整数激活 × 2–8 bit 整数权重（主攻 W2–W4）; 双轨存原码+反码（容量翻倍） | **真机硬件原型**：4× SK Hynix DDR4-2400 + Xilinx Alveo U200 FPGA (DRAM Bender) + `llama.cpp` | 32K×4K W2A1 GeMV **7.29× CPU / 8.55× GPU**，能效 **30.5× / 8.87×**; Llama2-13B 2-bit **2.18×**、4-bit **1.31×** vs CPU | 挑特定 DDR4 颗粒且 4–17% 列不可靠; 仅适合极低比特 batch=1 GeMV; 双轨容量翻倍; MVDRAM 能耗用 CACTI 估算非实测 | **建议从 C.2 主先驱表移出改为正交标注**（属模拟存内计算而非存储控制器） |
| **我方 `SuperFP64`** (`03_SC27`) | **C.4**（Tile 级动态位平面超 FP64 + 认证调度） | 平衡 base-16/128 位平面 + 联合 $S=0$ 剪枝与可变三角深度 + 定向舍入整行 DD 认证 + $2^e$ 行均衡 + 带类型回退 | 打包 INT4 ($S \le 19$) / 7-bit INT8 ($S \le 11$); 每 Tile 向上舍入尺度; 输出 DD 对 $(Y_{\mathrm{hi}}, Y_{\mathrm{lo}})$ | H20 (`sm_90`) 单启动融合 WMMA CUDA 核（硬件 FP64 DD 累加）+ 昆仑芯 P800（CPU 辅助 + XPU FP32） | 强衰减 ($\xi=0.25$/RBF/$10^6\times$ 异方差) 0/4096 违规，比 `PrnOz10` 快 **1.32–1.56×**、比 `Dot2` **2.86–3.40×**、2-RHS 比稠密 FP64 **1.23–1.33×**; P800 精度恢复 $6\times 10^8\times$ | 稠密 H20 上 INT4 仅 0.79–0.99× FP64; **缺失 Ozaki-II (`GEMMul8`) 与 EmuGEMM 实测对标**; P800 为 CPU 辅助且 E2E 慢 **218×**; 弱衰减不胜 FP64 | **修订为 `P / V`**：撤回“无 FP64 芯片实测”领先口径，聚焦强衰减 Tile 认证调度并急补 Ozaki-II 对比 |
| **INT8 DGEMM (`ozIMMU`)** (`2306.11975`) | **C.4 奠基直接先驱**（INT8 TC Ozaki-I） | 块浮点共享指数 + 整数位切分 `SplitInt` + $s(s+1)/2$ 三角 INT8 GEMM + FP64 累加 + `INT8-AUTO` | 有符号 INT8 ($\mathrm{BPS}=7$, $k<2^{18}$ 满载) + 共享 $2^e$ 指数; 较 FP16 省 50–75% 内存 | 开源 `ozIMMU` (`cublasGemmEx` + `LD_PRELOAD`); A100/TITAN RTX/RTX A6000/RTX 6000 Ada | 理论证明 **INT4 比 INT8 多 ~6× GEMM**; 消费 GPU 提速 **~6×** (RTX 6000 Ada ~6 TF); 27-qubit 量子电路模拟 **4.33×** vs cuBLAS ZGEMM | 宽指数分布退化; `INT8-AUTO` 无严格误差界; 仍需大内存存全部切片(2.7–7.9 GB); 依赖硬件 FP64 累加(占 90% 显存带宽) | 确认 C.4 稠密整数 Ozaki-I 与 INT4/INT8 权衡均已被完全覆盖 (**`P`**) |
| **Ozaki Scheme II (`GEMMul8`)** (`2504.08009`) | **C.4 稠密性能碾压先驱**（CRT 模算术） | 中国剩余定理 (CRT) $s$ 个互素模数 $m_i \le 256$ + 仅 **$O(s)$ 次 GEMM** + `fast`(CS)/`accu`(INT8) 上界估计 | 对称余数 INT8 ($[-128,127]$); 算完即弃 **$O(1)$ 工作内存**; GPU pseudo-DD / CPU 6-word CRT 重建 | 开源 `GEMMul8` (CUDA 12.8 `cublasGemmEx`); GH200、RTX 4090、CPU AVX2/AVX512 MEX | **GH200 达 56.6–80.2 TF**（反超原生 60.9 TF FP64 TC！）; **RTX 4090 达 7.41–9.81 TF (15.8×)**; CPU 四倍精度 **2.12–2.29×** vs Ozaki-I | 小矩阵 ($N \le 4096$) 启动/转换开销大; **非渐进不可前缀截断**（少 1 模即崩溃）; 极大精度下 8-bit 互素模耗尽; 不含 NaN/Inf | **对 C.4 稠密指标形成绝对压制**；方向 A 原生整数芯片稠密 HPC 应直接采纳 CRT 模引擎 |
| **FP8 Ozaki + No-FP64** (`2508.00441`) | **C.4 零 FP64 指令直接先驱**（FP8 TC + 整数模拟 FP64） | 混合精度 Ozaki-I (FP8 `E4M3` + FP32 累加) + **32/64-bit 纯整数模拟 FP64** (`FP64emu`) + 内积维分块 $k_{bk}$ | FP8 `E4M3` 切片 ($s^2=121$ GEMMs, $k \le 65536$); 整数 4 路乘法逐比特等价 IEEE RN-even | 扩展 `OzBLAS` (`cublasLtMatmul` + CUDA 内联整数模拟); RTX 5060 Ti Blackwell (FP8 94.7 TF / FP64 0.37 TF) | $m=16384$ 时 FP8TC 比 FP16TC 快 **1.26×**（超原生 DGEMM ~1.6–1.8×）; **`FP64emu` 纯整数 0-FP64 几乎零性能损失**且逐比特一致 MPFR/HW | 未做三角截断（跑满 121 次 GEMM）; 仅测 $(1,10)$ 窄均匀分布; `FP64emu` 省略溢出/下溢/非规格化数; FP8 需 16 对齐 | **直接覆盖“无硬件 FP64 跑 DGEMM”**，迫使我方修正 C.4 增量表述并启动内核零 FP64 狗食闭环 |

---

## 第四部分：面向 `CLAIMS_VS_PRIOR_ART.md` 与方向 A 的可执行行动清单

1. **修订 `CLAIMS_VS_PRIOR_ART.md`**：
   - **`C.2`**：保持 `P`，备注改为：“位平面选择性取数与片上索引已由 TRACE [2509.03377]（CXL, 7nm 2GHz）覆盖，Page Parcels [2612.21497] 覆盖无损变长块组织；MVDRAM [2503.23817] 属模拟 PUD 存内计算正交范式。我方真实窄增量：面向 HBM3E 可组合 INT4 阵列的无 Codec 12-bit 4 KiB 动态残差压紧、双射逆 XOR 跨切片交织、亚 3 μs 硬件 RCU 回收与 3-桶波调度。”
   - **`C.4`**：改为 **`P / V`**，备注改为：“整数 Ozaki-I 与 INT4 劣于 INT8 已被 [2306.11975] 覆盖；稠密吞吐已被 CRT Ozaki-II [2504.08009]（GH200 80.2 TF）大幅领先；设备端真·零 FP64 指令 DGEMM 已被 [2508.00441] 实现（我方 P800 为 CPU 辅助 218× E2E 开销，H20 核仍用硬件 FP64 DD）。我方真实窄增量仅限强空间衰减算子的可执行 Tile 级定向舍入 DD 认证自适应调度；SC27 稿件**亟需补测 Pruned Ozaki-II (`GEMMul8`) 与 EmuGEMM 基线**。”
2. **方向 A（下一代原生整数芯片）架构定型建议**：
   - **双模统一计算阵**：同一个物理 INT4 脉动/矩阵阵列必须硬件原生支持两种执行语义——AI/空间衰减跑 **BitPlane Radix-16 渐进位平面模式**，稠密 FP64 科学计算跑 **可组合 INT8 × INT8 → INT32 的 CRT Ozaki-II 模式**（辅以轻量化常数模 `mod m_i` 单元与纯整数 CRT 累加器），同时用 `2508.00441` 风格的纯整数 FP64/DD 标量模拟完全砍掉片上 FP64 FPU；
   - **存储控制器升级**：在 `BitPlane-DMA` 补 1 级流水线将 ASAP7 7 nm 频率从 585 MHz 推向 1.5–2.0 GHz，并将 Page Parcels 的 1 bit/64 B 行 CVT 与 TRACE 的跨 token 尺度差分压缩吸收为 CXL 分层扩展模块。
