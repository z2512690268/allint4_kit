# 深度精读审计报告：`U03_0.3_Hadamard_Rotations`

- **任务单元**：`U03_0.3_Hadamard_Rotations`
- **对应主张编号**：`0.3`（`H128` 哈达玛旋转压离群值）
- **核心对比主题**：我方 `H_128` 块级 Walsh-Hadamard 旋转 + `E8M0` / 无洞 Radix-16 位平面 vs `FlatQuant`（`2410.09426`）、`SignRot`（`2611.16502`）、`OptRot`（`2512.24124`）、`Block Rotation / BRQ`（`2511.04214`）、`TORQ`（`2605.19561`）
- **审计原则**：零幻觉、零吹捧、实事求是。下文所有定理编号、公式、表格数字、页码均直接来自本轮逐页精读的 PDF 原文及仓库本地源码/归档核验。

---

## 0. 我方对应基线实现与证据核验（Dogfooding 自审前置）

在逐篇对照 5 篇先驱文献前，先对我方仓库内与主张 `0.3` 直接相关的文档、代码与实测归档做一手事实核验（核对文件：`README.md`、`docs/articles/01_columnar_int4_bitplanes.md`、`docs/articles/21_why_int4_beats_fp4_int3_int6_and_fft.md`、`docs/prior_art/CLAIMS_VS_PRIOR_ART.md`、`allint4/core/zero_magic_slicing.py`、`hardware/kernels/cuda_fused_fwht128_quant.cu`、`data/archive/04_architecture_rtl_and_simplex/exp005h_hadamard_wawa_theorem1b_h20.json`）：

1. **核心数学与设计**：每组 $G=128$ 沿归约维施加确定性 Sylvester Walsh-Hadamard 块旋转 $H_{128} \in O(128)$（纯 $\pm 1$ 7 级蝶形加减，自逆，常数 $1/\sqrt{128}$ 可并入尺度），与块共享指数 `E8M0`（或 `E5M3-Ceil`）及无洞 Radix-16 列式 4-bit 位平面结合；在文章 21 提出**波峰因子比特税定律（`Theorem 1B`）**：高码率连续近似下 $B_{\mathrm{eff}}(Q) \approx B_{\mathrm{iso}} + \log_2(\rho_{\mathrm{rms}}(QZ)/\rho_{\mathrm{iso}}(G))$，阐明未旋转激活在默认坐标轴上存在 `+1.94–1.99 bit` 离群波峰税。
2. **公开可复现实测证据（`exp005h_hadamard_wawa_theorem1b_h20.json`，NVIDIA H20，16,352 eval tokens）**：
   - `Llama-3.1-8B-Instruct`（BF16 PPL `3.48045`）：未旋转最坏层 p95 波峰因子 `10.9273`（税 `+1.9446 bit`）→ $H_{128}$ 降至 `3.5362`（`+0.3169 bit`）、$H_{\mathrm{full}}$ 降至 `3.5006`（`+0.3023 bit`）；单切片未校准 RTN `W4A4` INT4 相对 PPL 变化由 `+15.352%` 降至 `+7.734%`（$H_{128}$）/ `+7.499%`（$H_{\mathrm{full}}$），但仍明显劣于旋转后 `FP4_E2M1`（`+6.177%` / `+5.600%`）且达 `+1.0%` PPL 红线需将 `72.3%` MAC 升级为多切片（`109.16 fJ`，未能击败 `INT6_static 46.60 fJ`）。
   - `Qwen3-8B`：未旋转最坏层 p95 波峰因子 `11.2694`（税 `+1.9891 bit`）→ $H_{128}$ 降至 `3.4664`（`+0.2882 bit`）、$H_{\mathrm{full}}$ 降至 `3.4867`（`+0.2966 bit`）；单切片 RTN `W4A4` INT4 相对 PPL 变化由 `+10.20%` 降至 **`+5.061%`**（$H_{128}$）/ `+5.405%`（$H_{\mathrm{full}}$），反超旋转后 `FP4_E2M1`（`+6.61%` / `+11.70%`）；按 `+1.0%` 点估计红线，$H_{\mathrm{full}}$ 需 `10.205%` MAC 升级（`45.02 fJ < 46.60 fJ`），但按 95% CI 上界 $\le +1.0\%$ 需升级 `49.40%` MAC（`85.51 fJ`）。
   - **归档溯源诚实标注**：`CLAIMS_VS_PRIOR_ART.md` 第 0.3 行引用的“125B 48 层极差压缩 125.5×”系早期内部日志，文章 21 已承认**未收入公开 JSON 归档**；公开可复现证据以 `exp005h`（两款 8B 模型）为准。
3. **代码与硬件实现的 Dogfooding 缺口（逐行核查发现）**：
   - `allint4/core/zero_magic_slicing.py:63-70` 的 `fwht_block_rotate` 直接构造稠密 $128\times 128$ FP32/FP64 矩阵做 `torch.matmul`，并未实现蝶形算法。
   - `hardware/kernels/cuda_fused_fwht128_quant.cu` 实现了单遍 SMEM 7 级 `H_128` 蝶形 + 量化 + 64B 合并 `uint8` 打包，但**内部全程在 FP32 (`__shared__ float smem[128]`) 上执行**，输入为 `__nv_bfloat16`，输出为 `E5M3-Ceil` FP32 scale（而非纯整数 `E8M0 int8`），且为对称 `[-7,7]` 截断、**不含随机符号翻转也不含离群符号对齐**。
   - `hardware/rtl_int4_datapath/` 中**尚无独立的 `FWHT128` Verilog RTL 模块**，文章 21 中 `0.02–0.04 fJ/MAC` 的 FWHT 摊薄能耗为解析估算而非综合门级网表值。

---

## 1. 论文精读 1：`FlatQuant`（`arXiv:2410.09426v4`，ICML 2025，共 27 页，已全本精读 p1–27）

- **文献信息**：Yuxuan Sun\*, Ruikang Liu\*, Haoli Bai† et al. (Huawei Noah's Ark Lab, Tsinghua SIGS, CUHK), *"FLATQUANT: Flatness Matters for LLM Quantization"*, ICML 2025 (PMLR 267), `arXiv:2410.09426v4` (10 Aug 2025). 开源代码：`https://github.com/ruikangliu/FlatQuant`。

### (1) 核心问题与适用前提
- **核心问题**：观察到现有等值变换（SmoothQuant 的逐通道缩放、QuaRot 的随机 Hadamard 旋转、SpinQuant 的全局共享正交旋转）在 W4A4 量化后仍残留陡峭的通道幅度包络、离群通道和首 token（pivot token）量化误差尖峰（Fig 1, Fig 2, App D.1–D.2）。尤其 QuaRot/SpinQuant 将全局正交矩阵 $Q$ 融合进 RMSNorm 以跨残差连接消除在线开销，导致所有层被迫共用同一变换 $Q$，无法适配各层各异的权重/激活分布。
- **适用前提**：面向 Transformer LLM 的后训练量化（PTQ，主打 W4A4KV4，并扩展至 W4A16/W3A16/KV-only/W3A3KV3）；允许离线准备 128 条（2048 token）校准集做逐块梯度优化（单卡 0.9–6.15 小时）；推理时保留 LayerNorm、在线预量化变换、RoPE 与 Attention score 为 FP16，仅线性层主乘加与 KV Cache 走 INT4。

### (2) 数学原理、精确公式/定理与证明深度
- **核心优化问题（p4 Eq 2）**：对每一线性层 $Y = XW^\top$ 寻找可逆仿射变换矩阵 $P \in \mathbb{R}^{n\times n}$：
  $$P^* = \arg\min_P \|Y - Q(XP)\,Q(P^{-1}W^\top)\|_F^2$$
- **Kronecker 积分解（p4 Eq 3）**：为避免稠密 $n\times n$ 仿射变换使计算与显存翻倍，分解为 $P = P_1 \otimes P_2$（$P_1\in\mathbb{R}^{n_1\times n_1}, P_2\in\mathbb{R}^{n_2\times n_2}, n=n_1 n_2$）。利用向量化恒等式 $\mathrm{vec}(V)(P_1\otimes P_2) = \mathrm{vec}(P_1^\top V P_2)$，将矩阵乘化为两次极小张量模态乘：
  $$Q(XP)Q(P^{-1}W^\top) = Q(P_1^\top \times_1 \tilde{X} \times_2 P_2)\cdot Q\big(P_1^{-1}\times_1 \tilde{W}\times_2 (P_2^{-1})^\top\big)^\top$$
  选维规则：$n_1^*, n_2^* = \arg\min(n_1+n_2)$ s.t. $n_1 n_2 = n, n_1 \le n_2$（如 $n=8192 \to (64,128)$），理论显存最高省 $n/2$ 倍，计算最高省 $\sqrt{n}/2$ 倍。
- **逐块重建目标与可微裁剪（p5 Eq 4）**：$\min_\Theta \|F_l(X) - \hat{F}_l(X;\Theta)\|_F^2$，参数 $\Theta=\{P, c, \alpha_a, \alpha_w\}$，含逐通道缩放 $\mathrm{diag}(c)$（离线并入前驱 LN 或线性层，如 $P_d$ 缩放并入 $W_u$）和经 Sigmoid 约束的可学习裁剪阈值 $\alpha_w,\alpha_a \in (0,1)$。
- **数值稳定求逆（App B.1, p13–14）**：直接用 PyTorch FP16 求逆会导致 $PP^{-1}$ 非对角误差达 $10^{-3}$；改用 SVD 参数化 $P = U\Sigma V^\top$（$U,V$ 用 PyTorch Cayley 正交参数化）得 $P^{-1} = V\Sigma^{-1} U^\top$，FP16 AMP 下误差压至 $10^{-6}$。
- **平坦度量化指标（p9）**：对通道 Frobenius 范数向量 $d$ 定义理想平坦向量 $d'$，以欧氏距离 $\|d-d'\|_2$ 衡量平坦度（Fig 7 展示 MSE 与平坦度同步单调下降）。
- **证明深度评价**：**偏重经验直觉与工程优化，无形式化误差上界定理或收敛性证明**；其核心理论洞察在于“放宽正交约束为每层可逆仿射 + Kronecker 分解”，而非严格信息论界。

### (3) 数值格式、编码、尺度与比特开销
- **权重**：per-channel 对称 INT4（RTN 或 GPTQ，不需 group-wise 即可达 SOTA）。
- **激活**：per-token 对称 INT4（配合变换后可学习裁剪阈值 $\alpha_a$）。
- **KV Cache**：group-wise 非对称 INT4，group size = 128（即 `head_dim`）。
- **额外参数/比特开销（App B.2, p15）**：每个 Transformer 块 5 个在线变换矩阵 $\{P_a, P_o, P_h, P_{ug}, P_d\}$ 共 $4h_d + 2h_i + a^2 + (h_d/a)^2$ 个 FP16 参数；LLaMA-2-7B 全模型仅增 **3.41 MB**（每参数开销可忽略不计，Table 20 验证 1 层推理峰值显存与裸 INT4 完全一致，较 FP16 省 `3.35×–3.58×`）。

### (4) 核心算法、在线/离线开销与复杂度
- **离线校准（p5, App B.1 Table 4–5）**：128 条 WikiText-2（2048 token），bs=4，15 epochs，AdamW（lr=5e-3 cosine，clipping lr=5e-2）；SVD+AMP 较 FP32 省 >2× 时间和 1.28× 显存。单 GPU 校准时间（Table 5）：W+A 模式下 LLaMA-2-7B `1.15h`、LLaMA-3-8B `0.90h`（27.6 GB 显存）、LLaMA-2-70B `6.15h`、LLaMA-3-70B `5.94h`；且无需叠加 GPTQ（FlatQuant-RTN 已基本持平甚至略优于 FlatQuant-GPTQ）。
- **在线复杂度（App B.2, p14）**：每层 5 次在线仿射变换总 FLOPs 为 $8bs h_d\sqrt{h_d} + 2bs h_d a + 4bs h_d^2/a + 4bs h_i\sqrt{h_i}$，在 LLaMA-2-7B（$s=2048$）上仅占 FP16 总 FLOPs 的 **`2.61%`**。每个块 5 次在线变换，但 $P_v$ 离线融合进 $W_v$ 与 $P_o$ 抵消。

### (5) 硬件/内核/系统实现
- **融合 OpenAI Triton 内核（§3.3 p5, App B.3 p15–16 Fig 8 Eqs 5–7）**：将 $Q(P_1^\top \times_1 \tilde{X} \times_2 P_2)$ 融合为单核，在线程块 SRAM 内一次性加载 $P_1, P_2, \tilde{X}$ 完成双向矩阵乘与在线量化并直接写回 INT4 到 HBM；针对超大维度（如 RTX 3090 上 $n > 28762$ 导致 SRAM 溢出）给出 Corner Case 1/2 两种分块方案（Eqs 6–7）。
- **推理后端**：CUTLASS INT4 GEMM + FlashInfer 4-bit KV Cache。
- **真实吞吐与延迟（NVIDIA RTX 3090，Table 6, Fig 4–6, Fig 9–10, Table 21–22）**：
  - 融合核较未融合提速 `1.57×–3.41×`（prefill）/ `1.17×–4.20×`（decode，Table 6）。
  - LLaMA-2-7B 端到端（prefill 2048 + decode 256，Fig 9–10）：
    - Prefill：BS=1 `2.11×`、BS=16 `2.27×`、BS=64 **`2.30×`**（裸 INT4 `2.37×`，QuaRot `2.11×`——FlatQuant 5 次在线变换仅损 `0.07×`，比 QuaRot 3 次 Hadamard 的 `0.26×` 更轻！）。
    - Decode：BS=64 **`1.76×`**（裸 INT4 `1.83×`，QuaRot `1.75×`）；**但 BS < 16 时慢于 FP16**（BS=1 `0.71×`、BS=4 `0.73×`、BS=8 `0.83×`），仅 BS≥16（`1.05×`）反超 FP16。
  - LLaMA-3-8B（Table 21–22）：Prefill BS=1 在 2K–16K 长度提速 `2.12×–1.80×`；Decode BS=64 在 256–2048 KV 长度提速 `1.24×–1.76×`。

### (6) 实验规模、模型、基准与精确量化结果
- **模型规模**：LLaMA-2 (7B/13B/70B)、LLaMA-3 (8B/70B)、LLaMA-3.1-8B-Instruct、Qwen-2.5-Instruct (7B/32B)、**DeepSeek-V3-Base (671B MoE)**、**DeepSeek-R1 (671B MoE)**。
- **W4A4KV4 核心结果（Table 1–2, p6–7；6 项 0-shot QA 均值：ARC-C/E, HellaSwag, LAMBADA, PIQA, WinoGrande）**：
  - `LLaMA-2-7B`：FP16 WT2 `5.47` / Avg `69.79`；QuaRot GPTQ `6.10` / `65.01`；SpinQuant GPTQ `5.96` / `66.23`；**FlatQuant RTN `5.79` / `67.96`**（GPTQ `5.78` / `67.47`）。
  - `LLaMA-2-70B`：FP16 `3.32` / `77.05`；SpinQuant GPTQ `3.70` / `76.06`；**FlatQuant RTN `3.55` (+0.23) / `76.62`**。
  - `LLaMA-3-8B`：FP16 `6.14` / `73.23`；QuaRot GPTQ `8.16` / `65.79`；SpinQuant GPTQ `7.39` / `68.70`；**FlatQuant RTN `6.98` / `71.23` (-2.00%)**（GPTQ `6.90` / `71.33`）。
  - `LLaMA-3-70B`：FP16 `2.86` / `79.95`；QuaRot RTN `55.44` / `35.36`、GPTQ `6.60` / `70.45`；SpinQuant GPTQ `6.21` / `71.66`；**FlatQuant RTN `3.78` / `79.01`（仅掉 `-0.94%`，碾压 SpinQuant GPTQ `+7.35 pp`！）**。
- **扩展架构与任务（App C.1–C.3）**：
  - `Qwen-2.5-32B-Instruct`（Table 8）：FP16 `75.10` → FlatQuant RTN **`74.89`**（仅掉 `-0.21%`，QuaRot GPTQ `72.25`）。
  - `DeepSeek-V3-Base 671B`（Table 9）：FP8 C-Eval `90.10` / MMLU `87.10` → FlatQuant-W4A4 **`89.59` / `86.32`**；`DeepSeek-R1 671B` FP8 AIME2024 `79.8` → FlatQuant-W4A4 **`73.3`**（`-6.5 pp`）。
  - `LLaMA-3.1-8B-Instruct MT-Bench`（Table 10）：FP16 `7.60`、QuaRot `5.99`、FlatQuant `6.94`（Math `7.20 > 7.00`）。
  - 极端 `W3A3KV3`（Table 14，LLaMA-3-8B）：QuaRot 崩至 PPL `686.54` / Acc `30.33`，FlatQuant 维持 `10.82` / `58.45`。
  - 一次训练多处迁移（Table 15）：W4A4KV4 学到的变换直接用于 W4-only（`72.92`）、A4-only（`72.20`）、KV4-only（`73.43`）均接近无损。

### (7) 对方方案的已知局限与盲区
1. **高昂的离线校准成本与可微依赖**：每模型需 0.9–6.15 小时反向传播优化，且 App B.1 坦承 AMP 在某些模型/极低比特下会出现数值不稳定需退回 FP32（耗时翻倍）；TORQ Table 1 还报告 FlatQuant 在 32B/70B 上更易 OOM。
2. **不可跨层融合且强制依赖 FP16 在线仿射乘法器**：非正交仿射矩阵无法像 QuaRot 融进 RMSNorm/残差流，每层必须在线跑 5 次 FP16 Kronecker 乘法——**彻底破坏纯整数零浮点数据通路**，且在**小批量解码（BS < 16）下比 FP16 更慢**（BS=1 仅 `0.71×`）。
3. **无确定性结合律与动态多精度组合能力**：底层仍依赖 FP16 变换与 FP32/INT32 非结合归约，不支持单份权重零拷贝增删精度切片；Table 19 混合精度（Top5 + `down_proj` 升 8-bit）仍需两套独立格式。
4. **长程推理掉点仍显著**：在 `DeepSeek-R1` AIME2024 上 W4A4 掉点达 `-6.5 pp`（`79.8 → 73.3`），印证单切片 4-bit 在复杂长链推理下的硬天花板。
5. **作者自承局限（App E, p24）**：未探索校准集最优选择；仅面向 INT4，未验证 MXFP4 等浮点格式。

### (8) 与我方对应方案的硬核逐维对照
- **对方显著碾压/领先我们的地方**：
  1. **单切片 W4A4 精度全面碾压**：我方静态 `H_128` + 未校准 RTN 在 `Llama-3.1-8B` 上 W4A4 PPL 暴涨 `+7.734%`，需将 `72.3%` MAC 升至双切片才压回 `+1.0%`；而 FlatQuant 仅靠单切片 per-channel/per-token W4A4 RTN（无 group-wise、无多切片）即在 `LLaMA-3.1-8B-Instruct` 上将 WT2 PPL 控在 `7.97`（vs FP16 `7.22`）、QA 仅掉 `1.66 pp`，在 `LLaMA-3-70B` 上仅掉 `0.94 pp`，且跑通 `671B` MoE。
  2. **Triton 融合在线变换 + CUTLASS 端到端真机加速**：在 RTX 3090 上给出 BS=1..64、2K–16K 完整 prefill/decode 实测并优于 QuaRot 的 FWHT；我方 `cuda_fused_fwht128_quant.cu` 尚未做端到端对比 FlatQuant Triton 核的同硬件基准。
- **我方领先或具有真实窄增量的地方**：
  1. **零乘法纯 $\pm 1$ 硬件原语与零浮点芯片兼容**：`H_128` 仅需加减法（可完全整数化、无需 FP16 乘法器/SVD 逆矩阵），而 FlatQuant 必须在线执行 FP16 仿射矩阵乘。
  2. **零校准训练开销**：`H_128` 无需小时级梯度校准与校准集，且支持动态训练前向（FlatQuant 只能静态 PTQ）。
  3. **多切片渐进精化与精确结合律协同**：当单切片无法满足强推理精度（如 DeepSeek-R1 掉 `-6.5 pp` 或我方 MMLU 零翻转要求）时，我方 `H_128` + 列式 Radix-16 可 $O(1)$ 零拷贝升至 $S=2$，而 FlatQuant 只能重训或混用独立 8-bit 内核。
- **本质重叠**：二者同属“线性变换压平通道分布以降低 INT4 量化误差”的同一范式；在“单切片静态 4-bit 旋转压离群值”这一点上，FlatQuant 已证明固定 Hadamard 远非精度上限。

### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正建议与方向 A 启示
- **判定修正**：主张 `0.3` **维持 `P`**，但须在备注中补注：**静态 `H_128` 在单切片 W4A4 精度上显著落后于每层可学仿射变换（FlatQuant），因此我方绝不可将“静态 `H_128` 压离群值”包装为单切片 W4A4 精度 SOTA**，其唯一合理解释应锚定在“零乘法、免校准、适配无浮点芯片与可组合位平面底座”。
- **对方向 A（下一代原生整数芯片与理论发文）的可执行启示**：
  - 理论/算法侧：探索**纯整数/二进有理数可学习 Kronecker 变换**（例如用若干级纯移位加减的整数提升步 Lifting Scheme 或 Dyadic Givens 替代 FP16 仿射矩阵），既继承 FlatQuant 的每层分布平坦化红利，又不引入任何浮点乘法器。
  - 芯片侧：借鉴 FlatQuant 融合 Triton 核的 SRAM 常驻设计，将我方 `H_128` 蝶形直接固化为 **纯整数寄存器/SRAM 融合单元（零 FP32 中间转换）** 并补齐 Verilog RTL 综合网表。

---

## 2. 论文精读 2：`SignRot`（`arXiv:2611.16502v1`，2026-11，共 23 页，已全本精读 p1–23）

- **文献信息**：Jaehun Gim, Jaewoo Kim, Seo Yeon Park\* (Hanyang Univ.), Gyuwan Kim (UCSB), *"SignRot: LLM Quantization with Massive Outlier-Aware Sign-Adjusted Rotation"*, `arXiv:2611.16502v1` (12 Nov 2026). 开源代码：`https://github.com/HYU-ARK-Lab/SignRot`。

### (1) 核心问题与适用前提
- **核心问题**：直击所有在线随机 Hadamard 变换（RHT，包括 QuaRot、SpinQuant、DartQuant 在 FFN `down_proj` 输入 $T_d$ 处的在线 FWHT）的一个被长期忽视的致命缺陷——当某个 token 存在**巨型离群值（massive outlier）**时，RHT 会破坏中心极限定理的 Lindeberg 条件，把原本单点尖峰打裂成**左右对称、中间完全空置的双峰分裂分布（bimodal fragmentation）**（Fig 1，如 LLaMA2-7B 第 2 层 `down_proj` 出现 $[-15.63, -13.13] \cup [13.13, 15.63]$、中间宽达 `26` 的死区），导致量化步长 $\Delta_t$ 暴涨、大量中心量化档位闲置。而在 `down_proj` 前存在非线性激活，SpinQuant 等方法无法融合稠密学习旋转矩阵，被迫退回 RHT。
- **适用前提**：面向采用在线 Hadamard 变换（FWHT）的 LLM W4A4KV4 PTQ；前提是巨型离群值集中在固定少数通道（早期巨型离群层实测稳定，Table 11），且**必须配合 per-token 非对称激活量化**（零点吸收均值偏移）。

### (2) 数学原理、精确公式/定理与证明深度
- **RHT 退化与 Lindeberg/Cramér 分析（§3 p4, App A Eq 10–12）**：
  对含离群通道 $c_{\max}$（值 $M_t = x_{t,c_{\max}}$）的 token $x_t$，RHT 输出为（Eq 1）：
  $$y_{t,j} = M_t r_{c_{\max}} h_{c_{\max}, j} + \sum_{i\neq c_{\max}} x_{t,i} r_i h_{i,j}$$
  - **Lindeberg 充要条件（Eq 10）**：成立当且仅当 $\max_i x_{t,i}^2 / \|x_t\|_2^2 \to 0$；若 $M_t^2/\|x_t\|_2^2 \to \delta > 0$，由 **Cramér 分解定理**严格证明极限分布不可能为高斯。
  - **双高斯混合与双峰临界阈值（Eq 2–3, App A Eq 11–12）**：残差近似 $\mathcal{N}(0, \sigma_{\mathrm{rest}}^2)$（$\sigma_{\mathrm{rest}}^2 = C_{\mathrm{in}}^{-1}\sum_{i\neq c_{\max}} x_{t,i}^2$），整体近似等权双高斯混合 $\frac{1}{2}\mathcal{N}(+\mu,\sigma^2)+\frac{1}{2}\mathcal{N}(-\mu,\sigma^2)$（$\mu=|M_t|/\sqrt{C_{\mathrm{in}}}$）。求二阶导 $f''(0) = \frac{1}{\sigma^2}(\frac{\mu^2}{\sigma^2}-1)\phi_\sigma(\mu) > 0 \iff \mu > \sigma$，推得精确能量主导判据：
    $$M_t^2 > \sum_{i\neq c_{\max}} x_{t,i}^2 \iff \rho_t := \frac{M_t^2}{\sum_{i\neq c_{\max}} x_{t,i}^2} > 1 \iff M_t^2 > \frac{1}{2}\|x_t\|_2^2$$
    因而**每个 token 至多只有一个主巨型离群通道**。实测 LLaMA2-7B 第 2 层 $M_t=1510$，$\sqrt{C_{\mathrm{in}}}\sigma_{\mathrm{rest}}\approx 58$，$\rho_t \approx 677$（单通道占 `99.85%` 能量）。
- **无分布假设的精确范围压缩下界（App D, Eq 14, p18–19）**：不依赖高斯假设，设残差最大幅值 $\epsilon_t = \max_j |e_{t,j}|$。只要 $\mu_t > \epsilon_t$，未对齐前存在宽度 $2(\mu_t-\epsilon_t)$ 的空心禁区；经符号对齐后全部输出落入长度为 $2\epsilon_t$ 的单区间，**逐 token 范围严格缩小至少 $\mu_t/\epsilon_t - 1$ 倍**（实测中位压缩 `2.63×–11.34×`，Qwen3-30B-A3B 第 4 层达 `885.36×`，Table 11）。
- **机制归因实验（App C Table 10 & Fig 4）**：首次出现巨型离群值的早期层（第 2–4 层）位列全模型单层 KL 误差前 3；SignRot 不仅将其单层 KL 砍掉 `36.0%–61.4%`，更把**所有非离群普通 token 的 KL 也砍掉 `31.1%–63.5%`**——证实巨型离群 token 充当 attention sink，其量化误差会经后续注意力广播污染整条序列。
- **证明深度评价**：**数学推导干净、严谨且极度诚实**（明确区分随机符号期望与单次固定变换直方图、指出高斯残差近似在具体样本上的失效并补证无分布假设的 App D 确定性界，是 5 篇论文中理论严谨度与自我边界意识最强的一篇）。

### (3) 数值格式、编码、尺度与比特开销
- **权重**：per-channel 对称 INT4（RTN 或 GPTQ；DartQuant 基线为 group 128）。
- **激活**：**强制 per-token 非对称 INT4**（必须存每 token scale $\Delta_X$ 和 zero-point $z_X$，Table 4 证明对称激活下 SignRot 零收益甚至略降）。
- **KV Cache**：group-wise 非对称 INT4（group size = `head_dim`）。
- **额外存储开销**：每层仅需 1 个二值符号向量 $n_d \in \{\pm 1\}^{C_{\mathrm{in}}}$（1 bit/通道）及离线预计算的权重列和 $\mathbf{1}^\top W_q \in \mathbb{Z}^{C_{\mathrm{out}}}$，峰值显存增幅仅 `+0.02%`（Table 3）。

### (4) 核心算法、在线/离线开销与复杂度
- **离线校准（§4.1–4.2 Eqs 5–7）**：仅需 **1 条校准样本、单次前向**：定位 $c_{\max} = \arg\max_c \max_t |x_{t,c}|$，构造 $n_j = \mathrm{sign}(h_{c_{\max}, j}) \in \{\pm 1\}$，$H_{\mathrm{adj}} = H\,\mathrm{diag}(n)$；离线将 $\mathrm{diag}(n_d)$ 吸收进 $W_d$（$H_{\mathrm{adj}}^{-1} = \mathrm{diag}(n) H^{-1}$），并预计算 $\mathbf{1}^\top W_q$。
  - 总量化时间（Table 17，单卡 A100）：`RTN+QuaRot+SignRot` 7B 仅 **3 min**、70B 仅 **13 min**；`GPTQ+QuaRot+SignRot` 7B 15 min、70B 1.9h（比 SpinQuant 8×A100 的 13.8h 快一个数量级；旋转峰值显存仅 7 GB）。
- **在线推理（§4.2 Eq 9）**：在 `down_proj` FWHT 后增加逐元素符号翻转 $n_d$（$O(T C_{\mathrm{in}})$，零矩阵乘）；非对称-对称矩阵乘 $Y_{\mathrm{deq}} = \Delta_X(X_q W_q - z_X(\mathbf{1}^\top W_q))\Delta_W$ 仅增加秩-1 外积减法 $O(T C_{\mathrm{out}})$（对比主 GEMM $O(T C_{\mathrm{in}} C_{\mathrm{out}})$）。

### (5) 硬件/内核/系统实现
- **后端栈**：PyTorch + CUTLASS INT4 GEMM + FlashInfer 4-bit Paged KV Cache + CUDA Graph 解码重放（单卡 RTX 3090，BS=1，prefill 2048 + decode 128）。
- **真实吞吐延迟（Table 3, 18, 19）**：
  - 同为非对称激活量化对比（LLaMA2-7B，Table 3）：FP16 prefill `496.7 ms` / decode `24.01 ms/tok` / E2E `3626.6 ms` / 显存 `13.84 GB`；QuaRot(asym) `283.4 / 14.92 / 2194.0 / 4.33 GB`；QuaRot+SignRot(asym) **`287.3 (1.73×) / 14.97 (1.60×) / 2203.5 (1.65×) / 4.33 GB (3.19×)`**。SignRot 自身相对非对称 QuaRot 仅增 `+1.37%` prefill、`+0.34%` decode、`+0.43%` E2E、`+0.02%` 显存。
  - **关键隐性成本揭示（Table 18）**：若对照**对称激活 QuaRot**（prefill `228.3 ms` / E2E `2037.6 ms`），切换为非对称激活 + SignRot 实际令 prefill 变慢 **`+25.8%`**（`228.3 → 287.3 ms`）、E2E 变慢 **`+8.1%`**（`2037.6 → 2203.5 ms`）。
  - 单层 `down_proj`（Table 19，seq=2048）：相对 QuaRot 开销随模型增大从 `10.39%`（7B BS=1）降至 `4.12%`（70B BS=4），较 FP16 提速 `2.99×–4.39×`。

### (6) 实验规模、模型、基准与精确量化结果
- **模型规模**：LLaMA2 (7B/13B/70B)、LLaMA3 (8B/70B)、Mistral-7B-v0.3、**Qwen3-30B-A3B (MoE)**；WikiText2 & C4 PPL + 6 项 0-shot QA。
- **核心结果（Table 1, 2, 14–16，W4A4KV4 GPTQ）**：
  - `LLaMA3-70B`：FP16 WT2 `2.86` / Avg `79.95`；QuaRot(sym) `6.60` / `70.45` → `+SignRot` **`5.88` / `72.73`**；SpinQuant `6.38` / `71.15` → `+SignRot` **`5.45` / `73.52`**；DartQuant `4.93` / `76.39` → `+SignRot` `4.86` / `76.02`（PPL 降但均分微跌）。
  - `LLaMA3-8B`：QuaRot `8.16` / `65.79` → `+SignRot` `7.85` / `67.27`；SpinQuant `7.85` / `67.96` → `+SignRot` `7.87` / `69.36`。
  - `Qwen3-30B-A3B`（Table 2）：FP16 `8.70` / `71.34`；QuaRot GPTQ `10.16` / `65.11` → `+SignRot` `9.79` / `65.80`。
- **最关键的公平消融（Table 4，剥离“非对称量化”与“符号对齐”各自贡献）**：
  - `LLaMA2-7B`（10 种子均值）：对称 QuaRot `6.12 / 66.54` vs 对称+SignRot `6.12 / 66.33`（无增益）；非对称 QuaRot `6.06 / 66.62` vs 非对称+SignRot `6.05 / 66.65`（纯符号对齐净增益极微，仅 `-0.01 PPL / +0.03 Acc`）。
  - `LLaMA3-8B`（10 种子均值）：对称 QuaRot `8.15 / 66.67` → 非对称 QuaRot `7.94 / 67.16`（仅换非对称就贡献 `+0.49 Acc`）→ 非对称+SignRot `7.88 / 67.61`（SignRot 净贡献 `-0.06 PPL / +0.45 Acc`）。
  - `LLaMA3-70B`（单次）：对称 QuaRot `6.60 / 70.45` → 非对称 QuaRot `6.16 / 72.28`（换非对称贡献 `+1.83 Acc`）→ 非对称+SignRot `5.88 / 72.73`（SignRot 净贡献 `-0.28 PPL / +0.45 Acc`）。
  - **审计结论**：论文摘要与 Table 1 中 QuaRot+SignRot 看似暴涨 `+2.28 Acc`（70B）和 `+2.18 Acc`（2-7B），实际上**大半增益来自把 QuaRot 官方对称激活换成了非对称激活**，符号对齐本身的纯净增量集中在 `LLaMA3-8B/70B` 与 `SpinQuant+SignRot`（70B SpinQuant 本身已用非对称，叠加 SignRot 净降 PPL `6.38→5.45`、净涨 `+2.37 Acc`）。

### (7) 对方方案的已知局限与盲区
1. **严重依赖非对称激活量化**：对称量化下完全失效（Table 4），且引入非对称零点使 prefill 相比对称 QuaRot 慢 `+25.8%`（Table 18）。
2. **仅能折叠单一固定校准通道（App H, p22）**：无法消除第二巨型离群通道的残差分裂；在模型末层（如 LLaMA 末层、Mistral-7B-v0.3 与 Qwen3-30B-A3B 末层），主导通道随 token 变化，SignRot 完全失效（Table 10 显示末层单层 KL 变化 `0.0% ~ +0.5%`）。
3. **仅针对有巨型离群值的 `down_proj` 位置**：在无巨型离群值的层几乎无增益（Table 6 显示仅调 `qkv`/`ug`/`o` 无效甚至略降）；小维度 MoE 专家（$C_{\mathrm{in}}=768$）上 FWHT 效率下降。
4. **未触及块级旋转与多精度格式**：面向全局 FWHT + per-token 非对称 INT4，未验证对块级 `H_128` + `E8M0` 的适用性（注：文章第 6 节末尾恰恰把“按通道分组各自做 Hadamard + 符号向量”列为 Future Work）。

### (8) 与我方对应方案的硬核逐维对照
- **对方直击并领先我们的地方**：
  1. **直接暴露我方 `H_128` + 对称 `INT4` 的结构盲区**：我方 `zero_magic_slicing.py` 与 `cuda_fused_fwht128_quant.cu` 使用确定性 Sylvester $H_{128}$ + 对称量化，完全未分析单通道能量占比 $>50\%$ 时 Hadamard 产生的双峰分裂与中间死区！（特别注意：Sylvester $H_{128}$ 第 0 行本身全为 `+1`，若离群通道恰好落在块内第 0 列则天然单峰，但落在其余 127 列中任意一列时恰有 64 个 `+1`、64 个 `-1`，必然触发与 SignRot 完全相同的双峰分裂！）
  2. **极简 1-sample 免训练单遍即插即用**：无需梯度优化即可在 LLaMA3-70B 上把单层 KL 压降 `61.1%`，且给出了完整 CUTLASS+FlashInfer 实测端到端加速。
- **我方领先或具有真实窄增量的地方**：
  1. **块级 `H_128` 天然缓解跨通道多离群冲突**：SignRot 在全局 $C_{\mathrm{in}}=11008$ 下只能折叠 1 个通道，且第 6 节自己展望“按通道组各自配 Hadamard 与符号向量”——我方 `H_128` 已天然是块对角结构（每 128 通道独立一组，若每组配 1 个符号对齐即可同时折叠多达 $C_{\mathrm{in}}/128$ 个巨型离群通道）。
  2. **无需强制非对称零点即可靠双切片兜底**：SignRot 为吸收巨型离群偏移付出了 `+25.8%` 的非对称激活 prefill 代价且仍无法处理末层动态离群；我方在纯对称 `E8M0` + `Q32` 确定性管线上，可将含巨型离群的极少数早期层（仅 1–2 层）通过列式位平面零拷贝升至 $S=2$，彻底避免对称→非对称核切换。
- **本质重叠**：二者共享“利用 FWHT 零乘法 $\pm 1$ 变换压离群值”的底层骨架；SignRot 是在线 Hadamard 针对巨型离群极性的精准微调补丁。

### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正建议与方向 A 启示
- **判定修正**：主张 `0.3` **维持 `P`**，并明确记录 **SignRot 揭示的“Sylvester `H_128` 对称量化在非零列巨型离群通道上的双峰分裂盲区”**。
- **对方向 A 的可执行启示**：
  - **立即可做的低成本融合升级（兼顾纯整数芯片）**：对每块 128 通道，若检测到主巨型离群列 $c_{\max} \in \{0,\dots,127\}$，在 `H_128` 中只需**离线将其与块内第 0 列做一次列置换**（因为 Sylvester $H_{128}$ 的第 0 行天然全为 $+1$），即可在硬件端**零额外在线符号翻转指令**实现块级 SignRot；再对比“块级 SignRot+非对称” vs “仅对前 2–4 层 `down_proj` 升级 $S=2$ 纯对称双切片”的实测能耗-精度 Pareto 边界。

---

## 3. 论文精读 3：`OptRot`（`arXiv:2512.24124v2`，2026-01，共 25 页，已全本精读 p1–25）

- **文献信息**：Advait Gadhikar\* (CISPA), Riccardo Grazzi\*, James Hensman (Microsoft Research Cambridge), *"OptRot: Mitigating Weight Outliers via Data-Free Rotations for Post-Training Quantization"*, `arXiv:2512.24124v2` (12 Jan 2026).

### (1) 核心问题与适用前提
- **核心问题**：学习可离线融合进权重的正交旋转矩阵（$R_1$ 全局共享、$R_{2,l}$ 每层头级 V/O），专门最小化 **GPTQ（及 RTN）权重量化误差**，彻底规避 SpinQuant/OSTQuant 必须整模型前向+反向传播（且无法对不可微/串行的 GPTQ 做端到端 QAT）的高昂代价。
- **适用前提**：主打 **仅权重量化（W4A16、W3A16）** 与 **W4A8（GPTQ 权重 + RTN 8-bit 激活）**；在线旋转 $R_3, R_4$ 仍保留固定 Hadamard（或在纯权重设置下省略，Table 7）。**明确不适用于 W4A4**（作者在摘要、§5.2 和 App J Table 8 坦承 W4A4 下 OptRot 会恶化激活离群值）。

### (2) 数学原理、精确公式/定理与证明深度
- **KL → 逐层重构误差推导链（App B Eqs 15–17, p11–12）**：对模型输出 KL 散度做二阶泰勒展开得 Fisher 二次型 $\frac{1}{2}(\theta-\hat{\theta})^\top F(\theta)(\theta-\hat{\theta})$ → 逐层块对角近似 → Kronecker 因子化 $F_W \approx G \otimes H$（假定输出梯度 $g_t$ 与输入 $x_t$ 独立且 i.i.d.）→ 取 $G=I$ 得层重构误差 $\sum_{W,H}\mathrm{tr}((\hat{W}-W)H(\hat{W}-W)^\top)$（Eq 2–3）。
- **RTN 最坏误差界（Theorem 3.1 / A.1, p3 & p11）**：用 von Neumann 迹不等式证明：
  $$\mathcal{L}(\hat{W}_{\mathrm{RTN}}-W, H) \le \frac{\mu_W^2}{(2^b-1)^2}\lambda_{\max}(H)\|W\|_F^2, \quad \mu_W := \frac{\sqrt{mn}\,w_{\max}}{\|W\|_F}$$
- **改进的 GPTQS（约束 LDL + 随机舍入）误差界（Def 3.2, Thm 3.3–3.4, App C Thm C.3/C.5）**：在 QuIP (Chee et al. 2023) 的基础上给出直接依赖约束 LDL（$\min \mathrm{tr}(HL^\top L)$ s.t. $e_i^\top L^\top L e_i \le 1+c$）的更紧高概率界（Thm 3.4, Eq 8）：
  $$\mathcal{L}(\hat{W}_{\mathrm{GPTQS}}-W, H) \le \frac{\mu_W^2}{n(2^b-3)^2}\mathrm{tr}(HL^\top L)\|W\|_F^2 \cdot \frac{1}{2}\log\frac{2mn}{\delta}$$
- **核心原创数学定理（Eq 9, Corollary 3.5, App D Lemma D.1, p4 & p16–18）**：指出 QuIP 的 Hessian 不相干度 $\mu_H$ 在重特征值处无定义且对特征向量非光滑，提出全新的光滑、可微、$O(n^2)$ 上界：
  $$\mathrm{tr}(HL^\top L) \le \mathrm{tr}(H) - (2\alpha-\alpha^2)\frac{\|H\|_{\mathrm{off}}^2}{2\mathrm{tr}(H)} \le 2\left(\mathrm{tr}(H) - \frac{\|H\|_{\mathrm{off}}^2}{2\mathrm{tr}(H)}\right) =: 2\,\mathrm{UB}$$
  其中 $\alpha=\min(1,\sqrt{c})$，$\|H\|_{\mathrm{off}}^2 = \sum_{i\neq j}|H_{ij}|^2$；且证明 $c\ge 1$ 时系数 $1/2$ 是紧的（由 $2\times 2$ 矩阵构造）。该界始终 $\le \mathrm{tr}(H)$（修复了 QuIP $\mu_H$ 界在低秩/随机基下可能反超 $\mathrm{tr}(H)$ 的病态，Fig 5）。
- **关键诚实发现（App C.1 Fig 4 & §5.1 Fig 3）**：
  1. 工程 GPTQ 使用无约束 LDL + 截断，与理论假设的约束 LDL 之间存在显著差距（Fig 4）；
  2. 实测发现除恒等阵外，QuaRot、SpinQuant、OptRot、OptRot+ 的 $\mu_H$、$\mathrm{tr}(D)/\mathrm{tr}(H)$ 和 $\mathrm{UB}/\mathrm{tr}(H)$ **几乎完全重合**（Fig 3 第 2–4 行）。作者诚实推测：`OptRot+` 比 `OptRot` 略好主要并非真正增大了特征相关性 $\|H\|_{\mathrm{off}}^2$，而是 $\mathrm{UB}$ 起到了类似 $\mathrm{tr}(H)$ 的**逐层重要性加权**作用。
- **证明深度评价**：**5 篇中数学定理体系最完整、反例与紧性验证最扎实的一篇**（完整证明了 Thm A.1、Thm C.3、Lemma D.1 紧性，并主动用实验暴露理论界与实践 LDL 的差距）。

### (3) 数值格式、编码、尺度与比特开销
- **权重**：对称 4-bit（及 Table 9 的 3-bit）整数均匀网格量化，GPTQ group size = 256（damping 0.01，512 条长度 256 的 C4 样本校准）。
- **激活**：W4A16 下不量化；W4A8 / W4A4 下用 RTN 量化。
- **额外存储开销**：学习的是可离线融合的 $R_1, R_{2,l}$，推理时权重存储与 QuaRot 完全一致，**0 额外参数开销**。

### (4) 核心算法、在线/离线开销与复杂度
- **代理损失家族（§4 Table 1, p6）**：用 $p=4$ 范数光滑替代非光滑的 $w_{\max}$（与峰度直接相关），在 Stiefel 流形上用 Cayley-SGD 优化（1000 步，lr=1）：
  - **OptRot（纯无数据）**：$\ell_{\mathrm{rot}} = \|\mathrm{vec}(\tilde{W})\|_4^4 = \sum_{i,j}|\tilde{W}_{ij}|^4$（甚至可只挑初始损失最大的 **top-50 个权重矩阵**优化，无需把整个模型载入 GPU）。
  - **OptRot-v2（无数据）**：$\|\mathrm{vec}(\tilde{W})\|_4^2$（在 Llama-3.1-8B 上反而不稳定，Table 2 KL 暴涨至 `0.264`）。
  - **OptRot+（需 Hessian 数据）**：$\mathrm{UB}\cdot\|\mathrm{vec}(\tilde{W})\|_4$（避免每步对 Cholesky $O(n^3)$ 反传，改用高度可并行 $O(n^2)$ 的 $\mathrm{UB}$）。
- **在线开销**：$R_1, R_{2,l}$ 全部离线融入权重，**推理零新增延迟**；若做 W4A8/W4A4，在线旋转 $R_3, R_4$ 同 QuaRot（纯 FWHT）。

### (5) 硬件/内核/系统实现
- **无定制 CUDA/Triton/RTL 内核与真实吞吐延迟实测**：本文纯聚焦算法与理论，推理端完全复用 QuaRot/SpinQuant 的可融合结构假设，未报告实测 GPU 延迟、显存带宽或端到端 tok/s。

### (6) 实验规模、模型、基准与精确量化结果
- **模型规模**：Llama-3.2 (1B/3B)、Llama-3.1-8B、Qwen3 (1.7B/4B/8B)、Qwen2 (0.5B/1.5B/7B，App Table 11)；指标为 WikiText2 PPL、C4 KL 散度、6 项 0-shot QA 均值（PIQA, HellaSwag, ARC-E/C, LAMBADA, WinoGrande）。**最大模型仅 8B**（无 70B 或 MoE 实验）。
- **W4A16 GPTQ 核心结果（Table 2, Table 4）**：
  - `Llama-3.1-8B`：FP16 Acc `70.29` / WT2 `6.24` / KL `0`；NoRot `67.39 / 7.47 / 0.23`；QuaRot `69.17 / 6.72 / 0.0926`；SpinQuant `69.46 / 6.71 / 0.0925`；**OptRot (all) `69.50 / 6.64 / 0.0866`**；OptRot (top-50) `69.50 / 6.65 / 0.0849`；**OptRot+ `70.16 / 6.65 / 0.080`**（几乎追平 FP16）。
  - `Qwen3-8B`（Table 4）：FP16 `67.40 / 9.81 / 0`；QuaRot `66.53 / 10.12 / 0.043`；SpinQuant `66.62 / 9.93 / 0.041`；**OptRot `66.74 / 9.93 / 0.039`**。
  - 无在线 $R_3, R_4$ 的纯离线权重融合（Table 7，Llama-3.1-8B）：QuaRot `68.70 / 6.81 / 0.154` → **OptRot `69.10 / 6.71 / 0.133`**（top-50 `69.28 / 6.74 / 0.133`）。
  - 3-bit 权重 GPTQ（Table 9，Llama-3.1-8B）：QuaRot `66.36 / 8.00 / 0.275` → OptRot `67.31 / 7.85 / 0.257`（OptRot+ KL `0.253`）。
- **W4A8（GPTQ 权重 + RTN 激活，Table 3）**：`Llama-3.1-8B` QuaRot `69.17 / 6.72 / 0.094`、SpinQuant `69.50 / 6.72 / 0.096`、OptRot(top-50) `69.40 / 6.66 / 0.082`、**OptRot+ `70.17 / 6.66 / 0.081`**。
- **两大明确失效场景（App G Table 6/10 & App J Table 8）**：
  1. **W4 RTN 下败给 SpinQuant(W4)**（Table 6/10，Llama-3.1-8B）：SpinQuant(W4) WT2 `7.14` / Acc `67.79` 优于 OptRot `7.40` / `67.65`，即便 OptRot 逐层 SNR 更高（因 SpinQuant 端到端 CE 允许跨层误差抵消）。
  2. **W4A4 下全面落败**（Table 8，Llama-3.1-8B）：QuaRot `65.05 / 7.81 / 0.275`，SpinQuant `65.70 / 7.80 / 0.273`，而 **OptRot 退化至 `65.27 / 8.38 / 0.348`**，OptRot-v2 崩至 `59.31 / 12.10 / 0.568`。

### (7) 对方方案的已知局限与盲区
1. **W4A4 权衡崩溃**：最小化权重不相干度 $\mu_W$ 会反噬升高激活/Hessian 不相干度 $\mu_H$，导致 W4A4 劣于固定 Hadamard（QuaRot），从根本上说明**单靠无数据权重旋转无法解决 4-bit 激活离群值**。
2. **高度绑定 GPTQ 与离线融合，未涉足 RTN/在线激活/训练**：在 RTN 下打不过端到端 SpinQuant；且未处理在线不可融合的 `down_proj` 旋转。
3. **无系统实现与大模型（>8B）/MoE 验证**：最大只测到 8B，无任何延迟/显存/内核实测，也未测试 E8M0 块浮点尺度或块级旋转。
4. **理论与实现脱节**：GPTQ 误差界依赖未实际使用的约束 LDL + 随机舍入（GPTQS），实际 GPTQ 违背 $e_i^\top L^\top L e_i \le 1+c$（App C.1 Fig 4）。

### (8) 与我方对应方案的硬核逐维对照
- **对方显著领先我们的地方**：
  1. **严格的理论深度与无数据离线旋转优化**：推导了 RTN 与 GPTQ 旋转误差上界（Thm 3.1, Thm 3.4, Lemma D.1），并证明在 W4A16/W4A8 下只需纯无数据最小化 $\|\tilde{W}\|_4^4$ 即可在 0 在线开销下持续超越固定 Hadamard（Llama-3.1-8B W4A16 KL 从 `0.0926` 降到 `0.0866`，W4A8 `OptRot+` 几乎无损 `70.17 vs 70.29`）。我方 W4A16/W4A8 仍仅使用静态 `H_128`，未挖掘离线可融合 $R_1, R_2$ 的无数据增益。
  2. **与我方 Layer 1 诊断的高度共鸣**：OptRot 在 App B 的 Fisher 块对角 → $G\otimes H$ 推导及 Table 6 中“逐层 SNR 更高但端到端 PPL 更差（跨层误差抵消）”的现象，与我方 README §5.1 发现的“对角 Fisher 跨层非加性/跨层抵消”高度呼应。
- **我方领先或具有真实窄增量的地方**：
  1. **覆盖 W4A4、训练与大规模模型**：OptRot 仅限 8B 以下静态 W4A16/W4A8 PTQ 且在 W4A4 下崩溃；我方 `H_128` 零参数同时作用于权重和激活，适用于 W4A4、动态训练前向（64 卡 125B MoE SFT）及多切片 $S=1\to 2$ 渐进精度。
  2. **真实芯片/内核/RTL 实测覆盖**：我方有真实 H20/国产芯片内核与 7nm 综合能效相图，OptRot 零系统/硬件实测。
- **本质重叠**：二者都利用正交旋转压缩离群峰度（我方 `Theorem 1B` 压波峰因子 $\rho_{\mathrm{rms}}$，OptRot 压 $\ell_4$ 峰度 $\|\tilde{W}\|_4^4 \leftrightarrow \mu_W$）。

### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正建议与方向 A 启示
- **判定修正**：主张 `0.3` **维持 `P`**；并在说明中补充：**对于离线可融合的权重投影（W4A16/W4A8），固定 `H_128` 并非最优——纯无数据优化 $\|\tilde{W}\|_4^4$（OptRot）即可在零推理开销下严格胜过固定 Hadamard；而 OptRot 在 W4A4 上的崩溃反而说明“在线对称激活/权重联合旋转”需要平衡双方峰度而非单边优化权重**。
- **对方向 A 的可执行启示**：
  - **零成本吸收 OptRot 进我方 W4A8/W4A16 推理栈**：在离线导出 `Radix-16` 权重时，对可融合的 $R_1, R_{2,l}$ 用 OptRot（仅 1000 步无数据 $\|\tilde{W}\|_4^4$，不改变任何硬件内核或纯整数格式）预处理后再做 `H_128` 分块打包，可白拿 W4A8/W4A16 精度提升；同时借鉴 Lemma D.1 的 $O(n^2)$ 光滑上界技术用于我方 Paper 2/Layer 1 理论分析。

---

## 4. 论文精读 4：`Block Rotation / BRQ`（`arXiv:2511.04214v1`，2025-11，共 17 页，已全本精读 p1–17）

- **文献信息**：Yuantian Shao (NUST, CASIA), Peisong Wang\* (CASIA, UCAS), Yuanteng Chen, Chang Xu (USYD), Zhihui Wei, Jian Cheng, *"Block Rotation is All You Need for MXFP4 Quantization"*, `arXiv:2511.04214v1` (6 Nov 2025).

### (1) 核心问题与适用前提
- **核心问题**：首次系统评测 7 类主流 INT4 PTQ 方法直接迁移到 OCP **MXFP4**（E2M1 + block size 32 + 共享 `E8M0` 纯 2 的幂 PoT 尺度）的表现，**发现惊人反常**：在 INT4 上大杀四方的全局旋转（QuaRot、SpinQuant）迁移到 MXFP4 后竟引发**灾难性精度崩塌**（如 LLaMA-2-7B MXFP4 RTN WT2 PPL `7.08` → 加 QuaRot 后反而暴崩至 **`13.09`**、0-shot 均分从 `57.26` 掉到 `50.32`，Table 1）。论文追查出根因，并提出与量化块严格对齐的**块级旋转（BRQ）**解决该冲突。
- **适用前提**：面向采用**块级共享 2 的幂缩放（PoT / `E8M0`）**的细粒度 W4A4 格式（主打 MXFP4 $G=32$，同时在 Fig 2 中验证了该效应对 `MXINT4`、`BINT4`、`BFP4` 等块量化格式普遍存在）。

### (2) 数学原理、精确公式/定理与证明深度
- **核心机制剖析（§4.1–4.2 Fig 3–6, App A.4 Fig 9–10）**：
  1. **PoT 尺度在大数值处的粗粒度惩罚（Fig 3）**：`E8M0` 尺度只能取 $2^e$，量化误差随块内最大幅值急剧放大（含离群值块相对 FP16-scale BFP4 的误差可达常规块的 `5×`）。
  2. **全局旋转的能量守恒反噬（Fig 4–6, Fig 9）**：正交旋转保持 $\ell_2$ 范数不变，全局旋转虽抹平了仅占 `~1%` 的 $>3$ 极端离群值，却把这股能量泼洒到所有通道，使 $>1.5$ 的激活占比从 `~5%` 暴涨至 `~11%`（Fig 5），导致**超过 `70%` 的常规小幅值块（regular blocks）的最大幅值与 `E8M0` 指数被迫抬升**（App A.4 Fig 9）。由于常规块数量远超离群块，常规块被放大的 PoT 量化误差之和反过来淹没了离群块的收益（Fig 6）。
- **块级旋转公式（§4.3 Eq 1, p7）**：将向量 $x\in\mathbb{R}^N$ 切成 $B$ 个与量化块大小 $g$ 严格对齐的子块（$N = B\times g$，MXFP4 取 $g=32$），施加块对角正交矩阵：
  $$R_{\mathrm{block}} = \mathrm{diag}(R_1, R_2, \dots, R_B), \quad R_i \in \mathbb{R}^{g\times g},\; R_i^\top R_i = I$$
  实测消除全局旋转 `>80%` 的常规块尺度膨胀（App A.4 Fig 10）。
- **维度消融律（§5.2 Fig 8）**：在 LLaMA-3-8B 与 LLaMA-3.2-1B/3B 上扫描旋转维度，证明**最优旋转块维度严格等于量化块大小 $g = G$**（大于 $G$ 会跨块污染常规块 `E8M0` 尺度，小于 $G$ 则块内分散离群值的通道不足）。
- **证明深度评价**：**纯经验观察与机制诊断，无形式化数学定理或解析误差界证明**；且 §4.3 把全局在线旋转复杂度误写为 $O(N^2)$ 对比块级 $O(N\times 32)$（实际对随机 Hadamard FWHT 应为 $O(N\log N)$ vs $O(N\log 32)$，仅对稠密正交阵才是 $O(N^2)$ vs $O(32N)$）。

### (3) 数值格式、编码、尺度与比特开销
- **核心格式**：OCP **MXFP4**（E2M1，block size $G=32$，每 32 元素共享 1 个 8-bit `E8M0` PoT 指数，有效位宽 `4.25 bit/elem`），由 `microsoft/microxcaling` 模拟。
- **对照格式（Fig 2）**：逐通道/逐 token `INT4`、`BINT4`（$G=32$, FP16 scale，`4.5 bit/elem`）、`BFP4`（$G=32$, FP16 scale）、`MXINT4`（$G=32$, `E8M0` PoT scale，`4.25 bit/elem`）。
  - **关键格式发现（Fig 2 Finding C–E）**：在 `E8M0` PoT 尺度下（`MXINT4` 和 `MXFP4`），全局随机旋转都会比 RTN 更差；且在 FP16 尺度下，随机旋转后 **`BINT4` 反而超过 `BFP4`**（Finding D，直接印证了我方 Term 1 / Article 21 关于旋转后均匀 INT4 反超 FP4 的结论）。
- **额外比特开销**：与 QuaRot 相同，随机块 Hadamard 仅需符号种子，**0 额外显存**；优化版 `BRQ_Spin` 存小块矩阵 $R_i$ 可离线融合进线性权重。

### (4) 核心算法、在线/离线开销与复杂度
- **免训练 BRQ**：块对角随机 Hadamard（$g=32$）+ GPTQ（128 条 2048 token WikiText2，damping 0.01）。**注意审计细节**：Table 2 的 `BRQ` 已包含 GPTQ，论文**未单独报告免 GPTQ 的 `BRQ + RTN` 数值**。
- **优化版 `BRQ_Spin`（Table 3）**：在 SpinQuant 框架下用 Cayley Adam 优化块旋转（800 条 2048 token WikiText2），但相比免训练 `BRQ` 提升微弱（LLaMA-3-8B PPL 仅 `7.14 → 7.13`，Acc 反而 `63.54 → 63.39`），证明对块级 PoT 格式而言**对齐块维度的随机 Hadamard 已拿下绝大部分收益**。
- **在线复杂度**：`down_proj` 在线块旋转由全局变为局部 32 维，降低在线旋转延迟约 `40%`（Table 4）。

### (5) 硬件/内核/系统实现
- **实现平台**：PyTorch + CUDA 12.4 + `microsoft/microxcaling`（在 **NVIDIA A800** 上纯软件模拟 MXFP4，**无原生 Blackwell/RTX 5090 FP4 硬件内核**，也无定制融合 CUDA/Triton 内核）。
- **实测延迟（Table 4，LLaMA-2-7B Prefill，NVIDIA A800，相对模拟 MXFP4 的额外开销）**：
  - BS=1（Seq 512 → 4096）：QuaRot 开销 `7.03% → 4.64%`；**BRQ 开销 `4.22% → 2.53%`**。
  - BS=8（Seq 512 → 4096）：QuaRot 开销 `7.75% → 3.82%`；**BRQ 开销 `4.28% → 1.34%`**。
- **文档缺漏**：§5.3 正文宣称评测了“prefill and decode stages”，但全文仅给出 Prefill Table 4，**缺失 Decode 延迟表**。

### (6) 实验规模、模型、基准与精确量化结果
- **模型规模**：LLaMA-2 (7B/13B/70B)、LLaMA-3-8B、LLaMA-3.2 (1B/3B)、Mistral-7B、Qwen2.5 (1.5B/3B/7B)；WikiText2 PPL + 5 项 0-shot QA（WinoGrande, PIQA, OpenBookQA, ARC-E, ARC-C）。
- **核心 W4A4 MXFP4 结果（Table 1–3, App Table 5–14）**：
  - `LLaMA-2-7B`（Table 6）：FP16 `5.47 / 62.59`；BINT4 `5.94 / 61.30`；MXFP4 RTN `7.08 / 57.26`；QuaRot `13.09 / 50.32`；QuaRot+ `6.29 / 58.35`；SpinQuant `5.99 / 59.24`；**BRQ `5.84 / 61.01`**。
  - `LLaMA-2-70B`（Table 5）：FP16 `3.32 / 69.61`；RTN `4.20 / 66.93`；GPTQ `3.79 / 67.75`；QuaRot+ `3.76 / 68.86`；**BRQ `3.62 / 69.10`**（因显存不足未跑 SpinQuant）。
  - `LLaMA-3-8B`（Table 7）：FP16 `6.14 / 65.85`；BINT4 `7.40 / 63.12`；MXFP4 RTN `8.23 / 60.61`；QuaRot `9.56 / 59.26`；QuaRot+ `7.68 / 61.57`；SpinQuant `7.62 / 61.93`；**BRQ `7.14 / 63.54`**（无训练即收窄与 FP16 差距 `41%` 相对 SpinQuant，且反超 FP16-scale BINT4）。
  - `LLaMA-3.2-1B / 3B`（Table 9–10）：1B SpinQuant `12.72 / 49.09` → BRQ `11.95 / 49.87`（`BRQ_Spin 11.93 / 50.00`）；3B SpinQuant `9.85 / 56.19` → BRQ `9.41 / 56.88`（`BRQ_Spin 9.08 / 57.29`）。
  - `Qwen2.5-7B`（Table 14）：FP16 `7.81 / 64.33`；BINT4 `9.07 / 61.50`；SpinQuant `8.41 / 62.86`；**BRQ `8.34 / 63.41`**。
  - （注：原文 Table 3 中 Qwen2.5-1.5B BRQ Avg 印为 `54.17`，而 Table 2 与 Table 12 均为 `54.83`，存在细微排版笔误。）

### (7) 对方方案的已知局限与盲区
1. **零理论定理与零原生硬件实测**：既无解析界解释 $g=G$ 最优性，又只在 A800 上模拟 MXFP4，缺乏真实 Blackwell/RTX 5090 吞吐及缺失 Decode 数据。
2. **依赖 GPTQ 才反超基线**：未单独披露 `BRQ + RTN` 的真实退化程度，难以直接用于无需 GPTQ 的动态训练或极速 RTN 场景。
3. **局限于单切片 MXFP4（E2M1）**：未意识到 MXFP4 无法 2 片无洞组合出 INT8（我方 `Prop 4-FP4`），且未覆盖确定性整数累加、多精度切换与长程推理。
4. **块内巨型离群值仍未处理**：当块内存在单通道巨型离群值时，局部 32 维随机 Hadamard 仍面临 SignRot 所指的双峰分裂与 `E8M0` 尺度抬升。

### (8) 与我方对应方案的硬核逐维对照
- **极其重要的一手交叉印证（本质重叠 + 关键边界预警）**：
  1. **核心范式直接撞车**：BRQ 的公式 Eq (1)（块对角随机 Hadamard 旋转 $R_{\mathrm{block}} = \mathrm{diag}(R_1,\dots,R_B)$，旋转维度 $g$ 严格对齐 `E8M0` 块大小 $G$）与我方 **`H_128` 块级 Hadamard 对齐 `G=128` `E8M0` 块**在几何结构上**完全同构**（只是 $g=G=32$ 面向 MXFP4 vs $g=G=128$ 面向 AllINT4）。
  2. **BRQ 的机理分析直接解释了我方自己的实验现象**：回看我方 `exp005h_hadamard_wawa_theorem1b_h20.json`（$G=128$ 块量化），在 `Qwen3-8B` 上 **`H_128` 确实比 `H_full` 更优**（`act_rho_mean` `2.6701 vs 2.7560`；INT4 PPL `+5.061% vs +5.405%`；FP4_E2M1 PPL `+6.61% vs +11.70%`）——此前我方仅笼统归因于“清零波峰税”，而 BRQ 揭示了真正的第二重机理：**在块级 `E8M0` PoT 缩放下，$H_{\mathrm{full}}$ 跨块洒水会抬升 >70% 常规块的 PoT 指数，而 $g=G$ 的块级旋转将能量重分配严格关在单一 `E8M0` 块内，避免常规块污染！**
  3. **对方领先我们的地方**：系统横评了 5 种格式（INT4/BINT4/BFP4/MXINT4/MXFP4）× 7 种 PTQ 方法 × 9 款模型（含 70B），并做了旋转维度 $g$ 对齐块大小 $G$ 的直接因果消融（Fig 8）。
  4. **我方领先或具有真实窄增量的地方**：① 给出能量加权波峰因子比特税公式 `Theorem 1B` 与 7nm/45nm 双工艺能效相图（BRQ 无理论也无硬件综合）；② 我方将块级 `H_128` 与**无洞 Radix-16 多切片 + `Q32` 结合律累加**统一，规避了 MXFP4 无法 2 片组合 INT8 的鸽笼死胡同，且已写成真实单遍 SMEM 融合 CUDA 蝶形核（`cuda_fused_fwht128_quant.cu`）。

### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正建议与方向 A 启示
- **判定修正**：主张 `0.3` **铁板维持 `P`**！BRQ（2025-11）已明确发表了“块级 Hadamard 旋转维度 $g$ 对齐 `E8M0` 块大小 $G$ 以消除跨块 PoT 尺度膨胀”的核心洞察，彻底封死了把“块级 `H_128` 配 `E8M0`”单独宣称为新颖点（N）的可能。
- **对方向 A 的可执行启示**：
  - **严格锁定硬件设计不变量 `g_rot == G_e8m0`**：若未来原生整数芯片为兼容 OCP MX 生态而引入 $G=32$ 细粒度 `E8M0` 块，**绝对不能保留 `H_128` 跨 4 个 $G=32$ 块旋转**（否则将重演 BRQ 揭示的 PoT 常规块污染），必须将硬件蝶形级数动态可配为 `H_32`（5 级蝶形）或 `H_128`（7 级蝶形），严格保持 $g_{\mathrm{rot}} = G_{\mathrm{E8M0}}$。
  - **补做 `MXINT4 + BRQ (g=32)` vs `AllINT4 H_128 (g=128)` 的公平同比特对照**：验证在 `E8M0` 纯整数下 $G=32$（`4.25b`）与 $G=128$（`4.0625b`）的精度-带宽-面积 Pareto 拐点。

---

## 5. 论文精读 5：`TORQ`（`arXiv:2605.19561v1`，2026-05，共 17 页，已全本精读 p1–17）

- **文献信息**：Zukang Xu\*, Xing Hu\*, Dawei Yang† (Houmo AI / 后摩智能), *"TORQ: Two-Level Orthogonal Rotation for MXFP4 Quantization"*, `arXiv:2605.19561v1` (19 May 2026).

### (1) 核心问题与适用前提
- **核心问题**：针对 MXFP4（E2M1, $K=32$, `E8M0` 共享指数）激活量化，声称精度退化源自两大结构失衡：① **跨块方差极端失衡**（少数高能量块推高共享指数，致块内 >90% 小值归零）；② **块内码本利用失衡（Codebook Collapse）**（约 50% 的 E2M1 码字范围仅被 10% 数据触发，大量大值码字闲置）。提出免微调双层正交旋转 `TORQ`：$R = R_{\mathrm{inter}} \otimes R_{\mathrm{intra}}$。
- **适用前提**：面向 W4A4 块浮点/块整数 PTQ（主打 MXFP4，Table 5 亦扩展至 MXINT4 与 NVFP4）；依赖 128 条校准文本做离线协方差估计与交替 Givens 旋转构造；推理时需在线执行两次稠密小矩阵乘（$Y=R_{\mathrm{inter}}X, Z=YR_{\mathrm{intra}}$）。

### (2) 数学原理、精确公式/定理与证明深度（含硬核数学审计纠错）
- **双层 Kronecker 正交分解（§4 p4）**：把 $d=BK$ 维激活重排为 $B\times K$（$K=32$），构造 $R = R_{\mathrm{inter}} \otimes R_{\mathrm{intra}}$（$R_{\mathrm{inter}}\in O(B), R_{\mathrm{intra}}\in O(K)$），逆变换离线融合进权重 $W' = W(R_{\mathrm{intra}}^\top \otimes R_{\mathrm{inter}}^\top)$。
- **宏观方差均衡定理（Theorem 4.1 / A.1, p4 & App A.1 p11）**：假设每块 MSE $\phi_b(\sigma^2)$ 为块方差 $\sigma^2$ 的**凸函数**，由 **Schur-Horn 定理**（正交相似变换的对角线恰为被特征值优超的向量集 $\mathcal{D}$）与 **Karamata 不等式**证明：
  $$\min_{R^{(k)}\in O(B)} \sum_{b=1}^B \phi_b\big([R^{(k)}\Sigma_k R^{(k)\top}]_{bb}\big) = \sum_{b=1}^B \phi_b\!\left(\frac{\mathrm{tr}(\Sigma_k)}{B}\right)$$
  当且仅当所有块方差相等时取最小值。App A.2 Eq (11) 还引用渐近量化下界 $D_b \ge \frac{\Delta_{\min}^2}{12}K\cdot\exp(2\mathrm{Var}(\log_2|a_b|))\cdot\exp(D_{\mathrm{KL}}(f_U\|U[L,U]))$。
- **微观码本均衡损失与精确 1D 临界角求解（§4.2 Eqs 4–6, App A.4 Eqs 13–19, App A.5 Eqs 20–23）**：
  定义 $J=8$ 个正码字的经验占有率均衡损失 $L_{\mathrm{code}}(S, R_{\mathrm{intra}}) = \sum_{j=1}^J (\hat{p}_j - 1/J)^2$（Eq 5）。固定 $S$ 后，对贪心选出的不平衡互补列对 $(p,q)$（评分 $H_{k,l}=h_k+h_l+\lambda c_{k,l}$，Eq 23），利用 $r_b|\cos(\varphi_b-\theta)|=d_j$ 枚举所有穿过 MXFP4 决策边界 $d_j$ 的有限临界角集合 $T$，在中点求全局精确最优 Givens 旋转角 $\theta^\star$（无需梯度）。
- **本审计查出的 3 处严重数学/逻辑硬伤**：
  1. **Algorithm 1 第 6 行 Givens 旋转角公式严重错误（p5）**：论文写 $\theta = \frac{1}{2}\arctan\frac{2\sigma_{ij}}{\sigma_{ii}-\sigma_{jj}}$——这恰是 **Jacobi 对角化公式**（令旋转后 $\sigma'_{ij}=0$，**最大化** $|\sigma'_{ii}-\sigma'_{jj}|$，把两个对角元推离均值 $c$ 而非拉向均值 $c$！更致命的是当 $\sigma_{ij}=0$ 而 $\sigma_{ii} > c > \sigma_{jj}$ 时给出 $\theta=0$，死循环一步不动）。真正实现 Schur-Horn 对角均衡应解二次方程令 $\sigma'_{ii}=c$（当 $\sigma_{ij}=0$ 时需非零角 $\cos^2\theta = (c-\sigma_{jj})/(\sigma_{ii}-\sigma_{jj})$）。
  2. **Theorem 4.1 的凸性前提与 BRQ 存在正面张力**：高码率下块 MSE $D_b$ 对方差 $\sigma_b^2$ 是**线性**的（线性函数下 $\sum \sigma_b^2 = \mathrm{tr}(\Sigma)$ 对所有正交阵完全不变），Proposition 4.2 自己也承认 4-bit 下严格凸性只是近似；而在含尖峰离群值时，把高方差块能量跨块均分恰恰会如 BRQ 所证抬升常规块的 `E8M0` 峰值尺度。
  3. **跨位 $R^{(k)}$ 与 Kronecker 单一 $R_{\mathrm{inter}}$ 符号前后矛盾**：Theorem 4.1 和 App A.7 均按列位置 $k=1\dots K$ 分别构建 $K$ 个不同的 $R^{(k)}\in O(B)$，但 §4 与 Algorithm 3 却写成单个共享的 $R_{\mathrm{inter}}\otimes R_{\mathrm{intra}}$。

### (3) 数值格式、编码、尺度与比特开销
- **核心格式**：MXFP4（E2M1，$K=32$，`E8M0` PoT 尺度）；Table 5 同时测试了 **MXINT4**（均匀 INT4 + `E8M0`）与 **NVFP4**。
- **尺度定义疑点**：Eq (1) 写 $s_b = 2^{\lfloor \log_2(\max|z_b|)\rfloor}$（未除 $c_{\max}=6$），而 Algorithm 2 Eq (6) 写 $s_b \leftarrow \mathrm{clip\_to\_pow2}(\max_i|z_{b,i}|/c_{\max})$，且 Algorithm 3 第 15 行写 `Get shared scale s_b (from S)`（疑似使用离线静态激活尺度 $S$ 而非动态块尺度），这极可能是其 RTN 基线在 Table 1 异常崩盘的原因。
- **额外参数开销（App A.7 p16）**：$B=128, K=32$ 时旋转矩阵约 `17k` 参数/层（可忽略）。

### (4) 核心算法、在线/离线开销与复杂度
- **离线校准复杂度（App A.7 p15）**：跨块 $O(TB^2K + B^3K)$，块内 $O(\mathrm{MaxIter}\cdot(TBK + TK^3))$（$T=128$ 条 WikiText2 样本，免反向传播）。
  - 实测校准耗时（Table 8，RTX 5090）：Qwen3-8B `427s`（vs FlatQuant `3247s`, OSTQuant `2786s`）、Qwen3-14B `893s`、Qwen3-32B `1920s`（较 FlatQuant 快 `~10×`，较 OSTQuant 快 `~7×`）。
- **在线推理复杂度与夸大宣称（App A.3 & A.7）**：前向在线必须执行两步稠密旋转 $Y = R_{\mathrm{inter}}X$（$O(B^2K)$）与 $Z = YR_{\mathrm{intra}}$（$O(BK^2)$），合计 **$O(d(B+K))$ 浮点稠密矩阵乘**（与 FlatQuant Kronecker 变换同量级，显著重于 FWHT 与 BRQ）。App A.3 宣称逆变换融合进权重实现“zero overhead during online inference”，**刻意回避了前向旋转的真实在线算力开销**。

### (5) 硬件/内核/系统实现
- **无定制融合 CUDA/Triton 内核描述**：全文未给出任何 CUDA/Triton/RTL 内核设计、SRAM tiling 或与裸 MXFP4/BRQ/QuaRot 的推理延迟对比。
- **唯一实测速度表（Table 7，p8）存在严重审计疑问**：在 RTX 5090 上测 `Qwen3-30B-A3B`（2k 上下文），BF16 占 `56.9 GB`、`63 Toks/s`，TORQ W4A4 占 `15.3 GB`、`220 Toks/s`（`3.5×`）。**审计警示**：单张 RTX 5090 仅 32 GB 显存，`56.9 GB` BF16 必跑在多卡或 CPU offload 上（导致 BF16 基线偏慢），而 `15.3 GB` TORQ 可塞进单卡，因此 `3.5×` 实为跨显存墙收益，完全不能说明 TORQ 在线双层旋转本身的延迟开销。

### (6) 实验规模、模型、基准与精确量化结果（含基线一致性审计）
- **模型规模**：LLaMA3 (8B/70B)、Qwen3 (8B/14B/32B)、Qwen3-30B-A3B (MoE)；WikiText2 PPL、6 项 0-shot QA、MMLU、GSM8K、HumanEval、MathQA。
- **核心报告结果（Table 1, 2, 4–6, App Table 9–13，均不叠加 GPTQ）**：
  - `LLaMA3-8B`：FP16 `6.14 / 73.18`；RTN `354.37 / 32.03`；GPTQ `282.29 / 33.60`；QuaRot `10.16 / 62.13`；OSTQuant `9.29 / 65.92`；FlatQuant `8.92 / 68.34`；BRQ `9.14 / 67.76`；**TORQ `8.57 / 69.32`**。
  - `LLaMA3-70B`：FP16 `2.87 / 79.95`；RTN `3180.43 / 30.92`；QuaRot `15.38 / 62.87`；OSTQuant `6.01 / 73.93`；FlatQuant OOM；**TORQ `3.49 / 76.28`**。
  - `Qwen3-8B`：FP16 `9.00 / 70.43`；RTN `3750.93 / 30.73`；FlatQuant `11.21 / 66.96`；BRQ `13.70 / 64.73`；**TORQ `10.26 / 67.75`**；复杂推理（Table 4）：MMLU `70.82`（FP16 `74.71`）、GSM8K `86.82`（FP16 `88.25`）、HumanEval `61.15`（FP16 `64.63`）。
  - `Qwen3-32B`：FP16 `7.61 / 74.82`；RTN `274.93 / 38.40`；OSTQuant `14.62 / 67.19`；**TORQ `8.43 / 73.63`**。
  - `Qwen3-30B-A3B`（Table 6）：GSM8K FP16 `85.44`、QuaRot `74.18`、OSTQuant `80.28`、**TORQ `83.83`**。
  - 跨格式通用性（Table 5，Qwen3-8B 4 项均分）：`MXFP4` RTN `34.92 → TORQ 71.66`；**`MXINT4` RTN `35.68 → TORQ 70.83`**（仅落后 MXFP4 `0.83 pp`）；`NVFP4` RTN `42.57 → TORQ 72.60`。
- **数据一致性红灯（必须记录）**：
  1. **与 BRQ 论文基线严重矛盾**：同为 LLaMA3-8B MXFP4 RTN，BRQ (`2511.04214` Table 1) 报告 PPL **`8.23`**、GPTQ **`7.68`**，而 TORQ (`2605.19561` Table 1) 竟报告 RTN **`354.37`**、GPTQ **`282.29`**——高出 **43 倍**！表明两篇论文的 MXFP4 量化口径（极可能为动态尺度 vs 静态尺度或 `c_max` 缩放差异）完全不可直接跨表对比。
  2. **论文内部表格自相矛盾**：同为 Qwen3-8B MXFP4，Table 2（p7）中 RTN 的 GSM8K 为 **`48.93`**、TORQ 为 **`85.95`**；而同页下方 Table 5 中 RTN 的 GSM8K 变为 **`35.87`**、TORQ 变为 **`86.82`**（相差 `13.06 pp` 却无任何解释）。

### (7) 对方方案的已知局限与盲区
1. **理论/算法/实验可信度存在明显瑕疵**：Algorithm 1 角度公式错误、Table 1 RTN 基线反常崩盘（PPL 354–3750）、同页 Table 2 vs Table 5 GSM8K 自相矛盾、Table 7 速度对比未控显存墙且缺同基线延迟，**论文尚未经严格同行评审，数据须审慎采信**。
2. **在线浮点稠密矩阵乘开销被低估**：$R_{\mathrm{inter}}\otimes R_{\mathrm{intra}}$ 在线需 $O(d(B+K))$ 浮点乘加，无法用零乘法 FWHT 加速，不兼容纯整数芯片。
3. **作者自承局限（§7 p8）**：微观优化仅对齐一阶对数幅值直方图（忽略峰度/偏度等高阶矩）；块大小固定为 32 无法自适应；未针对超大规模 MoE 专家异质性做专门优化。

### (8) 与我方对应方案的硬核逐维对照
- **对方值得警惕/领先我们的方向**：
  1. **“码本占有率均衡（最大熵几何对齐）”思想极具启发**：即便剔除其基线争议，Table 5 显示同样基于 `E8M0` 的 `MXINT4` 在码本均衡旋转下跃升至 `70.83`（GSM8K `85.12%`），几乎追平 `MXFP4`（`71.66`）和 `NVFP4`（`72.60`）——而且是用**免反向传播的 1D 临界角精确搜索**实现的（比 FlatQuant 快 `~10×`）。
  2. **评测任务覆盖深度推理**：直接测了 Qwen3 系列的 MMLU、GSM8K、HumanEval、MathQA 与 MoE（30B-A3B）。
- **我方显著领先或更扎实的地方**：
  1. **数学与实测自洽度完胜**：我方所有公式、单测与归档 JSON（含 95% 置信区间与负边界）均可一键复现，不存在 Algorithm 1 公式错误或同页数据矛盾；且我方 `H_128` 零乘法、无浮点稠密在线旋转。
  2. **多切片与确定性体系**：TORQ 仅聚焦单切片 4-bit PTQ，缺乏可组合多精度（$S=1\to 2$）、无洞 Radix-16 覆盖 INT8 与 `Q32` 跨硬件确定性。
- **本质重叠**：二者均在探索“正交旋转如何适配 `E8M0` 块缩放格式”；TORQ 的 Kronecker $R_{\mathrm{inter}}\otimes R_{\mathrm{intra}}$ 结构实为 FlatQuant Kronecker 变换的**正交化 + 免反向传播**变体。

### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正建议与方向 A 启示
- **判定修正**：主张 `0.3` **维持 `P`**；同时在引用 `TORQ [2605.19561]` 时务必加注**审计警示**：该预印本虽提出“跨块 Schur-Horn + 块内码本最大熵”的双层思想，但存在 Algorithm 1 旋转角公式错误、MXFP4 RTN 基线与 BRQ 相差 43 倍及同页 GSM8K 数值不一致问题，**不可未经复现直接引用其表格作为硬基线**。
- **对方向 A 的可执行启示**：
  - **可吸收的理论工具（修复后用在我方 INT4 码本）**：App A.4 的“**免梯度有限临界角 1D 精确搜索**”可直接迁移到我方均匀 INT4 格点（决策边界为半整数 $\pm 0.5, \pm 1.5, \dots, \pm 6.5$）上，离线搜索低比特/二进有理数 Givens 组合来最大化 INT4 16 级无洞码本熵（而无需碰 FP16 反向传播）；同时应严格以 BRQ 的常规块 PoT 尺度不膨胀为约束，避免盲目跨块混合。

---

## 6. 全单元总结：对 `CLAIMS_VS_PRIOR_ART.md` 的修正清单与方向 A 路线图

### 6.1 `CLAIMS_VS_PRIOR_ART.md` 第 0.3 项修订建议
- **当前判定**：`P`（先驱已覆盖）。
- **审计后判定**：**维持 `P`（绝不升级，但必须补齐以下 5 条硬核证据与边界修订）**：
  1. **证据口径修正**：将第 0.3 行证据栏的“125B 极差压 125.5×（未入公开归档）”补充/替换为公开可复现证据 `exp005h_hadamard_wawa_theorem1b_h20.json`（Llama-3.1-8B & Qwen3-8B 最坏层 p95 波峰因子税 `+1.94–1.99 bit → +0.29–0.32 bit`）。
  2. **补入 BRQ (`2511.04214`) 的直接结构撞车与交叉印证**：BRQ 已发表“旋转块维度 $g$ 必须等于 `E8M0` 块大小 $G$ 以防跨块 PoT 尺度污染”的规律，既封死“块级 `H_128 + E8M0`”单点新颖性，也恰好解释了我方 `exp005h` 中 `H_128` 在 Qwen3-8B 上优于 `H_full` 的原因。
  3. **补入 SignRot (`2611.16502`) 暴露的盲区**：我方确定性 Sylvester `H_128` + 对称量化在 `down_proj` 巨型离群非零列上必然出现双峰分裂死区。
  4. **补入 FlatQuant (`2410.09426`) 与 OptRot (`2512.24124`) 的精度上界边界**：单切片 W4A4 上静态 `H_128` RTN 远落后于可学仿射变换 FlatQuant；离线 W4A16/W4A8 上落后于无数据 $\ell_4$ 旋转 OptRot。
  5. **补入我方代码 Dogfooding 边界与 TORQ 审计注记**：标明 `cuda_fused_fwht128_quant.cu` 当前为 FP32 SMEM 蝶形 + `E5M3-Ceil` scale（非纯整数 `E8M0`），且 RTL 中尚缺独立 `FWHT128` 综合模块；同时对 `TORQ [2605.19561]` 标明其 Algorithm 1 角度公式错误及与 BRQ 的基线冲突。

### 6.2 对方向 A（下一代原生整数芯片与理论发文）的 4 条可执行建议
1. **架构不变量铁律（来自 BRQ）**：芯片硬件蝶形模块必须严格锁定 **`g_rot == G_e8m0`**（如支持 `G=32/64/128` 可配，则蝶形同步切 5/6/7 级），严禁大尺寸 Hadamard 跨越多个小尺寸 `E8M0` 块。
2. **零指令块级 SignRot 升级（来自 SignRot）**：由于 Sylvester $H_{128}$ 第 0 行全为 $+1$，离线将每 128 通道块内的主导巨型离群通道置换至块内第 0 列（零在线开销），即可在纯整数硬件上消掉该块的巨型离群双峰分裂；并对照“首巨型离群层升级 $S=2$ 双切片（纯对称零开销）”做严格 Pareto 消融。
3. **无数据离线预融合 OptRot（来自 OptRot）**：在离线打包 `Radix-16` 权重前，对可融合的 $R_1, R_{2,l}$ 跑 1000 步纯无数据 $\|\tilde{W}\|_4^4$ 优化，不改动芯片一丝一毫即可免费提升 W4A8/W4A16 精度。
4. **纯整数 `FWHT128` 内核与 RTL 闭环（Dogfooding 清债）**：将 `cuda_fused_fwht128_quant.cu` 从 FP32 SMEM 重写为纯整数定点数蝶形 + 纯位操作 `E8M0` 指数提取（零 `frexpf/ldexpf/float`），并在 `hardware/rtl_int4_datapath/` 补齐可综合 7 级纯整数蝶形 RTL，以真实 ASAP7 7nm 门级网表替换目前的 `0.02–0.04 fJ/MAC` 解析估算。

---

## 7. 横向对比总表（我方方案 + 本单元 5 篇论文 × 核心维度）

| 对比维度 | 我方 `H_128 + E8M0 + Radix-16` | `FlatQuant` (`2410.09426`, ICML'25) | `SignRot` (`2611.16502`, 2026-11) | `OptRot` (`2512.24124`, 2026-01) | `BRQ` (`2511.04214`, 2025-11) | `TORQ` (`2605.19561`, 2026-05) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **核心变换结构** | 块对角固定 Sylvester $H_{128}$（$g=G=128$） | 每层可逆 Kronecker 仿射 $P_1\otimes P_2$ + 逐通道缩放 + 可学裁剪 | 全局 RHT + `down_proj` 列符号翻转 $H\,\mathrm{diag}(n_d)$ | 可融合正交 $R_1, R_{2,l}$（Cayley-SGD）+ 固定在线 $R_3, R_4$ | 块对角随机/优化正交 $R_{\mathrm{block}}$（$g=G=32$） | 双层正交 Kronecker $R_{\mathrm{inter}}\otimes R_{\mathrm{intra}}$（Givens 构造） |
| **目标数值格式** | 无洞 Radix-16 `INT4` 多切片（$S=1,2,\dots$）+ `E8M0`（核内暂用 `E5M3-Ceil`） | W4A4 对称 `INT4`（per-ch/per-tok）+ 非对称 KV4 (`g=128`) | W4 对称 `INT4` + **强制非对称 A4** + 非对称 KV4 | W4/W3 对称 `INT4`（GPTQ `g=256`）；W4A8 RTN 激活（**W4A4 失效**） | OCP `MXFP4`（E2M1, `G=32`, `E8M0` PoT） | OCP `MXFP4`（亦测 `MXINT4`/`NVFP4`, `K=32`, `E8M0`） |
| **理论/证明深度** | `Theorem 1B` 波峰因子比特税公式 + `Prop 4-FP4` + 7nm 能效相图 | 无形式化定理；通道平坦度经验指标 + SVD 求逆稳定 | **极扎实**：Lindeberg/Cramér 非高斯证明 + $\rho_t>1$ 阈值 + App D 无分布范围下界 | **最完整**：RTN/GPTQS 界（Thm 3.1/3.4）+ 原创光滑紧界 Lemma D.1 | 无形式化证明；机制可视化与 $g=G$ 维度消融 | Schur-Horn + Karamata 凸性定理（**但 Alg 1 角度公式有误**） |
| **离线校准开销** | **0（免校准、免数据）** | 128 样本 15 epoch 梯度训练（8B `0.9h`，70B `5.94h`） | **极低**：1 样本单次前向（RTN 7B `3min`/70B `13min`；GPTQ 70B `1.9h`） | **无数据** Cayley-SGD 1000 步（可仅优化 top-50 矩阵）；`OptRot+` 需 Hessian | 免训练随机块 Hadamard + GPTQ；`BRQ_Spin` 需 800 样本 Cayley-Adam | 免反传 128 样本精确角搜索（8B `427s`, 32B `1920s`，比 FlatQuant 快 `~10×`） |
| **在线推理开销** | 块级 7 级 $\pm 1$ 蝶形（零乘法，估算 `0.02–0.04 fJ/MAC`；CUDA 核目前用 FP32 SMEM） | 每层 5 次在线 FP16 Kronecker 乘（`2.61%` FLOPs，3.41 MB） | 在线 FWHT + 1 次符号翻转 + 秩-1 零点修正（但非对称较对称 prefill 慢 `+25.8%`） | $R_1, R_2$ **0 在线开销**；在线 $R_3, R_4$ 同 QuaRot（或纯权重省略） | 在线块 32 旋转，较 QuaRot 降旋转延迟 `~40%`（A800 Prefill 仅 `+1.34%–4.28%`） | 前向需 $O(d(B+K))$ 稠密浮点矩阵乘（逆融合进权重；前向实测开销未披露） |
| **硬件/内核实测** | H20 + 国产芯片 + `cuda_fused_fwht128_quant.cu`（FP32 SMEM）；RTL 缺独立 FWHT | **强**：Triton SRAM 融合核 + CUTLASS + FlashInfer；RTX 3090 BS=64 Prefill `2.30×`/Decode `1.76×`（BS<16 慢于 FP16） | **强**：CUTLASS + FlashInfer + CUDA Graph；RTX 3090 BS=1 E2E `1.65×`（`+0.43%` vs 非对称 QuaRot） | **无**（零内核/延迟实测） | **弱**：A800 上 `microxcaling` 模拟 Prefill；无 Blackwell 原生核、缺失 Decode 表 | **存疑**：仅 RTX 5090 Qwen3-30B-A3B `220 vs 63 tok/s`（跨 32GB 显存墙，无同基线对比） |
| **最大实验规模与代表精度** | 8B H20（`exp005h`）：单切片 W4A4 RTN Llama-3.1-8B PPL `+7.73%`、Qwen3-8B `+5.06%`；64 卡 125B MoE SFT | **671B MoE**；LLaMA-3-70B W4A4 RTN 0-shot `79.01`（仅 `-0.94%`）；Qwen2.5-32B `-0.21%`；DeepSeek-R1 AIME `-6.5pp` | **70B Dense + 30B MoE**；LLaMA3-70B SpinQuant+SignRot WT2 `5.45` / Avg `73.52`（公平消融中纯符号净增 `+0.45 ~ +2.37`） | **最大 8B**；Llama-3.1-8B W4A16 OptRot+ `70.16` (vs FP16 `70.29`)，W4A8 `70.17`；**W4A4 恶化** | **70B Dense**；LLaMA-3-8B MXFP4+GPTQ WT2 `7.14` / Avg `63.54`（碾压 SpinQuant `7.62 / 61.93` 与 QuaRot `9.56`） | **70B Dense + 30B MoE**；LLaMA3-70B WT2 `3.49`/Avg `76.28`；Qwen3-32B `8.43`/`73.63`（**但 RTN 基线反常且表 2/5 矛盾**） |
| **致命局限/盲区** | 单切片 W4A4 精度远弱于 FlatQuant；非零列巨型离群双峰分裂；核内 FP32 未纯整数化 | 强依赖 FP16 在线乘法器与小时级校准；BS<16 解码减速；非确定性 | 仅折单一固定通道、末层动态离群失效；强绑非对称激活增 prefill 开销 | W4A4 权衡崩盘；绑死 GPTQ；无硬件实现与大模型验证 | 无数学定理；依赖 GPTQ；无原生 FP4 硬件与 Decode 数据；块内巨型离群未解 | Alg 1 公式错误；基线与 BRQ 矛盾 43×；同页 GSM8K 自相矛盾；忽视在线稠密矩阵乘成本 |
| **与我方关系与判定影响** | 基线（主张 `0.3` 保持 `P`） | 证明固定 `H_128` 远非单切片 W4A4 精度上限 | 暴露我方对称 `H_128` 双峰分裂盲区；可零成本吸收（置换至第 0 列） | 证明离线可融合 $R_1, R_2$ 可无数据超越固定 Hadamard；可直接叠加进我方 W4A8/W4A16 | **直接结构重叠**（$g=G$ 块旋转配 `E8M0`）；同时印证我方 `H_128` 胜 `H_full` 之机理 | 码本最大熵 1D 精确角搜索可借鉴迁移到 INT4，但原文数据与 Alg 1 不可轻信 |
