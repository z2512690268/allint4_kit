# U16 深度学术精读与先驱对标审计报告：`D.3`（Signed-INT4 训练统一评测 + 零漂移 RLVR vs NVFP4 / Quartet / Fair Cast / BF16+SR / Sampler Replay）

- **任务单元**：`U16_D.3_FP4_Train_and_RL_Mismatch`
- **对应主张编号**：`D.3`（`CLAIMS_VS_PRIOR_ART.md` 原判定：**P**）
- **我方对应稿件与文档**：
  - 论文正文与附录：[main.tex](file:///Users/keyao/.gemini/antigravity/scratch/allint4-conference-hub/05_NeurIPS2027_UnifiedLearning/paper/main.tex)（*Signed-INT4 Training Under Unified Format Evaluation and Associative Integer-Accumulated Zero-Drift RLVR*，NeurIPS 2027 稿，全篇 652 行含全部附录 A–C 已通读核对）
  - 先驱总表上下文：[CLAIMS_VS_PRIOR_ART.md](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/prior_art/CLAIMS_VS_PRIOR_ART.md)（全篇 126 行已通读核对）
- **精读覆盖清单（5/5 全文逐页精读，0 漏读、0 损坏）**：
  1. `2509.25149`（NVIDIA，*Pretraining Large Language Models with NVFP4*，v2，2026-03-04）：共 22 页，已读 `1–22`（正文 + 附录 A–E）
  2. `2505.14669`（Castro, Panferov, Alistarh 等，*Quartet: Native FP4 Training Can Be Optimal for Large Language Models*，v4，2026-01-15）：共 21 页，已读 `1–21`（正文 + 附录 A.1–A.7 + Checklist）
  3. `2610.41073`（Andrew Gao & William Gao，Stanford，*bf16 Rounding Silently Discards Most RL Policy Updates: A Hidden Training-Inference Mismatch and an Unbiased One-Line Fix*，2026-10-29）：共 15 页，已读 `1–15`（正文 + 附录 A–B）
  4. `2611.13545`（Mahdi Nazemi 等，NVIDIA，*Closing the BF16–FP16 Convergence Speed Gap in RL Post-Training with Stochastic Rounding*，2026-11-10）：共 8 页，已读 `1–8`（全文）
  5. `2611.41862`（Milad Aghajohari, Kamran Chitsaz, Aaron Courville 等，Mila，*Sampler Replay: Train The Sampler Not The Trainer in Reinforcement Learning with Verifiable Rewards*，2026-11-30）：共 25 页，已读 `1–25`（正文 + 附录 A–B）

---

## 0. 我方 `D.3` 稿件核心主张与实测边界锚定（审计基线）

为避免对标失焦，先锚定我方 [main.tex](file:///Users/keyao/.gemini/antigravity/scratch/allint4-conference-hub/05_NeurIPS2027_UnifiedLearning/paper/main.tex) 的三块实际内容与自承边界：
1. **理论与梯度分解（Theorem 1 & Sec. 3.2）**：在独立同分布高斯 $X_1,\dots,X_G\sim\mathcal{N}(0,1)$（$G\ge 2$）与实现最大值 $M=\max_{i\le G}|X_i|$ 截断 $A=cM$ 下给出精确 SR/RTN MSE 闭式积分（Eq. 1，Table 1）：理想无尺度误差下 $G=128$ 各自最优截断 $c^*$ 时，INT4 在 SR 下领先 FP4 E2M1 $+0.3879\text{ dB}$，但在 RTN 下落后 $-0.0245\text{ dB}$；而在我方**实际执行的反向 $G=128, c=1.0$ SR** 条件下，理论（$-0.5816\text{ dB}$）与 Qwen3-4B 13 层 91 张量实测（$-0.444\text{ dB}$，Table 5）均为 **FP4 优于 INT4**。
2. **SFT 统一 4 格式交叉评测与因果缩放（Sec. 3.1，Tables 2, 7, 8）**：Qwen3-4B-Instruct-2507 全参 SFT（仅 **400 步 / 409,600 tokens**，3 种子），加上 12 跑严格因果每 token 缩放 + 滞后 EMA 掩码复现（GSM8K、公开 BBH 27 任务、内部 Fresh-OOD）与 201.4M 从头预训练（仅 **4.10M tokens = 0.020 tok/param**，单种子）。所有 AllINT4 训练均为 **H20 软件伪量化**（步延迟 $5.35\text{–}6.02\times$、能耗 $4.08\text{–}5.15\times$）。其中 `NVFP4-E4M3+SR` 基线明确为**仅格式 1D 弱基线（省略 RHT 与 2D 权重块）**。
3. **结合律整数累加零漂移 RLVR（Theorem 2 & Sec. 3.3，Tables 3, 6）**：采用与 SFT 不同的双射 Radix-16（body/KV 8-bit $q_{\max}=127$，head 12-bit $q_{\max}=2047$）+ Q20 RMSNorm + Q30 Softmax + FP64 整数点积。实测为 **16 步单种子 GRPO（16 题 $\times 4 \times 64 = 4,096$ tokens）** 4 阶段 post-softmax `torch.multinomial` 审计：`full_direct_i8_i12`（慢 $8.7\times$）与 `full_stack_bij_r16`（慢 $34.3\times$）实现 **0/4,096 比特差**，而 $B=1$ 单序列 BF16 仍有 **99.8%（4,088/4,096）** 缓存漂移；但整数化代价为相对 BF16 出现 **$6.10\%$（250/4,096）无限 post-top-p KL**，且反向仍用 BF16/FP32 平滑代理（Theorem 2(a) 多卡归约未实测），同时 `shape_inv_bf16`（FP64 累加 BF16）以几乎相同耗时（966 s vs 981 s）同样实现 0/4,096 漂移且 Top-1 一致率高达 $98.5\%$（对比整数 $96.0\%$）。

---

## 1. 论文一：`2509.25149` — *Pretraining Large Language Models with NVFP4*（NVIDIA，2026）

### (1) 核心问题与适用前提
- **核心问题**：如何使 4-bit 微缩放浮点格式 **NVFP4** 在**百亿参数、十万亿 token（10T tokens）**级超长程预训练中保持数值稳定，并使最终验证损失与下游基准逼近 FP8 基线，同时量化其相对 OCP 标准 MXFP4 的样本效率优势（Sec. 1, pp. 1–2）。
- **适用前提**：
  - 硬件端需 NVIDIA Blackwell 5 代 Tensor Cores 原生支持块缩放 E2M1 GEMM 及硬件随机舍入（SR）（Sec. 2, Table 1, p. 3）；
  - **非全网络 4-bit**：严格保留约 $15\text{–}16\%$ 敏感线性层（主要位于网络末端）、全部 Attention（Softmax、$QK^\top$、$PV$）、Embedding、输出头 `lm_head`、RMSNorm、非线性激活、FP32 主权重/梯度累加/优化器状态及 BF16 张量并行归约（Sec. 4.1, p. 7）。

### (2) 数学原理、精确公式/定理与证明深度
- **证明深度**：纯工程与经验配方报告，**无任何形式化定理或收敛性证明**。核心为两级缩放公式、RHT 正交恒等式及 MXFP4 尺度动态范围退化分析：
  - **全局张量级 FP32 编码/解码尺度**（App. B.1, Eq. 1, p. 16）：
    $$s_{\text{enc}} = \frac{6 \cdot 448}{\text{amax}_x}, \quad s_{\text{dec}} = \frac{1}{s_{\text{enc}}}, \quad \text{amax}_x = \max_i |x_i|$$
    其中 $6$ 与 $448$ 分别为 E2M1 和 E4M3 最大可表示幅值。
  - **局部块级 E4M3 尺度与编解码一致校正**（App. B.2, Eqs. 2–3, p. 16）：
    $$s_{\text{dec},b} = \frac{\text{amax}_b}{6}, \quad s_{\text{dec},b,\text{e4m3}} = \mathrm{e4m3}(s_{\text{dec},b} \cdot s_{\text{enc}}), \quad s_{\text{enc},b} = \frac{1}{\mathrm{fp32}(s_{\text{dec},b,\text{e4m3}})\cdot s_{\text{dec}}}$$
    采用向偶数舍入（RNE），并强制以量化后解码尺度的倒数作为实际编码尺度以保证 $s_{\text{enc},b}\cdot s_{\text{dec}}\cdot s_{\text{dec},b,\text{e4m3}} \approx 1$。
  - **元素量化与 Tensor Core 分块点积**（App. B.3, Eqs. 4–5, p. 16）：
    $$\hat{x}_i = q(x_i \cdot s_{\text{enc},b}), \quad \text{Partial} = s^x_{\text{dec},b,\text{e4m3}}\cdot s^y_{\text{dec},b,\text{e4m3}} \sum_{k\in b} (x_k \cdot y_k)$$
    GEMM 结束后再乘全局 $s^x_{\text{dec}}\cdot s^y_{\text{dec}}$。
  - **随机哈达玛变换（RHT）正交抵消**（App. C, Eq. 6, p. 17）：$H = S_d H_d$（$S_d$ 为随机 $\pm 1$ 对角阵，$H_d = \frac{1}{\sqrt{2}}H_2\otimes H_{d/2}$），$C = (AH)(H^T B) = AB$。
  - **MXFP4 幂次尺度退化分析**（App. B.4, p. 17）：若块极值 $\text{amax}=3+\delta$，UE8M0 向上取整至 $1$ 后缩放极值落回 $3$，浪费 E2M1 的 $\pm 4, \pm 6$ 四个码点，可用动态范围由 $\log_2(6/0.5)=3.58\text{ binades}$ 缩水近 1 个 binade 至 $2.58\text{ binades}$。

### (3) 数值格式、编码、尺度与比特开销
- **元素格式**：FP4 E2M1（$\pm\{0, 0.5, 1, 1.5, 2, 3, 4, 6\}$）。
- **两级微缩放比特开销**：
  - 激活与梯度（1D $1\times 16$ 块 + E4M3 块尺度 + 全局 FP32 尺度）：$4 + 8/16 = \mathbf{4.50\text{ bits/elem}}$（块内最大元素即 $6.25\%$ 数值获得近 FP8 精度，Sec. 2, p. 2）。
  - 权重（2D $16\times 16$ 块 + E4M3 块尺度 + 全局 FP32 尺度）：存储开销仅 $4 + 8/256 = \mathbf{4.03125\text{ bits/elem}}$，送入 Tensor Core 时复制展开至每个 $1\times 16$ 块（Sec. 4.3, p. 8）。
  - 对比 MXFP4（1D $1\times 32$ 块 + UE8M0 尺度，$2^{-127}\text{–}2^{127}$）：$4.25\text{ bits/elem}$。

### (4) 核心算法、在线/离线开销与复杂度
- **四支柱训练配方**（Sec. 4, pp. 6–9, Fig. 4–5）：
  1. **敏感层保留高精度**：12B 保留前 2 块 + 后 8 块（占线性层 16%）为 BF16（Fig. 4 显示仅保留后 4 块亦稳定；App. E.2 Fig. 9 显示 1.2B 仅保留前 4 块仍发散，末端层 Wgrad 量化误差最大是发散主因）。
  2. **定向 RHT（仅用于 Wgrad）**：$16\times 16$ 块 RHT（单固定随机符号向量全训共享，App. E.4.3 Fig. 13 证明 12B 上无随机符号会退化、每步换随机种子无额外收益；App. E.4.2 Fig. 12 证明 12B 上 $d=16$ 优于 $d=4$ 且近 $d=128$），**仅施于 Wgrad 双输入**（App. E.4.1 Fig. 11 证明施于 Fprop 或 Dgrad 反而恶化 1.2B 验证损失）。
  3. **权重 2D $16\times 16$ 一致量化**：消除前向按行、反向转置按列缩放导致的 $w_{\text{fprop}}\ne w_{\text{bprop}}$ 链式法则违背（Sec. 4.3 & App. E.5 Fig. 14 证明权重不一致远比激活不一致致命）。
  4. **定向随机舍入（仅用于梯度）**：12B 需对 Dgrad 与 Wgrad 两个梯度输入均启用 SR；对权重/激活启用 SR 反而导致 1.2B 发散（App. E.3 Fig. 10）。
  5. **退火期高精度切换（App. D, Fig. 7, pp. 17–18）**：在 8.2T tokens（后 18%）切回 BF16 可完全抹平相对 FP8 的 $1.5\%$ 损失差；仅前向切回 BF16（仅占总算力约 $6\%$）即可将误差从 $1.5\%$ 压至 $0.5\%$，而仅反向切回 BF16 **毫无改善**（直接反驳 Chmiel et al. 2025）。
- **在线开销**：全局 `amax` 引入**额外一次显存遍历**（App. B.1, p. 16）；$d\times d$ 分块 RHT 增加 $mkd$ 次乘加与 $d^2$ 次读（$d=16$ 时为访存受限，可融合，App. C, p. 17）。

### (5) 硬件/内核/系统实现
- **硬件支持**：Blackwell Tensor Core 理论算力相对 BF16 达 **$4\times$（GB200） / $6\times$（GB300）**，相对 FP8 达 $2\times / 3\times$（Table 1, p. 3），硬件支持 FP4 RNE/SR 转换与块缩放 FP32 累加。
- **软件栈**：已合入 NVIDIA Transformer Engine（p. 1, p. 10）。
- **关键实测缺失**：论文在 Sec. 1（p. 2）坦承只聚焦算法而非系统优化，**通篇未报告任何实测吞吐（tokens/s）、MFU、墙钟加速比或功耗数据**。

### (6) 实验规模、模型、基准与精确量化结果
- **12B 混合 Mamba-Transformer（Nemotron-Nano-12B-v2 架构，62 块，$d=5120$，seq 8192，bs 736，10T tokens，WSD LR $4.5\times 10^{-4}\to 4.5\times 10^{-6}$）**（Sec. 3, App. A.1）：
  - 验证损失相对 FP8 稳定期 $<1\%$，退火末期略超 $1.5\%$（Fig. 2, p. 4）。
  - Table 2（p. 5，**全部在 BF16 评测**）：General **69.82 vs 68.99**（MMLU 76.57 vs 77.36，MMLU-Pro 5-shot **62.58 vs 62.62**，AGIEval CoT 70.31 vs 67.01）；Math **86.88 vs 86.20**（GSM8K CoT **92.27 vs 89.08**，MATH 81.48 vs 83.32）；Multilingual **80.24 vs 77.93**（MGSM 85.53 vs 81.87）；Commonsense 76.75 vs 77.29；Code 56.67 vs 59.52（HumanEval+ 57.43 vs 59.93，MBPP+ 55.91 vs 59.11）。
- **8B 混合模型（52 块，$d=4096$，1T–1.5T tokens，NVFP4 vs MXFP4 vs BF16）**（Sec. 5, Fig. 6, p. 9）：NVFP4 相对 BF16 损失差约 $1.5\%$，MXFP4 约 $2.5\%$；MXFP4 需多训 **36% tokens（1.36T vs 1.0T）** 才能追平 NVFP4 最终验证损失。
- **1.2B Transformer（20 块，1T tokens）**（App. A.3, E）：系统验证逐组件叠加与消融（Figs. 8–14）。

### (7) 对方方案的已知局限与盲区
1. **无真实系统吞吐/墙钟评测**：虽标榜 Blackwell，但未给出端到端加速与全局 `amax` 额外 HBM 往返的真实代价。
2. **仅做 BF16 评测（Table 2 注明 `Evaluations are done in BF16`）**：完全未做原生 NVFP4 部署评测与跨格式交叉评测，遮蔽了部署位宽与训练质量的混淆。
3. **全局 per-tensor `amax` 的因果泄漏盲区**：App. B.1 仅将全张量 `amax` 视为显存往返问题，未分析 teacher-forced 评测下的 MatX 式未来 token 泄漏。
4. **E4M3 尺度下溢盲区**：E4M3 最小正规/次正规动态范围窄（我方 Table 4 实测其在反向 $dY$ 上有 $6.129\%$ 次正规与 $3.676\%$ 归零下溢），NVFP4 实际上是靠“末端 15–16% 线性层回退 BF16 + Wgrad RHT”兜底而非根治尺度动态范围。
5. **未涉及 INT4 对比、SFT、MoE 或 RLVR 场景**。

### (8) 与我方 `D.3` 方案的硬核逐维对照
- **对方碾压/领先我方之处**：
  1. **训练规模差距超 7 个数量级**：对方完成 **12B / 10T tokens** 工业级预训练（及 8B/1T、1.2B/1T），我方仅 **4B / 409.6K tokens SFT** + **201M / 4.10M tokens（0.020 tok/param）** 玩具级从头预训练。
  2. **原生硬件与生态**：对方依托 Blackwell 硬件与 Transformer Engine；我方纯软件伪量化慢 $5.35\text{–}6.02\times$。
  3. **我方对比基线存在严重不公平（`V` 隐患）**：我方 `main.tex` Table 2 中的 `NVFP4-E4M3+SR` **刻意省略了 RHT、2D 权重缩放和末端高精度层**（仅跑 format-only 1D），而 `2509.25149` Fig. 4 与 App. E.1–E.5 明确证明缺这三项中的任何一项都会导致严重退化甚至发散！因此我方 SFT 中“AllINT4 优于 NVFP4”的结论**不能推及完整 NVFP4 配方**（我方正文虽诚实标注了 format-only，但仍属偏弱基线）。
- **我方领先或真实窄增量**：
  1. **数值诊断深度**：我方 Theorem 1 给出了截断感知实现最大值 SR/RTN 闭式理论（对方无理论），且 Table 4 定量测出 NVFP4-E4M3 块尺度在 $dY$ 上的 **$3.676\%$ 归零下溢**（对比我方相对 E5M3 的 $0.353\%$ 下限触发）。
  2. **评测方法学**：对方 App. D 实质上使用了“末期切高精度”（即 Ramp）且 Table 2 全用 BF16 评测，从未区分 Native vs Iso-4bit vs BF16-Recovery；我方 4 格式交叉评测 + 严格因果每 token 缩放（0/512 未来泄漏）确实补上了对方盲区。
- **本质重叠**：RHT 抑离群值、前向 RTN + 反向梯度 SR、末期升精度（Ramp vs App. D switching）、全模型敏感部件保留高精度（Embedding/Norm/Attention/FP32 优化器）。

### (9) `CLAIMS_VS_PRIOR_ART.md` 判定修正与方向 A 启示
- **判定修正**：D.3 中关于“Signed-INT4 训练胜过 NVFP4”的部分应从笼统的 `P` 明确降级/标注为 **`P / U / V`**（基线省略 RHT+2D 权重+敏感层构成 `V`，409K SFT/4.1M 预训练+无内核构成 `U`）；但“统一 4 格式交叉评测解耦 + 因果每 token 缩放 + E4M3 梯度尺度归零下溢诊断”作为窄方法学/诊断补充保留。
- **方向 A 启示**：
  1. **2D 权重块一致性（$16\times 16$ 或 $128\times 128$）与 Wgrad 定向小块 RHT** 是 10T 规模 4-bit 训练不崩的硬条件，下一代纯整数芯片必须从硬件指令/数据流层面支持 **2D 权重共享尺度（消除前反向转置不一致）** 与 **融合块哈达玛**。
  2. **E5M3 / E8M0 尺度动态范围 > E4M3** 是整数/自定义微缩放对抗 NVFP4 的真实物理抓手——可在硬件上用比 E4M3 更宽的指数域（如 E5M3/UE8M0）规避反向梯度 $3.676\%$ 归零下溢，同时结合 `2509.25149` App. B.4 警示：若用纯 2 的幂次 `E8M0`，4-bit 单片会损失近 1 个 binade，故要么用带尾数尺度（E5M3）要么用多片位平面合成。

---

## 2. 论文二：`2505.14669` — *Quartet: Native FP4 Training Can Be Optimal for Large Language Models*（ISTA / ETH / Red Hat，v4，2026）

### (1) 核心问题与适用前提
- **核心问题**：如何实现**所有线性层全部 3 个 GEMM（Fprop、Dgrad、Wgrad）无回退地原生运行于 MXFP4**，并通过低精度缩放律与 Blackwell 极致内核（QuTLASS）证明：在固定算力与数据预算下，MXFP4 训练可以在**精度–墙钟速度帕累托前沿上击败 FP8**（即“compute-optimal”）（Sec. 1–2, pp. 1–2）。
- **适用前提**：面向 Llama 类架构从头预训练（C4），强绑定 NVIDIA Blackwell 架构 `tcgen05.mma` 指令（MXFP4 是截至论文发表时 Blackwell 上唯一同时支持前反向全部布局的微缩放 4-bit 格式，Sec. 3, p. 4）；Attention、Norms、Embedding、优化器状态/主权重仍保持 FP32/BF16。

### (2) 数学原理、精确公式/定理与证明深度
- **证明深度**：无形式化数学定理（Checklist Q3 明确填 `[NA]`，p. 20），核心为**双效率缩放律建模**与**旋转后梯度幅值失配度分析**：
  - **前反向解耦缩放律**（Sec. 4.1, Eq. 1, p. 4）：
    $$L(N, D, P_{\text{forward}}, P_{\text{backward}}) = \left(\frac{A}{(N\cdot \mathrm{eff}_N(P_{\text{forward}}))^\alpha} + \frac{B}{(D\cdot \mathrm{eff}_D(P_{\text{backward}}))^\beta}\right)^\gamma + E$$
    其中 $\mathrm{eff}_N \in (0,1]$ 刻画前向量化对有效参数量的折扣，$\mathrm{eff}_D \in (0,1]$ 刻画反向量化对有效数据量的折扣。在 30M–200M、$D/N \in [25, 800]$ 网格上对 BF16/FP8 拟合基线参数（Table 6, p. 17）：$A=1.52\times 10^5, \alpha=0.589, B=5.25\times 10^5, \beta=0.544, E=1.35, \gamma=0.274$（拟合误差 $1.65\times 10^{-6}$，优于 Hoffmann $\gamma=1$ 的 $6.40\times 10^{-6}$ 与 Kaplan $\beta=1$ 的 $8.65\times 10^{-6}$，Fig. 6）。
  - **算力预算替换公式**（Sec. 4.2, p. 6）：$\mathrm{Loss}(N_{\max}\cdot\mathrm{sp}_{\text{fw}}, D_{\max}\cdot\mathrm{sp}_{\text{tr}}/\mathrm{sp}_{\text{fw}}, P_{\text{fwd}}, P_{\text{bwd}})$，其中 $\mathrm{sp}_{\text{tr}}$ 为 $\mathrm{sp}_{\text{fw}}$（权 $1/3$）与 $\mathrm{sp}_{\text{bw}}$（权 $2/3$）的调和平均（Table 1, p. 6）。
  - **梯度幅值失配度（Projection Magnitude Misalignment）**（Sec. 4.3, p. 7）：引用 Vargaftik et al. (DRIVE/EDEN)，随机哈达玛旋转后 RTN 方向无偏但幅值有偏，无偏化需乘逐组因子 $S := \frac{\langle X, X\rangle}{\langle H_b(X,\xi), \mathrm{RTN}(H_b(X,\xi))\rangle}$；因 MXFP4 粗粒度幂次尺度无法直接实现该重缩放，作者用 $1 - \mathbb{E}[1/S]$ 度量不同量化器的误差–偏差权衡。
  - **v4 关键结论反转（Table 2 & Footnote 2, p. 7）**：
    - SR AbsMax：$\mathrm{eff}_N=0.42$，高斯 MSE $=2.77\times 10^{-2}$，$\mathrm{eff}_D^*=0.88$，失配 $=0$；
    - **RTN AbsMax**：$\mathrm{eff}_N=0.59$，MSE $=1.37\times 10^{-2}$，**$\mathrm{eff}_D^*=0.93$**，失配 $=9.3\times 10^{-3}$；
    - **QuEST（Hadamard+RMSE）**：**$\mathrm{eff}_N=0.64$**，MSE $=1.32\times 10^{-2}$，$\mathrm{eff}_D^*=0.83$，失配 $=1.3\times 10^{-2}$。
    - **Footnote 2 罕见坦诚纠错**：v1 曾因 RTN 反向实现 bug 误得出“反向必须用 SR”，v4 修复 bug 后**撤回原结论**，发现在其实验范围内 **RTN AbsMax 反向数据效率（0.93）反而高于 SR（0.88）**（尽管随训练变长二者差距缩小，Fig. 2c）。

### (3) 数值格式、编码、尺度与比特开销
- **格式**：标准 OCP **MXFP4**（E2M1 + 1D $1\times 32$ 共享 8-bit UE8M0 幂次尺度），存储开销 **$4.25\text{ bits/elem}$**。
- **额外中间状态**：前向 QuEST 生成 1-bit 截断信任掩码 $M_x, M_w$ 存入 `ctx` 供反向屏蔽饱和区梯度（Algorithm 1, p. 16）。

### (4) 核心算法、在线/离线开销与复杂度
- **Algorithm 1（p. 16）与 Fig. 3（p. 8）**：
  - **前向**：固定 $g=32$ 块哈达玛 $H_{32}(X), H_{32}(W)$ $\to$ QuEST（RMSE 最优截断）量化为 MXFP4 并输出信任掩码 $M_x, M_w$ $\to$ MXFP4 GEMM。
  - **反向**：对 $(dy, W_q^\top)$ 及 $(dy^\top, X_q^\top)$ 施加同随机种子 $\xi$ 的块随机哈达玛 $H_{b32}(\cdot,\xi)$ $\to$ 乘 $3/4$ 范围匹配因子（Tseng et al. [47]）后做 **RTN** 量化至 MXFP4 $\to$ MXFP4 GEMM $\to$ 乘 $16/9$ 补偿并施加 $M_x, M_w$ $\to$ 逆哈达玛 $H_{32}^{-1}$。
- **复杂度与开销**：额外增加 2 次 $g=32$ 块哈达玛/逆变换，理论 $O(g\log g)$；实际直接作为 $32\times 32$ 小 GEMM 融合进量化 kernel（Sec. 4.4, pp. 8–9）。

### (5) 硬件/内核/系统实现
- **开源库 `QuTLASS`**（CUTLASS 3.9 + 自研 Triton 尺度重排内核，Sec. 4.4 & App. A.4 Fig. 7）：
  - **Stage 1（融合量化内核）**：$128\times 32$ 线程块分块执行 $32\times 32$ 哈达玛 GEMM 至 SMEM，定制 CUTLASS epilogue 在寄存器文件（RF）中直接调用 Blackwell 原生 FP32$\to$FP4 PTX 降精度指令、计算 $1\times 32$ E8M0 尺度与 QuEST 掩码并宽向量写回 GMEM。
  - **Stage 2（专用块缩放 GEMM）**：调用 Blackwell `tcgen05.mma` 硬件块缩放指令，辅以 Triton 内核将尺度矩阵重排至硬件要求布局。
- **真实 Blackwell（RTX 5090）实测加速**（bs=64, seq=512，Fig. 4a–b, p. 9–10）：
  - 跨 800M / 7B / 52B 形状整块加速：前向最高 **$2.0\times$ vs CUTLASS MXFP8**（**$4.0\times$ vs BF16**），反向最高 **$1.5\times$ vs FP8**（**$2.6\times$ vs BF16**），整体训练最高 **$1.6\times$ vs FP8**（**$2.9\times$ vs BF16**）。
  - 7B 端到端 Prefill（seq=256，Fig. 8, p. 18）：bs=128 时达 **$1.41\times$ vs FP8**。

### (6) 实验规模、模型、基准与精确量化结果
- **缩放律预训练网格**（8×H100，总计约 6,000 GPU-hours，App. A.7）：Llama-2 30M/50M/100M/200M 非嵌入参数，$D/N\in\{25,50,100,200,400,800\}$，C4 验证损失。
- **30M 全 4-bit 基线横评**（Table 3, p. 10）：
  - **Quartet**：25×→400× 验证损失 $3.49 \to 3.38 \to 3.29 \to 3.24 \to \mathbf{3.20}$，$\mathrm{eff}_N=\mathbf{0.65}, \mathrm{eff}_D=\mathbf{0.95}$；
  - LUQ-INT4：$3.73 \to 3.40$（$\mathrm{eff}_N=0.49, \mathrm{eff}_D=0.15$，Quartet 省约 15% 参数与 $5\times$ 数据）；
  - LUQ-FP4：$4.81 \to 4.80$（$0.01 / 0.07$）；
  - Jetfire-FP4（$6.58$）、HALO-FP4（$5.38$）、LSS-INT4（4 个比例中 3 个 NaN）：均不稳定。
- **中大规模下游与稳定性验证**：100M–1.6B（$D/N=100$）在 HellaSwag/WinoGrande/ARC-Easy 上精度与 C4 损失严格一致（Fig. 5, p. 10）；7B 在 C4 上训练至 10B tokens 稳定跟踪 FP8（Fig. 4c, p. 9）；7B MXFP4 PTQ 对比（Table 7, p. 18）：C4 PPL BF16 16.40、QuaRot+GPTQ 18.19、Quartet 17.77。
- **算力最优相图**（Fig. 1b–c, p. 5）：在 RTX 5090 实测加速下，Llama-3、Qwen2.5、Gemma-3 等大参数大语料模型落入 `FP4:FP4` 最优区。

### (7) 对方方案的已知局限与盲区
1. **缩放律外推跨度过大**：核心拟合仅在 30M–200M 小模型完成却外推至 100B+；7B 仅跑 10B tokens（$D/N \approx 1.43\times$），远未触及 NVFP4 揭示的多万亿 token 退火发散区。
2. **RTN vs SR 结论与 NVIDIA 12B/10T 直接矛盾**：Quartet v4 得出反向 RTN 胜过 SR（$\mathrm{eff}_D$ 0.93 vs 0.88），但 NVIDIA `2509.25149` 在 12B/10T 上实证移除梯度 SR 会显著恶化/发散——说明小模型短周期的幅值失配结论未必推广到超长程低 LR 训练。
3. **无现代 INT4 对标与无后训练评测**：仅对比 2023 年前的 LUQ-INT4 和易 NaN 的 LSS-INT4；无 SFT、无跨格式评测、无 RLVR。
4. **未测多卡分布式通信开销**（Sec. 6, p. 10 明确承认）。

### (8) 与我方 `D.3` 方案的硬核逐维对照
- **对方碾压/领先我方之处**：
  1. **真硬件内核与真实加速**：QuTLASS 在 Blackwell 上实现 $1.6\times$ vs FP8 / $2.9\times$ vs BF16 真实训练加速与 $1.41\times$ 7B 端到端 prefill 加速；我方全部 SFT 为 $5.35\text{–}6.02\times$ 慢的伪量化。
  2. **双效率缩放律框架（$\mathrm{eff}_N, \mathrm{eff}_D$）**：系统解耦了前向压缩损失与反向梯度偏差，在 30M–1.6B + 7B/10B 规模上验证了 compute-optimal 边界，远超我方 201M/4.1M 预训练检查。
  3. **全线性层无回退 4-bit**：Quartet 所有线性层均走 MXFP4（无需像我方 SFT 那样将 12.5% 热通道升至 2-slice、将 `lm_head` 升至 3-slice）。
- **我方领先或真实窄增量**：
  1. **精确截断感知 SR/RTN 交叉解析定理（Theorem 1）**：Quartet 仅做经验高斯 MSE 数值表（Table 2），未导出实现最大值截断感知的 INT4 vs FP4 精确解析交叉点（$G=128$ SR INT4 胜 $+0.388\text{ dB}$ vs RTN FP4 胜 $-0.025\text{ dB}$）。
  2. **SFT 4 格式交叉评测与因果每 token 缩放**：Quartet 仅测 C4 预训练损失与少量零样本，未研究适应性位宽课程（Ramp vs Static）的评测策略混淆及未来 token 缩放泄漏。
  3. **反向重尾梯度与 `lm_head` 消融**：我方在 Qwen3-4B 上定量揭示了 `lm_head` 反向 $b=1$ 退化及剥离 $-e_y/N$ 的抵消放大（$4.43\times$，$dW$ 误差反升至 $16.43\%$），这是 Quartet 未触及的 SFT 细节。
- **本质重叠**：块哈达玛变换抑离群值、前向截断 RTN + 反向随机化哈达玛、误差–无偏权衡分析。

### (9) `CLAIMS_VS_PRIOR_ART.md` 判定修正与方向 A 启示
- **判定修正**：进一步坐实 D.3 训练部分为 **`P / U / V`**——未与 Quartet（及其开源 QuTLASS）在同等比特/算力预算下实测对比，且我方缺融合真内核（`U`）。
- **方向 A 启示**：
  1. **引入 Quartet 的 $(\mathrm{eff}_N, \mathrm{eff}_D)$ 评测范式**：下一代原生整数芯片/算法发文切忌只报单点 NLL，必须拟合前反向双效率缩放律 + 真实芯片/RTL 吞吐模型，画出纯 INT4 位平面超越 FP8/MXFP4 的“算力最优相图”。
  2. **融合块哈达玛 + 原地缩放打包为硬件原语**：Quartet 的性能核心在于把 $32\times 32$ 哈达玛直接融合进 GEMM/epilogue 的 SMEM/RF 流水；我方方向 A 芯片（ISCA/MICRO）可将 $H_{32}/H_{128}$ 蝶形单元直接前置在 INT4 PE 阵列的输入缓存旁路，消除显存二次往返。

---

## 3. 论文三：`2610.41073` — *bf16 Rounding Silently Discards Most RL Policy Updates: A Hidden Training-Inference Mismatch and an Unbiased One-Line Fix*（Stanford，2026）

### (1) 核心问题与适用前提
- **核心问题**：揭示当前全部主流 LLM RL 框架（verl、TRL、OpenRLHF、slime、prime-rl、AReaL）中一个**被完全忽视的隐藏训推失配**：优化器维护 FP32 主权重 $\theta_t$，推理引擎（vLLM/SGLang）服务由向最近舍入（RN）导出的 BF16 副本 $q_t = R(\theta_t)$。在 RLVR 典型低学习率（$\eta \approx 10^{-6}$）下，绝大多数单步权重更新小于 BF16 半个 ULP（$|w|/256$），被 RN 静默丢弃——导致每步仅 **$0.4\text{–}0.5\%$** 的服务权重真正变化，采样策略落后优化器 **50–150 步**；而所有现有失配监控（$\pi_{\text{trainer}}/\pi_{\text{sampler}}$、TIS、IcePop、bf16-autocast）都位于同一 RN 导出之后，对此**完全失明**（Sec. 1–4, pp. 1–4）。
- **适用前提**：低学习率全参数 RLVR（对高 LR 任务或单独服务且 LR 高 $10\times$ 的 LoRA 适配器影响显著减弱，Sec. 5 & 8, pp. 5, 12）。

### (2) 数学原理、精确公式/定理与证明深度
- **证明深度**：无形式化收敛定理，但**机制数学刻画极其精准**（Sec. 2–5, pp. 3–5）：
  - **可见比率 vs 隐藏比率分离**（Eqs. 3–4, p. 3）：
    $$\rho_{\text{loss}}(y) = \frac{\pi_{\text{trainer}}(y)}{\pi_{\text{sampler}}(y)} \approx 1 \quad (\text{可见比率，二者均为 } q_t \text{ 的函数}), \qquad \rho(y) = \frac{\pi_{\theta_t}(y)}{\pi_{q_t}(y)} \quad (\text{隐藏比率，从未被框架计算})$$
    实测 Qwen3-1.7B 上 $|\log \rho_{\text{loss}}|\approx 0.01$，但隐藏的 $|\log \rho|$ 膨胀至 **$0.10\text{–}0.45$/token**（Fig. 4c, p. 4），2,000-token 任务上的逐 token 有效样本量 $\mathrm{ESS}=(\sum_i \rho(y_i))^2/\sum_i \rho(y_i)^2$（Eq. 5）跌至 **$0.2\text{–}0.35$**！
  - **BF16 死区与滞后周期**（Sec. 3, pp. 3–4）：BF16 含 7 位尾数，$u(w)=2^{\lfloor\log_2|w|\rfloor-7}\approx |w|/128$，死区 $|\Delta|<u/2\approx |w|/256$，穿越周期 $\tau\approx u/(2|\bar{\Delta}|)\approx 50\text{–}200$ 步（LR 衰减时 $\tau\to\infty$，采样器彻底冻结）。
  - **误差反馈（Error Feedback / 一阶 $\Sigma\Delta$ 调制器）望远镜界**（Eq. 6, p. 5）：
    $$q_t = \mathrm{round}(\theta_t + r_{t-1}), \quad r_t = \theta_t + r_{t-1} - q_t, \quad \sum_{s\le t}(q_s - \theta_s) = r_{-1} - r_t \implies \left|\sum_{s\le t}(q_s-\theta_s)\right| \le u$$
  - **非线性网络下的严格界定**（Sec. 5, p. 5）：明确指出 $\mathbb{E}[q]=\theta \not\Rightarrow \mathbb{E}[\pi_q]=\pi_\theta$；在 RN 下，一阶项 $\nabla\pi\cdot(q-\theta)$ 跨 50–150 步同号相干累加；在 SR 下，一阶项期望归零，仅剩二阶 Jensen 项 $\frac{1}{2}\mathrm{tr}(H\Sigma)$（$\Sigma\preceq (u^2/4)I$）。

### (3) 数值格式、编码、尺度与比特开销
- FP32 主权重 $\to$ BF16 导出副本：
  - **SR 导出（`sr_cast_bf16`）**：向 FP32 比特模式加 16 位均匀随机比特后截断，**零额外显存**。
  - **EF 导出（`ef_cast_bf16`）**：每参数维护 1 份 FP32 残差（1.7B 占 6.9 GB）。
  - **显式 EMA 导出变体**（Sec. 7.5, p. 10）：$m_t = (1-\alpha)m_{t-1}+\alpha\theta_t$ 后再做无偏导出，将隐式滞后转化为可控正则项（滞后约 $1/\alpha$ 步）。

### (4) 核心算法、在线/离线开销与复杂度
- **Fair Cast 算法（两半缺一不可，Table 1, p. 6）**：
  1. 在权重导出处用无偏规则（SR 或 EF）替代 RN；
  2. **在精确的服务副本 $q_t$ 上计算训练损失前向**，通过 STE 回传梯度给 $\theta_t$。
  - **关键消融（Table 1）**：仅做无偏导出而不在 $q_t$ 上训前向会**灾难性崩溃**（EF 4/4 长跑跌至 **0.00**；SR 在 Qwen3-0.6B GSM8K 跌至 0.13、MATH 跌至 0.002），因为导出抖动进入了 $\rho_{\text{loss}}$！反之仅在 $q_t$ 上训但用 RN 导出则毫无变化。
- **在线开销（Sec. 7.7, p. 11）**：Qwen3-1.7B（H100）单次全量导出 RN 4.3 ms、**SR 位操作内核 21.7 ms**、EF 37.2 ms（朴素 7 步 SR 136.6 ms），相对 31–130 s 的 RL 步长开销 **$<0.1\%$**，FLOPs 完全不变。唯一系统代价是每步变化权重比例从 $0.4\text{–}0.5\%$ 升至 $2\text{–}15\%$，使 TRL 稀疏增量同步（delta-sync）压缩率降低 $5\text{–}30\times$（Sec. 9, p. 12）。

### (5) 硬件/内核/系统实现
- 单卡 H100 同机共置 vLLM（sleep mode，BF16 采样器）+ Hugging Face 训练器（lag=1），提供位操作融合 SR 内核与开源代码（`github.com/andrewgcodes/faircast`）。

### (6) 实验规模、模型、基准与精确量化结果
- **模型与优化器**：Qwen3-0.6B / 1.7B / 4B、OLMoE-1B-7B、Qwen2.5-1.5B-Instruct；AdamW（$\eta=10^{-6}$）与 Muon（$\eta=10^{-6}$）；GRPO 截断策略梯度（group=8，24 题/步，150–500 步，响应上限 2,048–6,144 tokens）。
- **25 组匹配种子对总结果**（Table 2, p. 7）：Fair Cast 领先 $>1$ 分 18 组、持平 6 组、落后 1 组（list functions），**均值增益 $+6.1$ 分**：
  - **Zebra puzzles（1.7B）**：Fair Cast **$0.57\pm 0.16$**（3/4 跑达 0.62–0.70 紧贴 FP32 oracle 0.69）vs RN 崩溃至 **$0.33\pm 0.10$**（$+24$ 分，且 DAPO 截断惩罚仍无法救活 RN，仅 0.45）；
  - **Knights-and-knaves**：0.6B $0.967$ vs $0.865$（$+10.2$）；1.7B AdamW $0.996$ vs $0.959$（$+3.7$）；**1.7B Muon**（逐元素更新近均匀，RN 前 20 步几乎冻结）**$0.988\pm 0.003$ vs $0.907\pm 0.016$**（$+8.2$，15 个检查点全胜）；
  - **数学与代码**：0.6B GSM8K（3 种子）$0.764$ vs $0.713$（$+5.1$）、MATH L3–5 $0.533$ vs $0.506$（$+2.7$）；1.7B MBPP+（去重 224 题，4 种子）$0.618$ vs $0.595$（$+2.3$）；1.7B MATH 余弦检查点迁移至 AIME24 **$0.204$ vs $0.152$**、AMC23 **$0.548$ vs $0.495$**、MATH-500 **$0.790$ vs $0.754$**（Sec. 7.6, p. 11）。
- **“保存的检查点不是训练出的模型”重大发现**（Sec. 7.4, Table 3, Fig. 8, p. 10）：RN 下保存的 FP32 主权重在 HumanEval+ 上比其自身 BF16 服务副本**低达 50 分**（9.1% vs 59.8%）；将 RN 主权重导出为 FP16 暴跌至 **16.5%**（BF16 为 58.5%，FP8-via-FP16 仅 28.1%），而 Fair Cast 主权重在 BF16/FP16/FP8 下全部稳定在 **61.0–64.6%**！
- **隐式正则显式化**（Sec. 7.5, Fig. 9, pp. 10–11）：list functions 上无滞后 Fair Cast 过早退化为纯答案输出（0.523 vs RN 0.668），加显式 EMA 导出（$\alpha=0.05$）后两粒种子达 **0.707 / 0.709** 反超 RN。

### (7) 对方方案的已知局限与盲区
1. 最大模型仅 4B、单卡同机，且多组为单种子（512 题 SE 约 3 分，128 题约 6 分，Sec. 9, p. 12）。
2. 无法先验判定哪些任务需要显式 EMA 滞后正则。
3. 仅解决“导出舍入隐藏滞后”，**不解决内核级可见失配**（需与 TIS 或批不变核组合），也未涉及 INT4/INT8/KV4 量化采样器。

### (8) 与我方 `D.3` 方案的硬核逐维对照
- **对方直击我方致命盲区（碾压维度）**：
  1. **揭穿我方 RLVR 的隐藏死区危机**：我方 D.3 的 Theorem 2(b) 明确要求前向重放采用 **确定性 RTN**（`"uses deterministic RTN (no SR or batch-dependent masks)"`）将权重映射到对称 8-bit 整数网格（$q_{\max}=127$）。按 `2610.41073` 的死区公式，我方每行均匀 INT8 权重的半步死区为 $\Delta/2 = \|W_{\text{row}}\|_\infty / 254$——对大权重与 BF16 的 $|w|/256$ 相当，但对**中位与小幅值权重比 BF16 严酷一个数量级以上**（例如 $\|W\|_\infty=0.25$ 时死区约 $10^{-3}$，是 $\eta=10^{-6}$ 的 $1000\times$）！我方仅跑 **16 步 GRPO**，根本看不到 50–150 步后的灾难性权重粘滞与检查点漂移，却宣称解决了 RLVR 漂移。
  2. **真 RLVR 学习曲线 vs 16 步诊断**：对方在 25 组 150–500 步完整 RLVR 曲线上证明了 $+6.1$ 分增益与 $<0.1\%$ 极低开销；我方 16 步仅做健全性检查且慢 $8.7\text{–}34.3\times$。
- **我方领先或真实窄增量**：
  1. **补齐可见比率的真正零漂移**：Fair Cast 只消除隐藏比率 $\rho=\pi_\theta/\pi_q$，并不消除 vLLM vs HF 内核差异及 KV-cache 预填充/解码非结合律导致的可见比率 $\rho_{\text{loss}}$（在 BF16 下我方实测即使 $B=1$ 单序列仍有 99.8% 缓存漂移）；我方 Theorem 2(b) 与 4 阶段 `torch.multinomial` 审计精准定位了这一层误差。
  2. **两者逻辑解耦、天然互补**：在每步优化器更新后执行一次 Fair Cast（SR/EF 导出至整数位平面 $Q_w$），**并在该步内的采样器与训练器前向复用同一冻结快照 $Q_w$**，即可同时满足“无隐藏滞后（Fair Cast）”与“同快照内 0 比特漂移（我方 Theorem 2(b)）”！
- **本质重叠**：均聚焦 RLVR 中采样器与训练器数值失配；但切入的失配层几乎**逻辑独立、可解耦叠加**（隐藏权重导出死区 vs 同快照算术非结合律）。

### (9) `CLAIMS_VS_PRIOR_ART.md` 判定修正与方向 A 启示
- **判定修正**：D.3 的 RLVR 部分必须标注 **`P / U`** 并明确追加**适用域警告**——“纯确定性 RTN 整数快照在低 LR 长程 RLVR 中必然遭遇比 BF16 更严重的权重粘滞，必须配对步级 SR/EF 导出（Fair Cast / BF16+SR）才能成立”。
- **方向 A 启示**：下一代纯整数芯片若要承载 RLVR 后训练，**硬件级随机舍入（SR）与残差累加（EF）导出指令**是刚需，且必须在“优化器步末导出一次 $\to$ 采样与训练共享该确定性整数位平面快照”的架构下与整数精确结合律协同工作。

---

## 4. 论文四：`2611.13545` — *Closing the BF16–FP16 Convergence Speed Gap in RL Post-Training with Stochastic Rounding*（NVIDIA，2026）

### (1) 核心问题与适用前提
- **核心问题**：即便在**彻底消除训推数值失配（100% 逐比特一致 log-probabilities）**的受控条件下，标准 BF16 混合精度在 RLVR 低学习率（$\eta=10^{-6}$）下仍比 FP16 收敛慢。论文定位其根因是**权重粘滞（Weight Sticking）**，并证明在 FP32 影子权重 $\to$ BF16 转换处引入**随机舍入（BF16+SR）**即可完全追平 FP16 收敛速度，同时避免 FP16 动态范围溢出/loss scaling 跳步与单纯提高 BF16 LR 带来的高参考模型 KL 漂移（Sec. 1, pp. 1–2）。
- **适用前提**：大规模分布式 RLVR（1.5B–30B-A3B MoE 及初步 397B-A17B MoE），使用 FP32 影子权重、低学习率（$\sim 10^{-6}$）及 Dr. GRPO 算法。

### (2) 数学原理、精确公式/定理与证明深度
- **证明深度**：无形式化收敛定理；以 4 个清晰公式刻画粘滞误差取消机制（Sec. 2, Eqs. 1–4, pp. 2–3）：
  - **RN 粘滞判据**（Eqs. 1–2）：$|u| < \mathrm{ULP}(w_0)/2 \implies Q^{\text{RN}}(w_0+u) = Q^{\text{RN}}(w_0)$。因 BF16 仅 7 位尾数而 FP16 有 10 位，BF16 的 ULP 是 FP16 的 **$8\times$**，需 $8\times$ 净更新才跳变。
  - **系统性更新抵消误差**（Eq. 3）：$e^{\text{RN}}(w_0+u) = Q^{\text{RN}}(w_0+u) - (w_0+u) = -u$（RN 误差精确抵消优化器更新）。
  - **SR 无偏期望**（Eq. 4）：以 $(w-w^-)/(w^+-w^-)$ 概率舍入至 $w^+$，保证 $\mathbb{E}[Q^{\text{SR}}(w_0+u)\mid w_0+u] = w_0+u$，以零均值高方差取代系统性抵消。

### (3) 数值格式、编码、尺度与比特开销
- **数据流精度分配**（Sec. 3.1, p. 4）：Attention 累加、RMSNorm、log-softmax、优化器状态、梯度 all-reduce 全用 **FP32**；MatMuls（权重/激活/梯度）、Attention 输出、残差加用 **BF16**（或 FP16）。
- **尾数位宽扫描实验**（Fig. 4a, p. 5）：固定 BF16 的 8 位指数，模拟 $m\in\{8,9,10\}$ 位尾数，每加 1 位尾数收敛即提速，$m=10$ 紧贴原生 FP16——直接排除了指数差异，锁定尾数位宽为因果根源。
- **额外存储开销**：**0 字节**（无需残差或额外张量）。

### (4) 核心算法、在线/离线开销与复杂度
- **极简最优配方（Sec. 3.2, p. 6）**：
  - 每次优化器更新后，对 FP32 影子权重执行 **1 次 SR 量化至 BF16**，并将该单一实现复用于下一优化器步之前**采样端与训练端的全部前向传播**；其余一切转换维持 RN。
  - **关键消融**：每次前向重采 SR 与每步采一次效果完全一致；对反向权重或梯度加 SR 无额外加速；**仅在采样端（rollout）加 SR 失败**（平均奖励停滞在远低于 FP16 处）——与 Fair Cast (`2610.41073`) 独立相互印证！
- **编译器排雷发现（Sec. 3.2, Fig. 2, p. 4）**：Qi et al. (2025) 报告的 BF16 RLVR 奖励崩溃实际由 **vLLM 的 TorchInductor 编译优化**引起（vLLM 0.12–0.17 均复现，含 DeepSeek-R1-1.5B 与 Qwen3-1.7B）；关掉该选项即可根除崩溃，端到端步时仅增 **$<2\%$**。

### (5) 硬件/内核/系统实现
- **大规模工业级集群栈**（Sec. 3.1, p. 4）：`verl` + vLLM 0.12 + Hugging Face Transformers，Dr. GRPO（$\epsilon_{\text{lo}}=0.2, \epsilon_{\text{hi}}=0.28$, dual-clip $c=3.0$，常 token 预算归一化），响应上限 8,192 tokens，每 RL 迭代 512 题 $\times 8 = 4,096$ 条轨迹（4 个 mini-batch $\to$ 4 次优化器步）。
- **逐比特训推一致受控平台**：集成 Thinking Machines Lab 批不变内核（He 2025）并对齐采样/训练数值，在 **64× NVIDIA H100** 上跑受控一致对比；主规模扩展跑在 **64× NVIDIA B200** 上。

### (6) 实验规模、模型、基准与精确量化结果
- **模型规模**：DeepSeek-R1-Distill-Qwen-1.5B（MATH-1460）、Qwen3-1.7B、DeepSeek-R1-Distill-Qwen-14B（MATH-1460 & DAPO-Math-17k）、**Qwen3-30B-A3B MoE**（MATH-1460），以及初步 **Qwen3.5-397B-A17B**（Agentic SWE 任务中 FP16 即使 loss scale 降至 1,024 仍频繁溢出跳步；异步最大 4 步滞后 RLVR 下 SR 同时加速 BF16 与 MXFP8，Sec. 4, pp. 6–7）。
- **权重粘滞精确统计**（Table 1, p. 5，DeepSeek-R1-1.5B，$\eta=10^{-6}$）：Transformer 块权重中位幅值 $2.5\times 10^{-2}$（25%/75% 分位 $1.2\times 10^{-2} / 4.5\times 10^{-2}$），中位处半 ULP 为 $6.1\times 10^{-5}$（BF16）vs $7.6\times 10^{-6}$（FP16）。首轮 4 个优化器步后仍粘滞在初值的权重比例：**BF16 为 99.42% / 99.23% / 98.93% / 98.84%**（仅 1.16% 移动）vs **FP16 为 95.35% / 93.86% / 91.51% / 90.79%**（9.21% 移动，约 **$8\times$**）。
- **收敛与 KL 漂移**（Figs. 1, 3, 5, 7）：在 1.5B、14B（MATH/DAPO）与 30B-A3B（MATH）4 条曲线上，BF16+SR 与 FP16 奖励曲线几乎完全重合，AIME 2024/2025（mean@32）同步提速；提高 BF16 LR 至 $2\times 10^{-6}$ 虽追平奖励速度，但在 reward $>0.7$ 区间相对参考模型的 k3 KL 漂移达 FP16 的 **$\sim 1.5\times$**，而 BF16+SR 贴近 FP16（Fig. 7, p. 7）。

### (7) 对方方案的已知局限与盲区
1. 仅 8 页短文，全部实验为单种子曲线，未给出 AIME 精确终值表与统计置信区间。
2. Qwen3-30B-A3B 上出现未解释的异常现象：BF16+SR 响应长度比 BF16 和 FP16 **短约 25%**（Fig. 6, pp. 5, 7）。
3. 尚未系统研究 4-bit/8-bit 低比特 RLVR（仅一句提及 397B-A17B 上 MXFP8 初步有效并留待未来工作，p. 7）。
4. 仅讨论 BF16/FP16 权重导出，未解决量化采样器（如 W4A8/KV4）带来的严重结构性训推失配。

### (8) 与我方 `D.3` 方案的硬核逐维对照
- **对方碾压/领先我方之处**：
  1. **工业级规模与受控奇偶实验平台**：**64× H100/B200**、最高 **30B-A3B（及 397B-A17B 预研）**、8,192 长上下文、150–500 RL 迭代（600–2,000 优化器步）并直接内置 Thinking Machines 批不变内核实现 **BF16/FP16 逐比特训推一致**——这直接说明“逐比特一致 RLVR 平台”在工业界浮点侧（H100/B200 verl）已可实用落地！
  2. **彻底瓦解“比特一致即可解决 RLVR 数值瓶颈”的朴素叙事**：论文 Fig. 3 用铁证表明，即使 log-prob 100% 逐比特一致，低尾数精度下的权重粘滞依然拖慢收敛——且 Sec. 4 明确预警：“**在尾数比 BF16 更少的低比特格式上，权重粘滞将进一步恶化**”，直接点名了我方 INT4/INT8 确定性 RTN RLVR 方案的阿喀琉斯之踵！
- **我方领先或真实窄增量**：
  1. **不依赖 FP32 累加/浮点批不变内核的纯整数位平面构造**：NVIDIA 的逐比特一致依赖浮点批不变内核（He 2025）且保留了 FP32 Attention/RMSNorm/Softmax；我方 Theorem 2(b) 证明并实测了纯整数 Q20 RMSNorm + Q30 Softmax + 8-bit KV + Radix-16 位平面同样可达 0/4,096 漂移（包括 $B=1$ 预填充/解码缓存一致与 4 阶段 post-softmax 审计）。
  2. **兼容融合路径清晰**：NVIDIA 结论“每步优化器后做一次 SR 并冻结用于该步全部前向”与我方同快照确定性定理**零冲突**，是修补我方 D.3 RLVR 架构的现成钥匙。
- **本质重叠**：均聚焦 RLVR 中的数值精度与逐比特一致问题，但一方攻克**跨步低精度权重更新粘滞**，一方攻克**步内前向重放非结合律**。

### (9) `CLAIMS_VS_PRIOR_ART.md` 判定修正与方向 A 启示
- **判定修正**：强化对 D.3 RLVR 子项降级为 **`P / U`** 的必要性——工业界已在 64×H100 上用浮点批不变核跑通了 1.5B–30B 逐比特一致 RLVR，且证明仅靠步内比特一致远远不够。
- **方向 A 启示**：论文 Sec. 4 明确指出“尾数更少的加速器格式（如 MXFP8/INT4）会遭遇更严重的 RLVR 权重粘滞”。对于方向 A 的原生整数芯片，**“步末硬件 SR 导出至整数位平面 + 步内全整数结合律零漂移执行”**可构成一条同时击败“浮点非结合律”与“低比特权重粘滞”的统一硬件–算法叙事，前提是必须跑通 150–500 步真 RLVR 曲线（绝不能停留在 16 步）。

---

## 5. 论文五：`2611.41862` — *Sampler Replay: Train The Sampler Not The Trainer in Reinforcement Learning with Verifiable Rewards*（Mila / UdeM，2026）

### (1) 核心问题与适用前提
- **核心问题**：打破现有 RLVR 训推失配（TIM）研究的底层范式。现有方案把**训练器 $\pi$** 视为优化目标、把量化/异步**采样器 $\mu$** 视为有偏离策略数据源（试图用高方差 TIS/MIS/IcePop 修正，或强行让训练器与采样器算术逐比特一致）。本文提出**范式翻转：“训练采样器，而非训练器”**——部署时真正使用的是采样器 $\mu$，训练器仅应作为逼近不可微采样器真实梯度 $\nabla_\phi \log\mu$ 的代理；通过在训练器前向中**强制重放采样器的隐藏状态、Logits 与 MoE 路由决策（Sampler Replay）**，并结合激活空间信任加权（ATW），在严重量化（W4A8 + INT4 KV）、权重扰动与 64 步数据陈旧性下实现稳定高效 RLVR（Sec. 1–3, pp. 1–5）。
- **适用前提**：分离式采样/训练 RLVR 架构（如 `verl` = vLLM + FSDP），节点具备充足本地内存（`/dev/shm`）或高速本地 NVMe 磁盘以流式暂存每步数百 GiB 隐藏状态（目前单节点、每采样器副本单卡，暂未支持 TP 采样器与多机重放，App. A.1, p. 18）。

### (2) 数学原理、精确公式/定理与证明深度
- **证明深度**：含 **1 条完整代数定理证明** + 逐层梯度雅可比分解分析（Sec. 3.1 & 5, pp. 4–5, 10）：
  - **Theorem 1（Score Centering 等价于采样器 Logits 重放，pp. 4–5，证明完整严谨）**：
    令 $p=\mathrm{softmax}(z_{\text{trainer}}), q=\mathrm{softmax}(z_{\text{sampler}})$，证明全词表 Score Centering 损失
    $$L_{\text{SC}} = -A\left(\log p_y - \sum_{v\in V} q_v \log p_v\right)$$
    与通过 STE 重放采样器 Logits $\tilde{z} = z_{\text{trainer}} + \mathrm{sg}(z_{\text{sampler}} - z_{\text{trainer}})$ 的策略梯度损失 $L_{\text{replay}} = -A\log\mathrm{softmax}(\tilde{z})_y$ 具有**完全相同的梯度**：
    $$\nabla_{z_{\text{trainer}}} L_{\text{SC}} = \nabla_{z_{\text{trainer}}} L_{\text{replay}} = -A(e_y - q)$$
    由此将 Keep Sampling Mask、Rollout Router Replay (R3) 与 Score Centering 统一收编为 Sampler Replay 的特例！
  - **逐层隐藏状态重放与梯度对齐推导**（Sec. 5, Eqs. 9–14, p. 10）：
    - 重放递推（Eq. 10）：$\tilde{h}_i = \pi_i(\tilde{h}_{i-1}) + \mathrm{sg}(h_i^\mu - \pi_i(\tilde{h}_{i-1}))$。
    - 梯度近似（Eq. 11–13）：目标梯度 $g_i^\mu = J_i^\mu(h_{i-1}^\mu)^\top \delta_i^\mu$，重放估计 $g_i^{\text{replay}} = J_i^\pi(h_{i-1}^\mu)^\top \delta_i^{\text{replay}}$。
    - **输出头精确性**（Eq. 14）：同时重放 Logits 与最终层输入 $h_{T-1}^\mu$ 时，输出头梯度**严格精确** $g_T^{\text{replay}} = g_T^\mu = -A(e_y - q)(h_{T-1}^\mu)^\top$；对浅层则阻断了前向失配逐层累积（Fig. 9 实证第 0 层梯度余弦相似度从 SC 的 0.43 / SC+TIS 的 0.37 跃升至 **0.76**，范数比 0.97 vs 0.65）。
  - **激活信任加权（ATW）**（Sec. 3.2, Eqs. 6–8, p. 5）：
    $$d_t = \max_{i\in T}\left(1 - \cos(h_{i,t}^\mu, h_{i,t}^\pi)\right), \quad w_t = \max\left(0, 1 - \frac{d_t}{\tau}\right)$$
    $$\hat{g}_\mu = \mathbb{E}_{x\sim D, y\sim\mu}\left[\sum_{t=1}^{|y|} A_t w_t \nabla_\theta \log \pi_\theta^{\text{replay}}(y_t\mid x, y_{<t})\right]$$
    App. A.4 与 Fig. 14（pp. 19–20）证明 TIS 与 Replay/SC 存在结构冲突（重放 logits 后 $p/q\approx 1$ 失效，不重放则概率失真），且 ATW 权重与 TIS $\min(p/q,2)$ 的 Spearman 相关性仅 **$-0.05$**（被 ATW 置零的 token 中有 $80.5\%$ 拿到 $\ge 1$ 的 IS 权重）。

### (3) 数值格式、编码、尺度与比特开销
- **训练器**：全 **BF16**（FSDP）。
- **量化采样器配置**（Sec. 6.2, p. 12 & App. B Tables 1–9）：
  - **W8A8**：对称 RTN INT8 权重（每输出通道 1 尺度）+ INT8 激活（每 token 1 尺度）；
  - **W4A8**：对称 RTN **INT4 权重（group-128 每输出通道）** + INT8 激活（每 token）；
  - **INT4 KV Cache**：打包仿射 INT4（每 token-head 一组 FP16 scale + offset）+ QuaRot post-RoPE 哈达玛旋转 Q/K（自研 CUDA 内核在 H100/A100 上达 BF16 注意力约 **$2\times$ 输出吞吐**）。
- **重放状态编码**：BF16 残差流（每解码层输入 + 最终归一化输出）。当采样器与训练器共享未量化 `lm_head` 时，仅需重放最终归一化隐藏状态（Qwen3-4B 上 **5 KiB/token**），比存全词表 logits（297 KiB/token）**省 $59\times$**，采样 token KL 误差底噪 $<5\times 10^{-8}$（Sec. 6.1, p. 12）。

### (4) 核心算法、在线/离线开销与复杂度
- **流式双缓冲架构**（Sec. 6.1 & App. A.1, Fig. 11, pp. 17–18）：复用 vLLM 为 EAGLE-3 投机解码提供的辅助隐藏状态钩子（兼容 CUDA Graph）；GPU 上预分配 A/B 双缓冲，一边生成填充、一边异步落盘至 `/dev/shm` 或本地 NVMe；FSDP 训练 microbatch $i$ 时在独立 CUDA 流预取 microbatch $i+1$，支持梯度检查点重计算时恢复同一状态。
- **实测 I/O 与时间开销**：
  - 4×H100 上 Qwen3-4B 256 条 $\times 4,096$ tokens 生成 **197 GiB/步**，8,192 tokens 达 **370–387 GiB/步**；磁盘方案与内存方案每步差距 **$<1$ 秒**；
  - 单卡 H100 Countdown 记录并重放 12.1 GB 隐藏状态总计仅增 **0.76 秒**；Sokoban 24 小时 4×H100 墙钟曲线与 Score Centering 几乎无额外墙钟开销（Fig. 12, p. 18）。

### (5) 硬件/内核/系统实现
- `verl`（vLLM + PyTorch FSDP），4×H100，含自研打包旋转 INT4 KV 注意力 CUDA 内核（$2\times$ 吞吐），开源代码 `github.com/chandar-lab/Sampler-Replay`。

### (6) 实验规模、模型、基准与精确量化结果（全部 3 种子均值 $\pm$ SE）
- **Qwen3-0.6B Countdown（3,000 步）**（Fig. 2, p. 6）：INT8（W+A+KV）与固定权重噪声 $\Delta\theta\sim\mathcal{N}(0,0.05^2)$ 下，Replay 与 Replay+ATW 稳定领跑，SC 在噪声下卡死在 0.65。
- **Qwen3-0.6B-Base GSM8K（1,000 步，INT4 KV）**（Figs. 2, 13）：SC 与 SC+TIS 迅速崩溃，**Sampler Replay 稳定升至 ~0.60**（纯 Logits 重放/精确 SC 仅 ~0.40，top-128 SC 仅 ~0.24）。
- **Qwen3-4B-Base DAPO-Math-17k（500 步，16,384 上下文，W4A8+INT4 KV 与 W8A8+INT4 KV）**（Fig. 3, p. 7）：**Sampler Replay + ATW（$\tau=0.3$）** 在训练奖励、AIME 2024（avg@32）与 AIME 2025（avg@32）全面夺冠；SC+TIS 在两组设置均劣于 SC。
- **Qwen3-4B-Instruct-2507 Sokoban（600 步，8,192 上下文，W8A8+INT4 KV）**（Fig. 4 & 12, pp. 8, 18）：第 600 步验证 avg@8：**Replay+ATW 达 55.9% vs SC 45.6%**（$+10.3$ 分），稳定逼近未量化 BF16 TIS 基线。
- **Qwen3-30B-A3B-Base MoE INTELLECT-2 Math（800 步，W8A8+INT4 KV）**（Fig. 5, p. 7）：Replay+ATW（含 R3）稳定追平 SC 峰值，SC+TIS 彻底停滞。
- **64 步数据陈旧性**（Fig. 6, p. 8）：Qwen3-0.6B Countdown 与 Qwen3.5-0.8B-Base GSM8K（采样器每 64 步同步一次），纯 Replay 与纯 SC 全挂，**GSM8K 上唯独 Replay+ATW（$\tau=10^{-3}$）成功收敛**。
- **对比 KL 正则（Thinking Machines StableReinforce）**（Sec. 4.7, Fig. 8, pp. 9–10）：REINFORCE+KL 全部崩溃，SC+KL 在权重扰动下崩溃，GSM8K 经 $\beta$ 搜索后仍低于 Sampler Replay。

### (7) 对方方案的已知局限与盲区
1. **ATW 缺乏理论根基且超参 $\tau$ 极度敏感**（Sec. 8, p. 13；App. B Tables 1–9）：不同任务的最优 $\tau$ 跨越 **4 个数量级**（$10^{-4}, 10^{-3}, 0.1, 0.3, 1.0$），且在 SGD 陈旧性实验中可能存在“等效降学习率”混淆（Sec. 4.5, p. 8）。
2. **海量 I/O 与存储压力**：4B 模型每步即达 197–387 GiB，扩展到 70B/400B 多机张量并行时单节点磁盘/内存带宽将面临严峻瓶颈（且尚未实现 TP 采样器与多机支持）。
3. **权重同步仍用对称 RTN**（Sec. 6.2, p. 12）：未结合 Fair Cast / BF16+SR，因此在低 LR 量化同步时仍受权重粘滞制约。
4. **强依赖 BF16 训练器**：假设存在高精度 BF16 训练端以提供平滑反向雅可比，不适用于纯整数硬件栈。
5. **未测试异步 rollout 中途权重更新（PipelineRL 场景）**（Sec. 8, p. 13）。

### (8) 与我方 `D.3` 方案的硬核逐维对照
- **对方碾压/领先我方之处**：
  1. **问题解决维度与实用性完胜**：Sampler Replay 直接在**真实高吞吐量化采样器（W4A8 + 旋转 INT4 KV，$2\times$ 注意力吞吐）**、**16K 上下文**、**30B MoE** 以及 **64 步异步陈旧性**下以**近零墙钟开销**跑通 500–3,000 步 RLVR 并在 AIME24/25、Sokoban 上实打实涨点（55.9% vs 45.6%）。反观我方 RLVR 仅跑 16 步 / 64 tokens、慢 $8.7\text{–}34.3\times$、完全无法解决异步陈旧性，且牺牲了 $6.10\%$ 无限 post-top-p KL 的保真度。
  2. **理论优雅度**：对方 Theorem 1 一举将 Score Centering、R3、Keep Sampling Mask 统一为 STE 前向重放框架，并给出输出头精确梯度等式（Eq. 14），具有极强的范式统摄力。
- **我方领先或真实窄增量**：
  1. **零额外数百 GiB 状态存储/I/O 与端到端硬件可复现性**：Sampler Replay 需要每步暂存 197–387 GiB 隐藏状态且无法保证跨 batch/KV 形态的比特级可审计复现；我方走的是“原生算术零漂移（0 存储开销、0/4,096 比特差）”，若配合未来原生纯整数硬件，不需要任何 BF16 训练器或 387 GiB 状态回放。
  2. **4 阶段 post-softmax `torch.multinomial` 与单序列缓存漂移诊断**：我方定量分离了 $B=1$ 单序列下依然存在的 99.8% 缓存漂移，并揭示了后处理算子（$z/T$ vs $z\cdot(1/T)$）即使在 logits 逐比特相同时也会翻转 `top-p` 支撑集，这一层数值细节在 Sampler Replay 中未涉及（对方所有实验 `temperature=1.0, no top-p/top-k`，App. B Tables 1–9）。
- **本质重叠**：二者目标同为解决低比特 RLVR 的训推失配，但技术路线截然相反——对方是“**拥抱异构量化失配，用 STE 状态重放让训练器迁就采样器**”，我方是“**用结合律整数算术彻底消灭同快照前向失配**”。

### (9) `CLAIMS_VS_PRIOR_ART.md` 判定修正与方向 A 启示
- **判定修正**：D.3 的 RLVR 方案在面对 `2611.41862`（Sampler Replay）后，**绝不能再以“解决 RLVR 训推失配的通用算法优势”立论**——在现役 GPU 异构训练/推理栈上，Sampler Replay（+ Fair Cast SR 导出）已从系统效率和异步鲁棒性上形成代际压制。D.3 的 RLVR 必须降级/精准定性为 **`P / U`**，窄价值严格收缩为“**同快照 4 阶段 post-softmax 比特级审计诊断 + 面向无浮点硬件（方向 A）的纯整数位平面零漂移参考证明**”。
- **方向 A 启示**：在原生纯整数芯片上，因为推理端与训练端天然共享**同一套精确结合律 INT4 位平面算术引擎**，采样器 $\mu$ 与训练器 $\pi$ 在同步场景下无需 387 GiB 隐藏状态落盘即可原生对齐；但在**多步异步陈旧性（staleness）**场景下，整数结合律同样束手无策——方向 A 若要支撑大规模异步 RLVR，应直接吸收 Sampler Replay 的 **ATW 激活信任加权**或将其与位平面快照版本号结合。

---

## 6. 对 `CLAIMS_VS_PRIOR_ART.md` 中 `D.3` 的判定修正建议汇总

原总表将 `D.3` 笼统标为单一的 **`P`**，掩盖了**弱基线（`V`）**、**极短训+无内核（`U`）** 与 **真实窄方法学/诊断增量** 三重结构差异。建议将 `D.3` 拆分为 3 个子项并修订如下：

| 子项 | 内容 | 原判定 | 建议修正判定 | 核心修订依据 |
| :--- | :--- | :--- | :--- | :--- |
| **D.3a** | Signed-INT4 训练精度/效率对标 NVFP4 & Quartet | **P** | **P / U / V** | **`V`**：`main.tex` 的 `NVFP4-E4M3+SR` 省略了 `2509.25149` 证明不可或缺的 RHT、2D 权重块与末端高精度层，且未对标 `2505.14669`（Quartet）；**`U`**：SFT 仅 409.6K tokens、预训练仅 201M/4.10M tokens 且软件伪量化慢 $5.35\text{–}6.02\times$，与 NVFP4（12B/10T）及 Quartet（QuTLASS $1.6\times$ 真加速）不在同一量级。 |
| **D.3b** | 统一 4 格式交叉评测解耦 Ramp/Static 混淆 + 严格因果每 token 缩放与滞后掩码 + Theorem 1 实现最大值截断感知 SR/RTN 交叉解析 | **P** | **P（含清晰窄方法学增量）** | `2509.25149`（全 BF16 评测、全局 `amax`）与 `2505.14669`（仅静态 MXFP4 预训练）均未做 4 格式交叉评测解耦、MatX 因果掩码审计或截断感知 SR/RTN 闭式交叉点，且我方 Table 4 实测出 NVFP4-E4M3 反向尺度 $3.676\%$ 归零下溢；属真实但窄的评测与诊断增量（需补齐完整 NVFP4/Quartet 对比以彻底消除 `V`）。 |
| **D.3c** | 结合律整数累加零漂移 RLVR（Theorem 2） | **P** | **P / U（附权重粘滞盲区警示）** | **`U`**：仅 16 步 / 4,096 tokens 单籽健全性检查、慢 $8.7\text{–}34.3\times$、Theorem 2(a) 未实测；**物理盲区**：`2610.41073`（Fair Cast）与 `2611.13545`（NVIDIA BF16+SR）证明仅步内比特一致无法消除低 LR **权重粘滞**，我方 Theorem 2(b) 强制均匀 INT8 RTN 的死区在中位权重处比 BF16 严酷 $10\times+$；且 `2611.41862`（Sampler Replay）在 W4A8+KV4 与 64 步陈旧性下以近零开销完胜。我方窄增量仅限：$B=1$ 单序列 99.8% 缓存漂移分离、4 阶段 post-softmax `torch.multinomial` 逐比特审计（含 $z/T$ vs $z\cdot(1/T)$）及面向无浮点硬件的纯 INT4 位平面双射验证。 |

---

## 7. 横向对比总表（我方 `D.3` + 本单元 5 篇先驱 × 核心维度）

| 对比维度 | 我方 `D.3` (`05_NeurIPS2027`) | `2509.25149` (NVIDIA NVFP4) | `2505.14669` (Quartet v4) | `2610.41073` (Fair Cast) | `2611.13545` (NVIDIA BF16+SR) | `2611.41862` (Sampler Replay) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **核心问题** | INT4 4 格式统一评测 + 步内结合律零漂移 RLVR | 12B/10T 超长程稳定 NVFP4 预训练 | 原生全线性层 MXFP4 训练算力最优性 + Blackwell 内核 | 揭示并消除 BF16 RN 导出死区导致的 50–150 步隐藏滞后 | 消除逐比特一致下 BF16 相对 FP16 的权重粘滞慢收敛 | 范式翻转“训采样器非训练器”，应对极端量化与异步陈旧性 |
| **理论与证明深度** | **Thm 1**（实现最大截断 SR/RTN 闭式积分）、**Prop 1**（KKT 注水）、**Thm 2**（条件阿贝尔确定性） | 无形式定理；两级缩放公式（App. B Eqs. 1–5）+ MXFP4 1-binade 退化分析 | 无形式定理；前反向双效率缩放律（Eq. 1）+ 梯度幅值失配度 $1-\mathbb{E}[1/S]$ | 无形式定理；可见/隐藏比率分离（Eqs. 3–4）+ EF 望远镜界（Eq. 6）+ 二阶 Jensen 展开 | 无形式定理；粘滞抵消等式 $e^{\text{RN}}=-u$（Eqs. 1–4）+ 尾数位宽因果扫描 | **Thm 1**（完整证明 Logits Replay $\equiv$ 全词表 Score Centering）+ 输出头精确梯度 Eq. 14 |
| **数值格式与比特开销** | SFT：热 2-slice + 冷 FWHT128 1-slice + E5M3（体 4.57b / 全 5.68b）；RLVR：Radix-16 8b 体/KV + 12b 头 | E2M1 + 两级 E4M3/FP32（激活梯度 1D $1\times 16$ 4.50b；权重 2D $16\times 16$ 4.03b）；16% 敏感层 BF16 | 标准 MXFP4（E2M1 + $1\times 32$ UE8M0，4.25b）+ 1b QuEST 掩码；全部线性层无回退 | FP32 主权重 $\to$ BF16 服务副本（SR 0 额外内存；EF 需 1×FP32 残差） | FP32 主权重/Norm/Attn 累加 $\to$ BF16 矩阵乘（SR 0 额外内存） | 训练器 BF16；采样器 W8A8 / W4A8（group-128 INT4）+ 旋转仿射 INT4 KV；状态 5 KiB/tok |
| **关键算法与舍入策略** | SFT：前向 RTN($c=0.85$)+反向 $dY$ SR($c=1.0$)+滞后 EMA 掩码；RLVR：确定性 RTN + Q20/Q30 整数归约 | 2D 权重一致 + Wgrad $16\times 16$ 固定种子 RHT + 仅梯度 SR + 末期可切 BF16 | 前向 $H_{32}$+QuEST RTN；反向随机 $H_{b32}$ + **$3/4$ RTN（v4 撤回 SR 优势）** | 导出用 SR 或 EF + **训练器在服务副本 $q_t$ 上跑前向**（缺一即崩）+ 可选 EMA 正则 | **每步优化器后 1 次 SR 导出**，步内采样/训练前向复用同一 BF16 快照，余用 RN | STE 重放隐藏状态 + Logits（或归一化输入）+ MoE 路由 + 激活信任加权 **ATW** |
| **硬件/内核与真实速度** | 单 H20 软件伪量化/FP64 仿真：SFT 慢 **$5.35\text{–}6.02\times$**，RLVR 慢 **$8.7\text{–}34.3\times$** | Blackwell Tensor Core + Transformer Engine（**未报实测速度**） | **QuTLASS**（CUTLASS 3.9 + Triton，`tcgen05.mma`）：RTX 5090 训 **$1.6\times$ vs FP8 / $2.9\times$ vs BF16**，7B prefill $1.41\times$ | 单 H100 vLLM+HF：SR 导出 **21.7 ms**（$<0.1\%$ 步时），FLOPs 不变 | 64×H100/B200 `verl`+vLLM+批不变核；关 TorchInductor $<2\%$ 开销 | 4×H100 `verl`+vLLM 双缓冲流式 I/O（197–387 GiB/步，近零墙钟开销）+ $2\times$ INT4 KV CUDA 核 |
| **实验最大规模与周期** | Qwen3-4B SFT 400 步（409.6K tok）；201M 预训 4.1M tok；RLVR 4B 16 步（4K tok） | **12B / 10T tokens** + 8B/1T + 1.2B/1T 预训练 | 30M–200M 完整网格（6K GPUh）+ 1.6B 下游 + **7B / 10B tokens** | 0.6B–4B + OLMoE-1B-7B，**25 组匹配种子对**，150–500 步（2K–6K 上下文） | 1.5B / 14B / **30B-A3B MoE**（+397B 预研），150–500 RL 迭代（8K 上下文） | 0.6B / 4B（16K 上下文）/ **30B-A3B MoE**，500–3,000 步，含 64 步陈旧性 |
| **核心量化结果** | SFT Static 常格胜 Ramp（BBH/OOD/GSM8K）；0/512 未来泄漏；0/4,096 4 阶段漂移（但 6.10% 无限 post-top-p KL） | 12B MMLU-Pro **62.58 vs 62.62**（FP8）、GSM8K 92.27 vs 89.08；MXFP4 需多 **+36% tokens** 追平 NVFP4 | 30M C4 3.20（$\mathrm{eff}_N=0.65, \mathrm{eff}_D=0.95$）大胜 LUQ-INT4（3.40, $\mathrm{eff}_D=0.15$） | 平均 **+6.1 分**（Zebra 0.57 vs 0.33）；RN FP32 检查点导出 FP16 暴跌 42 分（58.5→16.5%） | 首轮 BF16 粘滞 **98.84%** vs FP16 90.79%；BF16+SR 全线重合 FP16 且免 $1.5\times$ 高 LR KL 漂移 | Sokoban **55.9% vs SC 45.6%**；DAPO W4A8+KV4 AIME24/25 全胜；64 步陈旧 GSM8K 唯一收敛 |
| **主要短板/盲区** | SFT 缺真内核、NVFP4 基线残缺、训练极短；RLVR 仅 16 步、强 RTN 触发严重权重粘滞、无异步支持 | 无实测速度、仅 BF16 评测、全局 `amax` 泄漏与 E4M3 梯度尺度下溢、16% 线性层未量化 | 缩放律仅 30M–200M 拟合、7B 仅 10B tok、RTN 反向结论与 12B/10T 冲突、无 SFT/RLVR | 最大 4B、部分单种子、EMA $\alpha$ 需调、不解决内核可见失配或 4-bit 采样 | 单种子无误差棒、30B MoE 长度缩 25% 未解释、无 4-bit 系统评测 | ATW $\tau$ 跨 4 数量级敏感且缺理论、每步 387 GiB I/O 难扩多机 TP、仍依赖 BF16 训练器 |
| **对我方方向 A（原生整数芯片/理论）启示** | — | 硬件原生支持 2D 权重一致尺度 + 融合小块 RHT + 宽指数域尺度（E5M3 胜 E4M3） | 采用 $(\mathrm{eff}_N, \mathrm{eff}_D)$ 缩放律 + 融合片上哈达玛，论证整数位平面算力最优相图 | 硬件级 SR/EF 权重导出指令是低 LR 纯整数 RLVR 必选项，且与步内快照确定性逻辑解耦 | **步末 1 次 SR 导出 + 步内全整数结合律冻结复用**，一举根除权重粘滞与步内漂移 | 同步场景纯整数栈可免 387 GiB 状态重放；异步陈旧场景应引入 ATW 或版本号重权 |
