# 学术精读深度审计报告：`U15_D.2_Optimizers_Muon_SOAP_4bit_SR`

- **任务单元**：`U15_D.2_Optimizers_Muon_SOAP_4bit_SR`
- **对应主张编号**：`D.2`（`OrthFisherE8M0SRAdamW`：0 浮点状态 + 2 步 Newton-Schulz vs Muon 系、SOAP、4-bit 优化器、低精度更新/SR）
- **审计日期**：2026-12-25
- **精读文献覆盖**：全部 6 篇目标 PDF **100% 全文精读**（合计 173 页，零遗漏、零外部编造）：
  1. `2606.00371` — *How Much Orthogonalization Does Muon Need?*（Hua Huang, NVIDIA, 2026，共 13 页，已读 p. 1–13）
  2. `2509.14562` — *LiMuon: Light and Fast Muon Optimizer for Large Models*（Feihu Huang et al., ICML 2026，共 43 页，已读 p. 1–43）
  3. `2409.11321` — *SOAP: Improving and Stabilizing Shampoo using Adam*（Nikhil Vyas, Depen Morwani et al., Harvard, 2025，共 20 页，已读 p. 1–20）
  4. `2309.01507` — *Memory Efficient Optimizers with 4-bit States*（Bingrui Li, Jianfei Chen, Jun Zhu, NeurIPS 2023，共 36 页，已读 p. 1–36）
  5. `2412.10663` — *Memory-Efficient 4-bit Preconditioned Stochastic Optimization*（Jingyang Li et al., NUS/SMU, 2025，共 16 页，已读 p. 1–16）
  6. `2607.10611` — *M+Adam: Low-Precision Training via Additive–Multiplicative Optimization*（Xiaoyuan Liang, Anima Anandkumar et al., ICML 2026，共 45 页，已读 p. 1–45）

---

## 零、我方方案基线核查与内部一致性自审（`D.2` 代码 × 文档 × 总表）

在逐篇对标 6 篇先驱之前，先依据仓库一手源码 [`orthfisher_e8m0_adamw.py`](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/allint4/core/orthfisher_e8m0_adamw.py)、[`triton_pure_int.py`](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/allint4/core/triton_pure_int.py)、[`22_zero_float_optimizer_and_e8m0_underflow.md`](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/articles/22_zero_float_optimizer_and_e8m0_underflow.md) 与 [`CLAIMS_VS_PRIOR_ART.md`](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/prior_art/CLAIMS_VS_PRIOR_ART.md) 锁定我方 D.2 方案的精确事实与 **4 处内部不一致/实证缺口**：

1. **真实代码能力（核心强项）**：
   - **持久化状态 0 浮点张量**（`count_float_state_tensors() == 0`）：每个参数按 `block_size=64` 存 `m_q: int8`（$[-127, 127]$）、`m_exp: int8`（`E8M0`，指数 $[-126, 127]$）、`v_q: uint8`（存 $\sqrt{v} \in [0, 255]$ 而非 $v$）、`v_exp: int8`（`E8M0`）。`load_state_dict()` 显式保护整数 dtype 避免 PyTorch 基类自动转浮点。
   - **核心更新步 `step_pure_int_block_adamw` 全程纯 `int64` 算术**：块对齐 `int64` 一阶/二阶 EMA、31 步二分精确整数平方根 `_int_isqrt_i64`、纯整数位余数无偏随机舍入 `_int_sr_rshift`、以及 Q20 定点 2 步经典三次 Newton-Schulz 正交化 `newton_schulz_orthogonalize_pure_int`（$X_{k+1} = (3X_k - (X_k X_k^\top)X_k + 1) \gg 1$，最后严格恢复原 Frobenius 范数）。
   - **CUDA 纯整数矩阵乘**：通过 `triton_pure_int.py` 中的 `triton_int64_bmm`（`BLOCK_M=16, BLOCK_N=16` 纯标量 `int64` Triton 核）执行，零浮点指令。
2. **自审发现的 4 处内部不一致与硬伤**：
   - **账目口径错误（`4.06 vs 16.0` vs 实测 `2.03 vs 8.0 B/param`）**：代码 docstring（第 12 行）与文章 22（第 49、97 行）宣称“压缩 `3.94×`（`4.06 vs 16.0 bytes/param`）”。但按实际状态张量核算：`m_q`（1B）+ `v_q`（1B）+ `m_exp`（$1/64$ B）+ `v_exp`（$1/64$ B）= **`2.03125 bytes/param`**！源码 `_self_test()` 第 585 行也明确用 `fp32_state_bytes = w0.numel() * 8` 算出 $8.0 / 2.03125 = 3.938\times$。文章将优化器状态（8 B）与“FP32 混合精度总参数+梯度+状态（16 B）”混为一谈并机械将 `2.03125` 乘以 2 写成 `4.06`。
   - **文档滞后于代码**：文章 22 第六节第 2 条仍称参考类 `.step()` 内部计算暂走 PyTorch `float32`，实际源码已升级为 100% 纯 `int64` 核心计算；仅在外部 PyTorch `nn.Parameter` 边界做一次梯度编码 `_encode_float_grad_to_e8m0_q16` 和参数更新 `p.mul_`/`p.add_`（且标量超参预处理调用 `math.frexp`）。
   - **低精度主权重无 SR/乘性保护**：`_int_sr_rshift` 仅用于回写 `m_q`/`v_q` 优化器状态，对参数 `p` 的最终写回仍是确定性 `p.add_(u_q20.to(p.dtype), alpha=-lr * u_scale)`。若 `p` 为 BF16/FP8/INT4 主权重，仍存在确定性舍入停滞。
   - **证据极弱且口径分裂**：`CLAIMS_VS_PRIOR_ART.md` D.2 记录为“40 步合成任务，比 AdamW 收敛快 21.1%”，`_self_test()` 仅含 20–30 步 `64×64`/`128×128` 合成单测；文章 22 提及的 64 卡 125B MoE 仅跑了 **20 步同 `lr=1e-5`**（Step 19 Loss `0.1421` vs `0.1494`），既无验证集/下游评测、无独立调参对照，更未与 Muon/SOAP/4-bit AdamW/M+Adam 同场对比。且“OrthFisher”并无真正的 Kronecker/非对角 Fisher 矩阵，仅是对角 AdamW 更新矩阵的事后 2 步 NS。

---

## 一、逐篇全维度精读审计（6 篇 × 严格 9 维）

---

### 论文 1：`2606.00371` — *How Much Orthogonalization Does Muon Need?*（Hua Huang, NVIDIA, 2026）

#### (1) 核心问题与适用前提
- **核心问题**：Muon 将隐藏层矩阵动量 $M_t \in \mathbb{R}^{m\times n}$ 替换为近似半正交极因子 $\operatorname{polar}(M_t) = UV^\top$，主流实现（Muon-Jordan [9] 与 Polar Express [1]）使用 5 步五次（quintic）Newton-Schulz（NS）迭代（15 次主导矩阵乘）。论文追问：**Muon 到底需要多精确的正交化？极分解数值精度是否单调决定神经网络训练质量？**
- **适用前提**：面向 2D 矩阵隐藏层参数（Transformer / MoE / Mamba 线性投影层），工作在 BF16 算术环境下；矩阵先做 Frobenius 归一化 $X_0 = X / \|X\|_F$ 使奇异值上界为 1，并接受 BF16 有效奇异值下界 $l_0 = 7\times 10^{-3} < \epsilon_{\mathrm{bf16}} = 2^{-7} = 0.0078125$（式 (7), p. 3）与松弛奇异值目标带 $[0.7, 1.3]$。

#### (2) 数学原理、精确公式/定理与证明深度
- **谱映射原理**：奇数次矩阵多项式 $X_+ = aX + b(XX^\top)X + c(XX^\top)^2 X$ 对奇异值分解 $X = U\Sigma V^\top$ 保持奇异向量不变并逐奇异值作用标量多项式 $a\Sigma + b\Sigma^3 + c\Sigma^5$（式 (4)–(5), p. 2）。
- **自适应松弛三次 NS 调度推导**（Sec. 2.2–2.3, 式 (8)–(21), p. 4–5，基于 Chen–Chow 放缩三次法）：
  - 在第 $t$ 步，设受保护奇异值区间为 $[l_t, r_t]$，选取三次奇多项式 $f_t(x) = a_t x + b_t x^3$（$b_t < 0$），施加三条件（式 (9)–(11)）：
    $$f_t'(k_t) = 0, \qquad f_t(k_t) = u = 1.3, \qquad f_t(l_t) = f_t(r_t)$$
  - 闭式解（式 (12)–(17)）：
    $$k_t^2 = \frac{r_t^2 + r_t l_t + l_t^2}{3}, \quad \alpha_t = \frac{1}{k_t}, \quad a_t = \frac{3u}{2k_t}, \quad b_t = -\frac{u}{2k_t^3}, \quad f_t(x) = \frac{u}{2}\left(3\alpha_t x - \alpha_t^3 x^3\right)$$
  - 递推调度（式 (18)–(20)）：$l_0 = 7\times 10^{-3}, r_0 = 1$；对 $t \ge 1$ 固定 $r_t = u = 1.3$，$l_{t+1} = f_t(l_t)$。5 步 `cubic5` 精确系数表（p. 5）：
    - $t=0$: $a_0=3.3656576,\ b_0=-3.3420992 \Rightarrow l_1=0.0235585$
    - $t=1$: $a_1=2.5744352,\ b_1=-1.4957376 \Rightarrow l_2=0.0606302$
    - $t=2$: $a_2=2.5368962,\ b_2=-1.4312570 \Rightarrow l_3=0.1534934$
    - $t=3$: $a_3=2.4418906,\ b_3=-1.2764040 \Rightarrow l_4=0.3701983$
    - $t=4$: $a_4=2.2230472,\ b_4=-0.9630650 \Rightarrow l_5=0.7741077 \ge 0.7$
  - 若采用更保守下界 $l_0 = 10^{-3}$（与 Muon-Jordan / Polar Express 一致），则需要 7 步三次迭代（p. 3）。
- **证明深度**：**无收敛率/样本复杂度定理**，属于纯粹的数值线性代数标量多项式极值推导 + 合成谱诊断与大模型实证分析。

#### (3) 数值格式、编码、尺度与比特开销
- 正交化子程序全程在 **BF16** 浮点中执行（合成对照含 FP32 `cubic5` 与 FP32 显式 SVD）；训练主流程采用 Megatron-LM 标准 BF16 混合精度（动量与主权重未做低比特压缩）。
- 状态比特开销与标准 Muon 完全相同（每参数 1 份动量，无低比特编码，无 `E8M0` 或整数化）。

#### (4) 核心算法、在线/离线开销与复杂度
- **矩阵迭代**（式 (21), p. 5）：$X_{t+1} = a_t X_t + b_t (X_t X_t^\top) X_t$（高瘦矩阵 $m > n$ 转置以构造更小的 $n\times n$ Gram 矩阵）。
- **FLOP 与矩阵乘次数**（Sec. 2.4, 式 (22)–(25), p. 5–6）：
  - 单步三次 NS：2 次主导 GEMM，约 $4mn^2$ FLOPs（$m \ge n$）；5 步共 **10 次主导矩阵乘**。
  - 单步五次 NS（Muon-Jordan / Polar Express）：3 次主导 GEMM（含 $n\times n$ Gram 平方项），约 $4mn^2 + 2n^3$ FLOPs；5 步共 **15 次主导矩阵乘**。
  - 系数完全离线查表确定，零在线开销；节省约 $1/3$ 主导矩阵乘（近方阵收益更大，因省去了 $2n^3$ Gram 平方）。

#### (5) 硬件/内核/系统实现与真实吞吐延迟
- 基于 PyTorch / Megatron-LM 在 **NVIDIA H200 GPU** 上做子程序微基准测试（Table 1, p. 7），对比 Polar Express vs `cubic5` 中位耗时加速比：
  - Kimi K2 Expert MLP（$2048\times 7168$）：**`1.28×`**
  - Kimi K2 Dense MLP（$7168\times 18432$）：**`1.23×`**
  - Llama 3 70B GQA K/V（$1024\times 8192$）：**`1.30×`**
  - Llama 3 70B Q/O（$8192\times 8192$，方阵）：**`1.52×`**
  - Llama 3 70B MLP（$8192\times 28672$）：**`1.16×`**
- 未编写定制对称 Gram CUDA 核（明确指出与 Gram Newton-Schulz [15] 正交），也**未报告** Nemotron-3-Nano 端到端训练墙钟提速（Sec. 4, p. 11 坦承子程序提速不等同于端到端提速）。

#### (6) 实验规模、模型、基准与精确量化结果
1. **合成奇异值谱诊断**（$1024\times 1024$，$s=\mathrm{logspace}(10^{-5}, 1)$，Fig. 2, p. 7）：BF16 `cubic5` 在受保护区间 $[7\times 10^{-3}, 1]$ 与 FP32 `cubic5` 曲线高度重合，更小奇异值不引发数值爆炸。
2. **GPT-2 Small（124M, NanoGPT, 3 组随机种子 0/42/33550336, Fig. 3, p. 7–8）**：最终验证 Loss 随 NS 步数 $1\to 5$ 变化：
   - `Cubic5`：`3.3805` (1步) $\to$ **`3.3490` (2步)** $\to$ `3.3236` (3步) $\to$ `3.2978` (4步) $\to$ **`3.2811` (5步)**
   - `Polar Express`：`3.3459` (1步) $\to$ `3.3163` (2步) $\to$ `3.2874` (3步) $\to$ `3.2824` (4步) $\to$ **`3.2798` (5步)**
   - `Muon-Jordan`：`3.3729` (1步) $\to$ `3.3349` (2步) $\to$ `3.3023` (3步) $\to$ **`3.2809` (4步)** $\to$ `3.2822` (5步，非单调!)
   - **显式 FP32 SVD 极因子**：**`3.2809`**（并未优于近似 NS！核心结论：极分解精度不单调支配训练质量）。
3. **Nemotron-3-Nano 混合 MoE/Mamba 扩展实验**（Megatron-LM，128 专家 top-6 路由，seqlen 8192，GBS 768，BF16，WSD 调度，Tables 2–4 & Fig. 4, p. 8–10）：
   - `1B-A315M`（88B tokens）：Val loss Muon-Jordan `1.609511` vs `cubic5` `1.608741`（$\Delta = -0.000770$），PPL `5.000363` vs `4.996515`（$-0.003848$）。
   - `2B-A500M`（140B tokens）：Val loss `1.496790` vs `1.496687`（$\Delta = -0.000103$），PPL `4.467325` vs `4.466865`（$-0.000460$）。
   - `4B-A770M`（215B tokens）：Val loss `1.412247` vs `1.413246`（$\Delta = +0.000999$），PPL `4.105170` vs `4.109273`（$+0.004103$）；训练初期相对差约 2%，随后收敛至零附近波动。

#### (7) 对方方案的已知局限与盲区
- **零显存压缩与纯浮点依赖**：不压缩优化器动量状态，不消除 FP32/BF16 主权重与 BF16 Tensor Core 依赖。
- **缺少端到端系统吞吐与收敛理论**：仅测子程序微基准，未测大规模 Megatron-LM 端到端吞吐；4B 上出现 $+0.001$ 轻微退化；无理论收敛界。
- **低比特定点/整数盲区**：下界 $l_0 = 7\times 10^{-3}$ 针对 BF16 尾数精度推导，未讨论定点/整数 Q 格式下 Gram 矩阵动态范围与溢出控制。

#### (8) 与我方 `OrthFisherE8M0SRAdamW` 的硬核逐维对照
- **对方彻底碾压/直接打脸我方之处**：
  1. **我方“2 步经典三次 NS”在真实 LLM 预训练中严重欠正交化**：`2606.00371` Fig. 3 铁证表明，即使是每步经过最优放缩的 `cubic5`（首步 $a_0=3.3657$），2 步在 GPT-2 Small 上的验证损失也高达 `3.3490`，比 5 步（`3.2811`）和 FP32 SVD（`3.2809`）差了 **`+0.068` loss**！而我方 `newton_schulz_orthogonalize_pure_int` 用的是最原始未放缩系数 $a=1.5, b=-0.5$，2 步对小奇异值的放大率上限仅 $1.5^2 = 2.25\times$（相比 `cubic5` 5 步 $>110\times$ 放大），几乎无法将尾部奇异值推入 $[0.7, 1.3]$ 区间！
  2. **实验规模与严谨度碾压**：对方在 1B–4B MoE/Mamba 上跑了 88B–215B tokens 并与 FP32 SVD / Polar Express / Muon-Jordan 严格对标；我方公开仓库只有 30 步 $64\times 64$ 合成单测，文章 22 仅有 20 步 125B SFT。
  3. **硬件吞吐碾压**：对方 BF16 `cubic5` 直接走 H200 Tensor Core；我方 GPU 端 `triton_int64_bmm` 用 `16×16` 标量 `int64` 核，大矩阵上无法匹敌。
- **我方真实窄增量**：
  1. **零浮点持久化状态（`2.03 B/param`）+ 纯 `int64` Q20 定点 NS + 自动防溢出右移 `ds`**（`2606.00371` 完全没有状态压缩或纯整数实现）。
  2. 我方在**对角预条件后的 AdamW 更新 $U$**（而非原始动量 $M$）上施加保 Frobenius 范数的 NS，避免偷偷放大有效学习率。
- **本质重叠**：二者都采用三次矩阵多项式 $aX + b(XX^\top)X$ + 转置取小 Gram 技巧对 2D/3D 权重更新做近似正交化。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与对方向 A 的可执行启示
- **总表判定修正**：维持 **`P / U`**，并**强制补充技术硬伤说明**：“`2606.00371` 实证显示即便最优放缩 2 步三次 NS 也在 GPT-2 Small 上显著劣于 5 步 `cubic5`（`+0.068` loss）；我方未放缩经典 2 步 NS（$1.5X-0.5X^3$）仅起弱谱平滑作用，不可等同于 Muon 级正交化。”
- **方向 A 可执行启示**：**立即可做的高收益升级**——直接把 `2606.00371` 的 5 步自适应 `cubic5` 系数 $(a_t, b_t)$ 量化为 Q20 定点整数塞进我方 `newton_schulz_orthogonalize_pure_int`，将小奇异值谱抬升能力从 $2.25\times$ 提升至 $>110\times$，同时在原生 INT4/INT8 芯片上用 2–4 片 Radix-16 INT4 矩阵乘替代标量 `int64` BMM 来实现真正高吞吐的纯整数 `cubic5`！

---

### 论文 2：`2509.14562` — *LiMuon: Light and Fast Muon Optimizer for Large Models*（Feihu Huang et al., ICML 2026）

#### (1) 核心问题与适用前提
- **核心问题**：现有 Muon 及其变体无法兼得**低样本复杂度**与**低优化器状态显存**（Table 1, p. 2）：标准 Muon / SCG / Gluon / GGNC 需要 $O(\epsilon^{-4})$ SFO 复杂度与 $O(mn)$ 状态显存；方差缩减版 Muon++ 降到 $O(\epsilon^{-3})$ 但仍需 $O(mn)$ 显存且依赖梯度裁剪；子空间版 SUMO 将显存降到 $O((m+n)\hat{r})$ 但复杂度退回 $O(\epsilon^{-4})$ 且需要目标函数有界假设。
- **适用前提**：非凸随机优化 $\min_{W \in \mathbb{R}^{m\times n}} \mathbb{E}_{\xi}[f(W;\xi)]$，满足 Frobenius/核范数 $L$-光滑（Assumption 4.3/4.15）或 $(L_0, L_1)$-广义光滑（Assumption 4.4/4.16）、无偏有界方差梯度（Assumption 4.5）与下界（Assumption 4.6）；且要求动量矩阵近似低秩以便随机 SVD 误差受控。

#### (2) 数学原理、精确公式/定理与证明深度
- **核心机制（STORM 方差缩减 + 随机 SVD 低秩动量）**（Sec. 3, Alg. 1–4, p. 3–4）：
  - **Option #1（满秩 STORM）**：$M_{t+1} = \nabla f(W_{t+1};\xi_{t+1}) + (1-\beta_{t+1})\left(M_t - \nabla f(W_t;\xi_{t+1})\right)$。
  - **Option #2（低秩 STORM）**：对 $M_t$ 做随机 SVD（Alg. 2：采样高斯 $\Omega \in \mathbb{R}^{n\times(\hat{r}+s)}$，$Y=A\Omega$，QR 分解 $Y=QR$，$B=Q^\top A$，小 SVD 得 $(\hat{U}_t, \hat{S}_t, \hat{V}_t)$），只存三因子 $\hat{M}_t = \hat{U}_t \hat{S}_t \hat{V}_t^\top$，更新：
    $$M_{t+1} = \nabla f(W_{t+1};\xi_{t+1}) + (1-\beta_{t+1})\left(\hat{M}_t - \nabla f(W_t;\xi_{t+1})\right)$$
  - **正交化**：Alg. 1 用精确 SVD 得 $P_t = U_t V_t^\top$；Alg. 3 用 $q$ 步五次 NS（$p_2(z)=3.4445 - 4.7750z + 2.0315z^2$，$X_0 = M/\max(1,\|M\|_F)$），定义极近似误差 $\varepsilon_q = \sup_t \|O_t - P_t\|_{\mathrm{op}} \in (0,1)$ 与因子 $\chi_q = \frac{1}{1-\varepsilon_q} > 1$（式 (3)–(4), p. 6）。
- **8 个收敛定理（App. A & B 给出完整 30 页证明, p. 12–41）**：
  - 精确 SVD（核范数驻点 $\mathbb{E}\|\nabla F(W)\|_* \le \epsilon$，蕴含 $\|\nabla F(W)\|_F \le \epsilon$）：**Theorem 4.7 / A.7**（Opt#1 + $L$-光滑）、**Theorem 4.9 / A.9**（Opt#1 + $(L_0, L_1)$-光滑）、**Theorem 4.11 / A.11**（Opt#2 + $L$-光滑）、**Theorem 4.13 / A.13**（Opt#2 + $(L_0, L_1)$-光滑）。取 $\eta = O(T^{-2/3}), \beta = O(T^{-2/3})$，均得 $O(T^{-1/3})$ 收敛率，**SFO 复杂度 $O(\epsilon^{-3})$**。
  - $q$ 步 Newton-Schulz：**Theorem 4.17 / B.3**、**Theorem 4.19 / B.6**、**Theorem 4.21 / B.8**、**Theorem 4.23 / B.10**。取相同步长调度得 $O(\chi_q T^{-1/3})$，**SFO 复杂度 $O(\chi_q^3 \epsilon^{-3})$**，严格优于 Kim & Oh (2026) 的 Muon+NS 复杂度 $O(\chi_q^4 \epsilon^{-4})$。
- **证明深度的关键隐含裂隙（精读发现）**：
  - 对 Option #2（低秩 RSVD），Lemma A.4（p. 12）引入相对截断误差 $\gamma = \tau\sqrt{1+\hat{r}/(s-1)}$，而 Theorems 4.11/4.13/4.21/4.23 均强制要求 $\gamma \le \frac{\beta}{3\sqrt{r}(1-\beta)}$ 或 $\gamma \le \frac{(1-\varepsilon_q)\beta}{(3+\varepsilon_q)\sqrt{r}(1-\beta)}$！因为定理要求 $\beta = O(T^{-2/3}) \to 0$，这意味着尾部奇异值占比 $\tau$ 必须随 $T^{-2/3}/\sqrt{r} \to 0$ 趋零——对于实验中固定极小秩 $\hat{r} \in \{4,8,16\}$ 的神经网络，该条件**事实上难以成立**，暴露出理论与固定低秩实践的明显鸿沟。

#### (3) 数值格式、编码、尺度与比特开销
- 全程使用标准 PyTorch **FP32 / BF16 浮点**，无任何状态量化或整数化。
- 低秩 Option #2 理论状态元素数从 $mn$ 降至 $(m+n)\hat{r} + \hat{r}^2$（仍为浮点存储），过采样参数 $s \in \{5, 10\}$。

#### (4) 核心算法、在线/离线开销与复杂度
- **显性计算代价极高**：
  1. **STORM 双梯度求值**：Alg. 1/3 每步需在同一 minibatch $\xi_{t+1}$ 上分别对 $W_{t+1}$ 和 $W_t$ 求梯度（$\nabla f(W_{t+1};\xi_{t+1})$ 与 $\nabla f(W_t;\xi_{t+1})$），若严格执行则反向传播开销翻倍。
  2. **每步 RSVD + 10 步五次 NS**：实验中 Muon 与 LiMuon 均使用 **10 步**五次 NS（p. 8，即 30 次主导 GEMM，是常规 Muon 5 步的两倍！），加上 Option #2 每步需做高斯随机投影 $M_t \Omega$、QR 分解与小矩阵 SVD（$O(mn(\hat{r}+s) + (m+n)(\hat{r}+s)^2)$）。

#### (5) 硬件/内核/系统实现与真实吞吐延迟
- 纯 PyTorch 实现，单卡 **NVIDIA A100-SXM4-80GB**，无定制 CUDA/Triton 核、无多卡分布式评测。
- **ViT-22M 实测步时与达标时间**（Table 5, p. 9，目标 Loss $L^*=3.70$）：
  - AdamW：单步更新 `5.66 ms`，达标时间 `13min 11s`
  - Muon：单步更新 `23.43 ms`（比 AdamW 慢 `4.1×`），达标时间 `7min 06s`
  - LiMuon (full rank)：单步更新 `23.37 ms`，达标时间 **`7min 01s`**
  - LiMuon ($\hat{r}=4/8/16$)：单步更新 **`24.75 / 25.49 / 26.87 ms`**，达标时间 **`12min 04s / 10min 29s / 10min 51s`**——**低秩 LiMuon 实际上比标准 Muon（7m06s）慢了 47%–70%！**

#### (6) 实验规模、模型、基准与精确量化结果
全部为小模型、极短从零预训练（Tables 2–4 & App. C Tables 6–8, p. 7–9, 42–43）：
1. **Mamba-130M @ WikiText-103**（5,000 iters, GBS=64, seqlen=256 $\approx$ 82M tokens, Table 2）：
   - AdamW：`22.92 GB`，Val PPL `266.43`；Muon：`22.20 GB`，Val PPL `71.27`；Muon++：`22.35 GB`，Val PPL `56.79`；SUMO：`20.10 GB`，Val PPL `118.52`。
   - LiMuon ($\hat{r}=4/8/16$/full)：显存 `18.86 / 20.25 / 22.31 / 22.80 GB`，Val PPL `79.12 / 62.23 / 53.84 / 47.78`。
2. **Qwen2.5-0.5B（494M）@ MiniPile**（仅 2,000 iters, GBS=16, seqlen=1024 $\approx$ **32.8M tokens**, Table 3）：
   - AdamW：`55.26 GB`，Val PPL `113.25`；Muon：`54.14 GB`，Val PPL `67.60`；Muon++：`54.30 GB`，Val PPL `82.26`；SUMO：`52.73 GB`，Val PPL `88.73`。
   - LiMuon ($\hat{r}=4/8/16$/full)：显存 `50.86 / 52.55 / 54.21 / 55.15 GB`，Val PPL **`92.06 / 54.87 / 46.77 / 40.83`**。
3. **ViT-22M @ Tiny-ImageNet**（10,000 iters, BS=128, Table 4）：
   - AdamW：`5.58 GB`，Val Top-1 `35.85%`；Muon：`5.50 GB`，Val Top-1 `47.87%`；LiMuon ($\hat{r}=4/8/16$/full)：`5.10/5.28/5.44/5.53 GB`，Val Top-1 `44.35% / 46.75% / 47.98% / 48.04%`。

#### (7) 对方方案的已知局限与盲区
- **极度欠训练与小规模实验**：Qwen2.5-0.5B 仅训 32.8M tokens（不到 Chinchilla 1× 的 $0.33\%$），AdamW 验证 PPL 高达 `113.25` 远未收敛，无法说明在大规模长程预训练下是否仍成立。
- **低秩版本的实际显存/速度双输**：Qwen2.5-0.5B 上 `LiMuon(r=8)` 仅比 Muon 省 `2.9%` 总显存（`52.55 vs 54.14 GB`），`r=16` 反而更占显存（`54.21 vs 54.14 GB`）；ViT 上达标墙钟时间反而比 Muon 慢 `~50%`。
- **理论隐含极强条件**（$\gamma \le O(\beta/\sqrt{r}) \to 0$）且完全未涉足低比特量化、下溢控制与纯整数硬件执行。

#### (8) 与我方 `OrthFisherE8M0SRAdamW` 的硬核逐维对照
- **对方碾压/领先我方之处**：
  1. **理论证明完备性碾压**：8 篇完整非凸随机优化定理，涵盖精确 SVD 与 $q$ 步 NS、标准光滑与 $(L_0, L_1)$-广义光滑，清晰刻画了 NS 极误差 $\varepsilon_q$ 对样本复杂度的定量影响 $O(\chi_q^3 \epsilon^{-3})$；我方无任何收敛率定理。
  2. **跨架构实证多样性领先**：在 Mamba-130M、Qwen2.5-0.5B、ViT-22M 三架构上与 AdamW/Lion/Muon/Muon++/SUMO 全部独立网格调参（Table 9）同场对照。
- **我方领先/真实窄增量之处**：
  1. **状态压缩技术路径更实用且显存压缩比远高于对方实测**：我方用 `int8+uint8+E8M0` 对任意形状参数统一压 `3.94×` 状态（零 QR/SVD 额外开销、无低秩信息丢失、无 STORM 双反向开销），而对方低秩 RSVD 在 0.5B 模型上总显存仅省 2.9% 且步时更慢。
  2. **0 浮点状态 + 100% 纯整数步进**是对方完全缺失的硬件闭环能力。
- **本质重叠**：都在优化器内引入 Newton-Schulz 正交化并试图降低 Muon/二阶类优化器的显存开销。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与对方向 A 的可执行启示
- **总表判定修正**：维持 **`P / U`**。`LiMuon` 再次表明“低显存 + NS 正交化优化器”已有 ICML 2026 级完整理论与多架构基准。
- **方向 A 可执行启示**：借鉴 `LiMuon` 的 Theorem 4.17–4.23 证明模板（基于 $\varepsilon_q = \|O_t - P_t\|_{\mathrm{op}}$ 与核范数光滑假设），为我方纯整数 `E8M0 + SR + 定点 NS` 建立**带定点量化/SR 噪声项 $\sigma_q^2$ 与定点 NS 极误差 $\varepsilon_q^{\mathrm{int}}$ 的非凸收敛定理**，这将是理论发文的核心数学支柱。

---

### 论文 3：`2409.11321` — *SOAP: Improving and Stabilizing Shampoo using Adam*（Nikhil Vyas, Depen Morwani et al., Harvard, 2025）

#### (1) 核心问题与适用前提
- **核心问题**：Shampoo 在 AlgoPerf 基准中比 AdamW 节省 28% 墙钟时间并用于 Gemini-1.5 Flash，但存在两大痛点：(1) 超参数多（幂次、$\epsilon$、grafting）；(2) 为降开销而增大预条件子更新间隔（preconditioning frequency $f$）时性能急剧退化。
- **适用前提**：2D 矩阵权重的神经网络预训练（1D 层及词表嵌入/LM Head 退回标准 AdamW），特别适合大 Batch Size 分布式预训练场景（能有效提升临界 Batch Size）。

#### (2) 数学原理、精确公式/定理与证明深度
- **核心理论洞察（Claim 1, Sec. 4.1, p. 5）**：带 $1/2$ 幂次和标量迹修正的理想 Shampoo（Alg. 1：$\hat{H} = L\otimes R / \mathrm{Tr}(L)$，$W \leftarrow W - \eta L^{-1/2} G_t R^{-1/2} / \mathrm{Tr}(L)^{-1/2}$）**数学上严格等价于**在 Shampoo 预条件子本征基 $(Q_L, Q_R)$ 中运行理想 Adafactor（Alg. 2：$G'_t = Q_L^\top G_t Q_R$，$A = \mathbb{E}[G'_B \odot G'_B]\mathbf{1}_m$，$C = \mathbf{1}_n^\top \mathbb{E}[G'_B \odot G'_B]$，$\hat{V}_t = AC^\top/(\mathbf{1}_n^\top A)$）。证明仅需 6 行严格线性代数：
  $$A_i = \mathbb{E}_B\left[\sum_j (u_i^\top G_B v_j)^2\right] = \mathbb{E}_B\left[u_i^\top G_B G_B^\top u_i\right] = \lambda_i, \qquad C_j = \mu_j$$
- **SOAP 算法升级（Alg. 3, p. 6）**：将本征基中的秩-1 Adafactor 替换为完整逐元素 AdamW：
  - $G' = Q_L^\top G Q_R$；在原空间维护动量 $M \leftarrow \beta_1 M + (1-\beta_1)G$ 并投影 $M' = Q_L^\top M Q_R$；在旋转空间每步连续更新二阶矩 $V \leftarrow \beta_2 V + (1-\beta_2)(G'\odot G')$；$N' = M'/(\sqrt{\hat{V}}+\epsilon)$；投影回原空间 $N = Q_L N' Q_R^\top$；更新 $W \leftarrow W - \eta N$。
  - 每步更新 $L \leftarrow \beta_2 L + (1-\beta_2)GG^\top$、$R \leftarrow \beta_2 R + (1-\beta_2)G^\top G$；每 $f$ 步用 **1 步幂迭代 + QR 分解**（Alg. 4：$S = PQ,\ Q = \mathrm{QR}(S)$）刷新 $Q_L, Q_R$，替代昂贵的 `torch.linalg.eigh`。
  - **关键设计细节**：相比 GaLore（在旋转空间维护动量且不随基变换旋转），SOAP 在原空间维护 $M$ 并每步投影，App. B 证明该差异对超越 Shampoo 至关重要。
- **证明深度**：仅证明了理想数据集平均下的**算法等价性 Claim 1**，**无**随机非凸收敛率或样本复杂度定理。

#### (3) 数值格式、编码、尺度与比特开销
- **全 FP32 优化器状态与矩阵计算**：$L, R, Q_L, Q_R, M, V$ 全部 FP32（尤其 `torch.linalg.qr` 要求 FP32, p. 13），模型前反向采用混合精度 BF16。
- **显存开销极大**（Sec. 7.2, p. 11）：对 $m\times n$ 层需 $2m^2 + 2n^2 + 3mn$（含梯度），与 DistributedShampoo 相同，显著大于 AdamW 的 $3mn$。变体可降为：单侧 SOAP $2\min(m,n)^2 + 3mn$；Adafactor 因子化+单侧 SOAP $2\min(m,n)^2 + 2mn$（可低于 AdamW，但仍全 FP32）。

#### (4) 核心算法、在线/离线开销与复杂度
- **每步计算开销**（Sec. 7.3, p. 12）：$m^3 + n^3$（更新 $L, R$）$+ 2m^2 n + 2mn^2$（双向投影与反投影），实际上高于 Shampoo（$m^3 + n^3 + m^2 n + mn^2$）；此外每 $f$ 步执行一次 $O(m^3 + n^3)$ 的幂迭代 + QR 分解。
- **仅比 AdamW 多 1 个超参数**（预条件更新频率 $f$），无需 Shampoo 的幂次、独立 $\epsilon$ 或 grafting。

#### (5) 硬件/内核/系统实现与真实吞吐延迟
- 纯 PyTorch 实现，单卡 **NVIDIA H100 GPU**（用梯度累积模拟 2M tokens 大 batch，Sec. 5, p. 7），未实现定制 CUDA 核，也未在多卡分布式下实测（留作未来工作）。
- Fig. 7（p. 13）实测步时开销：360M 模型在 $f=1$ 时相对 AdamW 额外耗时约 `~32%`，$f=10$ 时约 `~10%`，$f=100$ 时渐近于 `~2–3%`（因每步 FP32 更新 $L, R$ 与投影仍存在非零开销）；且 `torch.linalg.qr` 在 $f=1\dots 100$ 上与 `torch.linalg.eigh` 精度完全一致。

#### (6) 实验规模、模型、基准与精确量化结果
OLMo Decoder-only Transformer（GeLU, RoPE, QK-LN），C4 数据集，seqlen 1024，经系统学习率与二维超参网格搜索（Sec. 5–6, App. A）：
- **模型规模与预算**：210M（3.3B tokens）、360M（6.4B tokens @ 1× Chinchilla；Sec. 6.4 跑至 **33.5B tokens = 100× 模型参数量**）、660M（13.1B tokens）。
- **大 Batch（2M tokens, $f=10$, Figs. 1–3, p. 3, 7–9）**：达到与 AdamW 相同终点 Loss，SOAP 减少 **`≥40%` 训练步数**与 **`≥35%` 墙钟时间**；相比 DistributedShampoo 减少约 **`20%` 步数与墙钟时间**。
- **小 Batch（256k tokens, $f=80$, 360M, Fig. 4, p. 9–10）**：比 AdamW 减少 **`≥25%` 步数**与 **`≥15%` 墙钟时间**；比 Shampoo 减少约 **`10%`**；显著拉高临界 Batch Size（至目标 Loss `2.842` 的步数更贴近理想线性缩放）。
- **更新频率鲁棒性**（$f \in \{1, 3, 10, 32, 100\}$, Fig. 1 右, p. 3, 8）：SOAP 随 $f$ 增大的性能退化远慢于 Shampoo，且全区间优于 AdamW。
- **长程训练**（360M, 33.5B tokens, Fig. 5, p. 11）：相对 AdamW 的优势在 100× token 预算下依然保持。
- **减存变体**（Fig. 6, p. 12）：因子化 SOAP 损失几乎无损；单侧 SOAP 略微退化但仍 $\ge$ Shampoo；因子化+单侧 SOAP 显存小于 AdamW 且仍优于 AdamW。

#### (7) 对方方案的已知局限与盲区
- **高显存 + 纯 FP32 硬件强依赖**：完整 SOAP 显存远超 AdamW，且依赖 FP32 `torch.linalg.qr`/`eigh`，无法直接用于无浮点硬件或高显存受限的超大规模训练。
- **仅测至 660M 单卡**：无多卡通信开销评测、无 MoE/长上下文评测、无收敛理论。
- **小 Batch 下收益衰减**：256k BS 下墙钟优势从 35% 缩水至 15%。

#### (8) 与我方 `OrthFisherE8M0SRAdamW` 的硬核逐维对照
- **对方碾压/领先我方之处**：
  1. **真正的二阶本征基预条件（真正的 Fisher/Kronecker 几何）**：SOAP 在 Kronecker 近似 Fisher/Adagrad 矩阵的本征基 $(Q_L, Q_R)$ 中运行 AdamW，有严格等价证明（Claim 1）；反观我方虽命名 `OrthFisher`，实际只是标准坐标基对角 AdamW + 事后 2 步经典 NS，并无真实非对角 Fisher 旋转基。
  2. **收敛效率实证碾压**：Chinchilla 1× 到 100×（33.5B tokens）真实语言模型预训练、含临界 Batch Size 与短调度匹配验证（真省 35% 墙钟）；我方完全缺乏同等量级的可比预训练实验。
- **我方领先/真实窄增量之处**：
  1. **极致显存压缩与零浮点**：我方优化器状态仅 **`2.03 B/param`** 且 0 浮点张量、无 $O(m^2+n^2)$ 矩阵状态与 FP32 QR 依赖；SOAP 需维护 $2m^2+2n^2+3mn$ 全 FP32 矩阵。
  2. **MoE 3D 分组张量原生兼容**：我方 2 步 NS 直接按 `[E, M, N]` 批处理，不额外增加 $O(E(m^2+n^2))$ 持久化预条件子显存。
- **本质重叠**：目标一致——在保持/复用 AdamW 逐元素二阶矩适应性的同时引入矩阵级谱/非对角信息以加速收敛。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与对方向 A 的可执行启示
- **总表判定修正**：维持 **`P / U`**，并建议审视“OrthFisher”命名：若无实际 Kronecker/本征基 Fisher 估计，易被审稿人质疑“名不副实（仅是对角 AdamW + 2 步 NS）”。
- **方向 A 可执行启示**：SOAP 的“高频率 $f=10\text{–}100$ 下依然稳健”特性极其契合低精度/整数芯片——未来若做下一代纯整数二阶优化器，可用 **整数/低精度块缩放 $Q_L, Q_R$（每隔 $f$ 步由整数 Householder QR 或整数幂迭代更新）+ `E8M0` 压缩旋转空间二阶矩**，把 SOAP 的 35% 墙钟加速搬到零浮点芯片上。

---

### 论文 4：`2309.01507` — *Memory Efficient Optimizers with 4-bit States*（Bingrui Li, Jianfei Chen, Jun Zhu, Tsinghua, NeurIPS 2023）

#### (1) 核心问题与适用前提
- **核心问题**：将有状态优化器（SGDM / Adam / AdamW）持久化状态从 Dettmers et al. (ICLR 2022) 的 8-bit 进一步压至 **4-bit**，且**不再需要**修改模型架构引入 Dettmers 的 Stable Embedding 层。
- **适用前提**：标准混合精度或全精度训练框架（主权重与计算仍为 FP32/FP16/BF16），仅压缩持久化一阶/二阶矩；张量元素数 $\le 4096$ 及大模型的 Bias/Norm 层不量化（App. D.1, p. 28）。

#### (2) 数学原理、精确公式/定理与证明深度
- **两阶段量化分解**（Sec. 2.2, p. 3）：$Q(x_j) = M \circ N(x_j)$，拆分为归一化 $N(\cdot)$ 与映射 $M_{T,b}(n_j) = \arg\min_{0\le i < 2^b}|n_j - T(i)|$。
- **核心实证发现 1 — 优化器状态的异构离群模式**（Sec. 3, Figs. 1–2, App. B, p. 4–5）：与权重平滑、激活固定列离群不同，优化器一/二阶矩在不同层呈现**行离群或列离群交替出现**（如 Swin-T `fc1` 为行离群、`fc2` 为列离群）。行优先 `B2048` 块几乎每块都会撞到列离群，退化为整张量缩放；缩小块至 **`B128`** 可显著改善一阶矩逼近。
- **核心实证发现 2 — 二阶矩 $v$ 的“零点问题（Zero-Point Problem）”**（Sec. 4.1, Fig. 3, Table 1, p. 5–6）：因 Adam 更新与 $1/(\sqrt{v}+\epsilon)$ 成反比，若 4-bit 映射包含 0，大量小 $v$ 被量化为 0 导致步长飙升至 $1/\epsilon = 10^6$ 引发训练发散（Table 1: GPT-2 M 上 `B128/DE` 有 66% 发散，即便加 SR 的 `B128/DE+SR` 仍有 33% 发散、BLEU 跌至 `65.4`！）。**解法**：从映射表中剔除 0，使用无零点线性映射 $T(i) = (i+1)/2^b$（4-bit 最小点 $0.0625$，`torch.linspace(0, 1, 17)[1:]`，App. E.2, p. 31）。
- **核心算法创新 — 秩-1 归一化（Rank-1 Normalization）**（Sec. 4.2, Alg. 4, p. 5–6, 33）：对矩阵 $x \in \mathbb{R}^{n\times m}$，同时记录行最大值 $r_i = \max_j |x_{i,j}|$ 与列最大值 $c_j = \max_i |x_{i,j}|$，按逐元素紧上界归一化：
  $$N_{\text{rank-1}}(x_{i,j}) = \frac{x_{i,j}}{\min\{r_i, c_j\}}$$
  自动适配未知的行/列离群方向，1D 张量回退至 `B128`。并提出混合版 **`4-bit Factor`**（4-bit `B128/DE` 一阶矩 + Adafactor 因子化二阶矩）。
- **理论证明与脱节之处**（App. H, Theorem 1, p. 32–36）：假设目标函数**凸且 $L$-光滑**、随机梯度有界方差 $\sigma^2$、量化器**无偏随机**（$\mathbb{E}[Q(x)]=x$）且方差有界 $\sigma_m^2$，对量化 SGDM（Alg. 2）证明：
  $$\mathbb{E}[f(\bar{\theta}_T) - f^*] \le \frac{1}{2T}\left(\frac{L\beta}{1-\beta} + \frac{1-\beta}{\alpha}\right)\|\theta_0-\theta^*\|^2 + \frac{\alpha\sigma^2}{1-\beta} + \frac{\alpha\sigma_m^2}{1-\beta}$$
  **关键裂隙**：理论仅覆盖**凸 + SGDM + 随机舍入 SR**，而论文主方法实际为**非凸 + AdamW + 确定性最近舍入 RTN**（App. E.3 p. 31 明确注明“Stochastic rounding is only used in Tab. 1”）。

#### (3) 数值格式、编码、尺度与比特开销
- **4-bit AdamW（默认配置）**：
  - 一阶矩 $m$：`B128/DE`（4-bit 动态指数，十进制前导零指数 $E$ + 1 位指示位 + 尾数位，符号版含符号位；每 128 元素 1 个 **FP32** 缩放因子）$\Rightarrow 4 + 32/128 = \mathbf{4.25\text{ bits/param}}$。
  - 二阶矩 $v$：`Rank-1/Linear`（4-bit 无零点均匀线性；每行每列各 1 个 **FP32** 缩放因子）$\Rightarrow 4 + 32(m+n)/(mn) \approx \mathbf{4.03\text{–}4.06\text{ bits/param}}$。
  - **合计**：约 **`8.3 bits/param`（`~1.04 bytes/param`）**，相对 FP32 AdamW 状态（`8 B/param`）压缩约 **`7.7×`**（几乎是 8-bit 优化器的 2 倍压缩率）。
- **4-bit Factor**：约 **`4.25 bits/param`** + 亚线性 $O(m+n)$ FP32 因子。
- **浮点残留**：所有缩放因子（`B128` 块尺度、Rank-1 行列尺度）、$\le 4096$ 小张量、以及解压后的步进计算全部为 **FP32**。

#### (4) 核心算法、在线/离线开销与复杂度
- 按层逐张量解压 $\to$ 执行标准 FP32 AdamW 更新 $\to$ 重压缩（Alg. 1 & 3, p. 2, 32），峰值仅多 1 层的临时 FP32 状态缓冲；Rank-1 归一化只需对 2D 矩阵做行列 `amax` 规约，复杂度 $O(mn)$。

#### (5) 硬件/内核/系统实现与真实吞吐延迟
- 开源实现含**自定义融合 CUDA 核**（`4-bit AdamW (fused)`），在 RTX 3090/4090 与 2×A100-80GB（PyTorch FSDP）上实测（Table 4, p. 9）：
  - **LLaMA-7B（2×A100 FSDP）**：32-bit `3.35 h / 75.40 GB` $\to$ 4-bit fused **`3.11 h / 31.88 GB`**（省 **`43.53 GB / 57.7%`** 总显存，通信减少反而提速 7.2%！）。
  - **RoBERTa-L（1×4090）**：32-bit `3.93 min / 5.31 GB`，8-bit `3.38 min / 3.34 GB`，4-bit fused **`3.17 min / 3.00 GB`**（比 8-bit 更快更省！）。
  - **GPT-2 Medium（4×4090）**：32-bit `2.13 h / 6.89 GB`，8-bit `2.04 h / 4.92 GB`，4-bit fused **`2.11 h / 4.62 GB`**。
- **关键工程限制**（App. D.2, p. 30 & Fig. 4, p. 8）：PyTorch FSDP 将参数展平为一维数组，导致 **Rank-1 归一化与 2D 因子分解无法直接应用**，LLaMA-7B FSDP 只能退回 1D 块级量化。

#### (6) 实验规模、模型、基准与精确量化结果
跨 NLU/CLS/NLG/QA/MT 与 LLM 指令微调全覆盖（Tables 1–6, p. 6–9）：
- **经典五基准**（Table 2, p. 7，32-bit / 8-bit / 4-bit AdamW / 4-bit Factor）：
  - RoBERTa-L GLUE (NLU)：`88.9` / `89.1` / **`89.1`** / `88.9`
  - Swin-T ImageNet-1k (CLS, 从零预训练)：`81.2` / `81.0` / **`80.8`**（`-0.4%`） / `80.9`
  - GPT-2 M E2E (NLG, BLEU)：`67.7` / `67.5` / **`67.8`** / `67.6`
  - RoBERTa-L SQuAD (QA, F1)：`94.6` / `94.5` / **`94.5`** / `94.6`
  - Transformer-Base WMT14 en-de (MT, 从零预训练)：`26.61` / `26.66` / **`26.28`**（`-0.33`） / `26.45`
- **LLaMA-7B / 13B / 33B Alpaca SFT**（Table 3, p. 8，MMLU 5-shot / HellaSwag / ARC-e / ARC-c / OBQA）：
  - 7B：32-bit `38.7/74.6/61.5/45.1/43.4` vs 4-bit `38.9/74.7/61.2/44.4/43.0`
  - 13B：32-bit `46.5/78.8/63.6/48.3/45.2` vs 4-bit `47.4/79.0/64.1/48.0/45.2`
  - 33B：32-bit `56.4/79.2/62.6/47.1/43.8` vs 4-bit **`54.9`**`/79.2/61.6/46.6/45.4`（33B MMLU 掉 `-1.5` 点）。
- **单卡可训极限**（Table 5, p. 9）：24GB 卡 OPT-350M $\to$ OPT-1.3B；80GB 卡 OPT-1.3B $\to$ OPT-6.7B 及单卡全参微调 LLaMA-7B。

#### (7) 对方方案的已知局限与盲区
- **未测大模型从零预训练**：LLaMA 仅做 Alpaca 短程指令微调，从零预训练（Swin-T `-0.4%`、WMT14 `-0.33`）及 33B MMLU（`-1.5`）均已有轻微精度下滑。
- **依然依赖 FP32 缩放因子与 FP32 算术**：没有解决零浮点硬件需求，且 FSDP 1D 打包直接废掉其核心 Rank-1/Factor 设计。
- **纯对角一阶优化器**：未引入正交化或二阶预条件；无理论支撑非凸 RTN 4-bit AdamW。

#### (8) 与我方 `OrthFisherE8M0SRAdamW` 的硬核逐维对照
- **对方碾压/领先我方之处**：
  1. **状态压缩率近 2 倍碾压**：对方 `~1.04 B/param`（~7.7×，4-bit Factor 更低），远优于我方的 `2.03125 B/param`（3.94×）；因为我方仍用 8-bit 载荷（`int8` $m$ + `uint8` $\sqrt{v}$）。
  2. **融合 CUDA 核与基准广度碾压**：对方实现了跑赢 32-bit 和 8-bit 墙钟时间的融合 CUDA 核，并在 7B/13B/33B LLaMA 与 5 大经典 NLP/CV 任务上做完完整评测。
  3. **对二阶矩“零点灾难”与行列异构离群的机理剖析极具洞察力**：我方目前 `v_q` 为 `uint8 [0, 255]`（允许量化为 0），虽因 8-bit + 存 $\sqrt{v}$ + SR 减轻了概率，但在极端离群块中仍存在 0 量化风险，不如对方无零点映射显式防呆。
- **我方领先/真实窄增量之处**：
  1. **真正零浮点状态 + 纯整数核心步进**：对方块/行列缩放因子与小张量全为 FP32，更新计算也走 FP32；我方采用 1 字节 `E8M0` 指数（覆盖 FP32 动态范围 $2^{-126}\dots 2^{127}$ 且零浮点尾数），所有张量无豁免全部纯整数存储与 `int64` 算术执行。
  2. **存 $\sqrt{v}$ + 1D 块级 `E8M0` 天然兼容 FSDP 展平**：我方按 `G=64` 1D 块组织，不受 FSDP 1D 参数展平破坏，且存 $\sqrt{v}$ 将动态范围需求直接减半。
  3. **叠加了矩阵级正交化（NS）**，而对方是纯对角 AdamW。
- **本质重叠**：二者都采用块级缩放量化压缩 AdamW 一/二阶矩状态。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与对方向 A 的可执行启示
- **总表判定修正**：维持 **`P / U`**，并明确标注“仅就状态显存压缩率而言，我方 8-bit 状态（`2.03 B/param`）显著落后于 `2309.01507` 的 4-bit 状态（`1.04 B/param`）；我方差异点在于**零 FP32 缩放因子（`E8M0`）+ 纯整数步进**，而非压缩率极限。”
- **方向 A 可执行启示**：结合 `2309.01507` 的**无零点线性映射**与我方 **`E8M0` + 存 $\sqrt{v}$**，可将我方状态进一步压缩到 **4-bit 纯整数状态**（`int4` $m$ + 无零点 `uint4` $\sqrt{v}$ + `G=64` `E8M0` $\approx \mathbf{1.03\text{ B/param}}$），一举追平 4-bit 显存极限并保持 100% 零浮点！

---

### 论文 5：`2412.10663` — *Memory-Efficient 4-bit Preconditioned Stochastic Optimization*（Jingyang Li et al., NUS/SMU, 2025）

#### (1) 核心问题与适用前提
- **核心问题**：Shampoo 等非对角二阶预条件优化器需维护 4 个大型矩阵（$L_k, R_k, L_k^{-1/4}, R_k^{-1/4}$），显存开销巨大（如 LLaMA-1B 单卡 80GB OOM）；但直接套用传统 4-bit 块量化（VQ）会破坏对称正定性（SPD）与谱结构，导致严重掉点（如 ViT-Small CIFAR-100 从 `77.95%` 暴跌至 `74.56%`，p. 3 & Table 3）。
- **适用前提**：在标准基础优化器（SGDM / AdamW，状态保留 FP32 或 BF16！）之上叠加 4-bit 量化 Shampoo 预条件子；大维度张量预条件子阶数截断上限为 1200（App. C.3, p. 15），元素数 $<4096$ 不量化。

#### (2) 数学原理、精确公式/定理与证明深度
- **4-bit 平方线性映射（Linear-2）**（Sec. 3.2, 式 (3)–(4), p. 3）：块大小 $64\times 64$，归一化 $N_p = \max |X_p|$（FP32 尺度），映射 $M(j) = \pm (-1 + 2j/2^{b-1})^2$（零点对称，加密零附近网格以适配预条件子非对角元素向零集中的分布）；**所有对角元保留 FP32**（Sec. 4.2, Table 2）。
- **Cholesky 量化（CQ）**（Sec. 4.2, 式 (7)–(8), p. 4–5）：不直接量化 $L_k$，而是对其 Cholesky 下三角因子 $C_k^L = \mathrm{Cholesky}(L_k + \epsilon I)$ 做 4-bit 量化 $\bar{C}_k^L = Q(C_k^L)$，反量化重构 $L_{k-1} = D(\bar{C}_{k-1}^L)D(\bar{C}_{k-1}^L)^\top$。
  - **数学优势**：(1) 自动保证重构矩阵严格对称半正定/正定，杜绝直接量化产生负特征值（App. Table 9 玩具 $2\times 2$ 矩阵：真特征值 `10.908, 0.092`，VQ 变成 `11.275, -0.164` 破坏正定性，CQ 保持 `11.310, 0.109`）；(2) 仅存下三角，将 $L_k, R_k$ 显存减半；(3) 大幅降低范数/特征值误差（Table 1 VGG-19 NRE/AE：VQ `34.908 / 20.795` $\to$ CQ `6.152 / 6.154`）。
- **原位误差反馈（Compensated Cholesky Quantization / EF）**（Sec. 4.3, 式 (10)–(12), Fig. 2, p. 5）：利用 $\bar{C}_k^L$ 仅占下三角的空余空间，将 4-bit 量化误差状态 $\bar{E}_k^L$ **原位存放在同一矩阵的严格上三角**（零额外显存 vs VQ！）：
  $$\bar{C}_k^L = Q\left(C_k^L + D(\bar{E}_{k-1}^L)\right), \qquad E_k^L = \beta_e E_{k-1}^L + (1-\beta_e)\left(C_k^L + E_{k-1}^L - D(\bar{C}_k^L)\right) \quad (\beta_e = 0.95)$$
  逆 $1/4$ 次方由 Schur-Newton 迭代求得再量化 $\hat{L}_k = Q((D(\bar{C}_k^L)D(\bar{C}_k^L)^\top + \lambda_{\max}^L \epsilon I)^{-1/4})$，并配合 grafting $\tilde{G}_k = (\|G_k\|_F / \|\hat{G}_k\|_F)\hat{G}_k$。
- **理论证明深度**（Sec. 5 & App. B, p. 6, 12–14）：
  - **Proposition 5.1 / B.2**：基于 Gershgorin 圆盘给出量化后重构矩阵 $D(\hat{L}_k)$ 的谱界与正定充分条件（若严格对角占优 $|[M_k]_{ii}| > (1+2/2^{b-1})\sum_{j\neq i}|[M_k]_{ij}|$ 则 $D(\hat{L}_k)\succ 0$）。
  - **Theorem 5.1 / B.1（光滑非凸，SGD 基）**：$\eta_k = c/\sqrt{T+1}$ 下 $\mathbb{E}\|\nabla f(\bar{x}_T)\|^2 = O(1/\sqrt{T})$。
  - **Theorem 5.2 / B.2（非光滑非凸 Whitney 可分层函数如 ReLU）**：在 Assumption 5.2（$H_k$ 序列满足 Cesàro 可和性）下，对 $\sum \eta_k = \infty, \sum \eta_k^2 < \infty$ 证明 $\lim_{k\to\infty}\mathrm{dist}(x_k, \Omega) = 0$。

#### (3) 数值格式、编码、尺度与比特开销
- **4-bit 仅用于 Shampoo 4 个预条件矩阵的非对角元**（$64\times 64$ 块 + FP32 块尺度 + FP32 对角元），CQ 将 $L_k, R_k$ 压至下三角（总预条件显存为 VQ 的 ~75%），CQ+EF 利用上三角存误差故与 VQ 显存持平（App. C.4, p. 15）。
- **致命区别**：基础优化器（SGDM / AdamW）的一/二阶矩状态**完全未量化**（CV 任务为 FP32，LLM 任务为 BF16，App. C.3 p. 15），Cholesky、Schur-Newton 与矩阵乘全程在 FP32 中计算。

#### (4) 核心算法、在线/离线开销与复杂度
- 每次统计更新（间隔 $T_1 = 100/200$ 步）需做 Cholesky 分解 $O(n_p^3)$（$n_p \le 1200$）；每次求逆根（间隔 $T_2 = 200/500/1000$ 步）做 Schur-Newton 迭代。论文测得 CQ+EF 相对 VQ 额外时间开销在 ImageNet 上 `<1%`、在 LLaMA C4 上 `<5%`。

#### (5) 硬件/内核/系统实现与真实吞吐延迟
- 基于 PyTorch（DistributedShampoo 框架修改），单卡 **NVIDIA A100-80GB** 实验，未报告定制融合 4-bit CUDA 核或底层吞吐指标；Cholesky 与 Schur-Newton 调用 PyTorch FP32 例程。

#### (6) 实验规模、模型、基准与精确量化结果
（Tables 3–6, p. 6–8，均为单卡 A100-80GB）：
1. **CIFAR-100**（Table 3）：
   - ResNet-34：SGDM `79.12%` (`1254.7 MB`)，32-bit Shampoo `80.69%` (`1882.6 MB`)，4-bit VQ `79.45%` (`1341.0 MB`)，CQ `80.27%` (`1319.5 MB`)，**CQ+EF `80.52%` (`1341.0 MB`)**。
   - ViT-Small：AdamW `73.00%` (`2930.0 MB`)，32-bit Shampoo `77.95%` (`3448.9 MB`)，4-bit VQ `74.56%` (`3001.7 MB`)，CQ `77.34%` (`2983.7 MB`)，**CQ+EF `77.74%` (`3001.7 MB`)**。
2. **Tiny-ImageNet**（Table 4）：Swin-Tiny AdamW `60.74%` / 32-bit `62.73%` / VQ `61.28%` / **CQ+EF `62.81%`** (`1126.9 vs 1256.8 MB`)；ViT-Small `55.21% / 58.11% / 56.47% / 57.51%`。
3. **ImageNet-1K**（Table 5）：
   - ResNet-50：Base `77.56%` (`2106.4 min, 11356.2 MB`)，32-bit Shampoo `78.06%` (`1841.1 min, 11986.4 MB`)，VQ `77.73%` (`1882.8 min, 11445.2 MB`)，**Ours `78.00%` (`1899.4 min, 11445.2 MB`)**。
   - ViT-Base：Base `72.59%` (`1741.6 min`)，32-bit `75.47%` (`1392.4 min, 13319.1 MB`)，VQ `72.28%` (`1406.2 min`)，**Ours `75.01%` (`1409.6 min, 12052.3 MB`)**。
4. **LLaMA C4 预训练**（Table 6, p. 8，BS=512, BF16；注意 130M/350M 仅训 10K 步，1B 仅训 **2K 步**）：
   - 130M：Base `27.32` (`45.9 GB`) / 32-bit `26.93` (`48.2 GB`) / VQ `28.08` (`46.2 GB`) / **Ours `26.98` (`46.2 GB`)**。
   - 350M：Base `24.29` (`52.9 GB`) / 32-bit `24.07` (`58.8 GB`) / VQ `25.14` (`53.7 GB`) / **Ours `23.99` (`53.7 GB`)**。
   - 1B：Base `48.39` (`59.0 GB`) / 32-bit **OOM** / VQ `48.53` (`61.9 GB`) / **Ours `46.31` (`61.9 GB`)**。

#### (7) 对方方案的已知局限与盲区
- **不压缩主优化器状态**：LLM 上 AdamW 的 $m, v$ 仍占满 BF16，总显存反而高于纯 AdamW（1B：`61.9 GB` vs AdamW `59.0 GB`），仅相对 32-bit Shampoo（OOM）省显存。
- **LLM 实验极短**：1B 仅跑 2,000 步（PPL 高达 `46.31`），远未收敛；未与 SOAP、Muon 或 4-bit AdamW 对比。
- **纯 FP32 复杂线性代数依赖**：每 $T_1/T_2$ 步需要 FP32 Cholesky 与 Schur-Newton，难以直接映射至无浮点硬件；理论仅覆盖 SGD 基且依赖较强的对角占优与 Cesàro 可和假设。

#### (8) 与我方 `OrthFisherE8M0SRAdamW` 的硬核逐维对照
- **对方碾压/领先我方之处**：
  1. **真正的二阶预条件子量化理论与精巧结构设计**：Cholesky 下三角量化保 SPD + 上三角原位误差反馈是极具原创性的结构化量化设计，且有光滑与非光滑（Whitney 可分层）双收敛定理及 ImageNet 完整训练结果。
- **我方领先/真实窄增量之处**：
  1. **显存压缩对象完全相反且我方净省显存远超基线 AdamW**：对方总显存大于 AdamW（1B 多占 2.9 GB）；我方将基础 AdamW 状态自身压至 `2.03 B/param`（比 FP32 AdamW 净省 74.6% 优化器显存）且不存储任何 $O(d^2)$ 预条件子。
  2. **0 浮点状态与 0 FP32 Cholesky/Schur-Newton 依赖**：我方全程纯 `int64` 算术，无需对角元 FP32 特判与复杂矩阵分解。
- **本质重叠**：二者都试图把“低比特状态压缩”与“超越对角 AdamW 的矩阵谱/二阶预条件”结合到同一个优化器中。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与对方向 A 的可执行启示
- **总表判定修正**：维持 **`P / U`**。`2412.10663` 明确占据了“4-bit 量化二阶预条件优化器”的先驱位置。
- **方向 A 可执行启示**：若未来在纯整数芯片上引入二阶预条件（如纯整数 SOAP/Shampoo），切忌直接量化 $L_k, R_k$（会丢正定性），必须借鉴本文的 **Cholesky 因子分解 + 上三角原位残差反馈** 思路，且用 `E8M0` 替代 FP32 块尺度和对角元。

---

### 论文 6：`2607.10611` — *M+Adam: Low-Precision Training via Additive–Multiplicative Optimization*（Xiaoyuan Liang, Anima Anandkumar et al., ICML 2026）

#### (1) 核心问题与适用前提
- **核心问题**：消除混合精度训练中的 FP32 主权重（master weights），直接在 **BF16 / FP8 / NVFP4 低精度主权重**上稳定训练大模型。论文指出一个根本几何冲突（Fig. 1 & Table 1, p. 1）：
  - **纯加法更新（AdamW）**在低精度浮点网格上，当 $|w|$ 较大时相邻可表示点间距随指数增大，小更新被舍入归零导致停滞（即便加 SR 或 Kahan 补偿，也未改变加法几何）；
  - **纯乘法更新（Madam）**在大 $|w|$ 处保持相对尺度进展，但严格保号且在 $w=0$ 处零吸收，无法翻转符号或逃离零初始化。
- **适用前提**：标准浮点/微缩放浮点低精度主权重（BF16、FP8、NVFP4）训练；嵌入层、LayerNorm 与 LM Head 保持 BF16（Sec. 5.2, p. 5）。

#### (2) 数学原理、精确公式/定理与证明深度
- **加乘双支路更新规则**（Sec. 4.1, Alg. 1 p. 2 & Alg. 2 p. 12）：
  - 将权重写作二进制浮点 $w_t = m_t 2^{e_t}$，对指数 $e_t$ 求导得**无需显式提取指数**的闭式梯度：
    $$g_t^{(e)} = \frac{\partial L}{\partial e} = (\ln 2)\, w_t g_t$$
  - **加法支路（标准 AdamW）**：维护 $(u, v)$，$u_t^{(a)} = -\eta_a \hat{u}_t / (\sqrt{\hat{v}_t} + \epsilon)$。
  - **乘法支路（仅维护二阶矩 $v^{(e)}$）**：
    $$v_t^{(e)} = \beta_2 v_{t-1}^{(e)} + (1-\beta_2)\left(g_t^{(e)}\right)^2, \quad \tilde{u}_t^{(m)} = -\eta_m \frac{g_t^{(e)}}{\sqrt{\hat{v}_t^{(e)}} + \epsilon}, \quad \rho_t = \max(|w_t|, \tau), \quad u_t^{(m)} = \mathrm{clip}\left(\frac{\tilde{u}_t^{(m)}}{\rho_t}\right)$$
    （Alg. 2 可选映射到 $\Delta e = \log_2(1+u^{(m)})$ 裁剪后再 $u^{(m)} = 2^{\Delta e} - 1$）。
  - **双支路合并**：
    $$w_{t+1} = w_t + w_t u_t^{(m)} + u_t^{(a)} = w_t(1 + u_t^{(m)}) + u_t^{(a)}$$
- **理论证明**（Sec. 4.2, Theorem 4.1, p. 4–5；App. D.1 证明, p. 16–17）：
  - 记 $s = 1 + u^{(m)} > 0,\ z = \log_2 s$，写为“先放缩再平移” $w_{t+1} = w_t 2^z + u^{(a)}$。在局部耦合光滑假设（式 (5)）：
    $$L(w_t 2^z + d) \le L(w_t) + \langle g, d\rangle + \langle g^{(e)}, z\rangle + \frac{L_a}{2}\|d\|^2 + \frac{L_e}{2}\|z\|^2 + L_{ae}\|d\|\|z\|$$
    及两支路对齐条件下，只要 $L_a \eta_a + L_{ae} \eta_m < 2$ 且 $L_e \eta_m + L_{ae} \eta_a < 2$，利用 Young 不等式证得**严格单调下降**（式 (6)）：
    $$L(w_{t+1}) \le L(w_t) - \frac{\eta_a}{2}(2 - L_a\eta_a - L_{ae}\eta_m)\|g\|^2 - \frac{\eta_m}{2}(2 - L_e\eta_m - L_{ae}\eta_a)\|g^{(e)}\|^2$$
- **证明深度评估**：较浅（约 1 页确定性精确算术单步下降定理，未建模随机梯度噪声、Adam 动量、裁剪或量化舍入误差，作者在 Sec. 6 p. 8 诚实承认）。

#### (3) 数值格式、编码、尺度与比特开销
- **四种低精度训练组合**（主权重 / 计算）：`BF16/BF16`、`BF16/FP8`、`FP8/FP8`（线性层权重块级 FP8 + FP16 scales，显式 Q/DQ 模拟）、`NVFP4/FP8`（真 NVFP4 主权重 + FP8 GEMM）；优化器状态为 BF16（或 Apollo-E 压缩）。
- **显存账目**（App. F Table 6, p. 20；App. H Table 9, p. 21）：
  - 原始 M+Adam 因多存一份 BF16 $v^{(e)}$，状态占 `6 B/param`（AdamW BF16 为 `4 B`、FP32 为 `8 B`）；加上主权重，BF16 M+Adam 持久化总占 `8 B/param`（与 FP32 主权重+BF16 状态 AdamW 持平），FP8 M+Adam 占 `7 B/param`，仍高于 `AdamW+SR (BF16)` 的 `6 B/param`。
  - 叠加 **Apollo-E**（仅对 $v^{(e)}$ 做秩-4 低秩压缩，Table 4 p. 8 & Table 9 p. 21）：优化器状态降至 **`4.754 B/param`（130M）**与 **`4.377 B/param`（350M）**，同时保持甚至略超原 M+Adam 精度（130M PPL `21.979` vs `22.032`；350M `16.550` vs `16.607`）。

#### (4) 核心算法、在线/离线开销与复杂度
- 纯逐元素操作，无矩阵乘法/SVD/QR，复杂度 $O(mn)$；但多了一次 $g^{(e)}$ 乘积、一份 $v^{(e)}$ 读写以及（可选）$\log_2 / 2^{\Delta e}$ 运算。
- **超参代价**：多了 $\eta_m$、乘性权重衰减 $\lambda_e$、$\tau$ 等，但 Sec. 5.5（Table 3, p. 7）与 App. C（Fig. 6）证明仅少数超参对规模敏感，受限调参下依然稳定领先。

#### (5) 硬件/内核/系统实现与真实吞吐延迟
- 基于 PyTorch + NVIDIA Transformer Engine，在 **1×–4× NVIDIA H200 GPU** 上运行，无定制融合 M+Adam CUDA 核，FP8/NVFP4 主权重更新通过软件显式 Q/DQ 模拟（Sec. 6, p. 8）。
- **真实端到端墙钟开销**（App. G Tables 7–8, p. 20–21，1× Chinchilla）：
  - **M+Adam 相对 AdamW 额外耗时**：1B `BF16/BF16` **`+6.21%`**（`109h55m` vs `103h29m`），1B `BF16/FP8` **`+8.72%`**；350M `FP8/FP8` **`+6.98%`**；350M `BF16/BF16` **`+34.59%`**（小模型优化器占比高）。
  - **关键对比 — `AdamW+SR` 的系统开销同样高昂**（Table 8, p. 21）：350M `BF16/BF16` 上 `AdamW+SR` 耗时增加 **`+43.62%`**（`5h03m` vs `3h31m`），甚至比 M+Adam（`+34.59%`）更慢！

#### (6) 实验规模、模型、基准与精确量化结果
1. **BF16 矩阵拟合玩具诊断**（$L(W)=c\|W-W^\star\|_F^4$，5 种极端工况：符号翻转、零复活、小权重、大权重、混合尺度，Sec. 5.1 Fig. 3 & App. B Fig. 5）：精准隔离出纯加法在大权重停滞、纯乘法无法翻号/逃零，而 M+Adam 统一学习率全部过关。
2. **LLaMA2 风格 60M / 130M / 350M（1×–8× Chinchilla）与 1B（1× Chinchilla）C4/EN 预训练**（Table 2, p. 7，验证集 PPL，全网格坐标下降调优）：
   - **参考基线 `FP32/TF32` AdamW**：60M `29.047` | 130M `22.615` | 350M `15.955` | 1B `14.011`
   - **`BF16/BF16`**（AdamW / +Kahan / +SR / **M+Adam**）：
     - 60M：`29.865` / `29.275` / `29.277` / **`29.035`**（超 FP32!）
     - 130M：`23.587` / `22.859` / `22.646` / **`22.032`**（超 FP32!）
     - 350M：`19.156` / `18.758` / `18.720` / **`16.607`**（相对 AdamW `-13.3%`，大幅击败 SR `18.720` 与 Kahan `18.758`！）
     - 1B：`15.642` / `14.854` / `14.346` / **`14.139`**（逼近 FP32 `14.011`，且无需任何 SR！）
   - **`BF16/FP8`**（AdamW vs **M+Adam**）：60M `30.151` vs **`29.201`** | 130M `23.594` vs **`22.136`** | 350M `19.234` vs **`17.905`** | 1B `16.346` vs **`15.690`**。
   - **`FP8/FP8`**（AdamW vs **M+Adam**）：60M `31.560` vs **`30.484`** | 130M `24.966` vs **`24.284`** | 350M `21.674` vs **`19.395`** | 1B `17.235` vs **`16.712`**。
   - **`NVFP4/FP8`**（真 NVFP4 主权重，AdamW vs **M+Adam**）：60M `33.884` vs **`30.948`**（`-8.7%`） | 130M `27.517` vs **`25.511`**（`-7.3%`） | 350M `24.941` vs **`20.796`**（**`-16.6%`**） | 1B `19.066` vs **`17.692`**（`-7.2%`）。
   - **长程缩放**（Fig. 4, p. 6）：1×–8× Chinchilla 全程保持稳定领先。

#### (7) 对方方案的已知局限与盲区
- **不压缩优化器状态，反而增存 1 份状态**：BF16 状态 `6 B/param`（即使 Apollo-E 也需 `4.38–4.75 B/param`），明显高于 4-bit 优化器（`1.04 B`）与我方 `E8M0`（`2.03 B`）。
- **深度绑定浮点与超越函数**：依赖浮点网格特性、FP32 累加器、BF16/FP16 scales，以及可选的 $\log_2$ / $2^{\Delta e}$ 运算；嵌入/Norm/Head 仍保 BF16。
- **无矩阵正交化/二阶信息**，且理论证明仅限确定性单步下降，未分析随机噪声与离散舍入。
- **未检验 M+Adam + SR 叠加效果**（Sec. 6 留作未来工作）。

#### (8) 与我方 `OrthFisherE8M0SRAdamW` 的硬核逐维对照
- **对方碾压/领先我方之处**：
  1. **低精度主权重训练深度与实证碾压**：对方在 60M–1B、1×–8× Chinchilla、直到**真 NVFP4 主权重**上系统对比了 `AdamW`、`AdamW+Kahan`、`AdamW+SR` 与 `M+Adam`，且揭示了纯加法 + SR 仍无法在非均匀网格上匹敌加乘混合更新（350M BF16：`18.720` vs `16.607`）。而我方优化器**尚未针对低精度主权重写回做 SR 或乘性更新**（仅对状态 $m, v$ 做 SR），在低精度主权重路径上明显落后于 `M+Adam`。
  2. **超参调优协议严谨度碾压**：逐维度坐标下降扫参 + 规模敏感性剥离（App. I 共 24 页完整扫参表）。
- **我方领先/真实窄增量之处**：
  1. **优化器状态显存压缩 `2.15×–2.95×` 领先**：我方状态仅 `2.03 B/param`（且 0 浮点），不到对方原生 M+Adam（`6 B`）的 $1/3$，也不到 Apollo-E（`4.38–4.75 B`）的一半。
  2. **彻底零浮点硬件依赖 + 块级 E8M0**：对方依赖 BF16 状态、FP16 块尺度（在极小梯度下正是我方诊断的 FP16 次正规下溢风险区！）、FP32 GEMM 累加与浮点乘除；我方核心步进 100% 纯 `int64` 算术，零下溢风险。
  3. **包含矩阵级谱整形（NS）**，而对方为纯逐元素一阶优化器。
- **本质重叠**：都在解决低精度数值表示下标准 AdamW 确定性舍入停滞导致训练退化的问题（我方用 `E8M0` 防状态尺度下溢 + `SR` 防状态更新停滞；对方用加乘混合更新防低精度主权重更新停滞）。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与对方向 A 的可执行启示
- **总表判定修正**：维持 **`P / U`**，并补充关键事实：**`2607.10611` 证明在低精度主权重（BF16/FP8/NVFP4）下，仅靠 SR 仍显著落后于加乘混合几何 `M+Adam`；我方 `OrthFisherE8M0SRAdamW` 目前仅对优化器状态做 SR，尚未覆盖低精度主权重本身的更新几何，不可宣称已完整解决无主权重低精度训练。**
- **方向 A 可执行启示**：**极高价值的交叉创新点**——在多片 Radix-16 + `E8M0` 纯整数权重表示中，一个权重块天然是 $W = Q_{\text{int}} \cdot 2^{e_b}$！这使我方可以在**无任何浮点 $\ln 2 / \log_2$ 超越函数**的前提下，用整数移位（调节 $e_b$）+ 纯整数加乘支路把 `M+Adam` 的思想**纯整数化**，同时用 `E8M0` 压掉 `M+Adam` 昂贵的 $v^{(e)}$ 状态显存！

---

## 二、对 `CLAIMS_VS_PRIOR_ART.md`（主张 D.2）的综合判定修正建议

当前总表 D.2 条目为：
> `OrthFisherE8M0SRAdamW`：0 浮点状态 + 2 步 Newton-Schulz，“比 AdamW 收敛快 21.1%” | **40 步合成任务** | Muon 系 [2606.00371][2509.14562]、SOAP [2409.11321]、4-bit 优化器 [2309.01507][2412.10663]、SR 低精度更新 [2607.10611] | **P / U**（40 步合成不足以支持“收敛更快”）

**精读 6 篇后的精确审计结论**：
1. **主判定维持 `P / U`（不升级，但必须补充 4 条关键技术边界与撤回/修正 2 项不实表述）**：
   - **必须撤回/修正的表述 1（显存口径）**：修正 `orthfisher_e8m0_adamw.py` docstring 与文章 22 中错误的 `4.06 vs 16.0 bytes/param` 表述，统一为准确的 **`2.03125 vs 8.0 bytes/param`（`3.94×` 优化器状态压缩）**，并同步更新文章 22 第六节（代码已从临时 FP32 升级为纯 `int64` 核心步进）。
   - **必须撤回/修正的表述 2（“收敛更快”与“OrthFisher”命名）**：40 步合成任务（及文章 22 的 20 步同 `lr` 125B SFT）既不足以支持“比 AdamW 收敛快 21.1%”，更无法对标 Muon/SOAP；且 `2606.00371` Fig. 3 实证表明 2 步三次 NS 严重欠正交化，我方未放缩经典 2 步 NS（$1.5X-0.5X^3$）距离真正的 Muon 正交化或 SOAP 本征基 Fisher 预条件存在实质代差。
2. **明确锁定我方真正成立的唯一窄增量（Narrow Verified Delta）**：
   - 6 篇先驱**全部依赖浮点硬件**（FP32/FP16 缩放因子、FP32 `eigh`/`qr`/Cholesky/Schur-Newton、BF16 Tensor Core、FP32 累加器）。
   - 我方唯一真实且不可被这 6 篇覆盖的窄增量是：**面向无 FPU/SFU 纯整数硬件的闭环优化器参考实现——0 浮点持久化状态（`int8` $m$ + `uint8` $\sqrt{v}$ + 块级 `E8M0` 防 FP16 次正规下溢）+ 全程纯 `int64` 核心步进（EMA + 二分 `isqrt` + 位余数 SR + 定点 NS）+ 保整数位等价断点续训**。

---

## 三、面向方向 A（下一代原生整数芯片与理论发文）的可执行路线图

基于 6 篇先驱的共同优势与共同盲区，若要将 D.2 打磨为顶会级理论 + 系统贡献（支撑原生纯整数训练芯片论文），建议按以下 4 步执行：
1. **升级定点 NS 调度（吸收 `2606.00371`）**：将 2 步经典 NS（$1.5X-0.5X^3$）替换为 5 步自适应松弛三次 `cubic5` 的 Q20 定点查表系数，并用多片 INT4 矩阵乘替换标量 `triton_int64_bmm`，实现高吞吐且具备真实 Muon 级谱整形能力的纯整数 NS。
2. **压至 4-bit 纯整数状态（吸收 `2309.01507`）**：在 `E8M0` + 存 $\sqrt{v}$ 框架下，引入无零点 4-bit 线性映射压缩 $\sqrt{v}$ 与 4-bit 动态/分段整数编码压缩 $m$，将优化器状态从 `2.03 B/param` 压到 **`~1.03 B/param`**，兼得 4-bit 显存极限与 0 浮点特性。
3. **补齐低精度纯整数主权重更新几何（吸收 `2607.10611`）**：解决目前只对状态做 SR、不对主权重做保护的缺口——利用 `E8M0` 块指数天然分离“指数+整数尾数”的结构，设计纯整数加乘混合更新或主权重无偏 SR，直接跑通无 FP32 主权重的纯整数预训练。
4. **补齐非凸收敛理论与 Chinchilla 级对照实验（吸收 `2509.14562` & `2409.11321`）**：沿用 `LiMuon` 的核范数光滑 + 极误差 $\varepsilon_q$ 分析框架，推导含 `E8M0` 无偏 SR 方差 $\sigma_q^2$ 与定点 `cubic5` 极误差 $\varepsilon_q^{\mathrm{int}}$ 的严格收敛界；并在 130M–1B 模型、1×–4× Chinchilla 预算下，与 FP32 AdamW、BF16 Muon (`cubic5`)、4-bit AdamW、`M+Adam` 做同网格调参的公平对标。

---

## 四、横向对比总表（我方 D.2 方案 + 本单元全部 6 篇论文 × 核心维度）

| 维度 | **我方 `OrthFisherE8M0SRAdamW`（D.2）** | **`2606.00371` Relaxed Cubic5 Muon** | **`2509.14562` LiMuon** | **`2409.11321` SOAP** | **`2309.01507` 4-bit Optimizers** | **`2412.10663` 4-bit Shampoo (CQ+EF)** | **`2607.10611` M+Adam (+Apollo-E)** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **核心目标** | 0 浮点优化器状态与纯整数步进 + 轻度正交化 | 降低 Muon NS 矩阵乘次数并探究所需正交化精度 | 同时降低 Muon 样本复杂度与动量显存 | 稳定 Shampoo 并提升大更新间隔 $f$ 鲁棒性 | 将 AdamW/SGDM 状态压缩至 4-bit 无损 | 4-bit 量化 Shampoo 非对角预条件子并保 SPD | 消除 FP32 主权重，实现 BF16/FP8/NVFP4 主权重稳定训练 |
| **数学核心 / 更新几何** | 坐标基对角 AdamW + 经典 2 步三次 NS（$1.5X-0.5X^3$，保 $F$-范数） | 自适应松弛 5 步三次 NS（目标带 $[0.7,1.3]$，$l_0=7\times 10^{-3}$） | STORM 方差缩减 + RSVD 低秩动量 + 10 步五次 NS | Shampoo 本征基 $(Q_L, Q_R)$ 中运行 AdamW + 1 步幂迭代 QR | `B128/DE` 4-bit $m$ + 无零点 `Rank-1/Linear` 4-bit $v$（或因子化） | 4-bit Linear-2 Cholesky 下三角量化 + 上三角原位 EF + Schur-Newton | AdamW 加法支路 + Madam 指数梯度 $g^{(e)}=(\ln 2)wg$ 乘法支路合并 |
| **收敛理论深度** | **无收敛定理**（仅单测） | **无收敛定理**（仅多项式标量推导） | **极强**：8 定理（Thm 4.7–4.23），$O(\chi_q^3\epsilon^{-3})$，但隐含 $\gamma\to 0$ | **中等**：理想等价 Claim 1，无收敛率定理 | **较弱/脱节**：仅凸 SGDM+SR 收敛（Thm 1），未证 RTN 4-bit AdamW | **较强**：Thm 5.1 光滑 $O(1/\sqrt{T})$ + Thm 5.2 非光滑 Whitney 收敛 | **浅**：Thm 4.1 确定性精确算术单步单调下降（无噪声/舍入项） |
| **持久化状态格式与比特开销** | `int8` $m$ + `uint8` $\sqrt{v}$ + `G=64` `E8M0` = **`2.03 B/param`**（0 浮点） | 标准 BF16/FP32 动量（无压缩） | 低秩 FP32/BF16 $(m+n)\hat{r}+\hat{r}^2$ 浮点三因子 | 全 FP32：$2m^2+2n^2+3mn$（因子化单侧可至 $2\min^2+2mn$） | **4-bit AdamW `~1.04 B/param`**（FP32 尺度）；4-bit Factor `~0.53 B+O(m+n)` | 预条件子 4-bit（FP32 对角/尺度），**基础 AdamW 状态仍全 BF16/FP32** | 原生 BF16 状态 **`6 B/param`**；Apollo-E 降为 **`4.38–4.75 B/param`** |
| **计算算术精度与浮点依赖** | **核心步进 100% 纯 `int64`**（边界适配器为浮点） | BF16 Tensor Core GEMM（+FP32 SVD 对照） | 全 FP32/BF16（含 QR、SVD、10 步 NS） | 全 FP32（`torch.linalg.qr` 强制 FP32） | 解压至 FP32 计算 AdamW 后重压 | 全 FP32 Cholesky & Schur-Newton | BF16/FP8 GEMM（FP32 累加）+ BF16/FP32 步进 + 可选 $\log_2/2^x$ |
| **低精度主权重与 SR 机制** | 状态回写用纯整数 SR；**主权重无 SR/乘性保护** | 标准混合精度（无主权重消除） | 标准混合精度 | 标准混合精度 | 标准 FP32/混合精度主权重；主方法用 RTN（非 SR） | 标准混合精度（CV FP32 / LLM BF16） | **直接更新 BF16/FP8/NVFP4 主权重**，无需 SR 且胜过 `AdamW+SR` |
| **硬件/内核实现与吞吐** | CPU `int64` + CUDA 标量 `16×16` `triton_int64_bmm`（大矩阵慢） | H200 微基准：比 Polar Express 快 **`1.16×–1.52×`**（无端到端测速） | 1×A100 PyTorch；ViT 上低秩版达标反而比 Muon 慢 `47%–70%` | 1×H100 PyTorch；大 BS 端到端墙钟省 **`≥35%`** vs AdamW | **定制融合 CUDA 核**；LLaMA-7B FSDP 省 `57.7%` 显存且快 `7.2%` | 1×A100 PyTorch；较 VQ 额外耗时 `<1%`（ImageNet）/`<5%`（C4） | 1–4×H200 PyTorch+TE（软件模拟 Q/DQ）；1B 额外开销 `+6.2%–8.7%` |
| **最大实证规模与关键数字** | 公开仓 30 步 $64^2$ 合成；文章 22 仅 20 步 125B SFT（无验/无调参） | **4B-A770M MoE/Mamba × 215B tokens**（与 Muon-Jordan 差 `<10^{-3}` loss） | Qwen2.5-0.5B 仅 **32.8M tokens**；Mamba-130M 82M tok；ViT-22M | **660M × 13.1B tok** & **360M × 33.5B tok (100×)**；省 `≥40%` 步数 | **LLaMA-7B/13B/33B Alpaca SFT**（33B MMLU `-1.5`）+ Swin-T/WMT14 | **LLaMA-1B（仅 2K 步, PPL 46.31）** + **ImageNet ViT-B `75.01%`** | **LLaMA 60M–1B（1–8× Chinchilla）**；NVFP4 350M 比 AdamW 降 **`16.6%` PPL** |
| **相对我方的判定影响** | 唯一增量：**0 浮点状态 + 纯 `int64` 步进闭环** | **直接证伪**我方 2 步经典 NS 充分性（2 步差 `+0.068` loss） | 理论完备性碾压，但显存/速度实用性有显著短板 | 真二阶本征基与长程效率碾压；显存/浮点依赖远重于我方 | 状态压缩率近 2× 碾压 + 融合核成熟；但仍有 FP32 尺度且不兼容 FSDP | 占据 4-bit 非对角预条件先驱；但不压主优化器状态 | 低精度主权重几何与长程实证碾压；但优化器状态显存重 `2–3×` |
