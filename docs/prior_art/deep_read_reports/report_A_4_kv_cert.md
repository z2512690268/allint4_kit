# Family 2（Claim A.4：认证 KV/注意力界 + 渐进/自适应 KV 压缩）四篇近邻论文逐页全文精读与深度对照审计报告

> **审计基准**：本报告严格遵循零幻觉、零吹捧、无耦合自洽判据原则。所有引用的定理编号、公式、表格数字与页码均直接来自逐页读取的 PDF 原文及我方 [main.tex](file:///Users/keyao/.gemini/antigravity/scratch/allint4-conference-hub/01_ICML2027_SparseQuant_KV/paper/main.tex) 与 [kv_carry_evict.py](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/allint4/systems/kv_carry_evict.py)。

---

## 0. 精读核验清单与我方基线自我审计

### 0.1 已读文献页数核验

| 文件 | 论文标题与版本 | 实际总页数 | 已读页范围 | 覆盖内容 |
| :--- | :--- | :---: | :---: | :--- |
| [2605.20868.pdf](file:///Users/keyao/.gemini/antigravity/brain/b094e81a-380f-462a-8975-da2740225d92/scratch/deep_read_papers/2605.20868.pdf) | **Calver (2026)**: *Runtime-Certified Bounded-Error Quantized Attention* (`arXiv:2605.20868v1`, 20 May 2026) | **32 页** | **1–32 页 (100%)** | 全文（§1–§12）、全部 23 张表、Appendix A（TV/Tail 完整证明）、Appendix B（NIAH 消融） |
| [2610.11245.pdf](file:///Users/keyao/.gemini/antigravity/brain/b094e81a-380f-462a-8975-da2740225d92/scratch/deep_read_papers/2610.11245.pdf) | **ReadKV** (Bhandari et al., 2026): *Read What Matters: Query-Adaptive Quantization for KV Caches* (`arXiv:2610.11245v1`, 8 Oct 2026) | **50 页** | **1–50 页 (100%)** | 全文（§1–§7）、Appendix A–G（完整账目、模型、分离/分配/证书证明、全部质量表与 A10G 物理流量表） |
| [2611.28171.pdf](file:///Users/keyao/.gemini/antigravity/brain/b094e81a-380f-462a-8975-da2740225d92/scratch/deep_read_papers/2611.28171.pdf) | **RefineKV** (Lian et al., 2026): *REFINEKV: Query-Adaptive KV Cache Compression via Attention-Error Bounds* (`arXiv:2611.28171v1`, 20 Nov 2026) | **29 页** | **1–29 页 (100%)** | 全文（§1–§8）、Appendix A（风险分与 Box/Ellipsoid 证明）、Appendix B（Triton 内核/相关性）、Appendix C（128K 全任务表与紧度审计） |
| [2612.18060.pdf](file:///Users/keyao/.gemini/antigravity/brain/b094e81a-380f-462a-8975-da2740225d92/scratch/deep_read_papers/2612.18060.pdf) | **Downshift** (Zhou et al., 2026): *Downshift: Dynamic KV Cache Quantization to Avoid Preemption in LLM Serving* (`arXiv:2612.18060v2`, 20 Dec 2026) | **22 页** | **1–22 页 (100%)** | 全文（§1–§8）、Appendix A（三 GPU 全量 SLO/KL）、Appendix B（精确率检验）、Appendix C（岭点模型）、Appendix D（过载统计） |
| [main.tex](file:///Users/keyao/.gemini/antigravity/scratch/allint4-conference-hub/01_ICML2027_SparseQuant_KV/paper/main.tex) | **我方 ICML 2027 投稿稿**: *Zero-State Bit-Plane Renormalization for Sparse Quantization and Causal Progressive KV Caches* | **1,030 行** | **1–1,030 行 (100%)** | 全部正文、Prop. 1、Thm. 1–2、Cor. 1、全部实验与附录证明/算法 1–3 |
| [kv_carry_evict.py](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/allint4/systems/kv_carry_evict.py) | **我方参考实现原型**: Carry-Propagating Multi-Slice Progressive KV-Cache & Outward-Rounded Pruning Engine | **427 行** | **1–427 行 (100%)** | 两补码/符号幅值双射验证、零-$\log_2$ 外向舍入裁剪/定深、Python slab pool 模拟 |

### 0.2 我方当前基线的诚实自我审计（先照镜子，再看对手）

在对照四篇近邻前，必须先清晰锚定我方 [main.tex](file:///Users/keyao/.gemini/antigravity/scratch/allint4-conference-hub/01_ICML2027_SparseQuant_KV/paper/main.tex) 与 [kv_carry_evict.py](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/allint4/systems/kv_carry_evict.py) 的真实边界与未解耦合：

1. **三模块显式解耦（非端到端统一系统）**：[main.tex](file:///Users/keyao/.gemini/antigravity/scratch/allint4-conference-hub/01_ICML2027_SparseQuant_KV/paper/main.tex#L99-L115) 与 Fig. 1 坦承，Module A（权重下凸包 MCKP，Thm. 1）、Module B（固定 post-softmax $A$ 的有限精度整行 Value-KV 认证器 `U8-Row`，Thm. 2）和 Module C（因果 GQA 渐进 KV 缓存，§5）各自采用**不同尺度、不同布局与不同保证**：Thm. 2 **不认证** Module C，Thm. 1 **不优化**在线 KV 层级。
2. **Thm. 2 的结构性窄范围**：仅认证**固定 post-softmax 权重 $A_{ij}$ 下的值加权和** $y_i = \sum_{j=1}^N A_{ij} x_j$（[main.tex](file:///Users/keyao/.gemini/antigravity/scratch/allint4-conference-hub/01_ICML2027_SparseQuant_KV/paper/main.tex#L204-L246)），**完全不覆盖 Key 量化引起的 Softmax 分布扰动**；且采用 active edge 等分误差策略引入显式 $|\mathcal{A}|$ 因子，导致无回退安全地平线 $L_{\max}^{\mathrm{guard}}$ 被锁死在极短上下文（$\theta=0.25$ 时 Dual $B=4$ 仅 $1,296$，VO $B=4$ 仅 $2,668$，VO $B=6$ 仅 $667$）；超出后在线存储从 $16.25\text{b}^*$ 飙升至 $32.25\text{b}$。
3. **硬件内核与延迟现实**：[kv_carry_evict.py](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/allint4/systems/kv_carry_evict.py) 为纯 Python/FP64 参考实现；[main.tex](file:///Users/keyao/.gemini/antigravity/scratch/allint4-conference-hub/01_ICML2027_SparseQuant_KV/paper/main.tex#L540-L545) 的 Triton 内核**仅覆盖原地进位降级**（$4\to 1$: 0.0346 ms；$4\to 3\to 2\to 1$: 0.0982 ms）和 prefix-slice 释放（0.0089 ms），**没有融合的混合精度压缩域注意力内核**——32 层全 $S=1$ 物理 slab 虽实现 3.53× 显存压缩（$1,024\to 290.0\text{ MiB}$），但 eager unpack 解码**比 BF16 慢 2.26×**（0.732 vs 0.324 ms/layer），`U8-Row` eager FP64 VO **比 BF16 慢 2.04×–4.23×**（Dual 慢 3.23×–7.26×）。
4. **Module C 低比特精度已被 KIVI 实测压制**：我方 Table 11（`tab:kivi-skvq`，[main.tex](file:///Users/keyao/.gemini/antigravity/scratch/allint4-conference-hub/01_ICML2027_SparseQuant_KV/paper/main.tex#L857-L885)）的严格配对审计已证实，整块对齐的 per-channel Key `KIVI-Asym-2b` 在 $2.5\text{b}/3.5\text{b}$ 上全面超越我方 `Fixed-Floor INT4`（2K 全 4 项通过 Holm 校正 $p_{\mathrm{Holm}}=0.0312$；8K 79.2%/100% vs 50.0%/75.0%；32K 83.3%/100% vs 58.3%/75.0%）；Table 9（`tab:direct-int4`）同时证实进位嵌套相比 `Direct-INT4` 在固定策略检索上**零精度优势**（5 臂 NIAH 完全打平）。

---

## 1. 论文一精读审计：Calver (2026) — *Runtime-Certified Bounded-Error Quantized Attention* (`2605.20868.pdf`)

### (1) 问题定义与场景
- **核心痛点**：长上下文（8K–128K）单请求自回归解码中，KV 缓存量化仅靠离线平均指标（如 $\Delta\text{PPL}<0.1$）验证，缺乏**单步单头误差上界检测与确定性恢复机制**，导致在检索/结构化推理任务上出现静默灾难性失效（p. 1–2, 15）。
- **定位声明**：**明确不追求原始解码加速**（"The goal is not raw speedups, but enabling safe deployment of aggressive KV compression under strict quality constraints", p. 1），目标场景为 64K+ 长上下文 VRAM 紧张且对质量退化零容忍的部署（p. 25）。

### (2) 误差界数学框架
- **完整覆盖 Key Softmax 扰动 + Value 重建误差**（§4, p. 6–10；证明见 Appendix A, p. 29–30）：
  - 区分三个参考输出：$O_{\mathrm{dense}}$（生产 `torch.scaled_dot_product_attention` / FlashAttention）、$O_{\mathrm{ref}}$（同认证内核跑 FP16 KV）、$O_{\mathrm{quant}}$（认证内核跑量化 KV）。形式界**仅认证** $\|O_{\mathrm{quant}} - O_{\mathrm{ref}}\|_2$（§4.1, p. 6），通过桥接项 $\sum_t a'_t V_t$ 做三角不等式分解（Eq. 4, p. 6）：
    $$\|O_{\mathrm{quant}} - O_{\mathrm{ref}}\|_2 \le \underbrace{\Big\|\sum_t a'_t V_t - \sum_t a_t V_t\Big\|_2}_{E_{\mathrm{key}}} + \underbrace{\Big\|\sum_t a'_t \hat V_t - \sum_t a'_t V_t\Big\|_2}_{E_{\mathrm{val}}}.$$
  - **Value 界（Thm. 4.1 & Cor. 4.2, p. 7）**：写缓存时预计算每块最大 $\ell_2$ 重建误差 $\eta_b = \max_{t\in b}\|V_t - \hat V_t\|_2$，运行时由实际注意力质量 $\rho_b$ 精确求和得 $E_{\mathrm{val}} \le \sum_b \rho_b \eta_b$（Eq. 6）。**关键优势：依赖凸组合性质，与序列长度 $N$ 完全无关**，且理论上是紧的（误差同向对齐时取等号）。
  - **Key Softmax 扰动界（Thm. 4.3, Thm. 4.4 & App. A Lemmas A.1–A.3, p. 7–9, 29–30）**：
    - 逐块逐通道 INT8 误差 $|k_{t,c}-\hat k_{t,c}| \le \sigma_c/2 \implies |\Delta_t| \le \frac{\|q\|_2 \|\sigma^{(b)}\|_2}{2\sqrt{d}} = \Delta_b$（Eq. 8），取头内所有已评分块最大值 $\Delta_h = \max_b \Delta_b$。
    - 证明紧的全序列 Softmax TV 界 $\mathrm{TV}(a, a') \le \tanh(\Delta)$（Lemma A.2, p. 29–30，与 $N$ 无关）及**尾部限制 TV 界** $\mathrm{TV}(a,a') \le \alpha_T(e^{2\Delta}-1)$（Lemma A.3, p. 30，非渐近对任意 $\Delta\ge 0, \alpha_T \in [0,1]$ 成立）。
    - 结合 Thm. 4.4（INT8 块质量估计上界 $\alpha_T \le e^{2\Delta}\hat\alpha_T$，Eq. 14），汇总为 Eq. 15（p. 9）：
      $$\|O_{\mathrm{quant}} - O_{\mathrm{ref}}\|_2 \le 2 V_{\max} e^{2\Delta} \hat\alpha_T (e^{2\Delta}-1) + \sum_b \rho_b \eta_b.$$
      实现中因可选 INT8×INT8 Tensor-Core query 量化引入第三个误差源，将 $e^{2\Delta}$ 保守替换为 $e^{3\Delta}$（Eq. 12, §5.2, p. 8, 10–11）。
- **实数界 vs IEEE-754 有限精度界**：**纯实数算术界**！仅在 P3（p. 9–10）要求 FP32 累加器无溢出，未对浮点舍入误差做外向舍入闭环；反而在 §9.10 & App. B（p. 24, 31–32）暴露出“认证内核与 FlashAttention 算术路径差（$\sim 10^{-7}$ 逐层累积）导致开发版 NIAH 8K 约 4pp–6pp 波动（FP64 标量累加可挽回 ~2pp）”。
- **紧度**：$E_{\mathrm{key}}$ 呈重尾分布（Table 11, p. 20：RULER 64K 预回退候选值中位数 0.217、p95 0.378、max 高达 13.648；128K max 18.141），极值全靠 Rung 3 回退拦截（Table 12 推断返回后 $\le 0.378$，但作者自承尚未单独记录 post-fallback per-head 证书）；$E_{\mathrm{val}}$ 中位数 0.023–0.038、max 被局部启发式压在 0.050 附近，但**无法防止跨 32 层×32 头的残差流误差累积**（导致 8K RULER 掉 6.9pp，§9.4.1, p. 16–17）。

### (3) KV 编码格式与尺度/元数据开销
按 §2.3、§5.1 与 Table 13（p. 3–4, 10, 20），在 $d=128$、块长 $B=16$、值分组 $g=16$ 下（每 KV head 每 token）：
- **Tier-1 VRAM（压缩态）**：
  - Keys（post-RoPE，每块逐通道仿射 INT8）：数据 `128 B`（8 b/elem）+ 每块 $2d$ 个 FP32 scale/offset 摊销 `2×128×4/16 = 64 B`（4 b/elem）= **192 B/tok（12.0 b/elem，占 FP16 Key 的 75%）**；
  - Values（逐 token 逐组 $g=16$ 仿射 INT4）：数据 `64 B`（4 b/elem）+ `2×(128/16)×2 = 32 B` FP16 scale/offset（2 b/elem）= **96 B/tok（6.0 b/elem，占 FP16 Value 的 37.5%）**；
  - 块级值误差与范数注解 $\eta_b, \nu_b$：`8 B / 16 = 0.5 B/tok`（表注 `<1 B`）；
  - **Tier-1 合计：288 B/tok/head（合 9.0 b/elem，Dense FP16 512 B/tok 的 56%）**。
- **Runtime VRAM Scratch 缓冲**：固定大小 LRU 缓存用于缓和 H2D page-in，对称 2048 块占 **4.30 GB**；非对称优化 2048K/256V（64K）占 **~2.3 GB**，2048K/512V（128K）占 **~2.6 GB**（Table 19, 22, p. 19, 23–25）。
- **Tier-2 CPU Pinned RAM（必需品）**：完整未压缩 FP16 K+V 原件 = **512 B/tok/head（100% Dense，128K Llama-3.1-8B 占 17.18 GB）**。总跨层内存（VRAM + Host RAM）为 **800 B/tok/head（156% Dense）**，不含 scratch。

### (4) 在线调度 / 降级 / 回退机制
- **无原地降级/释放**，采用 **两阶段自适应提升 + 四级回退阶梯（Fallback Ladder）**（§3.2–3.4, Alg. 1, p. 4–6）：
  - **Phase 1**：全块 INT8 Key 轻量打分（不读 Value），算块 log-mass $\ell_b$，选累计质量达 $\tau_{\mathrm{cov}}=0.995$ 的 Top-$K^*$ 块（钳制在 $[K_{\min}=2, K_{\max}=128]$），从 Tier-2 CPU RAM 异步 page-in 这些块的 FP16 Key 到 VRAM scratch。
  - **Phase 2**：融合注意力内核对所有块无分支 mask-gated 选 FP16/INT8 Key，配寄存器内解包 INT4 Value 做 FP32 在线 Softmax。
  - **四级回退阶梯**：
    - **Rung 1**：扩大 $K^*$（如翻倍至 $2K_{\max}=256$ 块）压缩尾部 INT8 质量（64K 下几乎每步触发，$K^*$ 均值 218–223，p. 21）；
    - **Rung 2**：局部启发式 $\hat\rho_b \eta_b > v_{\mathrm{tol}}=0.05$ 时从 Tier-2 page-in FP16 Value（非硬全局预算）；
    - **Rung 3（核心创新：排序一致性 + 边界区间检查，§6.1, Eq. 17–18, p. 11–12）**：对比已提升集 $F$ 内 FP16 vs INT8 的 Top-$r$（默认 $r=1$）排序是否一致，并检验尾块上界是否越界 $\ell_b^{\mathrm{int8}} + \Delta > \ell_{(r)}^{\mathrm{fp16}}$；任一失败则**仅对该头**回退调用全 FP16 `torch.scaled_dot_product_attention` 返回 $O_{\mathrm{dense}}$（64K 触发率：PG-19 1.2%、NIAH 2.2%，Table 15, p. 21）；
    - **Rung 4**：整层全头从 CPU RAM 分层暂存（128K 单层约 0.5 GB 临时 VRAM）回退 `SDPA`（64K 实测触发 0 次，Table 15）。

### (5) 硬件内核与系统实现
- **实现栈**：自定义 CUDA/Triton 内核 + Blackwell 原生分块注意力后端（类 FlashDecoding，FP32 在线 Softmax + 跨分块归约，单次内核调用 0.51 ms @ 64K，p. 23）；无 vLLM/CUDA Graph 集成，Python 编排 ranking check。
- **真实延迟与开销分解（RTX PRO 6000 96GB Blackwell + PCIe 5.0×16, Llama-3.1-8B INT8 权重, BS=1, Table 16 & 20, p. 22, 24）**：
  - **端到端解码步长比 Dense SDPA 慢 2.73×–4.76×**：8K `166.3 vs 60.9 ms`（2.73×）、32K `232.2 vs 61.2 ms`（3.79×）、64K `257.4 vs 62.6 ms`（4.11×，H2D 251 MB/step）、128K `346.7 vs 72.8 ms`（4.76×，缓存命中率跌至 87.7%，H2D 644 MB/step）。
  - **64K 步耗时拆解（Table 16）**：非注意力层 39.0%、**Ranking-consistency check（Python 编排）28.3%**、H2D page-in 11.1%、Phase 2 融合注意 8.4%、自适应选择 5.2%、值解压 3.9%、Phase 1 INT8 打分 2.4%、Rung 3 回退仅 1.7%。
  - **VRAM 实测拐点（Table 22 & Fig. 3, p. 21, 25）**：因 GQA 32 个 query 头独立选块导致并集覆盖率极高（64K 并集占 87%、32K 99%、8K ~100%，Table 21），固定 4.30 GB scratch 使 **64K 以下 VRAM 反超 Dense**（8K 4.57×、32K 1.57×、64K 1.07×）；直到 128K 才省 18%（0.82×），采用非对称 2048K/256V（64K）与 2048K/512V（128K）后分别降至 **0.83×**（省 17%）和 **0.72×**（省 28%）。

### (6) 实验规模与实测数字
- **模型与规模**：`Meta-Llama-3.1-8B`（Base，bitsandbytes INT8 权重），单卡 RTX PRO 6000，上下文 **8K / 32K / 64K / 128K**，BS=1 贪心解码（§8, p. 13）。
- **核心实测结果（Tables 3–10, p. 16–19）**：
  - **PG-19（20 chunks/长度）**：全长度与 Dense 噪声内持平，$\Delta\text{PPL}$ 为 `-0.002` (8K), `+0.001` (32K), `+0.001` (64K), `+0.001` (128K)，所有 95% CI 包含 0。
  - **NIAH（10 针/trial, 100 paired trials）**：8K `39% vs 39%` ($p=1.0$)、32K `49% vs 51%` ($p=0.727$)、64K `66% vs 66%` ($p=1.0$)，而无认证 Naive INT8K/INT4V 暴跌至 **8% / 10% / 5%**（McNemar $p<10^{-9}$，Table 4）。
  - **RULER（7 子任务, 20 slices = 140 trials）**：64K `0.901 vs 0.885` ($\Delta=+0.015$)、128K `0.783 vs 0.779` ($\Delta=+0.004$)；但 **8K 显著退化 `-6.9pp`**（`0.839 vs 0.908`, 19 critical failures，集中在 VT `-0.250`、CWE `-0.140`、FWE `-0.117`，Table 8），**32K 轻度退化 `-1.9pp`**（`0.860 vs 0.878`）。消融（Table 9）证实扩大 $K_{\max}$ 到 512 无效，改用 FP16 Value 或压紧 $v_{\mathrm{tol}}=0.02$（32K 延迟增 9%）可消除差距。

### (7) 双方硬短板
- **Calver 硬短板**：(a) 强依赖 100% CPU RAM 副本，且 64K 以下 VRAM 反超 Dense；(b) 端到端慢 2.7×–4.8×（含 28.3% Python ranking 编排与 PCIe H2D）；(c) 纯实数界，不认证 kernel 数值路径差，且 $E_{\mathrm{val}}$ 为局部启发式导致短上下文值敏感任务显著掉分；(d) 仅测单模型（Llama-3.1-8B INT8 权重），无渐进空间压缩（Tier-1 固定 56%，$g=32$ 出现 +26.4 PPL 悬崖，p. 27）。
- **我方硬短板（相对 Calver）**：(a) Thm. 2 完全不覆盖 Key Softmax 扰动，也没有排序一致性/注意力稀释检测；(b) $L_{\max}^{\mathrm{guard}}$ 被 $|\mathcal{A}|$ 项卡死在 $\le 2,668$，无法像 Calver 那样在 64K–128K 下保持长度无关的误差界；(c) 未在 RULER（VT/CWE/FWE）和 128K PG-19/多针 NIAH 上验证。

### (8) 全面超越 vs 真实窄增量
- **Calver 全面超越我们的地方**：完整 Key→Softmax→Value 长度无关误差分解（Thm. 4.1–4.4 + Lemma A.3）、非均匀精度注意力稀释机理发现与边界区间排序检校（§6.1）、8K–128K PG-19/NIAH/RULER 统计显著性配对实验（含 McNemar 检验）。
- **我方真实窄增量**：(1) **IEEE-754 有限精度外向舍入闭环**（零-$\log_2$、FP32 除法与归约误差严格纳入，213.91M 行 0 违例），而 Calver 停留在实数界并留有 4pp 算术路径黑盒；(2) **零 CPU RAM 副本 + 真实物理显存压缩 3.53×（290 MiB vs 1024 MiB）**（Module C，尽管未获 Thm. 2 认证），而 Calver 在 8K/32K 反增 VRAM 到 4.57×/1.57× 且外挂 100% Host RAM。

### (9) 对我方 ICML 稿与方向 A 纯整数 KV 系统的具体启示
1. **ICML 稿引用与定位**：正面承认 Calver 的两项分解覆盖 Key Softmax 扰动且长度无关，精准对比我方窄增量（IEEE-754 有限精度闭环 + 无 Host RAM 副本）。
2. **方向 A 数学升级（最直接的高杠杆改造）**：**立刻去掉 Thm. 2 中的 $|\mathcal{A}|$ 因子！** 观察 Calver Thm. 4.1/Cor. 4.2 为何长度无关：它利用了 $\sum_{j} A_{ij} = 1$ 的凸组合性质，把每项误差直接按 $A_{ij} \epsilon_{x,j}$ 加权（只需 $\epsilon_{x,j} \le T_{\mathrm{eff}}$ 即可整行保证 $\sum_j A_{ij}\epsilon_{x,j} \le T_{\mathrm{eff}}$），而我方 Thm. 2 强行按 $\frac{1-\theta}{|\mathcal{A}|}$ 等分导致 $S_{\mathrm{req}}$ 随 $\log_2|\mathcal{A}|$ 恶化！改用权重加权分配可将 VO 的 $L_{\max}^{\mathrm{guard}}$ 从 2,668 解放到 $128\text{K}+$。同时可将 Calver 的 Lemma A.3（尾部限制 TV 界）外向舍入化，构造首个“Key+Value 全链路 IEEE-754 认证界”。
3. **方向 A 检索安全警示**：Calver 证明“混合精度导致尾部 Key 分数变准反而稀释针尖注意力”（App. B, p. 31），这直接提醒我方未来在纯整数混合深度 KV（如不同 token 用不同 $S\in\{1..4\}$）上，必须引入廉价的整数级 Top-$r$ 边界一致性检查，避免静默检索崩溃。

---

## 2. 论文二精读审计：ReadKV (2026) — *Read What Matters: Query-Adaptive Quantization for KV Caches* (`2610.11245.pdf`)

### (1) 问题定义与场景
- **核心痛点**：KV 缓存具有**写一次、读多次（write-once, read-many）**不对称性，且不同解码 query 关注不同的 Key 通道与 Value token；固定码率量化把“存储比特 $W$”与“每 query 读取比特 $R$”强耦合（§1, Fig. 1, p. 1–2）。
- **场景定位**：面向**读带宽受限**的长上下文/大 batch 解码（在 $B_w/M$ 很小的 regime 下通过 $R < W$ 压降 HBM 读取流量，App. A.6, p. 20–21），**明确不追求极限容量压缩**（$W=8$ 保留 50% FP16 容量，大于 2–4 bit 固定码）。

### (2) 误差界数学框架
- **信息论模型与分离定理（§2, §4.1–4.2, App. C & E.1）**：
  - 在 Yao 1-bit 静态单元探针模型下建立 5 类 reader 层次（Prop. 4–6, Table 1, p. 3, 25–26）。
  - **Thm. 1（Key 变换稀疏查询分离，p. 7, 29–30）**：在正交变换后 $k$-稀疏查询族 $\mathcal{Y}_{U,k}$ 上，ReadKV 最坏 MSE $\le k\epsilon_L^2/d$，任何 $r$ 次探针的 query-independent branching reader 下界 $\ge 2^{1-2r/d}/(\pi e d)$；在 $(W=8, R=2), d=128, k=32$ 下分离比 $>4.85\times$。App. E.1.3（p. 33）诚实构造反例证明**去掉变换稀疏性后，该确定性 $(8,2)$ 编码在全单位球上甚至不如简单随机舍入 2-bit query-oblivious 编码（$0.2605 > 1/9$）**。
  - **Thm. 2（两阶段注意力端到端分离，p. 8, 31–33）**：构造 2-token 显式注意力族，ReadKV 用 2 bit Key 探针确定高注意力 token 再把 $8m$ bit 全给该 Value，误差 $<9.50\times 10^{-5}$，而任意 query-independent reader 下界 $>2.285\times 10^{-4}$（$m=128$ 时分离比 $>9.52\times$）。
- **阶段分配最优性与注意力输出误差证书（§4.3, Thm. 3, Prop. 8, Lemma 11, Prop. 12, Cor. 13, p. 8–9, 34–41）**：
  - **Prop. 8（精确整数分配，p. 34）**：单位成本、边际失真增益单调递减（$\Delta_1 > \dots > \Delta_8 > 0$，由 Lemma 7 对部署的 FP32 Lloyd 树数值验证，p. 26–27）时，贪心选最大加权边际增益 $a_i[D(t_i)-D(t_i+1)]$ 精确最小化对角代理目标 $S_K(t^K)$ 和 $S_V(t^V;\hat\alpha)$（本质是经典 Fox 1966 / Shoham-Gersho 1988 边际分配，作者在 §6 & App. B.5 坦承非独立新算法；Prop. 10 证明与连续反向注水差因子 $\le \kappa_{\mathrm{int}} \approx 1.264$）。
  - **Thm. 3 & Prop. 12（确定性注意力误差证书，p. 9, 37–41）**：覆盖 Key Softmax 扰动（利用 Softmax 1/2-Lipschitz：$\|\alpha-\hat\alpha\|_2 \le \frac{1}{2}\|z-\hat z\|_2$, Lemma 11）与 Value 误差：
    $$\sum_h \|o_h - \hat o_h\|_2^2 \le \beta_K \min_{t^K \in \mathcal{T}_K(B_K)} S_K(t^K) + \beta_V \min_{t^V \in \mathcal{T}_V(B_V)} S_V(t^V; \hat\alpha_{\mathrm{ReadKV}}),$$
    其中 $\beta_K = \max_h \frac{1}{2}\|V_{g(h)} - \mathbf{1}_T c_h^\top\|_{2\to 2}^2 \kappa_{K,h}\gamma_{K,h}$，$\beta_V = \max_h 2\kappa_{V,h}\gamma_{V,h}$，$\kappa$ 为归一化残差 Gram 矩阵最大特征值，$\gamma$ 为真实/校准对角误差比。
- **关键局限（实数 vs 有限精度 & 紧度/可用性）**：
  - **纯实数算术**，完全不分析 IEEE-754 有限精度舍入。
  - **纯离线事后证书（offline a posteriori certificate）**：计算 $\kappa, \gamma$ 必须访问全精度 KV（p. 9, 41 明确承认），**无法用于运行时认证或触发回退**。
  - **代理目标与真实误差脱节**：App. F.7（p. 47）实测表明，对角代理忽略的交叉项在 Key logit 误差中仅占 1.2%–2.1%，但在 **Value 加权误差中高达 64.6%（Qwen3B）和 72.6%（Qwen7B）**；且跨头物理尺度加权 $s_g = \sum_c (\sigma_{g,c}^V)^2$ 与 $s_g=1$ 相比 NLL 变化 $<0.001$ nats，说明代理只适合排序而非定量认证。

### (3) KV 编码格式与尺度/元数据开销
- **编码格式（§3.1, App. D.1, p. 4, 26–27）**：
  - 固定随机正交 Hadamard-Sign 旋转矩阵 $U_K, U_V \in \mathbb{R}^{d_h \times d_h}$（所有 token 共享，不占每 token 空间）；
  - 离线校准的 per-(layer, head, channel) 均值 $\mu$ 与标准差 $\sigma$（标准化 $z = (x'-\mu)/\sigma$），**无任何每 token 或每块动态 scale/zero-point**；
  - 共享标准高斯 $\mathcal{N}(0,1)$ 拟合的 8 层嵌套 **Lloyd 二叉树**（256 叶节点，按 bit-plane 存储，任意前缀深度 $t \in \{0..8\}$ 对应一个条件均值重建值，$t=0$ 重建为校准均值）。
- **精确字节/bit 开销（App. A.1 & Tables 2–4, p. 11–14, 18–19）**：
  - 因彻底免除 per-token/per-block scale，$(W=8, R=4)$ 无豁免全层压缩时，保留容量为 Dense FP16 的 **50.0%–50.1%**（即 **8.01 b/elem**，合 256.5 B/tok/head @ $d=128$），其中 0.1% 仅为共享校准数组与 256-entry 码本的摊销；
  - 逻辑读开销：$(8, 2)$ 为 **12.5%–13.1%**（约 2.0–2.1 b/elem），$(8, 4)$ 为 **25.0%–25.6%**（约 4.0–4.1 b/elem），首尾两层豁免版 $(8,4)^\dagger$ 为 31.5%–36.0% 读 / 54.3%–57.2% 容量；
  - **隐藏工作区代价（App. G.2, p. 49）**：8K BS=1 单层 GPU 内核保留 payload 8.00 MiB，但需要 **3.87 MiB 临时 workspace**（占 payload 近 48%，而 TurboQuant 仅需 0.45 MiB）。

### (4) 在线调度 / 降级 / 回退机制
- **不改写、不降级、不回退存储缓存**（只读不变的 $W$-bit 缓存），采用 **两阶段 `staged(2)` 查询自适应读取**（Alg. 1, p. 5–6）：
  - **Stage 1（Key 通道定深）**：旋转 query $q'_h = U_K q_h$，计算组共享 Key 通道重要度 $a_{g,c}^K = \sum_{h\in S(g)} (q'_{h,c}\sigma_{g,c}^K)^2$（Eq. 2），运行最大堆贪心 `ChooseDepths`（复杂度 $O(N + B\log N)$）在预算 $B_K$ 内为每通道选前缀深度 $t_{g,c}^K \in \{0..W\}$（跨所有 $T$ token 共享），拉取 bit-plane 重建 $\hat K$ 并计算近似注意力 $\hat\alpha$。
  - **Stage 2（Value token 定深）**：用平方近似概率 $a_{g,j}^V(\hat\alpha) = s_g \sum_{h\in S(g)} \hat\alpha_{h,j}^2$（Eq. 3）再次贪心分配预算 $B_V$，为每 token 选深度 $t_{g,j}^V \in \{0..W\}$（跨所有 $d_h$ 通道共享），拉取前缀重建 $\hat V$ 并反旋转输出 $U_V^\top \sum_j \hat\alpha_{h,j}\hat V_{g(h),j}$。
  - **注意分裂**：质量实验用的是**灵活 reader**（跨头池化预算、允许 $t=0$、在 dev 集上调优不等 K/V 比例如 $(R_K,R_V)=(3,1)$）；而 GPU 延迟评测用的是**受限 reader**（强制每头独立预算、等 K/V 率、最小深度 $\ge 1$、2-token value packet，§5.1 & App. F.8, p. 13, 48）。

### (5) 硬件内核与系统实现
- **评测范围极窄**：仅实现了**单层**解码 GPU 内核并在 NVIDIA A10G 上做 CUDA Graph 复放（2K/8K/32K, BS=1/4，Table 4 & 11–12, p. 14, 48–50），**无端到端整模型/Serving 吞吐实测**（§7 自承）。
- **单层实测数据（A10G, 8K, BS=1, Table 4 & 12, p. 14, 50）**：
  - **延迟**：ReadKV `(8, 2)` `0.093 ms` 较 TurboQuant K4/V4 `0.154 ms` **快 39%**，但**仍比 Dense SDPA (`0.051 ms`) 慢 1.82×**，且比 `Full Reader (4,4)` (`0.070 ms`) 慢 33%；ReadKV `(8, 4)` `0.105 ms`（慢 Dense 2.06×）；32K BS=1 下 `(8,2)` `0.304 ms` vs Dense `0.168 ms`（慢 1.81×）vs TurboQuant `0.625 ms`（Table 11）。
  - **物理 DRAM 流量（Table 12, warm/evicted）**：ReadKV `(8, 2)` 读 `2.80/2.74 MiB`（比 TurboQuant `7.28/7.92 MiB` 省 **62%–65%**，比 Dense `17.73/17.86 MiB` 省 84%），但因中间缓冲区写流量高达 `4.67/4.73 MiB`（大于 Dense 的 3.12 MiB 与 TurboQuant 的 2.10 MiB），总流量 `7.47 MiB` 仅比 TurboQuant 省 20%–31%，`(8, 4)` 总流量 `9.71 MiB` 甚至高于 TurboQuant warm（9.38 MiB）。

### (6) 实验规模与实测数字
- **模型**：6 个基础模型（Qwen2.5-3B/7B/14B、Yi-1.5-6B、DeepSeek-LLM-7B、Mistral-7B-v0.3）+ 2 个指令模型（Qwen2.5-7B-Instruct、Mistral-7B-Instruct-v0.3）。
- **上下文长度**：C4 **2,048** tokens（32 篇）、LongBench **3,500 / 7,500** tokens（Qasper/HotpotQA/2WikiMQA 各 100 题，Dense prefill）、Passkey **4K / 8K**（200 trials）；**未测 16K–128K 质量**。
- **核心数字（Tables 2–3, 6–10, p. 11–12, 44–48）**：
  - **C4 PPL（Table 2）**：无豁免 `ReadKV (8,4)` 全 6 模型 $\Delta\text{PPL} \le +0.66\%$（+0.19% 到 +0.66%），优于同读预算的 `Full Reader (4,4)`（+1.34% 到 +3.44%）与 `KIVI 2-bit`（+2.11% 到 +4.84%）；加首尾 2 层豁免的 `(8,4)`† 为 +0.09% 到 +0.22%，全胜 TurboQuant†（+0.45% 到 +1.74%）。但低读率 `(8,2)` 在非 Qwen 家族显著退化（Yi +10.16%、DeepSeek +6.27%、Mistral +11.24%）。
  - **LongBench 7.5K（Table 3）**：`(8,2)` $\Delta\text{F1} \in [-0.66, +1.46]$，逻辑读仅 12.5%–12.6%，全胜 KIVI 2-bit；`(8,4)` 最大掉 0.98 F1。
  - **Passkey 4K/8K（Table 8 & App. F.8）**：灵活版 `(4,2)/(8,2)/(8,4)` 均 **200/200**；但**一旦切到实际测速的受限 GPU reader，8K Passkey 立即腰斩至 100–101/200**（p. 48），C4 NLL 恶化 +0.0795/+0.0694 nats（Table 10）。

### (7) 双方硬短板
- **ReadKV 硬短板**：(a) **质量与测速内核严重割裂**（质量表用灵活 reader，测速用受限 reader，而受限 reader 在 8K Passkey 直接崩掉一半）；(b) Thm. 3 只是离线事后界，且 Value 对角代理漏掉 65%–73% 交叉误差；(c) 依赖离线校准的 $(\mu,\sigma)$ 和随机旋转，且非 Qwen 家族在 $R=2$ 下 C4 PPL 暴涨 6%–11%；(d) 不减少保留容量（始终 50% FP16，不支持在线降级释放），无 16K+ 质量实验和端到端整模型测速；(e) 单层仍慢于 Dense SDPA 1.8×–2.1× 且中间写流量反超 Dense。
- **我方硬短板（相对 ReadKV）**：(a) Thm. 2 完全不给 Key 通道做查询自适应读取，也不覆盖 Key 误差；(b) 我方 Module C 每 32 元素付 0.50b FP16 scale，而 ReadKV 靠 Hadamard 旋转+离线校准把每 token scale 元数据降到几乎 0（仅 0.1% 摊销）；(c) 我方未给出信息论层面的 query-adaptive vs query-independent 分离下界，且尚未测 Qwen2.5/Yi/DeepSeek/Mistral 6 模型谱系与 LongBench QA。

### (8) 全面超越 vs 真实窄增量
- **ReadKV 全面超越我们的地方**：清晰的 $(W, R)$ 双预算信息论建模与极小极大分离定理（Thm. 1–2）、涵盖 Key 通道+Value token 的两阶段查询自适应读取、Hadamard 旋转 + 共享 Lloyd 树消除 per-token scale、真实单层 CUDA Graph 内核测出物理 DRAM 读下降 62%–65%（对比 TurboQuant 快 39%）、6 模型跨家族 C4 + LongBench 评估。
- **我方真实窄增量**：(1) **可在线执行的 IEEE-754 有限精度整行证书**（Thm. 2(3)，无需全精度 KV 事后计算 $\kappa, \gamma$，不依赖 65%–73% 失准的对角代理）；(2) **真正的存储容量在线回收**（Module C 物理 GPU slab 3.53× 缩减至 290 MiB，且支持 $S=0$ 剪枝），而 ReadKV 只能降读流量、始终占用 50% 容量；(3) **无离线数据校准依赖**（纯在线动态尺度，无 ReadKV 的分布漂移/跨模型校准风险）；(4) **精确零态（Exact Zero）与非凸下凸包 MCKP（Thm. 1）**（ReadKV 的 Prop. 8 强依赖单位成本 + 边际递减假设，App. E.2.1 p. 34 自己指出非递减或不等成本时其贪心失效，而我方 Thm. 1 正是解决不等成本与非凸 $d_{1,i}\ge 0.5$ 重尾通道的下凸包对偶界）。

### (9) 对我方 ICML 稿与方向 A 纯整数 KV 系统的具体启示
1. **ICML 稿精准对位**：
   - 在 Related Work 中精准区分：ReadKV 的 Thm. 3 是**离线实数事后证书**（需要全精度 KV 算 $\kappa, \gamma$，且 Value 交叉项占 65%–73%），而我方 Thm. 2 是**在线可判定、零-$\log_2$、IEEE-754 有限精度证书**；ReadKV 的 Prop. 8 仅适用于单位成本+递减增益（无法处理我方 Thm. 1 发现的 Qwen3-4B 7,681 个非凸 $d_{1,i}\ge 0.5$ 通道及非等步长成本）。
   - 同时警惕 ReadKV 暴露的审稿陷阱：**绝不能把“灵活模拟版质量”和“受限内核版速度”混为一谈**——我方目前已有诚实标明 eager 延迟的良好习惯，未来写融合内核必须保证评测与内核策略 100% 比特对齐。
2. **方向 A 纯整数 KV 系统启示**：
   - 借鉴 ReadKV 的 **Hadamard 整数/符号旋转（Walsh-Hadamard 仅需加减与右移！）** 做 Key 通道预处理：不仅能压平离群通道，还能大幅削减甚至消除高昂的 per-block FP16 scale 存储开销；
   - 警惕 ReadKV 单层 3.87 MiB 中间写流量的教训：我方若实现 `U8-Row` 或渐进 bit-plane 注意力内核，**严禁把中间分数/解包矩阵写回 HBM**，必须在 SRAM/寄存器内完成 bit-plane 拼接与在线 Softmax 融合！

---

## 3. 论文三精读审计：RefineKV (2026) — *Query-Adaptive KV Cache Compression via Attention-Error Bounds* (`2611.28171.pdf`)

### (1) 问题定义与场景
- **核心痛点**：作者先做了一个极具说服力的经验解剖（§2, Fig. 1, p. 2–3）：在 90% 注意力质量下，单个 query 平均只需访问 **17.6%** 的 KV，但不同 query 所需子集的**并集覆盖高达 96.4%**（剔除最近 64 局部 token 后依然巨大）。因此静态驱逐（H2O/SnapKV/TOVA）不可避免丢失远期信息。
- **场景定位**：**不减少显存容量（保留 100% 全精度 BF16 KV）**，专攻 64K–128K 长上下文单请求解码时的 **KV 读带宽瓶颈与端到端 TPOT 加速**。

### (2) 误差界数学框架
- **完整覆盖 Key Softmax 质量重分布 + 簇内 Value 失真（§3.2, App. A, p. 4, 13–20）**：
  - 将缓存划分为连续簇 $C \in \mathcal{C}$（默认 $|C|=32$），用均值 $(\bar k_C, \bar v_C)$ 作粗代表（近似 logit $s_C + \log|C|$）。
  - **Eq. 3 & Lemma A.1（核心源头重排引理，p. 4, 14, 16–17）**：将全近似误差分解为簇间质量重分布 $(o-\tilde o)$ 与簇内值失真 $(\tilde o-\hat o)$，并精妙地把全局耦合的 $p_C-\hat p_C$ 按“谁引发了 $\Delta z_C = z_C - \hat z_C \ge 0$”精确重排为：
    $$o - \tilde o = \sum_{C\in\mathcal{C}} \hat p_C \frac{m_C - 1}{\sum_{C'\in\mathcal{C}} \hat p_{C'} m_{C'}}(v_C - \tilde o), \quad m_C = \frac{z_C}{\hat z_C} \ge 1.$$
  - 定义簇内最大 logit 偏离 $\delta_C = \max_{i\in C}|q^\top(k_i - \bar k_C)/\sqrt{d}|$，证明 $m_C \le \cosh(\delta_C)$（Lemma A.2, p. 17–18）及簇内权重偏离均匀的 $\ell_1$ 界 $\sum_{i\in C}|w_{i|C} - \frac{1}{n_C}| \le 2\tanh(\delta_C/2)$（Lemma A.3, p. 18–19）。
  - 用可计算上界 $\delta_C^{\mathrm{bound}} \ge \delta_C$（Box 界 Eq. 83 或对角椭球界 Eq. 87，App. A.7, p. 19–20）替换 $\delta_C$，得 Eq. 4（p. 4, 16）：
    $$\|o - \hat o\|_2 \le 2\sum_{C\in\mathcal{C}} \underbrace{\hat p_C \left( V_{\max} \frac{\cosh(\delta_C^{\mathrm{bound}})-1}{\sum_{C'}\hat p_{C'}\cosh(\delta_{C'}^{\mathrm{bound}})} + V_C \tanh\!\left(\frac{\delta_C^{\mathrm{bound}}}{2}\right) \right)}_{\text{Risk Score } R_C}.$$
- **实数界 vs IEEE-754 界 & 灾难性紧度实测（极其关键的审计发现）**：
  - **纯实数算术界**，无任何浮点误差分析。
  - **在真实数据上几乎 100% 空洞（Vacuous）！** 作者在 App. C.4.1 Table 11（p. 25–27）极其诚实地自爆：真实精确 $\delta_C = 4.17 \pm 1.79$，而可计算的 Box 界 $\delta_C^{\mathrm{box}} = 21.92 \pm 5.31$（椭球界 $23.48 \pm 7.59$），导致 $\cosh(22) \approx 1.8\times 10^9$，**Eq. 4 总上界在 99.5%–99.8% 的注意头上直接超过平凡上界 $2V_{\max}$！**
  - **实质退化为启发式排序分**：在大 $\delta$ 下，$R_C$ 数值退化为 $\tilde R_C = V_{\max}\mathrm{softmax}_C(\log \hat p_C + \delta_C) + \hat p_C V_C$（Eq. 93），两者在 96.4%–97.7% 头上选出**完全相同的簇**（Jaccard 0.9991–0.9999，精度差 $\le 1.1$ 分，Table 11–12）。
  - **非运行时认证**：只做一轮全粗态打分，展开部分簇后 Softmax 归一化分母改变，**不再对最终混合输出提供有效上界**（§7 "Mixed-state re-scoring" 自承，p. 10）。

### (3) KV 编码格式与尺度/元数据开销
- **完全无量化**：原始 KV 全量以 BF16 存储（`512 B/tok/head` @ $d=128$）。
- **附加聚类元数据（每 $|C|=32$ tokens 簇，§4 & App. A.7, B.2, p. 5, 19–20）**：
  - 均值代表 $(\bar k_C, \bar v_C)$：`4d B = 512 B/cluster`（均摊 `16 B/tok`）；
  - Box 摘要 $(k_C^{\min}, k_C^{\max})$：`4d B = 512 B/cluster`（均摊 `16 B/tok`）；（椭球摘要改为 1 向量 $w_C$ + 1 标量 $\rho_C$，均摊 `8 B/tok`，但精度低 1.37–5.28 分，Table 2）；
  - 最大值范数 $V_C$ + 有效 token 计数：`~8 B/cluster`（均摊 `0.25 B/tok`）。
  - **总 VRAM 占用**：约 `512 + 32.25 = 544.25 B/tok/head`（**约 106.3% Dense BF16**，不减反增！）。

### (4) 在线调度 / 降级 / 回退机制
- **无缓存降级、无回退**：Prefill 后静态按连续 32 token 分簇并计算一次摘要（可选缓存最后 $Q$ 个 prompt query 选中的 anchor 簇，默认 $Q=0$，App. B.1, p. 20）。
- **解码期两级分辨率展开**：每步用当前 query 扫所有簇摘要算 $R_C$，采用 **GQA-any**（组内任一 query 头 $R_C > \tau$ 即展开，优于 GQA-mean，Table 3）生成 GPU 驻留选择掩码；$R_C > \tau$ 的簇加载精确 BF16 KV，其余簇只贡献单个代表 $(\bar k_C, \bar v_C)$（logit 加 $\log|C|$），新生成后缀始终精确计算。展开比例随上下文增长自然下降（Llama-3.1-8B RULER $\tau=0.01$：16K 52.8% $\to$ 32K 32.8% $\to$ 64K 18.7% $\to$ 128K **11.2%**；$\tau=0.1$ 仅 **4.0%**，Table 15, p. 28）。

### (5) 硬件内核与系统实现
- **四篇中长上下文单请求解码加速最扎实的实现**（App. B.2, C.2.4–C.2.5, p. 20–21, 23–24）：
  - 自定义 **Triton block-selection 内核** + **Triton 混合稀疏注意力内核**（直接按 GPU 掩码对展开块读原始 KV、未展开块读代表、后缀读精确 KV，三路用在线 Softmax 融合，BF16 Tensor-Core 矩阵乘 + FP32 累加）；
  - 预分配静态 KV cache + 中间 workspace 复用 + **全步 CUDA Graph 捕获**（含路由、注意力、MLP、KV 更新全流程）。
- **实测端到端延迟与拆解（RTX PRO 6000 Blackwell, BS=1, Llama-3.1-8B 128K, Fig. 5 & Tables 3, 14–15, p. 8–9, 28）**：
  - **BF16**：Full Attention TPOT `24.78 ms`（Attn 11.72 ms + GEMV 10.76 ms + Other 2.30 ms）$\to$ RefineKV `14.89 ms`（**Attention 加速 7.61×，端到端 TPOT 加速 1.66×**；默认 $\tau=0.01$ 为 `15.68 vs 24.43 ms` = **1.56×**）；
  - **FP8 权重 GEMV**：Full `19.52 ms` $\to$ RefineKV `9.76 ms`（**Attention 加速 8.14×，端到端 TPOT 加速 2.00×**）；
  - **Eager 模式（无 CUDA Graph）**：加速比仅低 3%–6%（1.49×–1.59× on Llama，1.15×–1.23× on Qwen，Table 14）；
  - **短上下文瓶颈（Table 15, p. 28）**：16K 仅 **1.01×**（`14.46 ms` 中 Attention 仅占 ~2 ms 且展开 52.8%），32K 仅 **1.07×**，64K 起显效（**1.24×**），128K 达 **1.56×–1.67×**。

### (6) 实验规模与实测数字
- **模型**：`Llama-3.1-8B-Instruct`（32L, GQA 32/8）、`Qwen2.5-7B-Instruct`（28L, GQA 28/4, static YaRN 4×）、`Qwen2.5-14B-Instruct`（48L, GQA 40/8，App. C.5, p. 27）。
- **基准与长度**：三大权威 128K 长上下文套件——**LongBench**（16 任务, 3,750 样本）、**RULER-128K**（全部 13 任务, 260 样本）、**HELMET**（全部客观评测任务），对比 Full、SnapKV、StreamingLLM、PyramidKV、Quest、Double-P（§5.1, App. C.2.2–C.2.3）。
- **核心结果（Tables 1, 13, 16, p. 8, 27, 29）**：
  - **Llama-3.1-8B ($\tau=0.01$, 128K)**：LongBench `48.87 vs 48.86`（$\Delta=+0.01$, 1.55×）、HELMET `68.43 vs 69.10`（$\Delta=-0.67$, CI 含 0, 1.43×）、RULER `70.19 vs 73.37`（$\Delta=-3.17$, CI $[-5.44,-1.02]$，掉分集中在 MK2/MK3，加 $Q=32$ anchor 恢复到 `72.99`, 1.42×, Table 4）；$\tau=0.1$ 下 RULER/HELMET 跌 10.8/12.3 分但提速到 1.67×/1.56×。
  - **Qwen2.5-7B ($\tau=0.01$, 128K)**：LongBench `49.23 vs 49.34`（1.18×）、HELMET `54.48 vs 54.57`（1.13×）、RULER `65.28 vs 65.88`（1.19×，全面压制 SnapKV-25% 的 51.05）。
  - **Qwen2.5-14B ($\tau=0.01$, RULER-128K, Table 13)**：`71.97 vs 72.96`（$\Delta=-0.99$, CI 含 0, **1.39×** TPOT 加速 `29.56 vs 40.98 ms`），碾压 SnapKV-25%（`68.44`）。
  - **相关性验证（Table 5, p. 22）**：控制 $\hat p_C$ 后，Box $R_C$ 与真实簇误差 $\|o_C-\hat o_C\|$ 的偏 Spearman 相关达 **0.49**（Quest 仅 0.32，$\hat p_C\|\bar v_C\|$ 仅 0.06，oracle $\delta_C$ 达 0.81）。

### (7) 双方硬短板
- **RefineKV 硬短板**：(a) **完全不省显存（反增 6.3% VRAM）**，无法缓解多请求并发或显存墙；(b) **理论界在工程中 99.5%–99.8% 空洞（超过 $2V_{\max}$）**，且单轮打分后不构成混合输出的严格证书；(c) 16K–32K 短中上下文几乎无加速（1.01×–1.07×），且 BS=1 单请求评测、无批处理/Serving 场景；(d) 连续分簇在长距离语义跳跃或视觉 2D patch 下摘要偏松。
- **我方硬短板（相对 RefineKV）**：(a) 无融合 Triton 混合注意力内核与 CUDA Graph，我方 eager 延迟反而慢 2×–4×，而 RefineKV 实打实做到 7.6× 注意力加速与 1.56×–2.00× 端到端 TPOT 加速；(b) 我方未覆盖 Key Softmax 扰动，也没有在 128K LongBench/RULER/HELMET 上评测；(c) 我方 Module C 属于不可逆丢弃/降级，在多查询访问不同远期片段时存在永久信息损失风险（RefineKV Fig. 1 揭示的 96.4% union 问题）。

### (8) 全面超越 vs 真实窄增量
- **RefineKV 全面超越我们的地方**：工业级 Triton 稀疏混合注意力内核 + CUDA Graph 端到端真实加速（1.56×–2.00× TPOT）、128K 三大长上下文综合基准评测、巧妙的源头重排误差分解（Lemma A.1）同时覆盖 Key 质量重分布与簇内值失真。
- **我方真实窄增量**：(1) **非空洞、严格零违例的真实数值认证**——我方 Thm. 2(3) 在 213.91M 行上最大误差/上界比达 **0.7524 (Dual) / 0.9886 (VO)**（紧贴 1.0 且严格 $<1.0$），且包含全部 IEEE-754 浮点误差，而 RefineKV 的 Eq. 4 在 99.5%–99.8% 头上超过平凡界 $2V_{\max}$、退化为排序启发式；(2) **真实显存容量压缩 3.53×**（Module C 物理 slab 290 MiB vs 1024 MiB），而 RefineKV 占 106.3% BF16 显存。

### (9) 对我方 ICML 稿与方向 A 纯整数 KV 系统的具体启示
1. **ICML 稿强力防线**：审稿人若拿 RefineKV 质疑我方误差界，可直接一剑封喉地指出：RefineKV 保留 106% BF16 VRAM（不省内存），且其自测 Table 11 表明其理论界在 99.5%–99.8% 头上超过平凡界 $2V_{\max}$ 仅作启发式排序；我方 Thm. 2 虽限定固定 $A$，但给出了**非空洞（实测紧度 0.9886）的 IEEE-754 有限精度认证**，二者目标与保证级别截然不同。
2. **方向 A 纯整数 KV 系统启示**：
   - **正交组合路线**：RefineKV 的“32-token 连续簇粗代表 + 选块展开”完全可以叠加在我方的“纯整数 bit-plane 物理 slab”之上！粗层放 INT4 簇均值代表，高风险簇展开到 $S=1$ 或 $S=2$ 甚至 $S=4$ bit-plane，既省 VRAM（克服 RefineKV 106% 显存墙）又降 HBM 读带宽（克服我方全读瓶颈）。
   - **CUDA Graph + 静态预分配静态表**：必须像 RefineKV（和 Downshift）那样从第一天就以**固定地址静态缓存 + GPU 驻留掩码 + CUDA Graph 兼容**来设计我方 Triton 注意力内核，彻底消灭 eager unpack 2.26× 倒挂。

---

## 4. 论文四精读审计：Downshift (2026) — *Dynamic KV Cache Quantization to Avoid Preemption in LLM Serving* (`2612.18060.pdf`)

### (1) 问题定义与场景
- **核心痛点**：连续批处理 LLM Serving 引擎（vLLM/SGLang）在突发到达（Azure code / BurstGPT / Agentic）与不可预测长推理输出（如 DeepSeek-R1/Qwen3 思考链、以及 KV 需求放大 4× 的 Looped LLM 如 Ouro-1.4B）下，即便准入时显存充足，解码中途仍会耗尽 KV 池，被迫抢占重算（32K 停顿 2.8 s ≈ 60 步）或 CPU swap（停顿 ~145 ms 且高负载下抢占放大 28×，§1–2, §4.3, Fig. 9, p. 1–3, 10）。
- **核心洞察（Observation #1–3, §2.3–2.4, App. C）**：突发过载短暂且浅（BurstGPT 73 个最忙小时的 165 次过载中，96% $\le 1.6\times$、99% $\le 2.0\times$ FP8 池容量，App. D, p. 22）；固定 KV 精度必然撞上**显存上限 $N_{\mathrm{mem}}(\beta)$** 或 **TPOT 算力上限 $N_{\mathrm{comp}}$**，二者交汇的**岭点 $\beta^\star$ 随负载/GPU/上下文长度动态漂移**（Qwen3-8B RTX PRO 6000 约 5.9–6.4 b/val，H200 降至 4.4 b/val，小模型 2.8–3.3 b/val，App. C, p. 22）。因此必须将 **KV 数据类型提升为运行时可原地修改的系统原语**。

### (2) 误差界数学框架
- **零正式误差界**：全文**没有任何注意力输出或重建误差界定理**，也没有有限精度舍入界。
- **质量控制与精确性手段**：
  - 经验 KL 散度引导的**离线逐层降级排序（profiled layer order）**：按逐层量化伤害从小到大降级，相对随机顺序把 INT4$\to$K4V2 附加 KL 降低 **37%–79%**（§5.2, Fig. 11, p. 11）；
  - **可选延迟验证（Deferred Verification, DV，§3.5, p. 6–7）**：用类似自投机解码的机制，把降级后的 token 暂扣为 provisional，压力缓解后从 CPU 镜像恢复被丢弃的低比特平面并重跑 INT8 前向校验，**实现与未降级 INT8 基线 100% 比特级一致**（涵盖贪心与基于确定性 Gumbel 噪声的采样，300 条测试全通过，§4.4, p. 10）——这是**工程级精确输出恢复**，而非单步误差界认证。

### (3) KV 编码格式与尺度/元数据开销
- **编码格式（§3.2, Eq. 1, p. 5）**：
  - 采用 **KIVI 风格非对称分组**：Key 每通道在 32-token page 内共享一对 FP16 scale & zero-point；Value 每 token 每 32 通道共享一对 FP16 scale & zero-point。
  - **嵌套无符号 8-bit 码**：$c_8 = \mathrm{clamp}(\mathrm{rint}(\frac{16x-z}{s}+7.5), 0, 255)$（Eq. 1）。高 4 bit 即有效 INT4 码，Value 高 2 bit 即有效 2-bit 码。
  - **三平面物理拆分（256-byte 对齐单位）**：
    - `BASE`：高 4-bit Key + 高 2-bit Value + 全部 FP16 scale/zero-point；
    - `VMID`：Value 的中间 2-bit；
    - `REFINE`：Key 与 Value 的低 4-bit。
- **精确字节/bit 开销（§3.2, §3.3, Table 1, p. 5–7）**：
  - Scale + zero-point 元数据固定为每 32 元素 2 个 FP16 = **1.0 b/elem**（Table 1 核验：Qwen3-8B 36L GQA-8 $d=128$，BF16 = `144 KiB/tok`，Downshift INT8 base = `81 KiB/tok` = `144 × 9/16`，精确对应 **8b payload + 1b scale/zp = 9.0 b/elem**！）；
  - **三档精准内存占用（含元数据）**：
    - `INT8`（BASE + VMID + REFINE）：**9.0 b/elem**（288 B/tok/head，BF16 的 56.25%，FP8 的 112.5%）；
    - `INT4`（BASE + VMID）：**5.0 b/elem**（160 B/tok/head，BF16 的 31.25%，FP8 的 62.5%）；
    - `K4V2`（仅 BASE）：**4.0 b/elem**（平均 3.0b payload + 1.0b 元数据，128 B/tok/head，BF16 的 25%，FP8 的 50%，比 FP8 扩容约 1.86×–2.0×，见 Fig. 2a 标注 `1.86x`）；
  - **页描述符元数据**：每 `(page, layer)` 存 3 个 4B 平面偏移 = **12 B/page/layer**（32-token 页均摊可忽略不计，`<0.002 b/elem`）；
  - **DV 附加开销（仅 `Downshift-acc-pref` 模式）**：CPU pinned RAM 镜像 VMID + REFINE 平面 + GPU 固定预留 **1 GiB** HBM verify buffer。

### (4) 在线调度 / 降级 / 回退机制
- **零拷贝、零重量化、零额外内存的原地整块降级（§3.2, Fig. 4c, p. 5）**：
  - **Drop-Ordered 物理布局**：按离线校准的降级阶段链（drop-stage chain）把同一请求同阶段丢弃的 `REFINE` 或 `VMID` 平面聚拢到同一批 vLLM 物理块上；降级时**纯截断丢弃（无进位、不改写 BASE）**，直接整块归还 vLLM free pool，**无碎片、零搬移、零额外内存**（Qwen3-8B 中位耗时 **0.15 ms/demotion**；32K 请求释放 1.2 GB 仅需 **~4 ms、0 GB 临时内存**，而 copy-requant 必须先申请 1.5 GB 空闲显存，Fig. 9b, p. 10）。
  - 读取丢弃平面时，内核自动填充**量化单元中点**。
- **三钩子压力控制器（§3.4, p. 6）**：
  - **内存压力钩子**：分配失败时优先找单个能覆盖短缺的合格解码请求（非当前失败请求、未达最低档、近 64 步未恢复），否则按释放块数降序降级；若全降仍不够则放弃降级交还 vLLM 抢占；
  - **延迟控制钩子**：平滑步时间超 60% TPOT 预算（60 ms）即提前降级（INT8$\to$INT4$\to$K4V2），压力退去后慢速升档写新页（防抖动），在 70% 池约束下将 SLO 达标率从 65.2% 提到 89.2%，抢占从 483 降到 199（Table 2b, p. 11）；
  - **准入钩子**：移动平均步时间超 95 ms 关门、降至 90 ms 开门；
  - **Host tier（Agentic 多轮前缀复用，不与 DV 共用）**：淘汰的已完成/抢占前缀页按当前降级精度异步溢出到 pinned host RAM，命中时按原精度拷回。
- **延迟验证（DV，§3.5）**：provisional span 最多 $L=32$ tokens（遇 top-1/top-2 logit margin $<0.5\text{ nat}$、页边界、EOS 或压力消退即截断），提前 1 步异步从 CPU 拷回低比特到 1 GiB GPU verify buffer，作为 teacher-forced 多行请求混入下一正常解码 batch 复算校验，复用同一 FULL CUDA Graph。

### (5) 硬件内核与系统实现
- **生产级 vLLM 0.26 深度集成（§3.3, §4.1, p. 5–7）**：
  - **单一融合混合精度解码注意力内核**：通过 3 张**固定设备地址**描述符表（BASE/VMID/REFINE 偏移，丢弃置 `-1`）寻址；**页内精度一致，warp 零分支分歧**；GQA 每 KV 页加载一次由组内 query 共享；
  - **零 CUDA Graph 重捕**：降级仅修改主机描述符副本并异步 non-blocking memcpy 到固定设备地址，下一拍已捕获的 CUDA Graph 直接读新偏移（彻底避开 27–30 s 重捕/重启停顿，§2.4）；
  - **Batch-Invariant 确定性切分**：严格按单请求自身长度跨 thread block 切分，实现 **batch size 1–128 比特级完全一致**（DV 正确性的基石）；
  - **惊人的微基准吞吐（H200, §3.3, p. 6）**：读 INT4 和 K4V2 页比 **FlashAttention-3 读 FP8 快 14%–27%**，读 INT8 页也在 FA3 FP8 的 10% 以内！

### (6) 实验规模与实测数字
- **硬件与模型**：3 种 GPU（RTX PRO 6000 96GB、H100 80GB、H200 141GB）× 5 个模型（`Qwen3-8B` FP8 权重、`Qwen3-4B`、`R1-Distill-Llama-8B`、`Qwen1.5-1.8B` MHA、`Ouro-1.4B` 96 等效层 looped LLM，Table 1, p. 7）。
- **工作负载与指标**：3 套真实生产轨迹（Azure code、BurstGPT 配 MLPerf DeepSeek-R1 长推理最高 8K 生成；FreeInference 1 周闭环多轮 Agentic 轨迹），SLO 定义为 `TTFT ≤ 2 s 且 mean TPOT ≤ 100 ms`，质量主指标为 35,568 位置的 teacher-forced KL（超 BF16 自身波动）+ 404 题 MLPerf DS-R1 精确匹配率。
- **核心数字（§4.2, §4.4, Tables 2–7, p. 8–11, 17–21）**：
  - **RTX PRO 6000 全 15 组合均值（Table 3, p. 8, 17）**：SLO 违约率 **10.4%** vs FP8 **22.8%**（降 54%）vs BF16 **93.8%**（降 89%），且 **15/15 组合 SLO 违约率与 KL 均同时优于 FP8**！
  - **Agentic 场景**：RTX PRO 6000 Qwen3-8B 违约率 **1.0%** vs FP8+64 GiB offload **27%–28.6%**；H200 无 host tier 仍达 **0.9%** 违约 vs FP8+offload **51.4%**、FP8 **58.5%**（Table 5, p. 20）。
  - **H100 全部 10 组合全胜 FP8（Table 4, p. 17）**：Qwen3-8B Azure code `2.2% vs 39.9%`，BurstGPT `0.4% vs 21.6%`。
  - **爬坡压力测试（Fig. 7, p. 9）**：1.15–1.38 req/s 5 阶梯中 Downshift **零抢占**（FP8 从第 2 阶起每阶抢占 >1,000 次），在 1.27 req/s 处 Azure code 达标率 **91% vs FP8 0%**。
  - **质量与精确匹配（Tables 6–7, p. 20–21）**：静态单档到 K4V2 在 404 题 MLPerf DS-R1 上与 BF16 的 95% CI 全含 0（Qwen3-8B: BF16 55.4%, K4V2 55.4%）；负载下 6 组配对中 5 组与 FP8 无显著差异（KL 仅 `0.06–4.06 × 10^-3`，全优于 FP8 的 `3.24–14.98 × 10^-3`）。
  - **DV 间歇突发模式（Fig. 10, p. 10）**：3 轮 6 分钟突发 + 18 分钟轻载中，`Downshift-acc-pref` 实现 **99.6% SLO 达标 + 100% 比特等同 INT8 输出**，而精确 BF16 与 stock INT8 在首轮突发后即崩溃。

### (7) 双方硬短板
- **Downshift 硬短板**：(a) **零形式误差界与运行时认证**（无 DV 时约 1% token 翻转，KL 仅离线标定）；(b) DV 仅适合“突发+轻载交替”，持续过载无算力可验证且强迫扣留 token 推迟可见输出；(c) 最低只到 K4V2（~4 b/elem），不支持 $S=0$ 零态统一剪枝，持续 $>2\times$ 过载仍退回抢占；(d) 编码为纯截断无进位（且起始仅 INT8 而非无损级 16-bit $S=4$），依赖离线逐层敏感度标定；(e) 仅测单卡、最大 8B 模型。
- **我方硬短板（相对 Downshift）**：(a) **系统工程全面落后**：无 vLLM 集成、无混合精度融合解码内核、无 CUDA Graph 零重捕、无 batch-invariant 切分、无真实多请求突发 Serving/SLO 评测；(b) **物理块布局与写开销劣势**：我方进位降级必须读+改写保留的高位平面（破坏零写归还整块与 prefix cache 共享），且我方 per-token 对称 G32 Key 在 2–3 bit 劣于 Downshift/KIVI 的 per-channel Key 分组；(c) 缺少延迟感知与准入控制闭环。

### (8) 全面超越 vs 真实窄增量
- **Downshift 全面超越我们的地方**：生产级 vLLM 0.26 端到端系统工程、drop-ordered 零拷贝 O(1) 整块回收（0.15 ms / 0 额外内存）、固定地址描述符表+零 CUDA Graph 重捕+比 FA3 FP8 快 14%–27% 的融合混合精度内核、batch-invariant 确定性验证（DV）、3 GPU × 5 模型 × 3 生产流量 SLO 实测全面压倒性优势。
- **我方真实窄增量**：(1) **形式化数学保证体系**：Prop. 1（FP32 吞吐/FP16 scale/路径感知进位上界）、Thm. 1（非凸下凸包 MCKP 对偶界）、Thm. 2（零-$\log_2$ IEEE-754 有限精度外向舍入整行认证），而 Downshift 完全没有数学误差界；(2) **统一 $S=0$ 零态（Exact Zero）与 5 档（$S\in\{0..4\}$）全谱系**，支持将剪枝/驱逐与量化统一在同一进位算术原语下（突破 Downshift 的 K4V2 2× 容量天花板，支持流式无限上下文 3.53× 缩减）；(3) **免离线逐层校准**（Module C 的在线因果分配无需提前在特定分布上跑逐层敏感度排序）。

### (9) 对我方 ICML 稿与方向 A 纯整数 KV 系统的具体启示
1. **ICML 稿必须直面的硬碰撞（极其关键！）**：
   - Downshift（`arXiv:2612.18060v2`，2026 年 12 月挂网）已将“嵌套整数位平面 + 按降级阶段分块原地回收”做到了 vLLM 生产级！我方 [main.tex](file:///Users/keyao/.gemini/antigravity/scratch/allint4-conference-hub/01_ICML2027_SparseQuant_KV/paper/main.tex#L126) 虽然已经引用了 Downshift，但仅用半句话带过“nested truncation + block reclamation”。面对 ICML 2027 审稿人，我们**必须正面剖析“进位舍入（Carry-Rounded）vs 前缀截断+中点解码（Prefix Truncation + Midpoint）”的根本物理权衡**：
     - **前缀截断+中点（Downshift & 我方 Thm. 2）**：降级时**只删低平面块、不修改高平面** $\implies$ 天然支持 O(1) 零写归还块与 prefix-cache 共享，且无多步舍入误差累积；代价是 $S<4$ 时破坏 Exact Zero（我方 [main.tex](file:///Users/keyao/.gemini/antigravity/scratch/allint4-conference-hub/01_ICML2027_SparseQuant_KV/paper/main.tex#L168-L169) 已诚实指出 midpoint decode 会把零前缀平移 $+\frac{h-1}{2}\Delta_4$）。
     - **原地进位（我方 Prop. 1 & Module C）**：保留 Exact Zero 且贴近直接低比特量化网格，但**必须读写改写保留的高位平面**（虽仅 0.0346 ms 且零 scratch，却丧失了零写共享特性，且我方 Table 9 已证明在固定策略检索中相对 Direct-INT4 无质量收益）。
   - 把这一底层物理权衡在论文中摊开讲透，不仅符合无耦合自洽原则，还能把“为什么 Module B 用中点前缀而 Module C 用进位”从看似割裂的补丁转化为清晰的**机制需求链**。
2. **方向 A 纯整数 KV 系统的头号工程蓝图**：
   - **直接采纳 Downshift 的四大物理原语来重写我方后端**：
     1. **Drop-Ordered 物理 Slab 池**（把 [kv_carry_evict.py](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/allint4/systems/kv_carry_evict.py#L288-L355) 的 Python 模拟替换为真正的分页 drop-stage block 管理器）；
     2. **固定设备地址平面描述符表 + 融合混合精度解码注意力内核**（页内精度一致消 warp 分歧，**无需 CUDA Graph 重捕**），把目前慢 2.26× 的 eager unpack 彻底扭转为超越 FP8/BF16 的真实加速；
     3. **Key 改用 KIVI 风格 per-channel 分组（或 Hadamard 旋转）**，彻底根治我方在 $2.5\text{b}/3.5\text{b}$ 输给 KIVI-Asym-2b 的质量短板，把 4-bit 扩展到 K4V2/K2V2 + $S=0$ 零态统一栈；
     4. **融合 Batch-Invariant 规约 + 可选 DV 校验**：对我方纯整数推理系统，按请求长度固定切分规约是消除批处理非确定性与实现严格认证回放的必备底座。

---

## 5. 五列全维度横向对比总表（我方 ICML/`kv_carry_evict` vs 4 篇近邻）

| 对比维度 | **我方 ICML 稿 & `kv_carry_evict.py`** | **Calver (2026)** (`2605.20868`) | **ReadKV (2026)** (`2610.11245`) | **RefineKV (2026)** (`2611.28171`) | **Downshift (2026)** (`2612.18060`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. 问题定义与目标场景** | 三独立模块：离线权重非凸 MCKP + 固定 $A$ 有限精度行认证 + 严格因果单遍流式 KV 存储压缩 | 长上下文（64K–128K）单请求解码的**运行时认证与安全回退**（不追求 raw speedup） | Write-once read-many 解码：**解耦存储 $W$ 与读取 $R<W$**，压降读带宽（不省容量） | 长上下文（64K–128K）单请求解码：**不降存储**，通过簇级查询自适应展开降读带宽、提 TPOT | 生产级多请求连续批处理 Serving：**应对突发过载零抢占**，动态追随显存/TPOT 岭点保 SLO |
| **2. 误差界：Key Softmax 扰动** | **不覆盖**（Thm. 2 仅认证固定 post-softmax $A_{ij}$ 下的 $y_i=\sum_j A_{ij} x_j$） | **完整覆盖**（Thm. 4.3–4.4 + Lemma A.2–A.3：$\mathrm{TV}\le\tanh(\Delta)$，尾部 $\alpha_T(e^{2\Delta}-1)$，与 $N$ 无关） | **完整覆盖**（Lemma 11 Softmax $1/2$-Lipschitz + Thm. 3 / Prop. 12，但为**离线事后界**） | **完整覆盖**（Lemma A.1 源头重排 + Lemma A.2–A.3 $\cosh(\delta_C), \tanh(\delta_C/2)$，单轮后不再认证） | **无误差界**（仅离线逐层 KL 排序 + 可选延迟验证 DV 精确还原 INT8 输出） |
| **3. 误差界：实数 vs IEEE-754 与紧度** | **唯一 IEEE-754 binary64 外向舍入闭环**（零-$\log_2$、含 FP32 除法/次正规/归约误差）；**紧且非空洞**（213.91M 行 0 违例，max 比值 Dual 0.7524 / VO 0.9886）；但因 $|\mathcal{A}|$ 因子 $L_{\max}^{\mathrm{guard}}\le 2,668$ | **纯实数界**（仅假设 FP32 累加无溢出；认证 $\|O_{\mathrm{quant}}-O_{\mathrm{ref}}\|_2$，kernel 路径差 ~4pp 未纳入）；$E_{\mathrm{key}}$ 重尾（64K max 13.65 靠 Rung 3 拦截）；$E_{\mathrm{val}}$ 局部启发式在 8K RULER 漏过跨层累积（-6.9pp） | **纯实数界**；Thm. 3 需全精度 KV 事后算 $\kappa, \gamma$（不可在线用）；Value 对角代理漏掉 **64.6%–72.6%** 交叉误差（App. F.7）；另含 2 个有限维信息论分离定理（Thm. 1–2） | **纯实数界**；**工程中 99.5%–99.8% 头上超过平凡界 $2V_{\max}$（空洞）**，因 Box $\delta_C^{\mathrm{box}}\approx 21.9$ 远大于真值 $4.17$，退化为排序启发式 $\tilde R_C$（Table 11） | **无正式界**；仅有 Serving Roofline 动态岭点解析模型（App. C Eq. 2–4，解释 84%–97% 步时方差） |
| **4. KV 编码格式与精确每 token 元数据开销** | **Mod C**: 对称 mid-tread 16 进制位平面 $S\in\{0..4\}$，per-token G32 FP16 scale（0.50b）+ tier（0.03125b）+ FP16 $w_{\mathrm{hist}}$（0.0625b），全 $S=1$ 为 **4.53125 b/elem**（145 B/tok/head）；**Mod B**: 在线 $16.25\text{b}^*$（超 $L_{\max}^{\mathrm{guard}}$ 为 $32.25\text{b}$） | **Tier-1 VRAM**: Per-block ($B=16$) per-channel INT8 K（128+64 B）+ per-group ($g=16$) INT4 V（64+32 B）+ $\eta_b,\nu_b$ = **288 B/tok/head（9.0 b/elem，56% FP16）** + 2.3–4.3 GB scratch；**Tier-2 CPU**: **512 B/tok（100% FP16）**，总 156% | Hadamard-Sign 旋转 + 离线校准 $(\mu,\sigma)$ + 8 层共享高斯 Lloyd 树 bit-plane；**免 per-token scale**，$(8,R)$ 保留 **50.0%–50.1% FP16（8.01 b/elem）**，逻辑读 12.5%–25.6%；单层另有 **3.87 MiB** workspace | **全量未量化 BF16 KV**（512 B/tok/head）+ 连续 32-token 簇摘要 $(\bar k_C,\bar v_C, k_C^{\min}, k_C^{\max}, V_C)$ 约 +32.25 B/tok = **~544.25 B/tok/head（~106.3% BF16）** | KIVI 分组（K per-channel 32-tok / V per-tok 32-ch，FP16 scale+zp = **1.0 b/elem**）嵌套无符号 8-bit 拆三平面（BASE/VMID/REFINE）+ 12B/page 描述符；**INT8=9.0b, INT4=5.0b, K4V2=4.0b/elem**；DV 另需 CPU 镜像 + 1 GiB GPU 校验缓冲 |
| **5. 在线调度 / 降级 / 回退机制** | **Mod C**: 严格因果分块（$C=64/128$）不可逆单调**原地进位降级**（$S\in\{4..0\}$，保 4 sink + 64 fresh，无 CPU 备份，需改写高位平面）；**Mod B**: 零-$\log_2$ 外向裁剪 + 统一回退指示 $I_{\mathrm{fb}}$ 读 BF16 sidecar | Phase 1 INT8 打分 $\to$ Top-$K^*$（$\tau_{\mathrm{cov}}=0.995$）从 CPU page-in FP16 K $\to$ Phase 2 融合注意；**4 级回退阶梯**（扩 $K^*$ / 提 FP16 V / 排序与边界一致性触发 Rung 3 单头 SDPA / Rung 4 整层 SDPA） | 存储永不改写；**两阶段 `staged(2)` 贪心读取**（先用 $q$ 分配 Key 通道前缀 $\to$ 算 $\hat\alpha$ $\to$ 分配 Value token 前缀）；无运行时回退 | Prefill 一次性分簇建摘要；每步按 $R_C > \tau$（GQA-any）生成 GPU 掩码，高风险簇展开读原 BF16、其余读簇均值；无降级、无回退 | **三钩子控制器**（内存短缺 / 60% TPOT / 95-90ms 准入）按离线层序**纯截断原地丢块**（Drop-Ordered 0.15 ms 零拷贝整块归还，读时填中点）；可选 **DV** 空闲期恢复 INT8 比特级重验 |
| **6. 硬件内核与系统实现（真实延迟/吞吐）** | Triton 仅实现**原地进位降级**（0.0346 ms $4\to 1$）与释放（0.0089 ms），**无融合注意内核**；32L 全 $S=1$ 物理显存省 **3.53×**（290 MiB），但 eager unpack **慢 2.26×**；`U8-Row` FP64 VO **慢 2.04×–4.23×**；`kv_carry_evict.py` 为 Python 原型 | 自定义 CUDA/Triton + Blackwell 分块后端，Python 编排 ranking check（占 28.3%）；端到端比 Dense SDPA **慢 2.73×–4.76×**（8K–128K）；VRAM 64K 以下反超 Dense，128K 非对称 scratch 省 **28%**（0.72×） | 单层 A10G CUDA Graph（仅受限 GPU reader）：8K BS=1 `(8,2)` `0.093 ms`（快 TurboQuant 39%，**慢 Dense SDPA 1.82×**）；DRAM 读省 62%–65%，但写流量反超 Dense；无整模型/Serving 测速 | **Triton 融合选块+混合稀疏注意内核 + 静态缓存 + CUDA Graph**：128K Llama-3.1-8B 达 **7.61× 注意力加速 / 1.56×–1.66× TPOT 加速**（FP8 权重下 **8.14× / 2.00×**）；16K–32K 仅 1.01×–1.07× | **vLLM 0.26 深度集成 + 单一融合混合精度内核 + 固定地址描述符表（零 CUDA Graph 重捕）+ Batch-Invariant 切分**：H200 上 INT4/K4V2 **比 FA3 FP8 快 14%–27%**；32K 降级 4 ms / 0 临时内存 |
| **7. 实验规模与核心实测数字** | **模型**: Qwen3-4B(-Inst), Llama-3.1-8B-Inst（H20）；**长度**: Mod B **512/2K**（213.91M 行 0 违例，VO $B=4$ 读 1.38–1.67b），Mod C **2K/8K** + Qwen3 **32K ($N=12$)**；32K 3.5b Fixed-Floor 75% NIAH，但 2.5/3.5b **输给配对 KIVI-2b**（$p_{\mathrm{Holm}}=0.0312$ @ 2K） | **模型**: Llama-3.1-8B (INT8 权, RTX PRO 6000)；**长度**: **8K–128K**；PG-19 $\Delta\text{PPL}\in[-0.002,+0.001]$；NIAH 8K–64K 持平（Naive 跌至 5%–10%）；RULER 64K/128K 持平，但 **8K 掉 -6.9pp**（VT/CWE/FWE） | **模型**: 6 Base + 2 Inst（L4/A10G）；**长度**: C4 **2K**、LongBench **3.5K/7.5K**、Passkey **4K/8K**；C4 `(8,4)` $\Delta\text{PPL}\le 0.66\%$，`(8,2)` 非 Qwen 掉 6%–11%；LongBench 7.5K `(8,2)` 掉 $\le 1.46$ F1；**受限 GPU 版 8K Passkey 腰斩至 100/200** | **模型**: Llama-3.1-8B, Qwen2.5-7B/14B（RTX PRO 6000）；**长度**: **16K–128K**；128K $\tau=0.01$ LongBench/HELMET 近无损，Llama RULER `70.19 vs 73.37`（Q32 恢复至 `72.99`），Qwen14B RULER `71.97 vs 72.96`（1.39× 提速） | **模型**: 5 模型含 Qwen3-8B/4B, R1-Llama-8B, Ouro-1.4B（RTX PRO 6000 / H100 / H200）；**场景**: Azure/BurstGPT/Agentic + MLPerf DS-R1；RTX 15 组合 SLO 违约 **10.4% vs FP8 22.8% / BF16 93.8%**，全胜 KL；Agentic **1% vs 27%**；DV 达 **99.6% SLO + 100% 比特等同 INT8** |
| **8. 最致命硬短板** | 1) Thm. 2 不管 Key Softmax 且 $L_{\max}^{\mathrm{guard}}\le 2,668$；2) 三模块割裂且无融合注意内核（慢 2–4×）；3) Per-token 对称 Key 在 2–3b 输 KIVI；4) 缺 128K/多任务验证 | 1) 强挂 100% CPU RAM 且 64K 以下 VRAM 反增；2) 慢 2.7–4.8×；3) 实数界未控跨层累积（8K RULER -6.9pp）与算术路径差 | 1) 质量与测速 reader 割裂（GPU 版 Passkey 腰斩）；2) 离线证书不可在线用，对角代理漏 70% 交叉误差；3) 占 50% 容量不回收，单层仍慢于 Dense | 1) **反增 6.3% VRAM**（不省容量）；2) 理论界在 99.5%–99.8% 头上超过 $2V_{\max}$ 空洞化；3) 16K–32K 无加速、无批处理 | 1) **零数学误差界**；2) DV 无法应对持续过载且扣留首显；3) 最低 K4V2 不支持 $S=0$ 剪枝，持续 $>2\times$ 过载仍抢占；4) 仅测到 8B 单卡 |
| **9. 相对我方的定位与核心借鉴点** | **我方真实窄增量**：唯一 IEEE-754 有限精度外向舍入紧界（0.9886）+ 零 CPU 副本物理 3.53× 缩减 + $S=0$ 统一零态与非凸 MCKP 对偶界 | **借鉴**：利用凸组合消除 $E_{\mathrm{val}}$ 对 $N$ 的依赖 + 尾部限制 TV 界（Lemma A.3）+ Top-$r$ 边界排序一致性检校 | **借鉴**：Hadamard 旋转消除 per-token scale + 严格禁止中间矩阵写回 HBM + 杜绝评测/内核策略分裂 | **借鉴**：Triton 融合稀疏注意 + CUDA Graph 静态掩码；可与我方整数 bit-plane slab 正交叠加实现“省存+省读” | **头号工程蓝图**：Drop-Ordered 分块布局 + 固定地址描述符表零 Graph 重捕 + 融合混合精度内核 + Batch-Invariant 切分 + 坦承截断 vs 进位权衡 |

---

## 6. 总结性战略裁决（面向 ICML 2027 与方向 A 路线图）

1. **学术发表防线（ICML 2027 稿件）**：
   - 在四篇 2026 年 5–12 月的新近邻夹击下，我方稿件**绝对不能**以“端到端系统加速”或“全注意力认证”作为主打卖点——在这两条线上，Downshift / RefineKV（系统工程）与 Calver（Key+Value 长度无关认证）具有压倒性优势。
   - 我方唯一站得住脚、经得起同行最严苛审稿的**三条硬核窄增量**是：
     1. **IEEE-754 有限精度外向舍入零-$\log_2$ 整行认证（Thm. 2(3)）**：四篇近邻无一触及有限精度浮点闭环，且 RefineKV 实数界在 99.5% 头上空洞、ReadKV 证书纯离线、Calver 留有 4pp 算术路径黑盒；我方在 213.91M 行上做到 0 违例且最大紧度达 0.9886；
     2. **非凸下凸包 MCKP 对偶界与 LLM 重尾通道发现（Thm. 1）**：直击 ReadKV Prop. 8 无法处理的非凸/不等成本分配问题；
     3. **路径与 FP32 吞吐感知的进位嵌套编解码 + 严格因果全元数据账目（Prop. 1 & Module C）**：但必须在正文中**主动剖析进位 vs Downshift 截断的物理权衡**，并如实界定其无检索精度增益。
2. **方向 A 纯整数 KV 系统的下一步硬攻坚（按 ROI 排序）**：
   - **P0（数学破壁）**：在 Thm. 2 中利用 $\sum_j A_{ij} = 1$ 凸组合去掉 $|\mathcal{A}|$ 项解放 $L_{\max}^{\mathrm{guard}}$ 至 $128\text{K}+$，并将 Calver Lemma A.3 的 Key Softmax 尾部 TV 界纳入我方零-$\log_2$ IEEE-754 外向舍入体系，形成首个“**Key+Value 全链路 + 长度无关 + IEEE-754 有限精度**”认证定理。
   - **P0（编码破壁）**：将 Key 从 per-token 对称 G32 升级为 **per-channel 分组或纯整数 Walsh-Hadamard 旋转**，在 2–4 bit 抹平对 KIVI / Downshift 的质量代差。
   - **P1（内核与布局破壁）**：直接吸收 Downshift 的 **Drop-Ordered 物理块池 + 固定地址平面描述符表 + 单一融合混合精度解码注意力内核（零 CUDA Graph 重捕 + Batch-Invariant）**，彻底消灭目前 eager unpack 2.26× 和 eager FP64 4.23× 的延迟倒挂。
