# 深度学术精读与硬核对比审计报告：`U07_A.4_rest_MixedKV_Eviction`

- **任务单元**：`U07_A.4_rest_MixedKV_Eviction`
- **对应主张**：`A.4`（KV 混合精度 / 驱逐 / 位平面进位降级 / 可逆驻留 vs. MiKV、KVTuner、H2O、WakeKV）
- **审计日期**：2026-12-25
- **审计原则**：零幻觉、零吹捧、实事求是。报告中所有公式、定理/引理编号、表格数值与页码均直接摘自本次 `read_file(..., ContentLayers=["page_text"])` 逐页通读的 PDF 原文及我方源码/稿件。

## 零、文献通读覆盖率与我方基线核对

| 文献编号 | 论文简称与完整标题 | 总页数 | 实际精读页码 | 状态 |
| :--- | :--- | :---: | :---: | :---: |
| `2402.18096` | **MiKV**: *No Token Left Behind: Reliable KV Cache Compression via Importance-Aware Mixed Precision Quantization* (Yang et al., Feb 2024) | 21 | 1–21（正文 1–9 + 参考文献 9–11 + 附录 A–D 12–21） | `READ_FULL` |
| `2502.04420` | **KVTuner**: *Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference* (Li et al., ICML 2025 / arXiv v5 Nov 2025) | 35 | 1–35（正文 1–10 + 参考文献 10–15 + 附录 A–F 16–35） | `READ_FULL` |
| `2306.14048` | **H2O**: *Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models* (Zhang et al., NeurIPS 2023 / arXiv v3 Dec 2023) | 49 | 1–49（正文 1–10 + 参考文献 11–18 + 附录 A–D 19–49） | `READ_FULL` |
| `2610.02713` | **WakeKV**: *Reactive, Reversible KV Residency for Heads That Change Their Minds* (Ranjan, NeurIPS 2026 ML for Systems Workshop / arXiv v2 Dec 2026) | 9 | 1–9（正文 1–4 + 参考文献 5–6 + 附录 A–D 7–9） | `READ_FULL` |

**我方对照基线核对（均已全文核读）**：
- ICML 2027 稿件 [main.tex](file:///Users/keyao/.gemini/antigravity/scratch/allint4-conference-hub/01_ICML2027_SparseQuant_KV/paper/main.tex)：包含三个明确解耦的模块（Fig. 1, §1, §6）：
  - **Module A（权重非凸混合精度）**：Radix-16 进位舍入中踏板编解码（Def. 1, Prop. 1 路径/FP16 尺度/FP32 摄入误差界）+ 下凸包排序前缀 MCKP 分配器与精确 LP 对偶间隙（Thm. 1, Cor. 1；2,800 组精确整数 DP 切片 0 违规，向量化 CPU 延迟 0.022–3.85 ms）。
  - **Module B（固定 $A$ 有限精度整行认证）**：`U8-Row`（Dual 与 Value-Only 模式），在 IEEE-754 binary64 下采用零 `log2` 外扩舍入判定与统一回退指示器 $I_{\mathrm{fb}}$、守护无回退视界 $L_{\max}^{\mathrm{guard}}$（Thm. 2；213.91M 行 0 违规；但在线存储需 16.25b$^*$–32.25b，eager FP64 VO 较 BF16 慢 2.04×–4.23×，且不认证 Key 扰动引发的 Softmax 漂移）。
  - **Module C（严格因果原生 GQA 渐进 KV 缓存）**：chunked 单遍摄入 + 不可逆单调降级（`Fixed-Floor INT4` 与 `Online Score`；原生 GQA $H_{\mathrm{kv}}=8$，完整计入尺度/层级索引/持久 salience $b_w \in \{16, 32\}$ 比特开销，12 项双后缀审计 0.000000 因果 logit 差；Triton 进位核 $4\to 1$ 需 0.0346 ms、0 MiB 暂存，32 层全 $S=1$ 实测 GPU `cuda.memory_allocated` 由 1,024 MiB 降至 290.0 MiB [3.53×]，但 eager unpack decode 慢 2.26×；且在 2.5/3.5b 下 `Fixed-Floor INT4` 在 NIAH 上被分块对齐的 `KIVI-Asym-2b` 击败，Table `tab:kivi-skvq`）。
- 仓库实现 [kv_carry_evict.py](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/allint4/systems/kv_carry_evict.py)：实现了二补数与符号-幅度打包 4-bit nibble slab 进位降级双射的 458,760 次穷举校验、零 `log2` binary64 外扩剪枝/深度分配/统一回退指示器，以及 Python 内存态 `ProgressiveKVSlabPool` 与流式瞬态峰值模拟器。
- 总表上下文 [CLAIMS_VS_PRIOR_ART.md](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/prior_art/CLAIMS_VS_PRIOR_ART.md)：当前对 `A.4` 判定为 **`P`**。

---

## 一、`2402.18096` — MiKV（Importance-Aware Mixed-Precision KV Cache）全维度精读审计

### (1) 核心问题与适用前提
- **核心问题**：系统揭示了纯驱逐型 KV 压缩（以 H2O 为代表）永久丢弃低重要性 KV 对所引发的隐蔽灾难——包括**安全防线击穿**（系统提示词中的禁止讨论名单被驱逐，Llama-2-7b-chat 绕过安全指令回答 Bohr 相关问题，Fig. 1 p. 1 & App. A Fig. 7 p. 12）、**上下文不连贯**（忘记伽利略著有 *Two New Sciences* 却记得 1638 年，Fig. 2a p. 2 & Fig. 8 p. 13）、**幻觉**（多轮对话主题检索编造未讨论话题，Fig. 2b p. 2）以及 **Line Retrieval 准确率断崖式崩溃**（Fig. 3b p. 3 显示即便拥有未来全局注意力的 Oracle 驱逐也会明显掉点）。
- **核心思路**："No Token Left Behind"——不再将低重要性 KV 永久丢弃，而是将其降精度保留在低比特（INT2–INT4）的 Retained Cache 中，同时将高重要性 KV 保持在较高精度（FP16/INT8/INT4）的 Important Cache 中（Fig. 4, p. 4）。
- **适用前提**：面向标准自回归 LLM 推理（prefill + decode），可插拔叠加于既有 token 重要性策略（如 H2O、FastGen），支持 MHA 与 GQA（Mistral-7B、Llama-2-70B）；前提是 Query 与 Softmax 注意力图保持 FP16，且假设 prefill 阶段观测到的 Query/Key 通道离群位置在生成阶段保持稳定（§3.2, p. 6）。

### (2) 数学原理、精确公式/定理与证明深度
- **定理与证明深度**：**零定理、零误差界、零数学证明**，完全属于经验观察驱动的工程/算法设计论文。
- **精确公式**：
  1. **逐 token 非对称均匀量化**（Eq. (1), §3.1, p. 5）：
     $$\hat{x} = I(x) = \alpha \left\lfloor \frac{x - \beta}{\alpha} \right\rceil + \beta, \quad \alpha = \frac{\max(x) - \min(x)}{2^N - 1}, \quad \beta = \min(x)$$
  2. **动态 Q-K 离群通道平衡器（Channel Balancer）**（Eq. (2)–(4), §3.2, p. 6）：类比 SmoothQuant，将 Key 通道离群值的量化难度转移至保持 FP16 的 Query 侧。在 prefill 阶段（prompt 长度 $t$）按层 $l$、头 $h$、通道 $c$ 计算：
     $$b_{lhc} = \sqrt{\max \left|q_{lhc}^{0:t-1}\right| / \max \left|k_{lhc}^{0:t-1}\right|}$$
     推理时在线施加缩放：
     $$\hat{k}_{lhc}^t = I\!\left(k_{lhc}^t \cdot b_{lhc}\right), \qquad \hat{q}_{lhc}^t = q_{lhc}^t / b_{lhc}$$
  3. **置换不变性**（§3.4, p. 6）：应用 RoPE 之后，自注意力对 KV 序列顺序置换不变（只要 K、V 同步重排），因此可按精度档位将 KV 对分组拼接（Fig. 4, p. 4）。

### (3) 数值格式、编码、尺度与比特开销
- **数据格式**：非对称无符号整数 INT2/INT3/INT4/INT8（重要缓存也可用 FP16）；Query、注意力图与输出为 FP16。
- **量化粒度与 RoPE 适配**：默认采用 **per-token 非对称分组量化**，分组大小为**头维度的一半（$D/2$）**，以缓解 RoPE 旋转导致的离群值复制效应（§3.2, p. 6）。
- **尺度与比特开销核算**：论文以相对 FP16 全缓存的百分比（`KV Cache Size (%)`）报告压缩率，包含分组尺度/零点与通道平衡器开销：
  - 例（Table 1–3, pp. 5–6，20% 重要比例）：20% FP16 + 80% INT2（无离群感知）= 32% 缓存体积（等效 5.12b）；开启 Q-K 平衡器 + $D/2$ 分组后 = 33%（等效 5.28b）；若重要缓存进一步量化为 INT8 / INT4 / INT2，总缓存体积降至 **23% / 18% / 16%**（等效约 3.68b / 2.88b / 2.56b）。
  - 附录 C（p. 18）额外测试了**假设性模拟 per-channel Key 量化**（组大小 64，不重排、不建缓冲区），20% FP16 + 80% INT2 占 33% 缓存体积。
  - **核算缺失**：未给出包含重要性分数（如 H2O 累积注意力）与桶索引/元数据开销的闭合解析式，也未报告 prefill/chunk 瞬态峰值显存。

### (4) 核心算法、在线/离线开销与复杂度
- **离线开销**：零（无需校准集或训练）。
- **在线流程**（Fig. 4, p. 4）：
  1. Prefill 阶段遍历 prompt 的 Q/K 统计每头每通道幅值极大值并计算平衡因子 $b_{lhc}$（开销 $O(t \cdot H \cdot D)$，一次完成）。
  2. Decode 每步对新生成的 $q_t, k_t$ 做逐元素除/乘 $b_{lhc}$（$O(H \cdot D)$），利用既有重要性策略（默认 H2O 累积注意力）判定 token 归属 Important Cache 或 Retained Cache。
  3. 令牌降级时需将原高精（FP16/INT8/INT4）KV 重新量化为低精（INT2/INT3）并迁移至低精分组，**不支持基于位平面的原地无重算降级**。
- **复杂度**：注意力计算量仍为 $O(L \cdot D)$（因不丢弃任何 token，仅缩减访存位宽而非缩减参与计算的 token 数），内存带宽降低约 3×–5.5×。

### (5) 硬件/内核/系统实现
- **严峻事实**：**全篇没有任何实测吞吐量或延迟数据！**
- §3.4（p. 6）仅在概念层面讨论：因为 Q 与注意力图保持 FP16、K/V 降至低比特，decode 阶段 memory-bound 的 batch-GEMV 可复用既有 weight-only 量化核（如 nuQmm [Park et al., 2022]、AWQ [Lin et al., 2023]）。
- 附录 D（p. 19）明确说明全部实验基于 HuggingFace `transformers` FP16 伪量化模拟，运行于 NVIDIA V100 与 A100 GPU。
- Table 5（p. 8）的显存对比（BS=8, $L=4096$）系理论计算值（例如 Llama-2-70B：17.18 GB → 25% 为 4.30 GB，20% 为 3.44 GB），并非真实 CUDA 分配器实测。

### (6) 实验规模、模型、基准与精确量化结果
- **模型**：Llama-2-7B / 13B / 70B（含 `-chat` 变体）、Mistral-7B（其中 Mistral-7B 与 Llama-2-70B 含 GQA）。
- **基准与协议**（§4.1 p. 7, App. D pp. 19–21）：MMLU（1-shot CoT）、GSM8K（1-shot CoT）、HumanEval（164 题，greedy）、Line Retrieval（LongChat 500 样本，每样本 20 行）、AlpacaEval（GPT-4 裁判，Llama-2-70b-chat）。
- **关键精确数据**：
  - **Line Retrieval 恢复效应**（Table 1, p. 5，Llama-2-7b-chat，20% 重要比例）：H2O 纯驱逐（20% 体积）仅 **4.0%**；低精保留 INT2（32%）恢复至 **64.0%**，INT3（36%）达 **100.0%**，INT4（41%）达 **100.0%**。
  - **Q-K 离群平衡器消融**（Table 2, p. 5，20% 重要 + INT2 保留）：无离群感知 64.0%（32% 体积）→ 开启平衡器与 $D/2$ 分组后跃升至 **92.6%**（33% 体积）。
  - **双层混合精度压缩极限**（Table 3, p. 6，20% 重要 + INT2 保留）：重要缓存 FP16（33%）92.6% → INT8（23%）92.4% → **INT4（18% 体积，约 5.56× 压缩）仍达 92.0%** → 降至 INT2（16%）跌至 65.0%。
  - **假设性 per-channel Key 模拟**（App. C Table 6, p. 18，G64，20% FP16 + 80% INT2，33% 体积）：Line Retrieval 达 **99.2%**（高于 per-token 平衡器的 92.6%）。
  - **MMLU（1-shot）与显存**（Table 5, p. 8，25% / 20% 缓存体积 vs. Full）：Llama-2-7B 44.0% → 43.9% / 42.7%；Mistral-7B 61.0% → 60.9% / 60.7%；Llama-2-13B 52.7% → 52.9% / 52.6%；Llama-2-70B 67.7% → **67.8% / 67.8%**。
  - **AlpacaEval 胜率（vs. Full Cache）**（Table 4, p. 8，Llama-2-70b-chat）：50% 体积 **50.9%**，25% 体积 **51.1%**，20% 体积 **48.6%**。

### (7) 对方方案的已知局限与盲区
1. **零理论保障**：无任何逐行或有限精度误差界，压缩配置依赖经验调参。
2. **零真实系统性能验证**：无自定义 CUDA/Triton 核、无吞吐/延迟实测；动态按精度分组在真实 paged-KV / vLLM 系统中会带来碎片整理与不规则访存开销。
3. **仅测短上下文**：Line Retrieval 仅 20 行（数百 token），MMLU/GSM8K 为 1-shot，未测试 8K/32K/128K 长上下文 NIAH 或长 CoT 误差累积。
4. **Prefill 平衡器漂移盲区**：$b_{lhc}$ 仅由 prefill 阶段的 $q^{0:t-1}, k^{0:t-1}$ 计算，长生成阶段分布偏移时无法更新，且未分析与 RoPE 长程外推的交互。
5. **与 per-channel Key 量化的工程冲突**：附录 C（p. 18）坦承 per-channel Key 需要额外双缓冲（重要/不重要分桶）且驱逐破坏 tile 规整性，被迫退回 per-token。
6. **无位平面嵌套结构**：从重要缓存降级到保留缓存需完整反量化+重算 min/max 再量化。

### (8) 与我方方案的硬核逐维对照
- **MiKV 碾压/领先我方之处**：
  1. **下游生成任务与大模型规模**：在 70B 模型、GSM8K、HumanEval、MMLU、AlpacaEval 与安全护栏定性测试上验证充分；我方 Module C 仅测了 4B/8B 的 PPL 与合成 5/6 位数字 NIAH。
  2. **2-bit 级保留精度/体积比**：借助 prefill Q-K 通道平衡器 + $D/2$ 分组，MiKV 用 INT4(20%)+INT2(80%) 在 **18% 体积（~2.88b）** 保持 92.0% Line Retrieval 且 70B MMLU 无损；反观我方对称逐 token Radix-16 编解码在 sub-4-bit 崩溃，Module C `Fixed-Floor INT4` 在 2.5–3.5b 被迫将老 token 彻底驱逐至 $S=0$，导致深度区间 Q1 NIAH 掉至 0%。
- **我方领先/真实窄增量之处**：
  1. **数学与有限精度认证**：我方给出路径/FP16 尺度/FP32 摄入误差界（Prop. 1）与零 `log2` IEEE-754 binary64 整行认证定理（Thm. 2，213.91M 行 0 违规），MiKV 为零。
  2. **位平面原地进位降级与真实 GPU 物理验证**：我方实现了位精确 Triton 进位核（0.0346 ms $4\to 1$，0 MiB 暂存）与 32 层真实 `cuda.memory_allocated` 显存回收（1,024 → 290 MiB，3.53×），以及 12 项双后缀严格因果验证（0.000000 差）；MiKV 全篇无内核无实测。
  3. **全口径物理比特记账**：我方在原生 GQA 下显式扣除尺度、tier map、salience $b_w \in \{16, 32\}$ 与瞬态峰值，MiKV 未做严格因果与元数据闭环审计。
- **本质重叠**："按重要性分精度档位保留 KV（高精热 token + 低精冷 token）"的范式完全重叠；我方 Module C 的 `Online Score` 臂实质属于 MiKV/QAQ 同一范式（且因允许降到 $S=0$ 而非保底 INT2，在冷启动 NIAH 上反而劣于 MiKV 的保底保留思想与我方自己的 FIFO `Fixed-Floor`）。

### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 的修正建议与对方向 A 的启示
- **总表修正**：维持 `A.4` 判定为 **`P`**，但建议在 `A.4` 证据/对比栏补充：*"MiKV [2402.18096] 证明 per-token 辅以 prefill Q-K 通道平衡器即可在 18% 体积（INT4+INT2）保留 92% 检索并避免驱逐致安全/幻觉崩坏，进一步收窄我方对称逐 token 固定保底 INT4 在 2–3.5b 的检索优势。"*
- **对方向 A（原生整数芯片与理论发文）的可执行启示**：
  - 方向 A 的无旋转/旋转 Radix-16 KV 必须把 **Q-K 通道级平衡（或纯整数 `E8M0` 2 的幂次通道缩放 $2^{e_c}$）** 纳入硬件原语——2 的幂次通道平衡在整数硬件上只是零乘法的移位操作，却可直接打通 per-token 位平面与 2-bit/4-bit Key 离群隔离的矛盾，无需 KIVI 式破坏 token 级驱逐的 per-channel 分块！

---

## 二、`2502.04420` — KVTuner（Sensitivity-Aware Layer-Wise Mixed-Precision KV）全维度精读审计

### (1) 核心问题与适用前提
- **核心问题**：直指当时 KV 量化的三大痛点：(i) 现有统一低比特量化忽略了**层间与模型间敏感度剧烈差异**——尤其在知识密度高的敏感模型（如 Qwen2.5-7B-Instruct）上，不仅统一 KV2 崩溃，连统一 per-token KV4（GSM8K 均值从 0.7755 暴跌至 0.0078）乃至 KIVI-4（暴跌至 0.1043）均完全失效（Table 5, p. 8）；(ii) 细粒度在线逐 token 混合精度（MiKV、QAQ、ZipCache）引入控制流与动态决策开销，难以对接 FlashAttention、vLLM 与静态图加速；(iii) 工业多模型部署下需按精度/显存约束自动调优。
- **核心思路**：发现 KV 量化敏感度是**模型固有属性（独立于输入 prompt 与领域）**，且 **Key 缓存通常显著比 Value 缓存更关键**；因此提出离线两级剪枝 + 黑盒多目标优化（MOO），为每一层搜索硬件友好的粗粒度 `(K_bit, V_bit)` 精度对（如 `K8V4`, `K4V2`），在线推理**零决策开销**直接加载（Fig. 1 p. 1, §5 p. 6）。
- **适用前提**：面向标准 Decoder-only Transformer（MHA/GQA，亦可叠加 AWQ 权重量化，Table 13 p. 27），允许一次性离线校准与搜索（每模型/每量化模式需跑 200–500 轮 GSM8K-200 评测）。

### (2) 数学原理、精确公式/定理与证明深度
- **核心公式**：
  1. **非对称 RTN 量化与误差指标**（§3.2, Eq. (2), pp. 3–4）：
     $$Q(X) = \mathrm{round}\!\left(\frac{X - z}{s}\right), \quad \hat{X} = Q(X)\cdot s + z, \quad z = \min(X), \quad s = \frac{\max(X)-\min(X)}{2^B - 1}$$
     离线单层无累积误差：$e_k^l = \mathrm{mean}(|K^l - \hat{K}^l|/|K^l|)$，$e_v^l = \mathrm{mean}(|V^l - \hat{V}^l|/|V^l|)$，$e_a^l = \mathrm{mean}(|a^l - \hat{a}^l|)$，$e_o^l = \mathrm{mean}(|o^l - \hat{o}^l|/|o^l|)$；二维误差累积记为 $e_i^l = f_e(e_i^{1:l-1}, e_{i-1}^{1:L}, \dots, e_1^{1:L})$（Eq. (3), p. 4）。
  2. **离散多目标优化问题**（§5.1, Eq. (4), p. 6）：
     $$\min_{P \in S^L} \big(f_m(P),\, f_a(P)\big) \quad \text{s.t.} \quad f_m(P) \le M,\; f_a(P) \le \Delta A$$
     其中 $P = \{(P_k^l, P_v^l)\}_{l=1}^L$，$f_m(P) = \frac{\sum(P)}{2L}$，$f_a(P) = A_{\mathrm{LLM}}(\mathrm{KV}_{\mathrm{half}}) - A_{\mathrm{LLM}}(\mathrm{KV}_P)$。
  3. **Lemma 1（§4.4 p. 5，证明见附录 A p. 16）**：*"Only attention heads with sparse and concentrated patterns demonstrate consistent robustness to low-precision KV cache quantization."*
     - 证明展开（Eq. (5)–(6), p. 16）：
       $$\hat{a}_i = \frac{\exp(q(K_i + \Delta K_i))}{\sum_{j=1}^S \exp(q(K_j + \Delta K_j))} = \frac{\exp(q K_i)}{\sum_{j=1}^S \exp(q K_j)\frac{\exp(q \Delta K_j)}{\exp(q \Delta K_i)}}$$
       分两种情况讨论 $\hat{a}_i = a_i$：Case 1 为所有 $j$ 满足 $q\Delta K_i = q\Delta K_j$（几乎不成立）；Case 2 为存在支配性 key token $i$ 使 $\exp(qK_i) \gg \exp(qK_j)$，从而 $\hat{a}_i \approx 1$、其余 $\hat{a}_j \approx 0$。
- **证明深度审慎评价**：**非常浅的定性启发式推导，绝非严格数学定理**。其假设量化误差 $\Delta K \sim \mathcal{N}(0, \sigma^2)$ 且令 $\sigma = \frac{\max(K)-\min(K)}{2^B-1}$（实际上均匀量化噪声是有界近似均匀分布，标准差为 $\Delta/\sqrt{12}$ 而非高斯分布且标准差为 $\Delta$）；同时仅做“$\approx 1$”极限比对，没有给出关于熵/稀疏度/最大权重间隙的定量不等式界，也没有耦合 Value 量化误差或有限精度舍入误差。

### (3) 数值格式、编码、尺度与比特开销
- **格式与候选集**：标准无符号整数位宽 $\{2, 4, 8\} \times \{2, 4, 8\}$（每层 9 种 `(K, V)` 组合）。
- **两种底层量化模式**：
  - `per-token-asym`：K、V 均按 token 维度非对称量化。
  - `KIVI`：K 按 channel 维度非对称量化、V 按 token 维度非对称量化，采用 HQQ 后端（HF `transformers` v4.46.2），**group size = 32，residual length = 32**（App. C p. 17）。
- **关键比特记账审计发现**：KVTuner 的核心显存指标 `Equivalent KV cache bits` $f_m(P) = \frac{\sum(P_k^l + P_v^l)}{2L}$ **仅统计纯整数 payload 比特均值，未计入 FP16 尺度与零点元数据（group size=32 时每元素额外 +1.0 bit！）以及 32-token 高精度残差缓冲开销**。因此论文标称的 "3.25-bit" 在真实物理存储上约为 4.25b（外加残差窗），与我方全口径物理比特 $B_{\mathrm{phys}}$ 对比时必须换算拉齐。

### (4) 核心算法、在线/离线开销与复杂度
- **三阶段离线自动搜索**（§5.3 pp. 6–7, App. C–D pp. 17–22）：
  1. **层内 Pareto 剪枝**：在 20 条 0-shot GSM8K prompt 上做无误差累积离线剖析，按等效位宽与相对输出误差 $e_o^l$ 筛除每层非 Pareto 精度对（典型保留 5 项 `{KV8, K8V4, KV4, K4V2, KV2}`；第 0 层或 KIVI 模式部分层偏好 `K4V8`/`K2V4`，Table 4 p. 7），搜索空间由 $9^L$ 降至 $5^L$（Llama-3.1-8B：$3.4\times 10^{30} \to 2.3\times 10^{22}$）。
  2. **层间 DBSCAN 聚类**：先按相同的层内候选集分桶，再以各候选对的 $e_o^l$ 向量为特征执行 **DBSCAN**（$\varepsilon=0.05$, `min_samples=2`，App. D.1.2 p. 19），将 $L \in [28, 64]$ 层压缩为 $G \in [4, 8]$ 个敏感度簇（Llama-3.1-8B 降至 $5^6 = 15{,}625$，Table 10 p. 20）。
  3. **黑盒 MOO 端到端搜索**：调用 **Optuna + MOEA/D**，以 GSM8K 前 200 条 4-shot 样本的**端到端生成准确率**与等效位宽为双目标（prefill 与 decode 均开启 KV 量化以放大误差累积），在 4-bit 与 6-bit 软约束下各跑 **200 轮**（Qwen2.5-7B KIVI 因 200 轮结果异常扩展至 **500 轮**，App. D.3 p. 20）。
- **在线开销**：**严格为零**（无动态判定、无分数统计、无分支控制流）。
- **离线开销**：剪枝阶段仅需数分钟，但 200–500 轮完整 GSM8K-200 自回归生成评测构成显著离线 GPU 耗时（论文未报告具体 GPU-hours）。

### (5) 硬件/内核/系统实现
- **精度评测框架**：HuggingFace `transformers` v4.46.2（KIVI-HQQ）+ `lm-evaluation-harness`。
- **真实 CUDA 内核吞吐实测**（§6.4, Table 8, p. 9）：复用**官方 KIVI CUDA kernel**，在 Llama-3.1-8B-Instruct 上测量端到端生成吞吐（含定量化/反量化开销）：
  - `BS=64, inputLen=128`：KV8 = 3,836 tok/s → KVTuner-C4.91 = 4,240（+10.53%），**KVTuner-C3.25 = 4,652（+21.25%）**（对比 KV4 = 4,567，K4V2 = 4,697）。
  - `BS=16, inputLen=512`：KV8 = 1,102 → C4.91 = 1,239（+12.41%），**C3.25 = 1,296（+17.55%）**。
  - `BS=8, inputLen=1024`：KV8 = 549 → C4.91 = 600（+9.22%），**C3.25 = 641（+16.79%）**。
- **系统友好性**：层内全均匀精度天然兼容 FlashAttention、vLLM、SGLang 与 CUDA Graph 静态图（但论文仅测试了 KIVI CUDA 核，未做 vLLM/SGLang 实测，且未说明 Table 8 所用具体 GPU 型号）。

### (6) 实验规模、模型、基准与精确量化结果
- **模型规模**：覆盖 3B–32B 共 10+ 模型——Llama-3.1-8B-Instruct、Llama-3-8B-Instruct、Llama-2-7B/13B-chat、Mistral-7B-Instruct-v0.3、Qwen2.5-{3B, 3B-AWQ, 7B, Math-7B, 14B, 32B}-Instruct。
- **基准集合**：WikiText 词级 PPL（Table 2）、GSM8K 0/4/8/16-shot CoT 与 CoT-as-multiturn（Tables 5, 12–14）、GPQA Extended 5/10/20-shot（Table 6）、20 项 LongBench（Table 7）、C-Eval/MMLU/TriviaQA/RACE/TruthfulQA（Tables 12–13）。
- **核心精确数据**：
  - **Key 显著重于 Value 的铁证**（Table 2 p. 4 & Table 3 p. 5 & Table 9 p. 17）：
    - Llama-3.1-8B-Instruct 相对注意力输出误差 $e_o$（per-token-asym）：KV8 = 0.014，K8V4 = 0.100 vs. K4V8 = 0.168；**K4V2 = 0.453 vs. K2V4 = 0.892**（同 3b 均摊，高 K 误差减半！）。
    - WikiText PPL（Table 2, Qwen2.5-7B-Instruct）：KV8 = 9.56，K8V4 = 9.39，K8V2 = 9.45；而 K4V8 骤升至 **220.83**，KV4 = **235.03**，KV2 = **4016.10**。
  - **GSM8K 6 组平均准确率**（Table 5, p. 8）：
    - Llama-3.1-8B-Instruct：BF16 = 0.8038；KIVI-8 = 0.8033，KIVI-4 = 0.8011，KIVI-2 = 0.6327；**KVTuner-C3.25（KIVI）= 0.7925**；per-token KV4 = 0.7765，KV2 = 0.0195，KVTuner-C5.44 = 0.8006，C3.59 = 0.7660。
    - Qwen2.5-7B-Instruct：BF16 = 0.7755；per-token KV4 = **0.0078**、KIVI-4 = **0.1043**（双双崩盘）；**KVTuner per-token C4.00 = 0.7559**、C5.00 = 0.7703；KVTuner KIVI C5.96 = 0.7724、C3.92 = 0.6160。
    - Qwen2.5-3B-Instruct：BF16 = 0.6284；per-token KV4 = 0.2205 → **KVTuner-C4.00 = 0.6278**；KIVI-2 = 0.0556 → **KVTuner-C3.44 = 0.6280**、C3.17 = 0.6219。
  - **GPQA Extended 均值（per-token-asym）**（Table 6, p. 8）：Qwen2.5-7B BF16 = 0.3272，KV4 = 0.0659，**KVTuner-C4.0 = 0.3254**；Llama-3.1-8B BF16 = 0.3065，**KVTuner-C3.59 = 0.3162**。
  - **20 项 LongBench 均值（Qwen2.5-7B-Instruct）**（Table 7, p. 9）：BF16 = 0.7956；per-token KV4 = 0.6343 → **KVTuner-C4.0 = 0.7960**；KIVI KV4 = 0.7723 → **KVTuner-C3.92 = 0.7903**。

### (7) 对方方案的已知局限与盲区
1. **无 token 级动态适应与渐进压缩**：静态层位宽无法利用 95%+ 注意力稀疏度，也无法在长流式推理显存吃紧时原地降级回收旧 token 内存。
2. **零误差认证与优化最优性保证**：DBSCAN + 黑盒 MOEA/D 既无 LP 对偶间隙界，也无逐行或有限精度误差认证（Lemma 1 仅是定性说明）。
3. **黑盒校准脆弱性与过拟合风险**：Qwen2.5-7B KIVI 跑 200 轮出现异常需人工扩到 500 轮（App. D.3）；Qwen2.5-3B KIVI 在校准集上 3.44b 竟高于全部 4–6b 配置（Table 5 注），反映 200 条 GSM8K 样本的采样噪声较大。
4. **物理比特低估**：未将 group=32 的 FP16 scale+zero（+1.0b）与残差窗计入等效位宽。
5. **吞吐测试局限**：仅在 1 个模型、最短 128–1024 上下文测了相对 KIVI-KV8 的提升（16.79%–21.25%），未测 8K–128K 长上下文、未测 NIAH 精准检索，也未对比 FP16 FlashAttention 基线。

### (8) 与我方方案的硬核逐维对照
- **KVTuner 碾压/领先我方之处**：
  1. **直接命中我方 Thm. 2 的根本理论盲区**：KVTuner 用 9 个模型的铁证（Tables 2, 3, 9, 12–14）与 Lemma 1 说明，**Key 量化引发的 Softmax 分布漂移才是注意力输出失真与推理崩盘的主因**（尤其 Qwen2.5-7B 在 K4V8 下即崩溃，而 K8V2 近无损）。我方 Thm. 2 却固定了精确 post-softmax 权重 $A$（仅量化 $V$ 或对固定 $A$ 量化），完全绕过了最致命的 $K \to \mathrm{Softmax}$ 扰动链路！
  2. **真实端到端加速与零在线开销**：静态层配置在官方 KIVI CUDA 核上实现 +16.79%–21.25% 真实吞吐提升；我方 `U8-Row` eager FP64 比 BF16 慢 2.04×–4.23×，Module C eager slab decode 慢 2.26×。
  3. **强推理与敏感模型实测**：覆盖至 32B 模型及 GSM8K 多轮 CoT / GPQA / 20 项 LongBench，在 uniform KV4 崩盘的 Qwen2.5-7B 上压到标称 4.0b 近无损；我方尚未在 GSM8K 准确率/GPQA/LongBench 上验证 Module C。
- **我方领先/真实窄增量之处**：
  1. **严格数学与有限精度认证**：我方 Thm. 1 对离散混合精度分配提供精确凸包缩减与 LP 夹逼对偶界（0 违规 / 2,800 DP 切片），Thm. 2 提供零 `log2` IEEE-754 binary64 有限精度整行界（213.91M 行 0 违规）；KVTuner 的 DBSCAN+MOEA/D 均无任何收敛/对偶/误差界。
  2. **正交的动态位平面降级能力**：KVTuner 是完全静态的层位宽，无法做在线流式原地降级与显存回收；我方 Radix-16 位平面支持无重算进位降级（Triton 0.0346 ms）与实测 3.53× GPU slab 回收。
  3. **严苛全口径比特记账**：我方完整计入尺度/元数据/瞬态峰值，不玩“只算 payload 比特”的账面压缩。
- **本质重叠**：均聚焦于非均匀敏感度下的混合精度 KV 分配；但粒度不同（KVTuner = 离线层间 `(K,V)` 粗粒度 MOO；我方 = Module A 权重通道凸包 MCKP + Module B/C token 级位平面深度）。

### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 的修正建议与对方向 A 的启示
- **总表修正**：维持 `A.4` 判定为 **`P`**，但建议在 `A.4` 补充 KVTuner 的关键反衬：*"KVTuner [2502.04420] 实证了 Key 量化主导 Softmax 漂移（K8V2 远优于 K4V8）且粗粒度层间 `(K,V)` 混合精度零在线开销提速 21.25%，从实测维度与 [2605.20868] 共同印证我方固定 $A$ 定理在 Key 侧的适用边界局限。"*
- **对方向 A（原生整数芯片与理论发文）的可执行启示**：
  1. **架构融合（高价值）**：在 Radix-16 整数位平面体系下，**打破 $S_K = S_V$ 的对称绑定！** 对检索头/敏感层直接赋予不对称位平面深度（如 $S_K = 2$ [8b] 配 $S_V = 1$ [4b]，即天然硬件友好的 `K2V1` 切片），并用我方 Thm. 1 的**下凸包 MCKP 解析分配器**取代 KVTuner 昂贵的 500 轮黑盒 Optuna 搜索——既保留静态层/头组零控制流开销，又统一了我方目前割裂的 Module A 与 Module C！
  2. **理论攻关**：下一代认证定理必须把 $K$ 量化误差通过 Softmax 雅可比/Log-Sum-Exp 界（结合我方单遍整数在线 Softmax）纳入有限精度认证，否则在审稿人眼中始终会被 [2605.20868] 与 KVTuner 压制。

---

## 三、`2306.14048` — H2O（Heavy-Hitter Oracle）全维度精读审计

### (1) 核心问题与适用前提
- **核心问题**：解决长序列与大 batch 自回归生成时 KV 缓存显存爆炸与访存瓶颈（如 30B 模型 BS=128, $L=1024$ 需 180 GB KV 缓存，§1 p. 1）。
- **核心发现**：(i) 稠密预训练 LLM 推理时注意力矩阵稀疏度超过 95%（以行极大值的 1% 为阈值，§3.1 Fig. 2a p. 4）；(ii) 各 token 的累积注意力分数服从幂律分布，少数高影响 token（Heavy Hitters, H2）与语料共现频次高度正相关，移除 H2 会导致模型功能崩塌（Fig. 2b–c p. 4）；(iii) 仅用因果局部累积注意力识别的 H2 与依赖未来全局注意力的 H2 效果相当（Fig. 2d p. 4）。
- **核心思路**：维护固定预算 $2K$ 的 KV 缓存，均分为 $K$ 个动态 Heavy Hitters（按累积注意力保留）与 $K$ 个最近 token（保证局部连贯性），每步驱逐 1 个低分 token 并原地覆写（§4, App. A）。
- **适用前提**：面向标准自回归解码，假设当前任务所需历史信息在过往解码步中已获得足够累积注意力；实测仅覆盖 MHA 模型（OPT、LLaMA-1、GPT-NeoX），未原生适配 GQA；需要访问每步完整注意力权重行（与原生 FlashAttention 不直接兼容）。

### (2) 数学原理、精确公式/定理与证明深度
- **核心定义与定理**：
  1. **动态次模框架**（Def. 4.1 p. 5；形式化 Def. D.4 p. 34）：定义 $F: 2^{[n]} \times [n] \times 2^{[n]} \to \mathbb{R}$，对任意 $i \in [n]$ 与 $Z \subseteq [i-1]$，假设 $f_{Z,i}(\cdot) := F(Z, i, \cdot)$ 为次模函数。
  2. **H2O 驱逐策略**（Def. 4.3 p. 6 / Def. D.12 p. 36；Alg. 1 p. 6 / Alg. 2 p. 37）：约束 $|S_i| \le k$、$|S_i \setminus S_{i-1}| \le 1$，令 $o_i = D_i^{-1}\exp(Q_{i,*}(K_{S_{i-1},*})^\top)$，$\tilde{o}_i = \tilde{o}_{i-1} + o_i$，评分 $F_{\mathrm{score}}(T) := h(\sum_{s\in T} \tilde{o}_{i,s})$，驱逐 $u = \arg\max_{v \in S_{i-1}\cup\{i\}} F_{\mathrm{score}}((S_{i-1}\cup\{i\})\setminus\{v\})$。
  3. **Theorem 4.4（p. 6）/ 形式化 Theorem D.32（p. 42）**：在“温和假设”（Universal Monotone Def. D.23–24、Universal Dynamic Condition 1：$f_{S_i,i}(S_i) \ge (1-\theta) f_{S_{i-1},i-1}(S_i)$ Def. D.25–26、Universal Dynamic Condition 2：$\mathrm{opt}_i \ge (1-\gamma)\mathrm{opt}_{i-1}$ Def. D.28、Universal Approximate：$f_{S_i,i}(X) \ge \tilde{f}_{S_i,i}(X) - \epsilon_0$）下，取 $\theta = \gamma = \alpha/(10n)$ 与 $\epsilon_0 = \beta/(10n)$，声称每步生成的 $\tilde{S}_i$ 满足：
     $$f(\tilde{S}_i) \ge (1 - 1/e)(1 - \alpha)\mathrm{opt}_i - \beta$$
  4. **附录 D.16–D.22（pp. 43–49, Theorem D.49）**：另外构造了一个带 $\ell_1$ 稀疏惩罚的 softmax 回归问题 $L(x) = \frac{1}{2}\|f(x)-b\|_2^2 + \|\exp(Ax)\|_1 + \frac{1}{2}\|\mathrm{diag}(w)Ax\|_2^2$，在 Hessian 正定（Lemma D.47）与 Lipschitz（Lemma D.48）下给出近似牛顿算法（Alg. 4），每轮复杂度 $O((\mathrm{nnz}(A) + d^\omega)\mathrm{polylog}(n/\delta))$。
- **证明深度硬核审计（实事求是揭露漏洞！）**：
  1. **前提假设与真实算法脱节**：Remark D.14（p. 37）坦承需选取凹函数 $h(z)$（如 $\sqrt{z+1}$ 或 $\log(z+1)$）才具备次模性，而实际实现与 Alg. 1 使用的是线性函数 $h(z)=z$（纯模函数/线性加和，贪心 top-$k$ 本身即精确解，与 $(1-1/e)$ 次模理论无关）；全文**从未证明**真实 Transformer 注意力分布满足次模性或 $O(1/n)$ 级步间平稳假设（$\theta = \gamma = \alpha/(10n)$）。
  2. **归纳证明存在逻辑错误与符号笔误**：在 Lemma D.29（p. 41）与 Lemma D.30（p. 42）的核心归纳步中，证明写道 $f_{S_i,i}(S_{i+1}) \ge f_{S_i,i}(S_i)$ *"follows from Universal Monotone Condition"*——然而满缓存时 $|S_i| = |S_{i+1}| = k$，**$S_i \not\subset S_{i+1}$**，单调性根本不适用！（该步实际依赖的是 Def. D.20 中 $u$ 取 $\arg\max$ 包含候选 $v=i$ 从而不劣于保留 $S_i$）。此外 Def. D.28 写的是 $\mathrm{opt}_i \ge (1-\gamma)\mathrm{opt}_{i-1}$，而 Lemma D.29/D.30 却反写成 $\mathrm{opt}_i \ge (1-\gamma)\mathrm{opt}_{i+1}$；Lemma D.29 证明第 3 行还残留了不属于精确版的 `− i·ϵ_0` 拷贝粘贴错误。
  3. **D.16–D.22 理论块与推理算法完全脱节**：近似牛顿求解 $\ell_1$ softmax 回归与 H2O 在线驱逐无实质算法关联，属于典型的理论附录堆砌。

### (3) 数值格式、编码、尺度与比特开销
- **数据格式**：原生采用**全精度 FP16 KV 缓存**，无内置量化、无位平面编码、无尺度开销；仅在消融实验中正交叠加 FlexGen 的 4-bit 权重量化/KV 量化（Table 6–7, p. 24）。
- **显存与元数据开销**：通过将保留 token 数压至原序列的 20%（$K$ 个 H2 + $K$ 个最近 token）实现 5× 显存削减；每头需维护长度 $2K$ 的累积注意力分数向量（开销极小，远低于 $2K \cdot 2D$ 的 KV 本体，但论文未计入精确字节公式）。

### (4) 核心算法、在线/离线开销与复杂度
- **离线开销**：零。
- **在线流程**（App. A 伪代码, pp. 20–21）：
  - **Prefill**：完整计算注意力矩阵，按列累加注意力分数，若长度 $\ge 2K$ 则筛出 top-$K$ H2 与末尾 $K$ 个最近 token（prefill 计算复杂度仍为 $O(n^2 d)$）。
  - **Decode 每步**：仅与 $2K$ 个缓存 KV 计算注意力（$O(2K \cdot d)$），累加当前步注意力分数，选出 H2 区分数最低者 `evict_ids`，最近区用循环队列（`oldest = ((i-1) % K) - K`）弹出最老 token，通过 `cache_replace` **原地覆写**被驱逐槽位，避免内存搬移与碎片整理。

### (5) 硬件/内核/系统实现
- **系统集成**：在 **FlexGen** 推理引擎内对 OPT 模型进行白盒改造（预分配固定大小 KV 缓冲区 + 循环队列 + 原地覆写，与 FlexGen 的 CPU offload 流水线重叠，App. A pp. 20–21）。
- **真实 GPU 吞吐与延迟实测**（§5.2, Tables 3–5, pp. 8–9；Table 7, p. 24）：
  - **NVIDIA T4（16GB），20% 预算**（Table 3, OPT-6.7B / 30B）：
    - `512+32`：OPT-6.7B 达 35.1 tok/s（BS=4, GPU）vs. FlexGen 20.2（BS=2）、DeepSpeed 10.2、Accelerate 20.4；OPT-30B 达 12.7 tok/s（BS=728, CPU offload）vs. FlexGen 8.1、DeepSpeed 0.6、Accelerate 0.6。
    - `512+512`：OPT-6.7B 达 **51.7 tok/s** vs. FlexGen 16.8（**3.08×**）；OPT-30B 达 **18.83 tok/s** vs. FlexGen 8.5（2.22×）、DeepSpeed/Accelerate 0.6（**>29×**）。
    - `512+1024`：OPT-6.7B 达 **52.1 tok/s** vs. FlexGen 16.9（3.08×）；真实数据集 XSUM（Table 4）：OPT-6.7B **30.40** vs. FlexGen 10.80（2.81×），OPT-30B **6.70** vs. FlexGen 3.29（2.04×）。
  - **NVIDIA A100（80GB），4K–10K 长序列**（Table 5, p. 9）：
    - `2048+2048` OPT-6.7B BS=24：延迟由 99.5s 降至 **53.5s（1.86× 加速）**，吞吐 494.1 → **918.9 tok/s**；放大至 BS=64 时 FlexGen OOM，H2O 达 **1,161.0 tok/s（2.35×）**。
    - `5000+5000` OPT-13B BS=4：214.2s → **155.4s（1.38×）**；`7000+1024` OPT-30B BS=1：57.0s → **50.4s（1.13×）**。
  - **叠加 4-bit 压缩 `H2O-c`（T4, OPT-6.7B）**（Table 7, p. 24）：`512+512` batch 扩至 52，吞吐升至 **72.5 tok/s**（受限于 FlexGen 未优化的 4-bit 反量化核，仅比纯 H2O 的 51.7 提升 1.4×）。

### (6) 实验规模、模型、基准与精确量化结果
- **模型**：OPT（1.3B, 2.7B, 6.7B, 13B, 30B, 66B, 175B）、LLaMA-1（7B, 13B, 30B）、GPT-NeoX-20B、GPT-2（MLP H2 消融）。
- **基准**：lm-eval-harness 5-shot（COPA, MathQA, OpenBookQA, PiQA, RTE, Winogrande）、HELM 0-shot（XSUM, CNN/Daily Mail，1,000 样本）、PG-19 400 万 token 流式评测（Fig. 5 p. 10）、Lost-in-the-Middle 多文档 QA（Fig. 9 p. 26）。
- **精确数据**：
  - **与 Full 及 0/1-shot Full 对比**（Table 1, p. 8，20% 预算）：PiQA / COPA / OpenBookQA / Winogrande——Full 为 80.09 / 81.00 / 44.80 / 71.51，**H2O 为 79.22 / 85.00 / 43.80 / 71.67**，Local 跌至 57.94 / 56.00 / 28.40 / 51.30。
  - **组件消融（OPT-30B, 20% 预算）**（Table 9, p. 27）：PiQA Full 78.51 → 仅 Local 55.82 → 仅 H2 67.25 → **Local+H2 78.45**；OpenBookQA 43.20 → 25.20 / 26.60 → **43.00**。
  - **对比 SpAtten（OPT-30B）**（Table 11, p. 27）：COPA / OpenBookQA / PiQA——SpAtten 82.00 / 41.90 / 77.06，**H2O 84.00 / 43.00 / 78.45**。
  - **正交 4-bit 量化（OPT-30B）**（Table 6, p. 24）：Full 85.00 / 43.20 / 78.51，**H2O + Quant-4bit 84.00 / 43.20 / 78.80**。
  - **生成多样性**（App. C.1, p. 23，XSUM 100 样本 LLaMA-7B）：Self-BLEU（越低越多样）Full = 0.0057，**H2O = 0.0051**，Local = 0.0436。

### (7) 对方方案的已知局限与盲区
1. **不可逆信息丢失引发的检索/安全灾难**：MiKV（2402.18096）已实证 H2O 在 20% 预算下 Line Retrieval 崩盘至 4.0%、50% 预算即触发系统安全提示遗忘与幻觉；根本原因是无法预知未来查询所需的“冷门”历史 token。
2. **早期 token 累积偏置**：附录 B.2（pp. 21–22）自承简单累加注意力分数会强烈偏向早出现的 token（因参与累加的步数多），而改为平均分反而掉点。
3. **显式注意力矩阵依赖**：逐列求和要求物化注意力权重矩阵，与 FlashAttention 的 SRAM 分块在线归一化存在结构性冲突。
4. **未适配 GQA 与现代模型**：全篇基于 2022–2023 年 MHA 模型（OPT/LLaMA-1），未处理 GQA 头共享下的跨 query 组聚合问题。
5. **理论证明脆弱**：如第 (2) 节所述，Theorem 4.4 / D.32 存在假设失真与归纳步误用单调性的硬伤。

### (8) 与我方方案的硬核逐维对照
- **H2O 碾压/领先我方之处**：
  1. **真实端到端推理延迟与吞吐加速**：在 T4/A100 上通过 FlexGen 原地槽位覆写取得实打实的 1.1×–1.9× 延迟缩减、2.3×–3× 吞吐提升（对比 DeepSpeed/Accelerate 达 29×），且跑通 4M token 流式与 66B/175B 大模型评测；我方目前仅完成了 Triton 降级微基准与显存回收测量，decode 路径反慢 2.26×。
  2. **下游任务广度**：覆盖摘要（XSUM/CNN-DM）、常识推理、多文档 QA 与 4M 流式；我方 Module C 仅测 PPL + 合成 NIAH。
- **我方领先/真实窄增量之处**：
  1. **比特级渐进压缩与精度保留**：相比 H2O 的“全 16-bit 或彻底删光”二元策略，我方 `Fixed-Floor INT4` 在 4.5b 预算下保留 99% 历史 token（32K 上下文 NIAH 100%，视野较 BF16 StreamingLLM 扩 3.53×），避免纯驱逐导致的检索全灭。
  2. **原生 GQA 因果闭环与全口径记账**：我方在 GQA $H_{\mathrm{kv}}=8$ 维度跨 query 组取 max 维护 $w_{\mathrm{hist}}$，精确计费 $b_w \in \{16, 32\}$，并通过 12 项双后缀测试证明 0.000000 因果 logit 差。
  3. **数学严谨度碾压**：我方 Prop. 1、Thm. 1、Thm. 2 的证明无逻辑跳步且经 213.91M 行 / 2,800 DP 切片 / 458,760 双射测试验证（0 违规），远比 H2O 附录 D 严密。
  4. **对我方自身 `Online Score` 臂的诚实反审**：我方 Alg. 3 中的 `Online Score` 臂（用因果历史最大注意力 $w_{\mathrm{hist}}$ 驱动降级/驱逐）本质是 H2O 思想的 GQA 混合精度变体；但我方自己 Table `tab:causal-kv` 的实测诚实暴露了它在 NIAH 上全面败给 FIFO `Fixed-Floor`（如 Qwen3 8K 3.5b：20.8% vs. 75.0%；Llama3 8K 3.5b：16.7% vs. 75.0%），直接复现并印证了 H2O 在“检索前未被关注过的冷针”上的固有死穴！
- **本质重叠**：在线基于历史注意力分数筛选关键 KV + 保护最近窗口的机制，H2O 是明确先驱（我方 Module C `Online Score` 与之高度重叠）。

### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 的修正建议与对方向 A 的启示
- **总表修正**：维持 `A.4` 为 **`P`**，无需升级或降级。建议注明：*H2O [2306.14048] 在线注意力驱逐与 FlexGen 真实加速（最高 3×/29× 吞吐）已奠定驱逐先驱，但其理论次模界存在明显假设与证明瑕疵，且不可逆驱逐在检索场景失效（此局限同样体现在我方 Module C `Online Score` 臂上）。*
- **对方向 A 的可执行启示**：
  - 既然 H2O 式的“永久丢弃”会触发冷针误杀、而纯 `Fixed-Floor INT4` 在 4.5b 以上才能 0 丢弃，方向 A 在原生整数芯片上应采用 **“H2O/高活跃度全切片 ($S=4$) + 全量历史最低 1 片 ($S=1$ 或旋转 2-bit) 保底永不置零”** 的分层存储，并将 H2O 的原地循环槽位覆写思想推广到固定尺寸的**位平面分页池（Slab Page Pool）**，以真正换取端到端 decode 加速。

---

## 四、`2610.02713` — WakeKV（Reactive, Reversible KV Residency）全维度精读审计

### (1) 核心问题与适用前提
- **核心问题**：直击近年来大量“一次性静态头分类”KV 压缩方法（DuoAttention、RazorAttention、MoA、HeadKV、FlexiCache、HeteroCache）与“生成期破坏性驱逐”方法（R-KV、G-KV、ThinKV、SCOPE、ReasonAlloc）的共同隐含假设——即注意力头的检索/流式角色在生成过程中保持静态，或被降级页面的信息可永久销毁。
- **核心测量发现**（§2, pp. 2, App. B Table 4 p. 8）：跨 3 个模型（1.5B–8B）和 3 类负载（NIAH、长 CoT MATH-500、多轮回忆），虽然按均值稳定性判定“不稳定头”仅占 2.3%–8.5%，但高达 **75.7%–99.7%** 的注意力头在单次生成中至少发生 1 次显著行为漂移（drift event）；同时廉价在线信号（页面重叠变化、窗口中位数漂移、熵趋势、针权重增量，以及刚生成 token 标记）无法可靠预测“唤醒事件”（最佳 z-score 精确率仅 **0.08–0.20**，召回 0.41–0.70；CoT 中 54% 唤醒突发集中在最忙的 2% 解码步）。
- **核心思路**：既然头角色会变、又难以提前预测预取，WakeKV 放弃一次性头分类与永久驱逐，改用**反应式可逆驻留（Reactive, Reversible Residency）**：每个头在 GPU 上维护容量为 $B$ 页的 LRU 驻留集，超出预算的页面**降级拷贝至 CPU 内存水库（CPU reservoir）而非销毁**，后续若再次被需要则按需取回（Fig. 1b, p. 3）。
- **适用前提**：需要具备大容量的主机 CPU DRAM（足以存下全部被降级页面的全精度 KV 副本）与 GPU–CPU 互联；其核心评测依赖于离线采集的 full-KV 注意力轨迹回放（oracle demand）。

### (2) 数学原理、精确公式/定理与证明深度
- **定理与证明深度**：**零定理、零误差界、零数学证明**，完全是实证测量 + 轨迹驱动仿真研究。
- **精确公式**：
  1. **相邻步活跃头 Jaccard 指数**（Eq. (1), §2.1, p. 2）：
     $$J(A_t, A_{t+1}) = \frac{|A_t \cap A_{t+1}|}{|A_t \cup A_{t+1}|}$$
  2. **随机校正重叠率（FlexiCache RCO）**（Eq. (2), §2.1, p. 2）：
     $$\mathrm{RCO}(A, B) = \max\!\left(0,\; \frac{|A \cap B|/K - K/N}{1 - K/N}\right), \qquad K = \min(|A|, |B|)$$
  3. **在线因果 z-score 唤醒检测器**（§2.2, p. 2）：$z_t = (x_t - \mu_{t-w:t})/\sigma_{t-w:t}$（尾随窗口 $w=32$ 步）。
  4. **GQA 物理页负载建模**（App. C.1, p. 8）：每页字节数 $2Pdb$（$P=16$ token，$d=128$ 通道，$b=2$ 字节/标量，即 8 KiB/页/KV 头）。

### (3) 数值格式、编码、尺度与比特开销
- **数据格式**：**零量化、零比特压缩！** GPU 驻留页与 CPU 水库均保存**完整未压缩 16-bit（FP16/BF16, $b=2$ B）**KV 状态（§3 p. 2：“holding every demoted page's full, uncompressed key/value state”）。
- **比特与显存开销**：GPU 侧仅按头限额 $B \in \{8, 16, 32, 64\}$ 页（每页 16 token）限制驻留显存，但 **GPU + CPU 总内存占用 $\ge 100\%$ 全量 FP16 KV 缓存**。App. C.1（p. 8）的 GQA 峰值负载建模亦明确声明排除了瞬态准入、未需求页面、分配器开销、模型权重与 CPU 水库占用。

### (4) 核心算法、在线/离线开销与复杂度
- **WakeKV 驻留规则**（§3, pp. 2–3）：
  - 以 16-token 页为单位，每头维护按最近访问排序的 GPU LRU 集合（上限 $B$ 页）。
  - **关键审计点（Oracle Demand 仿真）**：回放中直接用离线全量注意力的 **top-64 位置所在页作为 oracle demand**；命中页移至 LRU 前端，新需求使集合超 $B$ 时将 LRU 末尾页降级到 CPU 水库；再次需求曾被降级页计为一次 miss（可无损取回）。
  - **非 Oracle 需求检测差距**（App. C.2, Table 6, p. 9）：单独在 6 条 8K Mistral-7B/NIAH 轨迹上对比离线页选择器，预算 $C=16$ 页时：Budgeted Oracle 召回 0.905，前一步页极大值 0.642（但仍需全量注意力摘要开销！），Key 中点法 0.478，Quest 风格界仅 **0.438**——说明真正线上部署时如何低开销发现“被唤醒的冷页”仍是未解瓶颈。
- **在线/离线开销**：无离线头分类校准开销；但真实系统下的在线开销包含每次 miss 触发的 PCIe CPU→GPU 传输停顿（stall time）及需求检测开销，**两者在 WakeKV 仿真中均未建模**（§3 p. 3：“Replay models neither transfer time nor accuracy”）。

### (5) 硬件/内核/系统实现
- **重大实测核查发现**：**WakeKV 自身的 LRU 可逆驻留策略从未在真实 GPU 上实现或运行！**
- §5.2（p. 4）作者非常诚实地披露：*"The shim does not execute WakeKV's LRU rule."* 论文所做的“Real-Hardware Deployment”实际上是一个 **FlexiCache / vLLM 垫片（shim）配置扫描**——将 FlexiCache 中“稳定/稠密头（dense heads）”数量强制设为 0，并扫描重排间隔 $R \in \{1, 2, 4, 8, 16\}$：
  - **NVIDIA A30（24GB）, Mistral-7B, LEval 8k→1000 / LongBench（4×30 样本）**（Table 2, p. 4）：
    - Stock FlexiCache（$R=16$, 64 dense heads）：114.4 tok/s（1.00×），LongBench 100%（相对 stock 而非 Full KV）。
    - Zero dense $R=1$：153.6 tok/s（1.34×），97.4%；$R=4$：226.3 tok/s（1.98×），99.1%；$R=16$：**266.6 tok/s（2.33×）**，95.0%。（作者亦坦言部分提速来自取消稠密头后减少了注意力计算量，而非纯显存收益）。
  - **附录 D 的 A100 反例（关键！）**（Table 7, p. 9）：
    - **A100 80GB**（24 prompts, 8k→1000）：**Full KV = 440.76 tok/s**（LongBench 40.93），而 FlexiCache 64-dense $R=1$ 仅 **202.83 tok/s**（LongBench 41.56），慢于 Full KV 超过 2×！
    - **A100 40GB**（8 prompts, 8k+128，Table 7）：**Full KV 在全部 4 组配置下吞吐最高**，且 Zero-dense $R=1$ 在 3/4 组下**输给 Stock FlexiCache**（`f=0.50, seq=4`: 48.62 vs. 55.21 [-11.9%]；`f=0.75, seq=1`: 32.12 vs. 38.83 [-17.3%]；`f=0.75, seq=4`: 46.73 vs. 85.25 [-45.2%]，Full KV 高达 105.63 tok/s）。

### (6) 实验规模、模型、基准与精确量化结果
- **模型**：Qwen2.5-3B-Instruct、DeepSeek-R1-Distill-Qwen-1.5B、DeepSeek-R1-Distill-Llama-8B、Mistral-7B（仅用于 NIAH 与 FlexiCache/vLLM 硬件实验）。
- **负载与规模**：NIAH（~5K 填充；Mistral 8K）、长 CoT（MATH-500，最多生成 2,048 token）、多轮回忆（注意 GQA 回放总计仅 20 条轨迹：9 条 NIAH、1 条 multi-turn、每 CoT 模型 5 条，§4 p. 3）。
- **精确量化结果**：
  - **头漂移指标**（Table 4, p. 8）：相邻步 Jaccard 0.53（Qwen-3B NIAH）/ 0.79（Qwen-3B Multi-turn）/ 0.82（R1-1.5B CoT）/ 0.93（R1-8B CoT）；不稳定头比例仅 2.3%–8.5%，但**发生 $\ge 1$ 次漂移事件的头占比达 75.7%–99.7%**（对比时间打乱零假设 53.8%–99.0%；注：作者诚实披露 NIAH 漂移率在 v2 为 0.997 而 v1 为 0.63，“差异尚未解决”）。
  - **Oracle 回放失效率对比**（Table 1 p. 3, Table 3 p. 7）：
    - vs. Frozen（等均值驻留内存插值）：WakeKV 胜 **17/17**（例：Mistral/NIAH ~56K 页，0.055 vs. 0.407，降低 7×）。
    - vs. Destructive Evict（同 LRU 规则但破坏性驱逐，等预算 $B$）：WakeKV 胜 **19/20**（唯一败点：R1-8B/CoT $B=8$ 时 0.632 vs. 0.624，因召回旧页改变了后续驻留集）。
    - vs. 轨迹简化版 SnapKV / 均匀 R-KV / ReasonAlloc（等内存）：WakeKV 胜 **32/32** 可比点（例：R1-8B/CoT ~28K 页，0.078 vs. R-KV 0.132）。
  - **GQA 分组回放**（App. C.1 Table 5, p. 8）：等峰值字节下 WakeKV 胜 Frozen **10/10**（单轨迹 39/39）；等预算对比 Evict 为 10 胜 1 平 5 负（例：R1-8B CoT $B=64$，同 112.83 MB 峰值下失效率 0.031 vs. 0.056）。

### (7) 对方方案的已知局限与盲区
1. **无真实端到端精度与传输时延评测**：核心结论全基于“oracle 需求下的页失效率”，既未测 PCIe 取回停顿时间，也未测真实生成准确率；将“可取回 miss”与破坏性驱逐的“永久丢失 miss”放在同一 miss-rate 纵轴上对比具有天然偏向性。
2. **无真实 WakeKV 系统实现**：唯一真机测试不跑 WakeKV，且在 A100 上全面落后于 Full KV。
3. **不减少系统总内存（零量化）**：所有降级页以全 16-bit 留在 CPU 内存，无法服务于无大容量主机内存的端侧/纯 HBM/片上 SRAM 场景。
4. **实用化需求检测缺口大**：Quest/Key 中点等无需全量注意力的检测器在 $C=16$ 下漏检率超过 50%（Table 6）。
5. **样本极小与未解复现差异**：仅 1.5B–8B 小模型，multi-turn 仅 1 条轨迹，NIAH 漂移率 v1（0.63）与 v2（0.997）的巨大差异未查明原因，且对比基线（SnapKV/R-KV/ReasonAlloc）均为脱离原码的简化轨迹复现。

### (8) 与我方方案的硬核逐维对照
- **WakeKV 碾压/领先我方之处**：
  1. **长 CoT 与多轮对话中“头动态漂移”的一手实证诊断**：用 RCO 与时间打乱零假设定量证明 76%–99.7% 的头在生成中会改变关注模式、且低成本预测器无效（精确率 0.08–0.20）。这从根源上解释了为何 H2O 以及我方 Module C 的 `Online Score` 在冷启动深层检索中会灾难性失效——这是我方目前缺乏的机理级洞察。
  2. **可逆性设计理念**：用 CPU 水库保证任何被降级页面永不永久丢失；我方 Module C 一旦降级至 $S=0$ 即不可逆丢失。
- **我方领先/真实窄增量之处**：
  1. **真实比特级物理显存压缩（无 CPU 内存膨胀）**：我方直接通过 Radix-16 位平面把 HBM 显存压至 3.53×（1,024 → 290 MiB），不依赖外挂全精度 CPU 水库。
  2. **真实端到端模型推理 + Triton 内核 + 形式化有限精度界**：我方在真实权重与真实推理前向上验证了 PPL、KL、NIAH、0 违规整行界（213.91M 行）与 0.0346 ms Triton 进位核；WakeKV 核心机制仅停留在 20 条轨迹的 oracle 失效率仿真。
  3. **严苛全口径 GQA 物理计账与因果验证**：我方对元数据、瞬态峰值、双后缀因果做了闭环审计，WakeKV 的 GQA 估算排除了瞬态准入与水库开销。
- **本质重叠**：**技术路线重叠度极低**（WakeKV = 全精度 GPU↔CPU 页置换驻留；我方 = 嵌套 Radix-16 位平面量化 + 有限精度认证 + 因果渐进缓存）。两者仅在“降级是否可逆”这一高层设计轴上形成直接对照。

### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 的修正建议与对方向 A 的启示
- **总表修正**：维持 `A.4` 为 **`P`**，但建议在 `A.4` 注明 WakeKV 的真实边界，**避免高估先驱覆盖度**：*"WakeKV [2610.02713] 属零量化的 GPU↔CPU 全精度页可逆驻留（核心策略仅做 oracle 轨迹失效率仿真，真机垫片未执行其 LRU 规则且在 A100 上慢于 Full KV），与我方位平面量化压缩技术重叠低，但其 76%–99.7% 头漂移测量为反对不可逆驱逐提供了重要实证依据。"*
- **对方向 A（原生整数芯片与理论发文）的可执行启示**：
  - **高价值跨界合成（Bit-Plane Tiered Reversible Residency）**：WakeKV 最大的痛点是 (a) 全精度页搬移带宽大，(b) 非 oracle 需求检测漏检超 50%（Quest 仅 0.438）。若结合我方 **Radix-16 嵌套位平面**：在 GPU/片上 HBM 常驻全部历史 token 的 **P0 位平面（4-bit，仅占 1/4 显存）**，同时将 **P1–P3 残差位平面（12-bit）** 下沉至 CPU/CXL/L2 水库——则 GPU 侧天然拥有全序列 4-bit 粗粒度 Key/Value，既可做高精度低漏检的在线唤醒检测（秒杀 Quest 的区间界），又可在头突然“改变主意”时仅按需拉取 P1–P3 残差片无缝拼回 8/12/16-bit 无损恢复！（注：发文时需显式界定与 ShadowKV、ArkVale、ReadKV、Downshift 的精确差异，不可盲称首创。）

---

## 五、本单元总结：对我方 `CLAIMS_VS_PRIOR_ART.md`（主张 A.4）的最终审定

1. **总体判定维持 `P`（不升级为 `N`，也不降级为 `F`）**：
   - 经全文精读本单元 4 篇论文（与先前已精读的 `[2605.20868]`、ReadKV、RefineKV、Downshift 合并检视），KV 混合精度保留（MiKV）、层间非对称 K/V 混合精度（KVTuner）、在线注意力驱逐（H2O）及可逆页驻留（WakeKV）四大范式均已被既有文献覆盖。
2. **必须补充到 `CLAIMS_VS_PRIOR_ART.md` 条目 `A.4` 的 4 条硬核修正边界**：
   - **边界补充 1（Key 侧短板再坐实）**：KVTuner [2502.04420] 在 9 模型上的系统实证（如 Qwen2.5-7B 在 K4V8 下崩盘、K8V2 近无损）与 `[2605.20868]` 一道证明，我方 Thm. 2（固定 $A$）只覆盖了 Value/固定权重双线性侧，**不能声称覆盖端到端 KV 注意力认证**。
   - **边界补充 2（sub-4-bit 检索短板再坐实）**：不仅 per-channel `KIVI-Asym-2b` 在 2.5–3.5b 击败我方 `Fixed-Floor INT4`，MiKV [2402.18096] 亦用 per-token + prefill Q-K 通道平衡器在 18% 体积（INT4+INT2）保持 92% 检索并消除驱逐安全隐患；我方对称逐 token Radix-16 在 sub-4-bit 缺乏离群隔离机制。
   - **边界补充 3（精准校准先驱实际深度，不妄自菲薄）**：4 篇文献均**无**有限精度 IEEE-754 整行误差认证（MiKV/WakeKV 零定理，KVTuner Lemma 1 仅定性启发式，H2O Thm. 4.4/D.32 存在假设脱节与证明瑕疵）；且 MiKV 无真实内核测试、WakeKV 无真实 LRU 硬件实现且零量化。因此我方窄增量真实稳固，精确限定为：**① 固定 $A$ 下的零 `log2` IEEE-754 binary64 外扩舍入有限精度认证与守护视界 $L_{\max}^{\mathrm{guard}}$（Thm. 2）；② 路径/FP16 尺度/FP32 摄入感知的进位舍入（非截断）Radix-16 位平面降级双射 + Triton 进位核与 3.53× 真实 GPU slab 回收（Prop. 1 + Module C）；③ 精确算术下凸包 MCKP LP 夹逼对偶界（Thm. 1）**。
   - **边界补充 4（暴露并修复我方自身架构割裂）**：参照研究宪章第 1 条“无耦合自洽判据”，我方当前 ICML 稿件的 Module A（权重 MCKP）、Module B（固定 $A$ 认证）、Module C（因果渐进 KV）彼此割裂，且 Module C 缺乏端到端高速融合 decode 核（反慢 2.26×）。下一阶段方向 A 必须将三者统一到**不对称 $S_K \ge S_V$ + 纯整数 2 的幂次 Q-K 通道平衡 + 位平面分级可逆驻留 + 含 Key Softmax 扰动的有限精度整数认证**框架中。

---

## 六、横向对比总表（我方 A.4 方案 + 本单元全部 4 篇论文 × 核心维度）

| 对比维度 | **我方方案（ICML 2027 稿 + `kv_carry_evict.py`）** | **MiKV (`2402.18096`)** | **KVTuner (`2502.04420`)** | **H2O (`2306.14048`)** | **WakeKV (`2610.02713`)** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **核心范式** | Radix-16 进位位平面 + 权重凸包 MCKP + 固定 $A$ 整行认证 + 因果渐进 KV（三模块解耦） | 重要性感知混合精度 KV（热高精 + 冷低精保留，永不彻底驱逐） | 敏感度感知离线层间粗粒度 `(K,V)` 混合精度 MOO 搜索 | 在线累积注意力 Heavy-Hitter + 最近窗不可逆驱逐 | 反应式可逆 GPU LRU + CPU 全精度水库页驻留（零量化） |
| **压缩/管理粒度** | 权重：通道；认证：逐行逐边；因果 KV：逐 token-GQA 头 $S\in\{0..4\}$ | 逐 token（Important vs. Retained 两档） | 层间粗粒度 `(K_bit, V_bit)`（层内全统一） | 逐头逐 token（$K$ 个 H2 + $K$ 个最近） | 逐头 16-token 页（GPU 上限 $B$ 页） |
| **数学定理与证明深度** | **高**：Prop. 1（FP32/FP16 路径界）、Thm. 1（MCKP 精确对偶）、Thm. 2（零 `log2` binary64 整行认证）；0 违规验证 | **无**（零定理、零误差界） | **弱**：Lemma 1（仅基于高斯假设的定性极限分析，无定量界） | **弱且有瑕疵**：Thm. 4.4 / D.32 动态次模界（假设 $O(1/n)$ 漂移且未证适用；Lemma D.29/30 误用单调性） | **无**（纯实证统计指标 Jaccard / RCO / z-score） |
| **数值格式与元数据记账** | 平衡有符号中踏板 Radix-16（$S\in\{0..4\}$）+ FP16 G32 尺度；**全口径计费**（尺度+tier+salience $b_w$+峰值） | 非对称逐 token INT2–INT8（组 $D/2$）+ prefill Q-K 平衡器 $b_{lhc}$；未计 salience/峰值 | 非对称 `{2,4,8}×{2,4,8}`（per-token 或 KIVI per-channel K）；**仅算 payload 位宽**，漏计 G32 scale/zero(+1b) 与残差窗 | 原生全 FP16（仅消融正交叠加 FlexGen 4-bit）；靠删 token 省内存 | 全程无损 16-bit FP16/BF16（总 GPU+CPU 内存 $\ge 100\%$，无比特压缩） |
| **在线/离线开销** | Mod A：离线 0.02–3.85 ms；Mod B：在线逐行排序/回退；Mod C：无离线校准，在线 chunk 降级 | 无离线校准；在线 prefill 算 $b_{lhc}$ + 降级需重算量化 | **在线零开销**；离线需剖析 + 200–500 轮 GSM8K-200 黑盒 MOO | 无离线校准；在线需物化注意力行求和 + 原地槽位覆写 | 无离线校准；在线需页需求检测 + PCIe 取回（仿真均未建模） |
| **可逆性** | Mod B 保留全片可逆（需 16.25–32.25b）；Mod C 降级不可逆 | 保留低精（INT2）近似可逆，但不支持原地无损升回 | 静态层精度，无动态降级/恢复 | **完全不可逆**（驱逐即永久丢失） | **完全无损可逆**（CPU 水库保留完整 16-bit 页） |
| **真实硬件/内核实测** | Triton 进位核 **0.0346 ms** ($4\to 1$)，32L GPU 显存 **1024→290 MiB (3.53×)**；但 eager U8-Row 慢 **2.04–4.23×**，eager unpack decode 慢 **2.26×** | **无真实核/延迟实测**（纯 HF FP16 模拟，显存为理论算值） | 复用官方 KIVI CUDA 核（Llama-3.1-8B，$L\le 1024$）：相对 KIVI-KV8 提速 **+16.79%–21.25%** | FlexGen 实测（T4/A100）：延迟降 **1.1–1.9×**，吞吐升 **2.3–3×**（vs. FlexGen）/ **29×**（vs. DS/Acc） | **WakeKV LRU 无真机实现**；FlexiCache/vLLM 垫片在 A30 较 stock 快 1.34–2.33×，但 **A100 全面慢于 Full KV** |
| **最大实测规模与长度** | 4B–8B；PPL+NIAH 最高 32K（Qwen3, $N=12$）；213.91M 认证行 | 7B–70B（含 GQA）；短上下文（1-shot MMLU/GSM8K, HumanEval, 20 行检索, AlpacaEval） | 3B–32B（含 AWQ/Qwen2.5-7B 敏感模型）；GSM8K 多轮 CoT, GPQA, 20 项 LongBench | 1.3B–175B（仅 MHA）；HELM/lm-eval 8 任务，10K 延迟测速，4M PG-19 流式 | 1.5B–8B；20 条 GQA 轨迹（5K–8K NIAH, 2K CoT MATH-500, 1 条多轮） |
| **代表性量化结果** | U8-Row VO 2K $B=4$: 10.7–11.6× 读缩减、0 违规；Fixed-Floor 32K 4.5b 100% NIAH，但 2.5/3.5b 输给 KIVI-2b | 20% INT4 + 80% INT2（18% 体积）Line Retrieval **92.0%**（H2O 仅 4%）；70B MMLU 20% 无损（67.8%） | Llama-3.1-8B **3.25b** GSM8K 0.7925（BF16 0.8038）；Qwen2.5-7B **4.0b** GSM8K 0.7559（KV4 0.0078）、LongBench 0.7960 | 20% 预算（5× 显存）匹配 Full 精度（OPT-30B PiQA 78.45 vs. 78.51）；4M token PPL 优于 StreamingLLM | Oracle 回放失效率胜 Frozen **17/17**、胜 Evict **19/20**、胜 SnapKV/R-KV/ReasonAlloc **32/32**（无任务精度） |
| **关键短板** | 三模块割裂；Thm. 2 固定 $A$ 缺 Key 扰动界；无高速融合 decode 核；sub-4b 缺乏离群隔离 | 无理论界；无实测加速；仅短上下文；prefill 平衡器长生成可能漂移 | 无动态/token 级压缩；无数学/对偶保证；黑盒 MOO 耗时且过拟合风险；漏计元数据比特 | 永久丢失致检索/安全/幻觉崩坏；早期 token 偏置；不兼容 FlashAttention 与原生 GQA | 核心策略仅 oracle 仿真（无传输时延/无准确率）；不省总内存；非 oracle 漏检 >50% |
