# 深度学术精读审计报告：`U01_0.1_Determinism_Float_vs_Int`

- **任务单元**：`U01_0.1_Determinism_Float_vs_Int`
- **对应主张编号**：`0.1`（`Q32` 整数精确结合律累加 / `Theorem 7-Exact` 前缀溢出充要条件）
- **核心对比主题**：我方 `Q32` 精确结合律累加 / `Theorem 7-Exact` vs 经典超累加器（Neal `1505.05571`）vs 锁序浮点（TBIK `2511.17826`、Detent `2611.10611`、SamePath `2612.11575`）vs 精确整数仿真（BitExact `2612.14014`）vs 认证回退浮点（Certunda `2612.12468`、CertiSum `2611.21584`）
- **审计日期**：2026-12-25
- **审计原则**：零幻觉、零吹捧、实事求是。本报告引用的所有定理编号、公式、表格数字与页码均直接来自实际调用 `read_file(..., ContentLayers=["page_text"])` 逐页通读的 7 篇 PDF 原文及我方源码/文档（[q32_deterministic.py](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/allint4/core/q32_deterministic.py)、[q32_runtime.py](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/allint4/systems/q32_runtime.py)、[cuda_bitplane_q32.cu](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/allint4/systems/cuda_bitplane_q32.cu)、[17_os_storage_vmm_and_deterministic_audit.md](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/articles/17_os_storage_vmm_and_deterministic_audit.md)、[26_honest_negative_results_and_engineering_boundaries.md](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/articles/26_honest_negative_results_and_engineering_boundaries.md)、[CLAIMS_VS_PRIOR_ART.md](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/prior_art/CLAIMS_VS_PRIOR_ART.md)）。

---

## 0. 我方主张 0.1 与代码现状自审基线（Dogfooding Self-Audit）

在逐篇对标 7 篇先驱论文之前，先严格核对我方当前仓库与文档的真实边界（区分"论文/科普宣称"与"主仓代码实际兑现"）：

1. **核心数学主张（`Theorem 7-Exact`）**：在 [第 26 篇](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/articles/26_honest_negative_results_and_engineering_boundaries.md#L22-L31) 中，通过反例 $(2^{62}, -2^{62}, 2^{62})$ 指出仅约束最终和 $|\sum Q_g| \le 2^{63}-1$ 会在任意重排下触发中间有符号 `int64` 前缀溢出，给出任意排列不溢出的**精确充要条件**：
   $$\sum_{Q_g > 0} Q_g \le 2^{63}-1 \quad \text{且} \quad \sum_{Q_g < 0} Q_g \ge -2^{63},$$
   以及对称 $\ell_1$ **充分条件** $\sum_{g=1}^G |Q_g| \le 2^{63}-1$（并显式声明归一化移位 $\delta$）。另有 `Theorem U4-Exact`（含对角线重数 $d+1$）：$64 \cdot K \cdot (d+1) \le 2^{63}-1$。
2. **纯 Python 参考引擎（[q32_deterministic.py](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/allint4/core/q32_deterministic.py)）**：
   - 实现无洞双射二补数 Radix-16 分解（$q_0 \in [-8,7]$，$q_j \in [0,15]$，穷举校验 $256+4096=4352$ 码点）、显式 4-bit nibble 精确 `int64` 矩阵乘（逐乘积/逐移位/逐累加溢出检查）、`ExactInt64RMSNorm`（Q20 平方和）、`ExactQ30CausalAttention`（Q30 Softmax 分母 + 3-nibble×2-nibble 精确整数 PV 收缩）。
   - **自审暴露的真实缺口**：该参考实现仅在微型玩具模块（`d_model=16, n_heads=2, lm_head=12`）验证；其行缩放、`inv_rms`（`math.sqrt`）、Softmax 指数（`math.exp`）和 SiLU（`1/(1+math.exp(-v))`）仍直接调用平台 `float`/C `libm` 超越函数，且 `ExactQ30CausalAttention` 的 `pv_row[d] += acc_d` 未做 `_check_i64` 检查。按 SamePath（`2612.11575`）与 Certunda（`2612.12468`）的跨厂商审计标准，这种超越函数调用无法保证跨 GPU 厂商/跨 C 库逐比特一致。
3. **CUDA 运行时（[q32_runtime.py](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/allint4/systems/q32_runtime.py) + [cuda_bitplane_q32.cu](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/allint4/systems/cuda_bitplane_q32.cu)）**：
   - 采用组长 $G_{\text{sz}}=128$ 的规范 7 级 FP32 `fwht_128_canonical`、**E5M3-Ceil** 二进尺度（$s_{\max}=122{,}880$，注意此处不是 `E8M0`，与主张 0.2 的 `E8M0` 存在口径差异）、12-bit 双射 Radix-16 权重（3 平面，Tier 1/2 含 $+1/2, +1/32$ 无偏中点补偿）与 1–2 平面激活。
   - GPU 核为标量/SIMT `__dp4a` 循环（每输出元素一线程，`--fmad=false`，非 Tensor Core MMA），组内整数点积 $|D_g| \le 2^{25} < 2^{31}$，经 `sh = ex + ew + 14` 移位至 Q32 `int64`，配 `__clzll` 移位溢出检查与 `checked_add_i64` 累积溢出检查，以及分布式全局预认证 `certify_global_tp_no_overflow`（$E_{\max} + \log_2 G_{\text{global}} < 16$，失败即在 `NCCL_SUM(ncclInt64)` 前 fail-closed）。
   - **自审暴露的真实边界**：(a) 它对原始 BF16 权重做了 FWHT-128 + E5M3-Ceil + 12-bit 量化（**改变原始 BF16 模型数学函数**，并非无损未修改 BF16）；(b) 当 `sh < 0` 时执行**组内向零截断**（每组误差 $<2^{-32}$），因此它是对"截断后 Q32 组项"的精确结合律累加，而非无限精度实数累加；(c) 仅覆盖线性层与 `ncclInt64` AllReduce，不含完整 Transformer 的确定性 Attention/RoPE/Sampler CUDA 生产栈；(d) [第 17 篇](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/docs/articles/17_os_storage_vmm_and_deterministic_audit.md) 报告 4×H20 上 80 层 70B `TP=1/2/4` 漂移 `0.000000e+00`、CPU==GPU 逐比特一致，且"+2.7% ~ +10.4%"开销是相对自身 `__dp4a -> fp32` 路径而非 cuBLAS BF16 Tensor Core 峰值吞吐。

---

## 1. 论文逐篇全维度精读（共 7 篇，全部 100% 全文通读）

---

### 论文 1：`1505.05571` — Neal (2015), *Fast Exact Summation Using Small and Large Superaccumulators*
- **阅读覆盖**：全 22 页（pp. 1–22，100% 完整精读）

#### (1) 核心问题与适用前提
- **核心问题**：如何对任意一组 IEEE-754 64-bit 双精度浮点数（`double`）高效计算**精确和**并**正确舍入（round-to-nearest-even）**回最近的 `double`，从而同时解决灾难性抵消/大数吃小数误差，并保证串行、指令级并行（ILP）与多核并行求和的**绝对顺序无关与跨平台复现性**（pp. 1–2）。
- **适用前提**：输入为标准 IEEE-754 `double`（1 符号 + 11 指数 + 52 尾数），运行于支持 C99 `int64_t`/`uint64_t` 且 `double` 与 `int64_t` 字节序一致的通用 CPU（p. 4）；仅处理**标量数组求和**（对点积仅先将乘积舍入为 `double` 再精确求和，未处理 106-bit 精确乘积累加，pp. 3, 18）。

#### (2) 数学原理、精确公式/定理与证明深度
- **核心思想**：源自 Kulisch & Miranker (1984) 超累加器（superaccumulator），但改用**冗余带重叠的二补数分块（carry-save chunks）**避免每次加法全局进位传播与符号-幅度分支（p. 5）。
- **小超累加器表示公式**（p. 5）：67 个有符号 64-bit 块 $c_0, \dots, c_{66}$，相邻块有 **32-bit 重叠**，表示的精确数值为：
  $$\sum_{i=0}^{66} c_i \cdot 2^{32i - 1075}, \quad c_i \in [-(2^{63}-1),\, 2^{63}-1], \quad c_{66} \in [-2^{32},\, 2^{32}-1].$$
  - 最大可表示数 $2^{1069} - 2^{-1074}$，覆盖至多 $2^{45}$ 个双精度数（超过 281 TB 内存）且永不因中间溢出误判为 `Inf`（优于 Zhu & Hayes 2010 的纯浮点法，pp. 5, 20）。
  - 每次进位传播后 $|c_i| \le 2^{32}$，单次加法对任意块增量 $\le 2^{52}-1$，故全局计数器每 $2^{11}-1 = 2047$ 次加法才需一次进位传播，绝无溢出（p. 6）。
- **大超累加器代数消元技巧**（pp. 9–11）：设 4096 个无符号 64-bit 块（对应所有 $2^{12}$ 种符号+指数位组合），内循环**直接把完整 `uint64_t` 位模式（不掩码去指数/符号位）加到对应块**。当累加满 4096 次时，重复加上相同的顶 12 位等价于乘以 $2^{12}$（左移 12 位直接从 64-bit 无符号字中溢出归零！），块内恰好只剩 52-bit 尾数的精确和；不足 4096 次提前归并时，补加 `index * remaining_count << 52` 即可代数抵消高位污染。
- **证明深度**：工程算术构造与精确界推导（无形式化机器证明，但给出完整 C 代码与边界分析，pp. 5–11）。

#### (3) 数值格式、编码、尺度与比特开销
- **输入/输出**：IEEE-754 `binary64`（`double`，指数 $[-1022, 1023]$，最小非规约 $2^{-1074}$）。
- **小超累加器状态**：67 × 64-bit = **536 bytes** + `Inf`/`NaN`/`adds_until_propagate` 字段（p. 8 Fig. 3）。
- **大超累加器状态**：4096 × 64-bit `chunk`（**32,768 bytes**，惰性清零）+ 4096 × 16-bit `count`（**8,192 bytes**，初始化为 `-1`）+ 64 × 64-bit `chunks_used` 位图 + 1 × 64-bit `used_used` 二级位图 + 1 个小超累加器（共约 **42 KiB**，放得进现代 CPU L1/L2 缓存，pp. 10–11 Fig. 4）。

#### (4) 核心算法、在线/离线开销与复杂度
- **无离线开销**；时间复杂度 $O(N)$，空间复杂度 $O(1)$（~544 B 或 ~42 KiB）。
- **小超累加器内循环**（pp. 8–9）：提取符号/指数/尾数、分支处理非规约/Inf/NaN、按高 6 位指数定位 `chunk[i], chunk[i+1]`、低 5 位移位拆尾数并按符号加减，朴素操作约 **19 ops/term**；固定初始化与终结归并成本约 $a/b \approx 12.5$ 次单元素加法（pp. 9, 18）。
- **大超累加器内循环**（pp. 10–12）：仅右移 52 位得索引 `ix`、递减 `count[ix]`、若 $\ge 0$ 则单次无符号加法 `chunk[ix] += u.uintv`，将 Inf/NaN、首次初始化、满 4096 次溢写三类罕见检查合并进单一负号分支，仅约 **8 ops/term**。
- **并行化**：多核切片各自在独立超累加器累加，最后合并两个小超累加器即可（p. 20）。

#### (5) 硬件/内核/系统实现
- 手工优化 C99 源码（展开循环、规避分支），在 16 台真实处理器上以 `gcc 4.6–4.9`、`clang 3.4–3.6` 实测（单线程，pp. 12–13），最终集成目标为作者的 `pqR` 统计计算环境（p. 21）。
- **无 GPU/SIMD/CUDA 实现**（仅 CPU 标量 C 代码，并指出 32-bit x86/ARM 与 NetBurst 架构上整数劣于浮点，p. 17）。

#### (6) 实验规模、模型、基准与精确量化结果
- **平台**：16 台机器（6 款 64-bit Intel、2 款 64-bit AMD、4 款 32-bit Intel、2 款 32-bit ARM、2 款 64-bit UltraSPARC，2000–2013 年发布，Figs. 5–9, pp. 13–18）。
- **基准**：数组长度 $N = 10$ 至 $10^7$（重复 $R = 10^9/N$ 次），分布 $U_1 \exp(30 U_2)$ 镜像取反（精确和为 0）及随机打乱版；对比对象：简单有序求和、奇偶无序求和、Kahan (1965)、Zhu & Hayes (2010) `iFastSum` 与 `OnlineExact`。
- **关键量化数据**：
  - 现代 64-bit Intel/AMD 上，大超累加器在 $N > 1000$ 胜过小超累加器；在 $N \ge 10^4$ 时比简单有序浮点求和**慢不到 2×**（比奇偶无序慢 ~3×，pp. 17, 20），比 `OnlineExact` 快约 **2×**，且在 $N > 1000$ 时**比不精确的 Kahan 求和还快**（p. 18）。
  - 在 Intel Xeon E3-1230 v2（带宽 25.6 GB/s，理论下界 0.3125 ns/term）上，$N=10^7$ 时大超累加器达 **1.16 ns/term**（带宽下界的 3.7×，4 核即可打满内存墙，p. 21）。
  - **小数组短板**：$N \le 10$ 时小超累加器比简单有序求和慢 **10–20×**（初始化与扫描 67 块固定成本主导，p. 21）。
  - **平方范数与点积**（Figs. 10–11, pp. 18–20）：未能如预期与整数循环完全 ILP 重叠，但在大向量上仍比简单有序求和慢不到 2×。

#### (7) 已知局限与盲区
1. **不适合 GPU/矩阵乘高并发**：42 KiB/累加器的大状态无法放入 GPU 每个输出元素；即使 536 B 小超累加器，单线程寄存器也装不下 67 个 `int64` 且会导致严重寄存器溢出。
2. **小规模归约极慢**：$N \le 100$ 时 10–20× 减速，而 LLM 注意力/归一化/矩阵乘里有海量中小规模归约。
3. **未解决精确乘积累加**：对 FP64 点积仍先舍入乘积再求和（pp. 3, 18），未涵盖非线性超越函数与深度学习框架集成。

#### (8) 与我方方案的硬核逐维对照
- **对方领先我方**：Neal 处理的是**全动态范围 IEEE-754 `binary64`（2098-bit 指数跨度）无损精确求和 + 正确舍入到最近偶数**，无需改重量化格式，无溢出/截断妥协；其 4096-bucket 延迟去高位技巧极具算法优雅性。
- **我方领先/窄增量**：针对 LLM 固定块尺度低比特整数点积，我方用**单一 `int64`（8 字节）寄存器**替代 536 B–42 KiB 超级累加器，空间压缩 **67×–5250×**，使 GPU SIMT/Tensor 级并发成为可能；且显式给出了单 `int64` 固定宽度下的精确排列防溢出充要条件（`Theorem 7-Exact`）。
- **本质重叠**：**"将浮点非结合求和映射到定点/整数加法以换取任意并行顺序下的比特不变性"**这一底层算术公理完全重叠（Kulisch 1984 / Neal 2015 / ExBLAS 2015 是公认历史源头）。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定与方向 A 启示
- **判定修订**：维持 **P**（超累加器/整数精确累加的算术先驱地位不可动摇）。
- **方向 A 启示**：在设计下一代原生整数芯片的累加器时，Neal 的"32-bit 重叠 Carry-Save 延迟进位传播"思想极有参考价值——当硬件需要支持大 $K$ 或多平面混合精度（甚至片上合成 FP64）时，可在硬件 MAC 阵列中采用轻量级 **2–4 块重叠整数累加器（128–192 bit）** 替代完整 4288-bit Kulisch 累加器，以极小面积代价彻底消除单 `int64` 的 `sh < 0` 组截断与大 $E_{\max}$ 溢出风险。

---

### 论文 2：`2511.17826` — Zhang et al. (ICML 2026), *Deterministic Inference across Tensor Parallel Sizes That Eliminates Training–Inference Mismatch* (**TBIK**)
- **阅读覆盖**：全 17 页（pp. 1–17，含全部附录 A–I，100% 完整精读）

#### (1) 核心问题与适用前提
- **核心问题**：Thinking Machines 的 Batch-Invariant Operations（BIO）仅解决单卡或固定 TP 下的批不变性，但无法解决**跨张量并行度（TP=1/2/4/8）**的不一致（在 Qwen3-8B AIME24 上仅改变 TP 就造成高达 6.03% 准确率标准差，Fig. 2, p. 3），以及 RL 流水线中 rollout（vLLM TP=4/8）与 trainer（FSDP TP=1）之间的**训推概率失配**（Fig. 1, p. 2）。
- **适用前提**：同构 GPU 型号、同软件栈、BF16/FP16/FP32 未修改权重；TP 规模 $C$ 为 2 的幂；vLLM 需关闭 CUDA Graph、前缀缓存与 chunked prefill（Appendix E.2 & I.1, pp. 14, 17）。

#### (2) 数学原理、精确公式/定理与证明深度
- **根因定位**（Section 3.3, pp. 4–5）：列并行层（`qkv_proj`, `up_proj`, `gate_proj`, `lm_head`）沿输出维 $N$ 切分，不改变归约序；**行并行层（`o_proj`, `down_proj`）**沿归约维 $K$ 切分为 $X_i W_i$ 并做 AllReduce，cuBLAS 卡内顺序累加 + NCCL 卡间 Ring 归约导致不同 TP 形成不同括号结合树（Fig. 5, p. 6）。
- **核心定理 — Appendix C Theorem 1**（p. 13）：定义满二叉树归约算子
  $$T(k_1,\dots,k_{2^t}) = T\big(T(k_1,\dots,k_{2^{t-1}}),\, T(k_{2^{t-1}+1},\dots,k_{2^t})\big),$$
  证明对任意 2 的幂 TP 规模 $C$ 和均匀连续分片 $L_d = \{k_{(d-1)M+1},\dots,k_{dM}\}$（$M = N/C$），有：
  $$T(k_1,\dots,k_N) = T\big(T(L_1),\dots,T(L_C)\big).$$
  证明为标准数学归纳法（对 $C$ 折半归纳，p. 13），严格且简洁，前提是底层叶节点与内部节点使用完全相同的算子 $\oplus$（隐含同一硬件/指令集）。
- **非 2 的幂 $T_K$ 扩展**（Appendix D.1, p. 14）：引入首层累加步数 $K_{\text{first}}$，只要满足 $\frac{T_K}{C \times K_{\text{first}}} \ge TP_{\max}$ 即可保持二叉树顶层拓扑不变。

#### (3) 数值格式、编码、尺度与比特开销
- **数据格式**：原生未修改 BF16 / FP16 / FP32 权重与激活，FP32 树累加（Table 5, p. 16）。
- **显存/寄存器开销**：Tree-Based MatMul 每个输出分块需额外分配深度为 $L = \log_2(T_K/C)$ 的暂存累加器缓冲区 $S[L, B_M, B_N]$ 与长度 $L$ 的计数器 `Count[L]`（Algorithm 1, p. 15），增加了寄存器/共享内存压力和额外加法 I/O（p. 7）。无权重存储膨胀（1.0×）。

#### (4) 核心算法、在线/离线开销与复杂度
- **Algorithm 1（Tree-Based MatMul，p. 15）**：流式二进制进位树归约。每算完一个 tile 写入 `level=0`；若 `Count[level]+1 == 2`（首层为 `Kfirst`）则向上进位 `acc = acc + S[level]` 并清零该层，循环直至遇到空槽。无需显式存储全部 $T_K$ 个叶结果，仅需 $O(\log(T_K/C))$ 额外缓冲，算术总加法次数同为 $T_K-1$，但增加进位控制流与缓冲区读写。
- **Algorithm 2（Custom Tree-Based All-Reduce，p. 15）**：因为 NCCL 即使选 tree 模式在节点内仍默认链式归约（Appendix D.2, p. 14），手写显式二叉树 Reduce + Broadcast（$2 \log_2 W$ 步点对点 `SEND/RECV`）。
- **离线开销**：仅网格搜索分块参数（Table 5：BF16/FP16 取 $B_M=64, B_K=256, B_N=128$；FP32 取 $32, 128, 64$）。

#### (5) 硬件/内核/系统实现
- Triton 实现 Tree-Based MatMul，自定义点对点通信实现 Tree All-Reduce；集成到 **vLLM**、**SGLang** 与 **PyTorch FSDP**。
- **关键妥协**（Appendix E.2 & I.1, pp. 14, 17）：为了对齐 vLLM 与 FSDP，**禁用 CUDA Graph、禁用前缀缓存、禁用 chunked prefill**，且强制 vLLM decode 与 prefill 共用同一固定 tile 的 `TritonAttention`（牺牲 decode 侧优化），甚至在 Qwen3-32B TP=2 上设 `max_num_seqs=1`。
- **实测核吞吐与端到端延迟**：
  - 核级（$K=6144, N=2048$，Fig. 6, p. 7）：大 $M$ 下达 cuBLAS BF16 的 **63%**（~120 vs 190 TFLOPS），FP32 下接近 cuBLAS。
  - 端到端（Qwen3-8B，4× NVIDIA H20 NVLink，TP=4，BS=64，SGLang 后端，Fig. 7 & Fig. 12, pp. 7, 16）：
    - `In 1024 / Out 1024`：BF16 `12.54s` → BIO `16.68s` (+33%) → BIO+TBIK `20.47s` (**+63%**)。
    - `In 4096 / Out 4096`：BF16 `95.55s` → BIO `125.64s` (+31%) → BIO+TBIK `130.36s` (**+36%**)。
    - `In 8192 / Out 8192`：BF16 `320.39s` → BIO `352.85s` (+10%) → BIO+TBIK `391.12s` (**+22%**)。
  - 细粒度分解（Appendix H.1, p. 16）：BIO 占 10–33%，纯 TBIK 在 BIO 上再增 5–30%（其中 Tree-MatMul 占 2–25%，Tree All-Reduce 最多 10%）。

#### (6) 实验规模、模型、基准与精确量化结果
- **确定性基准**（Tables 1–4, pp. 7, 15–16）：4 个模型（Qwen3-8B/32B、Mistral-7B-Instruct-v0.3、Llama-3.1-8B-Instruct）× AIME24 & AMC23 × 12 种配置（BS=8/16/32 × TP=1/2/4/8；32B 为 9 种），分别在 NVIDIA L40S 与 RTX PRO 6000 验证：
  - 唯一输出数 $U$：BF16 为 `8.00–12.00`，BIO 为 `6.73–7.97`，**BIO+TBIK 全部严格为 `1`**。
  - 最大 Top-5 概率差（$\times 10^{-3}$）：BF16 为 `6.79–31.84`，BIO 为 `6.90–31.65`，**BIO+TBIK 全部严格为 `0`**。
- **RL 训推对齐与 GRPO 训练**（Section 5.5, Figs. 8–9, pp. 8–9, 17）：
  - Qwen3-8B（4× L40S，vLLM TP=4 vs FSDP TP=1）：所有 token 概率差归零（Fig. 9）。
  - Qwen3-1.7B GSM8K GRPO（256 训练题/64 评测题，group=8，4× L40S，100 步，Fig. 8）：TBIK 全程 **KL 散度 = 0**，20 步内 Pass@1 突破 0.6，最终达 **0.73**（对比 BIO **0.68**、BF16 **0.60**）。

#### (7) 已知局限与盲区
1. **严格绑定单一 GPU 架构**：L40S 与 RTX PRO 6000 各自内部跨 TP 一致，但**从未实现跨 GPU 代际/跨厂商/GPU-vs-CPU 一致**（不同芯片 MMA 舍入树不同，树外再锁序也没用）。
2. **现代推理优化大面积失效**：禁用 CUDA Graph、前缀缓存、chunked prefill 与 decode 特化注意力；SamePath（`2612.11575` §2.1 p. 4）更实测复现指出 TBIK 开源配置在 Qwen3-8B 并发 64 vs 8 时仅 `0/64` 逐比特一致（因底层引擎小 batch 切了注意力核）。
3. **不支持量化与 MoE**：仅测稠密 BF16，文末明确将量化留作未来工作（p. 9）。
4. **开销仍显著**：22–63% 端到端减速，且未做 warp specialization/NCCL 融合优化。

#### (8) 与我方方案的硬核逐维对照
- **对方领先我方**：(a) **零权重修改**直接跑生产未量化 BF16 checkpoint；(b) 真机打通 **vLLM + FSDP 全套多卡 GRPO RL 闭环**，并在 4 模型 × AIME24/AMC23 上完成端到端长生成验证（我方 `Q32-Runtime` 尚未集成进 vLLM/FSDP 跑完整 GRPO）；(c) 已中 ICML 2026。
- **我方领先/窄增量**：(a) **天然跨硬件/跨架构一致**（我方 4×H20 GPU == 纯 CPU 逐比特一致，TBIK 根本做不到跨设备/跨厂商）；(b) **无需锁归约树拓扑**，任意非 2 的幂分片、Split-K、异步微批皆可自由调度而无需额外 $O(\log K)$ 树状暂存缓冲；(c) 支持低比特渐进存储/VMM 回收与确定性统一。
- **本质重叠**：目标场景高度重叠（消除 TP=1/2/4/8 漂移与 RL 训推失配）。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定与方向 A 启示
- **判定修订**：维持 **P**，但需明确修正原表括号注记——TBIK 付出 **22–63% 减速 + 关闭 CUDA Graph/前缀缓存/chunked prefill** 且**无法跨 GPU 代际/厂商/CPU**，远非"近原生速度完美解决"。
- **方向 A 启示**：TBIK 证明了浮点锁序在跨 TP 与 RL 场景的真实工程痛点（为固定一棵二叉树甚至要放弃 NCCL 节点内通信和 CUDA Graph）。这为我方原生整数架构提供了极佳的反面教材：整数结合律不需要任何树状暂存缓冲区，也不需要改写 NCCL Ring/Tree 通信拓扑，只要硬件/集合通信支持 `int64` 求和（配合 `Theorem 7-Exact` 溢出认证）即可全并行维度自由组合。

---

### 论文 3：`2611.10611` — Xin et al. (Nov 2026), *Detent: Batch-Invariant LLM Serving and RL Rollouts at Near-Stock Speed* (**DETENT**)
- **阅读覆盖**：全 18 页（pp. 1–18，含全部附录 A–C，100% 完整精读）

#### (1) 核心问题与适用前提
- **核心问题**：即便底层算子已是 batch-invariant（批不变），现有引擎（vLLM/SGLang）仍会根据当前 batch 大小/token 数/消息字节数动态选择核及其参数（FA3 split 数与 tile 宽、MoE 18 行调优表、All-Reduce 算法，Fig. 3a, p. 3）。SGLang-Det 与 vLLM-Det 粗暴退回"每算子锁定一个最保守核"（禁 split-KV、单通道 NCCL tree、单硬编码 MoE 配置），导致每输出 token 中位延迟暴涨 **1.59–6.34×（SGLang-Det）** 和 **2.83–10.3×（vLLM-Det）**（pp. 1, 7）。DETENT 旨在保留高速核，仅固定"核选择程序读取的极少数批相关变量"，以**近原生速度（1.04–1.17× Stock）**实现批不变服务与 RL rollout。
- **适用前提**：(a) 用户已提供 batch-invariant 核家族；(b) **严格限定在同一部署 $D$（同引擎版本、同 GPU、同并行度 TP）与同一承诺元组 $T$ 下**；(c) 负载流量分布相对稳定（不跨工作负载类型剧烈漂移，p. 12）。

#### (2) 数学原理、精确公式/定理与证明深度
- **端到端批不变充分条件**（Eq. 1–2, pp. 2–3）：
  $$\underbrace{\text{kernel BI}}_{\text{user-supplied}} \;\wedge\; \underbrace{\text{selection BI}}_{\text{DETENT}} \;\implies\; \text{end-to-end BI},$$
  即 $F(x, s; M, D, T; B) = F(x, s; M, D, T; B')$ 对所有批状态 $B, B'$ 成立。
- **信息流最小顶点割（Minimum Vertex Cut）**（Section 5, pp. 4–5）：将 SelIR 选择程序经部分求值（partial evaluation）与编译器优化降级为包含控制依赖的依赖图（如 Llama-3.1-70B 上 FA3 依赖图有 8,076 个值、26 个选择点，其中 3 个批相关，Fig. 5）。用 **Edmonds-Karp 最大流**求加权最小顶点割（pins），阻断所有从 `Runtime`/`Unpinnable` 批输入到选择点的信息流路径（信息流策略 Denning 1976）。在 MoE 上最小割落在程序内部的 `row key`，单 pin 一次性切断 14/16 个批相关选择点（p. 5）。
- **按家族可加性分解与扰动误差界**（Section 6, Eq. 3, p. 5）：在单流无重叠假设下，$T(a) = C + \sum_f T_f(a_f)$，故联合搜索空间 $\prod_f |L_f|$（Qwen3-30B-A3B 为 `1,607,040`）精确分解为 $\sum_f |L_f|$（`3,020`，实际仅测 `76` 个，Fig. 6）。若跨家族交互相对误差 $\le \delta$，证明有紧界：
  $$T(a^*) \le \frac{1+\delta}{1-\delta}\, T(a), \quad \forall a \in L.$$
  在 Qwen3-30B-A3B 上实测最大交互 $\delta = 1.04\%$，保证分解解距全局最优不超过 `2.1%`（p. 5）。
- **证明深度**：程序分析与组合优化严谨（信息流割集 + 可加性扰动界），但**底层核自身的批不变性依赖用户供给与实证测试电池（26+9 单元），非算术层面形式化证明**。

#### (3) 数值格式、编码、尺度与比特开销
- **数据格式**：原生未修改 BF16（FP8 动态 per-tensor 激活尺度因跨 batch 会破坏 BI，明确列为未支持局限，p. 12）。
- **比特/内存开销**：零权重膨胀；磁盘 JIT 缓存存储 pin 标记 AST 与合法值集合。

#### (4) 核心算法、在线/离线开销与复杂度
- **三阶段流水线**（Fig. 4, pp. 4–6）：
  1. **Compile（每部署+引擎版本一次）**：编写 Python 子集 DSL `SelIR` → 部分求值与化简 → 最大流最小割找 pins（FA3 从纯常量折叠的 12 pins 压缩到 3 pins，候选空间从 $2^{27}$ 缩至 7,168）→ **Pin Value Range Analysis (VRA)** 校验所有 `require`/`assume` 筛选合法值（32 核上判定 FA3 的 7,168 个候选耗时 **130–180 s**；JIT 命中仅 **20 ms**，冷求解单元组 ~5 s，repin ~4 ms，pp. 4, 7）。
  2. **Tune（每工作负载一次）**：跑一次默认元组记录各家族调用计数 $W_f$，按家族独立网格搜索并实测（仅测 Llama-3.1-70B 穷举网格的 **8.0%** 即可达距最优均值 **0.04%**、最坏 **0.75%**，p. 5）。单工作负载调优总耗时 **605–1,148 s**（含 worker 启动，p. 7）。
  3. **Serve（在线零重编译）**：编译后的选择器把 pins 硬化为常量，在线仅对新 `Runtime` 组合校验一次 `require`/`assume`（失败直接退出，绝不静默切换核，p. 5）。

#### (5) 硬件/内核/系统实现
- **语言与引擎**：Solver/VRA/Tuner/SelIR 全 Python 实现；底层采用 DeepGEMM（含调优 padding）、Triton fused-MoE、自研固定 rank 序 CUDA All-Reduce、以及**重编译支持固定 split-stride 的 FA3 CUDA 核**（保留 split-KV，每调用仅增 3 µs，pp. 6–7）。完整接入 **SGLang（2026 dev）** 与 **vLLM 0.26.0**，全程开启 FA3、CUDA Graph、前缀缓存与 chunked prefill（Table 1, p. 6）。
- **核消融诚实度极高**（Appendix C, Table 7, Fig. 14, pp. 17–18）：将 DETENT 自研 GEMM 与 All-Reduce 换入 Stock 反而使 Stock 慢 +0.6%（MoE）和 +2.8%（70B），证明 DETENT 接近 Stock 速度绝非靠偷换更快核或削弱 Stock（连 FlashInfer all-reduce 融合都做了消融，开融合时 DETENT decode 仍为 0.996–1.103× Stock）。

#### (6) 实验规模、模型、基准与精确量化结果
- **主部署**：Llama-3.1-70B-Instruct 与 Qwen3-30B-A3B（MoE），4× H100（TP=4），vLLM & SGLang；另加 8 个扩展部署（Llama-3.1-70B 8×H100 TP=8、Qwen3-14B TP=4、Qwen3-8B TP=2、Llama-3.2-1B、Phi-3.5-mini、gemma-7b-it、Llama-3.1-8B）及 **1× B200**（跨两代 GPU、TP=1/2/4/8、head dim 64–256，Fig. 13, pp. 10–11）。
- **批不变性验证**：26 项标准测试单元 + 9 项强测试单元（对比前 16 个输出 logprob 全部比特）：DETENT 全通（Stock 失败 2–19 项，pp. 6–7, 11）。
- **服务延迟（p50 每输出 token 延迟 / Stock，Fig. 1, 7, 9, pp. 1, 7–9）**：
  - 按负载调优后：几何均值 **1.04–1.17× Stock**（SGLang 上 70B 为 `1.10×`、MoE 为 `1.11×`；vLLM 上 `1.08×`、`1.11×`；p99 几何均值 `1.12–1.22×`），比 SGLang-Det 快 **2.4–2.6×**（p50）/ **2.8–3.0×**（p99），比 vLLM-Det 快 **3.4–5.7×**（p50）/ **3.7–9.1×**（p99）。
  - 消融调优器：未调优默认元组在 SGLang 上比调优后慢高达 **+103%（70B）** 和 **+233%（MoE）**（p. 7）。
  - 单工作负载元组跨负载：同类型内仅增 1.1%（70B）/ 2.7%（MoE），但**跨流量类型漂移时（MoE 用 ShareGPT 元组跑 arXiv B2）延迟暴涨 `4.17×`**，TTFT 从 238 ms 飙至 4.75 s（Fig. 8, pp. 7–8）。
- **GSM8K 准确率**（1,319 题，Table 2, Fig. 10, pp. 7–8, 10）：与 SGLang-Det 差异在 `[-0.15, +0.53]` 百分点（McNemar $p \ge 0.14$）；Stock 在 G1–G3 间改变 33 题（MoE）/ 16 题（70B）答案，DETENT 与 SGLang-Det 为 0。
- **对比 LLM-42（SOSP 2026）**（Llama-3.1-8B，1× H100，ShareGPT，Tables 3–4, Fig. 11, pp. 8–10）：在线场景 DETENT 让 100% 请求确定仅比 Stock 慢 **3.5–5.1%**，而在仅 2% 确定请求时 LLM-42 中位延迟已是 DETENT 的 `1.15–1.20×`，100% 时达 `3.95–5.15×`。
- **RL 闭环**（Section 8.6, Table 5, Fig. 12, pp. 9–10）：
  - 512/512 GSM8K 采样 rollout（T=1）在 8B / 30B-MoE / 70B 上跨 batch 与缓存切分逐比特一致且与 rescore 逐比特一致，吞吐达 Stock 的 `0.84–0.92×`（1.15–1.35× SGLang-Det）。
  - Llama-3.1-8B 100 步 GRPO：100% token 逐比特一致（Stock 仅 1.0–47.7%，SGLang-Det+BIO 9.9–63.9%），rollout 耗时 `1.03× Stock`，整步耗时 `0.96×`（per-token）/`1.09×`（中位步长，因多生成 11% token）。
  - DeepSeek-R1-Distill-Qwen-1.5B BF16 GRPO 崩溃测试：Stock 奖励从 0.733 崩至 0.436（AIME24 Pass@1 从 29.2% 崩至 8.5%）；DETENT 全程 KL=0 稳步升至 0.843，耗时 `1.18× Stock`。

#### (7) 已知局限与盲区
1. **严格无跨 TP、无跨 GPU 代际、无跨厂商、无 GPU-CPU 一致性**：作者在 Limits 第一条即坦承（p. 12）：输出仅在同一部署 $D$、模型与元组 $T$ 内匹配；换 TP 度需另配 TBIK，换 GPU 型号或换元组结果即变（如 GSM8K 上 G1 元组与 G2 元组输出文本不同，p. 8）。
2. **流量漂移风险**：换元组会改变输出比特，不换元组在流量突变时性能可劣化高达 `4.17×`（Fig. 8），在线切换元组还需保证无 batch 混跑。
3. **人工建模负担**：每个算子/引擎的调度逻辑需手工转写为 `SelIR`，且依赖用户自己保证底层核的批不变性。
4. **未覆盖量化**：无法直接处理动态 per-tensor 尺度的 FP8/INT8 服务。

#### (8) 与我方方案的硬核逐维对照
- **对方碾压我方的维度**：在**"单集群同构 BF16 高吞吐服务与单部署 RL rollout 批不变性"**场景下，DETENT 是绝对标杆——不改权重、保留 FA3 split-KV + CUDA Graph + 前缀缓存 + MoE 融合核、在 70B / 30B-MoE 上做到仅 **+4%~17% 延迟开销**且跑通完整 GRPO 防崩溃实验。我方 `__dp4a` Q32 核在 BF16 大并发服务吞吐上完全无法与之相比。
- **我方领先/真实差异维度**：DETENT 的不变性**完全局限于单部署黑盒复现**，无法解决 (a) **跨 TP（TP=1/2/4/8）**、(b) **跨硬件/跨厂商/纯 CPU 监管复算审计**（监管方不可能买与服务商完全同款的 8×H100 集群并复用同一 CUDA/vLLM 编译版本与工作负载元组）、(c) **动态重配/弹性扩缩容不改变比特输出**。我方 Q32 整数结合律天然跨越批大小、TP、流量形态和 CPU/GPU 硬件边界。
- **本质重叠**：几乎无方法重叠（DETENT 是编译器程序分析 + 调优层方案，我方是算术表示与整数结合律层方案），但共同服务于"确定性推理与无漂移 RL"的目标。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定与方向 A 启示
- **判定修订**：原表称"确定性已被浮点方案在近原生速度下解决"——这**仅对 DETENT 所定义的单部署单硬件批不变性成立**，对跨硬件/跨厂商/跨 TP/CPU 审计**完全不成立**！建议将 0.1 判定维持 **P**，但必须精准重写边界注记，区分"同构单部署批不变（DETENT 已近原生 1.04–1.17× 解决）"与"跨硬件/跨 TP/无序结合律确定性（纯浮点锁序无法解决）"。
- **方向 A 启示**：DETENT 暴露了一个极其深刻的架构事实——**浮点非结合律把"性能调优"（选什么 tile/split/all-reduce/元组）与"数学语义"（输出比特）死死耦合在了一起**！所以 DETENT 一旦遭遇流量漂移（ShareGPT → arXiv），要么忍受 4.17× 慢速，要么换元组打破比特契约。而**精确结合律（原生整数芯片）彻底解耦了调度/分块优化与数值结果**——系统可以随流量任意切换 split-K、tile 形状、TP 度甚至计算设备而 0 比特漂移！这正是契合第一性原理（无耦合自洽）的强有力论文立论点。

---

### 论文 4：`2612.11575` — Wang et al. (Duke, Dec 2026), *SamePath: Full-Stack Deterministic LLM Inference Across GPU Generations and Vendors* (**SamePath**)
- **阅读覆盖**：全 23 页（pp. 1–23，100% 完整精读）

#### (1) 核心问题与适用前提
- **核心问题**：首次在**未修改的 BF16 checkpoint** 上实现**全栈、运行时无关且跨 GPU 代际与厂商（NVIDIA Ampere/Ada/Hopper/Blackwell ↔ AMD CDNA3）逐比特一致**（Token ID + FP32 logprob）的 LLM 推理服务系统，同时保留动态批处理、前缀缓存、张量并行、混合线性注意力（GDN）、稀疏 MoE 与**投机解码（MTP/EAGLE-3/DFlash）**（pp. 1–3, Table 1）。
- **适用前提**：仅覆盖**推理前向**；未修改 BF16 权重；TP 度需整除 4（TP∈{1,2,4}，更大 TP 需新数值计划，p. 19）；目标硬件需具备精确 `int8×int8→int32` 矩阵单元与 IEEE-754 基础算术（用于 Cross/XV 层级）。

#### (2) 数学原理、精确公式/定理与证明深度
- **五层泄漏模型**（Section 2.2, Table 2, pp. 4–5）：系统刻画了从 ➊ 采样与算法、➋ 运行时、➌ 核函数、➍ 编译器降级（如 Blackwell 上 Triton 3.7 静默将 BF16 加载转 FP32 的 $\ge 64$ 行点积降级为 `tcgen05.mma kind::tf32`，Table 5, p. 18！）、到 ➎ 物理硅片（矩阵单元舍入、SFU 近似函数、32-lane warp vs 64-lane wavefront）的全栈泄漏。
- **数值计划（Numerics Plan）与执行（Execution）解耦 + 三级硬件信任阶梯**（Section 3 & 5, Fig. 1, pp. 6–7, 10–12）：
  - **Tier 1 — `Family`**（Hopper ↔ Blackwell）：信任原生 BF16 矩阵单元、NVIDIA SFU 与 32-lane 规约，仅锁定 K 链顺序与 MoE K-block=32。
  - **Tier 2 — `Cross`**（Ampere/Ada/Hopper/Blackwell 跨 4 代 NVIDIA）：引入 **`bal8`** 精确整数矩阵乘（受 Ozaki 启发，Section 5.2, Fig. 3, p. 11）——沿 $K$ 切 128 宽块，每块求精确 2 的幂指数 $e = \lfloor \log_2 \max_j |v_j| \rfloor$，缩放截断为 22-bit 有符号整数 $q_j = \text{trunc}(v_j \cdot 2^{21-e})$（$|q_j|<2^{22}$），拆为 **3 个平衡基-256 `int8` 位平面** $(h, m, \ell) \in [-128,127]^3$ 使 $q_j = 2^{16}h + 2^8 m + \ell$；计算 9 个乘积中的 **8 个**（省略 $t_{\ell\ell}$）：
    $$S = 2^{32} t_{hh} + 2^{24}(t_{hm}+t_{mh}) + 2^{16}(t_{h\ell}+t_{mm}+t_{\ell h}) + 2^8(t_{m\ell}+t_{\ell m}), \quad \text{(Eq. 2)}$$
    块内精确整数折叠后仅舍入一次到 FP32，乘精确 2 的幂 $2^{e_a+e_b-42}$，再按升序块顺序 FP32 累加。Attention 与 GDN 点积改用有序 FP32 FMA 链。
  - **Tier 3 — `XV`**（NVIDIA ↔ AMD 跨厂商，Section 5.3, p. 12）：在 Cross 基础上替换跨厂商分歧的两类硬件行为：(a) **软件超越函数**，如 $2^x \approx 2^n P_8(f)$（Eq. 3，8 阶 Horner 多项式，$n=\lfloor x+1/2\rfloor, f \in [-1/2, 1/2]$，1–2 ulp）与固定步数 Newton-Raphson `rcp`/`div`/`rsqrt`；(b) **64-bit 有符号定点归约**（Eq. 4）：
    $$\text{sum}(x) = 2^{-k}\,\text{RN}\!\left(\sum_i \text{trunc}(x_i 2^k)\right), \quad k = 42 - e,\; e = \lfloor \log_2 \max_i |x_i| \rfloor,$$
    以整数结合律彻底消除 32-lane vs 64-lane 归约树差异；CPU FP64 预建 RoPE 表；64-bit 定点前缀和实现确定性 top-k/top-p（最小索引破平）。
- **运行时无关逻辑坐标网格**（Section 4, Fig. 2, pp. 8–10）：
  - **Draft-无关投机解码**：用位置键控 Gumbel-max $z_t = \arg\max_j(\log p_t(j) + g(s,t,j))$（Eq. 1）逐位检验草稿 $d_\tau = z_\tau$，完全不依赖草稿分布 $q$（耦合 Gumbel 接收率 $\ge (1-\delta)/(1+\delta)$ vs 标准拒绝采样 $1-\delta$），草稿模型可完全非确定运行！
  - **绝对序列网格**：Attention 按绝对位置 512-key 切块（块内 64-key tile，自左向右合并）；GDN 按绝对位置 64-token 切块（不满零填充，仅在块边界存状态）。
  - **TP 不变 4-Cell K-Grid**：行并行 $K$ 固定切为 4 个逻辑单元 $c_0,c_1,c_2,c_3$，各单元独立归约并舍入一次到 BF16，再按固定 FP32 二叉树 $(c_0+c_1)+(c_2+c_3)$ 合并（Fig. 2b）。
- **证明深度**：系统不变式 + 经验/实证验证（三级 Check Gates：算子/模块/端到端参考档案 + PTX/AMDGCN 汇编 diff 审计环），无形式化定理证明，且 `bal8` 省略 $t_{\ell\ell}$ 与小值截断属于"明确定义的近似算术"而非无损数学精确（p. 11）。

#### (3) 数值格式、编码、尺度与比特开销
- **输入权重**：未修改 BF16 checkpoint。
- **权重布局开销**（Section 5.5, p. 13）：`bal8` 预切分 3 个连续 `int8` 平面占用 **3 bytes/param（原始 BF16 的 1.5× 显存）**；显存紧张时可回退为核内在线切分 BF16（吞吐降至预切分版的 **50–79%**，如 Qwen3.8-27B 在 94 GB H100 上和 Qwen3.6-35B-A3B 专家权重即被迫走在线切分）。

#### (4) 核心算法、在线/离线开销与复杂度
- **离线/加载开销**：模型加载时预切分静态权重为 3 平面 `int8`；每层级在参考机（H100 / MI325X）录制一次参考档案；新 GPU/驱动/编译器上线前跑三级 Check Gates。
- **在线开销**：`bal8` 每 128-wide K-block 需 **8 次 `int8×int8→int32` GEMM**（计算量远高于单次 BF16 GEMM，在 H100 $c \ge 48$ 处触及 `int8` 算力饱和墙，p. 17）；Attention/GDN 在 Cross/XV 走标量有序 FP32 FMA 链（8,192 长 Prompt prefill 跌至默认吞吐的 **14–18%**，p. 18）；XV 软件超越函数与定点归约相比 Cross 仅增加约 **≤2 个百分点**额外开销（p. 16）。

#### (5) 硬件/内核/系统实现
- **代码规模**：基于 SGLang v0.5.21 分支，新增约 **17,900 行** Python、Triton、CUDA、HIP 与 CuTe DSL 代码（p. 13）。
- **跨架构特化核**（Section 5.5, p. 13）：因 Triton 3.7 在 B200 上将 `int8` 点积编译为旧指令，手写 Blackwell 原生整数矩阵核把 Qwen3-8B 线性层延迟砍掉 **34%（batch 64）至 70%（batch 4096）**（但 $M=4096$ 下仍比 BF16 cuBLAS 慢 **6.1×**，p. 18）；在 MI325X 上手写 HIP 版 `bal8`/Attention/GDN 将端到端吞吐提升 **1.66–2.33×** 且全通 1,656 项 AMD 算子检验。
- **编译器防坑实战**（Section 6.5, Table 5, pp. 17–18）：(a) 发现 B200 上 Triton 3.7 对 BF16→FP32 的 $\ge 64$ 行点积无视 `×1.0`、内联汇编屏障和 `int16` bitcast 强行降级为 `tcgen05.mma kind::tf32`，被迫拆成 32 行子块规避；(b) 禁用隐式 FMA 融合；(c) 用可移植 Triton 核复刻 Hopper 版 FlashInfer 融合 RMSNorm 替代 Blackwell 的打包双通道指令（在 B200 $c=64$ 下仅增 0.6–4.2% 开销）。

#### (6) 实验规模、模型、基准与精确量化结果
- **8 款 GPU**：NVIDIA A100, L40S, H100, H200, B200, RTX PRO 6000 + AMD MI300X, MI325X（多卡 4×H200、2×RTX PRO 6000）。
- **4 个完整 BF16 模型**：Qwen3-8B（稠密）、Qwen3.5-4B & Qwen3.8-27B（GDN 混合线性注意力）、Qwen3.6-35B-A3B（GDN + 稀疏 MoE）。
- **跨硬件比特一致性**（Table 3, p. 14）：**13,881 / 13,881** 跨 GPU 响应 100% 逐比特一致（Token ID + 全部 32-bit FP32 logprob），其中 Family `416/416`、Cross `1,128/1,128`、XV `12,337/12,337`；涵盖 MTP/EAGLE-3/DFlash 投机解码、前缀缓存、top-k/top-p、TP=2/4（4×H200 匹配单卡 MI325X `512/512`），以及 1,819 道 MATH-500+GSM8K（最长 4,096 tok）在 MI325X/H200/B200 全匹配 `1,819/1,819`（默认 SGLang 为 **`0/1,819`**，且 Qwen3-8B MATH-500 得分在 H200 与 MI325X 间偏移 **55.0% vs 48.6%**！）。
- **数值保真度**（Table 4, p. 15）：对比 FP32 基准，`bal8` 与 XV 软件数学对任务准确率无显著损失；教师强制 logprob 误差在 Qwen3-8B 上统计不可区分（XV `-0.3%`），Qwen3.5-4B 上 XV 仅增 `+2.8%`（约 $1.5\times 10^{-4}$/tok）。
- **吞吐实测**（Figs. 4–6, pp. 15–17）：
  - 无投机解码（$c=64$）：Family 保持默认吞吐的 **60–80%（H100）**、**64–74%（B200，对比 vLLM-Det 崩至 35%）**；Cross 为 34–42%（H100，27B 24%）、36–48%（B200）、34–39%（A100）；XV 在 B200 为 36%（8B）/ 55%（4B），在 MI325X 为 **39–48%**。
  - 低并发（$c=8$）：Family 保持 **64–81%**（比 SGLang-Det 快最高 **2.60×**），XV 保持 **44–52%（H100）** / **49–54%（MI325X）**，在 $c \le 32$ 甚至比同卡 SGLang-Det 快 **1.33–2.03×**！
  - 开启逐比特一致投机解码（$c=8$）：Family 达无投机默认的 **99–128%**（27B 达 170%），跨厂商 XV 达 **69–112%**（MI300X）/ **74–77%**（H100），但在 $c=64$ 算力受限时投机对 XV 稠密模型无收益（8B `-12%`）。

#### (7) 已知局限与盲区
1. **无训练与反向传播**：明确将 RL learner 反向与端到端训练列为未来工作（p. 19）。
2. **大并发与长 Prefill 性能悬崖**：`bal8` 8 次 INT8 GEMM 使 Blackwell 线性层 $M=4096$ 仍慢 BF16 cuBLAS **6.1×**；Cross/XV 标量有序 FMA prefill 注意力在 8,192 prompt 下跌至默认吞吐的 **14–18%**（p. 18）。
3. **权重显存膨胀 1.5×**：预切分 3 平面占 3 B/param，限制了大模型与投机草稿同卡共存（如 27B XV+MTP 在 94 GB H100 上 OOM，p. 17）。
4. **TP>4 与长 Chunked Prefill 未覆盖**：固定 4-cell K-grid 限制 TP 只能整除 4（扩到 TP=8 必须改数值计划、重录全部参考档案），且长 prompt chunked prefill 未端到端验证（p. 19）。
5. **无 CPU 校验路径**：全部验证均在 NVIDIA/AMD 8 款 GPU 间完成，未给出低成本纯 CPU 监管复算引擎。
6. **对 `bal8` 的近似性**：为速度省略 $t_{\ell\ell}$ 并块内截断，不构成数学意义上的精确 BF16 正确舍入，每层依赖特定的参考档案而非独立数学规范。

#### (8) 与我方方案的硬核逐维对照
- **对方全面碾压我方的维度**：这是本单元对我方冲击**最直接、最猛烈**的工业级全栈系统之一！SamePath 的 **`bal8`（128 宽块 + 2 的幂块指数 + 3 个平衡有符号 `int8` 平面 + 精确整数折叠）+ XV 的 64-bit 有符号定点归约（Eq. 4）**，在核心算术形态上与我方 `Radix-16 3-plane + 块共享指数 + Q32 int64` 极其接近，但对方：(a) **直接支持未修改 BF16 checkpoint**；(b) **完整覆盖 8 款 NVIDIA+AMD 真实 GPU、4 个完整模型（含 GDN 混合架构与 35B MoE）**；(c) 堵死了五层泄漏（含 Blackwell Triton TF32 编译器静默降级、软件超越函数、固定点 top-k/top-p、投机解码与前缀缓存）；(d) 用手写 Blackwell/HIP 核跑出 39–55%（无投机）/ 69–112%（带投机）的真实生产吞吐。
- **我方仅存的窄差异/补充**：(a) 我方为 4-bit 列式位平面（`INT4` 渐进 `Tier 1→2→3` 弹性冷启/VMM 物理页回收），而非固定 3-byte `bal8` 膨胀；(b) 我方显式覆盖 CPU 监管复算与 `Theorem 7-Exact` 精确防溢出充要条件（SamePath XV 的 Eq. (4) 隐含 $k=42-e$ 留 21 bit 裕量但未形式化证明任意超长归约的充要溢出边界）；(c) 我方延伸到了训练/优化器与门级硬件综合（SamePath 仅推理）。
- **本质重叠**：**"用块缩放多平面有符号整数矩阵乘 + 64-bit 定点归约实现跨代际/跨厂商无序确定性"**的核心机制已由 SamePath Cross/XV 在完整生产推理引擎中独立实现并大幅超越我方工程完成度。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定与方向 A 启示
- **判定修订**：强力固化 **P**！而且 SamePath 是戳破"浮点锁序已解决全部确定性"幻觉的最佳铁证——连 Duke 团队为了跨代际（Cross）和跨厂商（XV），也不得不**抛弃原生 BF16 矩阵单元，退回整数矩阵乘（`bal8`）+ 64-bit 定点归约**！
- **方向 A 启示**：
  1. SamePath 在 B200 上手写 INT8 核仍比 BF16 cuBLAS 慢 **6.1×**，且 8K prefill 注意力跌到 **14–18%**，原因正是：**强行在现有 GPU 上用多平面整数去仿真 16-bit BF16 权重（需 8 次 GEMM + 1.5× 显存）**。如果下一代芯片与模型本身就是**原生 4-bit 块缩放整数（S=1/2 平面）+ 硬件原生整数累加器 + 硬件确定性 LUT/分段多项式 SFU**，那么 SamePath XV 的 6.1× 矩阵惩罚和 85% 注意力惩罚都会从根上消失！
  2. SamePath 暴露的**五层泄漏清单（尤其是编译器静默 TF32 降级与隐式 FMA）**，给我方自审敲响警钟：我方若要在论文中宣称跨设备逐比特一致，**绝不可漏掉非线性超越函数与编译器 PTX/SASS 门禁检查**。

---

### 论文 5：`2612.14014` — Yu Mao (Dec 2026), *BitExact LLM: Cross-Hardware Bit-Identical BF16 Inference with Cryptographic Execution Receipts* (**BitExact LLM**)
- **阅读覆盖**：全 9 页（pp. 1–9，100% 完整精读）

#### (1) 核心问题与适用前提
- **核心问题**：将跨硬件（NVIDIA H100/H800/L20 Triton/cuBLAS、x86_64 CPU、Apple Silicon M4 Pro）逐比特可复现 BF16 推理转化为显式、可审计的**加密执行契约**，输出 ~2.5–3.7 KB 零浮点加密回执、SQLite WORM 合规账本，并支持单遍教师强制 prefill 校验与 $O(\log L)$ / $O(1)$ 争议仲裁（pp. 1–2, 4）。
- **适用前提**：单卡推理（1B–8B 稠密 Llama/Qwen2.5/Qwen3，最大长度 4,096）；未修改 BF16 checkpoint；跨设备一致前提是共享经 `constants_sha256` 校验的离线常量文件（含无损权重分解与 FP64 生成的超越函数查找表，pp. 2, 7）。

#### (2) 数学原理、精确公式/定理与证明深度
- **无损 BF16 权重分解（Eq. 1，p. 2）**：
  $$w_k = W_k \cdot 2^g + R_k \cdot 2^{g-d}, \quad |W_k| \le L_3 = 8{,}355{,}711, \quad 0 \le d \le 30, \quad |R_k| < 2^{30},$$
  其中 $W_k$ 拆为 3 个有符号基-256 limbs（$b_{k,0}, b_{k,1} \in [-128,127], |b_{k,2}| \le 127$），罕见离群残差 $R_k$ 在 FP64 有理算术中精确捕获；在全部 7 个开源模型上实现 **100% 逐比特无损重建**（`all_same_bits=True`, `all_same_val=True`）。
- **精确整数点积与溢出界（Eq. 2，pp. 2–3）**：激活按行 2 的幂缩放到 $|q_k| \le 2^{22}$（3 个有符号基-256 limbs，$a_{k,0}, a_{k,1} \in [-128,127], |a_{k,2}| \le 64$），完整 9 对乘积按对角线分组：
  $$T = \sum_{k=1}^K q_k W_k = \sum_{s=0}^4 c_s 2^{8s}, \quad c_s = \sum_{k=1}^K \sum_{i+j=s} a_{k,i} b_{k,j}.$$
  - **紧溢出界**：对角线 $s=2$ 处 $|c_s| \le (128\cdot 127 + 128\cdot 128 + 64\cdot 128)K = 40{,}832 K$，在融合 Triton 核中 $K \le 52{,}593$ 严格不溢有符号 `int32`；在 `torch._int_mm`/cuBLAS 单对 GEMM 路径 $|p_{i,j}| \le 16{,}384 K$，在 $K \le 131{,}071$ 严格不溢 `int32`，随后 `int64` 合并；在 CPU 路径用 FP64 累加单 limb×$W_k$，因 $128 K L_3 \le 2^{53}$ 对 $K \le 8.4 \times 10^6$ 成立，故与 BLAS 求和顺序和 FMA 完全无关！
  - 稀疏残差 $B = \sum_k q_k R_k$ 与 $T$ 在双字 `int64` 中合并并统一 half-up 舍入一次。
- **核心理论贡献 — 形式化 Amdahl 吞吐天花板与计数下界 Lemma A13**（Section 4.2, Fig. 2b, pp. 6–7）：
  - 在假设 M1（GEMM+epilogue 耗时随每元素 `int8×int8` 乘积遍数 $P/9$ 线性缩放，非 GEMM 耗时不变）下，设实测 $P=9$ 时相对 batch-invariant vLLM 的吞吐比为 $r_0$，GEMM 占比为 $f$，则达到 1.0× 批不变 BF16 吞吐要求：
    $$P \le P^*(f) = \frac{9\big(r_0 - (1-f)\big)}{f}.$$
    代入 H800 实测数据（Llama-3.2-1B：$r_0=0.410, f \in [0.729, 0.810]$；Llama-3.1-8B：$r_0=0.353, f \in [0.813, 0.835]$）得需要 $P^* \in [1.72, 2.45]$（1B）与 $[1.85, 2.03]$（8B）。
  - **Lemma A13（计数下界）** 证明：任何固定、数据无关的逐元素 `int8` 编码 $u_i(q_k)v_i(W_k)$ 若要无损表达 $|q| \le 2^{22}$，至少需要 **$P \ge 3$**！由于 $3 > P^*(f)$，从而在理论上证明**仅靠减少 limb 数量无法让 22-bit 精确整数仿真追平批不变 BF16 吞吐**！
- **证明深度**：溢出界与 Amdahl/计数下界清晰严谨；5 项中间界（如 $K \le 52{,}593$、残差数 $r < 2048$ 等）坦承依赖已验证模型几何而非全部加装运行时断言（Section 5, p. 7）。

#### (3) 数值格式、编码、尺度与比特开销
- **权重存储**：每 BF16 权重约 **3 bytes**（3 个 `int8` limb）+ 稀疏残差 + FP64 哈希 LUT（Llama-3.2-1B 常量文件约 **4.8 GB**，为原始 BF16 的 ~1.9×，p. 7）；采用零 pickle 的 Safetensors（`bitexact.constants.v1`）。
- **架构自适应定点尺度**（Section 4.1, p. 5）：针对不同模型离群特征手调定点小数位——Llama 用 $(f_k=17, f_v=19)$；Qwen2.5 因 `k_proj.bias` 高达 414.0 改用 `int64` bias + `qk_shift=4`, $(f_k=13, f_v=16)$；Qwen3 因每头 `k_norm.weight` 高达 68.0（post-norm $k$ 达 347.9）与 MLP 激活达 200 改用 $(f_k=12, f_v=13, \text{qk\_shift}=4, \text{silu\_shift}=4)$。
- **密码学回执开销**：`bitexact.receipt.v1` 规范零浮点 JSON 仅 **2,486–3,675 B**（Table 1, p. 5），含 RFC 6962 域分离 SHA-256 Merkle 根（覆盖逐 token `int64` logit 摘要）、可选 Ed25519 签名、有理数温度 $t_n/t_d$（分母 $\le 100$）、`constraint_sha256`。

#### (4) 核心算法、在线/离线开销与复杂度
- **离线开销**：一次性转换 BF16 权重到 `bitexact.constants.v1` 并生成 FP64 RoPE/$2^{-f}$/$\ln$ 查找表及其 SHA-256。
- **在线开销**：所有 Transformer 阶段全整数化（`int64` RMSNorm 配精确整数开方与长除法、因果整数注意力、查表 SwiGLU/SiLU、整数 top-k/有理 top-p + PCG64 Gumbel-max 采样、零 torch 增量 JSON/工具调用语法约束，pp. 3–4）。
- **验证与仲裁复杂度**：单遍教师强制 prefill 全量校验（不需自回归解码）；分歧时基于 `bitexact.trace.v1` 层级状态哈希，交互二分定位首错层仅需 $\lceil \log_2(L+2) \rceil$ 轮，给定该层 `int64` witness 输入后单层仲裁为 $O(1)$（pp. 4–5）。

#### (5) 硬件/内核/系统实现
- **后端**：H100 3-limb split-K Triton 核、H100 `torch._int_mm`（cuBLAS）、x86_64/Apple Silicon CPU（FP64 精确 limb 累加）、历史离线 vLLM 0.32.0 插件（`bitexact.vllm_plugin`）；顶层校验包零 PyTorch 依赖（仅 `cryptography` 库）即可验签/验 Merkle 根/验 SQLite WORM 链（导出 EU AI Act Art. 12 / SR-26-2 / HIPAA 合规包，p. 4）。
- **真实吞吐/延迟**（Section 4.1–4.2, Table 1, pp. 5–6）：
  - **独立 eager `bitexact serve`（H100）**：Llama-3.2-1B `6.30–7.14 tok/s`，Llama-3.1-8B `3.46–4.06 tok/s`，Qwen2.5-7B `3.87–4.43 tok/s`，Qwen3-8B `2.57–2.85 tok/s`（极慢，明确面向合规端点而非高并发聊天）。
  - **单遍 prefill 校验延迟（Table 1）**：H100 cuBLAS `284–695 ms`（16–64 tok，剔除首跑 autotune 4,103 ms）；x86_64 CPU `6.8–30.6 s`（16–32 tok）。
  - **历史 vLLM 0.32.0 离线插件（H800, batch 128, 128+128 tok, T=0）**：
    - `int8` 量化路径（Llama-3.2-1B）：`548 / 14,640 / 33,463 tok/s`（batch 1/32/128，达 batch-invariant vLLM 的 **97%**，14 次 chunked-prefill/prefix-cache/preemption 均 `0` 失配）。
    - `exact` 路径（预加护栏版 commit `4d0b080`）：1B 达 `14,183.2 tok/s`（BI-vLLM `34,560.1` 的 **`0.410×`**）；8B 达 `3,773.2 tok/s`（BI-vLLM `10,677.4` 的 **`0.353×`**）。

#### (6) 实验规模、模型、基准与精确量化结果
- **7 个公开未修改 BF16 模型**（Tables 1–2, Fig. 2a, pp. 5–7）：Llama-3.2-1B、Llama-3.1-8B、Qwen2.5-1.5B/7B-Instruct、Qwen3-1.7B/4B-Inst-2507/8B。
- **跨硬件校验**：7 个模型全部在 H100 Triton 生成 → H100 cuBLAS（3/3 prompt）与 x86_64 CPU 均 **100% VERIFIED**，篡改签名或任一 token 均准确报 `INVALID_SIGNATURE`/`TOKEN_MISMATCH`；历史多设备验证覆盖 H800、H100、L20（`sm_89`）、Xeon 8457C 与 Apple M4 Pro（Llama-3.2-1B 3,696 位置、Llama-3.1-8B 595 位置全部 0 比特差，p. 6）。
- **数值保真度碾压原生 BF16**（Table 2, p. 7）：对照 eager FP32（关 TF32），BitExact 平均 logit 误差 $|\Delta|$ 比标准 BF16 小 **137× 至 5,015×**（如 Qwen2.5-7B：$8.52\times 10^{-5}$ vs $4.27\times 10^{-1}$；Llama-3.1-8B：$3.70\times 10^{-5}$ vs $2.06\times 10^{-2}$），全部 7 模型测试位置 **100.0% Top-1 一致**（标准 BF16 仅 91.9%–100.0%）。

#### (7) 已知局限与盲区
1. **单卡中小模型局限**：不支持多卡 TP、不支持 MoE/70B、不支持 V100（`sm_70`）与 Apple MPS，最大序列 4,096（p. 7）。
2. **吞吐与审计割裂**：独立服务吞吐仅 2.6–7.1 tok/s；较快的离线 vLLM 插件不含 `top_k`/`top_p`、HTTP 服务与加密回执/账本（pp. 6, 8）。
3. **跨模型架构脆弱性**：Qwen2.5 大偏置与 Qwen3 大 `k_norm` 迫使作者逐架构手工定制 $(f_k, f_v, \text{qk\_shift}, \text{silu\_shift})$，且 5 项溢出条件未加运行时检查。
4. **存储与内存带宽成本高**：每 BF16 权重占 ~3 B + 残差，9 遍 `int8×int8` GEMM 撞上 Lemma A13 算术天花板。

#### (8) 与我方方案的硬核逐维对照
- **对方领先我方的维度**：(a) **全算子真正的零浮点/跨硬件闭环**（`int64` 精确整数开方 RMSNorm、哈希 FP64 LUT 的 RoPE/exp/ln、整数有理 top-p/温度 + PCG64 Gumbel-max），而我方 `q32_deterministic.py` 仍在调用 `math.exp`/`math.sqrt`，`q32_runtime.py` 仅实现线性层；(b) **100% 逐比特无损保留原始 BF16 权重**（对比我方修改权重为 12-bit Radix-16+FWHT+E5M3）；(c) **生产级合规审计基础设施**（2.5 KB RFC 6962 Merkle 回执 + Ed25519 + SQLite WORM 账本 + $O(\log L)/O(1)$ 二分争议仲裁）；(d) **证明了关键理论下界 Lemma A13**（定量说明为何无损 BF16 整数仿真无法在 INT8 Tensor Core 上达到 1× 吞吐）。
- **我方领先/窄增量**：(a) **多卡 TP 规模与模型尺度**——我方在 4×H20 真机实测了 80 层 70B 跨 `TP=1/2/4` 与 CPU 逐比特一致（BitExact 仅单卡 1B–8B，无 TP）；(b) **列式 4-bit 渐进位平面 + VMM 弹性回收与冷启动加速**（BitExact 权重反向膨胀 ~1.9×，不支持逐平面丢弃与按需精度）；(c) **`Theorem 7-Exact` 精确充要溢出条件**及 `cuda_bitplane_q32.cu` 对运行累加和的全量实时 `__clzll` + `checked_add_i64` 断言（BitExact 尚有 5 项未做运行时断言）。
- **本质重叠**：**"多片有符号整数分解 + 精确整数内积/对角线归并 + 溢出界分析 + 纯 CPU 复算监管审计"**在思想与工程目标上高度重叠（注意 BitExact 的 $c_s = \sum_{i+j=s} a_{k,i}b_{k,j}$ 对角线重数上界与我方 `Theorem U4-Exact` 属于同一类组合算术计数）。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定与方向 A 启示
- **判定修订**：维持 **P**，并在 0.1 对比注记中重点标注 BitExact 已覆盖"跨硬件 GPU/CPU 整数确定性 + 合规审计"，且我方文章 17 中"金融监管纯 CPU 复算"叙事必须正面引用并对标 BitExact（`2612.14014`）。
- **方向 A 启示**：**BitExact 的 Lemma A13 简直是为我方方向 A（原生 INT4 芯片）送来的神助攻！** BitExact 自己用数学证明了：只要坚持把 16-bit BF16 拆成多 limb 在传统 INT8 单元上无损仿真，就必然撞上 $P \ge 3 > P^*(f) \approx 2$ 的 Amdahl 死墙（实测仅 0.35–0.41× 吞吐）。打破这堵墙的唯一出路，不是继续在 BF16 上抠 limb 数量，而是**(1) 算法侧转向原生 4-bit 块缩放整数表示（$S=1$ 或 $S=2$，只需 $P=1$ 或 $2$）+(2) 硬件侧构建原生 INT4×INT4→精确整数累加阵列**！此外，BitExact 的加密回执 + $O(\log L)$ 二分仲裁架构非常值得直接吸纳进我方确定性运行时规范。

---

### 论文 6：`2612.12468` — Zhang et al. (Lemurian Labs & OSU, Dec 2026), *Certunda: Certified Rounding for Bit-Identical LLM Inference Across Independent Implementations* (**Certunda**)
- **阅读覆盖**：全 20 页（pp. 1–20，含全部附录 A–D 证明与表格，100% 完整精读）

#### (1) 核心问题与适用前提
- **核心问题**：所有锁序方案（BIO、TBIK、Detent、SamePath Family）都将一致性绑定于"所有参与方运行同一套核与同一归约序"，导致推理引擎、训练框架、审计方和不同厂商芯片无法独立演进。Certunda 提出彻底范式反转：**不规定"怎么算"，只规定"结果是什么"——正确舍入推理（Correctly Rounded Inference）**，即每个算子边界存储的值必须等于精确数学结果一次舍入到目标格式（$\text{RN}_{\mathcal{F}}(f(x))$）。核心创新是用**低成本硬件误差界认证（Certified Rounding）**证明绝大多数快速 Tensor Core FP32 结果已落入唯一 BF16 舍入区间，仅对极少数靠近舍入中点的输出回退至 FP64 或精确整数累加（pp. 1–3, Fig. 1）。
- **适用前提**：所有参与方共享同一**模型计算图与舍入点规范**（如 Llama-3.1-8B 的 906 个/token 舍入点，Table 10, p. 20）、相同 token ID 与 mask、无批相关数学；每款新 GPU/矩阵指令/编译器需经 ~2 分钟 Hawkeye 式探测验证其硬件块模型（Appendix B, p. 20）。仅覆盖前向推理与 RL rollout/trainer 前向对齐（不含反向传播、量化模型或 MoE 路由，p. 16）。

#### (2) 数学原理、精确公式/定理与证明深度
本论文是 7 篇中**数值分析定理最严密、证明最完整**的一篇（全部证明完整给出于 Appendix A, pp. 18–19）：
- **顶层规范与归纳定理（Def. 3.1–3.2, Prop. 3.3, pp. 4–5）**：由拓扑序归纳，凡满足同一正确舍入规范的两个完全独立实现，在所有舍入点逐比特一致。
- **单算子精确舍入与可终止性定理**：
  - **Lemma 3.4（pp. 6, 19）**：对 FP32 $t>0$ 与中点 $m>0$，$1/\sqrt{t} > m \iff m^2 t < 1$（永不平局，75-bit 整数或一次 FP64 FMA 即可精确判定 `rsqrt` 正确舍入）。
  - **Lemma 3.5（pp. 6, 19）**：对 BF16 logits $\ell_1,\dots,\ell_V$（$V\ge 2$），由 **Lindemann–Weierstrass 超越数定理**证明 $\ell_t - \ln \sum_j e^{\ell_j}$ 必为无理数，永不落在任何有理 FP32 舍入中点上，因此递增精度求值必然终止！
- **区间认证与 Sum2 补偿块包络**：
  - **Prop. 4.1（p. 6）**：若区间 $[\ell, h] \ni s$ 且 $\text{RN}_{\mathcal{F}}(\ell) = \text{RN}_{\mathcal{F}}(h)$，则必等于 $\text{RN}_{\mathcal{F}}(s)$（用外扩舍入 `RD(r-β)` 与 `RU(r+β)` 构造）。
  - **为何原生链式累加的最坏界彻底失效**（Lemma 4.2, Section 4.2, Table 4）：直接对现有 Tensor Core 链式累加套有效最坏界，在 Llama-3.1-8B 真实激活上导致 **92–100%（H100）** 与 **40–96%（MI300X）** 的输出无法认证（尽管实际舍入错误仅 0.09–0.44% / 0.01–0.04%！）。
  - **Theorem 4.3（Eq. 2, pp. 7, 19）**：将 $K$ 个精确 BF16 乘积拆成 $m = K/k_c$ 块（$k_c=16$，每块单条 Tensor Core 指令从 **零累加器** 启动得 $P_j$），再用 Ogita–Rump–Oishi `TwoSum`/`Sum2` 补偿合并 $(hi, lo)$，组合误差降为二阶小量：
    $$|r - s| \le \sum_{j=1}^m \beta_j + \beta_{\text{comb}}, \quad \beta_{\text{comb}} = \frac{u_{32}(|r| + \gamma^2 \Sigma_P)}{1-u_{32}} + \gamma^2 \Sigma_P, \quad \gamma = \gamma_{m-1}(u_{32}).$$
- **硬件矩阵单元块误差模型（Assumption 4.4, Lemma 4.5, Corollary 4.6, Table 3, pp. 7–8, 18–19）**：
  - 针对 **H100**（`wgmma m64n64k16` / `mma.sync m16n8k16`）：$b=16$ 个乘积与累加器共同对齐、保留 26 bit（保守取 $w=25$）向零截断，得单块界 $16 \cdot 2^{E(P_j^{\max})-w} + 2^{E(P_j)-24} + 2^{-126}$（Eq. 4）。
  - 针对 **MI300X**（`v_mfma_f32_16x16x16` / `32x32x8`，遵循 MMA-Sim 算法 10）：$b=8$ 个乘积仅彼此对齐（不含累加器）、保留 25 bit（保守取 $w=24$）、和舍入到 32 bit 后最近偶数舍入到 FP32，得 Eq. (5)（对齐误差不随运行和增长！）。
- **分布式切分界（Prop. 4.7, p. 8）**：TP/Split-K 各分片在 FP64 合并，**绝不中途舍入回 BF16**：$|R - s| \le \sum_g \beta_g + \gamma_{G-1}(u_{64})\sum_g |r_g|$。
- **认证注意力（Section 5, Def. 5.1, Lemmas 5.2–5.3, Prop. 5.4, pp. 9–10, 19）**：
  - 指出 FlashAttention 的运行最大值 $m$ 依赖分块，导致 BF16 概率舍入点随 tile 漂移（Table 1, p. 4）。
  - 改用**整数 2 的幂运行最大值 $M \in \mathbb{Z}$**，利用 **Lemma 5.2 尺度不变性** $\text{RN}_{\text{bf16}}(2^{-M}x) = 2^{-M}\text{RN}^*_{\text{bf16}}(x)$，使概率舍入与分块完全无关！
  - **Lemma 5.3**：由唯一分解定理证明对任意二进有理数 $t$，$2^t$ 永不是 BF16 舍入中点，故可疑概率的递增精度解析必然终止。
  - **Prop. 5.4**：注意力输出 $N/D$ 落在四角落商的极值区间内，未通过则回退 FP64，仍未定则用精确整数长累加器判定有理数商的正确舍入。

#### (3) 数值格式、编码、尺度与比特开销
- **数据格式**：原生未修改 BF16 权重、激活与 KV Cache；Tier 2 用 FP64；Tier 3 用 Kulisch 风格整数长累加器（BF16 乘积指数 $E \in [-266, 240]$，**18 个 64-bit 字**、每字 32-bit 有效载荷，支持至多 $2^{20}$ 个 BF16 乘积精确求和，p. 8）。
- **额外显存/表开销**：FP32-first 模式权重零膨胀（仅预计算块最大值 $B_j$、SiLU $2^{16}$ 全值表与 RoPE 表）；若启用 **FP64-first**（大 $M$ 下更快），需额外存一份 FP64 权重（4× BF16；若按调用现转则增高达 +36% 延迟，Table 7, p. 13）。解码侧注意力回退需旁路写出概率（4,096 keys 下仅增 1.6% 显存流量，p. 10）。

#### (4) 核心算法、在线/离线开销与复杂度
- **FP32-first 成本模型（Section 4.6, pp. 8–9）**：每 chunk $k_c=16$ 需约 $c_{\text{op}} = 16$（H100）/ $18$（MI300X）条向量指令做 TwoSum 与误差界记账，在不重叠时达 Tensor Core 时间的 **13–14×**（解释了约 70% 的 prefill 耗时！）；回退重算每标定输出需 $2K$ 次 FP64 运算并可能重读权重行（当 $M f \approx 1$ 时几乎所有权重行读两遍）。
- **FP64-first 成本模型**：直接跑厂商 FP64 矩阵乘 + 链式界（$b=1, w=50$，因多出 29 bit 尾数，仅约 **百万分之五** 落入精确层），算力受限时开销约为 $F_{\text{TC}}/F_{\text{64}}^{\text{TC}}$（H100 约 12×，MI300X 约 7×），在 $M \ge 64$ 时于 24/25 情形下击败 FP32-first（p. 13）。
- **重要特性**：FP32-first 与 FP64-first 产生**完全相同比特**，可按矩阵乘尺寸 $M$ 自由混用无需协调！

#### (5) 硬件/内核/系统实现
- **实现状态（作者极度诚实）**：线性层实现了**单核寄存器融合 Triton 原型**（`wgmma m64n64k16` / `v_mfma_f32_16x16x16`，编译后逐核验证机器指令并禁用 FMA 收缩与 FTZ，未融合 QKV/gate-up，pp. 10, 14）；**但 Attention、RMSNorm、SiLU 及整机模型均仅为未融合的参考速度实现**（如 20 条 512-tok RL rollout 在 MI300X 上跑了 **3.6–3.7 小时/卡**，H100 重算耗时 **81 分钟**，p. 14；单步解码线性层参考版 5 s vs 融合原型 20 ms，p. 16）。
- **实测线性层核延迟（Section 7.6, Fig. 4, Table 7, pp. 13–14）**：
  - **小批解码（$M \le 8$）**：认证本身仅占匹配 Triton 核的 **1.6×（H100）/ 2.2×（MI300X）**，占厂商 BF16 GEMM 的 **2.1× / 3.9×**。
  - **中大批解码（$M=64, 256$）与 Prefill（$M \ge 512$）**：FP32-first 在 prefill 达匹配核的 5.5× / 6.3×；换用较优实例（$M \ge 64$ 用 FP64-first）后，批解码占厂商 BF16 的 **5.3–7.0×**，prefill 占 **6.3–13.7×**。
  - **对照精确长累加器**：精确 Kulisch 核在小批解码慢厂商 BF16 **15–24×**、prefill 慢 **446–1,940×**；Certunda 较优实例比精确累加快 **6–7×（解码）** 与 **40–144×（$M \ge 64$）**，比 Hugging Face `det-train` 快 **33–239×**。
  - **端到端投影（仅替换线性层，注意力与逐元素算子按 vLLM 速度计，p. 14）**：RL 整步（含普通速度反向）**2.9–3.3×**、RL rollout **3.3–4.0×**、单流聊天 **3.0×（H100）/ 4.2×（MI300X）**。

#### (6) 实验规模、模型、基准与精确量化结果
- **模型与硬件**：Llama-3.1-8B-Instruct（logprob 另测 Llama-3.1-70B），1–2× H100 与 1–2× MI300X；300 条真实 prompt（GSM8K/OpenAssistant/MATH-500各 100 条），50 条长达 4,096 tok 推理轨迹。
- **线性层认证率（$3.08 \times 10^9$ 真实输出/GPU，Table 4, p. 11）**：FP32-first（$k_c=16$）仅留 **2.0–4.6%（H100）** 与 **3.5–7.8%（MI300X）** 未认证；经 FP64 层后仅剩 **390 / 3.08B**（约八百万分之一）进入精确整数层！而 $k_c=64$ 飙升至 12–75%。
- **注意力认证率（$2.6 \times 10^7$ 真实输出分量，Table 5, p. 12）**：补偿打分仅留 **0.41%（H100）/ 0.72%（MI300X）** 概率未认证（未补偿为 79% / 13%）；输出分量留 **2.7% / 4.8%**（导致 **76% / 87%** 的 query 行至少有一维需 FP64 回退，算力占比 1.3% / 2.2% + 0.3% 分母），FP64 后仅 28 个分量（百万分之一）留给精确层。
- **硬件界零违约验证（Section 7.4, p. 12）**：$3.0\times 10^9$ 随机/对抗 chunk（另加 $1.8\times 10^9$ MI300X 乘积对齐测试）+ $3.08\times 10^9$ 真实输出/卡，**0 次违约**（真实输出最大误差仅达上界的 14% / 9.1%）。
- **独立实现与跨厂商零漂移（Table 6 & Section 7.7, pp. 12–14）**：
  - $2.5 \times 10^{10}$ 次线性层比对（跨 H100/MI300X、batch 1/16/128、split 1–8、$k_c=16/64$、实卡 TP=2、**无共享算术代码的 FP32-first vs FP64-first**、精确 CPU）**0 差异**（生产 BF16 跨厂商差 0.21%、split 和差 46.5%）。
  - **揭露纯 FP64 的虚假安全（Section 7.5, p. 13）**：真实数据上未认证 FP64 `log_softmax` 舍入到 FP32 在 8B 上错 **1.0–1.1%**、70B 上错 **2.6%**，且 H100 与 MI300X 在 0.5% 位置上直接分歧！
  - **整机与跨厂商 RL**：20 条 prompt × 128 tok × 906 舍入点 = `2,319,360` 哈希在 H100/MI300X（含 TP=2）全等；MI300X 生成 20 条 GSM8K rollout → H100 全序列重算：**3,584/3,584 logprob 全部逐比特一致**（4,040,760 哈希全等，而同卡 vLLM vs HF 在 93–96% token 上分歧！）。

#### (7) 已知局限与盲区
1. **生产级吞吐距离遥远**：端到端投影 2.9–4.2× 减速（尚未计入认证注意力的真实核开销，且 76–87% query 行触发注意力 FP64 回退）；整机与注意力仅有慢数百倍的参考实现。
2. **高度脆弱于未来 AI 芯片的 FP64 阉割趋势**：作者自己在 §9（p. 15）精准预警——NVIDIA HGX 8×B300 的 FP64 算力从 B200 的 296 TFLOPS 暴砍至 **10 TFLOPS**！届时 FP64-first 路线彻底失效，FP32-first 在大 batch 撞上 13–14× 向量记账墙。
3. **依赖逆向探测封闭硬件模型**：每换一代 GPU/指令/编译器就必须重新逆向测试矩阵单元的隐藏对齐/截断窗口并重校硬件模型。
4. **仅限推理前向**：无训练反向传播、无量化模型、无 MoE，且所有参与方必须精确对齐全部 906 个/token 舍入点。

#### (8) 与我方方案的硬核逐维对照
- **对方领先我方的维度**：(a) **理论范式极其优雅且彻底无锁序**——把 IEEE-754 正确舍入提升到整机大模型层，连"共享核代码"都不需要（FP32-first 与 FP64-first 零共享算术代码照样逐比特一致）；(b) **直接作用于未修改 BF16 checkpoint**，无需重定量或改模型数学；(c) 实证发现了纯 FP64 `log_softmax` 仍会跨厂商分歧的深刻事实，并给出了 Lindemann–Weierstrass 理论保障与完整 H100/MI300X 硬件模型验证。
- **我方领先/窄增量**：(a) Certunda 之所以要付出 **3–14× 线性层开销** 与复杂的两级/三级回退、硬件逆向模型，全都是因为 **BF16 在截断式浮点 Tensor Core 上天生非结合**；我方原生低比特整数（INT4/Radix-16 + `int64`）天然无对齐截断、无舍入边界回退、**不依赖逆向任何芯片的隐藏截断窗口**；(b) 我方覆盖了 70B 4×H20 实时服务与 VMM/冷启动系统闭环（Certunda 8B 整机仅参考速度，跑 20 条需 3.7 小时）。
- **本质重叠**：目标完全一致（**跨硬件/跨厂商/跨批/跨 TP、不绑死归约顺序的绝对逐比特一致**），且 Certunda 的 Tier 3 精确回退与我方同属整数精确累加范式。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定与方向 A 启示
- **判定修订**：维持 **P**，同时必须更新 0.1 的注记——Certunda 再次证伪了"浮点方案已在近原生速度解决跨硬件确定性"的轻率说法：为做到真正的跨厂商无锁序正确舍入，即便用上最精巧的 Sum2 + 硬件误差认证，BF16 也要付出 **3–4× 端到端 / 6–14× prefill** 代价且面临 B300 阉割 FP64 的死胡同！
- **方向 A 启示（极其宝贵！）**：
  1. Certunda §9（p. 15）亲口呼吁硬件架构演进：*"Hardware support would help most: a matrix instruction that reported, alongside its result, whether any bits were truncated would let most chunks be proven exact."* ——这与我方方向 A（下一代原生整数芯片）形成了完美的学术呼应！更进一步，**原生整数累加 ISA 直接从根上消除了"截断与回退"，比"浮点矩阵核 + 截断标志 + FP64/Kulisch 回退"在硬件面积、延迟确定性与控制复杂度上都更本质、更无耦合**。
  2. Certunda 的 **Lemma 5.2（整数 2 的幂运行最大值 $M \in \mathbb{Z}$ 使注意力概率舍入分块不变）** 与我方 `E8M0` 移位在线 Softmax（主张 5.3）思路高度互补，可用于完善我方确定性 Attention 规范，消除 `q32_deterministic.py` 中浮点 `math.exp` 的跨平台隐患。

---

### 论文 7：`2611.21584` — Rhyner et al. (UofT / Vector / NVIDIA, Nov 2026), *CertiSum: Bitwise-Identical MXFP4 Training Across Platforms and Parallelism Layouts* (**CertiSum**)
- **阅读覆盖**：全 20 页（pp. 1–20，含全部附录 A–F 证明与表格，100% 完整精读）

#### (1) 核心问题与适用前提
- **核心问题**：首次针对 **MXFP4（OCP 4-bit 微缩放格式）大模型训练（含前向、反向与 AdamW 优化器更新）及推理**，同时实现**运行间（run-to-run）、全并行布局（Batch/DP/TP/CP 弹性切换）与跨 GPU 厂商（AMD MI350X ↔ NVIDIA GB200）**的逐比特一致，且在大尺寸输入上**比普通 BF16 训练还快（最高 1.24×，比确定性 BF16 快最高 1.70×）**（pp. 1–3, 9–10）。作者同时指出 MXFP4 对并行布局的敏感度高达 BF16 的 **18×**（TP=2 vs TP=4 下 37.73% vs 2.08% token 预测翻转，Fig. 1, p. 1）。
- **适用前提**：(a) 目标 GPU 原生支持 MXFP4 矩阵指令（MI350X / Blackwell GB200）且原生累加器满足"在最大对齐指数下保留 $\ge 24$ 有效位"的平台核契约（Appendix B.1, p. 16）；(b) 所有被量化维度（TP 的 $K$、DP/微批的 token 维、CP 的序列维）的切分边界必须为 **32 的倍数**（防止单个 32 元素 MX 块跨设备分裂，Appendix B.4, pp. 17–18）；(c) 归约外算子（如 RoPE/SiLU/交叉熵/exp2 量化码）在跨厂商间共享一致数值定义（Appendix C.1, p. 18）。

#### (2) 数学原理、精确公式/定理与证明深度
本论文是 7 篇中**与我方 4-bit 块缩放 + 整数精确累加范式最接近、且在训练端做到跨厂商真机闭环的最强近邻**，附录 B 给出严密完整证明（pp. 16–18）：
- **核心洞察（Fig. 2, p. 2 & Section 3.1, p. 5）**：MXFP4 元素为 E2M1（$\{0, \pm 0.5, \pm 1, \pm 1.5, \pm 2, \pm 3, \pm 4, \pm 6\}$，即 $h_k/2, |h_k| \le 12$），每 32 元素共享一个 2 的幂 E8M0 尺度。取每行非零块最小尺度的一半 $\lambda_x, \lambda_y$ 作为公共 2 的幂单位，则所有元素 $x_k = \lambda_x a_k, y_k = \lambda_y b_k$ 化为精确整数 $a_k, b_k$，乘积和 $s = \lambda \sum_k a_k b_k$（$\lambda = \lambda_x \lambda_y$）。在 FineWeb-Edu 训练中，**99.2% 的 GEMM 输出在任意求和顺序下只需 $\le 24$ 有效位**——这意味着原生 FP32 累加的 MXFP4 Tensor Core 在绝大多数输出上**天然精确无舍入**！
- **Proposition 1（原生精确充分条件，Eq. 5, pp. 5, 16）**：若
  $$T \equiv \sum_k |a_k b_k| \le \bar{T} < 2^{24}, \qquad 2^{-126} \le \lambda \le 2^{103},$$
  则任意归约树上的所有中间部分和均在 FP32 中精确可表示且为正规有限数，故**无论厂商如何排列/分组/融合，原生 MXFP4 GEMM 产出完全相同的精确和**（仅作一次规定终末舍入）。（附录 B.1 明确指出：仅约束最终和是不健全的，因为抵消前中间部分和可能已舍入——与我方 `Theorem 7-Exact` 反例逻辑相通，但 CertiSum 用的是 $\ell_1$ 充分界。）
- **三级认证层级（Eq. 2, 6, 7, pp. 5–6, 16–17）**：$T = B_{\text{tight}} \le B_{\text{block}} \le B_{\text{row}}$：
  1. **行界 $B_{\text{row}}$（每输出 $O(1)$）**：量化时顺便采集 $L_v = \sum |v_k|, M_v = \max |v_k|, Q_v = \sum v_k^2$，得 $B_{\text{row}} = \min\{L_a M_b, M_a L_b, \sqrt{Q_a Q_b}\}$。
  2. **块界 $B_{\text{block}}$（$K/32$ 缩减）**：在每个 32 元素块上分别计算上述三项再求和取最小（归约长度缩 32× 的轻量矩阵乘）。
  3. **紧界 $B_{\text{tight}}$**：用原生 MXFP4 GEMM 算无符号绝对值点积 $\sum |x_k y_k|$，利用单调舍入性质证明只需一次 BF16 舍入容差 $(1+2^{-7})v < 2^{24}\lambda$ 即可严格认证 $T < 2^{24}$（Appendix B.2, p. 17）。
- **精确修复、精确合并与 Proposition 2（分区不变性，Eq. 3, 8, 9, pp. 6, 17）**：
  - 未认证输出或直接走精确路径（如 Attention 与几乎全部权重梯度 `dW`）采用三层精确实现：(i) 短块原生精确认证 + 无舍入合并（容量检查 $\sum_r |Z_r| < 2^{31}$ 用 `int32` 或 $< 2^{53}$ 用 FP64，Eq. 8）；(ii) 受保护 FP64 累加；(iii) **超累加器整数回退**（Eq. 9）：因块内整数和 $|d_t| \le 4608$，E8M0 指数差 $0 \le \Delta_t \le 508$，故 $\sum_t |d_t| 2^{\Delta_t} \le 4608 \cdot (K/32) \cdot 2^{508} < 2^{541}$（$K/32 < 2^{20}$），用 **18 个基-$2^{32}$ limb**（`int64` 进位传播）保证绝对精确。
- **全局位置绑定注意力与训练步推论（Eq. 4, Appendix A & B.4, pp. 6–7, 16–18）**：未归一化注意力权重按全局 32-key 块量化，并以固定行参考（首全局块与含当前 query 块二者的较大尺度指数，不受 key 分区影响）做剪枝与缩放；各分区精确归并 $(n_{i,r}, \ell_{i,r})$，终末用精确符号判别 $n_{i,d} - m\ell_i$ 正确舍入商 $n_i/\ell_i$（Eq. 4）。**Corollary（Accepted training steps）**：经全图归纳，所有被接受的训练步跨布局与跨厂商保持参数与优化器状态逐比特一致。

#### (3) 数值格式、编码、尺度与比特开销
- **数据格式**：OCP MXFP4（平均 **4.25 bit/元素**：32 个 4-bit E2M1 + 1 个 8-bit E8M0 尺度）；累加输出为 FP32 或 BF16；整数超累加器回退为 18 × `int64` limb（但仅占总 FLOPs 的 $\le 0.0451\%$，Table 6, p. 20）。
- **辅助统计开销**：量化同步产生每行/每块统计量 $L, M, Q$（可缓存权重统计跨优化器步复用，p. 7）。

#### (4) 核心算法、在线/离线开销与复杂度
- **无离线转换开销**（在线动态量化训练）。
- **智能双路路由（Figure 3 & Section 4, pp. 5, 7）**：并非所有 GEMM 都先跑原生再认证！根据张量形状与历史认证率，直接将**认证率低的算子（Attention 与几乎全部权重梯度 `dW` GEMM，占整步名义 GEMM FLOPs 的 45.76–67.84%，Table 6, p. 20）**直接送入精确路径，避免白跑一次原生 GEMM；仅将高认证率的前向与输入梯度线性层送入"原生 + 在线认证 + GPU 内流式无 CPU 同步修复"路径。
- **在线路由与修复占比（Appendix F, Table 6, p. 20）**：
  - 线性层前向输出中，原生路径处理 **88.60–98.81%**，触发修复仅 **0.0186–0.9710%**（占整步名义 FLOPs 仅 **0.0069–0.2318%**）；
  - 整步名义 GEMM FLOPs 分配：原生路线 **32.16–54.23%**，直接精确核 **45.76–67.84%**，整数超累加器 **0.0000–0.0451%**。

#### (5) 硬件/内核/系统实现
- **双厂商真机实现**：AMD Instinct MI350X（288 GB HBM3E，1–4 卡，原生 MXFP4 用 AITER）+ NVIDIA GB200（186 GB HBM3E，1–4 卡）；替换框架 GEMM、Attention、梯度集合通信、autograd 与步末提交检查，并支持 `static-route` 静态路由图重放以降低小形状发射开销（Table 3 & 5, pp. 8, 20）。
- **真实训练步延迟（AMD MI350X, FineWeb-Edu, Fig. 7 & Table 5, pp. 9–10, 20）**：
  - **主形状（`4×4096`, `1×16384`，Qwen3-8B/14B, Llama-3.1-8B × 1 GPU/TP2/TP4/CP2/CP4/DP4）**：
    - 相对非精确 MXFP4 twin：开销 **+11.8% 至 +60.5%**（比率 `1.12–1.60×`）。
    - 相对普通 BF16（取自研 BF16 与 TorchTitan 较快者）：**`0.81–1.00×`**（最高 **提速 1.24×**，如 Llama-3.1-8B 1 GPU `1×16384` `931.9 ms` = `0.81×` BF16）。
    - 相对确定性 BF16：**`0.59–0.89×`**（最高 **提速 1.70×**）。
  - **较小形状（`1×4096`, `1×8192`）**：相对 MXFP4 twin 增 **+15.4% 至 +77.3%**；小 TP 配置下因核发射与路由固定开销占比升高，**反慢于普通 BF16 `1.05–1.36×`**（慢于确定性 BF16 `1.03–1.34×`），但 CP 配置仍快于 BF16（`0.74–0.92×`）。
  - **数据分布敏感性（Section 5.6, Fig. 8, pp. 9–10）**：从 FineWeb-Edu 切到代码语料 The Stack v3，CertiSum 追踪步时增加 **+16–22%**（83–88% 来自认证/修复/精确计算增量），而 twin 和 BF16 变化 `<0.5%`。

#### (6) 实验规模、模型、基准与精确量化结果
- **跨平台不变性（Section 5.2, Fig. 5, p. 8）**：Qwen3-8B-Base 在 FineWeb-Edu 与 The Stack v3 上各跑 **200 步 AdamW**（`1×4096`），对比 **AMD MI350X vs NVIDIA GB200**（1 GPU 与 TP4）：**全部 200 步 loss、每步张量指纹、最终权重与优化器状态哈希 100% 逐比特一致**！（厂商基线从第 0 步起即分歧，中位误差 0.75% / 1.19%，峰值达 **13.34% / 20.10%**）。
- **弹性并行布局不变性（Section 5.3, Fig. 6, pp. 8–9）**：MI350X（`4×4096`）200 步每 40 步切换 **`1 GPU → DP4 → CP2 → TP4 → DP2`**，全部 200 步 loss 与 checkpoint 权重/优化器状态与不间断单卡参考 **100% 逐比特一致**（非精确 MXFP4 twin 在第 41 步即发散，偏差达 4.2% / 3.0%）。
- **推理不变性（Section 5.4, Table 4, p. 9）**：后训练 Qwen3-8B，32 道 Claude Code 生成常识题，贪婪生成 64 token（MI350X）：Batch-4 1-GPU 与 Batch-4 TP4 均 **`32/32`** 匹配 Batch-1 1-GPU（全部 2,048 个 FP32 logprob 逐比特一致；MXFP4 twin 为 `31/32` 与 `0/32`，确定性 BF16 为 `29/32` 与 `25/32`）。

#### (7) 已知局限与盲区（细读附录暴露的真实短板）
1. **将近一半到三分之二训练算力被迫绕开原生核**：Table 6 揭示 **45.76–67.84%** 的整步 GEMM FLOPs（注意力 + 几乎全部 `dW`）认证率低、直接退回精确核，这是其相对 MXFP4 twin 仍有 11.8–60.5%（小形状达 77.3%）开销的根源。
2. **推理实验极其薄弱且无 KV Cache**：Appendix C.2（p. 18）坦承推理每步重算完整前缀并右填充至 4,096（**没有测试真实 KV-Cache decode vs prefill 一致性**，也未测长序列/高并发/采样推理），且测试集仅 32 道 64-tok 合成问题。
3. **跨厂商 TP4 测试未切分跨卡归约**：Section 5.2（p. 8）明言跨厂商 TP4 仅切分输出行与注意力头（"splits no reduction across GPUs"），真正的跨卡归约切分仅在单厂商 MI350X 的弹性实验中验证；GB200 也未报告延迟性能数据（Appendix C.3）。
4. **平台核契约未经硬件级背书**：Proposition 1 依赖"原生 MXFP4 Tensor Core 累加器在最大对齐指数下至少保留 24 bit"的假设（Appendix B.1, p. 16），需逐平台自行验证。
5. **数据分布相关延迟抖动与对齐硬约束**：代码语料导致步时骤增 +16–22%，不利于同步分布式训练负载平衡；所有并行切分必须 32 对齐。

#### (8) 与我方方案的硬核逐维对照
- **对方全面领先我方的维度**：(a) **全栈训练（Forward + Backward + AdamW）× 四维并行（Batch/DP/TP/CP）× 跨双厂商最新芯片（MI350X ↔ GB200）**的 200 步 8B–14B 真机闭环，且在大尺寸输入上**真实速度超过普通 BF16（最高 1.24×）**！相比之下，我方 `Q32-Runtime` 仅做推理前向线性层且走标量 `__dp4a`，纯整数训练（主张 D.1/D.2）目前仅 40 步合成验证，尚未做到跨厂商/全并行布局的确定性真实大模型训练；(b) **完整的确定性 Attention（含前向与反向）与精确商舍入**，而我方仅在 CPU 玩具脚本里有 Q30 注意力。
- **我方领先/真实差异维度**：(a) 我方支持 **KV-Cache 逐 token decode 与 uncached prefill 一致性**（虽然生产核未全接完，但概念与参考实现已显式覆盖）以及 **列式多平面渐进精度（1/2/3 平面无损嵌套、冷启动 5.9–7.4× 与 CUDA VMM 0.78–16.4 ms 零拷贝回收）**，CertiSum 的 MXFP4 是单一 4-bit 格式，不支持多平面精修；(b) 我方在纯整数累加下**无数据分布相关的延迟抖动**（CertiSum 换代码语料慢 +16–22% 且 46–68% FLOPs 绕开原生核），且无需依赖浮点 Tensor Core 内部隐式 24-bit 对齐窗口假设；(c) `Theorem 7-Exact` 给出的是有符号定宽整数的精确充要条件（CertiSum Eq. 1/8 用的是充分 $\ell_1$ 界）。
- **本质重叠**：**"4-bit 块缩放（E2M1/INT4 + 2 的幂 E8M0 尺度）→ 乘积化为公共单位下的精确整数 → 利用整数加法结合律实现跨平台/跨并行度的无序确定性"**这一最底层的数学发现高度重合！CertiSum 在 MXFP4 上已经把这一范式做到了顶会级系统闭环。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定与方向 A 启示
- **判定修订**：维持 **P**，并且 CertiSum 是对 0.1 判定注记最具杀伤力的证据——它证明了**即使在 4-bit 块缩放体系下，跨厂商 + 全并行布局（DP/TP/CP）的逐比特一致不仅已有先驱，而且已在真实 8B–14B 训练上跑得比 BF16 还快**！我方绝不能再以"只有我们能用 4-bit + 精确整数做到跨硬件/跨 TP 确定性"作为创新卖点。
- **方向 A 启示（决定性战略坐标！）**：
  1. **为什么 CertiSum 在 MI350X 上仍有 11.8–60.5% 开销、且 45.8–67.8% 训练 FLOPs 被迫绕开原生核？** 根本原因在于它运行在**为浮点 FP32 累加设计的现有 GPU** 上——FP32 只有 24-bit 尾数，一旦跨块 E8M0 尺度跨度稍大（尤其在 `dW` 沿长 token 维归约和 Attention 中），24-bit 立刻溢出，被迫退回慢速软件精确核和运行时三级统计认证！
  2. **下一代原生整数芯片（方向 A）的杀手级论点呼之欲出**：与其在硬件做 FP32 浮点累加器、再在软件层花 12–60%（CertiSum）或 200–300%（Certunda/SamePath XV）去做统计认证与精确回退，不如在 **芯片微架构层直接把块缩放 4-bit（INT4/MXFP4）的累加器替换为片上原生宽位定点/整数累加器（例如 64-bit Q32 或带 128-bit/192-bit 重叠 Carry-Save 的硬件超累加器）+ 硬件 `Theorem 7-Exact` 溢出标志**！这样直接把 CertiSum 那 **45.8–67.8% 的绕路 FLOPs**、**11.8–60.5% 的软件认证开销** 和 **+16–22% 的语料敏感抖动** 全部清零为 **0% 硬件免费不变量**，并且天然支持我方的多平面渐进精度（$S=1/2/3$）与无浮点训练/推理统一！

---

## 2. 对 `CLAIMS_VS_PRIOR_ART.md` 主张 0.1 判定的修正建议

### 当前原表记录
> `0.1` | `Q32` 整数精确结合律累加；`Theorem 7-Exact` 前缀溢出充要条件 | 80 层 70B 跨 batch/TP/设备 0 漂移 | Kulisch/超累加器 [1505.05571]；浮点批不变推理 Thinking Machines、[2511.17826]、Detent [2611.10611]、SamePath [2612.11575]、BitExact [2612.14014]、Certunda [2612.12468]、CertiSum [2611.21584] | **P**（确定性已被浮点方案在近原生速度下解决；整数只是“天然具备”）

### 精读后的严格审计修正
1. **总判定等级**：**维持 `P`**（不升级、不降级）。算术公理（整数结合律/超累加器）属 Kulisch 1984 / Neal `1505.05571` 经典先驱；面向 LLM 跨硬件/跨并行度的精确整数多平面或 4-bit 块缩放精确累加已分别被 SamePath Cross/XV (`2612.11575`)、BitExact (`2612.14014`) 与 CertiSum (`2611.21584`) 全面覆盖并在工程深度上大幅领先。
2. **必须修正原表不准确的括号说明**（原话 *"确定性已被浮点方案在近原生速度下解决；整数只是‘天然具备’"* 存在事实偏差，建议修订为）：
   > **P**（需区分三层边界：① **单部署同构批不变**已由纯浮点锁序 Detent [2611.10611] 在 1.04–1.17× 近原生速度解决，但锁序无法跨 GPU 厂商/代际且遇流量漂移可慢至 4.17×；② **未修改 BF16 的跨代际/跨厂商一致**尚未被纯浮点近原生解决——SamePath Cross/XV [2612.11575]（36–55% 吞吐）与 BitExact [2612.14014]（0.35–0.41× 吞吐，且 Lemma A13 证明 INT8 仿真需 $P\ge 3$ 无法追平 1× BF16）均不得不退回整数矩阵乘+定点归约，而 Certunda [2612.12468] 认证正确舍入仍需 2.9–4.2× 端到端开销；③ **4-bit 块缩放跨厂商全并行训练**已由 CertiSum [2611.21584] 做到 0.81–1.00× BF16 速度，但在现有浮点 GPU 上仍有 45.8–67.8% FLOPs 绕开原生核与 11.8–60.5% 认证开销。我方窄增量仅限：① `Theorem 7-Exact` 有符号 `int64` 任意排列防溢出精确充要条件；② 将 Q32 结合律与列式 4-bit 多平面渐进存储/VMM 回收组合；但须坦承我方主仓 `q32_runtime.py` 仅覆线性层 `__dp4a`（改重量化且组内 `sh<0` 截断）、Python 参考版未消超越函数分歧。）

---

## 3. 对方向 A（下一代原生整数芯片与理论发文）的可执行启示

综合 7 篇精读结果，方向 A 绝不能再重复"整数可以做确定性推理"这类已被覆盖的叙事，而应精准锚定现有全部 7 条路线共同暴露出的**硅片级结构性死结**：

1. **理论发文（顶会架构/数值理论切入点）：建立"跨硬件确定性不可能三角 / Pareto 边界"并提出硬件解耦破局**
   - 结合 **Detent**（锁序把调度性能与输出比特死锁，流量漂移慢 4.17×）、**BitExact Lemma A13**（未修改 BF16 在现役 INT8 单元上必然 $P \ge 3 > P^*(f)$，无法追平 1× 吞吐）、**Certunda §9**（现有 GPU 隐式截断迫使 3–14× 认证开销且 B300 砍掉 FP64 使 FP64-first 死亡）、**SamePath XV**（B200 手写 INT8 核仍慢 BF16 cuBLAS 6.1×，长 prefill 仅 14–18%）与 **CertiSum Table 6**（即便进入 4-bit MXFP4，现役 GPU 的 24-bit FP32 累加器仍迫使 45.8–67.8% 训练 FLOPs 绕路、增 11.8–60.5% 开销并引入 +16–22% 语料抖动）：
   - 可以严格论证：**在以浮点矩阵单元为核心的现有硅片上，{跨硬件/全并行度无序比特不变性、无流量/语料抖动、0% 额外算力开销} 三者不可兼得**。
2. **下一代原生整数芯片 RTL/ISA 行动项（MICRO / ISCA / ASPLOS）**：
   - **消除 CertiSum 的 45.8–67.8% 绕路墙**：在硬件 MAC 阵列中，针对 4-bit 块缩放（INT4/Radix-16/MXFP4 + E8M0），摒弃 24-bit 截断式 FP32 累加器，改用**片上原生宽位整数累加器**（例如单通道 64-bit Q32 + `Theorem 7-Exact` 硬件饱和/正负分离监测，或借鉴 Neal `1505.05571` 的轻量 2–4 块重叠 Carry-Save 128–192 bit 累加器），使得无论 `dW` 长维归约、Attention 还是跨卡 TP/DP/CP，**100% GEMM 与归约原生一次通过、0% 软件认证、0% 回退重算、0% 语料抖动**。
   - **补齐"全栈五层"最后一块硬件拼图**：吸纳 SamePath（`2612.11575`）、BitExact（`2612.14014`）与 Certunda（`2612.12468`）的教训，在芯片 ISA/RTL 中固化：(a) 整数 2 的幂运行最大值在线 Softmax（Certunda Lemma 5.2 + 我方主张 5.3）；(b) 硬件定点/查表确定性非线性单元（消除 `math.exp`/`rsqrt`/SiLU 跨厂商分歧）；(c) 硬件 `int64`/定点集合通信规约原语。
   - **主仓自审整改（Dogfooding）**：在写论文前，修复我方 [q32_deterministic.py](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/allint4/core/q32_deterministic.py) 中 `math.exp`/`math.sqrt` 依赖与 `pv_row` 漏检溢出，并在 [q32_runtime.py](file:///Users/keyao/.gemini/antigravity/scratch/allint4-kit-repo/allint4/systems/q32_runtime.py) 中统一说明 E5M3-Ceil 与 E8M0 的口径差异及 `sh<0` 组截断契约。

---

## 4. 横向对比总表（我方方案 + 全部 7 篇论文 × 核心维度）

| 维度 | 我方 `Q32-Runtime` / `Theorem 7-Exact` | Neal (`1505.05571`) | TBIK (`2511.17826`) | Detent (`2611.10611`) | SamePath (`2612.11575`) | BitExact (`2612.14014`) | Certunda (`2612.12468`) | CertiSum (`2611.21584`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **核心路线** | 4-bit 多平面 + `Q32 int64` 精确结合律累加 | 重叠块大小超累加器（CPU 标量） | 锁序浮点（卡内+卡间满二叉树） | 锁序浮点（SelIR 最小割 pin 选择 + 调优） | 全栈五层数值计划（Family 锁序 / Cross `bal8` / XV 整数+软件 SFU） | 无损 BF16 3-limb 整数仿真 + 密码学回执 | 正确舍入规范 + Sum2 硬件界认证 + FP64/Kulisch 回退 | 4-bit MXFP4 原生精确认证 + 直接精确核 + 整数回退 |
| **保持原始 BF16 权重** | 否（12-bit Radix-16 + FWHT-128 + E5M3） | 适用任意 `double` 数组 | **是** | **是** | **是**（`bal8` 运行时展开 1.5× 显存） | **是**（离线 3-limb+残差，100% 位无损） | **是**（FP64-first 需另存 4× 权重） | 否（原生 **MXFP4** 训练/推理格式） |
| **批不变 (Batch)** | 支持 | 支持（数组无序） | 支持（配合 BIO；SamePath 测其开源版小 batch 漏） | **支持（26+9 单元全通）** | **支持（含动态批/前缀缓存/投机）** | **支持（含离线 vLLM 插件）** | **支持（$2.5\times 10^{10}$ 比对 0 差）** | **支持（Batch 1 vs 4）** |
| **跨并行布局 (TP/DP/CP)** | TP=1/2/4（4×H20 线性层实测） | 多核切片无序合并 | **TP=1/2/4/8**（2 的幂）；DP 靠 BIO | **仅固定单 TP**（跨 TP 需另配 TBIK） | **TP∈{1,2,4}**（4-cell 固定 K-grid） | **不支持 TP**（仅单卡） | **实卡 TP=2 & 模拟 1–8 切分** | **全覆盖 DP/TP/CP 弹性切换**（边界须 32 对齐） |
| **跨 GPU 代际 / 厂商 / CPU** | **GPU == 纯 CPU**（线性层；非线性未闭环） | **跨任意 CPU** | **否**（限同型号 GPU） | **否**（限同部署+同元组） | **8 款 GPU（Ampere–Blackwell + MI300X/325X）**；无 CPU | **H100/H800/L20 + x86 + Apple M4 Pro CPU** | **H100 ↔ MI300X + 精确 CPU**（零共享代码） | **AMD MI350X ↔ NVIDIA GB200**；无 CPU |
| **覆盖阶段（推/训/非线性）** | 仅推理线性层 CUDA 核；完整块仅 Python 玩具版（含 `math.exp` 漏洞） | 仅标量求和（点积先舍入乘积） | 推理 + RL 训推对齐（关 CUDA Graph/前缀缓存/chunked prefill） | 推理 + RL 训推对齐（含 FA3 split-KV、MoE、CUDA Graph） | 全功能推理（稠密/GDN/MoE/投机解码）；**无训练反向** | 全算子整数推理（含查表非线性、PCG64 采样、语法约束）；**无训练** | 全模型推理 + RL 跨厂商重算（**整机与注意力仅参考速度**）；**无训练** | **完整训练（前向+反向+AdamW）** + 简易无 KV-Cache 推理 |
| **核心数学定理 / 证明** | `Theorem 7-Exact`（有符号 `int64` 任意排列不溢出充要条件）；`U4-Exact` | 32-bit 重叠防溢出界（每 2047 次进位）；4096 次高位自消 | Appendix C Thm. 1（满二叉树 TP 不变归纳证明） | Eq. 1–3（信息流最小割 + 可加性 $\frac{1+\delta}{1-\delta}$ 界） | 五层泄漏刻画 + `bal8` Eq. 2 + XV 定点归约 Eq. 4（实证 Check Gates） | Eq. 1–2 `int32`/FP64 精确界 + **Lemma A13（$P\ge 3$ 计数下界阻塞 1× BF16）** | **Prop. 3.3, Lem. 3.4/3.5/5.2/5.3, Thm. 4.3, Cor. 4.6, Prop. 4.7/5.4**（最严密） | **Prop. 1（FP32 原生精确）, 三级认证链, Prop. 2（分区不变）, 训练步推论** |
| **额外存储 / 状态开销** | 4/8/12-bit 渐进平面（压缩态，不膨胀） | 536 B（小）或 ~42 KiB（大）/累加器 | 无权重膨胀；核内增 $O(\log(T_K/C))$ 缓冲 | 零权重膨胀；磁盘 JIT 缓存 | `bal8` 预切分占 **1.5×** BF16（在线切分慢至 50–79%） | **~3 B/权重 + 残差**（1B 约 4.8 GB，~1.9×）+ 2.5–3.7 KB 回执 | FP32-first 零膨胀；FP64-first 需 **4×** 权重 | MXFP4 **4.25 bit/元素** + 轻量行/块统计量 |
| **实测性能 / 开销** | 4×H20 审计核相对自身 `__dp4a` FP32 仅 **+2.7%–10.4%**（非 Tensor Core 峰值） | 大数组慢于简单有序求和 **<2×**；$N\le 10$ 慢 10–20× | 核达 cuBLAS **63%**；4×H20 端到端慢 **+22%–63%** | **1.04–1.17× Stock**（快确定模式 2.4–5.7×）；跨负载漂移最差 **4.17×** | 无投机 Family **60–81%**、XV **36–55%**（B200 线性慢 cuBLAS 6.1×，8K prefill 14–18%）；带投机 XV 达 **69–112%** | Eager **2.6–7.1 tok/s**；历史 vLLM 插件 exact 达 BI-vLLM **0.35–0.41×**（`int8` 0.97×） | 线性层解码 **2.1–3.9×**、prefill **6.3–13.7×** 厂商 BF16（快 Kulisch **6–144×**）；E2E 投影 **2.9–4.2×** | 相对 MXFP4 twin 慢 **+11.8–60.5%**（主形状），**0.81–1.00× 普通 BF16**（快至 **1.24×**）、**0.59–0.89× 确定 BF16**；小 TP 形状慢至 1.36× BF16 |
| **最大实测规模** | 80 层 70B（4×H20 线性层审计）；整机玩具 16 维 | CPU 单核数组 $N=10^7$（16 台机型） | 32B 推理 / 1.7B 100 步 GRPO | **70B 稠密 & 30B-MoE** 服务 + 8B/1.5B GRPO | **35B-MoE & 27B GDN** × 8 款 GPU（13,881 次比对） | 7 个 1B–8B 稠密模型 | 8B 整机（TP=2，20 条 RL rollout）/ 70B logprob | **14B-Base / 8B-Base**（200 步跨厂商 & 弹性训练） |
| **关键盲区** | 非 Tensor Core 峰值；仅线性层；改重量化+组截断；无完整生产栈 | 无法直接进 GPU 高并发矩阵乘；小 $N$ 极慢 | 无跨代/跨厂商；禁现代服务优化；无量化 | 无跨 TP/跨代/跨厂商；怕流量漂移；手工写 SelIR | 无训练反向；无 CPU 路径；TP>4 需新计划；大并发/长 prefill 降速重 | 单卡 1–8B；eager 极慢；快插件无回执；需逐架构调移位 | 整机/注意力无快核；76–87% 注意力行回退；依赖 FP64（B300 危） | **45.8–67.8% FLOPs 绕开原生核**；换语料慢 +16–22%；无 KV-Cache 推理测；依赖 24-bit 核契约 |
