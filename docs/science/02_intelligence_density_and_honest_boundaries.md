# 第 2 篇：智能密度反幂律能推出来吗？——用原始数据重新核对，以及哪些压缩路线真正测过

> **结论先行（2026-12-25 审计后修订版）**：
> 1. **第二篇的几何恒等式推不出经验“智能密度反幂律”。** 更重要的是，用原始数据重算后发现：这条反幂律的高 $R^2$ **几乎完全来自定义里除以的那个参数量 $N$**，而不是一条独立的智能规律。
> 2. 旧版用一条“径向缩水 $\gamma$ 红线”把五种压缩路线全部分了类，**其中大部分 $\gamma$ 从未测量过**。下面按“测过 / 没测过”重新列出。

> [!NOTE]
> 旧版本篇写了“各模型得分从约 45% 涨到 88%、被 100% 天花板压住”。**这组数字是编造的**，原始数据里没有。下文已改为用仓库归档的原始 JSON 重新计算的结果。

---

## 一、这条反幂律在哪里介绍过？

专栏 [第 23 篇：智能密度定律（`Theorem S9`）与香农事实天花板](../articles/23_intelligence_density_and_shannon_fact_ceiling.md)（以及 B 站 S1E04、[数据总账 §七](../MASTER_DATA_LEDGER.md)）审计了 16 款模型（`0.8B–358B`），定义静态智能密度 $\rho_{\text{static}} = S(N)/(b_{\text{eff}}N)$，拟合得到

$$\rho_{\text{static}} \propto b_{\text{eff}}^{-1} N^{-0.8929}, \qquad R^2 = 0.9831.$$

第 23 篇当时已经提醒过：定义的分母里本来就有 $N$。

## 二、用原始数据重算：$R^2=0.98$ 从哪里来？

直接读取归档 [`theorem_s9_real_zoo_intelligence_density.json`](../../data/archive/13_intelligence_density_and_zero_train/theorem_s9_real_zoo_intelligence_density.json) 的 16 行数据：

| 量 | 结果 |
| :--- | :--- |
| AllINT4 推理得分 $S$ 的范围 | **`23.62`（Qwen2.5-Omni-3B）到 `79.23`（328B）**，且不随参数量单调变化（3B 模型比 0.8B 模型低） |
| $\log S$ 对 $\log N$ 的回归斜率 | **`+0.122`，$R^2$ 只有 `0.52`** |
| $\log \rho_{\text{static}}$ 对 $\log N$ 的回归斜率 | `-0.893`，$R^2 = 0.983$ |

用高中代数看：$\log\rho = \log S - \log N - \log b$。参数量跨了约 `450 倍`（$\log N$ 变化约 6.1），而得分只变了约 `3.4 倍`（$\log S$ 变化约 1.2，而且大部分是不同厂商/代际之间的差异）。所以在 $\log\rho$ 里，$-\log N$ 这一项**几乎决定了全部变化**——这就是 $R^2$ 高达 `0.98` 的原因，而决定“智能怎么随规模增长”的 $S(N)$ 本身只有 $R^2=0.52$。

**因此需要纠正三件事：**
1. 这条“反幂律”主要是**分母的代数结果**，不能当作独立的智能定律，更不能用它推出“小核的智能上限”。
2. 旧版用的“100% 天花板”解释也不成立——最高分才 `79.23`，离天花板很远。得分随规模增长缓慢，更可能是**不同模型家族、训练数据和代际**的差异造成的，16 个模型来自不同系列，并不是受控的规模扫描。
3. 同一份数据还显示：INT4 并非对所有模型都无损——例如 `Qwen3-1.7B` 推理得分从 `51.78` 降到 `41.19`，`Qwen3.5-9B` 从 `48.70` 降到 `40.41`。

**还能说什么？** 想研究“智能如何随规模增长”，应该做**同一家族、同一数据、只改参数量**的受控扫描，并直接拟合 $S(N)$ 或损失 $L(N)$（这正是 Kaplan / Chinchilla 标度律的做法），而不是拟合 $S/N$。

**关于“图灵完备 ⇒ 无限智能”**：这个说法依然是错的——能执行任意算法，不等于能存下整个世界模型所需的信息量。我们早先做过一次同代对照（`Qwen3-4B` vs `Qwen3-8B`：事实题 `+2.63` 分、零样本推理题 `+5.62` 分），但那只是一组对比，没有做显著性检验，只能作为线索。

---

## 三、五条压缩路线：哪些测过，哪些只是猜测

| 路线 | $\gamma$ 测过吗？ | 实际测到的结果 | 能下的结论（含边界） |
| :--- | :--- | :--- | :--- |
| **1. 无训练跨层权重共享** | 否 | `Qwen2.5-7B` 相邻层**原始坐标**权重余弦 `-0.0002~+0.0070` | 只证伪了“**不做神经元对齐**直接共享权重”。中间层神经元的顺序本来就是任意的，原始余弦接近 0 是预期之内的；做排列/旋转对齐后的共享（类似 Git Re-Basin）**没有测试**。 |
| **2. 稠密 SwiGLU 神经元剪枝（50%）** | **是（已测）** | 朴素（`38.67%`，中位 KL `0.944`）与 Wanda（`39.84%`，中位 KL `1.065`）均崩盘；孤立 MLP $\bar\gamma_{\mathrm{mlp}}\approx+0.171$，但**残差流 $\bar\gamma_{\mathrm{res}}\approx+0.010$、$(1-\gamma_{\mathrm{res}})^{-2}$ 仅 `1.020×–1.024×`** | **证伪了旧版“残差 $(1-\gamma_{\mathrm{res}})^{-2}$ 爆炸”假说**：真正主因是原始切向误差 $v_{\perp,\mathrm{res}}$ 直接涨了 `2.3×`；带二阶权重补偿的剪枝（SparseGPT/SliceGPT）仍未测。 |
| **3. 无训练低秩 SVD（MLP）** | **是（已测）** | `r=75%` 跌至 `38.28%`（残差 $(1-\gamma_{\mathrm{res}})^{-2}=1.070\times$，范数塌至 `0.653×`）；`r=50%` 跌至 `19.92%`（残差 `1.164×`，范数塌至 **`0.552×`**，$v_{\perp,\mathrm{res}}$ 暴涨 `9.0×`） | 同样不是残差 $(1-\gamma_{\mathrm{res}})^{-2}$ 爆炸，而是巨大的 $v_{\perp,\mathrm{res}}$ + **Pre-Norm 残差流范数在 21 层复利萎缩**（直接实证了第 1 篇的 Pre-Norm 纠偏）；此外 `r99` 仅省 `15%–25%` 且不等于无损。 |
| **4. 平衡 Radix-16 位平面量化** | **是** | 4-bit 下 $\bar\gamma=+0.0066$（Qwen3-8B）/ $+0.0031$（Llama-3.1-8B） | 量化引入的径向缩水确实很小。但逐层“`1.01×`”是记账恒等式的结果（见第 1 篇），不是预测。 |
| **5. 稀疏 MoE 冷专家外存（Route A）** | 不适用 | 见下方 | 精确外存做的是**完全相同的计算**，扰动为零，所以它是系统层面的结果，不是几何理论的证据。 |

### Route A 的实测数字（按审计修正口径）

模型 `Qwen3-Coder-30B-A3B-Instruct`（总参数 `30.53B`，每 token 激活 `3.35B`），H20：

- **精确冷专家外存**：常驻显存 `56.87 → 9.85 GiB`（`5.77×`），**推理峰值 `14.89 GiB`（`3.82×`）**；`972 万`个 logit 与原模型逐比特一致；解码 `140.7 ms/token`。
- **列式位平面（S=2）冷专家库**：主机内存 `54.00 → 27.21 GiB`（`2.00×`）。
- **端到端融合核、真实在线 LRU 与 Native C++/CUDA 批融合 8 专家核（实验 2 与 2B）**：
  - **实验 2（Python 逐矩阵 Triton 分发的瓶颈诊断）**：CUDA-Graph 实测独立 `Unpack(S2)` 纯 GPU `17.6 µs`（否定此前未测猜测的 `<6 µs`）；新写的 `triton_bitplane_gemv` 纯 GPU 仅 `5.6–15.8 µs`，但 Python 逐矩阵发射（`1,152 次/tok`）把 H20 PCIe Gen5 锁死在 `191.9–216.9 ms/tok`（慢于精确 FP16 的 `129.4 ms/tok`）。
  - **实验 2B（Native C++/CUDA 2-Kernel 批融合 8 专家核，消除 Python 分发墙！）**：在 [`hardware/kernels/batched_moe_bitplane_cuda.cu`](../../hardware/kernels/batched_moe_bitplane_cuda.cu) 中为位平面与精确 FP16 基线实现**完全同构的 2-Kernel C++/CUDA 批融合核**（1 warp/行，64B 合并访存，vs FP32 误差 `2.3e-3`）。单层完整 8 专家（24 次 GEMV + SiLU + 路由加权和）降至 `32.1/28.7 µs`（FP16，48L 共 `1.54 ms/tok`）、`60.9/57.6 µs`（`S=2`，`2.92 ms/tok`）、`46.7/44.6 µs`（`Top-2`，`2.24 ms/tok`）、`39.8/37.7 µs`（`S=1`，`1.91 ms/tok`），比 Python Triton 分发快 **`21×–32×`**。64-token 端到端解码在**所有档位全部实现净提速**：
    - **纯冷外存 `K_hot=0`（30.5B 模型峰值显存仅 `3.01 GiB`！）**：精确 FP16 `79.6 ms/tok`（`12.6 tok/s`，`3456 MiB`）→ 位平面 `S=2` **`50.6 ms`（`1.57×` 提速，`19.8 tok/s`）**、`Top-4` **`43.5 ms`（`1.83×`）**、`Top-2` **`42.3 ms`（`1.88×`，`64/64` 逐 token 一致）**、`S=1` **`41.6 ms`（`1.91×`，`24.1 tok/s`）**。
    - **同槽位真实 LRU（`K_hot=16`，`~58%` 真命中）**：精确 FP16 `47.2 ms`（`9.72 GiB` 峰值）→ 位平面 `S=2` **`41.6 ms`（`1.13×` 提速，峰值显存直降 `3.34 GiB` 至 `6.38 GiB`）**、`Top-4` `41.4 ms`、`Top-2` `42.3 ms`（`64/64`）。
    - **同显存预算（`~9.8 GiB` 峰值：`FP16 K_hot=16` vs `BitPlane K_hot=32`）**：精确 FP16 `47.2 ms`（`1454 MiB`）→ 位平面 `Top-2` **`40.6 ms`（`1.16×` 提速，`24.6 tok/s`，PCIe 压降 `4.67×` 至 `311 MiB`，`64/64`）**。
  - **实验 2C & 2D（48 层 C++/CUDA-Graph 主干 + C++ O(1) LRU + 双流 H2D/计算重叠，含 PTX+SASS 零浮点硬认证！）**：
    - 彻底剥离 HuggingFace Eager Python `36.4 ms/tok` 包装后，同构实现两套 48 层静态 CUDA-Graph 引擎：FP16/FP32 对照引擎（[`qwen3_moe_cudagraph_engine.cu`](../../hardware/kernels/qwen3_moe_cudagraph_engine.cu)）与 **100% 零浮点纯整数引擎**（[`qwen3_moe_pure_int_cudagraph.cu`](../../hardware/kernels/qwen3_moe_pure_int_cudagraph.cu)，全部 12 个 `sm_90` 核经 `cuobjdump -ptx` 与 `cuobjdump -sass` 双重反汇编实检：**`PTX dp4a=6`、`SASS IDP=6`、`PTX FP=0`、`SASS FP/SFU=0`**）。
    - **纯冷外存 `K_hot=0`（30.5B 模型仅 `3.04 GiB` 峰值显存）**：Native CUDA-Graph 精确 FP16 `71.32 ms/tok (14.0 tok/s)` → **零浮点纯整数** `S=2` **`47.97 ms`（`1.49×`）**、`Top-4` **`38.59 ms`（`1.85×`，`64/64`）**、`Top-2` **`34.31 ms`（`2.08×`，`29.1 tok/s`，`64/64`）**、`S=1` **`30.10 ms`（`2.37×`，`33.2 tok/s`）**（FP32 对照 `Top-2` 达 `28.81 ms` / `2.48×`，`S=1` 达 `24.61 ms` / `2.90×`）。
    - **同槽位 `K_hot=16`**：精确 FP16 `34.13 ms (29.3 tok/s, 11.46 GiB)` → **零浮点纯整数** `Top-2` **`23.15 ms`（`1.47×`，`43.2 tok/s`，峰值显存仅 `6.41 GiB`，`64/64`）**。
    - **同显存预算（`~9.9 GiB`：`FP16 K_hot=16` vs `BitPlane K_hot=32`）**：精确 FP16 `34.13 ms (29.3 tok/s)` → **零浮点纯整数** `Top-2` **`19.81 ms`（`1.72×`，`50.5 tok/s`，PCIe 压降 `4.67×` 至 `311.2 MiB`，`64/64`；其中双流重叠净省 `2.69 ms/tok`）**；FP32 对照 `Top-2` 达 **`14.84 ms`（`2.30×`，`67.4 tok/s`，`64/64`）**。
  - **实验 2E（全稠密主干 `__dp4a` 化 + `< 2 GiB` 峰值显存 0-FP CUDA-Graph）：**
    - 将全部 48 层稠密 `QKV/O/Router/LM-Head` 全部打包为 `int8` + `__dp4a` 8-lane subwarp 0-ULP 内核（[`qwen3_moe_pure_int_cudagraph.cu`](../../hardware/kernels/qwen3_moe_pure_int_cudagraph.cu)），`sm_90` 二进制硬审计：**`Kernels=12 | PTX dp4a=48 | SASS IDP=48 | PTX FP=0 | SASS FP/SFU=0`**。
    - **纯冷外存 `K_hot=0`（30.5B 模型峰值显存压破 `2 GiB` 至 `1.91 GiB`！）**：对比同构 CUDA-Graph 精确 FP16（`71.32 ms`，`4.78 GiB`），`S=2` **`46.21 ms`（`1.54×`，`62/64`）**、`Top-4` **`37.09 ms`（`1.92×`，`31/64`）**、`Top-2` **`32.91 ms`（`2.17×`，`31/64`）**、`S=1` **`28.67 ms`（`2.49×`，`34.9 tok/s`，`31/64`）**。
    - **同槽位 `LRU K_hot=16`（峰值 `5.27 GiB`）**：`S=2` **`26.42 ms`（`37.8 tok/s`，`64/64`）**、`Top-4` **`23.16 ms`（`43.2 tok/s`，`62/64`）**、`Top-2` **`20.95 ms`（`47.7 tok/s`，`31/64`）**。
    - **同显存档位（`AllDP4A K_hot=32` `8.71 GiB` vs `FP16 K_hot=16` `11.46 GiB` `34.13 ms`）**：`S=2` **`20.99 ms`（`1.63×`，`47.6 tok/s`，`64/64`）**、`Top-4` **`19.09 ms`（`1.79×`，`52.4 tok/s`，`64/64`）**、`Top-2` **`17.66 ms`（`1.93×`，`56.6 tok/s`，`300.6 MiB` PCIe，`31/64`）**；全驻留 `K_hot=128` 底噪降至 **`16.14 ms`（`62.0 tok/s`，`29.08 GiB`，`64/64`）**。
  - **实验 2F（同构双持久化 Megakernel 正面对决：0-FP Pure-Int MK vs Exact FP16 MK）：**
    - 实现两套结构完全对等的单次发射协同持久化 Megakernel：零浮点版 [`qwen3_moe_pure_int_megakernel.cu`](../../hardware/kernels/qwen3_moe_pure_int_megakernel.cu)（`cuobjdump -ptx/-sass` 硬审计：**`Kernels=1 (SINGLE LAUNCH!) | PTX dp4a=144 | SASS IDP=144 | PTX FP=0 | SASS FP/SFU=0`**）与精确 FP16 对照版 [`qwen3_moe_fp16_megakernel_ctrl.cu`](../../hardware/kernels/qwen3_moe_fp16_megakernel_ctrl.cu)（156 blocks × 256 threads + 主机代理线程 + GPU-L2 广播邮箱）：
    - **`K_hot=0` 纯冷外存**：`FP16-MK` `73.19 ms` (`13.7 tok/s`, `3.05 GiB`, `64/64`) → **`0-FP-MK`（峰值仅 `1.93 GiB`）** `S=2` **`48.97 ms`（`1.49×`，`59/64`）**、`Top-4` **`40.78 ms`（`1.79×`，`64/64`）**、`Top-2` **`34.90 ms`（`2.10×`，`31/64`）**、`S=1` **`30.20 ms`（`2.42×`，`33.1 tok/s`，`31/64`）**。
    - **`LRU K_hot=16`**：`FP16-MK` `35.97 ms` (`27.8 tok/s`, `9.73 GiB`, `64/64`) → **`0-FP-MK`（`5.29 GiB`）** `S=2` `29.41 ms` (`1.22×`, `64/64`)、`Top-4` `25.78 ms` (`1.40×`, `64/64`)、`Top-2` **`23.72 ms`（`1.52×`，`42.2 tok/s`，`64/64`）**。
    - **同显存（`0-FP-MK K_hot=32` `8.73 GiB` vs `FP16-MK K_hot=16` `9.73 GiB`）**：`Top-2` **`20.79 ms`（`1.73×`，`48.1 tok/s`，PCIe 压降 `4.69×` 至 `309.4 MiB`，`64/64`）**；`K_hot=128` 底噪 `0-FP-MK` `20.48 ms` (`29.10 GiB`, `64/64`) vs `FP16-MK` `16.81 ms` (`56.98 GiB`, `64/64`)。
    - **诚实边界记录：** 单核持久化 Megakernel 在 `B=1` 下比我们自己的 12-kernel `AllDP4A CUDA-Graph`（Exp 2E：`16.14 ms` 底噪 / `17.66 ms` LRU-32 Top-2）慢约 `3–4 ms`，原因是 48 层 × 6 次 `156`-block 全网协同同步与主机邮箱串行握手的底噪。
- **另需标注**：Run A/B 与实验 2/2B/2C 为浮点对照路径；**实验 2D/2E 的 [`qwen3_moe_pure_int_cudagraph.cu`](../../hardware/kernels/qwen3_moe_pure_int_cudagraph.cu) 与实验 2F 的 [`qwen3_moe_pure_int_megakernel.cu`](../../hardware/kernels/qwen3_moe_pure_int_megakernel.cu) 均已实现全程机器码零浮点/零 SFU（`PTX FP=0, SASS FP/SFU=0`）**。

### 实验 5 & 5B：未改硬件 Hopper GPU 上的 0-FP 纯整数 Prefill 与 8B Transformer 全层训练

为验证同一套纯整数表示在不改动任何现有硬件前提下是否能覆盖算力受限的 Prefill 与训练（Forward + dX + dW + 梯度裁剪 + 优化器），我们在未改硬件 H20 上实现了两套 `sm_90` 二进制硬审计 **`PTX FP=0 | SASS FP/SFU=0`** 的训练核（[`pure_int8_tc_train_ops.cu`](../../hardware/kernels/pure_int8_tc_train_ops.cu) 与 [`pure_int_transformer_train.cu`](../../hardware/kernels/pure_int_transformer_train.cu)），按批大小自动切换至 Hopper 原生 `INT8 Tensor Core`：

- **实验 5（原始 GEMM 屋顶线与全 Linear 训练步）：**
  - 原始 GEMM 屋顶线：`INT8 TC` 在 `4096³–8192×4096×12288` 上实测 `170.1–179.1 TOPS`，比 `BF16 TC`（`131.9–140.2 TFLOPS`）快 **`1.28×–1.31×`**。
  - 完整 Linear 训练步（`Fwd + dX + dW + SGD`，融合 `0-FP` 列转置量化）：`8192×4096→4096` **`5.816 ms` vs `6.239 ms`（`1.07×`）**；`8192×4096→12288` **`15.932 ms` vs `18.059 ms`（`1.13×`）**；30 步损失收敛一致（`38.24` vs `38.50`，`0.9931×`）。
- **实验 5B（完整 8B Transformer 层前反向 + `0-FP` 全局 L2 裁剪 + `0-FP` AdamW + `0-FP Int16-SR` vs `BF16+SR`）：**
  - 全部 15 个内核（含 `Batched INT8-TC Causal GQA Attn`、`RMSNorm`、`SwiGLU`、全局 L2 `GradClip`、Q42 二阶矩 `AdamW`、`Int16-SR`）通过 **`PTX dp4a=2 | SASS IDP=2 | PTX FP=0 | SASS FP/SFU=0`** 审计。
  - **完整 8B Transformer 层（`B=16, S=512, M=8192, H=4096, N_Q=32, N_KV=8, Inter=12288`）：** 原生 PyTorch BF16 + cuDNN FlashAttention-2 + FP32 主权重 AdamW + GradClip 为 **`91.36 ms/step`**（仅 BF16 AdamW 为 `88.06 ms`）；我们的全栈 **`0-FP` 纯整数层为 `93.41 ms/step`（`0.98×` 速度齐平）**（分解：`INT8-TC Attn Fwd=2.94 ms | Bwd=3.88 ms | 0-FP GradClip=1.46 ms | 0-FP AdamW=10.26 ms` vs PyTorch Clip+AdamW `9.84 ms`）。
  - **30 步 `0-FP AdamW` 收敛对照（vs BF16+FP32 主权重 AdamW）：** Step 1 `128.626` vs `129.000` (`0.997×`) → Step 10 `14.033` vs `14.000` (`1.002×`) → Step 20 `4.582` vs `4.562` (`1.004×`) → **Step 30 `1.770` vs `1.750` (`1.011×`)**。
  - **同随机源（XorShift32）`0-FP Int16-SR` vs `BF16+SR` 正面对决（无 FP32 主权重）：** 纯 SR 更新核（`50.3M` 参数）`0.253 ms` vs `0.244 ms`；完整 `8192×4096→12288` Linear 训练步（`Fwd+dX+dW+SR`）**`16.061 ms` vs `18.229 ms`（`1.14×` 净提速！）**；小学习率 `lr=2^-8` 下 30 步收敛对照：`BF16-RTN` 停滞在 `112.500`，`BF16+SR` 降至 `108.500`，**`0-FP Int16-SR` 降至 `108.917`（`1.004×` 一致）**。
- **诚实边界：** Exp 5B 目前为**单层 8B 架构 + 30 步合成基准验证**，尚未在多机多卡真实语料上跑完数千步整模型预训练 Loss 曲线（列入下文开放问题）。
- **按路由权重分配精度的因果对照**（逐 token、等带宽反向对照，512 题逐题复核）：
  - **均值会被少数难题主导，所以同时报告中位数和置信区间。** 最差的 10 道题贡献了 29%–53% 的平均 KL，个别题的 KL 接近 5。
  - **等 `6.0b`**：给权重最大的 4 个专家高精度，中位数 KL 为 `0.0016`；给权重最小的 4 个，中位数为 `0.0097`（低 `6.0×`）。均值分别为 `0.0229` 和 `0.1258`，95% 置信区间不重叠。
  - **等 `5.0b`**：中位数分别为 `0.0026` 和 `0.0084`（低 `3.3×`），区间同样不重叠。
  - **两组反向对照的均值几乎相同（`0.125762` 与 `0.125765`），这只是巧合**：两者在 490/512 道题上的结果并不一样。同一配置重复运行，512 道题的结果完全一致。
  - **给低权重专家升精度几乎没用**：只消掉了约 2.6% 的差距，比按 $g_k^2$ 加性模型预测的 15.7% 还少。
- **先驱工作（实查 arXiv 明确划界）**：
  - **路由分级精度外存：** `HOBBIT`（`arXiv:2411.01433`）与 `EdgeMoE`（`arXiv:2308.14352`）已做过按门控分数/专家自适应位宽外存；
  - **持久化 Megakernel：** `MPK / Mirage Persistent Kernel`（`arXiv:2512.22219`）与 `MonoMoE`（`arXiv:2609.04244`，FP8 驻留 MoE 融合核）已系统研究过持久化单核（两者均默认常驻 HBM 的浮点/FP8 格式，不做冷外存与 0-FP 整数算术）；
  - **纯整数推理/训练与随机舍入：** `I-LLM`（`arXiv:2405.17849`，仅推理）、`NITI`（`arXiv:2009.13108`，CNN）、`Memory-Efficient Integer-Only Training`（`arXiv:2610.16298`，限 ResNet/ViT-B 视觉基准）、`Direct Quantized Training with SR`（`arXiv:2412.04787`）与 `S3R`（`arXiv:2610.36587`，TPU v5p）均已探索过相关单点。
  - **我们的窄增量：** 用同一套无空洞 Radix-16 位平面 + E8M0 + 机器码级 `PTX/SASS FP=0` 原语，把单文件零拷贝 `<2 GiB` 30.5B MoE 外存解码（CUDA-Graph 与单核 Megakernel）与未改硬件 Hopper 8B 全层训练（含 `0-FP` GradClip / AdamW / Int16-SR）闭环在同一套无耦合栈里。

---

## 四、这一篇最终能说的话

1. **跨模型的“智能密度反幂律”**：高 $R^2$ 来自除以 $N$；真正的得分-规模关系很弱且被模型家族混杂。它推不出智能上限，第二篇的几何恒等式也推不出它。
2. **单模型压缩与全栈纯整数落地**：量化的径向缩水确实很小（测过）；实验 1 已**证伪**旧版“剪枝/SVD 靠残差 $(1-\gamma_{\mathrm{res}})^{-2}$ 爆炸崩盘”的假说；在推理端，全 `__dp4a` `PTX/SASS FP=0` 引擎（Exp 2E/2F）将 30.5B MoE 峰值显存压至 **`1.91–1.93 GiB`**，在冷外存与同显存档位均实测反超同构 FP16 CUDA-Graph 与 FP16 Megakernel（`1.49×–2.49×`）；在训练端，Exp 5/5B 在未改硬件 H20 上打通了 `0-FP` 完整 8B Transformer 层（`93.41 ms`，`0.98×` 齐平 PyTorch BF16+FlashAttn2+FP32-Master AdamW）并在 `Int16-SR` 上反超同 PRNG `BF16+SR` **`1.14×`**。

## 五、开放问题（结合最新 H20 实测更新）

1. **生产级高并发 Serving 落地（SGLang 集成与 Paged KV 位平面化）：** 当前推理实测聚焦 `B=1` 显存/PCIe 受限场景；将 `allint4_bitplane` 以无侵入插件形式接入 SGLang（支持 Continuous Batching、RadixAttention Paged KV 位平面与多并发 Prefill/Decode），并在大并发满卡负载下正面对比工业界 `FP8/NVFP4`，是下一阶段核心工程里程碑。
2. **多层真语料长程 `0-FP` 训练验证：** Exp 5B 目前完成了单层 8B 架构与 30 步收敛实证；在多卡 H20 上跑通完整多层模型、真实语料（如 FineWeb/WikiText）数千步 `0-FP` 训练曲线以验证长程稳定性与零 Loss Spike，是纯整数训练走向工业落地的必要关口。
3. **同家族受控规模扫描：** 检验真正的 $S(N)$ 标度律，而非跨家族拟合 $S/N$。
