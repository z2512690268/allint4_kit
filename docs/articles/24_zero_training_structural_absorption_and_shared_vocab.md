# 【INT4 统一计算系列 · 第 24 篇】存量模型的“零训练近似换壳”（`Theorem S10` 边界与负结果实录）：阻尼共形谐波核、共享嵌套词表与 32K 引擎

> **重要勘误与边界声明（2026-12-25 全量审计修订）**：早期标题曾称“零训练无损换壳”，但本篇自有实测已明确证伪“无损”——`Qwen3-8B` 顶层 Layer 35 最大绝对误差达 `max_abs_diff = 0.01123`（`all_layers_bit_exact_pass = false`），且固定边界引擎在 `Qwen2.5-7B-Instruct` 上 NIAH 为 **`0/3`**。故本文正式撤回“无损转换”宣称，仅如实保留近似吸收的代数形式、3 层抽检数值与负结果边界。

<!-- SERIES_NAV_START -->
> **📚 [INT4 统一计算 26 篇全集总目录](README.md)** · [论文 arXiv:2612.34098](https://arxiv.org/abs/2612.34098) · [开源仓库](../../README.md) · [在线演示](https://z2512690268.github.io/allint4-live-demo/)  
> **快速跳转**：[第1篇](01_columnar_int4_bitplanes.md) · [第2篇](02_universal_functions_on_int4.md) · [第3篇](03_zero_magic_closed_form_ldexp.md) · [第4篇](04_silicon_1350gbs_and_64gpu_196k.md) · [第5篇](05_qkv_int4_vs_fractional_bits.md) · [第6篇](06_continuous_precision_and_attention_order.md) · [第7篇](07_pure_integer_architecture_and_ablation.md) · [第8篇](08_how_ucmc_omega_was_discovered.md) · [第9篇](09_ucmc_omega_properties_and_scaling.md) · [第10篇](10_lossless_compression_limit_and_two_optima.md) · [第11篇](11_bitplane_networking_vs_tcp_udp.md) · [第12篇](12_hpc_super_fp64_and_fp128.md) · [第13篇](13_vector_database_bitplane_ann.md) · [第14篇](14_3d_graphics_bitplane_3dgs.md) · [第15篇](15_virtual_reality_bitplane_vr.md) · [第16篇](16_cryptography_zerofloat_zkml.md) · [第17篇](17_os_storage_vmm_and_deterministic_audit.md) · [第18篇](18_hardware_rtl_dma_and_precision_types.md) · [第19篇](19_world_models_and_jepa.md) · [第20篇](20_surprise_gating_and_rl_policy.md) · [第21篇](21_why_int4_beats_fp4_int3_int6_and_fft.md) · [第22篇](22_zero_float_optimizer_and_e8m0_underflow.md) · [第23篇](23_intelligence_density_and_shannon_fact_ceiling.md) · **第24篇(本篇)** · [第25篇](25_collectives_rmt_rescue_and_mckp_convex_hull.md) · [第26篇](26_honest_negative_results_and_engineering_boundaries.md)  
> ⬅️ 上一篇：[第 23 篇 · 智能密度定律（`Theorem S9`）与香农事...](23_intelligence_density_and_shannon_fact_ceiling.md) | 📚 [返回 26 篇总目录](README.md) | ➡️ 下一篇：[第 25 篇 · 千卡集群的三大隐藏引擎：免反量化集合通信、随机矩...](25_collectives_rmt_rescue_and_mckp_convex_hull.md)
<!-- SERIES_NAV_END -->

---

前面第 8 篇和第 9 篇我们讲了原生纯整数架构 **`UCMC-Ω`**——删掉 `RMSNorm`、`RoPE`、`SwiGLU`，从零训到 64.77B 全面暴打传统 Transformer。

但几乎所有工业界朋友看完都会紧跟着问一个极其现实的问题：

> **“从头训一个新架构固然很酷，可全宇宙已经花了几百亿美金训好的现成 Transformer 权重（Qwen、Llama、DeepSeek……）怎么办？能不能零训练近似转换为统一算子，边界究竟在哪？”**

答案是：**在理想实数代数层面可做等价重写，但在有限精度真机上并非无损！** 我们在 `Qwen3-8B` 3 个代表性抽检层（Layer 0 / 18 / 35）上验证了 `cosine = 1.000000`（`rel_l2 = 6.21e-7 ~ 1.27e-6`），但顶层 Layer 35 的最大绝对误差达 **`max_abs_diff = 0.01123`**，超出 `1e-4` 数值容差阈值（归档 JSON 中 **`all_layers_bit_exact_pass = false`**），且同一固定边界 32K 引擎在 `Qwen2.5-7B-Instruct` 上 NIAH 为 **`0/3`**。下面如实记录 `Theorem S10` 的近似结构吸收形式、实测误差与失败边界。

---

## 一、一把钥匙统一两个世界：阻尼共形谐波核 $`\mathcal{K}_{\text{time}}(\Delta t)`$

仔细看过去十年所有序列模型的时间编码，不管是 Transformer 的旋转位置编码 **`RoPE`**，还是线性注意力 / 状态空间模型（SSM）里的**指数遗忘衰减**，其实在复平面上只是**同一个数学核函数的两个特例**——我们称之为**阻尼共形谐波核（Damped Conformal Harmonic Kernel）**：

```math
\mathcal{K}_{\text{time}}(\Delta t) \;=\; e^{(-\lambda + i\theta)\,\Delta t} \;=\; \underbrace{e^{-\lambda \Delta t}}_{\text{纯实数因果衰减}} \cdot \underbrace{e^{i\theta \Delta t}}_{\text{复平面旋转（RoPE）}}.
```

你看懂这个公式，就同时看懂了“旧世界”和“新世界”的血缘关系：
* **当 $`\lambda = 0, \theta \neq 0`$**：它就是全世界所有存量 Transformer 正在用的 **`RoPE`**（只转角度、不衰减——所以一超出训练长度相位就转乱崩掉）；
* **当 $`\theta = 0, \lambda > 0`$**：所有三角函数 `sin/cos` 瞬间消失，它就变成了我们全新原生纯整数架构 **`UCMC-Ω`** 里的纯整数因果衰减核（4 倍长度外推稳如磐石）；
* **当 $`\lambda > 0, \theta \neq 0`$（温和阻尼）**：你可以给一个现成的老 RoPE 模型**零训练加上极微小的阻尼 $`\lambda = 0.01`$**，既几乎不改变原模型在短上下文里的输出（`cosine > 0.9997`），又能天然压制超长序列里的远端相位噪声！

---

## 二、零训练结构吸收三步曲：不用反向传播，直接把老 Transformer 融进 UCMC 算子

在理想精确算术下、当 $`\lambda = 0`$ 时，已预训练的现代 Transformer 块（包含 `RMSNorm`、`Q/K/V/O`、`RoPE` 与 `SwiGLU`）可以通过纯线性代数变换，**在数学代数形式上零训练等价吸收为统一的 UCMC 算子**（在有限精度浮点实际执行时存在非零舍入差，见下方实测审计）：

1. **吸收 `RMSNorm`**：把每层归一化里的可学习缩放向量 $`\gamma`$ 直接乘进紧随其后的线性投影权重矩阵（ $`W' = W \cdot \mathrm{diag}(\gamma)`$ ）——运行时省掉一次逐元素缩放访存，数学上分毫不差！
2. **合并 $`W_O W_V \to M_{OV}`$**：在每个注意力头内部，值投影 $`W_V`$ 与输出投影 $`W_O`$ 的乘积直接合成低秩联合算子 $`M_{OV}`$ ，减少一次中间张量落地。
3. **把 `SwiGLU` 吸收为 `Core ∪ Cold` 原子**：把门控前馈网络视为稀疏激活的冷热原子检索，并在离线一次性完成 4 路零开销 AWQ 通道均衡折叠（`input_ln → q/k/v`、`v → o`、`post_ln → gate/up`、`up → down`，运行时 **`0.0 µs`** 额外开销）。

### 真机验真成绩单（NVIDIA H20，真实 `Qwen3-8B` 3 个抽检层）

我们直接拿 HuggingFace 原版 `Qwen3-8B` 对 **3 个代表性层位（Layer 0 / Layer 18 / Layer 35）** 跑了一遍零训练结构吸收审计（`zero_train_structural_absorption_qwen3_8b.json`，总耗时 **`78.48 s`**，零梯度、零微调）：

| 检查层位（`Qwen3-8B`） | 吸收模式（ $`\lambda = 0`$ ） | 相对 L2 误差 (`rel_l2`) | 最大绝对误差 (`max_abs_diff`) | `< 1e-4` 数值容差判定 | 温和阻尼（ $`\lambda = 0.01`$ ） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Layer 0（底层）** | **`cosine = 1.000000`** | **`6.21 × 10⁻⁷`** | **`1.91 × 10⁻⁶`** | PASS（非零差） | `cosine = 0.999989` |
| **Layer 18（中层）** | **`cosine = 1.000000`** | **`1.25 × 10⁻⁶`** | **`3.43 × 10⁻⁵`** | PASS（非零差） | `cosine = 0.999836` |
| **Layer 35（顶层）** | **`cosine = 1.000000`** | **`1.27 × 10⁻⁶`** | **`0.01123`** | **FAIL** | `cosine = 0.999767` |

> **诚实审计披露（三层均存在非零数值差，`all_layers_bit_exact_pass = false`）**：上述 3 个已审计的 `Qwen3-8B` 层位虽然余弦相似度均为 `1.000000`、相对 L2 误差约 `10⁻⁶`，但**三层全都有非零绝对误差（`1.91e-6`、`3.43e-5`、`0.01123`）**——并非逐比特无误差！其中 L0 与 L18 仅通过脚本设定的 `< 1e-4` 数值容差（不能称为“逐比特门槛”），顶层 Layer 35 则以 `0.01123` 直接未通过，归档 JSON 明确输出 **`all_layers_bit_exact_pass = false`**。**本实验严格限定在 `Qwen3-8B` 的这 3 个抽检层，不能宣称为“任意现代 Transformer 逐比特等价吸收”。**

---

## 三、零训练叠加 `UCMC-CleanEngine`：32K 长上下文总显存账面稳在 `7.13 GB`、KV 压缩 **`94.9×`**！

把上面“零训练换壳”的 `Qwen3-8B` 接上我们的 **`UCMC-CleanEngine`**（列式 INT4 权重 + $O(1)$ 惊奇度门控冷归档，代码已开源在 [`allint4/ucmc/ucmc_clean_engine.py`](../../allint4/ucmc/ucmc_clean_engine.py)），我们在 H20 上直接跑了目标 `4K / 16K / 32K` 上下文（归档 `ucmc_clean_engine_qwen3_8b.json` 实测输入序列长度为 **`3844 / 15438 / 30925` tokens**）的超长“大海捞针（NIAH）”实测（总耗时 `151.04 s`）：

* **全模型权重显存**：从 `15.26 GB` 压到 **`4.57 GB`**（压缩 **`3.34×`**）；
* **KV Cache 占用（归档历史口径 vs 当前代码口径）**：归档实测在历史较窄 scale 存储口径下恒定锁死在 **`45.84 MB`**——相对全量 BF16 KV（`3844/15438/30925` tokens 对应 `540.6 / 2,171.0 / 4,348.8 MB`）在目标 `4K / 16K / 32K` 档分别压缩 **`11.8× / 47.4× / 94.9×`**；**口径更新说明**：当前仓库开源实现 `UCMCSurpriseColdCache` 将冷归档每 token 的 scale 存为 FP32，按 `Qwen3-8B` 36 层 × 8 KV 头 × 128 维计算，KV 缓存体本身精确占 **`46.125 MiB`**（另含 `cold_score`、`bg_mean` 与双中心等轻量辅助持久状态，未计入 `total_cache_bytes()`）；
* **总显存随长度变化**：从 `3844` 一路拉到 `15438` 再拉到 `30925` tokens，总显存**账面稳在 `7.13 GB`（三档读数均 `7.13 GB`，小数点后两位无增长）**！
* **大海捞针准确率与负结果边界**：在 **`Qwen3-8B`**（`3844: 749281 / 15438: 385194 / 30925: 916402`）与 **`Llama-3.1-8B-Instruct`**（实测序列长 `3637 / 14636 / 29290` tokens，归档 KV 恒定 `40.75 MB`，省 `11.2× / 44.9× / 89.8×`）上均实现 **`3/3 PASS`**；**但须诚实披露负结果**：同一固定边界引擎在 **`Qwen2.5-7B-Instruct`（`ucmc_clean_engine_qwen2p5_7b.json`，实测 `3844 / 15438 / 30925` tokens）上 NIAH 为 `0/3`**，说明偏置敏感架构需要 Fisher 引导的 `S2` 保护。

---

## 四、彩蛋：一张“共享嵌套词表”零训练直接把词表显存砍半（`1.97×`）！

现代大模型（尤其是多语言模型，词表动辄 15 万 ~ 25 万词）有一个特别占显存的“老大难”：**输入词嵌入表 `embed_tokens` 和输出分类头 `lm_head` 各占一张巨型矩阵**，哪怕在小模型上也要吞掉几百 MB 到上 GB 显存。

前人想省显存，只能搞“权重绑定（Tie Embeddings）”——让 `embed` 和 `lm_head` 共用同一份 16-bit 矩阵。但一旦你想量化，麻烦来了：**`embed_tokens` 对量化极不敏感（4-bit 就够），而 `lm_head` 直接决定最终词表概率分布，压到 4-bit 往往会掉点！** 传统量化逼着你二选一：要么全保 8-bit 浪费一半显存，要么拆成两张表更占显存。

用我们的**列式 Radix-16 比特平面**，这个问题天然消失了：
* 把同一张词表竖切成两片：**`Plane 0`（高 4-bit）+ `Plane 1`（低 4-bit）**；
* **输入查表 `embed_tokens`**：只读 **`Plane 0`（`S=1`，4-bit）**，带宽和显存减半；
* **输出分类头 `lm_head`**：把同一地址的 **`Plane 0 + Plane 1`（`S=2`，8-bit）** 拼起来算，保住最高精度！

我们在真实 **`Qwen3-1.7B`** 上做了 4 题快速验证（非完整基准评测；嵌套位平面思想的直接先驱为 `Any-Precision LLM 2402.10517` 与 `MatQuant 2502.06786`，此处为将其具体应用到绑定 `embed/lm_head` 的非对称 `S=1/S=2` 读取）：词表物理体积从 **`593.5 MB` 降至 `301.4 MB`（`1.97×`）**，`Step0 = 100% (4/4)`，`KL0 = 0.0149`。

---

## 五、诚实的工程边界

1. **3 层审计边界与 `all_layers_bit_exact_pass = false`**：当前零训练结构吸收实测严格限定在 `Qwen3-8B` 的 `Layer 0 / 18 / 35` 三个抽检层；顶层 Layer 35 的最大绝对误差为 `0.01123`（超过 `1e-4` 阈值），因此整套全模型（全 36 层乃至 100B+ 规模）逐层无损转换仍需更高精度累加或分块吸收校验。
2. **未绑定的 `embed` 与 `lm_head`**：共享嵌套词表技术天然适用于本身已绑定权重（`tie_word_embeddings=True`，如 Qwen3 小尺寸、Llama 等）或经过对齐映射的模型；对于原本两张表完全独立的模型，则分别对其 `embed` 取 `S=1`、`lm_head` 取 `S=2` 进行非对称压缩。
3. **零训练阻尼 $`\lambda`$ 的取值**：对原本按 $`\lambda=0`$ 训出来的 RoPE 模型，事后直接硬加过大的 $`\lambda`$ 会破坏长程依赖，零训练场景下 $`\lambda`$ 必须保持极小（如 `0` 或 `≤ 0.01`）；真正的无 RoPE 强外推仍需原生 `UCMC-Ω` 架构或轻量继续预训练。

---

* **核心源码**：[`allint4/ucmc/ucmc_clean_engine.py`](../../allint4/ucmc/ucmc_clean_engine.py) · [`allint4/ucmc/ucmc_converter.py`](../../allint4/ucmc/ucmc_converter.py)
* **论文（arXiv:2612.34098）**：https://arxiv.org/abs/2612.34098
* **全栈开源仓库**：https://github.com/z2512690268/allint4_kit

<!-- SERIES_FOOTER_START -->
---

⬅️ 上一篇：[第 23 篇 · 智能密度定律（`Theorem S9`）与香农事...](23_intelligence_density_and_shannon_fact_ceiling.md) | 📚 [返回 26 篇总目录](README.md) | ➡️ 下一篇：[第 25 篇 · 千卡集群的三大隐藏引擎：免反量化集合通信、随机矩...](25_collectives_rmt_rescue_and_mckp_convex_hull.md)
<!-- SERIES_FOOTER_END -->
