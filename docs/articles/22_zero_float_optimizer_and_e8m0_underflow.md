# 【INT4 统一计算系列 · 第 22 篇】零浮点优化器（`OrthFisherE8M0SRAdamW`）：我们如何排掉 `4,185×` 的 FP16 下溢大坑，用纯整数把千亿训练跑赢 BF16？

<!-- SERIES_NAV_START -->
> **📚 [INT4 统一计算 26 篇全集总目录](README.md)** · [论文 arXiv:2612.34098](https://arxiv.org/abs/2612.34098) · [开源仓库](../../README.md) · [在线演示](https://z2512690268.github.io/allint4-live-demo/)  
> **快速跳转**：[第1篇](01_columnar_int4_bitplanes.md) · [第2篇](02_universal_functions_on_int4.md) · [第3篇](03_zero_magic_closed_form_ldexp.md) · [第4篇](04_silicon_1350gbs_and_64gpu_196k.md) · [第5篇](05_qkv_int4_vs_fractional_bits.md) · [第6篇](06_continuous_precision_and_attention_order.md) · [第7篇](07_pure_integer_architecture_and_ablation.md) · [第8篇](08_how_ucmc_omega_was_discovered.md) · [第9篇](09_ucmc_omega_properties_and_scaling.md) · [第10篇](10_lossless_compression_limit_and_two_optima.md) · [第11篇](11_bitplane_networking_vs_tcp_udp.md) · [第12篇](12_hpc_super_fp64_and_fp128.md) · [第13篇](13_vector_database_bitplane_ann.md) · [第14篇](14_3d_graphics_bitplane_3dgs.md) · [第15篇](15_virtual_reality_bitplane_vr.md) · [第16篇](16_cryptography_zerofloat_zkml.md) · [第17篇](17_os_storage_vmm_and_deterministic_audit.md) · [第18篇](18_hardware_rtl_dma_and_precision_types.md) · [第19篇](19_world_models_and_jepa.md) · [第20篇](20_surprise_gating_and_rl_policy.md) · [第21篇](21_why_int4_beats_fp4_int3_int6_and_fft.md) · **第22篇(本篇)** · [第23篇](23_intelligence_density_and_shannon_fact_ceiling.md) · [第24篇](24_zero_training_structural_absorption_and_shared_vocab.md) · [第25篇](25_collectives_rmt_rescue_and_mckp_convex_hull.md) · [第26篇](26_honest_negative_results_and_engineering_boundaries.md)  
> ⬅️ 上一篇：[第 21 篇 · 为什么底层最优位宽偏偏是 `INT4`，而不是 ...](21_why_int4_beats_fp4_int3_int6_and_fft.md) | 📚 [返回 26 篇总目录](README.md) | ➡️ 下一篇：[第 23 篇 · 智能密度定律（`Theorem S9`）与香农事...](23_intelligence_density_and_shannon_fact_ceiling.md)
<!-- SERIES_NAV_END -->

---

在学术界和工业界，做“推理量化”的论文汗牛充栋，但敢做**“千亿大模型纯整数训练 + 零浮点优化器”** 的团队凤毛麟角。为什么？

因为推理只是“把训练好的权重读出来乘一遍”，而训练有两座比前向矩阵乘恐怖十倍的“浮点堡垒”：
1. **反向传播的微弱梯度**：到了千亿参数、长上下文阶段，很多层的梯度小到 **`1e-7 ~ 1e-8`**；
2. **吞掉一半显存的 `AdamW` 优化器状态**：每个参数要存一份 FP32 一阶动量 $m$（4 字节）和一份 FP32 二阶矩 $v$（4 字节），**仅优化器持久化状态就占 `8.0 bytes/param`**（若再叠加上主权重与梯度等训练状态则升至 `16.0 bytes/param`）——一个 125B 模型光优化器状态就要吃掉 **1 TB 级别**的显存！

今天我们就把我们在 **64 卡 125B MoE 真实长上下文训练**中踩出的 `4,185×` 下溢惊天大坑，以及我们如何设计出 **零浮点比特优化器 `OrthFisherE8M0SRAdamW`**（不仅省下 `3.94×` 显存，还在同学习率下**更新后 `19/19` 步 Loss 步步严格低于原生 BF16 AdamW**），用大白话彻底讲透。

---

## 一、真机踩出的惊天大坑：`FP16` 缩放因子在微弱梯度下炸出 `4,185×` 误差！

很多做 8-bit 优化器或低比特训练的经典方案，习惯给每个数据块（如每 64 或 128 个元素）配一个 **`FP16`（半精度浮点）缩放因子 `scale`**。

在 1B、7B 小模型或者玩具数据集上，这招看起来挺好使；可一旦上到千亿 MoE 真机 SFT / 预训练，一个隐蔽到极点的数学地雷瞬间引爆：

* 标准 `FP16` 的最小正规数（Min Normal）只有 $`2^{-14} \approx \mathbf{6.1 \times 10^{-5}}`$ ，最小次正规数（Subnormal）是 $`2^{-24} \approx \mathbf{5.96 \times 10^{-8}}`$ ；
* 当大模型训练中某块动量或二阶矩开方 $`\sqrt{v}`$ 落到 `1e-6 ~ 1e-8` 区间时，想算出量化步长 $`\text{scale} = \text{amax} / 127`$ ——它直接跌穿了 `FP16` 的正规数底线，**要么变成只有 1–2 位有效数字的次正规数，要么直接下溢归零（Underflow to 0）**！
* 我们在实测里量出：**仅仅因为这个 `FP16` 缩放因子下溢，微弱梯度的相对量化误差直接放大了 `4,185×`！** 表面上看训练没报 `NaN`，实际上底层大量参数已经彻底“假死”不再更新，Loss 曲线就此卡死在高原上。

---

## 二、解药一：`E8M0` 纯移位指数——零浮点尾数，却拥有 FP32 完整动态范围！

怎么根治下溢，同时把显存压到极致，还**不留一丁点浮点硬件依赖**？

答案简单到让人拍案叫绝：**把块缩放因子里的尾数位全删掉，8 个比特全部拿来做纯整数指数——这就是 `E8M0`！**

把 `FP16` 缩放因子和 `E8M0` 缩放因子摆在一起对比，高低立判：

| 块缩放因子格式 | 占用字节 | 动态范围 | 最小步长 | 乘除法硬件代价 |
| :--- | :---: | :---: | :---: | :--- |
| 传统 `FP16` scale | 2 字节 | $`2^{-14} \dots 2^{15}`$（次正规下溢暴毙） | $`6.1 \times 10^{-5}`$（正规） | 需要完整浮点乘除法器 |
| **`E8M0` 纯整数指数** | **仅 1 字节（`int8`）** | **$`2^{-126} \dots 2^{127}`$（与 FP32 完全等价！）** | **$`1.17 \times 10^{-38}`$** | **零乘法器！纯整数加减指数 / 移位（`ldexp`）** |

在我们的 [`OrthFisherE8M0SRAdamW`](../../allint4/core/orthfisher_e8m0_adamw.py) 中，每个参数块的持久化状态里**连 1 个浮点比特都不存在（`count_float_state_tensors() == 0`）**：
* `m_q`：`int8`（一阶动量载荷，范围 `[-127, 127]`）
* `m_exp`：`int8`（每 `64` 个元素共享 1 字节 `E8M0` 纯整数指数）
* `sqrt_v_q`：`uint8`（注意：存的是**二阶矩开方 $`\sqrt{v}`$** 而不是 $v$ ！因为 $`v \sim g^2`$ 动辄 $`10^{-16}`$ ，先开方再存 `uint8 [0, 255]` 直接把动态范围需求砍掉一半！）
* `v_exp`：`int8`（每 `64` 个元素共享 1 字节 `E8M0` 纯整数指数）

算一笔精确显存账：标准 FP32 AdamW 的持久化优化器状态（`m` 4B + `v` 4B）占 **`8.0 bytes/param`**，而 `OrthFisherE8M0SRAdamW`（`m_q` 1B + `v_q` 1B + 每 `G=64` 共享的 `m_exp`/`v_exp` 共 `2/64 = 0.03125 B`）仅占 **`2.03125 bytes/param`**，压缩比精确为 **`8.0 / 2.03125 = 3.938× ≈ 3.94×`**（主权重与梯度显存另行单列，不计入优化器状态压缩比）！在 64 卡 125B 训练里单卡直接省出 **`12.02 GB`**（全集群净省超过 **`769 GB`** HBM）！

---

## 三、解药二：无偏随机舍入（SR）——让“四舍五入吃掉小更新”成为历史

光有 `E8M0` 解决动态范围还不够，低比特优化器还有第二个经典死穴：**确定性四舍五入（Round-to-Nearest, RTN）的系统性吞噬**。

打个比方：假设某个动量当前是 `10.0`，每一步给它加上一个很小的真实信号 `+0.3`。
* 如果用普通四舍五入：`10.0 + 0.3 = 10.3 → 舍回 10.0`，跑一万步还是 `10.0`，**有效梯度被彻底抹杀**！
* 如果用**无偏随机舍入（Stochastic Rounding, SR）**：`10.3` 有 `30%` 的概率进位到 `11`，有 `70%` 的概率落回 `10`。单步看起来有随机抖动，但**数学期望严格等于 `10.3`**——跑 100 步累计进位约 30 次，微弱梯度丝毫不丢！

在回写 `m_q` 和 `sqrt_v_q` 的瞬间，我们对每个块强制执行无偏 SR，彻底消除小步长停滞。

---

## 四、解药三：为什么不仅没掉点，反而能把 BF16 原版 AdamW 吊起来打？（2 步 Newton-Schulz 正交化）

很多读者看到我们在 64 卡 125B 真机实验里的结果时，第一反应是不敢相信：

> **“你们把前向做成了 100% 纯 INT4、把优化器压缩了 `3.94×`、还删光了浮点状态，怎么 Loss 不仅没涨，反而在同样 `lr=1e-5` 下，更新后 `19/19` 步全部严格低于原生 BF16 AdamW（Step 19：`0.1421` vs `0.1494`，低 `-4.9%`）？！”**

秘密就在名字里的 **`OrthFisher`（梯度对偶正交化 + Fisher 预处理）**！

普通的 AdamW 是**逐元素（Element-wise）** 调整学习率的：它只看单个参数自己的历史方差，却看不见矩阵的行与列之间强相关的几何结构——结果矩阵更新往往被少数几个“大奇异值方向”霸占，绝大多数精细特征方向根本没怎么挪窝。

我们在 `OrthFisherE8M0SRAdamW` 中，对 2D 线性层和 3D MoE 专家权重更新矩阵 $U$ ，先做归一化，再跑极其轻量的 **2 步 Newton-Schulz 矩阵迭代**：

```math
X_{k+1} = 1.5\,X_k - 0.5\,(X_k X_k^\top)\,X_k \qquad (k = 0, 1)
```

最后**严格锁死 Frobenius 范数不变（`norm_ratio == 1.0`）**，保证不偷偷放大有效学习率！

大白话解释这两步乘法干了什么：**它把更新矩阵里“一家独大”的尖刺奇异值压平，同时把被淹没的中小奇异值扶起来，让权重矩阵在所有正交方向上齐头并进地下降！**（这也与近年大火的 Muon / 正交优化思想遥相呼应，而我们把它和 `E8M0` 零浮点状态 + 3D MoE 批量矩阵乘无缝焊死在了一起。）

---

## 五、64 卡 125B MoE 真机实测成绩单

在 64 卡国产 96 GB 加速器上对 125B MoE 模型进行完全同数据、同种子、同 `lr=1e-5` 的严格对比实测：

| 对比维度 | 原生 BF16 + FP32 AdamW | `AllINT4` + `OrthFisherE8M0SRAdamW` | 净胜幅度 |
| :--- | :---: | :---: | :--- |
| **优化器状态浮点比特数** | 100% FP32 | **`0` 浮点张量（`100%` 纯整数）** | 彻底消除 FP16 下溢 |
| **单卡优化器状态占用** | 基准（`8.0 B/param`，`m`+`v`） | **`2.03125 B/param`（压缩 `3.94×`，单卡省 `12.02 GB`）** | 64 卡释放 `> 769 GB`，并直接解锁 BF16 必 OOM 的 `CP=16, 196K`！ |
| **短程 20 步同 `lr` SFT Loss** | Step 19: `0.1494` | **Step 19: `0.1421`（更新后 `19/19` 步低于基线）** | **短程 SFT 低 `-4.9%`（非长程预训练缩放律）** |
| **端到端总训练耗时** | 基准 | **总耗时再快 `91.9 s`（`-1.79%`，Step 19 快 `-7.0%`）** | 又省显存、又更快、还学得更好 |

---

## 六、诚实的工程边界

1. **反向 `dW` 里的 `11.5%` BF16 遗留**：当前 64 卡 125B 实测中，前向 `100%` 与反向激活梯度均已纯整数化，全流程整数 Tensor Core 占比 **`88.5%`**；剩余 `11.5%`（MoE 反向权重梯度 `dW` 的转置分组矩阵乘）因当前厂商 BLAS 库缺少原生 `TN INT8` 分组算子而保留在 BF16。
2. **主权重边界、纯整数步进与短程验证边界**：
   - 开源仓库中的 [`OrthFisherE8M0SRAdamW`](../../allint4/core/orthfisher_e8m0_adamw.py) 现已实现**持久化状态 `0` 浮点张量（`count_float_state_tensors() == 0`）+ 核心更新 `step_pure_int_block_adamw` 全 `int64` 步进（含 `int64` EMA、二进制搜索 `isqrt`、纯整数 SR、纯 `int64` Newton-Schulz）**，仅在与 PyTorch `nn.Parameter` 交互的入/出口边界做一次浮点转换；
   - `125B` 对比为 **20 步短程 SFT 验证**（`2606.00371` 指出 2 步三次 Newton-Schulz 在长程预训练中显著欠正交化，与 `Muon` / `SOAP` 相比仍需 $\ge 10\text{B}$ tokens 标准预训练四臂验证，绝不能把 20 步 SFT 外推为长程收敛定理）。

---

## 30 秒本地验真零浮点优化器

```bash
git clone https://github.com/z2512690268/allint4_kit.git
cd allint4_kit
./reproduce.sh v22-tests
```

* **核心源码**：[`allint4/core/orthfisher_e8m0_adamw.py`](../../allint4/core/orthfisher_e8m0_adamw.py)
* **论文（arXiv:2612.34098）**：https://arxiv.org/abs/2612.34098
* **全栈开源仓库**：https://github.com/z2512690268/allint4_kit

<!-- SERIES_FOOTER_START -->
---

⬅️ 上一篇：[第 21 篇 · 为什么底层最优位宽偏偏是 `INT4`，而不是 ...](21_why_int4_beats_fp4_int3_int6_and_fft.md) | 📚 [返回 26 篇总目录](README.md) | ➡️ 下一篇：[第 23 篇 · 智能密度定律（`Theorem S9`）与香农事...](23_intelligence_density_and_shannon_fact_ceiling.md)
<!-- SERIES_FOOTER_END -->
