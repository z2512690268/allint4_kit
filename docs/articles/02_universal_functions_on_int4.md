# 【INT4 统一计算系列 · 第 2 篇】只有 16 个数字的 INT4，凭什么能算全宇宙的 exp、sin、Softmax 甚至真 FP64？

<!-- SERIES_NAV_START -->
> **📚 [INT4 统一计算 26 篇全集总目录](README.md)** · [论文 arXiv:2612.34098](https://arxiv.org/abs/2612.34098) · [开源仓库](../../README.md) · [在线演示](https://z2512690268.github.io/allint4-live-demo/)  
> **快速跳转**：[第1篇](01_columnar_int4_bitplanes.md) · **第2篇(本篇)** · [第3篇](03_zero_magic_closed_form_ldexp.md) · [第4篇](04_silicon_1350gbs_and_64gpu_196k.md) · [第5篇](05_qkv_int4_vs_fractional_bits.md) · [第6篇](06_continuous_precision_and_attention_order.md) · [第7篇](07_pure_integer_architecture_and_ablation.md) · [第8篇](08_how_ucmc_omega_was_discovered.md) · [第9篇](09_ucmc_omega_properties_and_scaling.md) · [第10篇](10_lossless_compression_limit_and_two_optima.md) · [第11篇](11_bitplane_networking_vs_tcp_udp.md) · [第12篇](12_hpc_super_fp64_and_fp128.md) · [第13篇](13_vector_database_bitplane_ann.md) · [第14篇](14_3d_graphics_bitplane_3dgs.md) · [第15篇](15_virtual_reality_bitplane_vr.md) · [第16篇](16_cryptography_zerofloat_zkml.md) · [第17篇](17_os_storage_vmm_and_deterministic_audit.md) · [第18篇](18_hardware_rtl_dma_and_precision_types.md) · [第19篇](19_world_models_and_jepa.md) · [第20篇](20_surprise_gating_and_rl_policy.md) · [第21篇](21_why_int4_beats_fp4_int3_int6_and_fft.md) · [第22篇](22_zero_float_optimizer_and_e8m0_underflow.md) · [第23篇](23_intelligence_density_and_shannon_fact_ceiling.md) · [第24篇](24_zero_training_structural_absorption_and_shared_vocab.md) · [第25篇](25_collectives_rmt_rescue_and_mckp_convex_hull.md) · [第26篇](26_honest_negative_results_and_engineering_boundaries.md)  
> ⬅️ 上一篇：[第 1 篇 · 把 FP64 超算与千亿大模型训练全塞进 INT...](01_columnar_int4_bitplanes.md) | 📚 [返回 26 篇总目录](README.md) | ➡️ 下一篇：[第 3 篇 · 矩阵里某一行突然大一百万倍怎么办？零魔数闭式公式...](03_zero_magic_closed_form_ldexp.md)
<!-- SERIES_NAV_END -->

---

很多人看到“**INT4 统一一切计算**”时，第一反应几乎一模一样：

> “开什么玩笑？INT4 一共才 4 个比特，只能表示 `-8` 到 `7` 这 16 个整数。拿它做做大模型粗量化还行，怎么可能算 `exp`、`log`、`sin`、`cos`、`1/√x`、`Softmax`、`RMSNorm`，甚至逐比特无损还原 `FP64`？”

这篇不堆任何吓人的公式墙，只用**三个生活画面**，把背后的数学与硬件本质一口气讲透——看完你会发现，它一点也不玄学，甚至优雅得像小学算术。

---

## 画面一：装数字——把全班的“十六进制算盘”竖着切开

传统 IEEE-754 浮点数（无论是 FP64 还是 BF16）采用的是**行主序（AoS）**：把每个数的 `[符号 | 指数 | 尾数]` 焊死在同一个盒子里。

这带来两个死结：
1. 你只需要扫一眼粗精度（比如大模型轻量推理），也必须把整个 16-bit 或 64-bit 的大盒子从显存里搬出来；
2. 反过来，一旦把盒子压成 4-bit，高精度尾数就永久丢了，再也救不回来。

我们的**列式平衡 Radix-16（INT4）比特平面**只做了一个动作——**把内存布局旋转 90°**：

1. **用平衡十六进制写小数**：十进制里 $`\pi = 3 + \frac{1}{10} + \frac{4}{100} + \frac{1}{1000} + \cdots`$ ，每一位是 `0..9`；换成平衡十六进制，每一位都在 **`[-8, 7]`**——**每一位不多不少，正好是一个 `INT4`！**
2. **按“位”竖着分层存放**（配一整块共享的 2 的幂次指数 $`2^e`$ ，硬件缩放只需免费移位）：
   * **`P0` 平面**：只存张量里所有数字的**最高 1 位 INT4**；
   * **`P1` 平面**：存所有数字的**第 2 位 INT4**（精度收紧 `16×`）；
   * **`P2` 平面**：存**第 3 位 INT4**（精度再收紧 `16×`）……

于是同一份显存上直接得到以下结果：
* 只读 **`P0`**：享受 4-bit 带宽，误差严格 $`\le 1/16`$ ；
* 读 **`P0 + P1 + P2`**：有效尾数 12 bit，精度已经超过 `BF16`（7 bit 尾数）；
* 读满 **`P0..P13`**：有效尾数 56 bit > `FP64` 的 53 bit——**逐比特 100% 无损还原真 `FP64`**（仓库内置 100,000 次独立编码校验，**0 比特失配**）。

---

## 画面二：做乘加——小学生列竖式，全丢给 INT4 Tensor Core

既然每个数都是 $`a = a_0 + \frac{a_1}{16} + \frac{a_2}{256} + \cdots`$ ，那两个数相乘（或者两个大矩阵相乘）是什么？

**就是小学生列竖式乘法**：

```math
(a_0 + \tfrac{a_1}{16}) \times (b_0 + \tfrac{b_1}{16}) = \underbrace{a_0 b_0}_{\text{INT4}\times\text{INT4}} + \frac{\overbrace{a_0 b_1 + a_1 b_0}^{\text{INT4}\times\text{INT4}}}{16} + \frac{\overbrace{a_1 b_1}^{\text{INT4}\times\text{INT4}}}{256}
```

* 拆出来的每一小块交叉项，都是纯粹的 **`INT4 × INT4` 矩阵乘**，直接吃满现代 AI 芯片吞吐最高的整数矩阵核；
* 算完后做**硬件移位**，全部累加进一个 **`int64` 精确整数累加器**——整数加法严格满足结合律，无论单卡还是 64 卡分布式并行归约，**彻底消灭浮点并行漂移**；
* 右下角那些 $`16^{-6}`$ 量级的微小交叉项，由闭式误差预算自动剪掉（算都不算），因此比固定深度切分方案更省算力。

---

## 画面三（核心）：算全宇宙的非线性函数——“剥洋葱 → 查口袋表 → 化成竖式乘法”

好了，加减乘都能用 INT4 竖式算到真 `FP64`，那弯弯曲曲的 **`exp`、`log`、`sin`、`cos`、`1/√x`、`GELU`、`Softmax`、`RMSNorm`** 呢？难道不需要专门的浮点函数单元？

**不需要。只需要三步，所有光滑函数都会乖乖坍缩回“INT4 乘加 + 移位”！**

### 第 1 步：剥洋葱（范围缩减 · 纯整数移位，0 浮点）
宇宙里再大再小的数（ $`10^{-30}`$ 到 $`10^{+30}`$ ），在我们的表示里本来就拆成了 **$`2^e \times m`$`**（整数指数`$e$+ 被关在 $[1, 2)$ 里的尾数 $m$ ）。

你看所有吓人的非线性函数，碰到 $`2^e \times m`$ 的瞬间发生了什么：
* **对数**： $`\log_2(2^e \cdot m) = e + \log_2(m)`$ —— 指数 $e$ 已经是现成整数！你永远只需要算 $[1, 2)$ 这一小段；
* **指数**： $`2^{k + f} = 2^k \cdot 2^f`$ —— 整数部分 $`2^k`$`就是**纯二进制移位**！你永远只需要算`$[0, 1)$ 这一小段；
* **开根号**： $`\sqrt{2^{2k} \cdot m} = 2^k \cdot \sqrt{m}`$ —— 指数右移 1 位（除以 2）就剥完了！你永远只需要算 $[1, 4)$ 这一小段；
* **三角函数**：减去整数倍 $`\pi/2`$ ，永远只剩 $`[0, \pi/4]`$ 这一小段。

> **大白话总结第 1 步**：不管输入是一百亿还是百亿分之一，靠免费整数移位一剥皮，**全宇宙的数都被关进了 `[0, 1)` 这个 1 厘米宽的小盒子里！**

### 第 2 步：拿 `P0` 当页码，查一张几百字节的纯整数口袋表（LUT）
把 `[0, 1)` 小盒子切开：
* 只看第 1 层 `P0`（4 bit），就是 **16 个小格**；
* 看前两层 `P0, P1`（8 bit），就是 **256 个小格**。

在宽度只有 `1/16` 或 `1/256` 的微小格子里，任何光滑曲线都几乎是一段平缓的小弧线。把这 256 个起点的函数值存成一张**几百字节的纯整数表**（常驻芯片最快的 L1 SRAM 缓存），拿高位比特直接当下标一查即得。

在我们的真机实测中，仅用一张 **256 项 `Q15` 纯整数 `exp2` 查找表** 实现的零浮点 `Softmax`，与 FP32 参考输出的余弦相似度直接达到 **`0.999971`**！

### 第 3 步：在微格内把任意曲线化成“乘法 + 加法”
查完起点后，格内剩下的微小偏移 $`\Delta`$（满足 $`|\Delta| < 1/256`$ ），只需要用 **2–3 次多项式（秦九韶/Horner 法则）** 就能拉到极高精度：

```math
f(x_0 + \Delta) \approx ((c_3 \cdot \Delta + c_2) \cdot \Delta + c_1) \cdot \Delta + c_0
```

而 `RMSNorm` 与 `Softmax` 最头疼的**除法 $1/x$ 和倒数平方根 $`1/\sqrt{x}`$**，只需要用**牛顿迭代法**：

```math
y_{\text{新}} = y \cdot (2 - x \cdot y) \qquad\text{或}\qquad y_{\text{新}} = y \cdot \frac{3 - x \cdot y^2}{2}
```

牛顿迭代有一个惊人的性质——**二次收敛**：每迭代一步，有效精度比特数直接**翻倍**！
* 查表起点：4 bit
* 第 1 步迭代：8 bit
* 第 2 步迭代：16 bit
* 第 3 步迭代：32 bit
* 第 4 步迭代：**64 bit（真 FP64 精度！）**

**现在回头看一眼多项式和牛顿迭代里用到了什么运算？**
**只有乘法、加法和移位！**
而乘法、加法和移位，在画面二里已经 100% 拆解成了 **`INT4 × INT4` + 移位 + `int64` 累加**！

---

## 必须讲清楚的“诚实边界”

我们一直坚持一个原则：**把理论边界和当前芯片的工程现实分开讲透，绝不夸大。**

1. **数学与未来芯片架构上**：这套体系是完备的。一块未来的统一计算芯片，完全不必像今天这样把昂贵的硅片面积切碎去造 `FP64 / FP32 / BF16 / FP8 / INT8 / INT4` 六套孤岛电路——只需要把面积集中给**极致吞吐的 INT4 矩阵核 + 移位器 + 微型整数 LUT SRAM**，就能同时覆盖 AI 推理、大模型训练、科学计算 FP64 与图形渲染。
2. **在今天的现役芯片上**：
   * **矩阵密集型算子（大模型 Linear/MoE、Super-FP64 科学矩阵乘、KV Cache 显存压缩）** 立竿见影：直接白嫖现役 AI 芯片 4×–16× 的 INT4 算力与带宽红利（例如在 `10^6×` 异方差科学矩阵上，动态比特平面比固定深度 Ozaki-10 快 **`1.32×–1.56×`**，比补偿 FP64 `Dot2` 快 **`2.86×–3.40×`**；KV Cache 内存池压 **`3.53×`** 且支持 `O(1)` 弹性降级）；
   * **逐元素标量函数（`Softmax / RMSNorm`）** 在现役 GPU/XPU 上本来就有硬件浮点 SFU 单元：如果我们用未融合的 Python 算子去模拟纯整数 `Softmax`，精度完全达标（`cos = 0.99997`），但速度反而会慢于硬件 SFU——只有在**写进裸机片上 SRAM 融合核**或**未来原生纯整数芯片**上，这部分才能释放完整速度红利。
3. **信息论边界**：受香农鸽笼原理限制，没有任何编码能无损压缩满熵随机比特流；我们的无损压缩红利来自神经网络权重、KV 缓存与科学矩阵中客观存在的动态范围冗余与低熵结构。

---

## 30 秒零 GPU 本地复现

不需要显卡，普通笔记本 30 秒就能跑通 76 项单元测试与核心比特精确验证：

```bash
git clone https://github.com/z2512690268/allint4_kit.git
cd allint4_kit
./reproduce.sh
```

也可以直接在浏览器打开交互式演示，亲手拖动比特平面层数看误差如何每层收紧 `16×`：
👉 https://z2512690268.github.io/allint4-live-demo/

下一篇，我们来拆解一个让很多量化工程师头疼的真实难题：**当矩阵里某一行突然比别的行大一百万倍（`10^6×` 极端离群）时，为什么所有经验调参都会崩，而一个零魔数闭式公式 + `ldexp` 怎么做到 `0/128` 失败？**

欢迎同行批评指正、收藏追更！

<!-- SERIES_FOOTER_START -->
---

⬅️ 上一篇：[第 1 篇 · 把 FP64 超算与千亿大模型训练全塞进 INT...](01_columnar_int4_bitplanes.md) | 📚 [返回 26 篇总目录](README.md) | ➡️ 下一篇：[第 3 篇 · 矩阵里某一行突然大一百万倍怎么办？零魔数闭式公式...](03_zero_magic_closed_form_ldexp.md)
<!-- SERIES_FOOTER_END -->
