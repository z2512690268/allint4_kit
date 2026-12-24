# 【INT4 统一计算系列 · 第 6 篇】“连续精度量化”究竟是怎么做到的？前人把重要 Token 抽出去加比特，为什么一放回 Attention 就全乱了？

<!-- SERIES_NAV_START -->
> **📚 [INT4 统一计算 26 篇全集总目录](README.md)** · [论文 arXiv:2612.34098](https://arxiv.org/abs/2612.34098) · [开源仓库](../../README.md) · [在线演示](https://z2512690268.github.io/allint4-live-demo/)  
> **快速跳转**：[第1篇](01_columnar_int4_bitplanes.md) · [第2篇](02_universal_functions_on_int4.md) · [第3篇](03_zero_magic_closed_form_ldexp.md) · [第4篇](04_silicon_1350gbs_and_64gpu_196k.md) · [第5篇](05_qkv_int4_vs_fractional_bits.md) · **第6篇(本篇)** · [第7篇](07_pure_integer_architecture_and_ablation.md) · [第8篇](08_how_ucmc_omega_was_discovered.md) · [第9篇](09_ucmc_omega_properties_and_scaling.md) · [第10篇](10_lossless_compression_limit_and_two_optima.md) · [第11篇](11_bitplane_networking_vs_tcp_udp.md) · [第12篇](12_hpc_super_fp64_and_fp128.md) · [第13篇](13_vector_database_bitplane_ann.md) · [第14篇](14_3d_graphics_bitplane_3dgs.md) · [第15篇](15_virtual_reality_bitplane_vr.md) · [第16篇](16_cryptography_zerofloat_zkml.md) · [第17篇](17_os_storage_vmm_and_deterministic_audit.md) · [第18篇](18_hardware_rtl_dma_and_precision_types.md) · [第19篇](19_world_models_and_jepa.md) · [第20篇](20_surprise_gating_and_rl_policy.md) · [第21篇](21_why_int4_beats_fp4_int3_int6_and_fft.md) · [第22篇](22_zero_float_optimizer_and_e8m0_underflow.md) · [第23篇](23_intelligence_density_and_shannon_fact_ceiling.md) · [第24篇](24_zero_training_structural_absorption_and_shared_vocab.md) · [第25篇](25_collectives_rmt_rescue_and_mckp_convex_hull.md) · [第26篇](26_honest_negative_results_and_engineering_boundaries.md)  
> ⬅️ 上一篇：[第 5 篇 · 大模型的 Q、K、V 究竟怎么被 INT4 化的...](05_qkv_int4_vs_fractional_bits.md) | 📚 [返回 26 篇总目录](README.md) | ➡️ 下一篇：[第 7 篇 · 模型「结构」本身怎么被 INT4 化？消融完备了...](07_pure_integer_architecture_and_ablation.md)
<!-- SERIES_NAV_END -->

---

很多刚开始接触模型量化的朋友（包括我自己最早做研究时），心里都有一个根深蒂固的直觉：

> “**精度不就是一个数字吗？** 要么全模型 `BF16`（16-bit），要么 `INT8`（8-bit），要么 `INT4`（4-bit）。”

直到真正自己动手推演完第一版原型，我才彻底打通第一层认知：**精度根本不是一个标量数字，而是一张覆盖 `(Q, K, V) × 层 × Token 位置` 的“多维精度场”**——`Q`、`K`、`V` 三者完全可以按不同敏感度独立调节。而等做完之后再和一线量化专家交流时，对方一句话直接点破了全行业卡了多年的真正死结：

> “把重要的部分抽到外面单独加 bit，前人也不是没想过；**真正要命的是放回去**——Attention 有严格的 Token 位置顺序，一抽一放全乱了。”

今天这篇，我们就把**前人“抽出来放不回去”的死结**，以及**我们怎么靠“原地叠楼”实现真正硬件友好的连续精度量化**，用大白话一次讲透。

---

## 一、破除第一层错觉：精度不是一个数，`Q / K / V` 必须分开调！

在 Attention 计算 $`\text{Softmax}\!\left(\frac{Q K^\top}{\sqrt{d}}\right) V`$ 中，给 `Q`、`K`、`V` 强行绑死同一个位宽，本身就是巨大的浪费：

* **`Q`（Query · 当前探针）**：不进 KV Cache、只在当前步现算，显存占用几乎可以忽略不计——给它保持高精度（如 `BF16` 或 `P0+P1+P2`）** 成本几乎为零**，却能极大稳住内积精度；
* **`K`（Key · 检索钥匙）**：躺在 `Softmax` 的 **`exp(...)` 里面**，误差会被指数放大！开头锚点词（Attention Sink）、关键事实词、以及首尾敏感层（如第 0、1 层与最后两层）对 `K` 的误差极度敏感，需要更高精度；而中间层大量普通远场背景词，`4-bit` 就绰绰有余；
* **`V`（Value · 内容货箱）**：躺在 `Softmax` **外面**，只是线性加权平均，天然最耐噪声——95% 的 `V` 都可以放心压到 `4-bit`，只有极少数顶层关键页才需要额外精修。

所以，最优的精度分配从来不是“一刀切全 4-bit”或“全 8-bit”，而是：**`Q`、`K`、`V` 各自按敏感度拿预算，不同层、不同 Token 拿不同深度——整体平均下来就是 `4.15 bit`、`4.72 bit`、`5.60 bit` 这样的“连续精度”！**

---

## 二、前人的死结：把重要部分“抽出来单独加比特”，为什么一放回 Attention 就全乱了？

听起来很合理对吧？其实前人（如 KVQuant 的稀疏离群表、H2O/MiKV 的分层混精池、KIVI 的残差缓存）确实早就动过这个念头：**把重要的 Token 或离群元素“拎出来”，放到外面一个单独的高精度缓冲区（比如 FP16 / INT8 池）里存着，其余普通的压成低比特。**

结果一上真实 Attention 算子，瞬间撞上 **3 个致命死结**：

### 死结 1：Attention 有铁一般的“Token 位置顺序”（打乱队列全乱套！）
**画面：电影院里按 `0, 1, 2, ..., 63` 号严格顺序排座的观众，你硬把其中 6 个 VIP 观众拉出座位，请去隔壁贵宾厅。**

* Attention 不是无序集合求和！它有极其严格的**位置依赖**：
  1. **因果掩码（Causal Mask）**：第 $i$ 个词只能看 $`j \le i`$ 的历史词；
  2. **RoPE 旋转位置编码**：每个 Token 绑死了它的绝对/相对位置下标 $j$ ；
  3. **FlashAttention / PagedAttention 分块流水线**：硬件一次按连续 64 个 Token（一整页）整块搬进片上 SRAM 狂算。
* 你把第 `0, 7, 19, 42` 号 VIP 抽走放去隔壁高精度池后，原本连续的 `0..63` 号座位里全变成了**空洞**！
* 算 Attention 时，硬件要么被迫**先算一遍普通厅、再算一遍贵宾厅，最后在线做极其复杂的 `log-sum-exp` 跨厅拼接**；要么得维护一张乱七八糟的映射表，把 VIP **随机分散（Scatter-Gather）塞回原位**——这一来一回，HBM 内存合并彻底崩坏，算得比不量化还慢！

### 死结 2：变长存储摧毁 `O(1)` 寻址与 CUDA Graph
如果为了不打乱顺序，干脆原地混着存——0 号词占 16 字节、1 号词占 4 字节、2 号词占 8 字节……
那第 $j$ 个词在显存里的地址就不再是简单的 `首地址 + j × 步长`，你必须每次都做前缀和查偏移表！这直接摧毁了现代推理引擎赖以提速的 **PagedAttention 定长页表** 和 **CUDA Graph 静态内存图**。

### 死结 3：无法在线动态升降精
一旦把 VIP 搬去隔壁高精度池，如果 5 轮对话之后显存不够了，想把某些词降回低比特，你必须**把数据从贵宾厅搬回普通厅、重排整块内存、重写页表**——线上高并发根本承受不起这种停顿。

---

## 三、我们的破局绝招：“原地叠楼”——所有人死坐原位，VIP 只是脚下多垫一层垫子！

怎么做到**既让 `Q / K / V` 与每个页拥有任意连续精度，又 100% 严守 Token 顺序、0 搬移、0 空洞、0 查表灾难**？

答案就在**列式 INT4 比特平面 + 数学内积的线性可加性**！

**画面：电影院里的 `0, 1, 2, ..., 63` 号观众谁也不许离座！普通观众坐 1 层 `INT4` 坐垫（`P0`），VIP 观众不用去隔壁厅，只在自己原来的座位脚下多垫第 2 层、第 3 层完全一样大小的 `INT4` 加高垫（`P1`, `P2`）！**

具体在硬件和内存里，这由 **3 条极其干净的机制** 闭环实现：

### 机制 1：底座 `P0` 层永远 100% 严格按原位顺序连续排列
* 无论哪一个 Token、无论多重要，它的基础层 `P0`（4-bit）** 永远老老实实躺在原本的第 $j$ 号座位上，一个不缺、零空洞**；
* 物理地址永远是死死的 `base_P0 + j × 64B`，FlashAttention / 因果掩码 / RoPE 顺着 `0, 1, 2, ..., 63` 一路硬件突发 DMA（Coalesced Burst）直接读，**完全不破坏任何顺序！**

### 机制 2：精修层 `P1 / P2` 放在“同位对齐的平行楼层”，算 Attention 时原地线性叠加！
为什么不需要“先拼回 FP16 再算 Attention”？看一眼内积的分配律就豁然开朗了：

```math
K_j = 2^{e_j}\!\left(P0_j + \frac{P1_j}{16} + \frac{P2_j}{256}\right) \implies Q \cdot K_j = \underbrace{Q \cdot P0_j}_{\text{基础楼层}} + \frac{1}{16}\underbrace{(Q \cdot P1_j)}_{\text{同位 2 楼}} + \frac{1}{256}\underbrace{(Q \cdot P2_j)}_{\text{同位 3 楼}}
```

* **核心奇迹**：如果某一整页（64 个 Token）需要 8-bit 精度，这一页只需要在页目录里多挂**一个 `int32` 指针**指向它的同构 **`P1` 平行页**——里面 64 个槽位的顺序和 `P0` **1:1 逐位对齐**！
* 算子把 `P0` 搬进片上 SRAM 算出 $`Q \cdot P0`$ 后，如果目录显示该页挂着 `P1`（不为空），就顺手把同位对齐的 `P1` 搬进来算出 $`Q \cdot P1`$ ，右移 4 位（ $`\div 16`$ ）**原地直接加进 SRAM 累加器**，然后再送进 `Softmax`！
* **零 Token 搬移、零顺序错位、零二次 `log-sum-exp` 合并、零内存碎片！**
* 哪怕细化到单页内只有几个稀疏 VIP Token 需要精修，也只需一张 **64-bit 硬件位图（`uint64_t`）** 原地标出哪几个槽位叠加 `P1`——**谁都没离过座位！**

### 机制 3：全同构 `INT4` 硬件底座，怎么生长出真正的“连续精度”？
把这三层合在一起，你看“连续精度”是怎么自然涌现的：
* **空间维度准连续（步长 $4/N$ ）**：
  * `Q` 保持高精度；
  * `K` 按零魔数闭式误差预算与 Auto-MCKP，让首尾敏感层、Attention Sink 页挂 `P0 + P1`（8-bit），其余挂 `P0`（4-bit）→ 整网平均等效精度可以是 **`4.62 bit`**；
  * `V` 95% 只挂 `P0`（4-bit），仅 5% 顶层关键页挂 `P0 + P1` → 平均等效精度 **`4.20 bit`**；
  * **数学严谨界定**：在固定 $N$ 个等长物理页下，每增加或释放 1 个 `4-bit` 精修页，整网平均位宽变化一个离散步长 $`\Delta b = 4/N`$ ；因此它并非数学上表示“精确任意实数”，而是在 $[4.00, 16.00]$ 区间内以步长 $4/N$ 逼近任意目标连续位宽（ $N$ 越大网格越细密），而显存里每一块物理页全都是清一色固定大小的 `INT4` Slab！
* **时间维度弹性（`O(1)` 零拷贝步进滑动精度）**：
  * 高并发流量瞬间打满显存时，系统无需踢人重算、无需删掉历史词，只要按优先级把冷门页目录里的 `P1` 指针置空并归还内存池——整机等效精度就会以 $4/N$ 步长丝滑地从 **`5.6 bit → 4.8 bit → 4.2 bit → 4.0 bit`** 向下滑动，**全程不挪动 1 个 Token、不打乱任何 Attention 位置顺序！**

---

## 四、一句话收尾（和量化专家对话的终极破题）

前人做混合精度之所以“抽出来容易、放回去灾难”，是因为他们把**不同精度的 Token 拆进了物理上分离的不同房间**，破坏了 Attention 赖以生存的严格顺序与定长寻址；

而我们的**列式 INT4 比特平面 + 同位平行楼层（In-Place Bit-Plane Stacking）**，让所有 Token 永远死守原位 `0..N-1`：
* **横向看**：永远是 100% 规整连续、顺序严丝合缝的 `INT4` 定长页；
* **纵向看**：`Q`、`K`、`V`、每一层、每一页都可以按误差预算独立叠 1 层、2 层、3 层……自由滑出任意连续等效比特宽，且在显存紧张时 `O(1)` 原地抽掉高层垫子、绝不删词！

* **论文（arXiv:2612.34098）**：https://arxiv.org/abs/2612.34098
* **开源仓库（含列式同构 Slab 内存池与 30 秒复现代码）**：https://github.com/z2512690268/allint4_kit
* **浏览器在线演示**：https://z2512690268.github.io/allint4-live-demo/

<!-- SERIES_FOOTER_START -->
---

⬅️ 上一篇：[第 5 篇 · 大模型的 Q、K、V 究竟怎么被 INT4 化的...](05_qkv_int4_vs_fractional_bits.md) | 📚 [返回 26 篇总目录](README.md) | ➡️ 下一篇：[第 7 篇 · 模型「结构」本身怎么被 INT4 化？消融完备了...](07_pure_integer_architecture_and_ablation.md)
<!-- SERIES_FOOTER_END -->
