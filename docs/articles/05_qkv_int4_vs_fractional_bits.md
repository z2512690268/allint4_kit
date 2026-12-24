# 【INT4 统一计算系列 · 第 5 篇】大模型的 Q、K、V 究竟怎么被 INT4 化的？为什么前人做过 3-bit 甚至 2.5-bit 小数比特，却没做出我们的效果？

<!-- SERIES_NAV_START -->
> **📚 [INT4 统一计算 26 篇全集总目录](README.md)** · [论文 arXiv:2612.34098](https://arxiv.org/abs/2612.34098) · [开源仓库](../../README.md) · [在线演示](https://z2512690268.github.io/allint4-live-demo/)  
> **快速跳转**：[第1篇](01_columnar_int4_bitplanes.md) · [第2篇](02_universal_functions_on_int4.md) · [第3篇](03_zero_magic_closed_form_ldexp.md) · [第4篇](04_silicon_1350gbs_and_64gpu_196k.md) · **第5篇(本篇)** · [第6篇](06_continuous_precision_and_attention_order.md) · [第7篇](07_pure_integer_architecture_and_ablation.md) · [第8篇](08_how_ucmc_omega_was_discovered.md) · [第9篇](09_ucmc_omega_properties_and_scaling.md) · [第10篇](10_lossless_compression_limit_and_two_optima.md) · [第11篇](11_bitplane_networking_vs_tcp_udp.md) · [第12篇](12_hpc_super_fp64_and_fp128.md) · [第13篇](13_vector_database_bitplane_ann.md) · [第14篇](14_3d_graphics_bitplane_3dgs.md) · [第15篇](15_virtual_reality_bitplane_vr.md) · [第16篇](16_cryptography_zerofloat_zkml.md) · [第17篇](17_os_storage_vmm_and_deterministic_audit.md) · [第18篇](18_hardware_rtl_dma_and_precision_types.md) · [第19篇](19_world_models_and_jepa.md) · [第20篇](20_surprise_gating_and_rl_policy.md) · [第21篇](21_why_int4_beats_fp4_int3_int6_and_fft.md) · [第22篇](22_zero_float_optimizer_and_e8m0_underflow.md) · [第23篇](23_intelligence_density_and_shannon_fact_ceiling.md) · [第24篇](24_zero_training_structural_absorption_and_shared_vocab.md) · [第25篇](25_collectives_rmt_rescue_and_mckp_convex_hull.md) · [第26篇](26_honest_negative_results_and_engineering_boundaries.md)  
> ⬅️ 上一篇：[第 4 篇 · 从理论到真机：裸机无损解包打到 `1.35 TB...](04_silicon_1350gbs_and_64gpu_196k.md) | 📚 [返回 26 篇总目录](README.md) | ➡️ 下一篇：[第 6 篇 · “连续精度量化”究竟是怎么做到的？前人把重要 T...](06_continuous_precision_and_attention_order.md)
<!-- SERIES_NAV_END -->

---

和做大模型量化的同行聊起 INT4 时，几乎每个人都会问出一个极其尖锐的问题：

> “其实量化圈早就有人做过 3-bit、2-bit，甚至 2.5-bit、3.2-bit 带小数点的混合/矢量量化了（比如 KIVI、KVQuant、QuIP#、AQLM）。你们同样是低比特，凭什么你们对 `Q / K / V` 的 INT4 化能做到既不掉点、又能跑出接近 TB/s 的裸机吞吐？”

这篇就把 `Q / K / V` 拆开，把**前人撞死的 4 堵硬墙**和**我们的底层破局思路**一次讲透。

---

## 一、先认清性格：`Q`、`K`、`V` 在 Attention 里脾气完全不同

在核心公式 $`\text{Softmax}\!\left(\frac{Q K^\top}{\sqrt{d}}\right) V`$ 中，这三个张量的数值脾气天差地别：

1. **`K`（Key · 检索钥匙）—— 脾气最怪的“尖刺刺猬”**
   * **数值脾气**：`K` 存在强烈的**固定通道离群值**——无论输入什么词，总有固定几个通道的幅值是其他通道的 **10×–50×**；
   * **致命弱点**：`K` 位于 `Softmax` 的 **`exp(...)` 内部**！指数函数会把误差**指数级放大**——只要 `K` 量歪一点点，注意力权重排序就会洗牌，长上下文“大海捞针”直接失忆，多轮代码/推理任务直接陷入死循环。
2. **`V`（Value · 装内容的货箱）—— 相对温和但怕“单点污染”**
   * **数值脾气**：`V` 跨通道相对平滑，没有固定的尖刺通道；但不同 **Token 之间** 的幅值差异很大（例如开头的 Attention Sink 锚点词与普通词）；
   * **相对宽容**：`V` 位于 `Softmax` 外部，只做线性加权平均 $`\sum_j p_j V_j`$ ，微小的对称噪声容易相互抵消。
3. **`Q`（Query · 当前提问探针）—— 动态现算、最怕“和 K 对不齐”**
   * **数值脾气**：`Q` 不进入 KV Cache（每个新 Token 现场计算），但它与 `K` 一样存在 **25× 通道尖刺**，且必须直接和量化后的 `K` 做内积；
   * **核心约束**：你为了拯救 `K` 对 `K` 施加的任何变换，都必须能无损地将**精确逆变换**配对施加到 `Q` 上，否则 $`Q K^\top`$ 直接错位。

---

## 二、前人做 3-bit / 2.5-bit 小数比特，到底卡在了哪 4 堵墙上？

前辈们的算法创意都非常精彩，但落地到真实长上下文与高并发芯片时，普遍撞死在以下 4 堵硬墙上：

### 墙 #1：一刀切的“不可逆精度悬崖”
无论是 3-bit、2-bit 还是 2.5-bit，本质上都是**破坏性有损压缩**——量化落盘的那一瞬间，低位信息就被永久扔进了垃圾桶。
* 在短文本困惑度（PPL）上看起来只差 `0.05`，但一旦进入 **32K–196K 长程多轮推理、代码生成或大海捞针**，哪怕只有 1% 的关键 Token 或首尾敏感层发生失真，准确率就会断崖式崩塌；
* 更致命的是：**位宽在压缩时就焊死了**，运行时即便发现某个 Token 或某一层极度关键，也无法原地升精。

### 墙 #2：为迁就 `K/V` 脾气，造出“硬件噩梦级”异构布局
* **KIVI（2-bit）**：为了躲开 `K` 的固定通道尖刺，被迫把 `K` 按**序列方向（per-channel）** 量化、把 `V` 按**通道方向（per-token）** 量化——`K` 和 `V` 布局完全正交反着来，新到的 Token 凑不够一个量化块，还得挂一块笨重的 FP16 残差缓冲池，算子极难融合；
* **KVQuant / QuIP# / 2.5-bit 小数比特**：为了把有损误差抠回来，引入了**非均匀敏感度码本、稀疏离群补丁表（CSR）、E8 晶格矢量查表**——论文压缩比漂亮，但一上真实 GPU/AI 芯片，**不规则查表和随机稀疏访存直接打废 SIMD 与 Tensor Core，实际推理速度甚至慢于 FP16/INT8！**

### 墙 #3：RoPE 旋转位置编码打架
现代大模型在算出 `Q` 和 `K` 之后要过 **RoPE 旋转位置编码**（不同 Token 位置的旋转角度不同）。很多前人方案在 RoPE 之前做通道平滑，结果一过 RoPE 角度旋转，原本对齐的通道尖刺又被打散重混，长上下文精度直接掉链子。

### 墙 #4：高并发显存吃紧时，只能“删词失忆”或“踢出请求”
传统固定位宽的 KV Cache 在高并发把显存打满时，服务引擎只有两种粗暴选择：要么把正在运行的请求整个抢占踢出重算（吞吐暴跌），要么永久丢弃早期历史 Token（模型彻底失忆）。

---

## 三、我们对 `Q / K / V` 到底做了什么，一次性打穿这 4 堵墙？

我们的思路完全反过来：**不再在“破坏性有损压缩”里卷花哨的小数比特码本，而是把内存与算子 100% 锁死为最规整的同构 `INT4` 比特平面，把精度做成可弹性伸缩的连续谱！**

### 操作 1：对 `Q` 和 `K` —— **RoPE 后同步正交哈达玛旋转（ $`H_{128}`$ ） + 同构双层 INT4 比特平面**
* **怎么彻底杀掉 `Q` 和 `K` 的 25× 通道尖刺？**  
  在 **RoPE 之后**，对 `Q` 和 `K` 同步右乘同一个正交哈达玛矩阵 $`H_{128}`$（硬件实现只需纯加减法，**0 次乘法**）：

```math
Q' = Q H, \qquad K' = K H \implies Q' (K')^\top = Q \underbrace{(H H^\top)}_{= I} K^\top = Q K^\top
```

  1. **数学上 100% 严格等价**（正交矩阵满足 $`H H^\top = I`$ ），且施加在 RoPE 之后，**绝不和位置编码打架**；
  2. **物理效果**：把集中在 2–3 个通道上的 **25× 极端尖刺，像擀面杖一样均匀摊平到全部 128 个通道里**；
  3. **硬件统一红利**：尖刺一摊平，`K` 再也不用像 KIVI 那样搞反人类的 per-channel 缓冲池——**`K` 和 `V` 彻底统一成完全规整的 per-token 块（`D = 128`）！**
* **怎么根除 3-bit 的“不可逆精度悬崖”？**  
  套用我们的**列式平衡 INT4 比特平面**：
  * 普通远场/冗余 Token 只保留 **`P0`（4-bit 主平面）**；
  * 对 Attention Sink（开头锚点词）、高注意力关键词以及 Auto-MCKP 自动识别出的敏感边界层（如首尾关键层），额外保留同尺寸的 **`P1`（第 2 层 INT4 精修平面，误差立刻再收紧 `16×` 达到 8-bit 级）**！

### 操作 2：对 `V` —— **Per-Token 对称列式 INT4 Slab + `O(1)` 不删词弹性降级**
* `V` 本身跨通道平滑，直接按每个 Token（`D = 128`）编为规整的 **INT4 Bit-Plane**（`256 B` BF16 → `64 B` INT4 + `4 B` FP32 scale = **`3.76×` 压缩**）；
* **彻底打破墙 #4（不删词、不重算的弹性内存池）**：  
  因为 `K` 和 `V` 的 `P0` 主平面与 `P1` 精修平面在显存里**全部是完全相同尺寸的定长 INT4 内存页（Slab）**，当高并发流量瞬间把显存推到红线时：
  * 既不需要踢出用户请求重算，也不需要删除任何历史 Token；
  * 只需要 **`O(1)` 修改页表指针，把冷门 Token 的 `P1` 精修页释放回池子、保留 `P0` 4-bit 骨架**——上下文一字不丢，显存瞬间腾出近一半！

---

## 四、硬件实测对比与坦诚的落地进度

把非规整码本彻底换掉、全换成规整列式 INT4 比特平面后，硬件直接给足了回报：

* **裸机 KV 编解码带宽（国产 96 GB AI 芯片单卡实测）**：
  * `S = 32,768` (`B=1, H=8, D=128`)：**Pack `169.6 us`（`500.7 GB/s`，`9.8×` vs Eager）/ Unpack `98.7 us`（`860.7 GB/s`，解包 `BIT_DIFF = 0 / 3,355 万元素`）**，显存压 **`3.76×` vs BF16**（`1.94×` vs INT8）；
* **列式同构 KV 内存池基准**：显存压 **`3.53×`**（`290 MiB vs 1,024 MiB`），实测支持 `O(1)` 零拷贝页回收；
* **25× 离群激活压测（`Q/K/O` 投影 `M=1`）**：裸机融合 `W4A16` 相对 L2 误差仅 **`0.00167`（`cos = 0.999999`）**，比传统 `W4A8`（`0.0366–0.0534`）误差直降 **`21.7× – 32.0×`**！

> **坦诚落地边界**：在现役推理引擎上，全模型权重 `AllINT4`（含 `shared + attn` 与首尾敏感层保护）已经直接在线上高并发稳定运行；而对于采用闭源 C++ MLA Attention 算子的特定线上模型，原生 `INT4 KV` 的热循环融合仍需要把我们已验通的 `860.7 GB/s` 裸机 KV 编解码核接入 C++ Attention 内核——这也是我们下一阶段打通“权重 + KV 全栈 INT4 并发再翻倍”的明确工程路径。

---

## 一句话总结

前人做 3-bit / 2.5-bit 小数比特，是在**有损压缩的旧框子里用复杂码本和稀疏表硬抠精度**，代价是丢了硬件规整性、也丢了精度弹性；  
而我们做的是**“硬件极致同构（100% 规整 INT4 比特平面 + RoPE 后正交摊平 $`H_{128}`$ ） + 精度弹性伸缩（`P0 / P1` 同构 Slab 按需提精与 `O(1)` 无删词降级）”**——这正是同样叫低比特、实际效果和硬件吞吐却拉开代差的核心原因。

* **论文（arXiv:2612.34098）**：https://arxiv.org/abs/2612.34098
* **开源仓库（30 秒零 GPU 复现）**：https://github.com/z2512690268/allint4_kit
* **浏览器在线演示**：https://z2512690268.github.io/allint4-live-demo/

<!-- SERIES_FOOTER_START -->
---

⬅️ 上一篇：[第 4 篇 · 从理论到真机：裸机无损解包打到 `1.35 TB...](04_silicon_1350gbs_and_64gpu_196k.md) | 📚 [返回 26 篇总目录](README.md) | ➡️ 下一篇：[第 6 篇 · “连续精度量化”究竟是怎么做到的？前人把重要 T...](06_continuous_precision_and_attention_order.md)
<!-- SERIES_FOOTER_END -->
