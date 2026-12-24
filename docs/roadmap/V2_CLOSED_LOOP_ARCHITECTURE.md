# AllINT4 路线图 · V2（全栈终极闭环架构 · 第一性原理重构版）

> [⬅️ 返回双版本路线图入口](README.md) · [🏛️ 对比 V1 创世初版](V1_INITIAL_RELEASE.md) · [📊 全栈统一数据总账](../MASTER_DATA_LEDGER.md) · [📖 27 篇全栈科普全集](../articles/README.md) · [📄 论文 v3.0](../paper/AllINT4_Grand_Unified_Monograph_v3.pdf) · [arXiv:2612.34098v3](https://arxiv.org/abs/2612.34098) · [Zenodo v3.0](https://doi.org/10.5281/zenodo.25569629)

---

## 一、V2 的核心重构哲学：不再给旧世界打补丁，而是用单一公理闭合整个计算栈

回顾 [V1 创世初版](V1_INITIAL_RELEASE.md)，当时我们把推理、训练、超算、Demo 分别放进了四块拼图里；可一路推演并踩穿几十个真实硬件与数学反例后，我们看清了一个更震撼的事实：

> **所有早期看起来“稀奇古怪、各写各的”复杂补丁公式，全是因为旧计算栈建立在「行主序 IEEE-754 浮点」这块错误地基上。**
> **一旦把最底层的数字表示旋转 90°——换成「列式平衡 Radix-16 `INT4` 比特平面 + 纯整数 `E8M0` 指数 + 零乘法 $`H_{128}`$ 正交旋转 + `Q32 int64` 确定性累加」——从芯片晶体管、操作系统、网络传输、向量检索、3D/VR、零知识证明、超算 `FP64/FP128` 到千亿大模型训练与推理，全部坍缩成同一座严丝合缝的 6 层闭环大厦！**

```mermaid
flowchart TD
    L0["Layer 0 · 数学地基公理 (Why INT4 & Margin-Density Flip Law)<br/>Prop 4-FP4 鸽笼 | Thm 1B 比特税 | Thm 4-Gen 7nm相图 | Thm 7-Exact | Margin-Density Flip Law & b*(M,ε) | U3-RMT | U7-MCKP"]
    L1["Layer 1 · 统一列式表示与裸机融合核 (One Representation, Zero Conversion)<br/>列式 Radix-16 P0..P13 | E8M0 移位指数 | ldexp 零误差均衡 | τ*(K) | 1.05-1.66 TB/s 512-bit SIMD 大一统核"]
    L2["Layer 2 · AI 生产级推理、千亿训练、原生架构与智能相变实证<br/>8卡 349题生产第1 (5.1036 / 3.67h) | 64卡 196K 25/25步存331GB | OrthFisherE8M0 | 674K MMLU+2638 GSM8K盲测 | UCMC-Ω 64.77B"]
    L3["Layer 3 · 十大跨界计算机系统 (One Primitive Replaces Ten Silos)<br/>超算FP64/128 | BitPlane-ANN | 3DGS | 120Hz VR | ZKML/FHE | OS/VMM/Audit | PET网络/集合通信 | 世界模型与RL"]
    L4["Layer 4 · 零浮点芯片 RTL、内存控制器与依赖精度类型系统<br/>rtl_ucmc_npu (0 FPU/SFU, 7.859x TOPS/mm2) | BitPlane-DMA (584.7MHz, 3.347x HBM3e sim) | BitPlane-Type (105K 0违规)"]
    L5["Layer 5 · 诚实负结果闭环与开放验证生态<br/>Mode 1 vs Mode 2 严格解耦 | E_top^act 证伪 | 4大反例+4堵物理墙 | arXiv v3 + Zenodo v3 | 27篇科普 | 30秒本地验真"]

    L0 --> L1
    L1 --> L2
    L1 --> L3
    L2 --> L4
    L3 --> L4
    L4 --> L5
    L5 -. "反例驱动公理收紧与工程边界标定" .-> L0
```

---

## 二、六层全栈闭环逐层拆解（每一层均可一键验真、环环相扣）

### Layer 0 · 数学地基公理层：把“为什么偏偏是 `INT4`”彻底证死
所有上层工程都不再依赖拍脑袋调参或经验魔数，而是严格锁死在 10 组经 **14 万+ 次对抗/精确有理数检验 `0` 违规** 的闭式定理上（完整统计见 [数据总账 §1](../MASTER_DATA_LEDGER.md#一理论定理与对抗验真总账layer-0)）：
1. **唯一底层位宽铁三角**：
   * `Proposition 4-FP4`（鸽笼不可能定理）：`FP4_E2M1` 因 `-0` 浪费 1 码点，仅 15 值（ $`15^2 = 225 < 256`$ ），任何进制下 2 片必漏 `≥ 77` 个 `INT8` 值，精确 `INT8` 至少需 3 片：直接外积需 9 次 MAC（ASAP7 7nm 实测 $`p_8 > \mathbf{3.61\%}`$ 即被 `INT4` 反杀，`1.935×`）；即便动用 Karatsuba 双线性 6 乘积重编码（附带定制码表 + 18 次移位加减），纯 6 MAC 能耗 `139.56 fJ` 仍比 `INT4` 4 MAC (`108.20 fJ`) 差 `1.29×`。
   * `Theorem 1B`（波峰因子比特税定律）：高码率连续分布近似下，全局 SQNR 等效位宽差 $`\Delta b_{\mathrm{crest}} \approx \log_2(\rho_{\mathrm{rms}}(Q_2 Z)/\rho_{\mathrm{rms}}(Q_1 Z))`$ ，定量揭穿未旋转 `INT6` 胜出的假象（未旋转激活最坏层 p95 自带 `+1.94~+1.99 bit` 坐标系税）；经零乘法 $`H_{128}`$ 旋转清税后 `INT4` 在 `Qwen3-8B` 点估计反杀 `INT6` 与 `FP4`，而 `W3A3` 在该旋转 RTN 方案下两款 8B 模型均大幅恶化（`+1,100%~3,268%`）。
   * `Theorem 4-Gen`（双工艺全单形相图）：7nm ASAP7（ $`\gamma=0.4935`$ ）与 45nm Nangate（ $`\gamma=0.4055`$ ）20,000 次精确 `Fraction` 验证 `0` 违规。
2. **精度、防溢出与分配闭式公理**：
   * `Theorem 7-Exact` & `U4-Exact`：用精确充要条件 $`\sum_{Q_g>0} Q_g \le 2^{63}-1 \;\land\; \sum_{Q_g<0} Q_g \ge -2^{63}`$ （对称充分界 $`\sum \lvert Q_g \rvert \le 2^{63}-1`$ ）与 $`64 K (d+1) \le 2^{63}-1`$ 彻底堵死 `(u, -u, u)` 减法前缀溢出，保证任意并行拓扑与跨厂商硬件 `0` 比特漂移。
   * `Theorem U3-CH` & `U3-RMT`：用 Matrix Bernstein 不等式与底层无偏随机舍入（SR），在 $n=4096$ 上省出 `1.5` 整片深度，并在 `20/20` 次恶意秩-1 对抗矩阵中把误差谱范数暴砍 `7.78×–21.81×` 全数救活。
   * `Theorem U6-Burst`（紧 Bernoulli 相关丢包界 + KKT 注水）、`Theorem U7-MCKP`（下凸包约简：全模型 `Qwen3-4B` `497,664` 通道挖出 `1.5434%` 违背与 `1.3674%` 跳级通道，单层 `9,728` 通道预算 0.5 间隙上界 `0.019588%`）、`Theorem U8-Row`（`89.1M` 真实注意力行 `0` 违规）。

   * **Margin-Density Flip Law & 临界位宽相变理论 $`b^*(M,\epsilon)`$（2026-12-23 新增）**：严格区分 Mode 1（Q32 零计算漂移标尺）与 Mode 2（有损压缩表示误差），从第一性原理导出零自由参数翻转定律 $`F_{\text{corr}}(M,b) = \rho_{\text{tie}}\sqrt{\frac{2}{\pi\overline{G}}}\,p_\Delta(0^+)\,\overline{\mathrm{KL}}_{\mathrm{ABCD}}^{1/2}`$ 与三分离临界位宽 $`b^*_{\text{acc}} < b^*_{\text{McNemar}} < b^*_{\text{flip}}`$ ；在 **6 模型 × 14,042 题全集 MMLU × 7 档精度（共 674,016 次盲测）** 上实现 **6/6 模型 $`R^2_{\log} = 0.9971\text{--}0.9997`$**、4 个锐利模型零自由参数 $`R^2 = 0.937\text{--}0.995`$ 、难度排序 Spearman $`\rho = 1.000`$ ，并在 **2,638 题全集 GSM8K** 上配对验证单切片 T1 真实掉点（`-1.74~-1.90 pp`）vs 双切片 T2 统计等价（[第 27 篇](../articles/27_margin_density_flip_law_and_bstar_phase_transition.md)）。

* 📖 对应深度精读：[第 1 篇](../articles/01_columnar_int4_bitplanes.md) · [第 2 篇](../articles/02_universal_functions_on_int4.md) · [第 3 篇](../articles/03_zero_magic_closed_form_ldexp.md) · [第 21 篇](../articles/21_why_int4_beats_fp4_int3_int6_and_fft.md) · [第 25 篇](../articles/25_collectives_rmt_rescue_and_mckp_convex_hull.md) · [第 27 篇](../articles/27_margin_density_flip_law_and_bstar_phase_transition.md)

---

### Layer 1 · 统一列式表示与裸机融合算子层：从理论省带宽到真机打穿 `1.66 TB/s`
把所有数据（大模型权重/KV、优化器动量、超算双精度矩阵、向量索引、3D 高斯、网络包）全部统一到**列式平衡 Radix-16 `INT4` 比特平面**（高位 $[-8, 7]$ + 精修位 $[0, 15]$ + `E8M0` 纯移位指数），并在国产 96 GB 加速器（某国产芯片）上手写完成**512-bit SIMD 大一统裸机融合核**（`v16u32/v16f32` + 256 KB 共享内存 + 64 核硬件栅栏 `sync_group`，且被测 `4/4` 组 `M=1/M=32` 投影配置通过 `CUDAGraph` 零误差回放）：
* **无损多平面解包**：含 179K 重尾逃逸 **`1,046.8 GB/s`**（`0.898 ms`，比 Eager 快 **`46.96×`** / 比标量核快 **`4.71×`**），零逃逸峰值 **`1,338.7 GB/s`**（`0.702 ms`，**`~60×`** / **`6.02×`**，`BIT_DIFF = 0 / 268M`）；125B 48 层激活专家批解包 **`2.83 ms`（`833.3×`）**；
* **零副本 `W4 → W8` 原地解包**：**`1,227 – 1,658 GB/s`**（`BIT_DIFF = 0`），8 卡净省 **`27.4 GiB`** 冗余显存；
* **裸机融合 `W4A16` Decode GEMV（`M=1`）**：比 BF16/W8A8 快 **`1.42× – 2.07×`**，25× 离群激活下误差暴降 **`21.7× – 32.0×`**（`cos = 0.999999`）；
* **Bit-Plane INT4 KV 编解码**：Pack **`500.7 GB/s`** / Unpack **`860.7 GB/s`**（`BIT_DIFF = 0 / 33.55M`，`3.76×` 压缩）。

* 📖 对应深度精读：[第 4 篇](../articles/04_silicon_1350gbs_and_64gpu_196k.md) · [第 5 篇](../articles/05_qkv_int4_vs_fractional_bits.md) · [第 6 篇](../articles/06_continuous_precision_and_attention_order.md) · [移植指南](../PORTING_GUIDE.zh-CN.md)

---

### Layer 2 · AI 大模型全链路闭环层：生产推理、千亿长文训练、原生架构与智能密度
这一层把大模型的**存量改造（零训练）、千亿训练、生产高并发推理、原生下一代架构与信息论定律**彻底打穿（全部数据见 [数据总账 §3–§7](../MASTER_DATA_LEDGER.md)）：
1. **生产级 8 卡 125B 高并发推理（`c=32`，349 题长思考基准）**：
   * 均分 **`5.1036`**（配对 `5.1603 vs 参考 GPU 4.9826`）、有分及格率 **`60.52%`**、高分率 `>=6` **`38.51%`**、全集绝对及格率 **`53.58%`**——**全部四项质量核心指标创历史第 1**，且等效纯净总耗时 **`3.67 h`**（比传统 某国产芯片 W4A8 基线快 **`1.39×`**、净省 `1.41` 小时，287 题补跑全程 `0` OOM）。
2. **64 卡 125B 完整 `196K` 长上下文训练与零浮点优化器**：
   * **64 卡 `CP=16, 196K, GBS=128`（25/25 步收官 + 落盘 `331 GB` 完整 HF 权重；目标上限 `196,608` tokens，25 步归档有效打包长度 `189,200–196,200` tokens）**：单卡 `allocated = 21.55 GB` 全程零涨水（比官方 BF16 每卡省 **`10.92 GB`**、全集群省 **`699 GB`**），干净冲穿 BF16 在 Step 3 `93.5 GiB` 的 OOM 悬崖，且前两步同配对 LM Loss 严格更低（`-3.74% / -3.56%`）。
   * **零浮点优化器 `OrthFisherE8M0SRAdamW`**：彻底排掉 `4,185×` FP16 下溢大坑，状态压缩 **`3.94×`**（`0` 浮点张量，单卡省 `12.02 GB`），在 64 卡 125B SFT 中同 `lr=1e-5` **更新后 `19/19` 步 Loss 全胜原生 BF16 AdamW（`-4.9%`）且总耗时再快 `91.9 s`**。
3. **存量模型零训练无损换壳（`Theorem S10`）与极限压缩（`Theorem S11`）**：
   * 阻尼共形谐波核 $`\mathcal{K}(\Delta t) = e^{(-\lambda+i\theta)\Delta t}`$ 在真实 `Qwen3-8B` 3 个抽检层（L0/18/35）上零训练吸收达到 **`cosine = 1.000000`**（`rel_l2 = 6.21e-7~1.27e-6`，三层均有非零数值差 `max_abs = 1.91e-6 / 3.43e-5 / 0.01123`，L35 超 `1e-4` 容差故 `all_layers_bit_exact_pass = false`），叠加 `UCMC-CleanEngine` 在 `Qwen3-8B` 目标 `4K/16K/32K`（归档实测 `3844/15438/30925` tokens）实现 **总显存账面稳在 `7.13 GB`**（归档历史窄 scale 口径 KV 恒定 `45.84 MB`：`11.8×/47.4×/94.9×`，当前 FP32 scale 代码缓存体为 `46.125 MiB` + 辅助状态；NIAH `3/3 PASS`；`Llama-3.1-8B` 亦 `3/3 PASS`，而 `Qwen2.5-7B-Instruct` 为 `0/3` 负结果）；共享 Radix-16 词表零训练砍半 `1.97×`。
   * `24` 个物理导出模型实省 **`2.48 TB`**（总压缩 `2.31×`；`25` 模型熵估算全库无损香农下界 `1.286×`），8 公开模型 H20 实测 `c=32` 提速 `1.40×–1.96×`、显存 `-39.1% ~ -62.3%`、能耗降 `-9.2% ~ -49.7%`、`70B` 单卡 96 GB 解锁。
4. **原生纯整数架构 `UCMC-Ω v2` 与智能密度定律（`Theorem S9`）**：
   * 彻底删除 `RMSNorm / RoPE / SwiGLU / ViT / BPE`，严格因果零泄露（`0.000000000000`），实机打通 **`309M → 1.03B → 6.48B → 64.77B`（64 卡全 240 层 `100.0%` 纯整数、`0.0%` BF16 回退、`val_bpb` 低 `5.42×`）**。
   * 审计 **16 个真实模型（`0.8B–358B`，含 2 款 某国产芯片 W8A8 `328B/358B`）** 得经验反幂律 AllINT4 $`\gamma = 0.8929`$ （ $`R^2 = 0.9831`$ ）/ 基线 $`\gamma = 0.7852`$ （ $`R^2 = 0.9449`$ ），其中 **14 款 H20 子集（`0.8B–35B`）** 为 AllINT4 $`\gamma = 0.8874`$ （ $`R^2 = 0.9629`$ ）/ 基线 $`\gamma = 0.8932`$ （ $`R^2 = 0.9301`$ ）（含 $S(N)/(bN)$ 固有分母标度结构）：冷事实死守香农 `≤ 1.0 bit/bit`（实测 `0.046–0.334`），算法核轰穿至 **`8.63–13.54 bit/bit`**，稀疏解耦激发 **`10.21×`（MoE）/ `126.5×`（UCMC）** 智能密度跃升！

* 📖 对应深度精读：[第 7–10 篇](../articles/07_pure_integer_architecture_and_ablation.md) · [第 20 篇](../articles/20_surprise_gating_and_rl_policy.md) · [第 22–24 篇](../articles/22_zero_float_optimizer_and_e8m0_underflow.md)

---

### Layer 3 · 十大跨界计算机系统层：同一原语打通 10 座垂直孤岛
不再为每个领域发明一套割裂编码，全部直接运行在同一列式 INT4 比特平面与 `Q32 int64` 底座之上（详表见 [数据总账 §8](../MASTER_DATA_LEDGER.md#八全栈十大跨界领域与硬件-rtl-总表layer-3--layer-4)）：
* **科学计算（HPC）**：无原生 FP64 芯片 某国产芯片 在 `N=8192` 跑出 **`1.753 TFLOPS` Staged / `0.025 TFLOPS` E2E** 真 FP64（Staged 口径 H20 原生 `2.95×`；`S=9` `block8x8_bit_mismatches=5`）与 `N=4096` **`0.415 TFLOPS` Staged / `0.006` E2E** FP128（`0/524,288` 测于 `N=512` `256` 切片），跨厂商 H20 == 某国产芯片 `SHA-256` 100% 逐比特一致（[第 12 篇](../articles/12_hpc_super_fp64_and_fp128.md)）。
* **向量数据库（`BitPlane-ANN`）**：`3,000 万` 次精确检测 `0` 误杀、C++ SIMD GIST-1M 对比 `FP32_Flat_CPP` 实测 R1 8 线程快 **`7.35×`**（R3 8 线程 `5.355×`）、`O(1)` 零拷贝降级快 `731,275×`（[第 13 篇](../articles/13_vector_database_bitplane_ann.md)）。
* **3D 图形与空间计算（`BitPlane-3DGS` & `BitPlane-VR`）**：210 万高斯图元 H20 总显存压 **`7.47×`**（CUDA allocated `7.53×`）、`253 µs` LoD；眼动注视点 H20 双目解包 **`p99=7.15 ms < 8.33 ms`**（随时截断调度仿真 `120 Hz` 5× 突发 `0.00%` 丢帧；未融合 PyTorch E2E 105 万图元 `141.04 ms`）、30% 丢包黑屏仅 **`1.25%`（相对近等冗余分层 EEP `23.25%` [242 vs 243 包] 点估计比值低 `18.6×`）**、跨端万帧零漂移同步带宽降 **`69.33×`**（[第 14 篇](../articles/14_3d_graphics_bitplane_3dgs.md) · [第 15 篇](../articles/15_virtual_reality_bitplane_vr.md)）。
* **密码学（`ZeroFloat-ZKML`）**：BN254 有限域 `0` 逼近误差、归档 `benchmark_summary.json` R1CS 约束少 **`6.00×`**（`19,236 vs 115,348`；早期配置 `6.35×`）、Plonkish 查表缩 **`52.2×`**（早期配置 `37.3×`）、FHE 深度暴降 **`9.33×`**（[第 16 篇](../articles/16_cryptography_zerofloat_zkml.md)）。
* **操作系统与监管审计（`BitPlane-Store` + `Q32-Runtime`）**：4× H20 冷启快 **`7.36×`**、CUDA VMM `16 ms` 零拷贝回收 **`66.3%`** HBM、四维 `0`-bit 漂移 + 纯 CPU==GPU 监管审计（[第 17 篇](../articles/17_os_storage_vmm_and_deterministic_audit.md)）。
* **网络与集群集合通信（`BitPlane-PET` + `BitPlane-Comm`）**：`GF(256)` 35% 丢包 `0` 误差、30% 丢包黑屏降 `18.6×`（点估计比值）；真机免反量化 `INT8` EP All-to-All 提速 **`1.68×`**、无溢出 `E8M0` `ReduceScatter` 及渐进 Checkpoint 线性层线速流量降 **`3.879×`**（全模型 `3.034×`；注：实测含重建 E2E TTFT 为 `0.943×` netregime / `0.266×` NVLink）（[第 11 篇](../articles/11_bitplane_networking_vs_tcp_udp.md) · [第 25 篇](../articles/25_collectives_rmt_rescue_and_mckp_convex_hull.md)）。
* **具身智能、世界模型（JEPA）与强化学习（RL/GRPO）**：潜空间 `P0/P1` 多尺度预测 + `Q32` 千步零漂移 + `458,760` 次零误差进位降级（[第 19 篇](../articles/19_world_models_and_jepa.md) · [第 20 篇](../articles/20_surprise_gating_and_rl_policy.md)）。

---

### Layer 4 · 软件到硅片（Hardware RTL & Formal Types）：把 FPU / SFU 从芯片上彻底删掉
* **原生零浮点芯片 RTL（`hardware/rtl_ucmc_npu/`，6 模块，双工艺 Yosys+ABC 综合，`dual_pdk_synthesis.json`）**：**`0` FPU / `0` SFU**，ASAP7 7nm 核心面积 **`-14.24%`**、主频 **`1.685×`**（`364.3 vs 216.2 MHz`）、单 MAC 面积小 **`4.664×`**、峰值 **`7.859× TOPS/mm²`** / **`4.938× TOPS/W`**（Sky130：`9.172×` / `6.067×`），计入多切片与 HBM3 后 64×64 `309M` 训练等面积吞吐 **`2.207×`**、总能耗降 **`1.212×`**（5 档负载 `1.221×–3.132×` / `1.164×–2.899×`），`8/8` 门级网表 `0` 误差。
* **槽式内存控制器（`hardware/rtl_bitplane_dma/`，8 模块）**：ASAP7 7nm 集成顶层 **`584.7 MHz`**、SRAM 目录 **`1.66%`（`17/1024`，计入页表 `1.71%`）**；HBM3e 周期精确仿真 `Qwen2.5_eps0.22` **`3.347×`**（`96.02%` 行命中、`8` 次 BG 停顿；10 档 `precision_mix_sweep` 覆盖 `1.341×–4.067×`，7/10 档存在非零 BG 停顿）。
* **依赖精度类型系统（`BitPlane-Type`）**：`105,000` 次对抗校验 `0` 违规，静态拦截 **`5,788`** 次溢出与 `524/524` 伪证明（[第 18 篇](../articles/18_hardware_rtl_dma_and_precision_types.md)）。

---

### Layer 5 · 诚实负结果闭环与开放知识生态
V2 把**所有翻车、反例、物理墙与验证级别边界**正式提升为架构的一等公民（[第 26 篇 · 终篇坦白局](../articles/26_honest_negative_results_and_engineering_boundaries.md) 与 [数据总账 §9](../MASTER_DATA_LEDGER.md#九诚实负结果数学反例与物理适用边界总表layer-5)）：
* 严格区分 **🟢 真实硅片实测** vs **🟡 门级标准单元综合** vs **🔵 数学穷举与仿真**；
* 完整公开 4 大数学反例与 4 堵硬核物理墙（含 Hopper `27B c=32 = 0.81×` 算力墙、默认 BF16 `0/4` 自漂移、厂商 BLAS `11.5%` 反向 `dW` 遗留、XPU `0.90→0.82` 显存碎片排雷）；
* **全公开知识与复现闭环**：
  * 论文：[AllINT4_Grand_Unified_Monograph_v3.pdf](../paper/AllINT4_Grand_Unified_Monograph_v3.pdf) · [arXiv:2612.34098v3](https://arxiv.org/abs/2612.34098) · [Zenodo v3.0 (`10.5281/zenodo.25569629`)](https://doi.org/10.5281/zenodo.25569629)
  * 科普百科：[27 篇全栈科普全集](../articles/README.md)（零断链、GitHub 数学公式 0 错）
  * 视频科普：B 站第一季全 6 集（`BV1JZUrzsEcm` · `BV1AeUyzBE2B` · `BV1czUyzNE6Y` · `BV1HzUyzNESs` · `BV1HzUyzNExN` · `BV1rzUyzNE9G`）
  * 一键验真：`./reproduce.sh all-cpu-tests`（任意笔记本零 GPU 10 秒跑通）

---

## 三、面向 V3 / 顶会双旗舰的下一阶段开放前沿（诚实未完待续）

V2/v3 已完成“理论公理（含 Margin-Density Flip Law & $`b^*(M,\epsilon)`$ ）→ 674K 全集 MMLU + 2,638 全集 GSM8K 盲测 → 裸机核 → 千亿 196K 训练/推理 → 原生 64.77B → 10 大系统 → RTL 综合 → 27 篇科普与视频”的大闭环；下一阶段明确聚焦 **6 项硬核里程碑**：
1. **顶会双旗舰论文拆分与完整长链评测**：
   * **Paper A（ML 理论与评测顶会）**：围绕 Margin-Density Flip Law、 $`b^*(M,\epsilon)`$ 三门槛相变、5 臂误差严格解耦（ $`\Delta C_{\text{repr}}`$ vs $`\Delta C_{\text{compute}}`$ ），补齐 MATH-500 / HumanEval+ / 长上下文与 125B 终盘权重 4 臂配对评测；
   * **Paper B（系统与体系结构顶会）**：围绕统一列式 Radix-16 INT4 + 无条件结合律 Q32 累加 + 零浮点 `OrthFisherE8M0` 125B 196K CP=16 训练收官，对标同期 `CertiSum / Canonifier / BitExact LLM / TBIK / MICRO'26`；
2. **`UCMC-Ω` Python 算子与 RTL 双轨严格对齐**：显式拆分 $O(1)$ 对角门控 EMA 与保留 $`Q_2 K_1`$ 跨时间步交互的纯整数外积线性状态机，在 H20 上完成 LM PPL + NIAH/MQAR 三臂对照实测；
3. **将大一统 某国产芯片 裸机核（`1.05–1.66 TB/s` + 860 GB/s KV）并入线上生产推理主干与闭源 MLA 热循环**，进一步释放低并发与超长上下文吞吐；
4. **补齐最后 `11.5%` 反向 `TN INT8` 分组矩阵乘核**，推动存量千亿 MoE 训练冲向 `100.0%` 硬件纯整数 Tensor Core；
5. **全栈纯 INT4 在线 GRPO / PPO 强化学习闭环**：在千亿模型上跑通 Rollout + Ref + Actor + 4-bit Refit 端到端 Reward 曲线严格 A/B 对照；
6. **工业后端下沉**：`rtl_ucmc_npu` 布局布线（P&R）与 MPW 流片验证、SmartNIC/P4 硬件比特平面卸载、Rust/CUDA ZKML 证明器与 LLVM/MLIR `BitPlane-Type` Pass。
