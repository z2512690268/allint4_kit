# AllINT4 Kit

[![8-Page Kernel PDF](https://img.shields.io/badge/Paper_1_Kernel-8_Pages_PDF-1f6feb)](docs/paper/AllINT4_Three_Term_Law_8Page.pdf)
[![Paper 2 Rev2 PDF](https://img.shields.io/badge/Paper_2-Rev2_(audited)-0969da)](docs/paper/AllINT4_All_Order_Spherical_Law_6Page.pdf)
[![4-Page Brief ZH](https://img.shields.io/badge/中文简报-4_Pages_ZH-0f766e)](docs/paper/AllINT4_First_Principles_Brief_ZH.pdf)
[![4-Page Brief EN](https://img.shields.io/badge/Brief_EN-4_Pages_EN-0f766e)](docs/paper/AllINT4_First_Principles_Brief_EN.pdf)
[![Monograph v3.0](https://img.shields.io/badge/Full_Monograph-v3.0_PDF-b31b1b)](docs/paper/AllINT4_Grand_Unified_Monograph_v3.pdf)
[![HF Dataset](https://img.shields.io/badge/HF_Dataset-216_JSONs-ffd21e)](https://huggingface.co/datasets/GUNK123/allint4-archive)
[![arXiv](https://img.shields.io/badge/arXiv-2612.34098-b31b1b)](https://arxiv.org/abs/2612.34098)
[![Zenodo](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25569629-blue)](https://doi.org/10.5281/zenodo.25569629)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**简体中文** | [English](docs/i18n/README.en.md) | [日本語](docs/i18n/README.ja.md) | [한국어](docs/i18n/README.ko.md) | [Español](docs/i18n/README.es.md) | [Français](docs/i18n/README.fr.md) | [Deutsch](docs/i18n/README.de.md)

从两条纯整数算术公理出发，推导出**三项第一性原理主方程**，再按四个严格机制自然生长到芯片、大模型推理、超算、网络、数据库、操作系统、编程语言、密码学与 3D/XR 的统一研究代码与 `216` 份原始实测归档。

![AllINT4 第一性原理全栈推导树](docs/assets/AllINT4_First_Principles_Tree_Poster.png)

> **建议阅读顺序（先验根，再看树）：**
> 1. 看 4 页中文精炼简报：[AllINT4_First_Principles_Brief_ZH.pdf](docs/paper/AllINT4_First_Principles_Brief_ZH.pdf) · 或 8 页第一篇内核论文（弱微扰主定理，保留原文）：[AllINT4_Three_Term_Law_8Page.pdf](docs/paper/AllINT4_Three_Term_Law_8Page.pdf) · 及 **第二篇配套论文（修订版 2，审计后重写：强扰动下的三条精确恒等式及其不能预测的部分）**：[AllINT4_All_Order_Spherical_Law_6Page.pdf](docs/paper/AllINT4_All_Order_Spherical_Law_6Page.pdf)
> 2. 跑 6 秒 CPU 独立验证：`python3 benchmarks/reproduce_three_term_law.py`（仅需 `numpy` + `torch`，零 GPU、零外部数据集）
> 3. 看高中生可读的新科普系列：[高阶几何与智能物理（现实物理图景与诚实边界）](docs/science/README.md) · 或顺着下面的第一性原理推导树查看对应代码、白话讲解与 [216 份原始 JSON 归档](data/archive/README.md)

其他总入口：[高阶几何科普系列（高中生可读）](docs/science/README.md) · [层级跃迁白话讲解（中/英，高中生可读）](docs/tree/README.md) · [English Brief PDF](docs/paper/AllINT4_First_Principles_Brief_EN.pdf) · [Hugging Face Dataset](https://huggingface.co/datasets/GUNK123/allint4-archive) · [2 分钟简明说明](docs/articles/00_start_here_3min_overview.md) · [49 页全栈专著 v3.0](docs/paper/AllINT4_Grand_Unified_Monograph_v3.pdf) · [统一数据总账](docs/MASTER_DATA_LEDGER.md) · [多轮独立对抗审稿记录](docs/audit/README.md) · [在线演示](https://z2512690268.github.io/allint4-live-demo/)

---

## 一、第一性原理总图：从两条算术公理到计算机各独立学科

本仓库不是多个互不相关的技巧拼接，而是一棵从**同一套算术公理**和**同一个三项主方程**逐层推导出来的树。下面每一级都标明了“由哪条上游机制推出”以及“对应的可证伪证据”，且**每一级跨层推导都配有高中生也能直接看懂的白话讲解**：

- **跨层跃迁 1（Layer 0 → Layer 1）**：[为什么两条整数公理必然推导出三项主方程？（进制、鸽笼原理、均值不等式与及格线）](docs/tree/01_L0_to_L1_arithmetic_to_master_law.md)
- **跨层跃迁 2（Layer 1 → Layer 2）**：[同一个三项方程如何自然长出四大系统主枝？](docs/tree/02_L1_to_L2_master_law_to_four_branches.md)
- **跨层跃迁 3（Layer 2 → Layer 3）**：[为什么网络、数据库、OS、密码学、图形学、芯片和超算都共用同一根树干？](docs/tree/03_L2_to_L3_four_branches_to_cs_fields.md)

---

## 二、Layer 0（根）：两条物理算术公理与直接证据

浮点同时存在两个底层耦合问题：IEEE-754 加法不满足结合律 $`(a \oplus b) \oplus c \neq a \oplus (b \oplus c)`$ （导致 batch、TP 并行度或硬件变化引入计算漂移），且行主序打包把存储带宽锁死在单一精度。本仓库首先把**计算漂移（Mode 1）** 与 **表示精度（Mode 2）** 彻底拆开：

| 公理 | 数学定义与核心机制 | 直接证据与验证范围 | 代码与文档 |
| :--- | :--- | :--- | :--- |
| **公理 I：Mode 1（`Q32` 结合律累加）** | 块内 `int32` 无舍入点积，借助纯 2 的幂次缩放 `E8M0`（ $`s=2^e`$ ）纯移位对齐到统一 `Q32` 定点网格，在 `int64`/`int128` 内累加，末端仅舍入一次；`Theorem 7-Exact` 给出防 `(u,-u,u)` 前缀溢出的精确充要条件 $`\sum_{Q_g>0} Q_g \le 2^{63}-1 \land \sum_{Q_g<0} Q_g \ge -2^{63}`$ 。 | 80 层 70B 跨 batch / `TP=1,2,4` / CPU-GPU 四维重放 **`0.000000e+00`**（0 字节漂移）；`19/19` RTL 模块与 `29/29` Yosys SAT 形式化等价证明通过。使线性层累加漂移 $`\overline{\mathrm{KL}}_{\mathrm{compute}} \equiv 0`$ （非线性层边界见第五节第 5 条）。 | [q32_deterministic.py](allint4/core/q32_deterministic.py) · [mechanism](docs/mechanism/README.md) |
| **公理 II：Mode 2（无洞 Radix-16 位平面 + $`H_{128}`$ ）** | 每组 $G=128$ 经仅含 $`\pm 1`$ 加减的 Walsh-Hadamard 旋转 $`H_{128}`$ 压塌离群波峰，共享 1 个 `E8M0` 指数；尾数按 16 进制切成 $S$ 个 4-bit 列平面（Plane 0 为有符号 `[-8,7]`，精修层 Plane $`r \ge 1`$ 为无符号 `[0,15]`），与全部 $`16^S`$ 整数格点构成**无洞双射**。每 128 元素占 64 字节（1 缓存行），支持 $O(1)$ 零拷贝增删精度（丢弃 Plane 1 加 `+0.5s` 中点补偿消偏）。全部乘法按双线性展开落回单一 `INT4×INT4` 原语加移位 $4(p+q)$ 。 | **`Proposition 4-FP4`**：`FP4_E2M1` 仅 15 个非冗余值， $`15^2=225<256`$ ，2 片必漏 $`\ge 77`$ 个 INT8 整数；无洞 2-slice `INT4` 覆盖全部 256 格点。**`Theorem 1B`**： $`H_{128}`$ 将 125B 48 层极差压缩 `125.5×`，清掉 `+1.94–1.99 bit` 波峰税。**截断补偿**：`+0.5s` 偏移在 $K=8192$ 上恢复 `+20.9 dB`（`2.65 → 23.58 dB`）。 | [zero_magic_slicing.py](allint4/core/zero_magic_slicing.py) · [第 1 篇](docs/articles/01_columnar_int4_bitplanes.md) · [第 21 篇](docs/articles/21_why_int4_beats_fp4_int3_int6_and_fft.md) |

---

## 三、Layer 1（主干）：三项第一性原理主方程与零参数验证

> **跨层白话推导（Layer 0 → Layer 1）**：不确定这两条算术公理是怎么一步步推成下面这个三项公式的？直接看 [高中生也能看懂的完整推导（01：从算术公理到三项主方程）](docs/tree/01_L0_to_L1_arithmetic_to_master_law.md)。

当 Mode 1 保证线性层累加漂移 $`\overline{\mathrm{KL}}_{\mathrm{compute}} \equiv 0`$ （非线性层保持同构对照，边界见第五节）时，问“为了把逐样本决策翻转率 $`F_{\mathrm{corr}}`$ 压在 $`\epsilon`$ 以内，一个模型最少需要多少平均比特 $`\bar{b}^*(M,\epsilon)`$ ”，由微观量化方差、介观 Fisher 曲率注水（KKT）与宏观决策边界密度联合推出**唯一闭式主方程**（完整证明见 [8 页内核论文](docs/paper/AllINT4_Three_Term_Law_8Page.pdf) 定理 1–3）：

```math
\bar{b}^*(M,\epsilon) = \underbrace{\frac{1}{2}\log_2 C_{\mathrm{fmt}}}_{\text{Term 1：微观编码格式}} + \underbrace{\frac{1}{2}\log_2\!\big(N\widetilde{\lambda}(M)\big)}_{\text{Term 2：介观 Fisher 曲率注水}} + \underbrace{\log_2\!\left(\frac{\kappa_{\mathrm{corr}}(M)}{\epsilon}\right)}_{\text{Term 3：宏观决策边界几何}}
```

其中：
- $`C_{\mathrm{fmt}}`$ 为算术格式编码效率常数；
- $`\widetilde{\lambda}(M) = \big(\prod_\ell (\lambda_\ell/n_\ell)^{n_\ell}\big)^{1/N}`$ 为加权几何平均 Fisher 敏感度，相对均匀分配精确节省 Jensen 间隙 $`\Delta b_{\mathrm{alloc}} = \frac{1}{2}\log_2(\bar{\lambda}/\widetilde{\lambda})`$ ；
- $`\kappa_{\mathrm{corr}}(M) = \rho_{\mathrm{tie}}(M)\sqrt{\frac{2}{\pi\overline{G}(M)}}\,p_\Delta^{(M)}(0^+)`$ （高斯边界噪声下；在 Lipschitz 边界标签平衡假设下，聚合精度漂移为 $`O(\overline{\mathrm{KL}})`$ 而逐样本翻转按 $`O(\overline{\mathrm{KL}}^{1/2})`$ 慢衰减）。

| 主方程项 | 推演结论与反例边界 | 零自由参数验证证据 | 复现与原始归档 |
| :--- | :--- | :--- | :--- |
| **Term 1：微观格式相变**（ $`C_{\mathrm{fmt}}`$ ） | 揭示 `INT4` 与 `FP4_E2M1` 的精确相变： $S=1$ 平滑分布下非均匀 `FP4` 占优；进入 $S=2$ 或旋转通道离群值后，`FP4` 撞上 $`15^2<256`$ 鸽笼墙，无洞 `INT4` 全面反超。 | `1,048,576` 元素点积实测（ $G=128$, `E8M0`+ $`H_{128}`$ ）： $S=1$ 高斯/拉普拉斯/Student- $t$ 上 `FP4` 领先 **`0.8–3.3 dB`**，旋转通道离群值上 `INT4` 反超 **`+9.16 dB`**； $S=2$ 上无洞 `INT4` **`10/10` 全胜**，超固定 2-slice `FP4` **`+8.4–10.1 dB`**、超自适应双 scale `FP4Ad` **`+4.8–9.4 dB`**（FP32 scale 下 `+5.3–12.3 dB`）、超有洞对称 `Sym7` **`+1.1–3.1 dB`**。 | `python3 benchmarks/reproduce_three_term_law.py` · [8 页论文 Table 1–2](docs/paper/AllINT4_Three_Term_Law_8Page.pdf) |
| **Term 2：Fisher 注水与 Jensen 间隙**（ $`\widetilde{\lambda}`$ ） | 证明跨层最优位宽分配满足 $`b_\ell^* = \bar{b}^* + \frac{1}{2}\log_2\frac{\lambda_\ell/n_\ell}{\widetilde{\lambda}}`$ ，严格优于此前被证伪的激活能量启发式 $`E_{\mathrm{top}}^{\mathrm{act}}`$ 。 | (1) 12 层预注册盲测（ $`N_{\mathrm{test}}=80{,}000`$ ）：`4.081b`/`2.888b` 命中 **`0.486%` / `0.483%`**（目标 `0.500%`，省 `1.193b`）；(2) **6 款开源 LLM × 全集 14,042 MMLU（H20 精确对角 Fisher）**：严格留出集（`13,914` 题）零参数端到端 $`R^2_{\mathrm{e2e}}`$ 从 $`E_{\mathrm{top}}^{\mathrm{act}}`$ 的负值（`-1.20 ~ +0.41`）跃升至 **`0.9862–0.9975`**（4/6 模型；0.8B 为 `0.8489`，Qwen3-8B 形状 `0.9642`）， $`\rho=0.70`$ 在更低位宽下 KL 降 **`4.74×–21.96×`**（`Llama-3.1-8B` **`21.96×`**、`Qwen3.5-4B` **`10.11×`**），`Qwen2.5-7B` 在 **`5.93b`**（ $p=0.566$ ）、`Qwen3-8B` 在 **`6.33b`**（ $p=0.242$ ）即无显著掉点。 | [eval_mmlu_fisher_pareto_h20.py](benchmarks/eval_mmlu_fisher_pareto_h20.py) · [data/archive/15](data/archive/15_mmlu_bstar_pareto_and_gsm8k/) |
| **Term 3：宏观决策边界翻转律**（ $`\kappa_{\mathrm{corr}}`$ ） | 解释为何聚合精度误差小却藏着 $`5\%\text{--}15\%`$ 样本翻转，并从 BF16 边际密度零参数预测任意位宽下的翻转率。 | 6 款开源 LLM × 全集 `14,042` 题 MMLU × 7 档混合比例（`674,016` 次评测）：**`6/6` 模型满足**$`\overline{\mathrm{KL}}^{1/2}`$ （ $`R^2_{\log}=0.9971\text{--}0.9997`$ ，平均指数 `0.5105±0.0251`），4 款锐利模型零参数预测 $`R^2=0.937\text{--}0.995`$ ；固定端点 $`T_1 \to T_2`$ 几何均值 KL 降 **`76.9×`**、翻转降 **`8.77× = √76.9×`**（精确到两位小数）。 | [data/archive/14](data/archive/14_mmlu_14042_intelligence_lossless/) · [data/archive/15](data/archive/15_mmlu_bstar_pareto_and_gsm8k/) · [第 27 篇](docs/articles/27_margin_density_flip_law_and_bstar_phase_transition.md) |

---

## 四、Layer 2 → Layer 3：四大主枝与计算机各独立学科实证地图

> **跨层白话推导（Layer 1 → Layer 2 → Layer 3）**：
> - 先看一个公式如何逼出四大工程主枝：[02：从三项主方程到四大系统主枝](docs/tree/02_L1_to_L2_master_law_to_four_branches.md)
> - 再看四大主枝如何分别落到 10+ 个计算机独立学科：[03：从四大主枝到计算机各独立学科](docs/tree/03_L2_to_L3_four_branches_to_cs_fields.md)

下面的每一条计算机独立学科分支，都严格对应上游的一个具体数学机制、一类可验证指标和原始归档目录。检验级别沿用 [数据总账](docs/MASTER_DATA_LEDGER.md) 口径：`[硅片]` 为真机实测，`[综合]` 为 7nm/45nm/130nm 门级综合，`[形式/仿真]` 为数学穷举、SAT/R1CS 证明或离散事件仿真。

### 主枝 A：渐进带宽与时空注水（源自 Mode 2 列式位平面 + Term 2 KKT 注水）

单一物理布局按位平面分列存储，使任何受限于内存带宽、网络带宽或检索带宽的系统，都能在不重打包、不建双份副本的前提下按敏感度或距离边界按需增删位平面。

| 计算机独立方向 | 推导逻辑（如何从根长出） | 关键可验证证据与口径 | 代码、专题与原始归档 |
| :--- | :--- | :--- | :--- |
| **大模型推理与生产服务** | 权重与激活按列式 `INT4`+`E8M0` 存放，寄存器级 `W4→W8` 原地解包消掉双份显存占用；高并发场景按层混合 `T1/T2` 匹配带宽与翻转界。 | `[硅片]` 某国产芯片 512-bit SIMD 原地解包 **`1,227–1,658 GB/s`**（8 卡省 `27.4 GiB`），融合 `W4A16` `M=1` GEMV 快 **`1.42×–2.07×`**，8 卡 125B 349 题 `c=32` 耗时 `3.67 h` 比传统 W4A8 快 **`1.39×`**；H20 8 款公开模型 `c=32` 提速 **`1.40×–1.96×`**、峰值显存降 **`39.1%–62.3%`**。 | [allint4/inference/](allint4/inference/) · [hardware/kernels/](hardware/kernels/) · [Domain 06](data/archive/06_production_serving_and_dom_accel/) · [第 4 篇](docs/articles/04_silicon_1350gbs_and_64gpu_196k.md) |
| **长上下文 KV Cache 与内存分配** | KV 按列式位平面存储，由 `Theorem U7-MCKP`（凸包对偶间隙 $O(1/M)$ ）与 `Theorem U8-Row` 按 token 重要性做 $O(1)$ 零拷贝进位降级，而非整行丢弃。 | `[硅片][形式]` 真实 `Qwen3-4B` / `Llama-3.1-8B` **`89.1M` 注意力行 `0` 违规**；`458,760` 次进位降级路径 `0` 比特误差；某国产芯片 KV 编解码 `500.7 / 860.7 GB/s`（`3.76×` 压缩，`0` 比特解包差）。 | [kv_carry_evict.py](allint4/systems/kv_carry_evict.py) · [Domain 01](data/archive/01_kv_cache_and_mckp/) · [第 5–6 篇](docs/articles/05_qkv_int4_vs_fractional_bits.md) |
| **计算机网络、RDMA 与集合通信** | 拥塞链路下按位平面分包发送：Plane 0 先到达即可计算，高敏感平面配 `GF(256)` 渐进冗余（`Theorem U6-Burst` KKT 分配），尾包丢失表现为平滑精度降级而非浮点指数损坏。 | `[硅片][仿真]` 真机零反量化 `INT8` EP All-to-All 快 **`1.68×`**（`2.933 vs 4.916 ms`）；`E8M0` `ReduceScatter` 降流量 **`1.97× / 3.88×`**；`10,000` 次相关突发丢包 + `2,000` 次 KKT `0` 违规，35% 丢包下 `GF(256)` 关键平面 `0` 误差。 | [bitplane_comm.py](allint4/systems/bitplane_comm.py) · [bitplane_pet_comm.py](allint4/systems/bitplane_pet_comm.py) · [Domain 02](data/archive/02_networking_and_rdma/) · [第 11 篇](docs/articles/11_bitplane_networking_vs_tcp_udp.md) |
| **数据库与向量检索（ANN）** | Term 3 边界几何的直接空间对偶：单份列式索引上先扫 Plane 0（4b 缓存行）算严格距离上下界剪枝，仅对落入边界 $`\Delta \approx 0`$ 的候选拉取 Plane 1 精排，数学保证零误杀。 | `[硅片]` **`3,000 万` 次区间检测 `0` 误杀**（100% Recall@10）；C++ AVX/NEON 在 GIST-1M 对比 `FP32_Flat_CPP` 实测 R1 8 线程快 **`7.35×`**、R3 8 线程 **`5.355×`**、`Qwen3-4B` 向量快 **`4.46×`**； $O(1)$ 零拷贝降级快 `731,275×`。 | [bitplane_ann.py](allint4/systems/bitplane_ann.py) · [Domain 07](data/archive/07_vector_db_ann/) · [第 13 篇](docs/articles/13_vector_database_bitplane_ann.md) |
| **计算机图形学（3DGS）与虚拟现实（XR）** | 3D 高斯属性以列式位平面存储，结合 `Crest-Gated RHT-128` 旋转，天然支持零副本连续 LoD 与双目注视点渲染（周边视野读 Plane 0，中心注视区读 Plane 0+1）。 | `[硅片][仿真]` 4 场景基准 `Crest-Gated RHT-128` 领先近等字节标量 INT4 **`+20.3 ~ +24.0 dB`**；H20 210 万图元显存压 **`7.47×`**（`66.29 vs 494.93 MB`）、LoD `253 µs`（快 `8.84×`）；VR 双目注视点降带宽 **`6.48×–6.53×`**、解包 `p99 = 7.15 ms < 8.33 ms`，30% 丢包无线黑屏率 `1.25%`（vs EEP `23.25%`），`Q32` 万帧物理 x86 == H20 零漂移。 | [bitplane_3dgs.py](allint4/systems/bitplane_3dgs.py) · [bitplane_vr.py](allint4/systems/bitplane_vr.py) · [Domain 11](data/archive/11_3d_graphics_3dgs/) · [Domain 12](data/archive/12_virtual_reality_xr/) · [第 14–15 篇](docs/articles/14_3d_graphics_bitplane_3dgs.md) |

---

### 主枝 B：精确结合律与形式化确定性（源自 Mode 1 `Q32`， $`\overline{\mathrm{KL}}_{\mathrm{compute}} \equiv 0`$ ）

把算术从不可结合的浮点拉回精确有限域/宽整数后，确定性、可审计性、内存页驱逐与密码学算术化不再需要打补丁，而是变成底层数据表示的固有属性。

| 计算机独立方向 | 推导逻辑（如何从根长出） | 关键可验证证据与口径 | 代码、专题与原始归档 |
| :--- | :--- | :--- | :--- |
| **操作系统、存储、VMM 与审计运行时** | 128 元素 × 4bit = 64B（1 缓存行）并天然对齐 4KB OS 页：冷启先 `O_DIRECT` 加载 Plane 0 立刻出首字，内存压力下 CUDA VMM 直接驱逐 Plane 1 页而不碰 Plane 0；`Q32` 保证跨硬件审计逐比特可重放。 | `[硅片]` 4× H20 冷启 TTFT 快 **`5.91×–7.36×`**（同 `O_DIRECT` 快 `2.01×–3.70×`）；CUDA VMM `0.78–16.38 ms` 回收 **`49.6%–66.3%`** HBM（快 `65×–74×`）；CPU == GPU 跨硬件 `Q32` 审计 `0.00e+00` 漂移（开销 `+2.7%–+10.4%`）。 | [bitplane_store.py](allint4/systems/bitplane_store.py) · [q32_runtime.py](allint4/systems/q32_runtime.py) · [Domain 08](data/archive/08_os_storage_vmm_audit/) · [第 17 篇](docs/articles/17_os_storage_vmm_and_deterministic_audit.md) |
| **编程语言与依赖精度类型系统（PL）** | 将切片深度 $S$ 、`E8M0` 指数范围与 `Q32` 非溢出条件（`Theorem 7-Exact`）提升为静态类型约束 `BitPlane<S, E8M0>`，在编译期拦截整数溢出与虚假精度证明。 | `[形式]` **`105,000` 次对抗校验 `0` 违规**，静态拦截 **`5,788` 次溢出**与 `524/524` 伪证明；在满足目标误差界下自动合成最小切片深度，算力降 **`1.8×–5.33×`**（200/200 匹配小图全局最优）。 | [precision_type_checker.py](allint4/systems/precision_type_checker.py) · [Domain 10](data/archive/10_programming_languages_types/) · [第 18 篇](docs/articles/18_hardware_rtl_dma_and_precision_types.md) |
| **密码学、零知识证明（ZKML）与全同态（FHE）** | ZK/FHE 最大的计算瓶颈是在有限域上模拟 IEEE-754 浮点；全栈纯整数 `INT4` + 精确移位 + `Q32` 直接映射到 BN254 有限域，零浮点模拟电路。 | `[形式]` BN254 有限域 `0` 逼近误差；`d=16, T=8` 下 R1CS 约束少 **`6.00×`**（`19,236 vs 115,348`，全扫描 `5.38×–6.91×`）、Plonkish 查表缩 **`52.2×`**（`320 vs 16,718`）、FHE CKKS 乘法深度降 **`9.33×`**（`3 vs 28`），`5/5` 拦截伪造证明。 | [zerofloat_zkml.py](allint4/systems/zerofloat_zkml.py) · [Domain 09](data/archive/09_cryptography_zkml_fhe/) · [第 16 篇](docs/articles/16_cryptography_zerofloat_zkml.md) |

---

### 主枝 C：单一原语向上合成任意精度（源自 Eq. 3 双线性 Radix-16 展开）

因为无洞 Radix-16 位平面把任意 $4S$ -bit 乘法精确分解为同一颗 `INT4×INT4` 乘加器与移位累加，硬件端不再需要同时养 `FP4/INT4/INT8/FP16/FP32/FP64` 多套独立算术阵列，上层还能在无原生 FP64 硬件上合成确定性高精度科学计算。

| 计算机独立方向 | 推导逻辑（如何从根长出） | 关键可验证证据与口径 | 代码、专题与原始归档 |
| :--- | :--- | :--- | :--- |
| **计算机体系结构、Verilog RTL 与 7nm 芯片** | 用单套均质 `INT4×INT4` 阵列 + `BitPlane-DMA` 页式访存替代异构多精度单元。结合 Term 2 混合注水：即使单次 `T2` MAC 算术能耗（`61.53 fJ`）比原生 `INT8`（`60.60 fJ`）高 `0.93 fJ`，系统级混合 `T1/T2` 盈亏平衡点高达 $`\rho^* = 97.3\%\text{--}99.99\%`$ （ $`\rho=35\%`$ 时总能耗降 `32.5%–34.1%`）。 | `[综合][形式]` 零 FPU/SFU `rtl_ucmc_npu` 在 ASAP7 7nm 核心面积 **`-14.24%`**、主频 **`1.685×`**、`7.859× TOPS/mm²` / `4.938× TOPS/W`（`8/8` 网表 `0` 误差）；`rtl_bitplane_dma` 7nm `584.7 MHz`、SRAM 目录 `1.66%`、HBM3e 仿真等效带宽 **`1.341×–4.067×`**；`19/19` RTL 与 `29/29` Yosys SAT 通过。（注：门级综合报告，非流片。） | [hardware/rtl_int4_datapath/](hardware/rtl_int4_datapath/) · [rtl_bitplane_dma/](hardware/rtl_bitplane_dma/) · [rtl_ucmc_npu/](hardware/rtl_ucmc_npu/) · [Domain 04](data/archive/04_architecture_rtl_and_simplex/) · [8 页论文 §4.4](docs/paper/AllINT4_Three_Term_Law_8Page.pdf) |
| **高性能科学计算（HPC：FP64 / FP128 / PDE）** | 同一套 Radix-16 位平面堆叠到 $S=11..12$ （FP64）或 $S=32$ （FP128），配合底层随机舍入 `Theorem U3-RMT`（Matrix Bernstein 省 `1.5` 片）与迭代精化，在无原生 FP64 芯片上算确定性高精度线性代数。 | `[硅片][形式]` 无原生 FP64 的某国产芯片在 `N=8192` 跑出 **`1.753 TFLOPS` Staged / `0.025` E2E** 真 FP64（`N=512` 在 `S=12` 达成 `0/262,144` 逐比特精确 FP64）；`FP64-IR` 残差 **`6.56e-17`**、`FP128-IR` 残差 **`3.91e-31`**；百万 PDE 与混沌多体在 **H20 == 某国产芯片 `SHA-256` 完全一致**；秩-1 对抗矩阵下 SR 误差降 `7.78×–21.81×`（`20/20` 收敛）。 | [allint4/hpc/](allint4/hpc/) · [Domain 03](data/archive/03_hpc_super_fp64_fp128/) · [第 12 篇](docs/articles/12_hpc_super_fp64_and_fp128.md) |

---

### 主枝 D：智能缩放定律、零浮点训练与诚实边界（源自 Term 3 + 全量证伪实验）

| 方向 | 核心发现与推导联系 | 关键可验证证据与口径 | 代码、专题与原始归档 |
| :--- | :--- | :--- | :--- |
| **LLM 决策翻转界与生成链（MMLU + GSM8K）** | 直接检验主方程 Term 3：揭示 `T1` 不可称无损，量化 `T1 → 混合 → T2` 在分类与 300-token 生成链上的精确相变。 | `[硅片]` 6 模型 × 14,042 MMLU（`674,016` 次评测）：`T1` 全部显著掉点（`-0.86 ~ -6.72 pp`），`T2` 全部 McNemar $p > 0.05$ ；2 模型 × 1,319 配对 GSM8K（`2,638` 配对题）：`T1` 掉 `-1.90 / -1.74 pp`（ $p < 0.04$ ，整链精确 token 匹配 `0.0%`），`T2` 恢复无显著差（ $p > 0.24$ ）且整链精确匹配跃升至 **`34.1% / 27.9%`**（首次分歧推迟至第 `51 / 78` token）。 | [Domain 14](data/archive/14_mmlu_14042_intelligence_lossless/) · [Domain 15](data/archive/15_mmlu_bstar_pareto_and_gsm8k/) · [8 页论文 Table 4–6](docs/paper/AllINT4_Three_Term_Law_8Page.pdf) |
| **零浮点训练、长上下文冲崖与经验缩放拟合** | `OrthFisherE8M0` 用纯移位 `E8M0` 指数 + 随机舍入 + 2 步 Newton-Schulz 将优化器状态完全整数化（`0` 浮点张量，压缩 `3.94×`），突破 125B 长上下文显存墙；`S9` 归档 16 款开源模型的经验参数效率观测拟合与冷事实香农上界（注：跨模型拟合属观测相关性，非公理 I/II 演绎定理）。 | `[硅片]` 64 卡某国产芯片 125B 目标 `196K`（`CP=16`，有效打包 `189.2K–196.2K` tokens）稳跑 `25/25` 步落盘 `331 GB` HF 权重（单卡省 `10.92 GB`，64 卡省 **`699 GB`**；同配 BF16 在 Step 3 `93.5 GiB` OOM）；16 审计模型（`0.8B–358B`）经验反幂律观测拟合 $`\gamma=0.8929, R^2=0.9831`$ ；`Lab J v2`（`1.53M` OOD 比特）冷事实 `0.046–0.334` vs 算法核 `8.63–13.54 bit/bit`。 | [orthfisher_e8m0_adamw.py](allint4/core/orthfisher_e8m0_adamw.py) · [Domain 05](data/archive/05_unified_training_and_196k/) · [Domain 13](data/archive/13_intelligence_density_and_zero_train/) · [第 22–23 篇](docs/articles/22_zero_float_optimizer_and_e8m0_underflow.md) |

---

## 五、全理论深度自查：已发现问题、未解耦合与 430 篇实时文献对标

> **为什么要把问题直接写在首页？** 任何范式都带有严格适用条件与盲区。我们已通过自建 4 库实时文献检索管线（[scripts/exhaustive_lit_survey.py](scripts/exhaustive_lit_survey.py)，覆盖 arXiv + OpenAlex + DBLP + Crossref 共 **430 篇**一手文献，含 2026 年最新预印本）与多组因果解耦实验，把当前理论栈里**查出来的 7 个真实问题、失效边界与先驱重叠**全部公开在下面，方便外部专家直接打核心、共同攻关。

### 5.1 已发现的 7 个未解问题、隐藏耦合与实测失效边界

1. **Term 2 对角 Fisher 跨层加性在三类效应耦合下失效，以及一阶雅可比修复的弱微扰边界（8B 三模型真机实测）**：
   - 在 6 模型 × 14,042 MMLU 注水扫描中（`data/archive/15_mmlu_bstar_pareto_and_gsm8k/*_fisher_pareto.json`），4/6 模型留出集 $`R^2_{\mathrm{e2e}}=0.9862\text{--}0.9975`$ ，但 `Qwen3-8B` 在大扰动 `T1` 端点被对角 Fisher 高估近 `2×`（`R=0.503`），而 `Llama-3.1-8B`（`1.42×`）与 `Qwen3.5-0.8B`（`1.54×`）却相反呈超加性。
   - 我们对 `Qwen3-8B`、`Llama-3.1-8B-Instruct`、`Qwen2.5-7B-Instruct` 做四层解耦实验，查明这是**三个异号机制隐藏耦合**的结果：① **层内非对角 Hessian 漏项**（`Qwen2.5-7B` 的 `v_proj/k_proj` 单层实测 KL 比对角 Fisher 高 **`1.75×–2.95×`**）；② **`N_cal=128` 校准方差与跨层 `RMSNorm` 压缩**；③ **非渐近 Softmax 四阶累积量 $`\kappa_4 = p(1-p)(1-6p(1-p))`$ 变号**（全部 3 模型在 $`p_1>0.8`$ 放大 **`1.82×–2.75×`**，在 $`p_1\le 0.8`$ 压低 **`0.76×–0.94×`**）。
   - **Layer 1 修复与严格适用边界**：新实现零自由参数的**精确方向雅可比 Softmax 定律** $`K_{\mathrm{jac\text{-}sm}}(\mathbf{b})=\mathbb{E}[\mathrm{KL}(P_0\|\mathrm{softmax}(z_0+\sum_\ell\delta z_\ell^{(1)}(b_\ell)))]`$ （[allint4/core/layer1_jacobian_kl.py](allint4/core/layer1_jacobian_kl.py)，仅存 `[L, N_cal, 4]` ~2 MB）：在 `Qwen3-8B` 上把校准集 $R^2$ 从 `+0.0359` 提到 **`+0.8888`**，在 `Qwen2.5-7B (fp32)` 上达到 **`+0.9798`**。但三模型扫描同时暴露出所有一阶线性化定律的**硬适用边界**：仅当单层扰动处于弱微扰区（$`\max_\ell \mathrm{KL}_\ell < 0.03`$ ，即提升最敏感早期瓶颈层后 $`\rho \ge 0.10`$ ）时三模型均达高精度；一旦退回全 T1（$`\rho=0.0`$ ），跨层二阶传播按架构呈现异号发散（`Qwen3-8B` 呈 **`0.237×`** 阻尼压缩，而 `Llama-3.1-8B` 呈 **`1.321×`** 二阶放大导致 $`K_{\mathrm{jac\text{-}sm}}`$ 在 `rho=0.0` 低估 `1.92×`、整体 $R^2=0.694$ ）。此外，$`N_{\mathrm{cal}}=128`$ 在留出集上仍存在 `1.15×–1.33×` 有限样本抽样方差。

2. **Term 3 单步定律向长程 CoT 推理外推时的双机制边界与 8-bit 相干长度天花板**：
   - Term 3（$`\kappa_{\mathrm{corr}}\sqrt{\overline{\mathrm{KL}}}`$ ）仅针对单步判别式 logits（MMLU）严格成立。在 `2,638` 题 GSM8K 自由生成与本地 `Qwen2.5-0.5B`“首次分叉切回 FP32”因果干预实验上，我们发现长程 CoT 答案翻转必须拆成**两条机制**：① **高噪区（T1）由分叉后的直接量化算术破坏主导**（切回 FP32 可瞬间挽回 `62.4%` 的翻转、正确率从 `16.7%` 弹回 `66.7%`）；② **低噪区（T2）由模型固有的路径分叉自洽方差 $`p_{\mathrm{path}}`$ 主导**（`88.9%` 的翻转仅靠首次分叉那 1 个 token 就已发生，即使后续全切回 FP32 也无法消除，且呈正负翻转对称 $`F_{1\to 0}\approx F_{0\to 1}`$ ）。
   - 由剩余视界积分 $`F_{\mathrm{ans}} \approx q_0 \Phi(hL)`$ （$`\Phi(x)=1-(1-e^{-x})/x`$ ）在等权独立分叉假设下推出相变预测 $`\Delta\bar b^*_{\mathrm{CoT}} = \log_2(q_0 L/2)`$ （即若每个 token 均为不可自纠分叉，链长每翻倍需追加 `+1 bit`）：GSM8K（$`L\approx 300`$ ）恰好把 `~4.5b` 推到 `8.17b`（T2 双切片），但真实推理模型在同义措辞上存在自洽收敛（GSM8K `T2` 整链匹配仅 `28%–34%` 却零掉点），因此“$L\approx 4{,}096$ 时 T2 是否必须升至 T3”目前属于**待 4K+ 真实 CoT 基准检验的可证伪预测**，尚未实测证实。

3. **标量 `INT4` 多切片 $S=3$ 的不对称溢出坑，以及嵌套 $`E_8`$ 晶格的在线编码与内核缺口**：
   - 若直接把不对称有符号 `[-8, 7]` 用在 $`s \ge 1`$ 精修切片上，会有 `3.1%` 的残差在 `[+7.5, +8.0]` 处被截断，导致 **$S=3$（12-bit）白白损失约 `11 dB` SQNR**；若天真地给标量精修层换用中升半整数 `q+0.5`，虽然修好了 $S=3$ 溢出，却因为**丢掉了精确零点 `0`**，导致 `Qwen2.5-7B` T2 真实 MMLU KL 反而**恶化 `1.68×`**（`0.0323 → 0.0542`）。
   - 我们新验证的自底向上进位嵌套晶格 **`Carry_E8`（$`E_8 / 16^S E_8`$ + 单块共享 `E8M0` + `0-ULP Q32`）** 同时保住了精确零点 `0` 与无溢出 `+24.08 dB/片`，在 7B/8B MMLU-1,000 上零额外比特把 T1 KL 压低 **`1.31×–1.99×`**、掉点收窄 **`+1.70 ~ +3.10 pp`**。**但遗留两个硬问题**：① 因 $`\mathcal{V}(E_8)`$ 不是自相似铺砌体（reptile），无法“冻结前一层在线流式追加”，必须离线自底向上进位编码；② 尚无融合 CUDA/Triton/RTL 的 $`E_8`$ 实时解包与点积核。

4. **全栈纯整数 GPU 推理、自回归解码与端到端训练已全部打通，诚实标注吞吐与旧兼容入口边界**：
   - **纯整数推理 + KV-Cache 解码 + 采样 + 全非线性上限**：GPU Triton 100% 零浮点核套件（[allint4/core/triton_pure_int.py](allint4/core/triton_pure_int.py)，覆盖 `Q32 INT4 Linear`、`int64 BMM`、`RMSNorm`、`LayerNorm`、`Softmax`、`SiLU`、`GELU`、`RoPE`、`ln`）与通用零浮点推理引擎（[allint4/inference/pure_int_llm.py](allint4/inference/pure_int_llm.py)，`0` 浮点张量）已在 H20 真机验证：① `Qwen3-8B` 全 36 层 8.2B MMLU（`Q26` Top-1 一致 **`98.44%`**、`KL=0.004807`、`bs=1/8` **`0 ULP` 批不变**）；② **全词表 `151,936` 纯整数 KV-Cache 增量解码与 Top-k/Top-p 采样**（`KV-Cache Decode == Full-Prefill` 严格 **`0 ULP`**，`2.01s / 20 tokens` 正确生成真实问答）；③ `Q58/Q52` 纯 `int64` `Softmax` / `SiLU` / `RMSNorm` 全面击穿硬件 IEEE-754 **`FP64`**（对照 50 位 `Decimal` 真值，合计 `0.183 ms`，领先 `1.41× / 10.22× / 2.51×–3.89×`），`Q26` `LayerNorm` / `GELU` / `ln` 领先硬件 `FP32` `13.29× / 2.75× / 4.16×`（适用边界：固定 `Q52` 覆盖 `|x| < 2048`，更宽范围需前置块级 `E8M0` 移位）。
   - **100% 零浮点端到端训练与纯整数优化器**：[allint4/core/pure_int_train.py](allint4/core/pure_int_train.py) 与 [allint4/core/orthfisher_e8m0_adamw.py](allint4/core/orthfisher_e8m0_adamw.py) 实现了零浮点张量、零 PyTorch 浮点 autograd 的完整训练闭环（`S=2` INT4 前向 + 纯整数 Cross-Entropy + 块指数 `E8M0` 全算子解析反传 + 纯整数 `OrthFisherE8M0SRAdamW` + 纯整数主权重更新与重打包 + `int64` DDP 梯度同步）：H20 40 步同初始化对比中，纯整数 Loss 从 `5.56280` 降至 **`0.00626`**（FP32 AdamW `0.00631`），叠加纯整数 2 步 Newton-Schulz（CPU == CUDA `0 ULP`）后降至 **`0.00498`**（反超 FP32 AdamW `21.1%`）。
   - **诚实自查缺口**：① `pure_int_train.py` 当前反传 `dX/dW` 使用通用 `16×16` 纯 `int64` Triton 核，尚未做成面向 7B+ 规模的分块 INT4 Tensor Core 反传融合核；② 旧版兼容入口（`allint4/inference/run.py` / `backend_ops.py` / `ucmc_clean_engine.py`）仍保留浮点包装以兼容存量打包权重。

5. **`UCMC-Ω` 与 KV Cache 的分层统一（`IntRLS-Ω` + `BitPlane-INT4` L2）与存量 RoPE+Softmax 适用边界**：
   - **原生零 RoPE / 零 Softmax 纯整数记忆统一**：新建动态精度纯 `int64` 基础库（[allint4/core/pure_int_lib.py](allint4/core/pure_int_lib.py)，支持 `FixedPointSpec(q_shift)` 动态切换 `Q8..Q52`、无浮点 IEEE-754 位域解码与静态 AST 零浮点审计）和统一双层纯整数记忆引擎（[allint4/core/int_rls_memory.py](allint4/core/int_rls_memory.py)，`0` 浮点字面量、`0` 浮点张量）。L1 维护正则化 `IntRLS-Ω` $O(1)$ 关联状态 $(S_t, Q_t)$（$0 \preceq Q_t \preceq I$，受香农鸽笼上限 `l1_count < d` 与条件数守卫 $\gamma_t = k_t^\top Q_{t-1} k_t \ge \gamma_{\min}$ 约束）；超容量或病态 Key 自动溢出至物理 `S=2` 无洞 Radix-16 `uint8` 位平面 L2（`1.0 B/elem`，支持 $O(1)$ 丢弃 Plane 1 减半至 `0.5 B/elem`），并由无除法/无开方纯 `int64` 留一法 Z-score 路由。H20 真机验证：① 4 阶解耦（$d=64, T=4096$）上，旧 EMA `UCMC-Ω` 崩至 `1.6%–12.5%`、单遍 DeltaNet 在 $M=128$ 跌至 `53.1%`，而 `IntRLS-Ω + L2` 在 $M=8..128$ 全程 **`100.0%`**；② 对抗带噪查询（$\sigma \le 0.50$）+ 强相关 Key（$\rho \in [0, 0.75]$）全 9 组 **`99.0%–100.0%`**（$\rho=0.75$ MSE 降 **`44.7×`**）；③ `Q16 / Q26 / Q32 / Q40 / Q48` 五档动态精度达成 **Stdlib == CPU == CUDA == 融合 Triton 严格 `0 ULP`**（`Q48` 精度达 `1.78e-14`，写入 `0.169 ms/tok`、L1 读取 `0.074 ms/tok`）；④ MQAR `16×` 长度外推（$T=256 \to 4096, M=16..64$）`15/15` 全 **`100.0%`**。
   - **存量预训练 RoPE + Softmax 模型：反 RoPE 双射统一门控与非线性读出边界（H20 `Qwen2.5-7B-Instruct` 实测）**：
     - **反 RoPE 恢复 `IntRLS-Ω` 门控（重复干草堆 4K NIAH `48/48` 全命中 + 9.0× 压缩还原，适用范围说明）**：在 Post-RoPE 空间中，位置旋转 $R(t)$ 会将重复干草堆涂抹到高维螺旋子空间导致方向性 $\gamma_t$ 退化（`0/12–6/12`）；**但 $R(t)$ 是可逆正交双射，沿反方向转回 Pre-RoPE 语义空间 $k_t^{\mathrm{raw}}=R(-t)k_t^{\mathrm{RoPE}}$ 后**，重复干草堆立即坍缩回低维子空间，纯 `int64` `IntRLS-Ω` 传感器 $\gamma_t$（`score_prerope_subspace_novelty_int64`）在 `Qwen2.5-7B-Instruct` 4K NIAH 的 `L=7/14/21/27` 全部 4 个上下文层直接达到 **`12/12`（`48/48 = 100%`）**全命中（中位排名 `76–165 / 4375`，完胜 `Pre-RoPE ‖k-m‖` 的 `0/12–3/12`）。端到端全 28 层真机生成中（纯 `int64` 仅耗 `3.65s`），将 KV 从 `4636` 压 `9.0×` 至 `516` tokens 时：**Pre-RoPE `IntRLS-Ω` 精确还原 `'749281\nYou'`（与 Full-KV 逐 token 一致，`PASS`），而 Post-RoPE 失败输出 `'749238\nNote'`**。（注：该 `9.0×` 压缩率系合成重复干草堆 NIAH 实测；在非重复、高信息密度的真实长文档上不可直接按 `9.0×` 常数外推，且存量预训练模型上 `IntRLS-Ω` 仅作为门控传感器、不能无重训替代 Softmax 读出。）
     - **纯整数非 $\exp$ 稀疏核（`Quad-Inner`）与单遍 `E8M0` 移位在线 Softmax（[allint4/core/zero_exp_attention.py](allint4/core/zero_exp_attention.py)，AST `0` 浮点）**：
       - **真正非 $\exp$ 有限支集核（`Quad-Inner`）**：$\psi_p^{\mathrm{quad}}(s)=\mathbf{1}_{x>-p}(1+\frac{x}{p}+\frac{x^2}{2p^2})^p/\sum\cdots$（$x=s-s_{\max}, p=2^k$；1 次乘法 + $k$ 次平方、严格有限支集归零，真正替换 Softmax 数学核）。H20 `Qwen2.5-7B-Instruct` 全 28 层实测：MMLU-128 上 `p=16` 留出集 **KL `0.00445`**（比朴素 $(1+x/p)^p$ 低 **`31.5×`**、比 784B 1D 校准低 **`10.7×`**，Top-1 `95.31%`）；4K NIAH `p=4/8` 精确还原 `'749281\nYou'`（精确零稀疏 `97.49% / 83.41%`）；`Q16/Q26/Q32/Q48 × p=4/8/16` 全 12 组 **Stdlib == CPU == CUDA == 融合 Triton 严格 `0 ULP`**（`[512×512]` 仅 `84–87 µs`）。
       - **单遍 `E8M0` 移位在线 Softmax 与存量模型逐比特精度边界**：将 $\tilde s_j = s_j / \ln 2$ 对称拆分为 $e_j = \mathrm{round}(\tilde s_j)\in\mathbb{Z}$ 与 $u_j\in[-\tfrac{1}{2}, \tfrac{1}{2}]$，以拉格朗日余项闭式阶数 $m^*(b)=\min\{m:\sqrt{2}(\ln 2)^{m+1}/((m+1)!\,2^{m+1})<2^{-(b+1)}\}$ 的纯整数泰勒多项式计算 $2^{u_j}$（**零经验参数、零校准、零浮点**；本质上是纯整数 Cody-Waite 在线 Softmax，用纯整数右移 `>> (E_new - E_old)` 替代 FlashAttention 的浮点 `exp(m_old - m_new)` 重缩放并省去两阶段 $s_{\max}$ 预扫）。H20 真机验证：① 固定 `chunk_size=32` 下 `e8m0_online_attention_int64` 在 `Q16/Q26/Q32/Q48` 全四档达成 **Stdlib == CPU == CUDA == 融合 Triton 严格 `0/0/0 ULP`**（需诚实标注：因块合并右移 `>>` 含低位截断，不具备 `Q32` 固定网格累加的严格 Kulisch 结合律——靠 12-bit 保护位在 `Q16/Q26/Q32` 下 `chunk=16/32/64/full` 为 `0 ULP`，在 `Q48` 下仍有 `52 ULP` 块差异）；② 真实 `Qwen2.5-7B-Instruct` 全 28 层融合 Triton 纯 `int64` `Q52/Q48` 单遍 `E8M0` 在线 Softmax 在 MMLU-128 全部 `151,936` 词表 logit 上达成 **`19,464,192 / 19,464,192 = 100.00%` FP16 逐比特一致（`KL=0.0000000000`、`max|dLogit|=0.000000`）**，4K NIAH（`3,441` tok）逐 token 精确还原 `' 749281\n'`；③ 同期清除权重编码 `7.4` 经验常数、改用平衡 Radix-16 解析界 $Q_{\max}(S)=7(16^S-1)/15$（[pure_int_llm.py](allint4/inference/pure_int_llm.py) `encode_radix16_s_e8m0`），实测全模型 `7,070,285,824` 个 FP16 权重中仅 `7,284` 处为 IEEE-754 `-0.0`（`0x8000`，已 H20 实测逐一核对），`max|ΔW| ≡ 0` 所需闭式组自适应位平面深度均值为 **`22.23 bits/wt`**（**需诚实标注体积代价：相对原版 `16b` FP16 膨胀 `1.39×`**，换取严格零误差并支持同文件 $O(1)$ 零拷贝截断至 `S=2` `8b`）；联合纯 `int64` `Q52` Triton `RMSNorm(57/57)` 与 `SiLU(28/28)` 后 MMLU-128 全部 `128/128` 选项及全词表 Top-1 与 4K NIAH 生成保持 `100%` 一致（注：该全模型对照实验的线性层仍跑在 FP16 cuBLAS、尚未与 `Q32` 线性核同测 `0 ULP`；Verilog `IntRLS-Ω` RTL 升级与原生大规模预训练仍待开展）。

6. **算力/能耗边界、$S=1$ 的 `FP4` 优势与控制流剔除**：
   - **单切片 `T1` 不是无损的，且 $S=1$ 平滑分布下 `FP4_E2M1` 领先 `0.8–3.3 dB`**；无洞 `INT4` 仅在 $S=2$（`+4.8–12.3 dB`）与 $`H_{128}`$ 旋转离群值（`+9.16 dB`）上占优。
   - **多切片 $`O(S^2)`$ 算力税**：7nm 下单次 `4×INT4` 拼接 8-bit MAC（`61.53 fJ`）比原生 `INT8`（`60.60 fJ`）多耗 `0.93 fJ`（收益依赖 $`\rho < 97.3\%`$ 混合注水与带宽共享）；在无原生多片 INT4 Tensor Core 的商用 GPU 上，Hopper `27B c=32` 稠密高并发吞吐降为 `0.81×`，125B 零浮点训练仅验证了显存可行性（`196K` 不 OOM）而无净吞吐提速；Karatsuba 仅在 $`S \ge 8`$ 超算（`2.29×–4.21×`）划算，不适用于 $S=2$ 。
   - **硬件口径与领域剔除**：ASAP7 `7nm` 均为门级综合报告（非流片）；**明确剔除控制流 / FSM**（离散状态机缺乏舍入漂移与连续精度前提，用 INT4 模拟只是平庸图灵完备，非本框架护城河）。

7. **统计口径边界与历史 `v1` 撤回记录**：
   - `T2` 上 McNemar $p > 0.05$ 仅代表未检出显著差异，不等价于严格统计等价（需预设等价界 $`\delta`$ 做 TOST 检验）；唯一无条件成立的阈值序为 $`b^*_{\mathrm{acc}} \le b^*_{\mathrm{flip}}`$ 。
   - 早期 `v1` PDF 中关于 $B=4$ 存在循环论证的表述已永久撤回并留档说明（[docs/paper/archive/README.md](docs/paper/archive/README.md)）。

---

### 5.2 四库 430 篇实时文献对标（先驱基础 vs 本仓库增量）

下表基于 [scripts/exhaustive_lit_survey.py](scripts/exhaustive_lit_survey.py) 对 arXiv / OpenAlex / DBLP / Crossref 的真实 API 检索整理（详见 [docs/tree/03](docs/tree/03_L2_to_L3_four_branches_to_cs_fields.md) 完整表），严格区分**已有先驱工作**与**本仓库真正的新增贡献**：

| 机制 / 方向 | 关键先驱与 2026 最新对标文献 | 本仓库的真实增量（未重复部分） | 仍未攻克的缺口 |
| :--- | :--- | :--- | :--- |
| **块浮点 `E8M0` + 多片累加** | OCP MXFP (`2023`)；Ozaki Scheme (`2012`)；`arXiv:2608.06812` (*Base-13 FP4 Ozaki*, `2026`) | 证明 `Prop 4-FP4` 鸽笼相变（与 `2608.06812` 互印）；把 `E8M0` + $`H_{128}`$ + 无洞 Radix-16 列式位平面统一为单份零拷贝布局。 | 无原生多片 INT4 硬件时商用 GPU 高并发吞吐受限。 |
| **精确结合律与纯整数非线性** | Kulisch (`1971`)；ExBLAS (`2015`)；I-BERT (`ICML 2021`)；I-ViT (`ICCV 2023`)；`arXiv:2608.13756` (*Integer Alibi*, `2026`)；`arXiv:2606.17781` (*MIVE*, `2026`)；`Zenodo 23986736` (`2026`) | `Theorem 7-Exact` 防 `(u,-u,u)` 溢出充要条件 + 静态精度类型校验 + `pure_int_lib.py`（动态 `Q8..Q52` 零浮点库）+ `triton_pure_int.py`（`Q58/Q52` 击穿 `FP64`）+ `Qwen3-8B` 全栈零浮点推理与纯整数训练闭环。 | 商用 GPU 标量 `int64` 线性核吞吐慢于 cuBLAS，尚未切到原生多片 INT4 硬件核。 |
| **三项主方程与边界翻转律** | Fisher 量化（BRECQ / SqueezeLLM）；`arXiv:2607.01478` (*Boundary-Aware Quant*, `2026`)；`EMNLP 2026` (*Displacement Is Not Direction*)；`arXiv:2604.13440` & `2609.25916` (`2026`) | 首次把微观格式、介观 Fisher 注水与宏观边际密度 $`\kappa_{\mathrm{corr}}\sqrt{\overline{\mathrm{KL}}}`$ 合并为零自由参数闭式方程，并在 6 模型 × 14,042 MMLU 验证。 | 大扰动 T1 下对角 Fisher 受层内非对角 Hessian、跨层 `RMSNorm` 与 $`\kappa_4`$ 耦合影响。 |
| **长程 CoT 翻转传播与自洽方差** | `arXiv:2606.00206` (*Quantization Inflates Reasoning*)；`arXiv:2610.06404` (*Jacobian spectral norm*)；`arXiv:2505.18610` (*PM-KVQ*)；`IEEE Access 2026` | **边界修订（`U/F`）**：静态均匀外生链长公式 $`F_{\mathrm{ans}}=q_0\Phi(hL)`$ 在机制上不成立——`2606.00206` 已证量化误差集中在 ~10–20% 高熵分叉 token（引发内生 4.5× 过思考），`2610.06404` 证误差放大由输入 Jacobian 谱范数控制。后续方向转向稀疏高熵分叉点 + Term 3 门控位平面升精。 | 需在 4K–16K 真实推理链上验证稀疏分叉点相变与门控升精效果。 |
| **嵌套渐进晶格位平面 (`E8`)** | Conway–Sloane (`1982–83`)；QuIP# (`2402.04396`, ICML 2024)；**`NestQuant (arXiv:2502.09720)`**（已实现真实整数 `2E8 q=16 __dp4a` CUDA 核 `NestQuantM` 并跑至 Llama-3-70B）；`arXiv:2603.11021` (*Leech VQ*)；`arXiv:2610.15384` & `2610.27699` | 极窄增量：自底向上单 `E8M0` 块尺度进位编码的仿真验证（`benchmarks/h20_p2_e8_mmlu.py`）。**架构止损注**：解码整数 $2d_s\in[-30,+30]$ 实为 6–7 bit，无法直驱均质 `INT4×INT4` 阵列，且 `NestQuantM` 实测慢于标量 INT4 `1.94×`。 | 不建议作为方向 A 均质 INT4 芯片主线。 |
| **跨学科系统（KV/网络/ANN/3DGS/ZK）** | JPEG2000/ZFP；PET (`1996`)；RaBitQ (`SIGMOD 2024`)；`WakeKV` (`arXiv:2610.02713`)；EZKL | 各子领域的底层思想均有深厚先驱；本仓库增量在于**用同一套列式 `INT4+E8M0+Q32` 物理表示与三项主方程统一贯通**，而非独立发明各子领域。 | `UCMC-Ω` 尚未统一替代 KV Cache；7nm 为综合而非流片。 |

---

## 六、快速复现（无 GPU 即可验证核心定律与全套单测）

```bash
git clone https://github.com/z2512690268/allint4_kit.git
cd allint4_kit

# 1. 6 秒验证三项第一性原理主方程（需 numpy + torch，零 GPU / 零外部数据）
python3 benchmarks/reproduce_three_term_law.py

# 2. 零第三方依赖单测与全量 CPU 套件（289 项 pytest + 216 份原始 JSON SHA-256 双向核验）
./reproduce.sh stdlib-tests
./reproduce.sh all-cpu-tests
./reproduce.sh v22-tests
./reproduce.sh archive-query
```

---

## 七、目录结构与文档导航

```text
allint4_kit/
├── allint4/
│   ├── core/          # 动态精度零浮点库(Q8..Q52)、IntRLS-Ω+L2位平面记忆、列式Radix-16、OrthFisherE8M0、Q32、纯整数训练与Triton核
│   ├── inference/     # 模型转换、KV Cache 与推理入口
│   ├── ucmc/          # 编解码器、冷归档与显存预算管理
│   ├── systems/       # 跨领域系统原型（存储、ANN、通信、3DGS、VR、ZKML、类型检查）
│   └── hpc/           # 基于 INT4 切片的 FP64/FP128 迭代精化与 PDE 求解器
├── hardware/          # CUDA/Triton/C++ 融合核 + rtl_int4_datapath / rtl_bitplane_dma / rtl_ucmc_npu
├── benchmarks/        # 6 秒核心定律复现脚本（reproduce_three_term_law.py）、MMLU/GSM8K 与训练脚本
├── data/archive/      # 15 大领域共 216 份脱敏原始实测 JSON + SHA-256 清单与 query_archive.py
├── docs/              # 8 页内核论文、49 页 v3.0 专著、数据总账、27 篇专题文章、路线图与对抗审稿记录
├── demo/              # 离线交互演示
└── tests/             # 289 项 CPU / PyTorch / 回归测试套件
```

- **论文**：[第一篇：8 页内核论文 PDF（一阶主定理，保留原文）](docs/paper/AllINT4_Three_Term_Law_8Page.pdf) · [第二篇：配套论文修订版 2（精确恒等式与边界，含勘误）PDF](docs/paper/AllINT4_All_Order_Spherical_Law_6Page.pdf) · [49 页全栈专著 v3.0 PDF](docs/paper/AllINT4_Grand_Unified_Monograph_v3.pdf)（[arXiv:2612.34098](https://arxiv.org/abs/2612.34098) · [Zenodo](https://doi.org/10.5281/zenodo.25569629) · [论文目录与 v1 勘误](docs/paper/README.md)）
- **数据与审稿**：[统一数据总账](docs/MASTER_DATA_LEDGER.md) · [216 份原始 JSON 归档（15 域）](data/archive/README.md) · [实测汇总与边界](docs/RESULTS.zh-CN.md) · [多轮对抗审稿总账](docs/audit/README.md)
- **科普与专题**：[高阶几何与智能物理科普系列（高中生可读）](docs/science/README.md) · [层级跃迁白话讲解（3 篇）](docs/tree/README.md) · [核心机制（7 语种）](docs/mechanism/README.md) · [全部 27 篇专题文章目录](docs/articles/README.md) · [分领域文档索引](docs/domains/README.md) · [V2 架构路线图](docs/roadmap/V2_CLOSED_LOOP_ARCHITECTURE.md) · [硬件移植指南](docs/PORTING_GUIDE.zh-CN.md)

<details>
<summary>配套视频（B 站 6 集）与知乎已发布文章链接</summary>

### B 站视频
- S1E01：https://www.bilibili.com/video/BV1JZUrzsEcm （FP4 与 INT4 比特平面对比）
- S1E02：https://www.bilibili.com/video/BV1AeUyzBE2B （`E8M0` 下溢与零浮点优化器）
- S1E03：https://www.bilibili.com/video/BV1czUyzNE6Y （基于 INT4 的超越函数与多精度计算）
- S1E04：https://www.bilibili.com/video/BV1HzUyzNESs （智能密度与事实压缩边界）
- S1E05：https://www.bilibili.com/video/BV1HzUyzNExN （连续精度量化与 Q/K/V 表示）
- S1E06：https://www.bilibili.com/video/BV1rzUyzNE9G （BF16 漂移反例与已知局限复盘）

### 知乎已发布文章
- 第 1 篇（列式 INT4 比特平面）：https://zhuanlan.zhihu.com/p/2118652283546293857
- 第 2 篇（INT4 通用函数与多精度）：https://zhuanlan.zhihu.com/p/2118771235714752922
- 第 3 篇（闭式阈值与 `ldexp` 均衡）：https://zhuanlan.zhihu.com/p/2118814679497820067
- 第 5 篇（Q/K/V 量化与正交旋转）：https://zhuanlan.zhihu.com/p/2118814807210121033
- 第 6 篇（连续精度与注意力序）：https://zhuanlan.zhihu.com/p/2118814917578995657

</details>

## 作者与致谢

作者：Keyao Zhang\*、Gemini Neon High\*（\*共同第一作者）。  
感谢在多轮独立审稿与测试中指出边界反例、算子差异与统计严谨性要求的同行和审稿工具。

## License

[MIT License](LICENSE)
