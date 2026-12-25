# 学术精读审计报告：`U12_C.1_Composable_INT4_Accelerators`

- **对应主张编号**：`C.1`（可组合 INT4 PE 能效–面积 Pareto）、`C.3`（UCMC-Silicon 零 FPU/SFU 纯整数核）
- **核心对比主题**：可组合 INT4 PE 能效面积 Pareto + UCMC-Silicon 零 FPU/SFU 核 vs Bit Fusion、Dynamic Stripes、FlexiBit、BitMoD、MFSA、AnyBCQ
- **核对我方文稿与账本**：
  - `04_ASPLOS2028_MICRO2027_Arch/paper/main.tex`（*When Does INT4 Silicon Win? An Energy--Area--Density Pareto Study of Composable Integer PEs, Memory Layouts, and Mixed-Precision Serving*，下称 **我方 C.1 稿**）
  - `15_MICRO2027_UCMCSilicon/paper/main.tex`（*UCMC-Silicon: A Zero-FPU Pure-Integer AI Accelerator Core Co-Designed for Strictly Causal Conformal Language Models*，下称 **我方 C.3 稿**）
  - `allint4-kit-repo/docs/prior_art/CLAIMS_VS_PRIOR_ART.md`（下称 **现行对照总表**）
- **精读完成清单（6/6 篇全部逐页读完，0 漏读）**：

| 序号 | arXiv ID | 论文简称与发表会议 | 总页数 | 实际已读页码 | 状态 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| 1 | `1712.01507` | **Bit Fusion** (ISCA 2018) | 12 | 1–12 | `COMPLETE` |
| 2 | `1706.00504` | **Dynamic Stripes** (arXiv 2017，扩展 Stripes MICRO 2016) | 3 | 1–3 | `COMPLETE` |
| 3 | `2411.18065` | **FlexiBit** (arXiv 2024/2025 v2) | 13 | 1–13 | `COMPLETE` |
| 4 | `2411.11745` | **BitMoD** (HPCA 2025) | 16 | 1–16 | `COMPLETE` |
| 5 | `2610.19645` | **MFSA** (arXiv Oct 2026) | 8 | 1–8 | `COMPLETE` |
| 6 | `2510.10467` | **AnyBCQ** (ICLR 2026) | 17 | 1–17 | `COMPLETE` |

---

## 0. 我方对应方案核心事实基线（来自正文原文核对）

为保证逐维对比零失真，先锁定我方两篇文稿的实际主张、数字与边界：

1. **我方 C.1 稿（`04_ASPLOS2028_MICRO2027_Arch`）**：
   - **核心范式**：分离三类问题——**(P1)** 精确 $\{4\text{b}, 8\text{b}\}$ 需求（`INT6_st` 不合格）、**(P2)** 仅整数质量受限推理、**(P3)** 跨格式推理（允许 `FP4-E2M1`）。
   - **理论结果**：Theorem 1（多精度单纯形相界，覆盖 $w\in\{2,3,4,6,8\}$ 与 $B\in\{53..56\}$）；Proposition 1（$|D|=15, 15^2=225<256$ 鸽巢下界 + Sylvester 秩不等式证明精确 INT8 在 FP4-E2M1 上至少需 $m\ge 5$ 个乘积、精确 INT4 至少需 $m\ge 3$ 个乘积）；**Theorem 2（3-Tile 串行 KKT 三分法）**，给出共同时钟下可组合密度生存门槛 $c_{\min} = 4ab/[a+(4-s)b]$（等价面积条件 $4A_c < 3A_s + A_b$，$s=1$ 为共享 4b）；Theorem 3（Q32 整数精确累加的 2-adic 整性条件 $e_X+e_W+26-\delta+\nu_2(|d_g m_X m_W|)\ge 0$ 与非对称无溢出充要条件 $\sum_{Q_g>0} Q_g \le 2^{63}-1, \sum_{Q_g<0} Q_g \ge -2^{63}$）。
   - **综合与实验**：Yosys 0.72 + ABC pre-layout 双 PDK 综合共 102 次（ASAP7 7nm / Nangate 45nm 各 51 模块，含 7 个 64-lane 连接 4-tile 集群 `Pipe5` + `Cl4_FP4_FP32`、23b 消融、Karatsuba `INT4_Kar3`、延迟偏移 `INT4_DefCorr`、门控异构 `HET_ICG`、64-lane `InterCl_Steer`、160b 精确回放 `Rep160`）。发现独立 PE 生存优势（7nm +13.18%）在连接边界因 $+3.42\,\mu\text{m}^2$/lane 集成税（12% 来自 23b Q32 位宽，88% 来自可组合移位加边界时序放大）塌缩至 **+0.012%**（7nm 共同时钟）与 **-1.85% Case (iii)**（45nm）；引入 2:2 切分 `Sp22` 后，零路由开销 5-vertex 凸包下 `I4st+Sp22` 直接击败 `I4_c`（+0.37% 共同时钟 / +2.66% 分配时钟）；在 Qwen $+7.5\%$（$q=2.174\%, A\le 519$）上全局异构路由盈亏平衡点为 $h^* = 4.63\,\mu\text{m}^2$/lane（实测 `InterCl_Steer` 为 $7.18$）。另有 H20 位平面流式读取（最高 $1.735\times$）vs DP4A 软解包退化（$0.655\times$–$0.761\times$）、P800 内核与 8×P800 观测性服务研究，以及 $2.67\text{T}$ 组混合精度 Q32 审计（0 失败）。
   - **自承局限**：全部为 pre-layout 综合（无 P&R 寄生与时钟树）、亚 1% 敏感区间、综合/内核/审计/服务分属不同子系统而非单颗流片 ASIC。

2. **我方 C.3 稿（`15_MICRO2027_UCMCSilicon`）**：
   - **核心范式**：面向无 `RMSNorm`/`RoPE`/`Softmax`/`SwiGLU` 的因果共形递归语言模型 `UCMC-Ω v2`，在计算核内部消除 IEEE FPU 与超越函数 SFU（词表交叉熵与 host 梯度转换留在 host 侧），纯整数逻辑处理共享 `E8M0` 块指数。
   - **六大整数引擎**：双射有符号/无符号 4-lane `dot4` `INT4`→`INT40` 脉动 PE（1-bit `a_signed`/`w_signed` 控制，4 波次精确 INT8×INT8，6 波次精确 INT12×INT8）、跨块 `E8M0` 对齐器、`+3` 保护带 Mitchell 对数 $\tau^*(K)$ 动态切片控制器、无乘法器 7 级 SDF $H_{128}$ 蝶形、3 级防溢出因果共形混合器/双线性门（Q1.14，16 项 ROM 倒数最大相对误差 0.7800%）、统一 `+14` Q1.14 纯移位 `E8M0` L1-EMA 优化器（先单通道归一化更新再 64 通道共享指数打包，De Bruijn LFSR 随机舍入）。
   - **综合与实验**：Yosys 0.72 + ABC 在 ASAP7 7nm 与 Sky130 130nm 综合 28 模块（含 9 个完整 4×4 核：`ucmc_core_top` $4716.0\,\mu\text{m}^2$ @ $364.3\,\text{MHz}$ vs `BF16-AllPipe` $5848.7\,\mu\text{m}^2$ @ $383.2\,\text{MHz}$、同模型 `BF16-UCMC` $5223.6\,\mu\text{m}^2$ @ $375.2\,\text{MHz}$、仅推理 `INT8+SFU` $3524.6\,\mu\text{m}^2$ @ $339.2\,\text{MHz}$）；226,896 周期 Yosys 门级网表仿真 0 失配（含 2,560 周期 4 步核心微内核集成轨迹）；5-seed 0.92M 参数 Python 标准库语料小模型训练（$T=128$ 追踪 `UCMC-BF16` 在 $-0.016\pm 0.015$ nats 内，$T=512$ 尾段 384–511 胜未适配 RoPE 的 `Legacy BF16` $-0.444$ nats，但 $T=128$ 短距落后 $+0.591$ nats 即 +80.6% 困惑度）；128 核解析外推（$S_{\text{avg}}=2.05$ 时同面积训练加速 $1.18\times$–$1.28\times$ vs `AllPipe`、$1.08\times$ vs `BF16-UCMC`，MHA 解码 $2.92\times$–$3.19\times$，但 dense prefill 仅 $0.52\times$ vs `INT8+SFU`，`INT8+GQA+4b KV` 解码仅 $0.59\times$）。

---

## 1. 逐篇 9 维度全量精读审计

---

### 论文 1：Bit Fusion (`1712.01507`, ISCA 2018)

- **全名**：*Bit Fusion: Bit-Level Dynamically Composable Architecture for Accelerating Deep Neural Networks*
- **作者与机构**：Hardik Sharma, Jongse Park, Naveen Suda, Liangzhen Lai, Benson Chau, Vikas Chandra, Hadi Esmaeilzadeh（Georgia Tech, Arm, UCSD）
- **精读范围**：第 1–12 页（全文完）

#### (1) 核心问题与适用前提
- **核心问题**：DNN 超过 99% 运算为乘加（Fig. 1 表格：AlexNet 99.8%、ResNet-18 99.9%、LSTM/RNN 99.9%），且无损精度所需位宽在模型间与层间剧烈变化（1/2/4/8-bit，Fig. 1(a) 显示 8 个基准平均 97.3% MAC 可在 $\le 4$ bit 下完成）。固定位宽加速器必须按最坏位宽设计，导致低比特层计算与访存效率浪费。
- **适用前提**：面向**定点/整数 DNN 推理**（CNN 与 RNN/LSTM）；层内位宽一致（区块级配置，虽宣称 ISA 支持层内分块但未评测层内动态混合）；操作数位宽为 **2 的幂次**（2/4/8/16-bit，可非对称组合如 8b×2b、4b×2b）；不涉及浮点格式、分组微缩放（block scaling）或训练反向/优化器。

#### (2) 数学原理、精确公式/定理与证明深度
- **无形式化定理证明**，核心为递归基-4（2-bit 步长）乘法分解恒等式（Section III-B，p.5 Eqs. (1)–(3)）：
  $$A_{2n} = 2^n (A_{2n})_{\text{hi}} + 2^0 (A_{2n})_{\text{lo}}, \quad B_{2n} = 2^n (B_{2n})_{\text{hi}} + 2^0 (B_{2n})_{\text{lo}} \quad (1)$$
  $$A_{2n} \times B_{2n} = 2^{2n}(A_{2n})_{\text{hi}}(B_{2n})_{\text{hi}} + 2^n(A_{2n})_{\text{hi}}(B_{2n})_{\text{lo}} + 2^n(A_{2n})_{\text{lo}}(B_{2n})_{\text{hi}} + 2^0(A_{2n})_{\text{lo}}(B_{2n})_{\text{lo}} \quad (2)$$
  非对称位宽分解（Eq. (3)）：
  $$A_{2n} \times B_n = 2^n (A_{2n})_{\text{hi}} B_n + 2^0 (A_{2n})_{\text{lo}} B_n \quad (3)$$
- **地址生成公式**（Section IV-A，p.6 Eq. (4)）：$\text{Address} = \text{base} + \sum_{\text{id}} (\text{loop\_iterator}[\text{id}] \times \text{stride}[\text{id}])$。
- **理论深度评价**：纯算术递归恒等式与微架构权衡；未建立多精度工作负载分布下的解析能效相界、未分析可组合 PE 与异构静态阵列（`INT4_st + INT8_st`）的凸包生存条件。

#### (3) 数值格式、编码、尺度与比特开销
- **基本算术原语（BitBrick）**：2-bit 输入 `x2b`, `y2b` 搭配每操作数 1-bit 符号控制信号 `sx`, `sy`（Fig. 5, p.3）。当 `s=1` 时表示有符号 $[-2, 1]$，当 `s=0` 时表示无符号 $[0, 3]$；硬件先将 `x2b`/`y2b` 符号扩展为 3-bit 有符号数 `x'3b`/`y'3b`，再用 3-bit 有符号乘法器生成 6-bit 乘积 `p6b`。这正是混合符号多片分解（MSB 有符号、低位无符号）的直接硬件原语。
- **支持位宽**：2/4/8/16-bit 及非对称组合（8×2、4×2、4×1 等；1-bit 二值映射至 2-bit BitBrick）。
- **累加器与尺度**：柱底与脉动转发采用 **32-bit 整数部分和**（Fig. 4, p.3–4）；未包含每组缩放因子（E8M0/FP16 scale）或浮点对齐逻辑；元数据仅由区块头 `setup` 指令指定操作数位宽，无逐元素/逐组比特开销。

#### (4) 核心算法、在线/离线开销与复杂度
- **时空混合融合（Spatio-Temporal Fusion）**（Section III-C, p.5）：
  - 若全空间融合支持 16-bit 需 64 个 BitBrick，导致单 Fusion Unit 需 128-bit 宽 SRAM 访问，缓冲区面积过大；若全时间（temporal）复用（如 Loom），移位器与累加器占总面积约 90%。
  - 折中方案：**16 个 BitBrick 空间融合构成 1 个 Fusion Unit**（单周期执行 16×(2b×2b)、4×(4b×4b)、4×(8b×2b) 或 1×(8b×8b)），再叠加 **4 周期时间循环**支持 16-bit×16-bit。
  - Fig. 10（p.5，商业 45nm 综合）量化对比 16-BitBrick Fusion Unit vs Temporal 设计：面积 $1394\,\mu\text{m}^2$ vs $4905\,\mu\text{m}^2$（**3.5× 面积缩减**，其中寄存器缩 16.0×、移位加缩 3.2×）；功耗 $538\,\text{nW}$ vs $1712\,\text{nW}$（**3.2× 功耗缩减**）。
- **Fusion-ISA 与编译优化**（Section IV, p.6–7）：块结构 32-bit ISA（Table I：`setup`, `block-end`, `loop`, `ld-mem`/`st-mem`, `rd-buf`/`wr-buf`, `compute`, `gen-addr`），单层仅需 30–86 条指令，摊薄冯诺依曼开销；支持离线循环重排（切换 IS/OS/WS）、循环分块（tiling）和层融合（layer fusion）。

#### (5) 硬件/内核/系统实现
- **微架构**：2D 脉动阵列，由 Fusion Unit 组成（Fig. 3, p.3）；每行边界放共享 IBUF，每个 Fusion Unit 配本地 WBUF，底部配 OBUF + 柱级累加器/池化/激活单元；通过输出寄存器 + 多路选择器向变位宽 Fused-PE 喂数以减少 SRAM 访问次数。
- **综合与仿真工具**：Verilog RTL，**Synopsys Design Compiler (L-2016.03-SP5)** + 商业 45nm 标准单元库综合；自研周期精确模拟器（与 Verilog 周期对齐）；CACTI-P 建模 SRAM；与 Eyeriss 对比采用相同 1.1 mm² 计算面积、5.87 mm² 芯片面积、500 MHz、112 KB SRAM；与 Stripes 对比按 45nm 缩放后每 tile 1.1 mm² 计算面积（512 Fusion Units 替代 4096 SIPs，980 MHz）；与 GPU 对比缩放到 16nm（0.86× 电压、0.42× 电容，保持 500 MHz），配置 4096 Fusion Units + 896 KB SRAM，面积 5.93 mm²、功耗 895 mW。

#### (6) 实验规模、模型、基准与精确量化结果
- **模型规模**（Table II, p.8）：8 个经典小型 CNN/RNN，非现代 LLM：AlexNet (2678 Mops, 116.3 MB, 2× wide 4b/1b 量化版)、ResNet-18 (4269 Mops, 13.0 MB, 2× wide)、CIFAR-10 (617 Mops)、VGG-7 (317 Mops)、SVHN (158 Mops)、LeNet-5 (16 Mops)、RNN/PTB (17 Mops)、LSTM/PTB (13 Mops)。
- **关键量化结果**（Section V-B, p.8–10）：
  - **vs Eyeriss (45nm 同面积/同频)**（Fig. 13）：几何平均 **3.9× 加速**（范围 1.9× AlexNet/ResNet-18 至 13.0× CIFAR-10）、**5.1× 能耗降低**（1.5× AlexNet 至 14.0× CIFAR-10）。能耗分解（Fig. 14）显示 Bit Fusion 与 Eyeriss 均有 >80% 能耗在片上/片外存储，Bit Fusion 消除 PE 内 Register File 后 DRAM 占比升至 65.8%–75.4%。
  - **vs Stripes (45nm 同面积/同频)**（Fig. 18）：几何平均 **2.6× 加速**（实际表格 geomean 2.61×，1.8× AlexNet/SVHN 至 5.2× LeNet-5）、**3.9× 能耗降低**（表格 geomean 3.97×，2.7× 至 7.8×）。
  - **vs Pascal GPU (16nm 缩放)**（Fig. 17）：相对 Tegra X2 (FP32) 平均 **16× 加速**（Titan Xp INT8 为 19×），即 895 mW 的 Bit Fusion 仅比 250 W Titan Xp INT8 慢约 16%。
  - **敏感性**（Fig. 15–16）：带宽扩 4× 平均加速 1.6×（正文 p.9 称 1.6×，图内表格 geomean 128→512b 为 2.86×），batch 从 1 扩到 256 平均加速 2.7×（RNN/LSTM 达 21.4×/21.1×）。

#### (7) 对方方案的已知局限与盲区
1. **无现代 LLM 挑战**：无分组微缩放（E8M0/FP16 per-group dequant）、无离群值旋转、无 Attention/KV 瓶颈、无非 2 次幂位宽（INT3/INT6/FP6）与任何浮点格式支持。
2. **仅与固定 16-bit（Eyeriss）和单边 bit-serial（Stripes）对比**：从未对比同面积下的“静态 INT4 + 静态 INT8 异构切分阵列”或“静态 INT6 阵列”，直接默认空间可组合 PE 在所有混合比例下都赢。
3. **无训练支持**：无反向转置双轴阻塞、无优化器硬件、无精确跨块缩放累加审计。
4. **仅综合与估算，无 P&R**：45nm 综合后通过理想公式缩放到 16nm 对比 GPU，未计入先进工艺线延迟、时钟树与高扇出路由拥塞。

#### (8) 与我方对应方案的硬核逐维对照
- **本质重叠（他们早已确立的先驱）**：
  - **混合符号位切片乘法原语**：Bit Fusion 的 BitBrick（1-bit per-operand sign control `sx`, `sy` 符号扩展实现 MSB 有符号 + 低位无符号无洞双射分解）与我方 C.1 稿 `INT4_comp` 及 C.3 稿 `ucmc_int4_systolic_pe`（`a_signed`/`w_signed` 1-bit 控制）在算术原语与硬件机制上属于**直接沿袭**（我方 C.3 稿 Section 2.1 已明确承认 “Building on BitFusion's signed/unsigned composable multiplication”）。
  - **时空混合融合组织**：Bit Fusion 的 16×2b 空间融合 + 4 周期时间融合 vs 我方 16-lane/4-lane 空间 INT4 PE + 4 波次时间组合 INT8，均属同一架构家族。
- **对方领先我们之处**：
  - Bit Fusion 提供了完整的 **Fusion-ISA + 编译器循环变换（重排/分块/层融合）+ 周期精确端到端模拟器**，以及 Synopsys DC 商业工艺综合；我方 C.1 稿没有完整 ISA/端到端周期精确整芯模拟，仅做 64-lane 连接集群综合与分析外推。
  - Bit Fusion 支持细粒度至 **2-bit** 原生融合（16× 并行度），我方 C.1 重点落在 4-bit 基准原语。
- **我方真实增量（对方未涉及）**：
  - **面向现代 LLM 的负结果/边界定理（C.1 稿）**：Bit Fusion 从未检验“可组合 INT4 面对静态 `INT4_st + INT8_st` 异构阵列的生存条件”。我方 Theorem 2 + 连接集群 `Pipe5` 综合证明了 standalone PE +13.18% 优势在连接边界崩塌至 +0.012%（7nm）/ -1.85%（45nm），并给出全局路由盈亏平衡 $h^*=4.63\,\mu\text{m}^2$/lane 与 2-adic Q32 精确累加边界。
  - **完整训练+优化器+块缩放闭环（C.3 稿）**：Bit Fusion 完全没有 E8M0 块缩放、反向 dX/dW 阻塞和纯整数优化器。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与方向 A 启示
- **判定核查**：`C.1` 的硬件原语判定 **`P`** 完全正确；但应注明 C.1 的真正差异化不在“发明可组合 INT4 PE”（那是 Bit Fusion 2018 的工作），而在“**用 KKT 定理与连接边界综合证伪无条件可组合优势，并界定其存活窗口**”。
- **对方向 A 的启示**：下一代原生整数芯片绝对不要重复写“我们发明了可组合 INT4 乘法器”的故事（必被审稿人用 Bit Fusion 2018 秒拒）；必须把故事建立在 **LLM 时代的新物理矛盾（E8M0 块缩放、跨集群连接/路由税、与静态切分/MXFP4 的精确相界）** 上，并补齐 ISA/数据流级的完整验证。

---

### 论文 2：Dynamic Stripes (`1706.00504`, arXiv 2017)

- **全名**：*Dynamic Stripes: Exploiting the Dynamic Precision Requirements of Activation Values in Neural Networks*
- **作者与机构**：Alberto Delmas, Patrick Judd, Sayeh Sharify, Andreas Moshovos（University of Toronto）
- **精读范围**：第 1–3 页（全文完）

#### (1) 核心问题与适用前提
- **核心问题**：原版 Stripes（MICRO 2016）通过离线 profiling 为每层设定固定的定点激活位宽，运行期无法利用输入数据相关的更窄有效位范围（即一组同时处理的激活中可能存在大量公共前导 0 和尾随 0）。
- **适用前提**：面向 CNN 推理；**仅对激活值做 bit-serial 动态精度检测**（假设激活经 ReLU 后为非负数，p.2：“assuming that all neurons are positive”），权重保持固定 16-bit 并行输入；无浮点、无块缩放、无训练。

#### (2) 数学原理、精确公式/定理与证明深度
- **无定理/证明**，核心逻辑为逐位按位或（Bitwise OR）边界检测（Section III, p.2）：
  - 对一组并发激活 $n_i$（$i \in [0, 255]$ 或子组 16 个激活），计算每个比特位 $j \in [0, 15]$ 的逻辑或：
    $$\mathrm{OR}_j = \bigvee_{i} n_{i,j}$$（原文印刷写作 $\sum_{i=0}^{255} n_{i,j}$ 表示逻辑 OR）。
  - 对 $\mathrm{OR}_j$ 做 leading-1 检测得到最高有效位 $n_H$，反转优先级做 trailing-1 检测得到最低有效位 $n_L$。有效比特数压缩为 $n_H - n_L + 1$。
- **Section V（p.3）的 MSP2 启发式**：基于 Bit-Pragmatic（只处理 1-bit，跳过 0-bit），按层通过梯度下降 profiling 确定保持 100% 精度所需保留的最重要 2 的幂次个数（MSP2，如 AlexNet 各层为 `5,5,5,3,3`，低于定长 `9,8,5,5,7`），运行期仅发送每个神经元最高 $n$ 个为 1 的 bit 偏移。

#### (3) 数值格式、编码、尺度与比特开销
- **数据格式**：16-bit 定点权重 + 16-bit（或 8-bit）无符号定点激活，运行期动态截取窗口 $[n_L, n_H]$。
- **额外信令开销**（Section III, p.2）：每 16 个激活组成的子组需 4 根线传当前 bit 偏移 `offset` + 1 根 `EOG`（End of Group）信号线，即每子组 **5 根额外连线**（8-bit 例子为每偏移 3-bit）。无缩放因子存储。

#### (4) 核心算法、在线/离线开销与复杂度
- **在线开销**：Dispatcher/Transposer 端增加级联 OR 门树 + leading-1/trailing-1 优先级编码器 + 倒计数器和比较器；SIP 单元（Fig. 3, p.2）在加法树输出端增加一个按 `sB` 控制的可变左移位器（用于把任意起始偏移 $n_H$ 对齐到累加器 $A$）。
- **同步瓶颈（原文明确承认，p.2–3）**：当 256 个激活拆分为 16 个 16-激活子组时，所有 16 个子组必须**锁步等待最慢子组完成**才能推进下一批 256 个激活（除非改写 dispatcher 和 synapse buffer 支持独立子组访问，代价是额外面积和访存带宽）。这与我方 C.3 稿中 64 列动态切片锁步填充（38.5%–44.5% padding）遇到的是**完全同源的细粒度动态位宽同步木桶效应**。

#### (5) 硬件/内核/系统实现
- **实现层级**：仅 **扩展自 Stripes 的周期精确性能模拟器**（Section IV, p.2），**无 RTL 综合、无面积/功耗/频率数据、无物理实现**。阵列结构继承 Stripes：16 个 tile，每 tile 为 16×16 网格（256 个 SIPs，每 SIP 并行处理 16 个权重与 16 个 1-bit 激活）。

#### (6) 实验规模、模型、基准与精确量化结果
- **基准模型**（Table I, p.3）：6 个小型图像分类 CNN（AlexNet, NiN, GoogLeNet, VGG-2, VGG-S, VGG-19）。
- **加速比（Table I, p.3）**：
  - 相对原版 Stripes：**GeoMean 1.41×**（AlexNet 1.29×、NiN 1.30×、GoogLeNet 1.56×、VGG-2 1.43×、VGG-S 1.62×、VGG-19 1.27×）。
  - 相对 DaDianNao：**GeoMean 2.61×**（范围 1.71× VGG-19 至 3.28× VGG-S）。
- **Section V Pragmatic + MSP2 实验（仅 AlexNet）**：相对 DaDianNao 达 **3.91×**（2b-1R Pragmatic，原始全发送为 3.26×），全范围移位器下达 **4.83×**。

#### (7) 对方方案的已知局限与盲区
1. **无面积、功耗与时序评估**：3 页短文完全缺失综合结果，无法判断可变移位器与 OR 检测逻辑的 PPA 代价。
2. **仅限非负 ReLU 激活 + 固定 16-bit 权重**：现代 LLM 激活（SiLU/GELU/线性投影）含双极性符号且有通道离群值，直接对 16 个激活取 OR 会被单个离群值撑满最高位，且权重端完全无法享受到低比特吞吐和带宽收益。
3. **无块缩放、无训练、无异构阵列对比**，且子组锁步同步损失吞吐。

#### (8) 与我方对应方案的硬核逐维对照
- **本质重叠**：运行期按组检测有效比特数以缩短动态计算周期的思想，以及由此引发的“多子组锁步木桶填充”问题，在 Dynamic Stripes 2017 中已非常清晰。
- **对方领先我们之处**：几乎没有（仅历史先驱地位——在激活侧早于我们 9 年提出运行期组级动态位宽检测）。
- **我方领先之处**：
  - **C.1 稿**：覆盖 102 次双 PDK 综合、双边（权重+激活）位宽、现代 8B LLM 质量标定、KKT 集成塌缩与连接集群面积/能耗建模，远超 3 页纯周期模拟短文。
  - **C.3 稿**：处理双极性有符号权重+激活、用 `H128` 压平离群值后在**权重侧步边界分桶排序（bucket-sort）**把锁步填充从 38.5% 压到 $\le 1.53\%$（而 Dynamic Stripes 在激活侧无法离线排序，只能硬扛锁步同步等待），且给出 28 模块双 PDK 综合与门级验证。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与方向 A 启示
- **判定核查**：作为 bit-serial 动态精度早期先驱，`1706.00504` 支持维持 `C.1` 的 `P`（概念先驱），但它对现代 LLM 位并行/块缩放架构的直接威胁远小于 FlexiBit、BitMoD 与 MFSA。
- **对方向 A 的启示**：Dynamic Stripes 再次印证了一个架构铁律——**动态可变精度如果在激活侧做，必然撞上无法重排的锁步同步墙；只有在权重侧做（如我方 C.3 的步边界分桶排序）才能彻底消解同步填充**。

---

### 论文 3：FlexiBit (`2411.18065`, arXiv v2 Jun 2025)

- **全名**：*FlexiBit: Fully Flexible Precision Bit-parallel Accelerator Architecture for Arbitrary Mixed Precision AI*
- **作者与机构**：Faraz Tahmasebi, Yian Wang, Benji Y.H. Huang, Hyoukjun Kwon（UC Irvine）
- **精读范围**：第 1–13 页（全文完）

#### (1) 核心问题与适用前提
- **核心问题**：现代 LLM 量化涌现出大量**非 2 次幂浮点位宽**（FP6 E3M2/E2M3、FP5 E2M2）以及同位宽下的**多种指数/尾数格式变体**（FP4 E2M1/E1M2/E3M0、FP8 E4M3/E5M2）和混合格式（FP16×INT4）。现有商用硬件（H100/TPUv4）仅支持固定 2 次幂预设格式，运行 FP6 需零填充上转到 FP8/FP16（例如 FP6 填进 FP16 逻辑利用率暴跌 73%，Fig. 1(c)），而传统 bit-serial（Stripes/Cambricon-P/BitMoD）因按位串行在 70B/175B 大模型上延迟过高。
- **适用前提**：面向大规模 LLM（BERT/Llama-2-7B/70B/GPT-3）的**层/算子级统一格式推理**（控制信号由编译器离线生成存入 CSR，重配置 <100 周期，忽略不计）；外积风格 PE，支持 WS/OS 数据流切换；同时覆盖 FP、INT 和 OCP MX 格式。

#### (2) 数学原理、精确公式/定理与证明深度
- **无形式化定理证明**，核心为标准浮点乘加展开与隐含 1（implicit-1）解耦恒等式（Section 2.1, p.2–3；Section 3.4, p.6–7, Fig. 5）：
  - 浮点乘法：$A \times B = (-1)^{s_A \oplus s_B} (1.0 + 0.m_A)(1.0 + 0.m_B) \cdot 2^{e_A + e_B - \text{bias}}$。
  - **隐含 1 优化**（Fig. 5, p.7）：若把隐含 1 直接并入尾数生成 AND 原语，2-bit×3-bit 尾数原语数会从 $2\times 3=6$ 暴涨到 $3\times 4=12$（翻倍）。FlexiBit 利用 $(1 + 0.m_A)(1 + 0.m_B) = m_A m_B + m_B \cdot 2^{P_M(A)} + \{1, m_A\} \cdot 2^{P_M(W)}$，先用 FBRT 算纯小数尾数积 $P_{\text{FBRT}}$，再两步移位加回权重与激活（$P_{\text{step1}} = P_{\text{FBRT}} + (W \ll P_M(A))$，$P_{\text{final}} = P_{\text{step1}} + (\{1, A\} \ll P_M(W))$）。
  - **位打包映射公式**（Section 4.1, p.8）：对 64-bit 零填充输入，第 $i$ 有效位映射到紧凑输出位置 $j = \text{start\_idx} + i - \lfloor i/8 \rfloor \times (8 - \text{precision})$。
  - **MX 点积**（p.3）：$C = X(A) X(B) \sum_{i=1}^K P_i(A) P_i(W)$（通过 PE 内两个专用 scale 寄存器支持）。

#### (3) 数值格式、编码、尺度与比特开销
- **全格式支持**：任意位宽与任意 $(S, E, M)$ 划分的 FP（如 FP32/16/12/8/6/5/4）与 INT（跳过 FBEA 和指数归一化模块），并支持混合精度（如 `[W, A] = [4,6], [5,6], [6,8], [6,12], [12,16]` 共 13 种评测组合）及 MX 共享尺度。
- **PE 寄存器与数据宽参数**（Table 1, p.4）：经面积-吞吐权衡选定 `reg_width = 24` bits（权重/激活寄存器），`R_M = 12`、`R_E = 12`、`R_S = 12`，原语生成器/FBEA/累加器/CST 宽度均为 `144` bits。
- **无零填充紧凑布局**：片上 SRAM 通过 64-to-64 crossbar **Bit Packing Unit (BPU)** 消除非 2 次幂零填充（仅占整芯面积 0.2%，Fig. 14(b)）。

#### (4) 核心算法、在线/离线开销与复杂度
- **核心微架构模块**（Section 3, p.4–7）：
  1. **Separator**（24×12 crossbar）：将紧密打包的输入动态切分为 Sign / Exponent / Mantissa（Code 1）。
  2. **Primitive Generator**（双 crossbar + AND 阵列）：按升序输出 $P_A(i, j) = A_i \land W_j$（Code 2）。
  3. **FBRT（Flexible Bit Reduction Tree）**：将 MAERI 的 ART 扩展到**比特级**，肥树节点带同层相邻跨父节点连线（additional links），每个开关支持 4 大类 6 种模式：`D`（分发）、`C2/C3`（2/3 路拼接）、`A2/A3`（2/3 路加法）、`CA`（拼接-加），带可配置移位量（Fig. 4, p.6；Code 3 编译器离线生成控制码，零运行期开销）。
  4. **FBEA（Flexible Bit Exponent Adder）**：分段进位链加法器（全加器间插入 MUX 打断进位链，Fig. 6, p.7）。
  5. **ENU + CST（Concat-Shift Tree）+ ANU**：指数差对齐、可重构移位拼接树（Fig. 7）与累加归一化。
- **重配置与编译开销**：控制器 + CSR 仅占整芯面积 0.2%，层间广播重配置 <100 周期。

#### (5) 硬件/内核/系统实现
- **工业级 Post-PnR 流程**（Section 5.2, p.9）：SystemVerilog RTL → **NanGate 15nm + Cadence Innovus Post-PnR 布局布线**（明确计入 12% 阵列级布线开销和 6% PE 级布线开销，p.10）+ Accelergy 能耗建模 + 自研周期精确模拟器（与 RTL 仿真精度对齐达 **96% on BERT-base、99% on Llama-2-7B**，Fig. 9）。
- **四种系统配置**（Table 2, p.8）：Mobile-A (1K PE, 32×32, 3MB SRAM, 16GB/s)、Mobile-B (4K PE, 64×64, 6MB, 16GB/s)、Cloud-A (8K PE, 128×64, 24MB, 128GB/s HBM)、Cloud-B (16K PE, 128×128, 48MB, 128GB/s HBM)，每 PE 本地 buffer 0.18 KB。

#### (6) 实验规模、模型、基准与精确量化结果
- **模型**（Table 3, p.9）：BERT-base (L=12, H=768)、Llama-2-7B (32, 4096)、Llama-2-70B (80, 8192)、GPT-3 (96, 12288)，统一输入序列长度 2048（prefill/GEMM 风格）。
- **核心 PPA 结果**（Section 5.3, p.9–11）：
  - **vs TensorCore-like & FP 扩展版 BitFusion**（非 2 次幂为主的 13 种精度平均）：延迟降低 **59%**（vs TensorCore）和 **31%**（vs BitFusion）；能耗降低 **66%** 和 **33%**；单位面积性能（Perf/Area）平均提升 **28%** 和 **34%**（摘要报告在 Cloud 规模 GPT-3 FP6 上分别高 **1.66×** 和 **1.62×**）。BitPacking 单独贡献 **26%** 平均延迟降低（Fig. 11）。
  - **重要反面结果（p.9 Section 5.3.2 原文承认）**：在 2 次幂精度 `[8, 8]` 和 `[4, 4]` 下，**固定 TensorCore 略胜 FlexiBit**！
  - **vs bit-serial（Cambricon-P & BitMoD）**（Table 4–5, p.10）：
    - Mobile-A 面积与功耗（Table 5）：FlexiBit **18.62 mm² / 873.48 mW** vs BitMoD **4.70 mm² / 629.76 mW** vs Cambricon-P **5.11 mm² / 122.15 mW**（FlexiBit 面积是 BitMoD 的 **3.96×**！）。
    - Cloud-B 上 Llama-2-70B（Table 4）：FlexiBit 延迟 **4.78 s**（7.9× 快于 BitMoD 的 37.78 s，52× 快于 Cambricon-P 的 249.28 s），但能耗 **97.70 μJ**（比 BitMoD 的 36.18 μJ 高 **2.7×**，比 Cambricon-P 的 4.65 μJ 高 **21×**），最终 EDP 为 **467.01 μJ·s**，优于 BitMoD (1366.88，低 **2.9×**) 和 Cambricon-P (1159.15，低 **2.48×**)。
  - **面积分解**（Fig. 14, p.11）：Mobile-A 下 PE Array 占 50.4%，SRAM 占 49.3%，Bit Packing 0.2%，Controller 0.2%；PE 内部 FBRT + Primitive Generator 约占 PE 面积 50%，`reg_width=24` 时单 PE 面积在 ~9,000 $\mu\text{m}^2$ 量级（相对 TensorCore PE 明显更肥，Fig. 14(a) 显示其与 TensorCore PE 的面积对比及不同 `reg_width` 下的超线性增长）。

#### (7) 对方方案的已知局限与盲区
1. **绝对 PE 面积巨大、能效劣于轻量方案**：为支持“任意非 2 次幂 EXMY 切分”，Crossbar + FBRT + CST 使 Mobile-A 芯片面积高达 18.62 mm²（BitMoD 的 3.96×），且 70B 推理能耗是 BitMoD 的 2.7×。
2. **摘要与正文数字存在轻微内部不一致**：摘要声称比 TensorCore/BitFusion 仅多 0.5%/1% 面积（p.2：“requires only 0.5% and 1% more hardware and area”），同时摘要 p.1 末句出现疑似笔误（“3.9× higher performance per area compared to a state-of-the-art bit-parallel architecture” 应指 bit-serial），而 Table 5 与 Fig. 14(a) 显示 PE 内部灵活逻辑占 50%，且在 `[4,4]`/`[8,8]` 上单位面积性能反被 TensorCore 击败。
3. **仅测推演延迟/面积，完全未评模型精度（PPL/Accuracy）与真实数值对齐**：未验证其 FP20/任意精度累加在大模型上的数值稳定性或 MX 跨块误差，也未涉及训练、反向、非线性或优化器。
4. **未对比静态异构切分阵列或 `INT6_st`**：所有实验在单一均匀高精度/低精度 `[W,A]` 配置下比较，未探讨层间混合精度工作负载下的 KKT 最优阵列配比。

#### (8) 与我方对应方案的硬核逐维对照
- **本质重叠**：与我方 C.1 稿均以“消除非对称/多精度硬件利用率损失”为出发点，均支持 INT 与 MX 格式、均对比 Bit Fusion、均评估非 2 次幂（如 6-bit）对 4-bit/8-bit 的冲击。
- **对方显著领先我们之处**：
  1. **物理实现签核深度**：FlexiBit 完成了 **NanGate 15nm + Cadence Innovus Post-PnR**，实测了 12% 阵列布线开销与 6% PE 布线开销，而我方 C.1 和 C.3 目前都停留在 Yosys+ABC pre-layout 综合。
  2. **格式覆盖广度**：FlexiBit 原生位并行支持 FP5/FP6/FP4/FP8/INT 任意 EXMY 组合，避免了上转填充。
  3. **模拟器与 RTL 校准**：RTL vs 周期模拟器 96%–99% 校准。
- **我方真实领先/差异之处**：
  1. **能效与面积极简性**：我方 C.1 的纯整数 `INT4_comp`（7nm $25.95\,\mu\text{m}^2$/lane，连接集群 $35.69\,\mu\text{m}^2$/lane）无 crossbar/FBRT/CST 巨型重配置网络；正如 FlexiBit 自己承认的，它在 `[4,4]`/`[8,8]` 2 次幂点上会被专用固定单元击败。
  2. **质量-硬件联合闭环与负结果理论**：我方 C.1 稿有严格的 3-way held-out 真实 8B 模型（Llama-3.1-8B / Qwen3-8B）硬件位精确精度标定、KKT 3-tile 集成塌缩证明与 2.67T 组 Q32 精确结合律审计；FlexiBit 零质量实验、零精确结合律保证。
  3. **训练闭环（C.3 稿）**：FlexiBit 仅做推理 GEMM，不涉及反向或优化器。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与方向 A 启示
- **判定核查**：进一步夯实 `C.1` 硬件原语为 **`P`**；同时警示我方 C.1 稿“用 Yosys pre-layout 综合谈 0.012%–2.66% 级面积边界”在顶会（ASPLOS/MICRO）评审面前极易被拿来与 FlexiBit（Innovus Post-PnR 15nm）和 MFSA（Innovus Post-Route 28nm）对比物理可信度。
- **对方向 A 的启示**：(1) 必须将核心模块（尤其是 `Cl4_I4c_Pipe5`、`Cl4_Sp22_Pipe5`、`ucmc_core_top`）推进到 **OpenROAD Post-P&R** 签核，否则 <5% 的 Pareto 差异无法说服体系结构审稿人；(2) FlexiBit 的惨痛面积教训（Mobile-A 18.62 mm²）从反面证明“追求任意非 2 次幂 EXMY 全灵活”的硬件税过重，坚持 **窄而干净的 2 次幂原生整数原语 + 精确 KKT 异构边界** 才是高密度硅片的正确方向。

---

### 论文 4：BitMoD (`2411.11745`, HPCA 2025)

- **全名**：*BitMoD: Bit-serial Mixture-of-Datatype LLM Acceleration*
- **作者与机构**：Yuzong Chen, Ahmed F. AbouElhamayed, Xilai Dai, Yang Wang, Marta Andronic, George A. Constantinides, Mohamed S. Abdelfattah（Cornell, Microsoft Research, Imperial College London）
- **精读范围**：第 1–16 页（含 Artifact Appendix，全文完）

#### (1) 核心问题与适用前提
- **核心问题**：边缘端低批大小（batch=1）LLM 推理高度受限于权重访存（Fig. 1 显示判别式 256:1 与生成式 256:256 下权重访存比激活大数个量级）。既有软件 PTQ（AWQ/GPTQ）在 GPU 上缺乏混合精度硬件，需反量化回 FP16 算；既有协同设计加速器（ANT/OliVe/FIGNA）只支持 8b/4b 且仅 per-channel 量化（缺乏低开销 per-group 去量化硬件），在 3-bit 权重下精度崩盘。
- **适用前提**：面向**低批大小边缘 LLM 推理**（`W{3,4,6,8}A16`，激活保持 FP16，自注意力中 K/V 量化到 INT8/INT4）；per-group 权重分组大小 $G=128$；**无激活低比特压缩、无训练支持**。

#### (2) 数学原理、精确公式/定理与证明深度
- **无形式化定理证明**，核心为两点精巧编码洞察：
  1. **量化误差与分组范围关系**（Section II-B/C, p.2–3 Eqs. (1)–(3)）：$\mathrm{Error}(W_{qf}) = \mathrm{Error}_{\mathrm{Round}}(W_f/\Delta)\cdot \Delta$，故分组 $G=128$ 显著压低组内绝对最大值与极差（Fig. 2），但单组权重仍常呈**非对称离群分布**同时整体类高斯——因此需要**融合浮点非均匀刻度与非对称性**。
  2. **复用冗余 `-0` 注入额外分辨率/非对称性**（Section III-A, p.4–5, Table IV）：
     - 基本 FP3（7 个不同值 $\{0, \pm 1, \pm 2, \pm 4\}$，损失 12.5% 码点给 `-0`）扩展为 **FP3-ER**（特殊值 $\pm 3$，范围不变加分辨率）与 **FP3-EA**（特殊值 $\pm 6$，扩展单侧范围加非对称性，Fig. 3 消融选出 $\pm 6$ MSE 最小）。
     - 基本 FP4（$\{0, \pm 0.5, \pm 1, \pm 1.5, \pm 2, \pm 3, \pm 4, \pm 6\}$）扩展为 **FP4-ER**（$\pm 5$）与 **FP4-EA**（$\pm 8$）。
  3. **统一 Bit-Serial 项分解公式**（Section IV-A, p.7 Eq. (4)）：
     $$v_{\text{term}} = (-1)^{\text{sign}} \cdot 2^{\text{exp}} \cdot \text{man} \cdot 2^{\text{bsig}}$$
     - INT8 / INT6 用 Radix-4 Booth 编码分别拆为 **4 项 / 3 项**（相邻 `bsig` 差 2）；
     - 扩展 FP4 / FP3 转 1-sign + 4-int + 1-frac 符号幅值定点，替换 `-0` 为 `SV_reg` 中所选特殊值后，所有 Table IV 合法值最多只含 **2 个 `1` 位**，通过两个 4-bit LOD 拆为 **仅 2 项**！

#### (3) 数值格式、编码、尺度与比特开销
- **支持权重格式**：INT8（4 周期/项）、INT6（3 周期/项，被定为“无损配置”，Wiki/C4 平均 $\Delta\text{PPL} < 0.05$，Table II）、扩展 FP4（2 周期）、扩展 FP3（2 周期）；激活固定 FP16。
- **组元数据开销**（Section III-C, p.6）：基于 VS-Quant 二级量化，每 128 权重组仅存 **1 个 INT8 缩放因子**（Table V 证明 INT8 scale 相对 FP16 scale 零 PPL 损失）+ **2-bit 特殊值选择码**（4 选 1）= **10 bits / 128 weights（0.078 bit/weight）**，低于传统非对称 INT4（FP16 scale + INT8 zero-point = 24 bits/group）。

#### (4) 核心算法、在线/离线开销与复杂度
- **离线量化（Algorithm 1, p.5）**：每组暴力遍历 4 个候选特殊值算非均匀量化 MSE 取最优，GPU 向量化量化整座 Llama-2-7B 仅需 **~10 秒**（单卡 A6000）。且可正交叠加 AWQ / OmniQuant / SmoothQuant（Section V-E）。
- **在线无停顿 Bit-Serial 去量化**（Section IV-B, p.7–8）：
  - PE 每周期算 4-way 点积（4 个 bit-serial 权重项 × 4 个 FP16 激活），含 3 额外舍入位（RNE）。
  - 组大小 128、每周期 4 路、最低精度 FP3 需 2 项 → 单组点积至少耗时 $(128/4)\times 2 = 64$ 周期；而 INT8 缩放因子的 bit-serial 去量化仅需 **8 周期**，被 64 周期完全掩盖，**永不阻塞流水线**且省去独立浮点乘法器。

#### (5) 硬件/内核/系统实现
- **微架构**（Fig. 5–6, p.7）：4×4 脉动 tile 阵列，每 tile 为 8×8 输出驻留 PE（对比同面积 FP16 基线仅能放 6×8 PE），外加每 tile 共享的 Bit-Serial Term Generator（仅占 PE 阵列面积 2.5%，Table X）；片上配 512 KB 激活缓冲 + 512 KB 权重缓冲（CACTI 7 建模）+ DDR4（DRAMSim3）。
- **综合流程**：SystemVerilog RTL → **Synopsys Design Compiler，TSMC 28nm @ 1 GHz** + 周期级模拟器。
- **Tile 面积/功耗实测**（Table X, p.10）：
  - Baseline FP16 (6×8 = 48 PEs)：$95,498\,\mu\text{m}^2$，36.96 mW；
  - BitMoD (8×8 = 64 PEs)：PE Array $97,090\,\mu\text{m}^2$ + Encoder $2,419\,\mu\text{m}^2$ = $99,509\,\mu\text{m}^2$，39.36 mW → **单个 BitMoD PE 面积比 FP16 PE 小 24%**！

#### (6) 实验规模、模型、基准与精确量化结果
- **模型**：6 个 LLM——OPT-1.3B, Phi-2B, Yi-6B, Llama-2-7B, Llama-2-13B, Llama-3-8B；判别任务（HellaSwag, WinoGrande, PIQA，batch=1, 256:1）+ 生成任务（WikiText-2, C4，256:256）。
- **模型精度**（Tables VI–XII）：
  - **4-bit 独立 PTQ**（Table VI–VII）：Wiki/C4 Mean $\Delta\text{PPL} = \mathbf{0.48}$（胜 INT4-Asym 0.62、OliVe 0.68、MX-FP4(G32) 0.79、ANT 1.23）；判别式 Mean $\Delta\text{Acc} = \mathbf{-0.42\%}$（胜 INT4-Asym -0.71%）。
  - **3-bit 独立 PTQ**：Mean $\Delta\text{PPL} = \mathbf{2.94}$（远胜 INT3-Asym 24.34、OliVe 23.14、ANT 57.61、MX-FP3 152.8）；判别式 Mean $\Delta\text{Acc} = -2.61\%$（胜 INT3-Asym -4.84%）。
  - **叠加软件方法**（Table XI）：BitMoD+OmniQuant 在 Llama-2-7B/13B/Llama-3-8B 上 4-bit Mean $\Delta\text{PPL} = \mathbf{0.18}$（原 OmniQ 0.25，降 28%），3-bit 达 **0.89**（原 OmniQ 1.28，降 31%）。
- **硬件加速与能效**（Section V-C, Fig. 7–9, p.10–11）：
  - **Lossless (INT6) vs FP16 Baseline**：判别式 **1.99×**、生成式 **2.41×** 加速（整体平均 **2.2×**），能效提升 **2.31×**。
  - **Lossy (4b 判别 / 3b 生成) vs ANT / OliVe**：平均加速 **1.69× / 1.48×**（判别 1.72×/1.56×，生成 1.66×/1.39×），能效提升 **1.48× / 1.31×**。
  - **对 Bit-Parallel 混合精度 PE 的关键批判实验（Section V-D, Fig. 10, p.11–12）**：将 FIGNA（FP16×INT8 bit-parallel PE）扩展为同时支持 `1×(FP16×INT8)` 或 `2×(FP16×INT4)` 后，因 2 路输出必须**翻倍浮点累加器与输出寄存器**，其归一化面积与功耗反而**超过传统 FP16×FP16 PE**；而 BitMoD 仅需 1 个累加器，通过时间周期换精度。

#### (7) 对方方案的已知局限与盲区
1. **大批量/计算密集场景受限于 bit-serial 吞吐**：正如 FlexiBit（Table 4）独立复现所揭露，在 Cloud-B / Llama-2-70B 2048-token prefill 上，BitMoD 延迟比位并行 FlexiBit 慢 **7.9×**，EDP 差 **2.9×**。
2. **激活留在 FP16，PE 内部仍保留浮点指数对齐与归一化硬件**：并非零 FPU 架构，高批大小 KV cache 或计算受限 W4A4 场景下无法压缩激活带宽与计算。
3. **无 Post-P&R、无训练、无精确结合律累加**：TSMC 28nm 仅到 DC 综合，且累加器仍为浮点近似舍入。

#### (8) 与我方对应方案的硬核逐维对照
- **本质重叠**：
  - 均采用 Group-128 权重分组量化；均发现 **INT6-Sym 在 LLM 上近乎无损**（BitMoD Table II 报告 INT6-Sym $\Delta\text{PPL} < 0.05$，与我方 C.1 稿 Table 4/5 中 `Cl4_I6st` 在 P2 严格质量窗口全面领先完全吻合）；均在 4-bit 下研究 FP4 vs INT4。
- **对方显著领先我们之处**：
  1. **算法–硬件协同定制低比特格式**：BitMoD 利用 `-0` 冗余位设计出 FP4-ER/EA 与 FP3-ER/EA，仅花 2-bit/group 就把 3-bit 权重拉进可用区（+OmniQuant $\Delta\text{PPL}=0.89$），而我方 C.1 稿仅用标准 RTN INT3/INT4，导致我方测出“INT3 永不胜 INT6”（Finding 4）。
  2. **W4A16 边缘推理的极小面积与零停顿去量化**：单个 BitMoD PE 比 FP16 PE 小 24%，且 Fig. 10 的 bit-parallel 双累加器膨胀实验非常扎实。
- **我方真实领先/差异之处**：
  1. **全整数双边量化（W4A4 / W8A8）与大批量/Prefill 吞吐**：我方 C.1 针对位并行 `W4A4`/`W8A8` 阵列，无 BitMoD 的 FP16 激活与 bit-serial 计算瓶颈。
  2. **严格理论边界与精确结合律**：我方 C.1 的 3-Tile KKT 塌缩定理、异构路由前沿 $h^*$ 和 Q32 2-adic 零漂移审计，是 BitMoD 完全没有的。
  3. **训练+优化器+纯整数核（C.3 稿）**：BitMoD 仅限推理且 PE 含浮点指数/移位归一化通路。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与方向 A 启示
- **判定核查**：强化 `C.1`（硬件原语 `P`）与 `C.3`（`P / V / U`）。特别值得指出：**BitMoD Table II 已经独立证实了 `INT6-Sym`（G128）在 LLM 权重上的近无损特性，且 Fig. 10 已经揭示了“扩展 bit-parallel PE 支持低位宽拆分的累加器/外围膨胀效应”**——我方 C.1 稿在引用 BitMoD 时，必须把我方 `INT6_st` 的发现与 BitMoD 的 INT6 无损结论对齐，突出我方在**双边 `W_w A_w` + 连接边界集成税 + KKT 异构切分**上的独特增量。
- **对方向 A 的启示**：在下一代纯整数芯片中，完全可以借鉴 BitMoD 的思路——**审视 INT4 对称编码 $[-7, 7]$ 中被浪费的 `-8` 码点（或在 FP4 中 `-0` 码点）**，以及用**极轻量移位二级 scale（如 BitMoD 的 8-bit 整数 scale 或 E8M0）** 替代重型浮点去量化；同时在论文中面对 W4A16 推理时，绝不能忽略 BitMoD 这一强劲对手。

---

### 论文 5：MFSA (`2610.19645`, arXiv Oct 2026)

- **全名**：*MFSA: A Multi-Format Systolic Array with Native Micro Scaling Support*
- **作者与机构**：Jiayi Wang, Kearnan Bishop, Ang Li（University of Washington）
- **精读范围**：第 1–8 页（全文完）

#### (1) 核心问题与适用前提
- **核心问题**：现代大模型（如 DeepSeek-V4、Nemotron 3 Ultra、Kimi K2 Thinking，p.1）在训练/推理甚至同一模型内部混用 BF16/FP16、FP8 (E4M3/E5M2)、FP4、OCP MXFP8/MXFP4、NVFP4 和 INT4/8/16，同时维持 FP32/INT32 累加。商用矩阵引擎（H100/B200/TPU7x/Trainium3，Table I）微架构不公开，公开文献缺乏对“单共享通路支持多格式 + 原生微缩放（MX/NVFP4）”的布局布线后真实面积/能耗增量刻画；而且标准 MX 脉动阵列在 32 元素块边界处通常被迫增加**第二条跨块 FP32 累加通路与加法器**，开销高昂。
- **适用前提**：面向**权重驻留（weight-stationary）脉动矩阵乘引擎**（TPU 风格，仅阵列核心，不含片上 SRAM/NoC/内存控制器与非矩阵 SFU/优化器）；保留 FP32/INT32 累加；支持编译期和运行期 tile 级格式切换（南北级联固定 FP32/INT32，切换格式不冲刷在途部分和）。

#### (2) 数学原理、精确公式/定理与证明深度
- **无形式化定理证明**，核心为 **Online Block-Scale Rebasing (OBSR)** 恒等式（Section II-C, p.3–4, Eqs. (1)–(4)）与 **NVFP4 分数尺度分解**（Section VI-A, p.7）：
  1. **OCP MX 点积**（Eq. (1)）：
     $$A \cdot B = \sum_b 2^{s_a^{(b)} + s_b^{(b)}} \sum_{i=0}^{31} m_a^{(b,i)} m_b^{(b,i)}$$
  2. **OBSR 在线重基**（Eqs. (2)–(4)）：维护单个运行中 FP32 累加器 $\tilde{S}$ 和 10-bit 有符号运行联合指数 $s_{\text{cur}}$（实际值 $V = 2^{s_{\text{cur}}}\tilde{S}$）。跨入新块 $b+1$ 时：
     $$s_{\text{new}} = s_a^{(b+1)} + s_b^{(b+1)} \quad (2)$$
     $$\tilde{S} \leftarrow \tilde{S} \cdot 2^{s_{\text{cur}} - s_{\text{new}}} \equiv e(\tilde{S}) \mathrel{+}= s_{\text{cur}} - s_{\text{new}} \quad (3)$$
     $$s_{\text{cur}} \leftarrow s_{\text{new}} \quad (4)$$
     由于 E8M0 是纯 2 的幂次，跨块重缩放退化为**纯整数指数域的 2 次加法 + 1 次减法**（完全不动尾数，无需第二个 FP32 累加器和跨块 FP32 加法器）。
  3. **NVFP4（E4M3 分数块尺度，块大小 16）扩展（OBSR+$\mu$）**：把 E4M3 scale 拆为 $s = 2^e(1.m)$，其中 $2^{e_a+e_b}$ 走原样 OBSR 路径，小数部分 $\mu = (1.m_a)(1.m_b)$（精确 8-bit 整数）通过分配律折进 MFPE 内部：先求和 4 路 FP4 尾数积，再经单个 **11×8 乘法器**乘以 $\mu$ 后并入 FP32 累加，无舍入误差、无需除法器。

#### (3) 数值格式、编码、尺度与比特开销
- **全格式矩阵**：10 种以上模式在单一 MFPE 共享通路内运行（Table II, p.6）——
  - **浮点（FP32 累加）**：`1× FP32`、`2× FP16`、`2× BF16`、`4× CFP8 (E4M3/E5M2)`、`8× FP4`、`4× MXFP8`、`8× MXFP4`（MXFP6 通过片上重铸到 MXFP8 支持）；
  - **整数（INT32 累加）**：`1× INT16`、`2× INT8`、`4× INT4`（复用 FP-2X 尾数槽位，例如 INT4 复用 E4M3 的 4-bit 有效数槽，仅加符号扩展和绕过 FP 归一化的输出 MUX）。
- **块尺度**：OCP MX 32 元素共享 8-bit E8M0（0xFF 为 NaN，重基在越界时钳位至 $\pm\infty$ 或下溢清零）；NVFP4 16 元素共享 E4M3。

#### (4) 核心算法、在线/离线开销与复杂度
- **DPA-PE（Dot-Product Accumulator PE）**：基于开源 TransDot [22] 扩展，内部由可重构 24×24 多模式乘法器（拆为 1/2/4/8 路）+ Carry-Save 加法树 + 单一对齐移位器 + **76-bit 宽累加器**（24b 超尾数 + 2b GRS + 对齐余量）+ 单次 IEEE-754 RNE 归一化组成。单次归一化摊薄 $k$ 路乘积，随子字并行度 $k$ 增大面积优势急剧拉大。
- **BPE（Blocked PEs）组织**（Fig. 2(b), p.3）：4 个纵向相邻 MFPE + 1 个北边界 OBSR 单元构成 1 个 BPE（恰好对应 1 个 32 元素的 MXFP4 块，MXFP8 跨 2 个叠放 BPE）。

#### (5) 硬件/内核/系统实现
- **全签核 Post-Route 物理实现**（Section III-A, p.4；Fig. 7, p.5）：
  - RTL → **Cadence Genus 综合 → Cadence Innovus 全布局布线（signoff RC 提取、自动时钟门控、59% core utilization）→ Cadence Joules 后仿功耗**，工艺 **TSMC 28nm SS 0.72V / 125°C 最坏角**，闭合 **1 GHz** 时序！
  - 功耗激励并非随机数据，而是采集自 **Qwen2.5-7B prefill 真实激活与权重轨迹**（post-RMSNorm 分布）。
  - 16×16 全格式 MFSA 最终版图（Fig. 7）：$2.40 \times 2.40\,\text{mm}^2$ die，**$3.27\,\text{mm}^2$ signoff cell area**，每 MFPE 4 周期延迟。

#### (6) 实验规模、模型、基准与精确量化结果
- **DPA-PE vs 同吞吐级联 FMA-PE**（Fig. 3, p.4）：级联 FMA-PE 面积是单格式 DPA-PE 的 **1.5× (BF16/FP16)、2.5× (FP8)、4.5× (FP4)**（DPA-PE 分别仅 7.6/8.6/8.3/8.9 k$\mu\text{m}^2$）。
- **增量多格式面积开销（16×16 routed array）**（Fig. 4, p.5）：
  - 单格式阵列：FP32 $1.62$, BF16 $1.89$, FP16 $2.11$, FP4 $2.22$, CFP8 $2.56\,\text{mm}^2$；
  - 从 `BF16+CFP8` ($2.60\,\text{mm}^2$) 扩到全 6 种 FP ($2.78\,\text{mm}^2$) 仅 **+6.9%**；
  - 再加 `INT16/8/4` ($3.21\,\text{mm}^2$) 为 **+15.4%**（相对 BF16+CFP8 合计 **+25.7%**，含 MX 后 $3.27\,\text{mm}^2$）；
  - 若增设独立 INT 点积通路使 INT 吞吐追平同宽 FP（Section VI-B, p.7），每 PE 仅再增 **$1.39\,\text{k}\mu\text{m}^2$ (+10.3%)**。
- **OBSR vs Naive MX**（Fig. 5, p.5）：
  - 在 16×16 CFP8+FP4 阵列上，OBSR 仅加 **+2.7% 面积**（2.633→2.705 mm²）和 **+5.4% 能耗/op**（0.459→0.484 pJ/op），而 naive 双累加器加 **+7.6% 面积 / +16.8% 能耗/op** → **OBSR 砍掉 64.2% MX 增量面积与 67.5% 增量能耗**；在全格式阵列上加 MX 仅 **+1.8%**。
  - 扩展 NVFP4（OBSR+$\mu$，Section VI-A, p.7）：相对 CFP8+FP4 仅 **+11.8% 面积 / +7.3% 功耗**（naive 双累加器 +25.1% / +24.0%，逐 PE 缩放 +15.6% / +15.7%）。
- **全格式 16×16 MFSA PPA（Table II, p.6）**：
  - `FP32`：0.512 TOPS, 1.89 W, 3.68 pJ/op；
  - `BF16`：1.024 TOPS, 1.85 W, 1.80 pJ/op；
  - `CFP8 / MXFP8`：2.048 TOPS, 1.85 W, **0.90 pJ/op**（0.63 TOPS/mm², 1.11 TOPS/W）；
  - `FP4 / MXFP4`：4.096 TOPS, 1.85 W, **0.45 pJ/op**（**1.25 TOPS/mm², 2.21 TOPS/W**）；
  - `INT4`：2.048 TOPS, 1.74 W, **0.85 pJ/op**（半速于 FP4）；`INT8`：1.024 TOPS, 1.72 W, 1.68 pJ/op。
  - 对比 Vmxdotp [28]（按工艺缩放到 28nm，Table III）：MXFP4 面积效率 **5.0×**（1.25 vs 0.25 TOPS/mm²）、能效 **3.3×**（0.45 vs 1.49 pJ/op）。
- **OBSR 数值稳定性审计**（Section IV-C, Fig. 6, p.5–6）：在 Qwen2.5-0.5B/1.5B/3B-Instruct 与 SmolLM2-1.7B-Instruct 共 168 个真实 prefill/decode GEMM（投影 + 注意力 $QK^\top, PV$，上下文 74–430 token，阵列 16–256 行）上对比 FP64 升序金标：
  - **MXFP4 与 MXFP6 E2M3 与 naive 双累加器 100% bit-identical**；
  - MXFP8 p95 误差 $\le 6$ ULP（投影）/ $\le 0.62$ ULP（注意力），最大绝对误差 $< 3\times 10^{-5}$（比 MX 量化底噪小 395×）；
  - 真实轨迹 **0 次钳位（clamp）事件**（实测块指数标准差 $\sigma \approx 0.7$–$1.4$，需到合成 $\sigma \approx 32$ 才触发钳位）；对抗极端测试下触发 2242 次钳位，MXFP8 E4M3 偏差可达 $8.19\times 10^3$。

#### (7) 对方方案的已知局限与盲区
1. **无整芯/存储/非线性/优化器**：仅实现 16×16 矩阵阵列，未含片上 SRAM、NoC、SFU（RMSNorm/Softmax/RoPE）或训练优化器。
2. **INT 吞吐天然减半且不支持可组合 INT4→INT8**：在默认共享通路中，INT4 只能跑 4 路（FP4 跑 8 路，因为 INT4 需要 4×4 乘法槽，而 FP4 E2M1 尾数极窄），且 INT 模式没有移位加组合机制（不能把 4 路 INT4 拼成精确 INT8，而是靠单独的 INT8 模式）。
3. **非精确结合律（仅 FP32 近似累加）**：OBSR 改变加法顺序，在对抗大动态范围下会因 $\tilde{S}$ 钳位产生巨大误差（$8.19\times 10^3$），且 FP32 累加本身不具备跨 batch/TP 精确结合律（0 漂移）。
4. **未做端到端 LLM 质量受限 Pareto 对比**：未评测不同格式组合对真实下游任务（GSM8K/BBH/MMLU）精度的影响，也未做混合精度工作负载下的阵列面积配比优化。

#### (8) 与我方对应方案的硬核逐维对照
- **本质重叠**：与我方 C.1、C.3 均采用脉动阵列 + 共享 E8M0 块指数 + 多格式/多精度支持（INT4/INT8/FP4/MX）。
- **对方全面碾压/领先我们之处（极高警示！）**：
  1. **工程签核代差**：MFSA 是 **TSMC 28nm SS 最坏角 + Cadence Innovus Post-Route + Joules 真实 Qwen2.5 波形功耗 + 1 GHz 闭合**；我方 C.1 与 C.3 均为 **Yosys+ABC pre-layout 典型角 + 解析电容公式**（C.3 在 7nm 下甚至仅闭合 364.3 MHz）。
  2. **多格式共享 DPA + OBSR 的惊人效率**：MFSA 证明了把 FP32/FP16/BF16/CFP8/FP4/INT/MXFP8/MXFP4/NVFP4 全部塞进一条共享 DPA 通路 + OBSR，相对 BF16+CFP8 仅多 25.7% 面积，加 MX 仅 +1.8%，MXFP4 跑出 4× BF16 吞吐、0.45 pJ/op（28nm）。这直接打击了我方 **C.3 稿（UCMC-Silicon）的基线说服力**：C.3 稿只对比了老旧的 1× 吞吐 `BF16` 和无 MX 的 `INT8+SFU`，却把 `UCMC-Silicon` 的 4.24 波次 bit-serial `dot4` 包装成高能效方案；如果对手是 MFSA 风格的原生 8× `MXFP4+OBSR` 阵列，UCMC-Silicon 的矩阵密度与能效优势将被大幅削弱甚至逆转！
  3. **对 C.1 稿的补充冲击**：我方 C.1 稿在对比 `INT4_comp` vs `FP4` 时，把 `Cl4_FP4_FP32` 独立合成并得出 2445 ps 慢时钟；而 MFSA 的 DPA-PE 融合 8 路 FP4 仅做一次归一化，能在 28nm 轻松跑 1 GHz 且单 DPA-PE 面积仅为级联 FMA 的 $1/4.5$！这意味着我方 C.1 稿中 `Cl4_FP4_FP32` 的延迟与面积模型相对于现代 DPA+OBSR 实现可能偏悲观（高估了 FP4+FP32 累加的周期代价）。
- **我方真实领先/差异之处**：
  1. **精确结合律（Q32）与对抗稳定性**：MFSA 承认 OBSR 在对抗大指数差时会出现 $8.19\times 10^3$ 误差且 FP32 非结合律；我方 C.1 稿给出严格 2-adic 精确累加充要条件（Theorem 3）+ `Rep160` 零误差回放 + 2.67T 组实测 0 失败。
  2. **多精度需求下的异构阵列理论（C.1 稿）**：MFSA 只设计了单一均质多格式 PE，并未回答“在给定精度混合比 $q$ 下，均质多格式阵列 vs 静态异构切分阵列何时胜出”（我方 Theorem 2 与 $h^*$ 路由前沿）。
  3. **零 FPU 非线性/优化器全栈核（C.3 稿）**：MFSA 只是矩阵乘阵列，仍需外部完整 FPU/SFU 和 FP32 AdamW 优化器（12 B/param）；我方 C.3 把整个前向+反向+混合器+shift-only L1-EMA 优化器（4.0625 B/param）闭环做进单核并做 226K 周期门级验证。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与方向 A 启示
- **判定核查**：
  - 对 **`C.1`**：保持 `P`，但必须在总表与论文局限中**显式标记一个新增基线缺口**：我方 C.1 的 `Cl4_FP4_FP32` 未采用 MFSA 的 **DPA 延迟单次归一化 + OBSR**，可能高估了 FP4-MX 阵列的延迟和跨块面积开销！
  - 对 **`C.3`**：现行判定 **`P / V`** 完全正确，但应**升级为 `P / V / U`**，并在 `V` 的说明里把 **MFSA（DPA + OBSR MXFP4/MXFP8）** 明确列为首号缺失基线——仅对比 `BF16` 而不对比 `MXFP4+OBSR` 已不足以在 2027 年 MICRO 立足。
- **对方向 A 的启示**：**OBSR 是本单元最具工程价值的启示！** 在我方纯整数 E8M0 块累加器（`ucmc_e8m0_block_accum`）中，完全可以考察是否借鉴 OBSR 思路，同时在下一代纯整数芯片中**必须吸收 DPA（单次归一化/共享宽累加树）而非朴素级联 PE**，并把 **MFSA+OBSR 作为头号同工艺 Post-Route 基线**进行正面较量——赢点应锁定在：（a）INT4 原生全速（不受 MFSA INT4 半速拖累）+ 无洞双射多精度组合；（b）精确 2-adic 结合律 0 漂移（对抗 OBSR 钳位与 FP32 顺序敏感）；（c）4 B/param 零 FPU 优化器闭环。

---

### 论文 6：AnyBCQ (`2510.10467`, ICLR 2026)

- **全名**：*AnyBCQ: Hardware Efficient Flexible Binary-Coded Quantization for Multi-Precision LLMs*
- **作者与机构**：Gunho Park, Jeongin Bae, Beomseok Kwon, Byeongwook Kim, Se Jung Kwon, Dongsoo Lee（NAVER Cloud）
- **精读范围**：第 1–17 页（含 Appendix A.1–A.5，全文完）

#### (1) 核心问题与适用前提
- **核心问题**：为满足多样化 SLO，单一部署模型需在运行期按请求动态切换精度（如 2/3/4-bit）。现有 SOTA 多精度模型 Any-Precision LLM（Park et al., 2024）基于聚类非均匀量化，虽按位平面存储以节省访存，但计算前必须做 **bit-transpose（经 `clock64()` 实测占内核延迟 35%–58%，Table 7）** 和 **质心 LUT 查找（占 9%–17%）**，且 2-bit 精度崩溃（Llama-3.1-8B Wiki PPL 飙至 1680.77，MMLU 仅 24.66）。
- **适用前提**：面向 **weight-only（W{2,3,4}A16）多精度 LLM 解码推理**（batch=1 GEMV，访存受限）；GPU 平台（A100/H100 CUDA 内核），激活保持 FP16；分组大小 $g=128$；**无激活量化、无定制 ASIC RTL、无训练**。

#### (2) 数学原理、精确公式/定理与证明深度
- **无理论收敛证明**（Section 6 p.10 原文坦承：“remains largely empirical and lacks theoretical guarantees”），核心为基于 **Binary-Coded Quantization (BCQ)** 的渐进精度扩展：
  1. **BCQ 表示**（Section 2.2, p.4）：
     $$\hat{W} = \sum_{i=1}^{q} \alpha_i B_i, \quad B_i \in \{-1, +1\}^{m\times n}, \; \alpha_i \in \mathbb{R}$$
     最小化 $\|W - \hat{W}\|_F^2$：贪心初始化 $B_{i+1} = \mathrm{sign}(R_i)$、$\alpha_{i+1} = \langle R_i, B_{i+1}\rangle / \|B_{i+1}\|_F^2$，随后在 $T$ 轮交替优化中用最小二乘 $\alpha = (B^\top B)^{-1} B^\top W$ 更新尺度、二分搜索更新 $B_i$。
  2. **AnyBCQ 渐进位平面扩展（Algorithm 1, p.5）**：
     - 在最低基础精度 $p_L$（如 2-bit）用常规贪心+交替 LS/BS 求得 $\{B_1, \dots, B_{p_L}\}$；
     - 升至 $p \in (p_L, p_H]$ 时，**冻结已有全部二值位平面 $B_1, \dots, B_{p-1}$**，仅在 $T=20$ 轮中用残差符号 $B_p \leftarrow \mathrm{sign}(R)$ 更新新增位平面，并用最小二乘更新该目标精度 $p$ 专属的整套尺度 $\{\alpha_i^p\}_{i=1}^p$；
     - 最后冻结所有位平面，在 512 条 C4 校准序列上按解码器块执行 10 epoch（lr=$10^{-4}$）的 **块级输出重建误差最小化（MRE，类 BRECQ）**，仅精调当前精度 $p$ 的尺度 $\alpha^p$。

#### (3) 数值格式、编码、尺度与比特开销
- **存储结构**（Table 1, p.3）：共享二值位平面 $B_1, \dots, B_{p_H}$（`-1/+1`，1 bit/elem/plane），每个支持的精度 $p \in \{2,3,4\}$ 独立存储一套 FP16 组尺度 $\alpha^p$（$g=128$）。
- **显存开销（Llama-3.1-8B，Table 1）**：
  - 独立单精度模型：BCQ2 = 2.19 GB（scale 0.24 + bin 1.95），BCQ3 = 3.28 GB，BCQ4 = 4.38 GB；存三份独立模型（Multi-model）需 **9.85 GB**；
  - AnyBCQ 单一模型：共享二值 3.89 GB + 三套尺度 1.09 GB = **4.99 GB**（比 Multi-model 省 **49%**，仅比单份 BCQ4 多 0.61 GB）。

#### (4) 核心算法、在线/离线开销与复杂度
- **离线开销**：需 $T=20$ 轮交替 LS 初始化 + 512 序列 C4 × 10 epoch 逐层块重建优化（比纯 RTN/AWQ 慢，但一次离线完成）。
- **在线内核算法**（Section 3.3, Fig. 3(b), p.6–7）：
  - 直接按顺序读取前 $p$ 个位平面 $B_0, \dots, B_{p-1}$；每个位平面与 FP16 激活做纯加减（$\{-1,+1\}$），并复用 **LUT-GEMM 预计算部分和查表**降低算术指令数；乘以对应 $\alpha_i^p$ 累加即得输出。
  - **彻底消除 bit-transpose 与质心查表**，且访存带宽与目标精度 $p$ 成正比。

#### (5) 硬件/内核/系统实现
- **实现平台**：**NVIDIA A100 80GB & H100 GPU（CUDA 12.6）**，开源定制 CUDA GEMV 内核（`github.com/naver-aics/anybcq`）。未设计定制 ASIC RTL，但在 Section 6 讨论可直接映射到 iFPU / FIGLUT 等 BCQ 加速器。

#### (6) 实验规模、模型、基准与精确量化结果
- **模型**：Llama-3.1-8B、Gemma-2-9B、Phi-4-14B（GEMV 形状还测到 Llama-3.1-70B 的 `28672×8192` 与 `8192×28672`）。
- **下游精度（Llama-3.1-8B，Table 2, p.8）**：
  - **2-bit**：MMLU **35.32** / CSR Avg **58.71**，大幅碾压 Any-Precision LLM (24.66 / 39.65)、ShiftAddLLM (24.83 / 45.78)、AWQ (24.12 / 35.60)；Wiki PPL **19.01** vs Any-Precision **1680.77**（Table 4）。
  - **3-bit**：MMLU **58.28** / CSR **69.30**，优于 Any-Precision (55.53 / 66.45) 和 AWQ (47.28 / 67.31)，略低于固定精度版 AnyBCQ (59.41 / 70.34，共享位平面约束代价)。
  - **4-bit**：MMLU **63.15** / CSR **72.37**（FP16 65.02 / 72.72），略逊于非均匀 Any-Precision LLM (64.04 / 72.57)，换取更高吞吐。
- **GEMV 内核延迟（A100，Table 3, p.9）**：
  - `28672×8192`（Llama-70B FFN）：cuBLAS FP16 = 3040 μs；AnyBCQ 2b/3b/4b = **747 μs (4.07×)** / **938 μs (3.24×)** / **1133 μs (2.68×)**，全面快于 Any-Precision (830 / 1058 / 1292 μs)。
- **端到端解码吞吐（Table 4 & Table 8, p.9, 15）**：
  - A100 Llama-3.1-8B：FP16 105 tok/s → AnyBCQ 2b/3b/4b 达 **245 / 212 / 186 tok/s**（快于 Any-Precision 228 / 196 / 169 tok/s 约 **7%–17%**，对 Phi-4-14B 达 **3.05×** over FP16）；
  - H100 Llama-3.1-8B：FP16 168 tok/s → AnyBCQ 达 **325 / 291 / 260 tok/s**（稳健领先 Any-Precision 298 / 273 / 232 tok/s）。
- **功耗与显存带宽利用率（Table 9, p.15，`M=1, N=28672, K=8192`）**：AnyBCQ 4b 功耗 **372.66 W**、带宽利用率 **75%**、延迟 1133 μs，全面优于 Any-Precision 的 397.77 W / 56% / 1292 μs。
- **混合精度解码案例（PMPD，CNN/DailyMail，Table 5, p.10）**：平均 3.6/3.15/2.23 bit 下 ROUGE-L 0.178/0.155/0.113 全面优于 Any-Precision（后者在 3.15 bit 下因 2-bit 崩溃陷入无限词重复，Appendix A.5）。

#### (7) 对方方案的已知局限与盲区
1. **高比特峰值精度略逊非均匀量化**：共享二进制位平面约束使 4-bit MMLU（63.15）略低于非均匀 Any-Precision LLM（64.04）和固定版 AnyBCQ（63.90）。
2. **严格局限在 `M=1` 访存受限 GEMV（W2/3/4A16）**：一旦批大小增大或进入 compute-bound prefill，LUT-GEMM 风格的二进制加减与 FP16 累加无法利用 Tensor Core 的 W4A4/W8A8 高算力。
3. **非无洞定点编码、无法无损合成 INT8/INT12/FP64**：BCQ 是有损实数线性组合（依赖每精度一套 FP16 scale），不能像 Radix-16 混合符号位平面那样无损双射表示精确整数或支持训练反向/精确结合律累加。
4. **无理论分析、无 ASIC RTL 实现**。

#### (8) 与我方对应方案的硬核逐维对照
- **本质重叠**：与我方 C.1 稿 Section 5（Bit-Plane HBM Layouts）以及整个 AllINT4 主枝 A/C 共享“**按位平面存储权重、按运行期精度需求只读取前 $p$ 个位平面并直接在其上计算**”的核心系统思想。
- **对方显著领先我们之处**：
  1. **真正解决了“位平面嵌套 + 免转置 CUDA 内核”的端到端难题**：我方 C.1 稿 Section 5 自己承认“独立 4b 和 8b RTN 并不满足位平面嵌套”，且在 H20 上用 DP4A 软解包 4-bit 反而退化到 $0.655\times$–$0.761\times$；而 AnyBCQ（ICLR 2026）不仅实现了 2/3/4-bit 共享位平面嵌套，而且写出了真正在 A100/H100 上跑出 **1.8×–3.0× 端到端解码提速、75% 显存带宽利用率** 的免转置 CUDA 内核！
  2. **2-bit/3-bit 超低精度表现极强**：借助 MRE 块重建和每精度独立 FP16 scale，AnyBCQ 在 2-bit/3-bit 上远强于我方 C.1 稿中纯 RTN 的 INT2/INT3 表现。
- **我方真实领先/差异之处**：
  1. **精确无洞双射与 W4A4/W8A8 双边计算（C.1 & C.3）**：我方基于 Radix-16 混合符号双射切片 + 统一 `E8M0` 指数，支持 **W4A4 / W8A8 计算受限大批量 GEMM**、精确结合律 `Q32` 累加（0 漂移）以及完整反向训练；AnyBCQ 的 BCQ+FP16 scale 仅适用于 `W_p A16` 解码推理。
  2. **硬件微架构深度**：我方 C.1 和 C.3 都有完整的 Verilog RTL 双 PDK 综合与面积/能耗/KKT 分析，AnyBCQ 仅停留在 GPU CUDA 内核。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与方向 A 启示
- **判定核查**：`C.1` 为 **`P`** 无误。且 AnyBCQ（已发表于 ICLR 2026）直接把“位平面直接计算免 bit-transpose”的旗帜插在了 GPU 推理领域——我方若在 C.1 稿 Section 5 继续只展示“纯带宽流式读取 + 慢于 INT8 的软解包 DP4A”，面对 AnyBCQ 会显得非常薄弱，必须明确把我方定位收缩到 **双边 `W4A4/W8A8` 硬件原生执行与精确 Radix-16 双射（而非 GPU `W_p A16` 解码内核）**。
- **对方向 A 的启示**：AnyBCQ 的 **Table 7（`clock64()` 剖析出 bit-transpose 占 35%–58% 内核延迟）** 是极具价值的硬证据，证明软件位平面转置是死路；下一代原生整数芯片应当把 **Radix-16 4-bit 位平面直接硬件解包/流式注入**（类似 FlexiBit 的 0.2% 面积 BPU）固化在片上存储控制器里，同时可研究把 AnyBCQ 的“冻结低位平面 + 校准尺度”思想引入我方 Carry-Radix-16 量化以改善超低比特精度。

---

## 2. 对 `CLAIMS_VS_PRIOR_ART.md` 判定的系统性审计修正建议

基于上述 6 篇全量精读与我方两篇原稿逐字核对，对现行总表中 `C.1` 与 `C.3` 的判定提出以下精确修正：

| 编号 | 现行判定 | 建议修正判定 | 核心修正理由（全部锚定精读实证） |
| :--- | :---: | :---: | :--- |
| **C.1** | **P** | **P（拆分标注：PE 原语 = `P`；KKT 集成塌缩与路由前沿 = 窄理论/分析增量，受限于 `Pre-Layout` 与缺失 `MFSA-DPA` 基线）** | 1. **维持 `P`**：可组合 signed/unsigned 整数 PE 原语已被 Bit Fusion [1712.01507]（ISCA 2018）直接确立；运行期动态位宽调度已被 Dynamic Stripes [1706.00504] 覆盖；任意非 2 次幂位并行已被 FlexiBit [2411.18065]（15nm Post-PnR）覆盖；INT6 无损结论与 bit-parallel 双累加器膨胀已被 BitMoD [2411.11745]（HPCA 2025）报道；多格式共享 DPA+OBSR 已被 MFSA [2610.19645]（28nm Post-Route）确立；免转置位平面直接计算已被 AnyBCQ [2510.10467]（ICLR 2026）在 A100/H100 上跑通。<br>2. **补明窄增量与新增隐患**：本单元 6 篇均**未**证明我方 Theorem 2（3-Tile 串行 KKT 三分法及连接边界 $+3.42\,\mu\text{m}^2$/lane 集成税导致的生存率塌缩 + 全局路由盈亏平衡 $h^*=4.63$）与 Theorem 3（2-adic Q32 精确结合律充要条件 + 2.67T 组审计）。但 MFSA 证明单共享 DPA 融 8 路 FP4 仅做一次归一化可 28nm 跑 1 GHz、比级联 FMA 小 4.5×，这暴露出我方 `Cl4_FP4_FP32`（2445 ps）对比基线偏弱，且我方全部结论为 pre-layout（亚 1% 敏感窗必须经 OpenROAD Post-P&R 验证才能成立）。 |
| **C.3** | **P / V** | **P / V / U**（新增 **`U`**，并将 **`MFSA (DPA+OBSR MXFP4/MXFP8)`** 明确列为首号缺失基线） | 1. **维持 `P`**：核内四大算术模块分别已有明确先驱（`dot4` 可组合 PE ← Bit Fusion；E8M0 块指数 ← OCP MX / MFSA；SDF $H_{128}$ ← Serre 2019；移位优化器 ← QNN）。<br>2. **强化 `V`（严重基线缺口）**：UCMC-Silicon 仅对比 `BF16` 与推理用 `INT8+SFU`，完全缺失现代 `MXFP4/MXFP8 + OBSR`（MFSA [2610.19645] 仅需 +1.8% 面积即原生支持 MX、4× 吞吐于 BF16、0.45 pJ/op @ 28nm）。且 UCMC-Silicon 自身替代引擎面积（$2382.5\,\mu\text{m}^2$）比删掉的传统 SFU（$1590.9\,\mu\text{m}^2$）反而大 **49.8%**，对同模型 `BF16-UCMC` 的有效面积效率优势仅 **+1.4%**（1.014×），同工艺面对 MFSA 级 MXFP4 引擎将极难守住训练/推理吞吐优势。<br>3. **新增 `U`（实证规模不足）**：语言模型实验仅 0.92M 参数 × 300 步（比 70B 外推小 80,000×），短距 $T=128$ 落后 `Legacy BF16` **+0.591 nats（+80.6% PPL）**，动态切片与固定 `S=1/2` 在噪声内无质量胜出，且 128 核数据全为解析外推（无 P&R、无多核通信仿真）。<br>4. **保留窄增量说明**：本单元 6 篇均**不含完整训练反向 + 零 FPU 移位自适应优化器（4.0625 B/param）+ 226K 周期门级网表闭环验证**，这是 C.3 唯一真实且未被本单元覆盖的系统组合点。 |

---

## 3. 对方向 A（下一代原生整数芯片与顶会理论发文）的可执行启示

1. **物理签核是底线门槛，立即补齐 Post-P&R**：FlexiBit（15nm Innovus）与 MFSA（28nm Innovus + Joules 真实 Qwen2.5 波形）已经把体系结构顶会的硬件门槛拉到了全布局布线签核。我方 C.1 稿中 `Cl4_I4c_Pipe5` 仅剩 +0.012%（共同时钟）/ +0.60%（分配时钟）的微弱边界，以及 C.3 稿对 `BF16-UCMC` 仅 +1.4% 的面积效率优势，**在无 P&R 时钟树与绕线寄生参数的情况下无法抵御审稿人质疑**。必须用 OpenROAD（ASAP7 / Sky130）对核心连接集群与 `ucmc_core_top` 跑通完整 Post-P&R。
2. **正面迎战 MFSA+OBSR，切勿躲在老旧 BF16 基线后面**：
   - 在 **C.1 稿**中，应补建一个 **DPA 融合 8-lane FP4 + OBSR 跨块重基** 的同 PDK 合成模块，重新标定 P3 跨格式前沿，诚实回答“面对现代 DPA+OBSR MXFP4，可组合 INT4 还能在哪些精确/整数场景存活”。
   - 在 **C.3 稿**中，不要再宣传“消除 SFU 省面积”（正文已自证替代引擎比 SFU 大 49.8%），而应把核心故事重构为 **“零 FPU 完整训练闭环 + 4 B/param 移位优化器内存壁突破 + 精确结合律”**，并补入 `MXFP4/MXFP8+OBSR` 作为公平对比基线，同时把 LM 实证从 0.92M 扩到至少百兆级且解决 $+0.591$-nat 短距质量塌陷（如采用混合注意力/外置 KV 或更强序列混合器）。
3. **打通“位并行高密度 + 硬件免转置位平面 + 精确 2-adic 累加”的真正差异化护城河**：
   - 吸收 **MFSA 的 DPA 单次归一化/共享宽累加树** 与 **OBSR 指数域折叠** 思想，用于优化我方 `E8M0` 跨块归约；
   - 吸收 **FlexiBit 的 0.2% 面积 BPU** 与 **AnyBCQ 的免转置位平面直接累加**，把片上无零填充/多平面流式喂数做进存储控制器（联动 `C.2`）；
   - 坚守我方真正领先全单元 6 篇的两张王牌：**（1）精确 2-adic 结合律（无 FP32 顺序漂移、无 OBSR 极端钳位崩溃）** 与 **（2）Theorem 2 风格的严格 KKT 异构阵列生存相界与路由开销定量理论**。

---

## 4. 横向对比总表（我方 C.1 / C.3 + 本单元全部 6 篇先驱 × 核心维度）

| 方案 / 论文 | 目标场景与阶段 | 计算范式与支持格式 | 尺度 / 去量化与精度机制 | 硬件实现与签核深度 | 理论 / 形式化深度 | 关键量化 PPA / 加速结果 | 核心局限 / 盲区 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **我方 C.1 稿** (`04_Arch`) | LLM 推理（P1 精确 `{4,8}` / P2 整数 / P3 跨格式） | 位并行可组合 `INT4_comp`（16-lane, 4-wave INT8）vs 静态 `I4/I6/I8/FP4`、静态切分 `Sp31/Sp22`、`HET_ICG` | Group-128 对称 RTN + `E5M3`/`E8M0` + `H128` 旋转；精确 **Q32 `int64`** + `Rep160` 精确回放 | Yosys 0.72 + ABC **pre-layout**（7nm ASAP7 & 45nm Nangate，102 模块）+ H20/P800 GPU 实测 | **高**：Thm 1 单纯形相界、Prop 1 Sylvester 秩下界（FP4 需 $\ge 5$ 积）、**Thm 2 3-Tile KKT 塌缩**、**Thm 3 2-adic Q32 充要界** | 独立 PE +13.18% 生存率在 7nm 连接边界塌至 +0.012%（45nm -1.85%）；全局路由平衡 $h^*=4.63\,\mu\text{m}^2$/lane；2.67T 组 Q32 0 失败 | 无 Post-P&R；`Cl4_FP4_FP32` 未用 MFSA 式 DPA+OBSR；H20 DP4A 软解包退化至 0.66–0.76×；子系统未整芯流片 |
| **我方 C.3 稿** (`15_UCMCSilicon`) | 因果递归 LM **训练 + 推理**（零 FPU/SFU 核） | 4-lane `dot4` `INT4`→`INT40`（1b 符号控，4/6 波次 INT8/INT12）+ $H_{128}$ + 共形混合器 + 移位 L1-EMA 优化器 | 双向（前向/dX/dW）Group-128 `E8M0` + `+3` Mitchell $\tau^*(K)$ 切片 + 步边界分桶排序（$\le 1.53\%$ padding） | Yosys 0.72 + ABC **pre-layout**（7nm & 130nm，28 模块/9 完整核）+ **226,896 周期门级仿真 0 失配** | **中**：混合符号双射引理、Prop 1 防溢出/零钳位单调衰减不变量、$+3$ Q4.4 误差界 | 7nm 核面积 -19.4% vs `BF16-AllPipe`（-9.7% vs `BF16-UCMC`），364.3 MHz；同面积外推训练 1.18–1.28×（1.08× 同模型）、MHA 解码 2.92–3.19×；优化器 4.0625 B/param | 无 Post-P&R；**缺 MXFP4+OBSR 基线**；替代引擎比删掉的 SFU 大 49.8%；LM 仅 0.92M/300 步且短距落后 +0.591 nats；prefill 0.52× vs `INT8+SFU` |
| **Bit Fusion** (`1712.01507`, ISCA 2018) | CNN/RNN 推理 | 空间+时间融合 2-bit BitBrick（16 BB/Fusion Unit，1b 符号控），支持 2/4/8/16-bit 整数及非对称组合 | 层级定点（无分组缩放、无旋转），32-bit 整数部分和 | Verilog + Synopsys DC **45nm 综合**（无 P&R）+ Fusion-ISA + 周期精确模拟器 + 16nm 缩算 | **低**：递归 2-bit 乘法分解恒等式（Eqs. 1–3），无定理 | Fusion Unit 比全时间设计省 3.5× 面积 / 3.2× 功耗；3.9× 加速 / 5.1× 省能 vs Eyeriss；2.6× 加速 / 3.9× 省能 vs Stripes；16nm 895 mW 接近 Titan Xp | 仅老式小 CNN/RNN；无 LLM 块缩放/浮点/训练；未对比异构静态切分阵列 |
| **Dynamic Stripes** (`1706.00504`, arXiv 2017) | CNN 推理 | 仅激活端 **bit-serial**（SIP 阵列，16b 权重固定），运行期按 16 激活组 OR 树检测 $[n_L, n_H]$ | 16b 定点无符号激活（假设 ReLU 非负）；每 16 激活组 +5 根偏移/EOG 线 | 仅**周期精确性能模拟器**（无 RTL、无综合面积/功耗） | **低**：位级 OR 边界检测 + Pragmatic MSP2 启发式 | 1.41× 加速 vs Stripes，2.61× vs DaDianNao（6 CNN）；AlexNet 叠加 Pragmatic MSP2 达 3.91×–4.83× | 无 PPA/面积数据；仅非负激活、权重固定 16b；子组锁步等待木桶效应；不适用双极性 LLM |
| **FlexiBit** (`2411.18065`, arXiv 2025) | LLM 推理（BERT/Llama2-70B/GPT-3） | 全灵活**位并行**（Crossbar Separator + FBRT 肥树 + FBEA + CST），支持任意非 2 次幂 FP/INT/MX 格式 | 任意 $(S,E,M)$ 切分 + 隐含 1 解耦；64-to-64 crossbar **BPU 无零填充打包**（0.2% 面积） | SystemVerilog → **NanGate 15nm + Cadence Innovus Post-PnR** + Accelergy + 模拟器（96%–99% 对齐 RTL） | **低**：隐含 1 移位加分解、位打包索引映射，无定理 | 非 2 次幂平均比 TensorCore/BitFusion 降延迟 59%/31%、降能耗 66%/33%、Perf/Area +28%/+34%；70B EDP 胜 BitMoD 2.9× / Cambricon-P 2.48× | **面积极大**（Mobile-A 18.62 mm²，BitMoD 的 3.96×）；70B 能耗为 BitMoD 的 2.7×；`[4,4]`/`[8,8]` 反输 TensorCore；无模型精度验证、无训练 |
| **BitMoD** (`2411.11745`, HPCA 2025) | 边缘低批 LLM 推理（`W{3,4,6,8}A16`） | 统一 **bit-serial**（Booth 编 INT8/INT6 4/3 项，LOD 编扩展 FP4/FP3 2 项）× FP16 激活 | Group-128 复用 `-0` 注入特殊值（FP3 $\pm 3/\pm 6$, FP4 $\pm 5/\pm 8$, +2b）+ **INT8 二级 scale**（8 周期无停顿去量化） | SystemVerilog → Synopsys DC **TSMC 28nm @ 1 GHz 综合** + 周期模拟器 + CACTI/DRAMSim3 | **低**：量化误差比例分析 + 统一 bit-serial 项公式，无形式证明 | 单 PE 比 FP16 小 **24%**；INT6 无损（$\Delta\text{PPL}<0.05$）加速 2.2×/省能 2.31× vs FP16；4b/3b 胜 ANT 1.69× / OliVe 1.48×；+OmniQ 3b $\Delta\text{PPL}=0.89$ | 大批量/Prefill 受限于 bit-serial（比 FlexiBit 慢 7.9×）；激活留在 FP16 仍需浮点对齐；无 Post-P&R、无训练、无精确结合律 |
| **MFSA** (`2610.19645`, arXiv Oct 2026) | 现代多格式 LLM/SciML 矩阵引擎（FP+INT+MX+NVFP4） | 权重驻留脉动阵列 + **共享 DPA-PE**（24×24 可重构乘法器 + 76b 宽累加 + 单次 RNE 归一化）+ **OBSR** | OCP MX (G32 E8M0) 指数域 2 加 1 减在线重基；NVFP4 (G16 E4M3) OBSR+$\mu$ 折进 11×8 乘法器 | RTL → **TSMC 28nm SS 角 Cadence Genus/Innovus Post-Route + Joules 真实 Qwen2.5 波形 @ 1 GHz** | **中低**：OBSR 指数重基与分配律折算恒等式 + 168 真实 GEMM ULP/对抗钳位审计 | DPA 比级联 FMA 小 **1.5–4.5×**；全格式 16×16 仅 3.27 mm²（比 BF16+CFP8 仅 +25.7%）；OBSR 砍 MX 增量 64.2% 面积 / 67.5% 能耗；MXFP4 达 **4.096 TOPS, 0.45 pJ/op, 1.25 TOPS/mm²** | 仅矩阵阵列（无 SRAM/SFU/优化器）；默认 INT 吞吐为同宽 FP 一半；非精确结合律（对抗极端指数差可触发 $8.19\times 10^3$ 钳位偏差）；无下游精度评估 |
| **AnyBCQ** (`2510.10467`, ICLR 2026) | GPU 动态每请求多精度 LLM 解码（`W{2,3,4}A16`） | **BCQ 位平面直接计算**（$\sum \alpha_i B_i, B_i\in\{-1,+1\}$）+ LUT-GEMM 预计算部分和，**免 bit-transpose 与质心查表** | 冻结低位平面 + 逐位残差扩展 + 每精度独立 FP16 组尺度（$g=128$）+ 块级 MRE 校准 | **NVIDIA A100/H100 开源 CUDA GEMV 内核**（无 ASIC RTL） | **低**：经典 BCQ 最小二乘交替优化 + 实证块重建（自承缺乏理论保证） | 单模型比 3 模型省 49% 显存；2b Llama-3.1-8B MMLU 35.32 vs AP 24.66（PPL 19.01 vs 1680.77）；GEMV 最高 4.07× vs FP16；端到端快 AP 7%–17%、带宽利用率 75% | 仅 `M=1` W{2,3,4}A16 解码；4-bit 略逊非均匀 AP（63.15 vs 64.04）；非无洞定点双射，无法做精确结合律/训练；无定制硅片综合 |
