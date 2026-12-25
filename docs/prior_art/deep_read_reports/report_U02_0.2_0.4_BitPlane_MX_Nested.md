# U02 全维度学术精读审计报告：无洞平衡 Radix-16 位平面 + E8M0 + Prop 4-FP4 vs OCP MX、Any-Precision、MatQuant、RRQ、MatGPTQ、Base-13 FP4 Ozaki

- **任务单元**：`U02_0.2_0.4_BitPlane_MX_Nested`
- **对应主张编号**：`0.2`（无洞平衡 Radix-16 位平面 + `E8M0` 共享指数）、`0.4`（`Prop 4-FP4`：$15^2 < 256$，2 片 FP4 无法覆盖 INT8）、`5.9`（无损整合所有模型并统一推理）；并连带核验 `C.4`（无 FP64 芯片合成 FP64）与第 21 篇/第 10 篇技术文档边界。
- **审计基准时间**：2026-12-25
- **精读覆盖统计（6/6 篇全部逐页全文精读，零漏读、零臆造）**：
  1. `2310.10537`（OCP MX, Rouhani et al. 2023）：9/9 页（第 1–9 页）
  2. `2402.10517`（Any-Precision LLM, Park et al., ICML 2024）：20/20 页（第 1–20 页）
  3. `2502.06786`（MatQuant, Nair et al., Google DeepMind, ICML 2025）：31/31 页（第 1–31 页）
  4. `2608.04048`（RRQ, Luo et al., Intel, Aug 2026）：24/24 页（第 1–24 页）
  5. `2602.03537`（MatGPTQ v2, Kleinegger et al., TU Wien/ISTA/Red Hat AI, Sep 2026）：19/19 页（第 1–19 页）
  6. `2608.06812`（Base-13 FP4 Ozaki I/II, Hayashi et al., Nagoya Univ., Aug 2026）：9/9 页（第 1–9 页）

---

## 零、我方基准核查与先置内部自洽审计（Dogfooding Self-Audit）

在逐篇对标先驱文献前，必须先对我方仓库内一手源文档与代码（`01_columnar_int4_bitplanes.md`、`pure_int_llm.py`、`21_why_int4_beats_fp4_int3_int6_and_fft.md`、`10_lossless_compression_limit_and_two_optima.md`、`CLAIMS_VS_PRIOR_ART.md`）进行一致性核对。核查暴露出 **3 处必须立即显式标注的内部不一致或过时表述**：

1. **编码定义在文档与代码之间分裂（必须统一口径）**：
   - `docs/articles/01_columnar_int4_bitplanes.md`（定义 2）写的是**顶层有符号补码 $q_j^{(0)} \in \{-8,\dots,+7\}$ + 精修层全部无符号 $q_j^{(r)} \in \{0,\dots,15\}$**，重构 $\hat{x}_j^{(S)} = s \sum_{r=0}^{S-1} q_j^{(r)} 16^{-r}$，截断前 $k$ 层时需加**半格中点偏置**（`+0.5s`）。此编码对 $S=2$ 双射覆盖 $[-128, 127]$，但截断即向下取整，且跨平面乘法存在 `signed × unsigned` 与 `unsigned × unsigned` 混合符号控制。
   - `allint4/inference/pure_int_llm.py`（`encode_radix16_s_e8m0`, L37–74）实际实现的则是**全平面平衡有符号 Radix-16**：每一层 $w_s \in \{-8,\dots,+7\}$，解析满量程 $Q_{\max}(S)=7(16^S-1)/15$、$Q_{\min}(S)=-8(16^S-1)/15$（$S=2$ 时双射无洞覆盖 $[-136, 119]$ 共 256 个连续整数），通过自底向上带进位提取 `d = ((rem + 8) & 15) - 8; rem = (rem - d) >> 4` 编码。该编码下 $P_0$ 单独即已近似四舍五入（相对中点仅 $-1/30$ 步长微偏），无需外挂 `+0.5s` 偏置，也无需混合有/无符号硬件乘法器。
   - `CLAIMS_VS_PRIOR_ART.md`（条目 `0.2`）括号备注将二者混写成「平衡有符号 P0 单独即为四舍五入 4-bit，+0.5s 中点补偿」——逻辑上自相矛盾，且**无符号前缀截断 + 中点补偿**已被 `MatGPTQ [2602.03537]`（Sec. 3.1 Eq. 3 & Appendix A.1）直接覆盖。
2. **第 21 篇关于 FP4 合成 FP64 的基数上界已被 `2608.06812` 实质证伪/过时**：
   - `21_why_int4_beats_fp4_int3_int6_and_fft.md` 表 2A 声称 FP4 在 FP64（$B=56$）下「2 的幂基数最高只能取基数 8（3 bit/片），需 19 片（$19^2=361$ 次 MAC），INT4 14 片（196 次 MAC）领先 1.58×」。
   - `2608.06812` 证明 FP4(E2M1) 在**非 2 的幂 Base-13** 下仅需 15 片（$15^2=225$ GEMMs，Ozaki I），而在 **RNS+CRT（Ozaki II）** 下仅需 **75 次 FP4 GEMM**（$L=19$ 模数），且在 Blackwell 上跑出 **15.26 TFLOPS 端到端真 FP64**（反超 FP8 Ozaki II）。我方表 2A 必须限定为「受限于 2 的幂移位进制的 Ozaki-I 对比」，不可泛化为 FP4 无法高效做 FP64。
3. **无损整合（Claim `5.9`）存在两套并行口径**：
   - `CLAIMS_VS_PRIOR_ART.md`（5.9）诚实记录 `FP16 → 22.23 bit/权重` 无损重编码实际膨胀 `1.39×`（非压缩）；
   - `10_lossless_compression_limit_and_two_optima.md`（针对 BF16）则展示 3 平面列式 INT4 + `<0.1%` 逃逸表落在 `~12.0–12.4 bit/参数`（叠加字节平面熵编码在 Qwen3-8B 上达 `11.28 bit/参数 = 1.42×`, `BIT_DIFF=0`）。两者分别对应 FP16（10-bit 尾数，5-bit 指数，熵墙高）与 BF16（7-bit 尾数，8-bit 指数，指数冗余大），必须在 5.9 中严格分清 FP16 vs BF16 边界。

---

## 一、论文精读 1：`2310.10537` — Microscaling Data Formats for Deep Learning (OCP MX)

- **文献信息**：Bita Darvish Rouhani et al.（Microsoft, AMD, Intel, Meta, NVIDIA, Qualcomm 六大厂商联合发布），arXiv:2310.10537v3（2023-10-19），共 9 页（精读 1–9 页）。

### (1) 核心问题与适用前提
- **核心问题**：如何制定一套开放工业标准微缩放（Microscaling, MX）数据格式，在 **硬件能效（Hardware Efficiency）**、**模型精度（Model Accuracy）** 和 **用户低摩擦（User Friction，即无需改训练配方/超参即可直接替代 FP32）** 三者之间达成平衡，覆盖 AI 推理（Direct-cast、PTQ、QAT Finetune）与从头训练（含 sub-8-bit 权重/激活/梯度）。
- **适用前提**：面向深度学习矩阵乘与卷积等点积密集型算子（MatMul/Conv）；要求系统保留标量浮点（BF16/FP32）执行所有非点积向量算子（LayerNorm、Softmax、GELU、残差加），并在训练中维护 FP32 主权重（master weights）与常规 Adam 优化器（Fig. 2, p. 4）。

### (2) 数学原理、精确公式/定理与证明深度
- **定位**：**工业标准实证评测论文，无正式数学定理或收敛性证明**。
- **核心语义定义（Sec. 2 & 3, pp. 2–3）**：
  - 一个 MX 块表示长度为 $k$ 的向量 $\{v_i\}_{i=1}^k$，由 1 个共享尺度 $X$ 和 $k$ 个标量元素 $\{P_i\}_{i=1}^k$ 构成：$v_i = X P_i$（若 $X=\text{NaN}$ 则全块 NaN；若 $|X P_i| > V_{\max\text{Float32}}$ 则实现定义）。
  - 标量浮点转 MX 的标准工作算法（Algorithm 1, p. 3，对应 OCP MX Spec Sec. 6.3）：
    $$\text{shared\_exp} \leftarrow \lfloor \log_2(\max_i |V_i|) \rfloor - \text{emax}_{\text{elem}}, \qquad X \leftarrow 2^{\text{shared\_exp}}, \qquad P_i = \text{quantize}(V_i / X)$$
    对超范围正常数做保号截断（clamp），Inf/NaN 不截断；实现简化中将 Float32 subnormal 刷零（p. 3）。
  - **关键代数性质（p. 3–4）**：对二维矩阵按归约维共享尺度，**转置与 MX 量化不可交换**（non-commutative），因此训练前后向需分别沿行与沿列量化，权重 $W_i$ 与 $W_i^T$ 必须生成两份独立的 MX 量化张量（Fig. 2）。

### (3) 数值格式、编码、尺度与比特开销
- **4 类（6 种）OCP MX 合规格式（Table 1, p. 3）**：全部统一采用 **块大小 $k=32$** + **共享尺度 `E8M0`（8-bit 纯 2 的幂指数，无尾数、无 Inf，可编码 NaN，指数范围覆盖 FP32 超集）**：
  - `MXFP8`（`E4M3` / `E5M2`）：8 bit/elem + $8/32 = 0.25$ bit/elem 尺度 = **8.25 bit/elem**；
  - `MXFP6`（`E2M3` / `E3M2`）：6 bit/elem + $0.25$ = **6.25 bit/elem**；
  - `MXFP4`（`E2M1`）：4 bit/elem + $0.25$ = **4.25 bit/elem**；
  - `MXINT8`（`INT8`）：8 bit/elem + $0.25$ = **8.25 bit/elem**。
- **关键缺口**：Table 1 中**没有 `MXINT4`**，也没有任何多平面/嵌套前缀编码。

### (4) 核心算法、在线/离线开销与复杂度
- **四种评测工作流（Sec. 4.2, p. 4）**：
  1. *Direct-cast Inference*：零校准、零微调，在线按 Algorithm 1 直接投影（round-half-to-nearest-even）；
  2. *Error Diffusion PTQ*：基于 GPFQ [8] 的单遍无训练循环误差扩散校准，权激同格式；
  3. *Finetuned Inference (QAT)*：前向全 GEMM 量化、反向全 FP32，微调数个 epoch（需超参搜索）；
  4. *From-scratch Training*：前向与反向全部 GEMM（$A_{i-1}W_i$, $E_i W_i^T$, $A_{i-1}^T E_i$）均动态量化为 MX（round-half-away-from-zero），激活与梯度同格式，向量算子 BF16/FP32，FP32 主权重 + Adam（Fig. 2）。
- **开销**：块大小 $k=32$ 的 max-reduction 与位移量化为 $O(N)$ 访存开销，无 Hessian/二阶求解；但反向需对 $A_{i-1}$、$W_i$ 重新转置量化。

### (5) 硬件/内核/系统实现与真实吞吐延迟
- **实现**：开源 PyTorch 自定义 CUDA **仿真库**（`github.com/microsoft/microxcaling`），在现有 GPU 上模拟 MX 数值精度。
- **真实吞吐/延迟**：**本文未报告任何实机吞吐、延迟、显存或功耗数据**（纯数值精度仿真）。但需客观承认：该标准由 6 大芯片/云厂商共同制定，其 `MXFP8/MXFP6/MXFP4` 后续已直接落地 NVIDIA Blackwell 等真实硬件 Tensor Core。

### (6) 实验规模、模型、基准与精确量化结果
- **判别式推理（11 模型，Tables 2–4, pp. 5–6）**：
  - Direct-cast（Table 2）：`MXINT8` 几乎无损替代 FP32（Transformer-Large WMT-17 BLEU: 27.56 vs 27.63；BERT-Large F1: 93.41 vs 93.47；DeiT-Small ImageNet Top-1: 80.56 vs 80.54；ResNet-50: 77.27 vs 77.40；Wav2Vec 2.0 WER: 18.83 vs 18.90；DLRM AUC: 0.803 vs 0.803）。反观直接转 `MXFP4` 崩塌严重（ResNet-50 42.39%、MobileNet v2 0.25%、Wav2Vec WER 42.62%）。
  - GPFQ 误差扩散 PTQ（Table 3）：`MXFP6_E2M3` 恢复至接近 FP32（DeiT-Small 80.50 vs 80.54），`MXFP4` 显著改善但仍大幅掉点（ResNet-50 69.99%、MobileNet v2 18.88%）。
  - QAT 微调（Table 4）：`MXFP6_E2M3` 基本追平 FP32（ResNet-50 77.27 vs 77.40，Transformer-Large 27.60 vs 27.63）；`MXFP4` 仍明显有损（ResNet-50 74.86%、MobileNet v2 65.41%）。
- **生成式推理（Direct-cast，Tables 5–6, p. 6）**：
  - **GPT3-175B**（Table 5）：`MXINT8` 在全部 6 项任务均落在 FP32 标准差内（Lambada 0.754 vs 0.755，ARC-c 0.481 vs 0.480）；`MXFP4` 全量化明显掉点（Lambada 0.623，ARC-c 0.425）。
  - **LLaMA-7B**（Table 6，注意 Softmax 未量化到 BF16）：WikiText-2 PPL FP32 `9.488` → `MXINT8` `9.504`、`MXFP6_E2M3` `9.628`、`MXFP4 Wt + MXFP6 Act` `11.147`、全 `MXFP4` 崩至 `27.201`。
- **生成式从头训练（GPT 20M / 150M / 300M / 1.5B，按 Kaplan Scaling Law 算力配步数，Tables 7–8 & Figs. 3–4, p. 7）**：
  - 全 `MXFP6_E3M2`（W/A/G 全 6-bit，零改超参）：GPT-1.5B 终态 LM Loss **`2.75` vs FP32 `2.74`**（GPT-300M: 3.12 vs 3.11）。
  - `MXFP4` 权重 + `MXFP6_E3M2` 激活/梯度：GPT-1.5B 终态 LM Loss **`2.76` vs FP32 `2.74`**（GPT-300M: 3.14 vs 3.11）。

### (7) 已知局限与盲区
1. **无渐进位平面/嵌套多精度**：一旦选定 `MXFP4` 或 `MXINT8` 即固定存储，无法从单份权重零拷贝切换精度或按需精修。
2. **缺失 `MXINT4` 与整数生态**：在 4-bit 仅定义非均匀 `MXFP4 (E2M1)`，无法直接组合精确 `INT8`（受限于 `Prop 4-FP4`），也不支持跨精度统一整数硬件原语。
3. **非零浮点与非确定性**：所有向量算子、累加器、主权重、优化器状态均停留在 BF16/FP32，无跨 batch/TP 逐比特确定性保证。
4. **未做正交旋转预条件**：Direct-cast `MXFP4` 在激活离群点下惨崩（LLaMA-7B PPL 27.201）。
5. **本文无真机吞吐/延迟测试**，且小块 $k=32$ 带来 $0.25$ bit/elem 尺度开销（为我方 $k=128$ 的 4 倍）。

### (8) 与我方对应方案的硬核逐维对照
- **对方碾压/领先我方之处**：
  1. **工业标准与芯片生态碾压**：六大巨头共建的开放标准，直接定义 Blackwell/下一代 AI 芯片原生格式；
  2. **跨模态基线广度与从头训练完整性**：覆盖 CV/Speech/RecSys/Translation/GPT3-175B 及 4 档规模（至 1.5B）按缩放律完整从头训练，远胜我方 64.77B 的 15 步短程验证；
  3. **块粒度 $k=32$ 抗离群能力更细**，在不做 Hadamard 旋转时对非均匀分布更鲁棒。
- **本质重叠**：
  - **块共享 `E8M0` 纯 2 的幂整数指数尺度**（Claim `0.2` 的尺度部分）完全属于 Rouhani et al.（ISCA 2023 + 本文 2023）先驱成果。
- **我方领先/真实窄增量**：
  1. **列式多平面可组合 INT4（Radix-16）**：单份存储同时支持 $S=1/2/3/\dots$ 零拷贝升降精度与精确双线性累加，这是 OCP MX 完全缺失的；
  2. **全链路零浮点纯整数前向（`pure_int_llm.py`）与 `int64 Q32` 确定性结合律累加**：消除 BF16/FP32 向量算子与跨 TP/batch 漂移；
  3. **更低的尺度开销（$G=128 \Rightarrow 0.0625$ bit/elem）配 `H128` 旋转抑峰**。

### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与对方向 A 的启示
- **判定修正**：Claim `0.2` 维持 **`P`**，且必须明确注明：`E8M0` 块共享纯 2 的幂指数尺度已被 `2310.10537`（OCP MX）完全先占，我方不可将 `E8M0` 本身作为新颖点。
- **对方向 A（原生整数芯片与理论发文）的启示**：下一代原生整数芯片 RTL/论文（对应 `C.3`）绝不可再以旧 BF16+SFU 作为唯一对手，必须将 **`OCP MX (MXFP4/MXFP6/MXINT8) + FP32 累加`** 作为强制基准，并在相同 `E8M0` 块尺度体系下证明「单一 INT4 位平面原语组合多精度 + 确定性 int64 累加」相对多套专用 MXFP4/FP6/FP8 单元的面积与能效帕累托优势。

---

## 二、论文精读 2：`2402.10517` — Any-Precision LLM (ICML 2024)

- **文献信息**：Yeonhong Park, Jake Hyun, SangLyul Cho, Bonggeun Sim, Jae W. Lee（Seoul National University），ICML 2024，arXiv:2402.10517v4（2024-06-21），共 20 页（正文 1–12 页 + 附录 A–E 第 13–20 页，全部精读）。

### (1) 核心问题与适用前提
- **核心问题**：在个人端侧设备（桌面 GPU、笔记本 GPU、边缘 Jetson）上同时部署多个不同精度/延迟档位的大模型（用于差异化 SLA 或投机解码），如何将 `{3, 4, ..., n}`-bit 多个模型叠加进接近单个 `n`-bit 模型的显存占用中，同时通过专用 GPU 核将低比特真实转化为近线性带宽加速？
- **适用前提**：面向 **Weight-only（$W_k A_{16}$）端侧小 batch 解码（内存带宽受限）**；离线允许依赖校准集计算一阶梯度平方近似的二阶敏感度（SqueezeLLM Fisher 对角近似），运行期仅支持逐位平面解包至 FP16 做乘加。

### (2) 数学原理、精确公式/定理与证明深度
- **定位**：系统与 PTQ 算法论文，**无形式化定理证明**，核心贡献在机制设计与实验反例剖析。
- **增量升阶（Incremental Upscaling, IU，Sec. 4, pp. 4）**：
  - 放弃 Yu et al. (2021) 的从头 QAT 路线，改为两阶段 PTQ：Step 1 先用 SqueezeLLM 非均匀敏感度加权聚类生成最低位宽 **Seed Model**（$n_1=3$-bit）；Step 2 每次将现有每个簇 $c$ 用敏感度加权 1D K-means 拆分为两个子簇（追加 1 个 LSB 比特 `0/1`），递归升至 $n_K=8$-bit 父模型（Fig. 2–3）。任意前缀 $k$ 比特自动构成一个合法 $k$-bit 聚类码本索引。
- **均匀量化升阶失败机制剖析（Table 2 & Appendix E, pp. 13–16）**：
  - **GPTQ+IU 失控截断正反馈（Alg. 1, Fig. 15）**：为继承前缀必须将 $Q_{n+1}$ 强制 clamp 到 $[2Q_n, 2Q_n+1]$；然而 $W_n$ 与 $W_{n+1}$ 的误差补偿轨迹迅速发散，导致截断量沿列呈指数级失控（Llama-2-7B 4-bit WikiText2 PPL 从 5.71 暴涨至 **36.82**，GPTQ-R+IU 亦恶化至 **12.70**，Table 7）。
  - **AWQ+IU 预处理失配（Fig. 16, Table 7）**：AWQ 必须冻结 3-bit 种子模型的通道缩放与裁剪系数供高比特复用，导致 4-bit 全部崩成 **INF**（OPT-6.7B 甚至到 8-bit 仍为 27,632）。

### (3) 数值格式、编码、尺度与比特开销
- **存储格式（Sec. 5.1–5.2, Figs. 4–5）**：
  - **1-bit/平面列式位平面（Bitplane）**：将 $n$-bit 聚类索引拆为 $n$ 个独立 1-bit 向量（`bit 7` MSB 到 `bit 0` LSB），执行 $k$-bit 时只读前 $k$ 个位平面。
  - **多份查表码本（Centroid LUTs）**：对每个支持位宽 $k$ 及每个输出通道（$n_{\text{out}}$），单独存一张 $2^k$ 项 FP16 质心表（8-bit 每通道 256 个 FP16 = 512 字节！）。
- **实际显存开销（Table 1, p. 3）**：Llama-2-7B 单独部署 `{3,4,5,6,7,8}` 需 `29.9 GB`，Any-Precision 仅需 **`8.4 GB`**（省 **3.56×**）；`{4,8}` 需 `7.7 GB`（vs `10.8 GB`, 1.40×）。但在 MatGPTQ 复测中（`2602.03537` Table 1），Llama-3.1-8B 的 AP 检查点达 **10 GB**（明显大于统一共享尺度的 MatGPTQ 8 GB），根源就是每档位宽独立质心表的元数据膨胀。

### (4) 核心算法、在线/离线开销与复杂度
- **离线构建耗时（Table 5, p. 8）**：在 24 核 Intel i9-13900K CPU 上，3→8 bit 聚类+升阶总计 **< 1 分钟**（Llama-2-7B `51.8 s` = Seed Gen `36.2 s` + IU `15.6 s`；Mistral-7B `55.4 s`）。**注意隐性前提**：Table 5 未计入前置计算 SqueezeLLM 梯度敏感度矩阵的 GPU 时间（据 `2602.03537` Table 1 端到端实测在 A6000 上总计约 `~35 min`）。
- **在线解码复杂度**：每线程处理 32 个权重（4×32-bit 位向量），经历 5 步：加载激活与位平面 → 寄存器内位转置（Bit-transpose）→ 移位掩码算查表地址 → Shared Memory 查 FP16 质心 → FP16 MAC（Fig. 6）。

### (5) 硬件/内核/系统实现与真实吞吐延迟
- **实现**：自研 CUDA **SIMT**（非 Tensor Core）核，集成进 **TensorRT-LLM**，代码开源（`SNU-ARC/any-precision-llm`）。
- **三项硬核 GPU 核优化（Sec. 5.3, Figs. 7–9, Fig. 10 消融）**：
  1. **WLO（Weight Bitplane Layout Optimization）**：离线对每 4 字节位平面做步长 256 的字节置换，使 Warp 内 32 线程加载 16B FP16 激活时完全合并访存（coalesced）；
  2. **IBT（Improved Bit-Transpose）**：将 32-bit 寄存器视为 8 个 4-bit SIMD 子向量并行转置，4-bit 仅需 **40 条位运算**（相比 Hacker's Delight 两次 8×8 转置需 76 条近乎减半）；非 2 的幂位宽向上对齐到最近 2 的幂；
  3. **TLM（Table Lookup Merging，针对 3-bit）**：将相邻两个 3-bit 索引拼成 6-bit 索引，查扩展的 64 项成对质心表 `(c_i, c_j)`，每 32-bit 位向量查表位运算从 24 条降至 16 条。
- **真实微基准与端到端吞吐（Table 6, Figs. 11–13, Tables 9–11）**：
  - **GEMV 相对 cuBLAS FP16 加速（Table 6, Llama-2-7B）**：
    - RTX 4090：3-bit **3.99×–4.67×**，4-bit **3.03×–3.43×**，8-bit **1.56×–1.81×**；
    - RTX 4070 Laptop：3-bit **4.97×–5.29×**，4-bit **3.66×–3.84×**，8-bit **1.72×–1.87×**；
    - Jetson AGX Orin：3-bit **3.84×–4.35×**，4-bit **2.96×–3.31×**（显著碾压 SqueezeLLM 4-bit 的 1.94×–2.04×）。
  - **端到端 TensorRT-LLM（Llama-2-7B，生成 128/1024 tokens，Fig. 12）**：
    - RTX 4090（128 tok）：FP16 `68 tok/s` → 8-bit `111` → 4-bit `207` → 3-bit **`262 tok/s`**（`3.85×`）；
    - RTX 4070 Laptop（128 tok）：FP16/8-bit OOM → 7-bit `32` → 4-bit `65` → 3-bit **`84 tok/s`**。
  - **大 batch / Prefill 退化（Fig. 11, Table 11）**：因不用 Tensor Core，$M > 16$ 时慢于 cuBLAS，被迫退化为「独立解包核 + cuBLAS FP16」（恒定多付 `~100 µs` 解包延迟）。

### (6) 实验规模、模型、基准与精确量化结果
- **模型**：Llama-2-7B、Mistral-7B、OPT-6.7B/2.7B/1.3B（共 5 模型，无 70B/MoE）。
- **困惑度（Table 3, p. 8）**：以 3-bit 为种子升阶至 4–8 bit，相对独立量化 SqueezeLLM 的 PPL 增量在绝大多数场景 `< 0.1`（Llama-2-7B WikiText-2：FP16 `5.47`，4-bit `SqLLM+IU 5.62 vs SqLLM 5.61`，5-bit `5.50 vs 5.50`，6/7/8-bit 全部 `5.47`；仅 OPT-6.7B 4-bit PTB +0.23 与 OPT-1.3B 4-bit PTB +0.14 超过 0.1）。
- **5 项零样本平均精度（ARC-e/c, HellaSwag, PIQA, WinoGrande，Table 4 & Table 8）**：全部掉点在 `0.2%` 以内（Llama-2-7B FP16 `69.0%`：3b `66.2%`, 4b `68.2%`, 5b `68.8%`, 6/7b `68.9%`, 8b `69.0%`）。
- **在后续新模型上的短板（由 `2602.03537` Table 2 独立复测揭示）**：在 Llama-3.1-8B-Instruct 3-bit 下，AP 掉至 `64.07`（GSM8K 仅 `58.50`），大幅落后于 MatGPTQ `68.83`（GSM8K `68.28`）。

### (7) 已知局限与盲区
1. **非线性码本摧毁了算术可组合性**：质心表是非线性映射，无法做 `W = Σ 16^{-r} W^{(r)}` 的线性双线性外积分解，故**完全无法做整数×整数 GEMM、无法量化激活、无法做精确 `int64` 累加、更无法合成 FP64/FP128**。
2. **质心表随位宽指数爆炸**：$2^k$ 项/通道限制其最多停留在 8-bit（256 项），根本不可能无损扩展到 12-bit（4096 项/通道）或更高精度。
3. **仅限小 batch SIMT 推理**：不使用 Tensor Core，$M>16$ 必须两阶段解包回写全局显存再调 cuBLAS，不适合数据中心高并发服务。
4. **未覆盖训练、激活量化、确定性累加**。

### (8) 与我方对应方案的硬核逐维对照
- **对方碾压/领先我方之处**：
  1. **1-bit 级细粒度精度档位（3/4/5/6/7/8-bit 逐比特切换）**，而我方 Radix-16 位平面以 4-bit 为粒度（$S=1/2/3 \Rightarrow 4/8/12$-bit，需靠层间混合实现等效小数位宽）；
  2. **端侧单卡多平台（4090/4070 Laptop/Jetson Orin）极致 SIMT 位转置核 + TensorRT-LLM 完整集成**，3-bit 端到端实测 `3.85×` 提速非常扎实。
- **本质重叠**：
  - **列式位平面（Bitplane）存储实现单检查点按需加载前缀、零拷贝省带宽**（Claim `0.2` 与 `5.9` 的核心系统范式）在 2024 年即由本文在 LLM 上完整跑通。
- **我方领先/真实窄增量**：
  1. **线性可组合代数结构**：我方 Radix-16 位平面 + `E8M0` 无需查表 LUT，满足分配律 $A \cdot B = (s_A s_B)\sum 16^{-(p+q)} A^{(p)}B^{(q)}$，因此能统一支持 `W4A4/W4A8`、全链路零浮点推理（`pure_int_llm.py`）、`int64` 精确结合律零漂移累加、纯整数训练与 FP64/FP128 合成——这些是 LUT 非均匀位平面原理上无法企及的；
  2. **无质心表爆炸，天然支持 12-bit BF16 无损归档（Mode-1）**。

### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与对方向 A 的启示
- **判定修正**：
  - Claim `0.2` 维持 **`P`**；
  - Claim `5.9` 维持 **`P`**，但建议补充精确区分：Any-Precision 仅解决「**同一模型**多档有损精度（3–8 bit）的单检查点部署」，并非 `BIT_DIFF=0` 无损归档，也非跨架构统一；同时我方 5.9 需明示 **BF16 3-plane+逃逸表（`~12.0–12.4 bit`, 压缩 `1.29–1.42×`）与 FP16（`22.23 bit`, 膨胀 `1.39×`）的本质差异**。
- **对方向 A 的启示**：在阐述列式位平面硬件与系统价值时，应直面对比「LUT 非均匀位平面（AP）vs 线性算术位平面（Radix-16）」的结构分水岭：前者死在 $W_k A_{16}$ 推理与 $k \le 8$，后者才是唯一能打通 **W4A4/训练/确定性累加/超算高精度** 的原生整数硬件原语。

---

## 三、论文精读 3：`2502.06786` — Matryoshka Quantization (MatQuant, ICML 2025)

- **文献信息**：Pranav Nair*, Puranjay Datta*, Jeff Dean, Prateek Jain, Aditya Kusupati（Google DeepMind），arXiv:2502.06786v3（2025-03-03，ICML 2025），共 31 页（正文 1–12 页 + 参考文献与附录 A–H 第 13–31 页，全部精读）。

### (1) 核心问题与适用前提
- **核心问题**：如何利用标准整数类型（`int8` 内嵌 `int4`、`int2` MSB 前缀）天生的套娃（Matryoshka）嵌套结构，通过联合多尺度训练获得**单一量化模型**，按部署约束切片出多档精度（含未显式训练的插值位宽 `int6/int3` 与层间 Mix'n'Match），并突破极低比特 `int2` 的严重掉点瓶颈？
- **适用前提**：依赖**基于梯度的学习型量化底座**（QAT 或 OmniQuant，通过 STE 反向传播），面向 **Weight-only 推理**（主实验仅量化 FFN 权重，仅 Table 6 尝试 FFN+Attention QAT）；离线需 10M–300M C4 训练 token 与 TPUv5e 算力。

### (2) 数学原理、精确公式/定理与证明深度
- **定位**：算法实证论文，**无正式定理证明**，但给出了清晰的数学定义与有趣的分布右移机理解释（Sec. 3.2 & 5.3, Fig. 1c, Fig. 4）。
- **核心切片算子（Eq. 6, p. 5 & Appendix A, p. 16）**：
  对无符号 $c$-bit 量化整数 $q^c \in \{0,\dots,2^c-1\}$，抽取 $r$-bit（$0<r<c$）：
  $$S(q^c, r) = \text{clamp}\!\left(\left\lfloor \frac{q^c}{2^{c-r}} \right\rceil,\; 0,\; 2^r - 1\right) \cdot 2^{c-r}$$
  其中四舍五入使用第 $(r+1)$ 个 MSB（向高桶推入以保留大值信息），`clamp` 防止进位溢出（如 `240/64=3.75→4` 被截回 `3`）。
- **v1 勘误衍生发现——Extra Precision MatQuant（Sec. 7 Errata, Eq. 8, p. 11）**：
  初稿遗漏了 `clamp`，即 $S(q^c, r) = \lfloor q^c / 2^{c-r} \rceil \cdot 2^{c-r}$，使 $r$-bit 模型意外多出第 $(2^r+1)$ 个桶（如 2-bit 多出 `4*64=256`）。仅 ~2%–5% 参数落入该额外桶（等效 `2.050` bit），却在 Gemma-2 9B 上把 `int2` 精度一口气拉升 **+5%（叠加共蒸馏 +6%）**，说明 1 个额外比特足以吸收关键权重离群点。
- **联合多尺度目标函数（Eq. 7, p. 5）**：
  $$\min_\theta \frac{1}{N} \sum_{i \in [N]} \sum_{r \in R} \lambda_r \cdot \mathcal{L}\Big(F\big(S(Q(\theta, c), r), x'_i\big),\, y'_i\Big)$$
  默认 $R = \{8, 4, 2\}$，结合无符号非对称 MinMax 量化（Eq. 1/3：含浮点缩放 $\alpha$ 与零点 $z$）。
- **Single Precision MatQuant 机制（Sec. 5.3）**：设 $R=\{2\}$（$\lambda_8=\lambda_4=0$）但仍从 `int8` 切片 `int2`，比原生 `int2` 训练再高 `~1%`（总计高 `4–7%`），归因于多出的 6 个低位比特提供了梯度优化自由度，驱动权重直方图整体右移至更高有效桶（Fig. 1c, Fig. 4）。
- **浮点不可嵌套性讨论（Sec. 5.5, p. 10）**：明确指出 FP8/FP4 的指数位按 $2^e$ 呈指数倍扩张桶宽，切片无法得到均匀等宽桶，因此套娃切片很难直接推广到浮点格式。

### (3) 数值格式、编码、尺度与比特开销
- **基础格式**：标准**无符号非对称整数** `uint8`（$[0, 255]$）+ 浮点尺度 $\alpha$ + 零点 $z$（论文未明确报告 group size，由 `2602.03537` Appendix B 指出原文未提分组细节）。
- **隐蔽读取开销（重大格式缺陷）**：因为 Eq. 6 的舍入依赖第 $(r+1)$ 位，**真实部署抽取 $r$-bit 模型必须读取 $r+1$ 比特并执行舍入与截断**（非严格 $r$-bit 前缀读取，且相邻比特网格细胞不嵌套，详见 `2602.03537` Fig. 4a）。
- **Extra Precision 变体开销**：平均 `2.050–2.052` bit（2-bit 档）、`3.029–3.031` bit（3-bit 档）、`4.022–4.023` bit（4-bit 档），但需要稀疏外挂位图与定制稀疏加法 CUDA 核（p. 12）。

### (4) 核心算法、在线/离线开销与复杂度
- **离线训练开销（Appendix B, p. 16）**：全部跑在 TPUv5e 上；OmniQuant 底座用 128 条 × 2048 序列训 10M tokens（`int2` 基线 20M tokens，lr=1e-3，bs=4；按 `2602.03537` Table 1 复测 A6000 耗时 `~7 小时`）；QAT 底座用 100M C4 tokens（Attn+FFN 用 300M tokens，bs=16，seqlen=8192，lr=1e-5）。还需对权重超参 $(\lambda_8, \lambda_4, \lambda_2)$ 做线性网格搜索（Gemma 用 `(0.1,0.1,1.0)`，Mistral 用 `(0.4,0.4,1.0)` / `(0.2,0.2,1.0)`）。
- **在线开销**：未实现真实推理系统，仅在模拟假量化框架下评估；Mix'n'Match 支持跨层异构位宽（Pyramid 策略：中间层 `int8`、首尾层 `int2` 最优，Appendix B）。

### (5) 硬件/内核/系统实现与真实吞吐延迟
- **完全空白**：**无任何 GPU/TPU 定制推理核，无开源代码，无实测吞吐/延迟/显存节省数据**。Sec. 5.4 与 Sec. 7 均将高效位宽切片核和稀疏加核留作未来工作。

### (6) 实验规模、模型、基准与精确量化结果
- **模型与基准**：Gemma-2 2B / 9B、Mistral 7B；评估 C4 log pplx 与 6 项零样本平均精度（ARC-c/e, BoolQ, HellaSwag, PIQA, WinoGrande）。
- **FFN-only OmniQuant（Table 1, p. 6）**：
  - Gemma-2 9B（BF16 `74.38`）：`int8` `74.05` vs Baseline `74.59`；`int4` `73.83` vs `74.33`；**`int2` `63.35` vs Baseline `60.24`（`+3.11%`）vs Sliced int8 `38.11`**；插值 `int6` `73.92`、`int3` `72.87`（vs Baseline `73.23`）。
  - Mistral 7B（BF16 `73.99`）：`int2` **`62.75` vs Baseline `59.74`（`+3.01%`）**；`int4` `73.06` vs `73.62`（而 Sliced int8 崩至 `38.51`）。
- **FFN-only QAT（Table 2, p. 8）**：
  - `int2` 提升更大：Gemma-2 2B `+4.46%`（`52.20 vs 47.74`）、Gemma-2 9B `+6.27%`（`62.29 vs 56.02`）、Mistral 7B **`+7.02%`**（`61.97 vs 54.95`）；但作者坦承 QAT 在 100M C4 上过拟合（log pplx 下降但下游精度反不如 OmniQuant）。
- **共蒸馏（Table 4, p. 9）**：Gemma-2 9B OmniQuant `[8,4,2, 8→4;2]` 将 `int2` 推至 `64.32`（`+0.97%`）。
- **Extra Precision MatQuant（Tables 7–8, p. 11）**：Gemma-2 9B `2.050`-bit 达 `68.25`（加 `[8,4,2, 8→2]` 共蒸馏飙至 **`70.17`**，相对标准 MatQuant `63.35` 暴涨 `+6.82%`）。
- **FFN + Attention QAT（Table 6, p. 10）**：基线 QAT 在 `int2/int3` 直接发散崩溃（`-`），MatQuant 虽然稳定收敛，但精度仍惨烈掉点（Gemma-2 9B `int2` 仅 `44.19`、`int3` `63.63`；Mistral 7B `int2` `38.36`、`int3` `40.55`，远不如单精度 S.P. MatQuant 的 `67.59`）。

### (7) 已知局限与盲区
1. **严重依赖梯度优化与重训练资源**，不支持免训练/单遍 PTQ，且开源代码缺失。
2. **主结果限于 FFN-only**；一旦纳入 Attention 权重，2–3 bit 联合优化即出现大幅退化（Table 6；在 `2602.03537` Table 2 复测 Llama-3.1-8B-I 全层 3-bit 跌至 `49.65`）。
3. **切片算子读取 $r+1$ 比特 + clamp**，破坏了严格按位宽读取和细胞严格嵌套性。
4. **零系统实现**：无位平面布局、无内核、无实测速度。
5. **仅限 $W_r A_{16}$ 权重模拟量化**：无激活量化、无纯整数计算、无确定性累加、无高精度组合。

### (8) 与我方对应方案的硬核逐维对照
- **对方碾压/领先我方之处**：
  1. **极低比特 `int2 / int3` 联合优化与插值机制**：通过联合损失 + 共蒸馏 + Single Precision 过参数化，把 `int2` 从随机猜测救活到 63%–70%，我方在未训练 RTN 下连 `W3A3` 都会崩（Article 21 实测 PPL `+1,100%~+3,268%`）；
  2. **2.05-bit 额外桶离群点发现**与 **Pyramid Mix'n'Match 层间配置规律** 具有深刻算法洞见。
- **本质重叠**：
  - **利用整数 MSB 前缀嵌套结构实现单检查点多精度推理**（Claim `0.2` 核心思想）已被 MatQuant 明确提出并命名为标准范式；Sec. 5.5 亦早已指出浮点格式因指数位非线性难以做前缀嵌套切片（与 `0.4` 方向一致）。
- **我方领先/真实窄增量**：
  1. **零训练/免重训、严格 $r$-bit 无前瞻位读取与平衡有符号编码**（无需多读第 $r+1$ 位，无需 clamp，无零点 $z$）；
  2. **完整端到端纯整数系统与真机内核**：我方拥有 Triton/CUDA 纯整数核、`W4A4/W4A8` 与纯整数全层前向（`pure_int_llm.py`）、64 卡 125B 训练与 70B 跨 TP 零漂移实测，而 MatQuant 停留在 TPU 假量化仿真；
  3. **多平面向上组合到高精度（INT8/INT12/FP64/FP128）与 BF16 无损归档**，而 MatQuant 最高仅 `int8` 且单向向下有损切片。

### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与对方向 A 的启示
- **判定修正**：Claim `0.2` 维持 **`P`**；可进一步指出 MatQuant 的 `S(q^c, r)` 需要前瞻 $(r+1)$-th bit 且无法零拷贝直接做纯整数双线性乘加，这是我方平衡 Radix-16 位平面的精准技术差异点。
- **对方向 A 的启示**：我方目前在 `S=1`（4-bit）以下缺乏竞争力；若在方向 A 的纯整数训练/量化栈中引入 **MatQuant 风格的联合多平面损失（如 $S=1$ 与 $S=2$ 联合训练 + $S=2 \to S=1$ 共蒸馏）**，有望在不改动 `E8M0 + Radix-16` 硬件格式的前提下，大幅压低 `S=1` 旋转纯整数模型的精度损失（特别是修复 Article 21 中 Llama-3.1-8B 需 70%+ MAC 升级的痛点）。

---

## 四、论文精读 4：`2608.04048` — Recurrent Residual Quantization (RRQ, Intel, Aug 2026)

- **文献信息**：Yu Luo, Bo Dong, Wenhua Cheng, Haihao Shen（Intel），arXiv:2608.04048v1（2026-08-04），共 24 页（正文 1–9 页 + 参考文献 10–11 页 + 附录 A–I 第 11–17 页 + NeurIPS Checklist 17–24 页，全部精读）。

### (1) 核心问题与适用前提
- **核心问题**：MatQuant 依赖梯度训练、MatGPTQ 依赖校准集和 Hessian 且耦合所有位宽，且二者均无法直接复用已有低比特量化检查点。能否用**免校准、免 Hessian、可插拔的递归残差量化**从单一检查点提供 2/4/6/8-bit 多档精度，并从理论上刻画残差分解何时优于直接定比特量化？
- **适用前提**：面向 **Weight-only PTQ**（离线需原 FP16/BF16 权重以计算残差，支持复用已有 2-bit 检查点如 SignRoundV2 作为底座）；特别适用于组内存在**极端局部离群点**的重尾权重分布。

### (2) 数学原理、精确公式/定理与证明深度
- **定位**：算法框架 + **双总体离群点理想化解析理论**（Sec. 3.3–3.4 & Sec. 4，初等不等式推导，非渐近概率定理）。
- **递归残差重构（Eqs. 4–8 & Alg. 1, p. 4）**：
  $$Q_0^j = Q_{b_0}(x^j, z_0^j),\quad r_0^j = x^j - \hat{x}_0^j,\quad Q_k^j = Q_{b_k}(r_{k-1}^j, z_k^j),\quad r_k^j = r_{k-1}^j - \hat{r}_k^j$$
  前缀 $t$ 级重构为加性求和（Eq. 8 & 19）：$\tilde{W}^{(t)} = \hat{W}_0 + \sum_{k=1}^t \hat{R}_k$，对应矩阵乘线性拆分为 $A \tilde{W}^{(t)} = A\hat{W}_0 + \sum_{k=1}^t A\hat{R}_k$（Eq. 20, Appendix C）。
- **组内离群点指标**：定义组内 **Peak-to-Mean Ratio (PMR)** = $\max_j |w_j| / \text{MAE}(w)$（group=128）。
- **双总体临界离群阈值定理（Eqs. 9–17, pp. 5–6）**：
  设组内绝大多数正常权重落于 $[-r, r]$，单个大离群点将范围拉宽到 $[-r, K]$（$K>r$），总比特预算 $B = n_1 + n_2$。
  - 直接 $B$-bit 均匀量化：$E_{\text{direct}} \approx \frac{K+r}{4(2^B-1)}$；
  - 理想化两级 RRQ（第一级吸收 $K$ 后，残差完全回落至 $[-r, r]$）：$E_{\text{rrq}} \approx \frac{r}{2(2^{n_2}-1)}$；
  - **RRQ 胜出的精确充要条件（Eq. 13）**：
    $$K > r\left(2\cdot\frac{2^B-1}{2^{n_2}-1} - 1\right) \approx r(2^{n_1+1}-1)$$
  - $B=4$ 精确临界阈值（Table 3, p. 6）：`1+3` 为 $K > 3.29r$；**`2+2` 为 $K > 9r$**；`3+1` 为 $K > 29r$。
  - 多离群点与 $T$ 级推广（Eqs. 15–16）：以经验残差半径 $B_{r,n_1} = \max\{r, \rho(K_2)\}$ 替代 $r$，得 $K_1 > 2 B_{r,T-1} \frac{2^B-1}{2^{n_T}-1} - r$。

### (3) 数值格式、编码、尺度与比特开销
- **默认配置**：`2+2+2+2` 四级对称 2-bit 整数（group size = 128），提供 `{2, 4, 6, 8}`-bit 四个前缀档位；对称配置无 zero-point（附录 I 亦消融非对称变体与 group=64）。
- **关键开销差异——各级独立 FP16 尺度**：与 MatGPTQ/我方的**跨平面单共享尺度**不同，RRQ 每一残差级都存一份独立的 **16-bit 组尺度**！4 级累计尺度元数据达 $4 \times 16 / 128 = \mathbf{0.50\text{ bit/weight}}$（是 MatGPTQ 单共享 16-bit 尺度的 4 倍，是我方共享 `E8M0` $8/128 = 0.0625$ bit/weight 的 **8 倍**！）。
- **实测序列化包体积（Table 12, p. 15，仅含量化线性层，不含 emb/lm_head/norm）**：
  - Qwen3-8B：RRQ(2,4,6,8) = `7,322,960 KB`（相对 4 个独立检查点估算 `17,401,564 KB` 省 `2.38×`，但比 MatGPTQ(3,4,8) `6,996,980 KB` **大 4.7%**）；
  - Phi-3-Med：RRQ = `14,265,176 KB` vs MatGPTQ `13,729,296 KB`（**大 3.9%**）。

### (4) 核心算法、在线/离线开销与复杂度
- **离线构建极速且零依赖（Table 4 & Appendix H, pp. 7, 15）**：在单卡 A100 80GB 上，构建 Qwen3-8B 完整全 RTN 2/4/6/8-bit 包仅需 **1,293 秒**（其中 4 遍 2-bit RTN 量化仅占 412 秒，其余 881 秒为保存 QDQ 假量化模型与 I/O），比同环境实测 MatGPTQ（4,239 秒）**快 3.3×**。（*精读发现内部微小数字不一致*：Checklist 第 8 项 p. 21 仍残留旧稿数字「1,118 秒/3 级、每遍 153 秒」，与正文 1,293 秒/412 秒未完全同步。）
- **在线计算模式**：多级独立反量化 GEMM 求和，每一级因尺度独立且非 2 的幂固定倍数关系，**无法合并成单尺度移位累加**。

### (5) 硬件/内核/系统实现与真实吞吐延迟
- **完全缺失**：全部实验基于 Intel AutoRound 的**假量化 QDQ 模拟**，**无定制推理核、无延迟/吞吐实测、代码尚未公开**（Checklist Q4/Q5 诚实答 `[No]`，Sec. 5.4 & 6 明确将核优化留作未来工作）。

### (6) 实验规模、模型、基准与精确量化结果
- **模型规模**：6 个主力模型（Llama-3.1-8B / 8B-Instruct、Qwen3-8B-Base / 8B / 14B、Phi-3-medium），外加 Gemma-2 9B、Mistral 7B（Table 7）与 Llama-3.1-70B-Instruct（Table 8）。评估 5 项零样本 Task Avg（ARC-c/e, HellaSwag, PIQA, WinoGrande）与 WikiText-2 PPL。
- **核心精度结果（Table 5, p. 8）**：
  - **8-bit 与 6-bit**：全 RTN 的 `RRQ (RTN)` 几乎追平 16-bit 并在 4/6 模型上超越对称版 MatGPTQ（如 Phi-3-Med 6-bit：RRQ(RTN) `76.43` / RRQ(sym) `76.71` vs MatGPTQ `73.66`；Llama-3.1-8B-I 6-bit：RRQ(RTN) `74.46` vs MatGPTQ `73.11`）。
  - **4-bit 高度依赖模型离群度（Table 5 & Table 9, pp. 8, 14）**：
    - 离群点温和的 Llama-3.1（Max group-max K/MAE `~64`）：`RRQ (RTN) 2+2` 落后直接 4-bit RTN（`-0.38` / `-1.02` 分），`RRQ (sym)` 甚至落后 `-1.18` / `-1.00` 分；
    - 离群点剧烈的 Qwen3/Phi-3（Max K/MAE `93–116`）：`RRQ (sym)`（配 SignRoundV2 2-bit 底座）在 Qwen3-14B（`75.22 vs 75.07`）和 Phi-3-Med（`76.92 vs 76.56`）反超直接 RTN 4-bit；但全 RTN 版在 Qwen3 三模型上仍落后直接 RTN 4-bit `-0.59` 到 `-1.27` 分。
  - **2-bit 底座**：`RRQ (RTN)` 明显偏弱（Llama-3.1-8B 仅 `52.85`），需靠 `SignRoundV2` 拉升 +2.42 至 +10.44 分（Llama-3.1-8B `63.29`）。
  - **精读捉虫（原论文 Table 5 印刷/复制错误）**：Table 5（p. 8）中 Qwen3-14B 的 2-bit `RRQ (sym)` 栏填了 `PPL=9.38, Avg=75.22`，与上方 4-bit `RRQ (sym)` 栏完全相同，系明显复制错误；对照附录 Table 13（p. 16）可知其真实 INT2 Task Avg 应为 **`67.91`**（group=128）/ `68.18`（group=64）。
  - **70B 大模型（Table 8, p. 13）**：Llama-3.1-70B-Instruct 4-bit RRQ 8 项均值 `77.96%` vs 16-bit `78.79%`（MMLU `80.19% vs 82.57%`）。
  - **探索性 Prefill/Decode 拆分（Appendix B, Table 6）**：Qwen2.5-72B-Instruct 用 BF16-prefill + INT2-decode 在 GSM8K 达 `0.9045`（vs BF16/BF16 `0.9037`，INT2/INT2 `0.8666`）。

### (7) 已知局限与盲区
1. **无真实核与系统实现**，多级独立 FP16 尺度的反量化/累加带宽与计算开销完全未实测验证。
2. **4-bit 在平坦分布下天然吃亏**（拆成 2+2 损失正常值分辨率，在 5/6 模型上全 RTN 4-bit 输给直接 RTN 4-bit，Table 9）。
3. **跨级独立浮点尺度破坏纯整数移位结合律**：每级尺度 $s_k$ 为任意浮点，无法在定点/整数域内做固定移位精确累加，也无法实现无洞整数双射。
4. **对第一级底座高度敏感**，且主表对比的 MatGPTQ 系旧版对称配置（`2504.20367`），未对标新版非对称带核 MatGPTQ（`2602.03537`）。

### (8) 与我方对应方案的硬核逐维对照
- **对方碾压/领先我方之处**：
  1. **不旋转条件下的重尾离群点自适应能力**：通过每级独立重标定浮点尺度 $s_k$，第一级吸收极端离群点后，第二级自动放大聚焦正常值残差，免校准即可应对 `K/MAE > 100` 的未旋转权重；
  2. **双总体离群阈值理论（Eq. 13–17）**非常清晰地给出了「多级残差 vs 直接定比特」的解析相界；
  3. **可复用已有外部 2-bit 检查点**（如 SignRoundV2）直接叠加高精残差。
- **本质重叠**：
  - **加性多阶段低比特分解（$W = \sum_k W^{(k)}$）与前缀多精度复用**（Claim `0.2` 概念家族）。
- **我方领先/真实窄增量（核心第一性原理对照！）**：
  1. **正交旋转从根源消灭了 RRQ 赖以成立的离群前提**：RRQ 证明了只有当 $K > 9r$（2+2 分解）时独立多尺度残差才优于直接定比特。而我方引入零乘法 `H128` 哈达玛旋转后，125B 权重极差塌缩 `125.5×`，8B 激活最坏层 p95 波峰因子从 `11.27` 压到 `3.47`，组内分布迅速趋近各向同性高斯——**直接摧毁了 RRQ 的离群优势区**，此时我方固定 Radix-16 共享 `E8M0` 位平面以 **1/8 的尺度元数据（0.0625 vs 0.50 bit）**、**无洞满量程 256 级精确覆盖** 和 **纯整数移位结合律** 全面占优！
  2. **我方具备全链路纯整数执行、真实 GPU 内核与训练/超算贯通**，RRQ 仍停留在纯假量化模拟。

### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与对方向 A 的启示
- **判定修正**：Claim `0.2` 维持 **`P`**；在对比表中应清晰标注 RRQ 属于**「每级独立浮点尺度的非固定基残差分解」**，与我方**「单共享 `E8M0` + 固定 Radix-16 位平面 + `H128` 抑峰」**形成严格互补的物理适用域（未旋转重尾 vs 旋转各向同性）。
- **对方向 A 的启示**：论文中可专门构造一组**解耦阶梯对比实验**：同一模型在不旋转（高 PMR）vs `H128` 旋转（低 PMR）下对比 RRQ（多级独立尺度）与我方 Radix-16 位平面（共享 `E8M0`），从第一性原理实证「旋转将最优表示从多尺度残差推向单尺度固定基位平面」，为原生整数芯片砍掉多级浮点尺度乘法器提供极硬的理论依据。

---

## 五、论文精读 5：`2602.03537` — MatGPTQ (TU Wien / ISTA / Red Hat AI, Sep 2026)

- **文献信息**：Maximilian Kleinegger, Elvir Crnčević, Dan Alistarh（TU Wien, ISTA, Red Hat AI），arXiv:2602.03537v2（2026-09-30），共 19 页（正文 1–9 页 + 参考文献 10–12 页 + 附录 A–E 第 13–19 页，全部精读）。

### (1) 核心问题与适用前提
- **核心问题**：现有嵌套多精度方案存在两难——MatQuant 依赖昂贵梯度训练且读 $r+1$ 位、无开源核；Any-Precision（AP）和 AnyBCQ（AB）元数据沉重（质心表/逐位尺度），且核仅支持 `bs=1` 或 `bs≤16` 解码、Prefill 与大 batch 均退化为解包+cuBLAS。如何在**单遍无梯度 PTQ** 下，用最紧凑的单共享尺度格式实现**严格 $r$-bit 读取**，并交付支持 Prefill + 全 batch 的 **Tensor Core CUDA 核与 vLLM 集成**？
- **适用前提**：面向 **Weight-only（$W_r A_{16}$）数据中心及端侧 LLM 推理服务**（Ampere/Ada/Hopper GPU）；离线需要校准集（1024 × 2048 FineWeb-Edu tokens）和逐层 Hessian 计算。

### (2) 数学原理、精确公式/定理与证明深度
- **定位**：算法与系统工程强耦合论文，给出清晰的最优重中心化误差推导与多精度 OBS 误差传播公式（Sec. 3.1–3.2 & Appendix A）。
- **严格 $r$-bit 真前缀切片 + 中点重中心化（Sec. 3.1, Eq. 3 & Appendix A.1, Fig. 4）**：
  $$S'(q, r) = \left\lfloor \frac{q}{2^{c-r}} \right\rfloor \cdot 2^{c-r}, \qquad q \in \{0,\dots,2^c-1\}, \qquad \delta_r = \frac{2^{c-r}-1}{2}$$
  - **关键性质**：直接丢弃低 $d=c-r$ 比特，**零前瞻位读取、零进位、零 clamp、网格细胞严格嵌套**；重中心化偏置 $\delta_r$ 最小化均匀分布码字的均方根误差（Fig. 4b：全位宽 2/3/4/6-bit 归一化 RMS 误差/步长均为 **`0.29`**，严胜原生截断 `0.47–0.57` 且优于 MatQuant 前瞻舍入 `0.30–0.32`！）；且推理时 **$\delta_r$ 直接吸收进非对称零点 $z_\ell$**，零额外算术开销！
- **多精度联合 GPTQ 目标（Eq. 5–6, p. 5 & Alg. 1–2, p. 14）**：
  $$\arg\min_{Q_\ell^c, s_\ell, z_\ell} \sum_{r \in R} \lambda_r \left\| \hat{W}_{\ell,r} X_\ell - W_\ell X_\ell \right\|_2^2, \qquad \hat{W}_{\ell,r} = s_\ell\!\left(S'(Q_\ell^c, r) + \delta_r - z_\ell\right)$$
  三项核心改造：(1) 组共享 $(s_\ell, z_\ell)$ 用 Hessian 对角加权多精度 MSE 网格搜索联合拟合（Alg. 1）；(2) 逐列量化时不再最近邻取整，而是对全部 $2^c=256$ 个候选码暴力向量化求加权误差最小的主码 $q^\star$（Alg. 2，每列 4096 行 FP32 仅占 4 MB 临时显存）；(3) 用归一化 $\lambda_r$ 加权平均各档位宽误差，执行单次 OBS 反向误差补偿至未量化列。

### (3) 数值格式、编码、尺度与比特开销
- **核心格式**：8-bit 无符号非对称主码 + 组大小 `128` 共享浮点尺度 $s_\ell$ 与零点 $z_\ell$（推理时各档位宽只需调整折合后的零点 $z_\ell - \delta_r$）。
- **分组位平面缓冲布局（Sec. 4, p. 6）**：为在不增加任何存储开销下支持 `{2, 3, 4, 6, 8}` 五档位宽的高速批量转换，将 8-bit 码拆成 **5 个位平面缓冲区**：MSB 起分别存 **`{bits 1–2}`、`{bit 3}`、`{bit 4}`、`{bits 5–6}`、`{bits 7–8}`**，离线预排布为 Tensor Core 寄存器布局。服务 $r$-bit 时严格只读 $r$ bit/权重，支持两种模式：仅加载前 $r$ bit 省显存，或常驻 8-bit 动态切换位宽。
- **检查点体积对比（Table 1, p. 4，Llama-3.1-8B）**：MatGPTQ **8 GB**（与 MatQuant 同为最小）< AP `10 GB` < AB `13 GB`。

### (4) 核心算法、在线/离线开销与复杂度
- **离线量化耗时（Table 1, p. 4 & Table 3, p. 14，RTX A6000）**：
  - 单层（Llama-3.1-8B）：MatGPTQ 完整一遍 `39.96 s`，反比分别跑 3/4/8-bit 三遍独立 GPTQ 总和 `42.21 s` **快 1.06×**（尽管单列 `quant_MatGPTQ` 因 256 选 1 暴力搜索从 `0.06 ms` 升至 `0.54–1.34 ms`）；
  - 全模型（Llama-3.1-8B，A6000）：**`~35 分钟`**（与 AP `~35 min` 持平，远快于 MatQuant `~7 h` 和 AnyBCQ `~18 h`）。
- **在线开销**：权重片在寄存器内批量解包为 4-bit 再用 Kim et al. (2022) 快速转换内联函数转成 FP16/BF16，直接送入 Tensor Core `mma.sync`，无全局显存中间落盘。

### (5) 硬件/内核/系统实现与真实吞吐延迟
- **实现（Sec. 4 & 5.3–5.4）**：开源 CUDA 内核（`github.com/IST-DASLab/MatGPTQ`），仅用 `mma.sync.m16n8k16`、`cp.async`、`ldmatrix`（跨 Ampere/Ada/Hopper 通用），无缝接入 **HuggingFace Transformers (`torch.compile`)** 与 **vLLM**。
- **双核调度策略**：$b \le 4$ 用直读流式核（激活走 L2，跳过共享内存搬运与同步）；$b > 4$ 用批处理核（每片解包权重跨 $T \in \{8,16,32,64\}$ token 复用，双缓冲 `cp.async`，通过 CUDA occupancy API 自适应 tile 与 split-K）。采用转置形式 $Y = (W_D^T X^T)^T$ 填满 `m16n8k16` 的 16 行权重操作数。
- **实测性能（RTX A6000 Ampere, CUDA 12.4，Figs. 1–3 & 5–8）**：
  - **孤立内核加速（Fig. 1）**：内存受限区相对 FP16 cuBLAS 提速 **2×–6.5×**（2-bit bs=1 最高）；全位宽全形状在 bs=1 全面击败 AnyBCQ；4-bit/8-bit 在 `bs ≤ 16` 内紧贴高度优化的 **vLLM-Marlin**，仅在 `bs ≥ 16–32` 进入算力受限区后略慢于 Marlin。
  - **Transformers 端到端（Llama3.1-8B-I, 32/128, BF16 = 42.0 tok/s，Figs. 2 & 6）**：2-bit **`163 tok/s (3.88×)`**、3-bit **`137 (3.27×)`**、4-bit **`119 (2.84×)`**、6-bit **`91 (2.17×)`**、8-bit **`75 (1.79×)`**（全线碾压 AnyBCQ 的 130/108/96/73/61 tok/s）；长序列 256/1024（BF16 37.7 tok/s）亦保持 113/100/90/73/62 tok/s（Fig. 8）。
  - **vLLM 端到端（32/128，Figs. 3 & 7）**：内存受限区提速 **1.7×–3.5×**，小 batch 下 4-bit 紧咬 Marlin 4-bit。

### (6) 实验规模、模型、基准与精确量化结果
- **模型与基准**：Llama-3.1-8B-Instruct 与 Qwen3-8B；3 个独立校准种子取均值并做 **95% Welch 置信区间**检验（Appendix C）；评测 CSR（5 项常识均值）、GSM8K（非 CoT）、MMLU、IFEval（prompt/instance 严格均值）。优化 $R=\{3,4,8\}$、默认 $\lambda=(1,2,4)$，并测未优化插值 6-bit。
- **精确核心表（Table 2, p. 7）**：
  - **Llama-3.1-8B-Instruct（16-bit Avg `76.96`）**：
    - 8-bit：MatGPTQ `76.37`（vs GPTQ `76.62`, AP `76.74`, AB `76.22`, MatQuant `76.26`）；
    - 6-bit（插值）：MatGPTQ `76.30`（与 GPTQ `76.28` 统计无差异）；
    - **4-bit**：MatGPTQ **`75.37`**（GSM8K `82.84`, MMLU `68.33`），**反超独立 GPTQ `75.09`**、AP `74.64`、AB `74.59`、MatQuant `73.46`、Sliced GPTQ `74.10`；
    - **3-bit**：MatGPTQ **`68.83`**（GSM8K `68.28`, MMLU `62.96`），与独立 GPTQ `69.02` 和 AB `68.83` 统计打平，大幅碾压 AP `64.07`、MatQuant `49.65`、Sliced GPTQ `51.16`！
  - **Qwen3-8B（16-bit Avg `79.43`）**：
    - 8-bit `79.51`、6-bit `79.29`、**4-bit `79.04`**（全场最高，优于 GPTQ `78.98`/AB `78.86`/AP `78.76`/MatQuant `78.50`）、**3-bit `74.35`**（vs GPTQ `74.99`, AP `74.42`, AB `73.14`, MatQuant `72.26`, Sliced GPTQ `56.27`）。
- **$\lambda$ 权衡消融（Appendix D, Tables 6–7）**：$\lambda=(1,1,1)$ 可把 Llama 3-bit 提到 `70.58`、Qwen3 3-bit 提到 `75.95`，但会小幅牺牲 8-bit，故默认取 `(1,2,4)` 求全局均衡。

### (7) 已知局限与盲区
1. **严格局限于 $W_r A_{16}$ 浮点推理**：虽存的是整数位平面，但计算时全量反量化回 FP16/BF16 送入浮点 Tensor Core 并做 **FP32 非结合律浮点累加**——不支持 `W4A4/W4A8`、不支持纯整数无浮点执行、不具备跨 batch/TP 零漂移确定性、不支持训练/优化器与超算高精度合成。
2. **依赖非对称零点与浮点尺度**：$\delta_r$ 依赖折合进零点 $z_\ell$，且尺度为浮点，无法做纯移位 `E8M0` 算术。
3. **2-bit 精度未评测**：尽管内核支持 2-bit，但表 2 未报告任何 2-bit 精度（作者在 Sec. 6 坦承 GPTQ 在超低比特下精度仍有挑战）。
4. **实验规模与硬件范围有限**：仅测两款 8B 模型、仅在 Ampere A6000 上测核（未适配 Hopper WGMMA/TMA 或 Blackwell）。

### (8) 与我方对应方案的硬核逐维对照
- **对方碾压/领先我方之处（必须高度正视！）**：
  1. **中点重中心化截断 + 真前缀位平面布局已完全落地**：`S'(q, r) + δ_r`（零前瞻位、零 clamp、折入零点）+ 5 段分组位平面（`{1-2, 3, 4, 5-6, 7-8}`）+ `mma.sync` Tensor Core 核 + **vLLM 完整集成**，在 $W_r A_{16}$ 端到端服务工程成熟度、3-bit 精度（Llama-3.1-8B-I 3-bit `68.83`）与统计严谨度（3 种子 95% Welch CI）上全面领先我方当前单机推理栈；
  2. **多精度联合 OBS 补偿（Alg. 1–2）**使 4-bit 甚至反超独立 GPTQ，而我方目前离线编码（`encode_radix16_s_e8m0`）仍为纯数据无关 RTN，在未校准 4-bit 下明显不如 MatGPTQ（Llama-3.1-8B 精度掉点更大）。
- **本质重叠**：
  - **单共享尺度 + 列式位平面缓冲 + 无前瞻位真前缀读取 + 截断中点补偿（`+0.5s` / `δ_r`）** 属于直接本质重叠！
- **我方领先/真实窄增量**：
  1. **全平面平衡有符号 Radix-16（$w_s \in [-8,7]$，`pure_int_llm.py` 实现）+ 纯 2 的幂 `E8M0`（零点 $z \equiv 0$）**：相比 MatGPTQ 的无符号非对称编码，我方不需要零点、不需要浮点尺度反量化，且任意跨平面外积 $W^{(p)} \cdot X^{(q)}$ 全部是同构的 `signed INT4 × signed INT4` 原生整数点积；
  2. **计算域的根本分野**：MatGPTQ 是「位平面存储 → **反量化回 FP16 浮点计算**」，我方是「位平面存储 → **全链路纯整数 `W4A4/W4A8` + `Q32 int64` 精确结合律零漂移计算**」，且贯通了 64 卡训练、无浮点 NPU RTL 与多平面任意高精度组合。

### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与对方向 A 的启示
- **判定修正（关键修订！）**：
  - Claim `0.2` 维持 **`P`**，但**必须删除原备注中的「`+0.5s` 中点补偿」作为我方增量**！因为 `MatGPTQ [2602.03537]`（Sec. 3.1 Eq. 3 & Appendix A.1 Fig. 4）已完整推导并实证了真前缀截断 + 中点重中心化 $\delta_r=(2^{c-r}-1)/2$（RMS=0.29）。
  - 建议将 `0.2` 的精确窄增量修订为：**「仅剩：(a) 全平面平衡有符号 Radix-16（$w_s \in [-8,7]$，自底向上进位提取）消除零点且保持全平面同构有符号 INT4×INT4 硬件乘法器；(b) 与 `E8M0` 纯移位尺度结合实现纯整数双线性组合与 `int64` 确定性累加（需先修复文档 `01` 与代码 `pure_int_llm.py` 的编码口径分裂）。」**
- **对方向 A 的启示**：
  1. 立即统一我方所有文档与代码为**全平面平衡有符号 Radix-16**（或明确区分两套变体并给出各自严格定理），避免被审稿人抓出文档/代码矛盾；
  2. 将 MatGPTQ 的 **多平面联合 OBS/Hessian 误差补偿（Alg. 2 变体）** 移植到我方 `E8M0 + 平衡 Radix-16` 网格上（对 $S=2$ 只需搜索 256 个平衡码，零点固定为 0！），可在保持 100% 纯整数推理的同时直接把 `S=1`（4-bit）精度拉到与 MatGPTQ 同梯队。

---

## 六、论文精读 6：`2608.06812` — DGEMM with Ozaki Scheme I/II on FP4 Tensor Cores (Nagoya Univ., Aug 2026)

- **文献信息**：Shun-ichiro Hayashi, Daichi Mukunoki, Tetsuya Hoshino, Takahiro Katagiri（Nagoya University），arXiv:2608.06812v1（2026-08-07），共 9 页（精读 1–9 页）。

### (1) 核心问题与适用前提
- **核心问题**：随着 NVIDIA Blackwell Ultra (B300, 2025) 砍掉 >90% 原生 FP64 单元并大幅削减 INT8 单元，下一代 Rubin 亦延续低精浮点优先路线，而 FP4 (E2M1) Tensor Core 吞吐高达 FP8 的 2 倍。此前 FP8 Ozaki-II 论文 [7] 因 FP4 尾数仅 1 bit、无法无误差存回中间和而排除了 FP4。能否在 **FP4 (E2M1) Tensor Core** 上实现无误差整数 GEMM、逐比特精确 INT8 模拟以及 **Ozaki Scheme I/II 双精度 DGEMM 模拟**，并在真实 Blackwell 芯片上打赢 FP8 Ozaki-II（GEMMul8）？
- **适用前提**：面向计算密集型（$O(N^3)$ vs $O(N^2)$ 访存）科学计算大矩阵 DGEMM（$N=4096 \sim 16384$）；依赖具备 **FP4 输入 + FP32 精确整数范围累加器（$|x| \le 2^{24}$ 无舍入）** 的 Blackwell 级 Tensor Core。

### (2) 数学原理、精确公式/定理与证明深度
- **定位**：**极其扎实且严谨的数论/计算机算术构造论文**，包含 3 条完整带证明的引理（Lemmas 1–3）与精确性能解析模型（Eq. 4）。
- **核心洞察（Sec. III, Fig. 1）**：E2M1 全部 16 编码去重后有 15 个值 $\{0, \pm 0.5, \pm 1, \pm 1.5, \pm 2, \pm 3, \pm 4, \pm 6\}$，**乘以 2 得到整数集 $S = \{0, \pm 1, \pm 2, \pm 3, \pm 4, \pm 6, \pm 8, \pm 12\}$**（缺 $\pm 5, \pm 7, \pm 9, \pm 10, \pm 11$）。
- **Lemma 1（Base-13 全整数覆盖与无洞区间，p. 3）**：
  - 任意整数 $N$ 均可表为 $N = c + 13n$（$c \in S, n \in \mathbb{Z}$；仅模 13 余 $1$ 与 $12$ 有冗余表示 $1 \equiv -12$、$-1 \equiv 12$）。
  - 贪心分解（每 limb 取绝对值最小代表，将不在 $S$ 中的 $\pm 5$ 映为同余类 $\mp 8$）保证所有生成的 limb 满足 **$|c_i| \le 8$**！
  - **$p$ 个 Base-13 FP4 limb 的无洞连续覆盖区间**为：
    $$|N| \le X_p = \frac{13^p - 1}{3} \qquad (X_1 = 4,\; X_2 = 56,\; X_3 = 732,\; \dots)$$
    （归纳证明：$|N| \le X_p \Rightarrow$ 可取 $|c_0| \le 8$ 且 $|(N-c_0)/13| \le X_{p-1}$。）
  - **直接推论（INT8 Tensor Core 逐比特模拟，p. 3）**：$X_2 = 56 < 128$（2 片不够），$X_3 = 732 \ge 128$（3 片足够），故用 **$p=q=3$ limb（$3 \times 3 = 9$ 次 FP4 GEMM）** 即可逐比特精确模拟 `INT8 × INT8 → INT32`！
- **Ozaki Scheme I（OzI-FP4，Sec. IV, Eq. 1–2, Lemma 2）**：
  - 每 limb 信息量 $\log_2 13 \approx 3.70$ bit：INT8 需 3 limb，FP32（24-bit 尾数）需 7 limb，**FP64（53-bit 尾数）需 $p=q=15$ limb（225 次 FP4 GEMM）**。
  - **Lemma 2（FP32 累加器精确性）**：一般 $|c| \le 12 \Rightarrow 144K \le 2^{24}$ ($K \le 116,508$)；贪心 $|c| \le 8$ 且按反对角线 $i+j=g$（组大小 $n_g$）合并时需 $K \le 2^{18}/n_g$（$p=q=15$ 最深组 $n_g=15 \Rightarrow K \le 17,476$）。
- **Ozaki Scheme II（OzII-FP4，RNS + CRT，Sec. V, Eq. 3, Lemma 3）**：
  - **2-limb 模数可表示性定理（Sec. V-A, pp. 4–5）**：由 $X_2=56$，所有 $m \le 113$ 的模数均天然 2-limb 可表示；穷举搜索额外发现 **4 个超界例外模数 $\{115, 117, 143, 169\}$**（如 $m=115$ 中余类 $57 \equiv -58 = 13(-4)-6$ 仍可 2-limb 表示！）。
  - 选 $169=13^2$ 并贪心降序取两两互质模数，得**最小模数集 $L=19$**：
    $$\{169, 115, 113, 112, 111, 109, 107, 103, 101, 97, 89, 83, 79, 73, 71, 67, 61, 59, 53\}$$
    其乘积 $P = \prod m_i \approx 2^{123}$（穷举证明任意 18 个候选互质模数乘积 $\le 2^{117.80} < 2^{121}$，故 $L=19$ 数学最小！）。
  - 唯一重构条件：$2K \cdot 2^{106} < P \approx 2^{123} \Rightarrow K \le 76,549$。
  - **GEMM 次数**：每模数 $ab \equiv a_0 b_0 + 13(a_0 b_1 + a_1 b_0) + 13^2 a_1 b_1 \pmod m$ 需 4 次乘积，唯独 $169=13^2$ 消去 $a_1 b_1$，共 **$4L-1 = 75$ 次 FP4 GEMM**（对 7 个小模数可用 Karatsuba 压到 68 次，但融合核下因 shared memory 压力反而变慢，故实测执行无分支 `4L=76` 次）。
  - **Lemma 3（四重精确性界，p. 5）**：单项积 $144K \le 2^{24}$ ($K \le 116,508$)；交叉项合并累加 $288K \le 2^{24}$ (**$K \le 58,254$，总瓶颈**)；INT32 残差合成 $28,224K \le 2^{31}$ ($K \le 76,087$)；CRT 唯一重构 ($K \le 76,549$)。
  - **单遍精确 $O(L)$ 直接 CRT（Sec. V-B）**：放弃经典 $O(L^2)$ Garner 算法，预存 128-bit 整数权重 $w_i = M_i(M_i^{-1}\bmod m_i)$，在 160-bit 多字软件整数中无误差累加 $S=\sum r_i w_i$，用 FP64 估商 $\lfloor S/P \rfloor$ 并做精确 $\pm 1$ 修正（商 $\le 754$，FP64 误差仅 $10^{-12}$），最后单次舍入至 FP64。

### (3) 数值格式、编码、尺度与比特开销
- **运行时算术格式**：底层全部为原生硬件 **FP4 (E2M1)**，每 limb 存 $c_i / 2 \in \text{E2M1}$，输出乘 $2^2$ 还原整数内积；累加使用原生 **FP32 Tensor Core 累加器**。
- **缩放格式**：每行 $A$ 共享单一 2 的幂指数 $s_i$、每列 $B$ 共享单一 2 的幂指数 $t_j$（标准 Ozaki 行/列缩放，非块级 `E8M0`）。
- **编码效率**：每 4-bit FP4 limb 携带 $\log_2 13 \approx 3.70$ bit（相对 INT4 的 4.00 bit/片损失 `7.5%` 信息密度，且为非 2 的幂进制，无法用位移分解，需 `÷13` 递归）。

### (4) 核心算法、在线/离线开销与复杂度
- **全在线端到端流程**：无离线权重预编码，每次 DGEMM 在线执行：行/列缩放 → 融合核执行 `÷13` 递归 + 取模 + E2M1 编码 + 寄存器内直接 TN 转置写出 → 单次 launch 融合全部 19 模数的 76 次 FP4 GEMM 并在 epilogue 完成残差合成 → 单核 160-bit 精确直接 CRT 归约（$O(N^2)$）。
- **预处理与归约占比**：OzI-FP4 归约占比随 $N$ 增大从 `14.1%`（4096）降至 `3.9%`（16384）；OzII-FP4 预处理约 `3.7×` 带宽下界，但在 $N=16384$ 下整体被 $O(N^3)$ GEMM 主导（Fig. 7）。

### (5) 硬件/内核/系统实现与真实吞吐延迟
- **实现平台**：NVIDIA **RTX PRO 6000 Blackwell**（`sm_120`，FP4 峰值 `2000 TFLOPS`，FP8 `1000 TFLOPS`，INT8 `1000 TOPS`，cuBLAS FP64 实测仅 `1.85 TFLOPS`，HBM 实测拷贝带宽 `1490 GB/s`），完全使用 **Triton 3.6.0 on PyTorch 2.11.0** 编写并开源（`github.com/FP4-is-All-you-Need/Oz-FP4`）。
- **关键核融合优化（Sec. VI-B–D, Figs. 4–5）**：
  - 融合 `÷13`+E2M1 编码+TN 直接写出（小 16 行 tile 防寄存器溢出）：单核比非融合快 **10.0×**，OzI-FP4 端到端提速 **2.9×**；
  - OzII-FP4 采用 128×128 tile，每线程块只加载一次 $a_0,a_1,b_0,b_1$，寄存器内保 3 个累加器（$a_0 b_0$, $a_0 b_1+a_1 b_0$, $a_1 b_1$），**epilogue fusion 单次 launch 完成全部 19 模数计算与合成**，叠加直接 CRT 后端到端提速 **3.1×**！
- **真机实测等效 DGEMM 吞吐（Table I, p. 7，含预处理 Total vs 纯计算 Comp.）**：

| 方法 | $4096^3$ Comp / Total | $8192^3$ Comp / Total | $16384^3$ Comp / Total |
| :--- | :---: | :---: | :---: |
| cuBLAS DGEMM | 1.85 / 1.85 | 1.85 / 1.85 | 1.85 / 1.85 |
| **OzI-FP4**（225 GEMMs） | 5.60 / 4.96 | 5.41 / 5.09 | 5.58 / 5.41 |
| **OzII-FP4**（76 融合 GEMMs） | **16.28 / 10.81** | **17.11 / 13.52** | **17.31 / 15.26** |
| GEMMul8-FP8（39 GEMMs） | 13.68 / 11.64 | 15.41 / 13.88 | 15.68 / 14.65 |
| GEMMul8-INT8 | 32.41 / 25.45 | 39.78 / 33.49 | 40.94 / 36.39 |

- **精确性能模型验证（Sec. VII-C, Eq. 4）**：`OzII-FP4` 对 `GEMMul8-FP8` 的理论算力比 = $(39 \times 2)/75 = \mathbf{1.04\times}$（盈亏平衡点为 FP4:FP8 峰值比 `1.9×`），叠加 epilogue fusion 带来的峰值利用率优势（`61–65%` vs `53–61%`，即 `1.06–1.14×`），精确解释实测计算阶段 **`1.10–1.19×`** 领先；在 $16384^3$ 下端到端 **`15.26 TFLOPS`（`8.2×` 原生 cuBLAS DGEMM）反超 GEMMul8-FP8 (`14.65`)**！

### (6) 实验规模、模型、基准与精确量化结果
- **精度基准（Sec. VII-A, Fig. 6）**：$K=8192$，元素 $\pm(1+u)\cdot 2^e$，$e \in \{0,\dots,\varphi\}$ 扫动态范围跨度 $\varphi \in [0, 32]$，对比 220-bit 参考真值。
  - $\varphi=0$：相对误差 **`3.1 × 10^{-18}`**（有效精度 **58.2 bit**，单次终态舍入极限，超越 GEMMul8-FP8 与 cuBLAS DGEMM）；
  - $\varphi=32$：有效精度 `52.3 bit`（降 5.9 bit，比 FP8 的 3.5 bit 略陡，源于行/列共享指数对动态范围跨度的截断）；
  - `OzI-FP4` 与 `OzII-FP4` 输出**逐比特 100% 一致**，且全段精度高于原生 cuBLAS DGEMM。

### (7) 已知局限与盲区
1. **非 2 的幂 Base-13 进制 + RNS/CRT 彻底丧失渐进位平面能力**：
   - OzII-FP4 的 19 个残差模数**完全不可截断**（丢掉 1 个模数整个数即彻底失效，无法做渐进带宽/前缀降级/AI 混合精度推理）；
   - Base-13 limb 无法与 2 的幂块尺度 `E8M0` 直接做位移对齐，也不能 2 片覆盖 INT8（本身就验证了 3 片/9 次 GEMM 的硬下界）。
2. **超大动态范围跨度（$\varphi \gg 32$ 或超病态矩阵）下的行/列单指数精度退化**：未采用块级自适应缩放，行内元素量级差超过 $2^{53}$ 时小元素被整行指数吞没。
3. **仅限 DGEMM / 固定精度矩阵乘模拟**：不涉及神经网络量化、KV-Cache、纯整数非线性或无浮点芯片设计；在 INT8 未被砍的芯片（如 RTX PRO 6000 本身），GEMMul8-INT8 仍以 `36.39 TFLOPS` 碾压 `OzII-FP4`（`15.26`）达 **`2.38×`**！

### (8) 与我方对应方案的硬核逐维对照
- **对方碾压/领先我方之处（必须极度清醒！）**：
  1. **算法范式与端到端真机吞吐彻底碾压我方当前 FP64 实现**：我方 `01_columnar_int4_bitplanes.md` 的 FP64 仍用 $O(S^2)$ 位置切片（Staged 1.21–1.75 TFLOPS，含主机编码 **E2E 仅 `0.018–0.025 TFLOPS`**）；对方用 **Base-13 + RNS/CRT (Ozaki II) + 全融合 Triton 核**，在 Blackwell 上跑出 **`15.26 TFLOPS` E2E 真 FP64**（比我方 E2E 快 **~600×**，且实测击败 FP8 GEMMul8！）；
  2. **直接击穿我方第 21 篇的过时论断**：我方 Article 21 表 2A 断言 FP4 做 FP64 最高只能用 2 的幂 Base-8（19 片 / 361 次 MAC），宣称 INT4 领先 1.58×；本文证明非 2 的幂 Base-13 在 Ozaki-I 即可压到 **15 片 / 225 次 GEMM**（按 7nm 静态 MAC 算 $225 \times 23.26 = 5233.5 < 196 \times 27.05 = 5301.8$ fJ，纯 MAC 甚至略优于位置切片 INT4！），而在 Ozaki-II 更压到 **75 次 GEMM**！
- **本质重叠 / 互印**：
  - **`Prop 4-FP4`（Claim `0.4`）的 2 片 INT8 不可覆盖下界完全互印**：本文 Lemma 1（$X_2=56 < 128$）与 Sec. III 独立证实 FP4 无法用 2 片覆盖 INT8，逐比特模拟 INT8 Tensor Core **至少需要 3 片（9 次 FP4 GEMM）**。
- **我方领先/真实窄增量**：
  1. **渐进位平面 + 2 的幂位移可组合性**：INT4（Radix-16）是唯一同时满足「**2 片（4 次 MAC）无洞精确覆盖 INT8**」、「**任意前缀 $k$ 片可独立截断降级**」、「**纯 2 的幂位移对齐 `E8M0` 无需 `÷13` 除法**」的 4-bit 算术底座；
  2. **若同在 Ozaki-II (RNS+CRT) 赛道公平对决，原生 INT4 仍具模数红利**：2 片 INT4 无洞覆盖 $[-128,127]$（$m \le 255$ 加上 $256=16^2$），单模数信息量 $\sim 8$ bit（同 INT8），仅需 $L \approx 16$ 模数（$4L-1 \approx 63$ 次 INT4 GEMM，甚至 Karatsuba 压至 $\sim 48$ 次），比 FP4 的 75 次少 19%–36%——但目前我方**尚未实现 INT4 Ozaki-II 核**，仅停留在理论潜能！

### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与对方向 A 的启示
- **判定修正**：
  - Claim `0.4`（`Prop 4-FP4`）维持 **`P`（数学平凡，且与 `2608.06812` Lemma 1 互印）**，但**必须补充严格适用边界**：「仅证明 FP4(E2M1) 无法 **2 片** 位置覆盖 INT8（需 3 片/9 次 GEMM）；**不成立**作为『FP4 无法高效做 FP64』的推论，因 `2608.06812` 已通过 Base-13（OzI 15 片）与 RNS+CRT（OzII 75 GEMMs）在 Blackwell 上实现 15.26 TFLOPS E2E FP64。必须修订我方 `docs/articles/21_why_int4_beats_fp4_int3_int6_and_fft.md` 表 2A 中的 Base-8/361-MAC 过时对比！」
  - 连带警示 `C.4`（无 FP64 芯片合成 FP64）：我方当前 `0.025 TFLOPS` E2E 与 `2608.06812` 的 `15.26 TFLOPS` E2E 存在数量级代差，必须上线全 GPU 融合切片核与 INT4 Ozaki-II 才能具备 SC/PPoPP 级竞争力。
- **对方向 A 的启示**：
  1. 在下一代原生整数芯片理论发文（及修订版 Article 21）中，**严格将 `Prop 4-FP4` 锚定在「4b/8b 混合 AI 负载 + 渐进可截断位平面 + 纯位移免除法硬件」**，千万不要在 HPC FP64 赛道硬碰 Base-13 Ozaki-II 的非 2 的幂模数方案——或者直接为我方原生 INT4 补齐 **INT4 Ozaki-II（$m \le 256$, $L=16$ 模数）融合核**，正面证明同架构下 INT4 Ozaki-II 比 FP4 Ozaki-II 再省 ~20%–36% GEMM 且免 `÷13` 硬件！
  2. 借鉴 `2608.06812` 的 **Triton 融合切片编码 + Epilogue Fusion 单 launch 多平面合成**，立刻把我方 `0.025 TFLOPS` 的 Python 主机编码 E2E 瓶颈彻底拔除。

---

## 七、全单元横向对比总表（我方方案 + 6 篇先驱论文 × 核心维度）

| 维度 | **我方 AllINT4**（`01_article` / `pure_int_llm.py` / `Art.21`） | **`2310.10537` OCP MX** (2023) | **`2402.10517` Any-Precision** (ICML'24) | **`2502.06786` MatQuant** (ICML'25) | **`2608.04048` RRQ** (Aug'26) | **`2602.03537` MatGPTQ v2** (Sep'26) | **`2608.06812` Base-13 FP4 Ozaki** (Aug'26) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **核心范式** | 列式平衡 Radix-16 位平面 + 共享 `E8M0` + 全链路纯整数 `Q32 int64` | 行业微缩放块标准（固定位宽，非嵌套） | 非均匀聚类 1-bit 位平面 + 增量升阶 IU | 整数 MSB 嵌套套娃联合梯度训练 | 多级加性递归残差量化（独立尺度） | 单遍多精度 GPTQ + 真前缀重中心化位平面 | Base-13 FP4 limb + Ozaki I / RNS-CRT Ozaki II |
| **元素编码** | *代码*：全平面平衡 $w_s \in [-8,7]$；*文档 01*：P0 有符号+精修无符号（待统一） | FP8/FP6/FP4(E2M1)/INT8（无 MXINT4） | $k$-bit 聚类索引 + 每通道 $2^k$ 项 FP16 LUT | 无符号整数 $q^c \in [0,2^c-1]$ | 对称 2-bit 整数（`2+2+2+2`） | 无符号 8-bit 主码分 5 段位平面 `{1-2,3,4,5-6,7-8}` | E2M1 存 $c_i/2$，$c_i \in S$（$|S|=15$，贪心 $|c_i|\le 8$） |
| **尺度与零点** | 块 $G=128$ 共享 `E8M0`（`0.0625 b/w`），无零点 | 块 $k=32$ 共享 `E8M0`（`0.25 b/w`），无零点 | 无统一尺度；每档位宽独立 FP16 质心表 | 非对称浮点 $\alpha$ + 零点 $z$ | **每级独立** FP16 尺度（$G=128$, 4 级 `0.50 b/w`），对称无 $z$ | 组 $G=128$ 单共享 FP 尺度 $s$ + 零点 $z$（吸收 $\delta_r$） | 行/列共享 2 的幂指数 $s_i, t_j$ |
| **真 $r$-bit 前缀读取** | ✅（4-bit 粒度：$S=1/2/3\dots$；平衡版无前瞻位/无偏置） | ❌（非嵌套） | ✅（1-bit 粒度 3–8b，另读 $2^k$ LUT） | ❌（需读第 $r+1$ 位舍入 + clamp） | ✅（2-bit 粒度 2/4/6/8b，另读每级尺度） | ✅（2/3/4/6/8b 精确 $r$-bit，零前瞻位） | ❌（OzI 需全部 15 片；OzII RNS 不可截断） |
| **离线构建开销** | 零校准纯 RTN（秒级）；旋转 `H128` 确定性 | 零校准 Direct-cast / GPFQ / 从头训练 | 聚类+IU `<1 min` CPU（含敏感度 `~35 min` A6000） | 重度梯度：OmniQuant `~7h` A6000 / QAT 100–300M tok | 免校准全 RTN `1,293 s` (A100, Qwen3-8B, `3.3×` 快于 MatGPTQ) | 单遍校准 PTQ `~35 min` (A6000, Llama3.1-8B) | 全在线融合核，无离线预编码 |
| **量化范围与计算域** | **全链路纯整数**（W/A/KV/Norm/Softmax/RoPE/采样/部分训练），`PTX FP=0` | 仅 GEMM 用 MX；向量/主权重/优化器为 BF16/FP32 | Weight-only $W_k A_{16}$，反量化至 FP16 SIMT MAC | Weight-only（主实验 FFN-only），假量化模拟 | Weight-only，AutoRound 假量化 QDQ 模拟 | Weight-only $W_r A_{16}$，寄存器解包至 FP16 Tensor Core + FP32 累加 | FP4 Tensor Core + FP32 精确整数范围累加 + 160-bit 软整数 CRT |
| **硬件/内核实测** | Triton 纯整核 + H20 W4A16 1.40–1.96× + 70B 0 漂移；HPC E2E 仅 0.018–0.025 TFLOPS | 本文仅 CUDA 精度仿真（但标准已进 Blackwell 硬件） | CUDA SIMT（WLO/IBT/TLM）+ TRT-LLM：4090 3b `262 tok/s (3.85×)`；$M>16$ 退化 | **无核、无代码、无速度测试** | **无核、无代码、无速度测试** | CUDA `mma.sync` 双核 + **vLLM**：A6000 2–8b 端到端 `1.79×–3.88×`，vLLM `1.7×–3.5×` | Triton 融合核（RTX PRO 6000 Blackwell）：**OzII-FP4 15.26 TFLOPS E2E（`8.2×` cuBLAS）** |
| **核心精度/误差表现** | 8 模型 W4A16 GSM8K `69.16→68.36`；`H128` 后 `W4A4` Qwen3 胜 INT6/FP4；`W3A3` 仍崩 | GPT3-175B MXINT8 无损；GPT-1.5B MXFP6 从头训 `2.75 vs 2.74` | Llama-2-7B 3–8b 追平 SqLLM；Llama3.1-8B 3b 掉至 `64.07` | Gemma-2 9B FFN `int2` `+3.1~6.3%`；全层 QAT 2–3b 退化严重 | 6 模型 6/8b 追平 16b；4b 视离群度而定（平坦模型输直接 RTN） | Llama3.1-8B/Qwen3-8B 4b 反超独立 GPTQ，3b 追平 GPTQ（`68.83`/`74.35`） | $K=8192$ $\varphi=0$ 误差 `3.1e-18` (58.2 bit)，全段优于 cuBLAS DGEMM |
| **支持无损/超算精度** | ✅ BF16 3-plane+逃逸 `BIT_DIFF=0`；支持 FP64/FP128（E2E 待核融合） | ❌（最高 8-bit） | ❌（LUT 随 $2^k$ 爆炸，最高 8-bit） | ❌（最高 `int8`） | ❌（设计止于 8-bit） | ❌（设计止于 8-bit） | ✅ FP64 真 DGEMM；支持逐比特模拟 INT8（需 9 GEMMs） |
| **与我方主张关系** | 基准对照对象（`0.2`, `0.4`, `5.9`） | **直接先占 `0.2` 的 `E8M0` 块尺度** | **直接先占 `0.2`/`5.9` 位平面多精度推理** | **直接先占 `0.2` 整数前缀嵌套范式** | **补充对比**：多尺度残差 vs 旋转+单尺度位平面 | **直接先占 `0.2` 截断中点补偿 `δ_r` 与真前缀位平面核** | **互印 `0.4` 2 片 INT8 界；推翻 Art.21 的 Base-8 FP64 上界** |

---

## 八、`CLAIMS_VS_PRIOR_ART.md` 判定修正清单与方向 A 可执行启示

### 1. 判定修正汇总（建议直接合入 `CLAIMS_VS_PRIOR_ART.md`）

| 主张编号 | 原判定与备注 | **精读后修正判定与精确边界** |
| :--- | :--- | :--- |
| **`0.2`** | `P`（增量：平衡有符号 P0 单独即为四舍五入 4-bit，+0.5s 中点补偿） | **维持 `P`，但必须收紧并纠偏增量表述**：① `E8M0` 已被 OCP MX `[2310.10537]` 先占；② 位平面前缀加载已被 Any-Precision `[2402.10517]` 与 MatGPTQ `[2602.03537]` 先占；③ **`+0.5s` 中点补偿已被 MatGPTQ `[2602.03537]` Eq.(3) 的 $\delta_r=(2^{c-r}-1)/2$ 直接覆盖，必须从我方增量中删除**；④ 我方实际仅剩的窄技术组合是：**全平面平衡有符号 Radix-16（$w_s \in [-8,7]$，自底向上进位提取，`pure_int_llm.py`）+ `E8M0` 零点自由位移尺度**，使其同时满足真前缀读取、零点消除与全平面同构 `signed INT4×INT4 → int64` 双线性组合（且需立即修复 `01_columnar_int4_bitplanes.md` 与 `pure_int_llm.py` 的口径矛盾）。 |
| **`0.4`** | `P`（数学平凡；Base-13 FP4 Ozaki `[2608.06812]` 互印） | **维持 `P`，但必须补加硬性反例边界并修订 Article 21**：`[2608.06812]` Lemma 1 确证 FP4 无法 2 片覆盖 INT8（需 3 片 / 9 GEMMs），但同时证明 FP4 通过 **Base-13（Ozaki-I 15 片）与 RNS+CRT（Ozaki-II 75 GEMMs）** 在 Blackwell 上实现 **15.26 TFLOPS E2E 真 FP64**，直接推翻我方 Article 21 表 2A「FP4 做 FP64 最高只能 Base-8 / 361 MACs」的错误外推。`Prop 4-FP4` 的有效边界必须严格限定为：**「2 的幂移位可组合 + 2 片无洞 INT8 + 可前缀截断渐进位平面」**。 |
| **`5.9`** | `P`（无损重编码不是压缩；FP16→22.23 bit 膨胀 1.39×） | **维持 `P`，补充精确格式区分**：Any-Precision `[2402.10517]` / MatGPTQ `[2602.03537]` 均只覆盖单模型有损多精度（最高 8-bit），不覆盖 `BIT_DIFF=0` 无损归档；我方需在总表中严格区分 **FP16 无损（22.23 bit，膨胀 1.39×）** 与 **BF16 无损（3-plane + `<0.1%` 逃逸表 ~12.0–12.4 bit，叠加熵编码 Qwen3-8B 达 11.28 bit = 1.42×）**，均属于围绕香农熵墙的工程重编码，非基础信息论突破。 |
| **`C.4`**（连带） | `P`（增量：Tile 动态切片 + 无 FP64 芯片实测） | **维持 `P` 并标红性能警报**：对比 `[2608.06812]` 的 15.26 TFLOPS E2E，我方 `0.018–0.025 TFLOPS` E2E 差距达 3 个数量级，当前不可拿 E2E 吞吐硬拼 HPC 顶会。 |

### 2. 对方向 A（下一代原生整数芯片与理论发文）的 4 条硬核可执行启示

1. **立刻完成代码与理论口径自洽闭环**：将 `01_columnar_int4_bitplanes.md` 与论文正文全部对齐到 `pure_int_llm.py` 的 **全平面平衡有符号 Radix-16（$w_s \in [-8,7]$，无洞双射 $[-8(16^S-1)/15,\; 7(16^S-1)/15]$）**，明确写出它相比 MatGPTQ 无符号截断的三个硬件级差异：零点 $z \equiv 0$、全平面同构 `signed×signed` INT4 MAC、纯 `E8M0` 位移对齐支持 `W4A4/W4A8` 与 `int64` 结合律累加。
2. **用「旋转 vs 多尺度」解耦实验打通对 RRQ 与 OCP MX 的理论高地**：在理论论文中显式设置 $2 \times 2$ 消融（未旋转 vs `H128` 旋转 × 多级独立浮点尺度 RRQ vs 单共享 `E8M0` 平衡 Radix-16），验证 `H128` 将组内 PMR 压低至 RRQ 阈值 $K < 9r$ 以下后，固定基单 `E8M0` 位平面以 1/8 元数据与纯整数移位完胜多尺度残差；芯片综合对比全面换用 **`OCP MX (MXFP4/MXFP6/MXINT8) + FP32 累加`** 作为唯一公平强基线。
3. **吸收 MatGPTQ 与 MatQuant 的算法长板补齐 4-bit 精度短板**：我方当前纯 RTN 编码在 Llama-3.1-8B 未校准 `S=1` 下掉点偏大（Article 21 诚实暴露）；应直接把 **MatGPTQ 的多平面联合 OBS 误差补偿（限定 $z=0$、256 个平衡 Radix-16 主码、$S \in \{1,2\}$）** 以及 **MatQuant 的 $S=2 \to S=1$ 共蒸馏** 接入我方离线编码与纯整数训练管线，在不改变任何硬件格式的前提下消除 `S=1` 精度缺口。
4. **重写 Article 21 的 FP4 FP64 对比，并上马全融合 INT4 Ozaki-II 核**：在 Article 21 撤回 Base-8/361-MAC 过时论据，正面引用 `2608.06812`；工程上借鉴其 **Triton 融合切片编码 + Epilogue Fusion**，同时实现 **INT4 Ozaki-II（2-limb 覆盖 $m \le 256$, $L=16$ 模数，免 `÷13` 硬件）**，在真正同台竞技的 E2E 口径下检验原生 INT4 相对 FP4 的真实硬件优势。
