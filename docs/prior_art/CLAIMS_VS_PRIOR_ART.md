# 主张 × 先驱文献对照总表（Claims vs Prior Art — 145 篇全文精读终版）

生成于 2026-12-25（已完成全部 44 条非 `F` 主张所引 **145 篇近邻论文的 100% 逐页全文精读**，累计阅读超 **3,150 页**，共 27 份单元精读报告，零漏读、`N? = 0`）。所有 arXiv 编号均经 `literature-search-arxiv` 取自 arXiv 官方 API 并归档于同目录 [ARXIV_LEDGER.md](ARXIV_LEDGER.md) / `arxiv_ledger.json`（647 篇去重论文，101 组查询）；非 arXiv 的顶会/期刊文献（如 Aster `doi:10.1145/3609118`）经 `literature-search-openalex` 核验 DOI 并下载开放获取全文。本表只做**事实对照**，不做褒贬。

## 判定口径

| 标记 | 含义 |
| :--- | :--- |
| **N** | 经 647 篇账本检索与 145 篇近邻逐页全文精读后**未找到直接先驱**，且有我方实测数据支撑；属窄而具体的新证据（含明确适用域与失效边界） |
| **P** | 核心思想已有直接先驱；我方增量是实现、组合、特定边界定理或场景特化 |
| **F** | 已被我方实验、源码自审或全文精读先驱证伪 / 必须撤回 |
| **U** | 只有仿真、合成数据、纸面推导或极短训练/小模型，尚缺真实规模与 SOTA 同台对比 |
| **V** | 对比基线不公平或缺失现代最强基线（如 QServe、MFSA-MXFP4、Ozaki-II/GEMMul8、完整 NVFP4/Quartet），结论需重跑 |

---

## 一、Layer 0：两条算术公理

| # | 我们的主张 | 证据（全文自审后真实口径） | 最接近先驱（全部已逐页精读） | 终版判定 |
| :--- | :--- | :--- | :--- | :--- |
| 0.1 | `Q32` 整数精确结合律累加；`Theorem 7-Exact` 前缀溢出充要条件 | 80 层 70B 跨 batch/TP/设备 0 漂移；自审披露 `q32_runtime.py` 仅覆线性层标量 `__dp4a`（`E5M3-Ceil` 尺度且 `sh<0` 组截断），`q32_deterministic.py` 仍调 `math.exp/sqrt` | Kulisch/Neal [1505.05571]；锁序浮点 TBIK [2511.17826]、Detent [2611.10611]（仅单部署同构 `1.04–1.17×`）、SamePath [2612.11575]（跨厂商 `36–55%`）；认证回退 Certunda [2612.12468]（端到端 `2.9–4.2×`）、CertiSum [2611.21584]（MXFP4 跨厂商+全并行训练反超 BF16 `1.24×`，但仍有 `45.8–67.8%` FLOPs 绕开原生核与 `+11.8–60.5%` 开销）；纯整数跨硬件 BitExact [2612.14014]（`0.35–0.41×`，Lemma A13） | **P**（修正原注：浮点仅在单部署锁序下近原生，跨厂商/无序仍付 `1.12–6×` 税；我方窄增量限 `Theorem 7-Exact` 充要界与列式渐进存储组合） |
| 0.2 | 无洞平衡 Radix-16 位平面 + `E8M0` 共享指数 | 位精确双射单测；自审发现 `01_columnar_int4_bitplanes.md` 与 `pure_int_llm.py` 编码口径存在矛盾待统一 | OCP MX / MXINT8 [2310.10537]（先占 `E8M0`）；Any-Precision [2402.10517]；MatQuant [2502.06786]；RRQ [2608.04048]；MatGPTQ [2602.03537]（Sec. 3.1 Eq. 3 已覆盖 `+0.5s` 中点补偿） | **P**（删去已被 MatGPTQ 覆盖的“中点补偿”增量；剩余窄增量限全平面同构平衡有符号 Radix-16 `[-8,7]` + `E8M0` 无零点移位） |
| 0.3 | `H128` 哈达玛旋转压离群值 | 公开可复现归档 `exp005h`（8B 最坏层 p95 波峰税 `+1.94–1.99b → +0.29–0.32b`）；自审 `cuda_fused_fwht128_quant.cu` 仍用 FP32 SMEM 蝶形与 `E5M3-Ceil` | FlatQuant [2410.09426]、SignRot [2611.16502]（揭示确定性 Sylvester `H128` 巨型离群双峰分裂死区）、OptRot [2512.24124]、Block Rotation / BRQ [2511.04214]（已明确提出旋转维 $g$ 对齐 `E8M0` 块 $G$）、TORQ [2605.19561]（预印本审计存公式与表格矛盾） | **P**（BRQ 彻底覆盖块旋转对齐 `E8M0`；若未来改 $G=32$ 严禁跨块用 `H128`） |
| 0.4 | `Prop 4-FP4`：$15^2<256$，2 片 FP4 无法覆盖 INT8 | 数学证明；但 Article 21 表 2A “FP4 做 FP64 最高仅 Base-8/361 MACs”已被 [2608.06812] 推翻 | Base-13 / RNS+CRT FP4 Ozaki [2608.06812]（Lemma 1 确证 2 片无法覆 INT8，但 RNS+CRT 仅 75 GEMMs 在 Blackwell 跑出 `15.26 TFLOPS` E2E 真 FP64） | **P**（数学平凡；严格限定于 2 的幂位移可组合 + 2 片无洞 INT8 前缀截断） |

## 二、Layer 1：三项主方程

| # | 我们的主张 | 证据（全文自审后真实口径） | 最接近先驱（全部已逐页精读） | 终版判定 |
| :--- | :--- | :--- | :--- | :--- |
| 1.1 | Term 1：微观格式相变（INT4 vs FP4） | 1M 元素点积 SQNR（须更正原表述：我方 $G=128+\text{E8M0}$ 在 $S=1$ 下即便经 `H128` 旋转，平滑分布仍为 FP4 胜，仅旋转平顶离群与 $S=2$ 双片由 INT4 胜，且 `E8M0` 有 ~40% 权重 MSE 尺度税） | ZeroQuant-FP [2307.09782]；MXFP4/NVFP4/NVINT4 评测 [2509.23202]；UFP4 [2606.20381]（小块高精尺度旋转后 $S=1$ 均匀 INT4 胜 E2M1 已由后两篇覆盖） | **P**（窄增量限 $S=2$ 无洞 Radix-16 双片相变 `+4.8–12.3 dB`） |
| 1.2 | Term 2：Fisher 反向注水 $b_\ell^*=\bar b+\tfrac12\log_2(\lambda_\ell/\tilde\lambda)$ | 精确口径：4/6 模型留出集 $R^2_{\text{held}}=0.986\text{–}0.9975$，0.8B `0.849`，Qwen3-8B 原始 `0.681`/形状 `0.946` | 大量 Fisher/Hessian 混合精度先驱；RateQuant [2605.06675]；RDKV [2605.08317]（已把 0-bit 驱逐纳入反向注水并实现 TriZone 核）；KL Lens [2604.13440] | **P**（窄增量限与 Term 3 耦合的零参数端到端翻转预测及列式 $S\in\{1,2\}$ 零拷贝落地） |
| 1.3 | Term 3：翻转率 $F_{\mathrm{corr}}=\kappa_{\mathrm{corr}}(M)\,\overline{\mathrm{KL}}_{\mathrm{ABCD}}^{1/2}$，指数 `0.5105±0.025`，由 BF16 边际密度零参数预测 | 6 模型 × 674,016 次 MMLU，$R^2=0.937\text{–}0.995$（4 锐利模型，2 平缓模型 `0.732/0.824`）；Spearman $\rho=0.943$；含 3 组显式反例与 $b^*_{\text{acc}}\le b^*_{\text{flip}}$ | Dutta et al. [2407.09141]（NeurIPS 2024，**须明示其首创 `Flips` 定义与 MMLU KL–Flips 秩相关 `0.981`**）；[2607.08734]（含 3 处评测硬伤）；[2608.06564]（3 参数线性回归 $m'=cm+b+\varepsilon$ 拟合 50% 配对样本，未导 $\sqrt{\mathrm{KL}}$ 律）；[2607.01478]（小 CNN 输入空间切片 Jaccard） | **N**（**80 页全文精读确认全仓最强理论原创**；但严格适用域须收紧为“对称多选 + 弱扰动高锚定区 $c\gtrsim 0.90, b\approx 0$”，普通 4-bit RTN 已见 $c=0.78\text{–}0.83$，需衔接 $(c,b)$ 修正） |
| 1.4 | 长程 CoT 视界律 $F_{\mathrm{ans}}\approx q_0\Phi(hL)$，链长翻倍 +1 bit | 仅 GSM8K ~300-token；4K+ 未测 | [2606.00206]（Meta FAIR：量化致 CoT 内生膨胀高达 4.5×，误差集中在高熵分叉位，数学词 KL `<0.014`）；[2610.06404]（NeurIPS'26：步间输入雅可比谱范数 $\rho_t^{(T)}$ 决定收缩或发散，QAT 可降放大）；PM-KVQ [2505.18610]（ICLR'26：32K 早期高精度渐进降位宽） | **U / F**（**精读降级**：原静态均匀外生链长公式已被三篇从机理上击穿，须抛弃均匀假设、重构为“高熵分叉点 Term 3 + 雅可比传播”并在 4K–32K 重测） |

## 三、Paper 2 / 理论诊断

| # | 我们的主张 | 证据（全文自审后真实口径） | 最接近先驱（全部已逐页精读） | 终版判定 |
| :--- | :--- | :--- | :--- | :--- |
| 2.1 | 球面余弦 / CGF / 边际卷积恒等式 | 记账恒等式 | 标准数学；Kawai 2007 | **P** |
| 2.2 | 三阶路径 KL 泰勒展开含 $\mathbf B_{AM}$ | $S=2$ 时一阶 Fisher 已 2–4%，加 $\mathbf B_{AM}$ 使 Llama 变差；$S=1$ 发散 | PQI [2503.01901]；FOEM [2507.11017] | **F**（实用性弱） |
| 2.3 | 前缀 KV 承载单层 54.0%–54.3% 权重量化 Fisher 能量 | 2 个 8B 模型（仅算末位漏掉 35.6%–61.9%） | FishBack [2605.17231]（仅做末尾单 token）；[2609.37717]（Prop. 1 已建全前缀 $\mathbb{R}^{t\times d}$ 拉回 Fisher 与 token 曲率，但未测单层权重量化前缀 KV 能量占比） | **N**（窄诊断，须扩模型族与架构） |
| 2.4 | $S=1$ 下 Attn+MLP 超可加（最高 85.9×），冻任一阀门去掉 77–94% KL | 2 模型 × 8 题（样本量极小，“双向正反馈环”未证） | Softmax 离群 [2306.12929]（预训练期 no-op 激活离群）；CBQ [2312.07950]（低比特跨块与层内 Hessian 耦合重建） | **N**（窄测量，须扩样本并测 $A\to M\to A$ 因果环） |
| 2.5 | 剪枝/SVD 崩溃源于切向误差与 pre-norm 范数塌缩，而非径向缩水 | Qwen2.5-7B 单模型 | 未见直接先驱 | **N**（单模型窄诊断） |
| 2.6 | $S=1$ `Comp-16` 泄漏 40–49% | 非局部区测量 | [2609.37717] 只声称局部二阶有效 | 测量成立；**不构成对先驱的证伪** |

## 四、主枝 A：渐进带宽

| # | 我们的主张 / 对应顶会稿 | 证据（全文自审后真实口径） | 最接近先驱（全部已逐页精读） | 终版判定 |
| :--- | :--- | :--- | :--- | :--- |
| A.1 | 推理服务 W4A16/W4A8 提速 | H20 1.40–1.96× 仅对比 BF16；国产卡原始 JSON 显示 W4→W8 独立解包+W8A8 慢于纯 W8A8、M=1 融合 W4A16 慢于硬件 W4A8 | QServe [2405.04532]、LiquidGEMM [2509.01229]、Atom [2310.19102]、MARLIN（QServe/LiquidGEMM 已对 TensorRT-LLM 跑出真实 W4A8 领先） | **P / V**（**精读补标 `V`**；增量收窄为单份渐进位平面零副本 + 125B MoE 国产卡部署 + Q32 确定性） |
| A.2 | 30.5B MoE `<2 GiB` 冷外存 + 0-FP CUDA-Graph/Megakernel | H20 实测仅 B=1 对比同构 FP16，未对标 HOBBIT/FP8/MonoMoE，缺下游精度，子批次 `__int128` 舍入修复待重测，Megakernel 因每层 `grid.sync()` 反慢自身 CUDA-Graph 4.34 ms | HOBBIT [2411.01433]、EdgeMoE [2308.14352]、PowerInfer [2312.12456]、MPK [2512.22219]、MonoMoE [2609.04244] | **P / V**（**精读补标 `V`**；增量限单份嵌套 `P1` 增量升精 + `<2 GiB` 持久化核内冷外存 + `PTX/SASS FP=0`） |
| A.3 | 按路由权分精度的逐 token 反向因果对照：低权专家升精度只缩 2.6% 差距（$g^2$ 预测 15.7%） | 单模型 Qwen3-Coder-30B-A3B (Top-8 softmax) × 512 题 MMLU，置信区间 | 5 篇 MoE 先驱（含 HOBBIT）均未做等带宽反向因果对照或证伪 $g_k^2$ 可加模型 | **N**（窄而真实；须跨 Top-2/sigmoid 路由与多模型泛化并补机理推导） |
| A.4 | KV 位平面进位降级 + 认证行级注意力界 + MCKP 凸包（ICML 稿） | 213.91M 行 0 违规（eager FP64 慢 2.04–4.23×，decode 慢 2.26×）；因果 KV 2.5/3.5b 输给 KIVI-2b；3.53× 物理 GPU slab 实测 | Calver [2605.20868]（运行时认证 K+V 含 Key Softmax TV 界至 128K，但需 100% CPU 副本且慢 2.73–4.76×）；ReadKV [2610.11245]（离线证书，测速核 Passkey 腰斩）；RefineKV [2611.28171]（7.6× 加速但 App. C.4.1 自爆 99.5% 头界空洞）；Downshift [2612.18060]（vLLM Drop-Ordered 丢位平面+融合核反超 FA3 FP8 14–27%，零误差界）；PM-KVQ [2505.18610]（Thm D.1 纯整数等价四舍五入降位宽）；MiKV [2402.18096]、KVTuner [2502.04420]、RDKV [2605.08317]、RateQuant [2605.06675]、H2O [2306.14048]、WakeKV [2610.02713] | **P**（核心范式全覆盖；窄增量锁定为：固定 $A$ 下零 `log2` IEEE-754 外扩舍入有限精度认证 + 分离位平面无重写进位降级 + 非凸下凸包 MCKP LP 夹逼界） |
| A.5 | BP-Net / PET 位平面分层零重传传输（SIGCOMM、NSDI 稿） | 仿真 + 真机 INT8 All-to-All 1.68×；缺真实交换机/NIC 实测，训练仅 50 步单 seed；低丢包/低 RTT 下 IRN 占优，开环 PET 仅在 $p\ge 10\text{–}20\%$ 或 RTT $\ge 100\text{–}200\,\mu\text{s}$ 胜出 | PET (1996)/ULP (2000)、HotNets'24 Gradient Bit-Trimming、MLT、PriorityFEC、UEP 无率码 [1204.3391]（远程广播）、Video TokenCom [2603.02470]（无线语义视频） | **P / U**（窄增量：平衡 Radix-16 去零点偏置 + 批量 GPU Schechter Triton 核） |
| A.6 | BitPlane-ANN 认证零误杀（VLDB 稿） | 1.2M 实测（1B 仅解析估算、缺真实 NVMe 异步流水线；Llama-8B 4096D 确定性界退化至 44.3% 剪枝 / 0.41× FP32） | RaBitQ [2405.12497]、Extended RaBitQ [2409.09913]（§4.2 已覆盖旋转+位平面分离+MSB 下界+增量复用）、RaBitQ-SSD [2610.02652]（已实测至 10B 规模） | **P**（窄增量：无 FMA binary64 IEEE-754 确定性零误杀 + 分区级 $O(1)$ Slab 降级 + 能量加权自适应 `H128Ds`） |
| A.7 | BitPlane-3DGS 渐进压缩 + Slab LoD（SIGGRAPH 稿） | 4 程序化 512×512 场景 + 3 极短 360 步场景 + H20 2.10M 编解码实测；**零真实公开数据集、缺 LPIPS、缺融合压缩光栅化核**（FP32 解包峰值 1.89–3.75 GB） | LapisGS [2408.14823]、PCGS [2503.08511]（AAAI'26 已实现单调渐进掩码+嵌套三进位平面 Trit-Plane）、HAC [2403.14530]、HAC++ [2501.12255]、SCAR-GS [2601.04348]（线缆比 HAC++/PCGS 大 4–15×） | **P / U**（窄增量仅限免训练标准 59-ch SH 毫秒级无熵编解码 + 6 平面视锥 $O(1)$ GPU Slab 释放） |
| A.8 | BitPlane-VR 注视点 + 无线抗丢包（IEEE VR 稿） | 仿真（仓库无眼动检测，Prop. 1 未纳入 $\Delta\theta_{\mathrm{P95}}$ 眼动误差裕量） | A3FR [2507.04147]、EyeNexus [2509.11807]、FovealNet [2412.10456]（上游眼动前端）及 VRSplat / ProGS | **P / U** |

## 五、主枝 B：精确结合律

| # | 我们的主张 / 对应顶会稿 | 证据（全文自审后真实口径） | 最接近先驱（全部已逐页精读） | 终版判定 |
| :--- | :--- | :--- | :--- | :--- |
| B.1 | 位平面存储、VMM 逐平面驱逐、冷启 TTFT（OSDI 稿） | 4×H20 实测 | vAttention [2405.04437]、Poppins [2612.15109]（直接先驱：4 KiB 分平面冷启+VMM 预加载）；Tangram [2512.01357] & Foundry [2604.06664]（正交互补）；PagedWeight / Prism (OSDI'26) | **P**（相对 Poppins 的结构差异：前缀可执行突破 1.48× 熵墙 + 在役逐平面 VMM+Epoch-RCU 驱逐） |
| B.2 | 依赖精度类型系统 `BitPlane-Type`（PLDI 稿） | 200,974 码点 + 105K 试验 0 违规，30 节点 8B DAG 编译 `2.9–855 ms`；**零真实硬件代码生成/延迟验证**；**自审抓出真实 Bug：`precision_type_checker.py` 剪枝分支漏掉 `E5M3_DYADIC` 静默落入 `Fraction(0)`** | Numerical Fuzz [2405.04612]（PLDI'24，128×128 需 1,080s）、Bean [2501.14550]/[2501.14598]（50×50 需 1,000s；二者均无 Coq 机械化且检查器自身用无防护浮点）、Rosa/Anton(Daisy) [1410.0198]/[1707.02118]、Aster (`doi:10.1145/3609118`, TECS'23，已读全文：仅小 ReLU MLP，二进制 MILP $\le 0.15$s + HLS 代码生成)、QEBVerif [2212.02781]（CAV'23）、A2Q/A2Q+ [2308.13504]/[2401.10432]（Eq. 8–10 与我方 Thm 4.1 整数等价）、Reinking [2611.17526]（347 个实机核但不做自动精度/无误差界/浮点累加） | **P**（核心范式覆盖；但精读揭示我方在**LLM 级张量 DAG 毫秒综合 + 零 `log2` 双预言机 $\mathbb{Q}/\mathbb{Z}$ 证书 + Nibble 序/Q32 组置换不变量**上具备清晰差异化，补齐 Bug 修复 + Aster 式 MILP + 真核后端极有潜力） |
| B.3 | Zero-Float ZKML（S&P 稿） | 纠偏更新：现版已实装 ARM64 C++17 全 ZK BN254 Spartan+Hyrax（Setting A 至 $d=64,T=16$，Setting B 双向私有 + 98K LM），但 98.5% R1CS 浪费在逐比特移位分解、98K LM 掉 PPL `+17.2%–39.9%`，缺与 UltraGroth/EZKL/zkLLM 同台实测 | ezDPS [2212.05428]（Spartan+Hyrax+RLC）、zkSNARK 可验证评测 [2402.02675]、JSTprove [2510.21024]（二进平移商余）、Bionetta [2510.06784]（§4.2 BN254 跨多乘延迟右移 Precision Cut） | **P / V**（窄增量：因果序列零非线性 LUT 归纳 Shift-Collapse + 无 SRS Setting B） |
| B.4 | FHE 乘法深度 28→3 | 仅纸面深度计数，零真实 CKKS 密文执行与精度验证 | ATLAS [2607.23478]、SNLP-FHE [2607.04819]（层间正交）、THEMIS [2609.12378]（H100 366.4s 跑通全 32 层 Llama3-8B，实证线性层/打包占 59–75%、自举 21%、非线性 <8%，**阿姆达尔定律封顶单降非线性深度最多省 ~28%**） | **P / U**（物理天花板锁死，不建议继续投入） |

## 六、主枝 C：单一原语合成任意精度

| # | 我们的主张 / 对应顶会稿 | 证据（全文自审后真实口径） | 最接近先驱（全部已逐页精读） | 终版判定 |
| :--- | :--- | :--- | :--- | :--- |
| C.1 | 可组合 INT4 PE 能效–面积 Pareto（ASPLOS/MICRO 稿） | 102 模块 Yosys pre-layout 综合；独立 PE `+13.18%` 优势在 7nm 4-PE 连接边界塌至 `+0.012%`（45nm `-1.85%`）；H20 DP4A 软解包退化至 `0.66–0.76×` | Bit Fusion [1712.01507]（ISCA'18）、Dynamic Stripes [1706.00504]、FlexiBit [2411.18065]（15nm Post-PnR）、BitMoD [2411.11745]（HPCA'25）、MFSA [2610.19645]（28nm Post-Route @ 1GHz，共享 DPA+OBSR MXFP4 仅 `+1.8%` 面积达 `0.45 pJ/op`）、AnyBCQ [2510.10467]（ICLR'26，Table 7 证软件 bit-transpose 占 35–58% 延迟） | **P**（PE 原语全被覆盖；窄增量限 Thm 2 3-Tile KKT 塌缩与路由平衡 $h^*=4.63$ + 2.67T 组 2-adic Q32，急需 Post-P&R 与 MFSA-DPA 对决） |
| C.2 | 位平面槽式存储控制器（ISCA 稿） | Yosys 综合 | TRACE [2509.03377]（ASAP7 7nm @ 2GHz 7.14 mm² CXL.mem 位平面转置+LZ4/ZSTD）、Page Parcels [2612.21497]；MVDRAM [2503.23817]（正交 PUD） | **P**（窄增量：HBM3E 无 Codec 4 KiB 动态残差压紧 + 双射逆 XOR 跨切片交织 + 亚 3 μs 硬件 RCU） |
| C.3 | UCMC-Silicon 零 FPU/SFU 核（MICRO 稿） | 7nm/130nm Yosys pre-layout + 226K 周期门级仿真；**替代引擎面积反比删掉的 SFU 大 49.8%**，对 `BF16-UCMC` 有效面积效率仅 `+1.4%`，LM 仅 `0.92M/300步` 且短距落后 `+0.591 nats`，128 核仅解析外推 | 缺首号现代基线 **MFSA [2610.19645]（DPA+OBSR MXFP4）**；同 C.1 全部先驱 | **P / V / U**（**精读增标 `U`**；唯一硬核真赢点是 `ucmc_e8m0_opt_unit` 比 `fp32_adamw_opt_pipe4` 真省 **4.3×** 面积能耗 + 全栈零 FPU 训练闭环） |
| C.4 | 无 FP64 芯片上合成 FP64（SC27/PPoPP 稿） | **须撤回“无 FP64 芯片实测领先”表述**：P800 为 CPU 辅助 `218×` E2E 开销，H20 核仍用硬件 FP64 DD，E2E 仅 `0.018–0.025 TFLOPS`（落后 [2608.06812] `15.26 TFLOPS` 约 3 数量级），缺开源 GEMMul8/Ozaki-II 对标 | INT8 DGEMM [2306.11975]、Ozaki II [2504.08009]（开源 GEMMul8）、FP8 Ozaki [2508.00441]（GPU 设备端真零 FP64 指令近零开销）、FP4 Ozaki [2608.06812] | **P / V**（**精读补标 `V`**；增量收窄为强空间衰减算子 Tile 级定向舍入 DD 认证自适应调度） |

## 七、主枝 D：训练、优化器与智能规律

| # | 我们的主张 | 证据（全文自审后真实口径） | 最接近先驱（全部已逐页精读） | 终版判定 |
| :--- | :--- | :--- | :--- | :--- |
| D.1 | 纯整数训练 | 仅单层 8B 维度 0.98× / 40 步合成 / 4.10M tokens 201M 预训练（且仓库三处文档口径不一致待统一），缺 $\ge 10\text{B}$ tokens 长程真核闭环 | Jetfire [2403.12422]、NITI [2009.13108]、Shalby et al. [2610.16298]（100% 零浮点 INT8 全栈训练 ResNet/ViT）、Full-Stack FP4 [2607.04422]（3B/64B tokens，RTX 5090 实测 `2.50–2.83×`）、DUET [2612.18371]（235B 无主权重离散更新） | **P / U**（急需 **T1a** 真实多层语料预训练四臂对决） |
| D.2 | `OrthFisherE8M0SRAdamW`：0 浮点状态 + 2 步 NS | 仅 20–40 步合成实验（须撤除“收敛快 21.1%”宣称）；**自审抓出勘误**：实测为 `2.03125 vs 8.0 B/param (3.94×)` 而非文档写的 `4.06 vs 16.0`，且文章 22 仍写过时 `float32 .step()`；无真实 Kronecker Fisher 预条件 | Muon 系 [2606.00371]（实证 2 步三次 NS 显著欠正交化，GPT-2 +0.068 loss）/[2509.14562]、SOAP [2409.11321]、4-bit 优化器 [2309.01507]（`~1.04 B/param` 更紧凑）/[2412.10663]、Full-Stack FP4 [2607.04422]（Q-AdamW 5.06b + Q-Root NVFP4 5 步 NS，3B/64B 提速 `3.14–3.23×`）、SR 主权重更新 [2607.10611] | **P / U**（唯一真实窄增量：`orthfisher_e8m0_adamw.py` 实现了 [2610.16298] 留下的头号开放难题——持久化 `E8M0` + 全程纯 `int64` 核心步进 AdamW+NS） |
| D.3 | Signed-INT4 训练统一评测 + 零漂移 RLVR（NeurIPS 稿） | 拆分三子项：`D.3a` NVFP4 基线省略 RHT+2D 权重+敏感层且缺 Quartet、仅 409.6K SFT/4.10M 预训练；`D.3b` 同冻结权重 4 格式交叉评测解耦策略混淆 + 因果掩码 + NVFP4-E4M3 反向 3.676% 下溢实测；`D.3c` 整数结合律 GRPO 0/4,096 漂移但慢 `8.7–34.3×` 且存在确定性 RTN 粘滞盲区、不解异步陈旧性 | NVFP4 [2509.25149]（12B/10T tokens）、Quartet [2505.14669]（Blackwell QuTLASS 1.8×）、UFP4 [2606.20381]；RL 训推失配 [2610.41073]、SR 修 BF16 RL [2611.13545]、Sampler Replay [2611.41862] | **D.3a: P/U/V；D.3b: P（窄诊断增量）；D.3c: P/U**（**精读细分升级严谨度**） |
| D.4 | 智能密度反幂律 $\rho\propto N^{-0.893}$ | 16 模型（分母 $1/N$ 主导，已自证伪） | Densing Law [2412.04315] | **F** |
| D.5 | 冷事实香农上界 / 单位参数知识容量 | Lab J v2 仅为 8.04s 玩具实验（含固定事实量致伪衰减、UCMC 7.39 低于 dense 11.66、P4_3 失败）；文章 23 建议 PTQ INT4 单片存冷事实与 [2404.05405] Result 8 直接冲突 | Physics of LMs 3.3 [2404.05405]（Thm 3.2 + Lemma F.1，64×A100 确立 2 bit/param 紧界）、不可压缩知识探针 [2604.24827] | **P / U**（**精读补标 `U`**） |
| D.6 | 压缩即智能 | 我方无真实 LLM BPC 自测证据 | [2404.09937]（高 BPC 线性）、[2505.11441]（现代 Code LLM 修正为对数/非线性；均为摊销参数比特的离线 BPC） | **P** |
| D.7 | 单位参数智力上限 / “图灵完备即无上限” | — | 已撤回 | **F** |
| D.8 | 世界模型 / JEPA、惊奇门控 RL（第 19–20 篇） | 未见实测归档 | 账本 D-world 节 | **P / U** |

## 八、第五节开放问题与 UCMC

| # | 我们的主张 | 证据（全文自审后真实口径） | 最接近先驱（全部已逐页精读） | 终版判定 |
| :--- | :--- | :--- | :--- | :--- |
| 5.1 | Carry-E8 进位嵌套格 | `h20_p2_e8_mmlu.py` 仅为 Weight-only RTN 假量化仿真（未入主仓，有效 4.0625b，无融合核，未对标 NestQuant）；且整数解码输出 $2d_s\in[-30,+30]$ 实为 6–7 bit，与方向 A 均质 `INT4×INT4` 阵列物理冲突 | NestQuant [2502.09720]（$E_8/qE_8$ 含 `2E8, q=16` 纯整数 `__dp4a` CUDA 核 `NestQuantM`，70B W4A4KV4；**README §5.2 严重漏引**）、QuIP# [2402.04396]（1 KiB 对称 LUT）、LLVQ/Leech [2603.11021]、E8 KV [2610.15384]、E8-QAT [2610.27699]（35B-A3B 2.03b 追平 BF16，吞吐 1.97×） | **P**（**方向 A 建议果断止损**） |
| 5.2 | Q52/Q58 纯整数非线性击穿 FP64 | 对照 50 位 Decimal（以牺牲 FP64 11-bit 指数域换 $|x|<2048$ 内 58-bit 定点尾数；缺 ASIC RTL 综合） | 经典 Cody–Waite (1980)+Horner+NR；I-BERT [2101.01321]、MIVE [2606.17781]、IntAttention [2511.21513] | **P**（增量：零 QAT/零 LUT 高阶 0-ULP 闭环，牺牲商用 GPU 吞吐） |
| 5.3 | 单遍 `E8M0` 移位在线 Softmax（7B 全词表 FP16 逐比特一致） | H20 实测（**自审披露**：7B 逐比特一致仍混用 FP16 cuBLAS 线性层，且 Q48 下跨块右移存 `52 ULP` 块依赖、非 Kulisch 结合律） | **纠偏先驱归类**：真实最近先驱为 FlashAttention + **Softermax (DAC 2021, base-2 移位在线重缩放)** + Cody–Waite/I-BERT；原表 IntAttention [2511.21513]（两遍 LUT）、HCCS [2604.02292]（两遍线性代理+QAT）、EFQ-Softmax [2609.09721]（跨块仍浮点）、FLASH-D [2505.14201]（BF16/FP8 串行且含下溢漏洞）均非纯整数单遍移位 | **P**（逐比特一致是实测增量，但须补齐纯整数线性层联合全闭环） |
| 5.4 | Quad-Inner 有限支集核 | 单模型 MMLU-128；**自审抓出代码缺陷**：`zero_exp_attention.py` 在 $x=-p$ 处存在 $2^{-p}$ 跳跃不连续 | sparsemax/entmax [1905.05702][1909.00015]、稀疏连续注意力 [2006.07214]、HCCS [2604.02292] | **P**（增量：免训练 $O(1/p^2)$ 纯 `int64` 外部归一化近似） |
| 5.5 | 反 RoPE 恢复 IntRLS 门控 | 仅合成重复干草堆 NIAH；**自审披露**：`score_prerope_subspace_novelty_int64` 为纯 Python 串行循环（4K 耗时 `3.65 s`，慢于 KVQuant 核超 4 数量级），真实非重复长文档 $D=128$ 子空间饱和未测 | KVQuant [2401.18079]（Pre-RoPE Key）、Infini-attention [2404.07143]（§4.1 记忆读写前去 PE）；EliteKV [2503.01586]（频率剪枝永久去 RoPE+uptraining，互补路线） | **P / U** |
| 5.6 | **UCMC-Ω + 外置 KV**（IntRLS L1 状态 + 位平面 L2） | 合成联想记忆、MQAR 100%；**自审登记 4 条硬伤**：L1 无遗忘门满 `d=64` 永久冻结、L2 无驱逐退化为 $O(T)$ 线性扫描、无分块并行训练、硬 argmax 不可微，且 `ucmc_conformal_mixer.v` 仍为旧版 EMA（MQAR 1.6–12.5%） | HOLA / Hippocampus for Linear Attention [2607.02303]（340M/15B 胜 Transformer++）、Infini-attention [2404.07143]、Titans [2501.00663]、Hymba [2411.13676]、Jamba [2403.19887]（340M–52B 端到端预训练） | **P / U**（窄增量收窄为二阶 Sherman-Morrison RLS 白化 + 动态 Q8..Q52 纯整数 0-ULP + `S=2` 可截断位平面 L2） |
| 5.7 | UCMC 去 RMSNorm/RoPE/Softmax | 309M 千步 / 1.03B 600 步 val loss；**源码自审重大发现**：真正撞上 Zoology 固定状态 $\Omega(N)$ 下界的是旧版 EMA 核，而当前仓库 `ucmc_omega_v2.py` 的 `ConformalCausalMixer` 实为不可核分解的 **$O(T^2)$** 固定衰减 `tanh(QK^T)` 注意力且原型仍含浮点 `tanh/exp/div` | DyT [2503.10622]（70B×200B）、Derf [2512.10938]、Gordian [2612.18111]（3B×104.5B + 8 个 Upcycling，App. F 证固定衰减长程短板）、Zoology [2312.04927]、Jamba [2403.19887]（§6.5 证混合无 RoPE，**§6.4 预警 12B/52B 去掉 RMSNorm 致激活爆炸**） | **P / U**（应放弃 $O(T^2)$ 静态衰减 `v2`，转向混合架构） |
| 5.8a | 零训练无损换壳（`Theorem S10`） | 文章 24 **已自证失败**：`Qwen3-8B L35 max_abs_diff=0.01123`、`all_layers_bit_exact_pass=false`、`Qwen2.5-7B NIAH 0/3` | RMSNorm/$W_O W_V$ 合并为平凡代数；Gordian [2612.18111]、HyLo 长上下文 upcycling [2604.24715]（10B–12B 蒸馏真跑通 64K–2M） | **P / F**（**精读降级：必须撤回“零训练无损换壳”措辞**） |
| 5.8b | 共享嵌套词表 | 仅 Qwen3-1.7B 4 步验证 | **更正先驱错配**：移出无关的 [2506.06607] 与 FuseLLM [2401.10491]，真正最近邻为 Any-Precision [2402.10517] / MatQuant [2502.06786] | **P / U** |
| 5.9 | 无损整合所有模型并统一推理 | 须区分 FP16 无损 `22.23 bit`（膨胀 1.39×）与 BF16 无损 `~12.0–12.4 bit`（熵编码后 11.28 bit = 1.42×） | Any-Precision [2402.10517]、MatGPTQ [2602.03537]、统一 IR/运行时（账本 U-merge 节） | **P**（香农熵墙内无损重编码，非通用压缩） |

---

## 九、145 篇全文精读终版汇总：真正属于我们自己的部分

1. **经 145 篇逐页精读后稳守的 5 项窄而真实原创（N）**：
   - **1.3 Term 3 边际密度翻转律**（全仓最强理论原创：BF16 零自由参数解析前置系数 $\kappa_{\mathrm{corr}}(M)$ + 阶数分离定理 + 3 反例 + 674K MMLU；严格适用对称弱扰动区 $c\gtrsim 0.90, b\approx 0$，重度退化衔接 [2608.06564]）；
   - **2.3** 单层权重量化敏感度中前缀 KV 路径实测承载 54.0%–54.3% Fisher 能量（2 个 8B 模型）；
   - **2.4** $S=1$ 下 Attn+MLP 超可加 85.9× 与冻阀门消融（2 模型 × 8 题；双向正反馈环未证）；
   - **2.5** 剪枝/SVD 崩溃的切向误差与 pre-norm 范数塌缩归因（单模型）；
   - **A.3** 按路由权分精度的逐 token 反向因果对照证伪 $g_k^2$ 可加模型（单 MoE × 512 题 MMLU）。
2. **本轮 145 篇全文精读触发的重大降级/补标（去水分）**：
   - 降为含 **`F`**：**`1.4`（`U → U/F`，静态均匀 CoT 公式被三篇机理击穿）**、**`5.8a`（`P → P/F`，文章 24 自证非无损且 NIAH 0/3）**；
   - 补标 **`V` / `U`**：**`A.1 → P/V`**、**`A.2 → P/V`**、**`C.3 → P/V/U`**、**`C.4 → P/V`**、**`D.3a → P/U/V`**、**`D.3c → P/U`**、**`D.5 → P/U`**、**`5.8b → P/U`**；
   - 原 3 项 `N?` 精读定 **`P`**：`A.4`、`5.1`（方向 A 止损）、`B.2`（但补齐 3 项后极有 PLDI 潜力）。
3. **系统层面真实组合增量**：以同一套全平面平衡有符号 Radix-16 + `E8M0` + `int64` 累加基座贯通推理、外存、训练优化器与 RTL 的参考实现，自研推理核达成 `PTX/SASS FP=0` 审计，且 `orthfisher_e8m0_adamw.py` / `ucmc_e8m0_opt_unit` 给出零 FPU 训练优化器（较 FP32 AdamW 省 4.3× 面积能耗）。

## 十、本账本自身的已知缺口与自审遗留项

- README 引用的“430 篇四库文献对标”输出数据库未归档，无法从仓库复现。
- 仓库文档中有 2 个 arXiv 编号查无此文：`2310.74066`、`2610.95424`；另有 4 个编号曾被误引（见 ARXIV_LEDGER.md）。
- 本次精读抓出的 11 项代码/文档自审缺陷（详见主报告 [FULL_145_PAPER_DEEP_READ_SYNTHESIS.md](file:///Users/keyao/.gemini/antigravity/brain/b094e81a-380f-462a-8975-da2740225d92/FULL_145_PAPER_DEEP_READ_SYNTHESIS.md) §五），含 `precision_type_checker.py` 的 `E5M3_DYADIC` 剪枝分支 Bug，须在对外发布/投稿前逐项闭环修复。
