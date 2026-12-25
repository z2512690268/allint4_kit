# 深度精读对比审计报告：`U10_A.8_B.1_VR_Foveated_and_OS_VMM`

- **任务单元**：`U10_A.8_B.1_VR_Foveated_and_OS_VMM`
- **对应主张编号**：`A.8`（BitPlane-VR 注视点渐进 3DGS + 无线抗丢包 + 确定性物理，IEEE VR 稿 `16_IEEEVR2027_BitPlaneVR/paper/main.tex`）、`B.1`（BitPlane-OS / BitPlane-Store 位平面 CoW 存储、VMM 逐平面驱逐、冷启 TTFT + Q32 确定性线性运行时，OSDI 稿 `08_OSDI2027_BitPlaneStore/paper/main.tex`）
- **精读对象（7 篇，逐篇全文核验）**：
  - 对应 `A.8`（VR 注视点渲染 / 眼动追踪 / 无线 VR 流）：`2507.04147` (A3FR)、`2509.11807` (EyeNexus)、`2412.10456` (FovealNet)
  - 对应 `B.1`（GPU VMM / 模型冷启与分层存储 / 弹性内存）：`2405.04437` (vAttention)、`2612.15109` (Poppins)、`2512.01357` (Tangram)、`2604.06664` (Foundry)
- **审计基准**：严格基于 `read_file(..., ContentLayers=["page_text"])` 读到的 PDF 原文与我方 `main.tex` / `sections/*.tex` 源码，以及 `CLAIMS_VS_PRIOR_ART.md` 当前判定口径；零幻觉、零吹捧、逐项核对公式/定理/表格数字/页码。

---

## 一、对应主张 A.8（BitPlane-VR）先驱精读

### 1. `2507.04147` — A3FR (ICS ’25, 14 页，已读第 1–14 页全文)

**题录**：Shuo Xin, Haiyu Wang, Sai Qian Zhang, *"A3FR: Agile 3D Gaussian Splatting with Incremental Gaze Tracked Foveated Rendering in Virtual Reality"*, ICS ’25 (ACM, June 2025), 14 pages (`arXiv:2507.04147v1`).

#### (1) 核心问题与适用前提
- **核心问题**：眼动追踪注视点渲染（TFR）虽能降低 3DGS 的 GPU 光栅化开销，但传统 TFR 将眼动 DNN（$T_d$）与 3DGS 渲染（$T_r$）串行执行在 GPU 上，导致总延迟 $T_{\text{tot}} = T_s + T_c + T_d + T_r$（其中传感器采样 $T_s \approx 1\text{ ms}$、MIPI 传输 $T_c < 1\text{ ms}$，$T_d+T_r$ 占主导且高出 20–100×，p. 4）；眼动延迟甚至抵消注视点渲染的收益。
- **适用前提**：
  - 仅针对**注视阶段（fixation）**（p. 2 Sec 2.1 明确声明 *"This study focuses on optimizing rendering costs during fixation"*），不处理扫视（saccade）或平滑追踪（smooth pursuit）；
  - 假设 HMD 具备面向眼部的单色近眼摄像头 + CPU/GPU 异构 SoC，且 3DGS 场景已离线训练完成（静态场景，30,000 iter，p. 8）；
  - 假定正面居中视场近似（p. 3 脚注 1）。

#### (2) 数学原理、精确公式/定理与证明深度
- **证明深度**：**无严格形式化证明**。文中 p. 6 虽将 Eq. (3) 称为 "theorem"，实为初等欧氏圆包含的三角不等式条件，且在线应用时（Eq. (4)）直接替换为训练集期望误差，丧失最坏情况覆盖保证。
- **精确公式**：
  - **Eq. (1)（p. 3，注视点半径）**：$r_f = r_i + c = \rho d \cdot \tan(\theta_i + \Delta\theta) = \rho d \cdot \tan(\theta_f)$，其中 $\rho$ 为像素密度、$d$ 为观看距离、$\theta_i = 18^\circ$（引用 MetaSapiens [40]）、$\Delta\theta$ 为眼动追踪误差、安全裕量 $c = \rho d[\tan(\theta_i+\Delta\theta)-\tan(\theta_i)]$。
  - **Eq. (2)（p. 5，多分辨率早退损失）**：$L_f = \sum_{n=1}^{N} \lambda_n L_g(u_n, u_{gt})$，其中 Sec 4.1 (p. 8) 给出批内最大 L2 损失 $L_g = \sum_{b\in B}\max_{d\in D_b}(\|\theta_d - \theta_{gt}\|_2)$。
  - **Eq. (3)（p. 6，无冗余渲染圆包含条件）**：$r_{f,i} \le \max(0, r_{f,N} - \mathrm{dist}(u_i, u_N)),\; 1 \le i \le N$，确保第 $i$ 轮早退预测圆 $C_i$ 完全落入最终注视圆 $C_N$ 内。
  - **Eq. (4)（p. 6，离线期望标定）**：$r_{f,i} = \max(0, r_{f,N} - \mathbb{E}[\mathrm{dist}(u_i, u_N)])$（在 OpenEDS 2020 训练集上统计期望距离）。
  - **Eq. (5)（p. 7，推测增量渲染 SIR 最大半径）**：当 CPU 滞后于 GPU 时，围绕当前最新预测 $u_j$ 继续扩展渲染至 $r_j^{\max} = r_{f,N} + \mathbb{E}[\mathrm{dist}(u_j, u_N)]$。
  - **并行延迟目标（p. 5）**：$T_{\text{tot}} = T_s + T_c + \max(T_d, T_r)$。

#### (3) 数值格式、编码、尺度与比特开销
- **零压缩 / 零量化**：完全沿用原始 3DGS 的全精度 FP32 属性（位置、尺度、旋转、不透明度、球谐系数，p. 3 & p. 8），未引入任何位平面、量化、熵编码或紧凑表示。
- **额外显存缓冲开销**：Sec 3.5 (p. 7) 为避免多轮增量渲染重复执行投影与排序，将第 1 轮预计算的中间变量（屏幕空间 2D 高斯、每 tile 高斯子集、深度排序列表）全部常驻 GPU 显存供后续轮次复用，略微增加中间显存占用。

#### (4) 核心算法、在线/离线开销与复杂度
- **A3FR-ViT（p. 5）**：6 层 ViT（6 头、隐藏维 384），每层末端挂接线性早退头输出 2D 注视坐标 $u_n=(u_{n,x}, u_{n,y})$；叠加 SPViT 式注意力分数 token 剪枝（阈值 $\sigma$，测试 10%/20% 剪枝率）；整网卸载到 CPU 执行以释放 GPU 给 3DGS。
- **离线标定（p. 5–6）**：离线测绘 CPU/GPU 延迟并从 $N=6$ 个出口中选 $M<N$ 个出口，按 OpenEDS 误差分布标定 $r_{f,i}$。
- **异步增量渲染 + SIR（p. 6–7, Alg. 1 p. 8）**：Round 1 中 GPU 趁 CPU 跑 ViT 前几层先行完成 3DGS 投影/排序预处理与外围渲染；随后每收到新早退预测 $u_i$ 即增量细化新增圆环；若 CPU 因系统干扰变慢，SIR 沿 $u_j$ 继续推测渲染至 $r_j^{\max}$。
- **AMR 自适应网格细化（p. 7–8, Fig. 9）**：在 $2\times 2$ 像素块内设 4 级采样密度（1/4、2/4、3/4、4/4 像素实际光栅化，未渲染像素继承或插值），并按 tile 内高斯数量与离心率联合调度；预处理阶段需对 tile 按高斯数量排序（p. 10 Sec 4.6），在 720p 下该开销接近收益。

#### (5) 硬件/内核/系统实现与真实吞吐延迟
- **CUDA 光栅化内核改造（p. 7 Sec 3.5）**：将原版 3DGS 的 $16\times 16$ tile（单 cooperative group 256 线程）改为 $32\times 32$ tile（划分为 $16\times 16$ 个 $2\times 2$ 子块，启动 4 个 256 线程 cooperative group，分别对应子块内像素 1–4）。根据 tile 精度等级 1–4，多余的线程组直接早退，实现原生 CUDA 算力节省。
- **硬件平台（p. 8）**：Intel Xeon Platinum 8259CL (4C8T, 2.5 GHz 默认 / 2.2 GHz 降频) + NVIDIA Tesla T4 16 GB (1590 MHz, 2560 CUDA cores 默认；另降频至 915 MHz + 1024 CUDA cores 模拟 Jetson Orin NX 16 GB)。Table 1 (p. 4) 亦报告实测 Orin NX 延迟：6 层 ViT 在 GPU 为 11.43 ms、CPU 为 30.93 ms；3DGS GPU 为 27.00 ms (720p) / 37.78 ms (1080p) / 53.14 ms (1440p)。
- **核心实测延迟**：
  - **A3FR-ViT CPU 延迟与精度（Table 2, p. 10）**：0% 剪枝累积 26.28 ms（L6 误差 $\sigma_x=2.05^\circ, \sigma_y=2.16^\circ$；L1 5.11 ms 时 $8.40^\circ, 9.33^\circ$）；10% 剪枝 24.23 ms ($2.53^\circ, 2.56^\circ$)；20% 剪枝 21.64 ms ($2.69^\circ, 2.39^\circ$)。对比 ResNet-34 37.30 ms ($2.24^\circ, 1.94^\circ$)、DeepVOG 114.6 ms ($1.91^\circ, 2.03^\circ$)。
  - **端到端渲染延迟（Fig. 11, p. 10，4 场景 × 100 视角）**：
    - 满血 T4（Fig. 11a）：720p 下 A3FR 为 13–20 ms（SFR 18–25，FRR 20–29）；1080p 为 17–23 ms（SFR 22–28，FRR 29–39）；1440p 为 22–30 ms（SFR 28–36，FRR 42–55）。
    - 模拟 Orin NX（Fig. 11b）：720p 为 27–42 ms（SFR 39–52，FRR 58–79）；1080p 为 38–55 ms（SFR 51–69，FRR 87–116）；1440p 为 53–73 ms（SFR 71–93，FRR 127–168）。
    - 16 TOPS `playroom` 720p（p. 9）：FRR 151.239 ms / SFR 104.328 ms / A3FR 76.757 ms（相对 FRR 约 $1.97\times$）。
  - **流水线拆解与消融（Fig. 12–13, p. 11）**：`truck` 1080p 下 CPU ViT 22.1 ms 与 GPU 3DGS 22.7 ms（Preprocess 8.48 + R1 6.54 + R2 2.49 + R3 3.19 + R4 0.56 ms）高度重叠；CPU 50–100% 负载波动下 SIR 将延迟由 29.3 ms 降至 27.4 ms（正文 p. 10 写 26.0 ms）；AMR 在 1440p 降延迟约 10%（T4）至 18–23%（模拟 Orin NX）。

#### (6) 实验规模、模型、基准与精确量化结果
- **真实 3DGS 数据集**：Tanks & Temples (`truck`, `train`) + Deep Blending (`drjohnson`, `playroom`)，共 4 个真实场景，30,000 iter 标准训练，每场景测 100 个相机位姿 × 3 分辨率（720p/1080p/1440p）。
- **眼动数据集**：OpenEDS / OpenEDS2020（640×400，9,160 段连续序列 × 100 帧，25 epochs）。
- **用户研究（Sec 4.7, p. 11–12）**：8 名受试者佩戴 **Meta Quest Pro** 完成 2IFC 实验（4 场景 × 20 图像对，10 s/trial，固定预设注视点）；A3FR 被选比例为 **49.4% ± 8.2%**（接近 50% 随机水平）。
- **关键数据缺陷**：全文**未报告任何客观图像质量指标**（无 PSNR / SSIM / LPIPS / F-PSNR / 视差误差）；此外 p. 10–11 PDF 文本层混入了无关图表残片（LLM 架构/H100/KV cache/FSNet），且 p. 9 Sec 4.2 将 0% 剪枝 26.28 ms 误写为 20% 剪枝。

#### (7) 对方方案的已知局限与盲区
1. **无属性存储/带宽压缩**：3DGS 仍为完整 FP32，无法缓解移动 VR 显存容量或无线流传输带宽瓶颈。
2. **仅单目、远未达 90/120 Hz 双目 VR**：即便在桌面级 T4 上 1080p 单目也要 17–23 ms（43–59 FPS），模拟 Orin NX 要 38–55 ms（18–26 FPS），距离双目 90–120 Hz（8.33–11.11 ms）差距悬殊。
3. **无客观画质指标 & 静态定眼用户研究**：用户研究未启用真实实时眼动，而是让被试盯住固定标记点看静态 2D 渲染图（$n=8$ 样本量偏小）。
4. **仅限注视阶段且无最坏情况覆盖保证**：Eq. (4) 用期望误差 $\mathbb{E}[\mathrm{dist}]$ 而非上界，异常大误差帧必然出现注视区低清穿帮。
5. **降频 T4 模拟边端 GPU**，非真实 HMD/SoC 端到端功耗与显存带宽实测；且无无线抗丢包、无截止期保障、无动态物理。

#### (8) 与我方对应方案（BitPlane-VR, A.8）的硬核逐维对照
- **对方碾压/领先我们的地方**：
  1. **完整眼动追踪闭环**：A3FR 实打实训练并部署了早退 `A3FR-ViT`（OpenEDS 实测 21.6–26.3 ms），解决“眼动延迟拖垮渲染”的真痛点；我方 `BitPlane-VR` 仓库无眼动检测，注视方向直接作为输入。
  2. **原生 CUDA 3DGS 光栅化器修改 + 4 个真实世界基准场景 + 真 HMD 用户研究**：A3FR 在真实 Tanks & Temples / Deep Blending 场景上改写了 CUDA cooperative-group 光栅化器，获得真实端到端 1.3×–2.0× 加速并做了 Quest Pro 用户研究；我方 H20 原型为未融合 PyTorch eager（1.05M 原语端到端 121.4 ms 反而慢于 FP16 的 117.8 ms，且仅测试合成 65K 场景与 4 个 2K–3K 场景，无用户研究）。
- **我方领先或具备真实窄增量的地方**：
  1. **单副本渐进位平面属性压缩（`Hybrid-RHT` + `Base P0+` + `Geo8`）**：A3FR 只裁剪屏幕空间像素采样率（AMR），不压缩 3DGS 属性；我方在属性表示层按离心率分配 4/8/12-bit 精度（4.93×–6.26× 压缩比），并给出编码器侧含重建支集的外扩 FP16 双目包围球保守覆盖证明（Prop. 1），严格强于 A3FR 的期望半径启发式。
  2. **双目立体（IPD=63 mm）+ 无线 `GF(256)` UEP 抗丢包 + 截止期随时调度模型 + 跨设备 0 漂移定点物理**：A3FR 完全未涉及这些维度。
  3. **客观画质与立体视差量化**：我方系统报告 F-PSNR、分环 PSNR、SSIM 与双目视差 RMSE。
- **本质重叠**：二者同属“注视点驱动的多级渐进 3DGS VR 渲染”，但作用维度**可解耦叠加**（A3FR 做“眼动-渲染并行流水 + 像素空间采样降级”，我方做“属性位平面存储与带宽降级”）。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正建议与方向 A 启示
- **判定修正建议**：`A.8` 当前判定为 **`P / U`**，精读 A3FR 后**维持 `P / U` 不变**，并补充边界：A3FR 是像素采样/流水线侧的真实 CUDA+眼动先驱，并不覆盖我方的“单副本位平面属性压缩 + 无线 UEP”，但我方因缺乏原生 CUDA 光栅化融合与真实 T&T/Mip-NeRF360 场景对标，在 VR 渲染主赛道上目前属于未完成端到端实证的 **`U`**。
- **对方向 A 启示**：VR 3DGS 注视点渲染的真正硬件瓶颈不仅在像素着色，也在高位宽属性读取与跨处理器同步；若走向方向 A 硬件论文，应把 `Hybrid-RHT` 位平面解码直接下沉到片上 tile-rasterizer 的前端流式解包单元（避免 H20 未融合原型 1,204 MB 峰值膨胀），并可与 A3FR 式 CPU/NPU 早退眼动流水线逻辑独立地组合。

---

### 2. `2509.11807` — EyeNexus (arXiv Sep 2025, 23 页，已读第 1–23 页全文)

**题录**：Ze Wu*, Ahmad Alhilal*, Yuk Hang Tsui*, Matti Siekkinen, Pan Hui†, *"EyeNexus: Adaptive Gaze-Driven Quality and Bitrate Streaming for Seamless VR Cloud Gaming Experiences"*, `arXiv:2509.11807v1 [eess.IV]` (15 Sep 2025), 23 pages (含附录 A–F).

#### (1) 核心问题与适用前提
- **核心问题**：无线/移动云 VR 游戏将云端渲染的超高分辨率 2D 双目游戏帧（如 $3712\times 2016$ 至 $5184\times 2848$）经波动的 Wi-Fi/5G 网络串流到移动头显。现有方案或为均匀编码（WebRTC/GCC、Nebula），或缺乏网络带宽自适应（ALVR、CGFVE），或采用固定中心三区注视点（FovOptix）导致非第一人称视角（如 TPS）下频繁扫视失配与明显画质阶跃。
- **适用前提**：
  - **2D 视频帧云渲染串流范式**（高配 PC/云服务器全分辨率渲染 $\to$ H.264 硬件编码 $\to$ UDP 传输 $\to$ 头显硬件解码），而非 3D 原语/3DGS 传输；
  - 假设头显内置高频眼动追踪（Meta Quest Pro OpenXR 200 Hz），目标刷新率 72 Hz；
  - 5G 网络吞吐过滤为 **$>10\text{ Mb/s}$**（Sec 5.2 p. 10 明确过滤掉 $<10\text{ Mb/s}$ 片段，因部分基线会失效）。

#### (2) 数学原理、精确公式/定理与证明深度
- **证明深度**：**无任何形式化定理或证明**，全篇为控制工程与启发式参数设计（且 Alg. 1/2 p. 6 & p. 22 存在 `i'` 连续覆写笔误、Alg. 3 行 8 p. 23 指数内漏写平方的笔误）。
- **精确公式**：
  - **Eq. (1)（p. 5，VR 3D 注视角到 2D 屏幕坐标投影）**：$X_o = \frac{(\tan|f_{\text{left}}| - \tan f_{\text{yaw}})\cdot W_o}{\tan|f_{\text{left}}| + \tan|f_{\text{right}}|}$，$Y_o$ 同理。
  - **Eq. (2)（p. 5，动态 AADT 空间压缩分辨率）**：$W_r = W_o(X_{\text{size}} + \frac{1-X_{\text{size}}}{X_{\text{comp}}})$，$H_r = H_o(Y_{\text{size}} + \frac{1-Y_{\text{size}}}{Y_{\text{comp}}})$。实测固定 $X_{\text{size}}=0.45, Y_{\text{size}}=0.4, X_{\text{comp}}=4, Y_{\text{comp}}=5$（Sec 4.1 p. 9），将 $3712\times 2016$ 压为 $2176\times 1056$（Fig. 2b, p. 4）。
  - **Eq. (3)（p. 6，屏幕到 FSC 帧逆映射）**：$(X_r, Y_r) = \mathrm{FSD}(X_o, Y_o)$。
  - **Eq. (4)–(5)（p. 7，高斯宏块量化偏移 QO）**：宏块坐标 $(X_{QP}, Y_{QP}) = (\lfloor X_r/16\rfloor, \lfloor Y_r/16\rfloor)$，$QO(i,j) = QO_{\max} - QO_{\max}\exp(-\frac{\mathrm{Distance}(i,j)^2}{2C^2})$，其中 $QO_{\max} = QP_{\max} - QP_{\text{const}}$（$QP_{\text{const}}=11$，$C\in[6,120]$ 保证中心 $5^\circ$ 注视区 $QP \le 23$，Sec 4.2 p. 9）。
  - **Eq. (6)（p. 7，单向排队延迟梯度）**：$D_i = (t^i_{\text{arr}} - t^{i-1}_{\text{arr}}) - (t^i_{\text{send}} - t^{i-1}_{\text{send}})$，8 帧滑窗线性回归得 $\nabla D_i$，与拥塞阈值 $\gamma_{\text{delay}}$ 及反馈超时阈值 $\gamma_{fd}$ 驱动 AIMD 状态机（$\alpha=0.2, \beta=0.9, \beta_t=0.85$，Sec 3.6 p. 8–9，Fig. 4）。

#### (3) 数值格式、编码、尺度与比特开销
- **标准 H.264 8-bit 视频码流**：NVIDIA NVENC `CONSTQP` 模式（$QP_{\text{const}}=11$）+ NVENCODE API **Emphasis Map**（每 $16\times 16$ 宏块独立 QP 偏移），**无限 GOP 长度**（infinite GOP）低延迟调优（Sec 4.2 p. 9）。
- **零 QP-map 信令开销**：标准 H.264 码流内嵌宏块 QP，客户端 Android `MediaCodec` 原生解码无需额外传 QP 表；UDP 包头仅附带采集时间戳与映射后注视点 $(X_o, Y_o)$ 供客户端 GLSL FSD 解压使用。

#### (4) 核心算法、在线/离线开销与复杂度
- **服务器端**：SteamVR 渲染原始双目帧 $\to$ Direct3D 11 HLSL 像素着色器执行动态 FSC（AADT 变形，$O(W_r H_r)$）$\to$ Rust Quality Manager 基于 8 帧延迟梯度与 AIMD FSM 更新 $C$ 并生成 $16\times 16$ 宏块 QP 表（$O(W_r H_r / 256)$）$\to$ C++ NVENC 硬件单遍编码 $\to$ UDP 发送。
- **客户端**：OpenXR 以 200 Hz 采集双目眼动与姿态经 UDP 上行 $\to$ Android `MediaCodec` 硬件解码 $\to$ OpenGL GLSL 着色器执行动态 FSD 恢复原分辨率 $\to$ FIFO 队列送 72 Hz 显示。无离线训练。

#### (5) 硬件/内核/系统实现与真实吞吐延迟
- **系统栈**：基于开源 **ALVR** + **SteamVR**；服务器为 Windows 11 (i9-14900KF + **RTX 4090**)；路由仿真器为 Ubuntu 22.04 (i9-13900K + Linux `tc` 重放爱尔兰真实 5G 轨迹)；客户端为 **Meta Quest Pro**（Android 12, Adreno 650, 72 Hz）及 **Meta Quest 3** 消融（Appendix C, p. 21）。
- **实测端到端 MTP 延迟（Fig. 6, p. 11–12）**：
  - **大学 Wi-Fi (eduroam)**：EyeNexus 均值 **69.4 ms**（1%–99% 为 51.7–98.3 ms；拆解：Rendering 7 + Enc 5 + Net 10 + Dec 4 + DecQ 13 + VSyncQ 31 ms），优于 GCC (77.7 ms)、ALVR (78 ms)、FovOptix (79.3 ms)、CGFVE (80.9 ms)。
  - **5G 移动轨迹**：EyeNexus 均值 **69 ms**（1%–99% 48.7–178.8 ms，90th <83.3 ms；拆解 7+5+11+4+10+32 ms），优于 FovOptix (74 ms)、GCC (77 ms)、ALVR (98 ms，90th 183.4 ms)、CGFVE (237 ms，Net 169 ms，90th 749.8 ms，最高 1151.9 ms) —— **最高降延迟 70.9%**（237→69 ms）。
  - **高分辨率扩展（Fig. 9a p. 13 & Fig. 14 p. 21）**：Quest Pro 下 Fair ($3712\times 2016$) 69 ms / Medium ($4288\times 2336$) 75 ms / High ($5184\times 2848$) 88–90 ms（正文 p. 13 写 87/89 ms）；Quest 3 下客户端减 18 ms，降至 **68 / 70 / 73 ms**。
  - **消融（Fig. 10, p. 14, 5G）**：FSC+FVE = 69 ms (EW-PSNR 36.8 dB, EW-SSIM 0.87) vs FVE-only = 82 ms (Enc 5→9, Dec 4→8, Net 11→17 ms; 31.8 dB / 0.70) vs FSC-only = 99 ms (Net 11→42 ms; 32.6 dB / 0.68)。

#### (6) 实验规模、模型、基准与精确量化结果
- **游戏与基线**：2 款真实 SteamVR 游戏（FPS *Longbow*、TPS *Xortex*），对比 4 大基线（ALVR、WebRTC/GCC、CGFVE、FovOptix）。
- **客观画质与码率跟踪**：EW-PSNR / EW-SSIM 在 4 组配置全面领先（Fair 5G 为 36.2 dB / 0.85，Wi-Fi 37.3 dB / 0.879，高分 Wi-Fi EW-SSIM 升至 0.894，摘要称感知画质提升最高 24.6%）；Appendix D (p. 22) 码率失衡在 5G 仅 $0.76\pm 0.08$（对比 FovOptix 2.46、GCC 4.1、ALVR 31.5、CGFVE 54）。
- **IRB 批准用户研究（Sec 7, p. 15–16, Fig. 11，$n=14$，Meta Quest Pro）**：
  - FPS：VQ 4.1、Playability 4.4、QualityTransition 3.9、Gaze 4.2；NASA-TLX 脑力 10 / 挫败 10 / 成功 89；晕动症 **1.00**（1–7 分制无晕感）。
  - TPS：VQ 4.3、Playability 4.8、QualityTransition 4.2、Gaze 4.8；脑力 5 / 挫败 4 / 成功 86；晕动症 **1.00**（ALVR 2.07、CGFVE 2.43）。单因素 ANOVA $p < 0.005$。

#### (7) 对方方案的已知局限与盲区
1. **零抗突发丢包纠删保护（无 FEC/UEP）**：采用 UDP + H.264 **无限 GOP**，未评估 10%–40% 突发丢包下的画面冻结/参考帧漂移问题，且实验过滤掉了 $<10\text{ Mb/s}$ 弱网段。
2. **MTP 延迟高达 69–90 ms（72 Hz）**：受视频编解码 + 传输 + 解码/VSync 队列（仅 VSync 队列即占 31–35 ms）限制，属于云视频串流范式，无法支撑 90–120 Hz 本地/边缘 3D 交互的 sub-11 ms 预算。
3. **不压缩 3D 场景表示**：云端 RTX 4090 仍全分辨率渲染完整 3D 帧，仅做渲染后 2D 像素变形与视频压缩，未触及 3DGS 属性显存或本地渲染算力瓶颈。
4. **参数依赖分辨率手工标定、无形式化质量/覆盖界**，且算法伪代码多处笔误。

#### (8) 与我方对应方案（BitPlane-VR, A.8）的硬核逐维对照
- **对方碾压/领先我们的地方**：
  1. **真机全链路工程成熟度**：真实 Meta Quest Pro（200 Hz OpenXR 双目眼动）+ RTX 4090 + 真实 Wi-Fi / 5G 轨迹 + SteamVR 真游戏 + $n=14$ IRB 用户研究与晕动症评测；我方目前仅停留在 H20 离线/未融合原型与仿真无线扫频。
  2. **闭环网络带宽自适应连续注视点控制器**：利用单向排队延迟梯度动态伸缩高斯注视半径 $C$，实测码率失衡仅 0.76 Mb/s。
- **我方领先或具备真实窄增量的地方**：
  1. **3D 原语渐进位平面表示 vs 2D 视频流**：我方压缩 3DGS 原语本身（4.93×–6.26×），面向端侧/分离式 3DGS 渲染与本地视角重投影，而非把 3D 压扁成 2D H.264 帧。
  2. **突发丢包场景的显式 `GF(256)` Cauchy MDS 平面级 UEP**：我方自包含 `Base P0+` 在 30%–35% Gilbert-Elliott 突发丢包下冻结率降 11.6×–18.6×（配对 McNemar 0 反转），弥补了 EyeNexus 无限 GOP 缺乏纠删保护的盲区。
  3. **形式化几何覆盖界（Prop. 1）+ 定点 0 漂移物理（Prop. 2）**。
- **本质重叠**：二者同为“眼动离心率驱动的无线 VR 变质量渐进传输”，核心设计思想（注视区高质量 + 外周激进降比特）高度重合，只是承载层不同（2D 视频宏块 QP vs 3DGS 属性位平面）。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正建议与方向 A 启示
- **判定修正建议**：**维持 `A.8 = P / U`**，并在表注中更清晰地区分：EyeNexus 已在真机 Wi-Fi/5G 与 Quest Pro 上完整验证了“眼动驱动无线 VR 变精度传输”（2D 视频层），故我方无线注视点分层传输的宏观概念属 **P**；我方窄差异在于“3DGS 位平面原生自包含底座 + 突发丢包 UEP”，但尚未经过真实 Wi-Fi 6E/7 RF 轨迹与真头显验证（**U**）。
- **对方向 A 启示**：无线 VR 若只发位平面 delta，应借鉴 EyeNexus 的排队延迟梯度拥塞控制器动态调节外周/次注视区位平面发射配额（将静态 $(67,134)/(56,75)/(30,33)$ 码率改为带宽自适应 UEP），同时避免云视频流的 69 ms MTP 瓶颈。

---

### 3. `2412.10456` — FovealNet (IEEE VIS 2025 / TVCG, 11 页，已读第 1–11 页全文)

**题录**：Wenxuan Liu, Monde Duinkharjav, Qi Sun, Sai Qian Zhang*, *"FovealNet: Advancing AI-Driven Gaze Tracking Solutions for Optimized Foveated Rendering System Performance in Virtual Reality"*, IEEE Visualization Conference (VIS 2025 / TVCG), 11 pages (`arXiv:2412.10456v2`, 31 Dec 2024).

#### (1) 核心问题与适用前提
- **核心问题**：传统眼动追踪 DNN 仅最小化训练集**平均**角误差，导致长尾误差分布（OpenEDS2020 上 P95 误差达 $12.4^\circ$–$23.77^\circ$，Table 1 p. 6）。为避免注视区错位伪影，TFR 被迫扩大高分辨率注视半径 $r_f = \rho d\tan(\theta_i+\Delta\theta)$，引发渲染延迟超线性飙升（$\theta_f$ 从 $5^\circ$ 增至 $20^\circ$ 时延迟近翻倍，Fig. 6c p. 5；按 P95 误差配置使渲染延迟暴增 $1.57\times$–$2.00\times$，Fig. 6b p. 5）。
- **适用前提**：
  - 纯**上游眼动估计 DNN 前端**（输入 $640\times 400$ @ 100 Hz 单色近眼图像，输出 2D 注视方向）；
  - 假设下游为标准可变速率着色（VRS，次注视区降 $4\times$、外周降 $16\times$）或 2D 注视点渲染器，不涉及 3DGS 或无线传输。

#### (2) 数学原理、精确公式/定理与证明深度
- **证明深度**：**无任何定理或形式化证明**，核心为基于 LogSumExp 的平滑极大值损失近似。
- **精确公式**：
  - **注视半径（Sec 2.2, p. 2）**：$r_f = r_i + c = \rho d \cdot \tan(\theta_i + \Delta\theta)$（同正面居中假设，脚注 1）。
  - **Eq. (1)–(3)（p. 5，尾部误差平滑极大值损失）**：从 $\min\max_d \|\theta_d - \theta_d^g\|_2$ 松弛为批内极大值 Eq. (2)，再以温度参数 $N$ 的 LogSumExp 近似：$\sum_{b\in B}\frac{1}{N}\ln\big(\sum_{d\in D_{\text{train}}^b} e^{N\|\theta_d - \theta_d^g\|_2}\big)$（实测 $N=100$；Table 4 p. 8 显示 $N=150/200$ 直接浮点溢出为 `Inf`）。
  - **Eq. (4)（p. 6，系统性能感知损失）**：$\sum_{b\in B} U\big(\frac{1}{N}\ln\sum_{d\in D_{\text{train}}^b} e^{N\|\theta_d - \theta_d^g\|_2}\big)$，其中 $U(\cdot)$ 为离线测绘的分段线性“角误差 $\to$ 渲染延迟 $T_{fr}$”映射函数。
  - **Eq. (5)（p. 6，多分辨率早退联合损失）**：$U_{\text{multi}} = \sum_{l=3}^{8} U_l$。

#### (3) 数值格式、编码、尺度与比特开销
- 标准浮点 ViT 推理（8 层、6 头、维 384，线性回归头；2.08–2.80 GFLOPs，Table 1 p. 6；3–8 层多分辨率子网 1.06–2.80 GFLOPs，Table 2 p. 7）。**无任何量化、位平面或 3D 场景编码/压缩**。

#### (4) 核心算法、在线/离线开销与复杂度
- **基于事件/瞳孔的输入裁剪（Sec 4.1, p. 4–5）**：边缘掩码 $\to$ 反相二值化 $\to$ 形态学开运算 $\to$ 最大连通分量（LCC）+ 圆度判别 `is_pupil` $\to$ 以瞳孔为中心裁剪 $450\times 200$ 区域（丢弃 $>64.8\%$ 无关像素，仅增 11 MFLOPs $<0.5\%$，Table 3 p. 8），缩放到 $224\times 224$。文中 Fig. 7 提及事件复用缓存注视结果，但 Sec 4.1 未给出具体复用算法，Sec 5.1 p. 6 遗留损坏引用 `in ??`（提及 $\beta_1=0.2, \beta_2=500$）。
- **在线 token 剪枝（Sec 4.2, p. 5）**：按自注意力权重在线剔除睫毛等无关 patch，剪枝率 0.1 / 0.2 使 FLOPs 从 2.80B 降至 2.42B / 2.08B。
- **多分辨率早退选择（Sec 4.4 & 6.2）**：在 ViT 第 3–8 层挂接早退头，按当前渲染分辨率（720p/1080p/1440p）离线/在线选择使 $T_{\text{tracking}} + T_{fr}$ 最小的深度（720p 选 3 层，1440p 选 6 层）。

#### (5) 硬件/内核/系统实现与真实吞吐延迟
- **关键评测软肋（Sec 6.1, p. 8）**：论文坦承无法在 Meta Quest Pro 上直接运行 ViT，因此用 **GPGPU-sim 仿真 Adreno 650** 估算 $T_{\text{tracking}}$，再将其与另行在 Quest Pro（DCS VR 50 帧）或 Quadro RTX 3000 Mobile GPU（NVIDIA VRS 4 场景）上测得的 $T_{fr}$ **离线相加**，**并非真机集成端到端实测**。
- **报告延迟（Fig. 11–12, p. 8–9）**：
  - 1080p Quest Pro（仿真追踪 + 测绘渲染）：FovealNet(0.0) $T_{fr}=7.4/7.7\text{ ms}$（P90/P95）+ $T_{\text{tracking}}=3.0\text{ ms}$ = **10.4 / 10.7 ms**；FovealNet(0.2) $T_{\text{tracking}}=2.5\text{ ms}$，合计 **10.2 / 10.4 ms**（摘要称相对前作加速 $\ge 1.42\times$）。
  - 1080p Quadro RTX 3000：FovealNet(0.2) $T_{\text{tracking}}=2.0\text{ ms}$ + $T_{fr}=7.0/7.5\text{ ms}$。
  - 多分辨率（Fig. 12 p. 9，仿真 Quest Pro）：$T_{\text{tracking}} \in [1.14, 3.0]\text{ ms}$；720p 最优深度 3 总延迟 **6.19 ms**，1440p 最优深度 6 总延迟 **16.4 ms**。

#### (6) 实验规模、模型、基准与精确量化结果
- **眼动数据集**：OpenEDS2020（训练集 32 人 128,000 张、验证集 8 人 70,400 张，$640\times 400$ @ 100 Hz），对比 NVGaze、DeepVoG、Seg、ResNet-based、IncResNet-based。
- **精度与长尾压缩**：
  - 均值损失（Table 1, p. 6）：FovealNet(0.0) Mean $0.93^\circ$ / P90 $4.71^\circ$ / P95 $8.21^\circ$ / Max $24.2^\circ$（对比 ResNet P95 $13.15^\circ$、DeepVoG $23.77^\circ$）。
  - 性能感知损失（Sec 5.3, Fig. 10a p. 7, $N=100$）：FovealNet(0.0) P95 从 **$8.21^\circ$ 骤降至 $2.31^\circ$**（降幅 $>65\%$），P90 $4.71^\circ\to 1.62^\circ$，Max $24.2^\circ\to 5.22^\circ$（Table 3 为 $5.23^\circ$）；FovealNet(0.1)/(0.2) P95 分别为 $2.6^\circ / 2.72^\circ$。
  - 裁剪消融（Table 3, p. 8）：启用裁剪使 Mean $1.10^\circ\to 0.98^\circ$，P95 $2.65^\circ\to 2.31^\circ$。
- **感知画质（Sec 5.4, Fig. 10b p. 7）**：从 MS-COCO 抽 400 张 2D 静态图 × 1,080 个注视快照，按 HTC Vive Pro (13.2 ppd, $\theta_i=5^\circ$) 做 2D 模糊仿真并以 FovVideoVDP 评测：FovealNet(0.0) **JND = 0.07** vs ResNet **0.5**（可辨识度高 13%）vs Seg **1.5**（34%），$p < 10^{-6}$。

#### (7) 对方方案的已知局限与盲区
1. **无渲染器/3DGS/无线/表示层贡献**：仅做上游眼动模型；画质评估竟用 2D MS-COCO 图像模拟而非 VR 3D 场景。
2. **非真机端到端**：依赖 GPGPU-sim 仿真 Adreno 650 与离线延迟相加，忽略 CPU/GPU 调度争抢、内存带宽与双目渲染开销。
3. **平滑极大值损失数值脆弱**：未做 LogSumExp 减最大值稳定化，$N\ge 150$ 即溢出为 `Inf`（Table 4）。
4. **无用户研究、无扫视动态、无双目辐辏与立体视差**，稿件残留未定义事件复用算法与 `??` 损坏引用。

#### (8) 与我方对应方案（BitPlane-VR, A.8）的硬核逐维对照
- **对方领先我们的地方**：FovealNet 真正构建并优化了面向 TFR 系统延迟的眼动追踪网络（将 P95 尾部误差压到 $2.31^\circ$），直接解决现实头显的眼动长尾抖动问题；我方无眼动模型，直接假设精确注视向量作为输入。
- **我方领先 / 互补的地方**：BitPlane-VR 聚焦下游 3DGS 单副本位平面编码、双目保守包围球覆盖（Prop. 1）、突发丢包 UEP 与定点物理；这些在 FovealNet 中完全空白。
- **本质重叠**：**极小（近乎上游/下游串行互补，而非直接方法重叠）**。将 FovealNet 列为 `A.8` 的“最接近先驱”其实偏宽——它并不覆盖 BitPlane-VR 的任何位平面/3DGS/无线机制，而是指出了我方系统的一个真实前提缺口：**未将眼动追踪 P95 尾部误差 $\Delta\theta$ 纳入双目包围球离心率裕量（$5^\circ \to 5^\circ + \Delta\theta_{P95}$）**。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正建议与方向 A 启示
- **判定修正建议**：**维持 `A.8 = P / U`**，但建议在 `CLAIMS_VS_PRIOR_ART.md` 的先驱栏补充更贴切的 3DGS 注视点/渐进先驱（如 BitPlane-VR 自身相关工作已引用的 VRSplat、VR-Splatting、Fov-GS、ProGS、Tao et al. 2026 packet-loss 3DGS），并注明 FovealNet 实为上游眼动前端（暴露我方缺失眼动误差裕量建模），而非下游 3DGS 表示竞争者。
- **对方向 A 启示**：我方 Prop. 1 若要在真机眼动追踪下保持保守覆盖，必须把眼动 P95 误差 $\Delta\theta_{P95}$（约 $2.3^\circ$–$2.7^\circ$）显式加入圆锥半角下界 $\theta_{\min} - \Delta\theta_{P95}$；同时在 `Hybrid-RHT` 硬件/系统论文中要评估 $5^\circ \to 7.5^\circ$ 扩大后的真实 foveal block 占比（因为 Sec 4.2 已表明 $f_{\text{fov}} > 3.78\%$ 会触发 120 Hz 5× 突发下 foveal P2 降级）。

---

## 二、对应主张 B.1（BitPlane-OS / BitPlane-Store VMM 与冷启存储）先驱精读

### 4. `2405.04437` — vAttention (ASPLOS ’25, 18 页，已读第 1–18 页全文)

**题录**：Ramya Prabhu, Ajay Nayak*, Jayashree Mohan, Ramchandran Ramjee, Ashish Panwar (Microsoft Research India / IISc), *"vAttention: Dynamic Memory Management for Serving LLMs without PagedAttention"*, ASPLOS ’25 (March–April 2025), 18 pages (`arXiv:2405.04437v3`, 29 Jan 2025; artifact `github.com/microsoft/vattention`).

#### (1) 核心问题与适用前提
- **核心问题**：vLLM 的 PagedAttention 通过用户态分页消除 KV Cache 物理碎片，但破坏了 KV 张量的**虚拟地址连续性**，迫使每个新注意力内核（FlashAttention-2/3、FlashInfer、cuDNN-9、TensorRT-LLM）重写以支持 Block-Table 间接寻址，带来高达 37%（FA2）/ 42%（FlashInfer）的 prefill 减速（Fig. 2, p. 4）、7–13% 额外指令与寄存器溢出、以及 10%–30% 的 CPU Block-Table 构造开销（Sec 3.3.2, p. 4）。
- **适用前提**：
  - **仅管理动态增长的 KV Cache**（模型权重与其他激活仍走默认 PyTorch `cudaMalloc` 静态分配，Fig. 6 p. 6）；
  - 假设标准 NVIDIA GPU 推理栈，且为支持 64–256 KB 细粒度页需**修改开源 NVIDIA Linux UVM 驱动**（需 `CAP_SYS_ADMIN` 权限，Appendix A.5 p. 18），或接受 2 MB 原生页 / 跨层 Tensor Slicing（需内核支持 stride，Sec 8.2 p. 13–14）。

#### (2) 数学原理、精确公式/定理与证明深度
- **证明深度**：**无形式化定理或并发安全性证明**；属于系统观察驱动的工程设计。
- **核心公式与量化模型**：
  - 标准注意力 Eqs. (1)–(2)（p. 3）。
  - 虚拟缓冲区预留公式（Sec 5.1.3, p. 5–6）：每 worker 预留 $2N$ 个连续虚拟张量，每个大小为 $BS = B \cdot L \cdot H \cdot D \cdot P$（例如 Yi-34B TP-2，$N=60, H=4, D=128, P=2, L=200\text{K}, B=500 \implies S=200\text{ MB}, BS=100\text{ GB}$，总虚拟地址 12 TB，远低于每进程 128 TB 用户态 48-bit VA 上限）。
  - Prefill 映射页组数（Sec 5.3.3, p. 8）：$\lceil s/t \rceil = (s+t-1)/t$；Decode 每迭代每请求至多新增 1 个页组，实测 decode 物理内存分配带宽峰值 $\le 750\text{ MB/s}$（Fig. 4b, p. 5）。

#### (3) 数值格式、编码、尺度与比特开销
- 标准 **FP16/BF16 ($P=2\text{ B}$)** KV Cache，**零量化、零位平面、零权重压缩**。
- 页粒度与内部碎片（Table 8, p. 13）：原生 CUDA VMM 2 MB 页对应 1,024–4,096 tokens/页；定制 UVM 驱动的 64 KB / 128 KB / 256 KB 页组将块粒度降至 32–128 tokens/页（接近 vLLM 推荐的 16–32），在动态负载下使最大 batch size 提升 **1.18×–1.28×**（Fig. 15, p. 13）。

#### (4) 核心算法、在线/离线开销与复杂度
- **接口与生命周期（Table 4 & Alg. 1, p. 7）**：`init` 预留 $2N$ 虚拟张量并预分配未映射物理句柄池；请求到达调用 `alloc_reqid`；每轮迭代前调 `step(cache_seq_len)` 保证物理页就位；结束调 `free_reqid`。连续批处理产生的中间空洞通过 FlashAttention 的 `cache_batch_idx` 映射（Sec 5.3.4, p. 8）。
- **三大延迟隐藏优化（Sec 6.1, p. 8–9）**：
  1. **Decode 分配与计算重叠**：在第 $i-1$ 轮后台线程提前为第 $i$ 轮映射页组，消除同步调用 CUDA VMM 带来的 5–15 ms 尖刺（Fig. 12, p. 12）；
  2. **延迟回收（Deferred Reclamation）**：请求 $R_1$ 结束后暂不 unmap，将同一 `reqId` 及已映射物理页直接复用于新请求 $R_2$（Fig. 5d–e, p. 6），仅当空闲缓存低于 10% 显存时触发后台回收，将 prefill 的 1.03×–1.15× 分配开销压至 1.00×（Fig. 13, p. 12）；
  3. **主动预分配（Eager Allocation）**：后台常驻为一个空闲 `reqId` 预映射页组。

#### (5) 硬件/内核/系统实现与真实吞吐延迟
- **实现栈**：Python + CUDA/C++ 扩展集成进 vLLM v0.2.7 + 扩展 PyTorch 缓存分配器（`virtual tensors`）+ **修改开源 NVIDIA UVM 驱动**实现 `vMemReserve/Create/Map/Release/Free`（64/128/256 KB）。
- **CUDA VMM API 实测微基准延迟（Table 3, p. 6）**：
  - 原生 CUDA 2 MB：`cuMemAddressReserve` 2 µs、`cuMemCreate` 29 µs、`cuMemMap` 2 µs、`cuMemSetAccess` 38 µs、`cuMemUnmap` 34 µs、`cuMemRelease` 23 µs、`cuMemAddressFree` 1 µs（单次 map+setAccess ~40 µs，Yi-34B 60 层 120 次调用约 5 ms）。
  - 定制驱动 64/128/256 KB：`vMemCreate` 1.7/2/2.1 µs、`vMemMap` 8/8.5/9 µs、`vMemRelease`（含 unmap）2/3/4 µs。
- **物理分配带宽（Table 9, p. 13）**：单卡 64 KB 即达 **7.59 GB/s**（2 MB 达 35.17 GB/s；TP-2 达 15.18–70.34 GB/s），超过 decode 峰值需求 10× 以上。
- **TLB 影响（Fig. 14, p. 13）**：64 KB vs 2 MB 页在 FA2 prefill/decode 上归一化延迟为 0.98×–1.02×，未见 TLB 抖动。

#### (6) 实验规模、模型、基准与精确量化结果
- **平台与模型**：1–2× A100 80 GB (NVLink)、1–2× H100；模型 Yi-6B (TP-1)、Llama-3-8B (TP-2)、Yi-34B (TP-2)；后端对比 vLLM v0.2.7、FlashAttention-2 v2.5.9、FlashInfer v0.4.0、FlashAttention-3。
- **核心量化收益**：
  - **Prefill（Fig. 7 & Table 6, p. 10）**：192K 上下文下 `FA2_vAttention` 较 `FA2_Paged` 快 **1.24× / 1.26× / 1.24×**（Yi-6B 64.6 vs 81.5 s；Llama-3-8B 34.8 vs 43.3 s；Yi-34B 136.9 vs 170.7 s）；`FI_vAttention` 较 `FI_Paged` 最高快 **1.36×**（Llama-3-8B 16K）。
  - **Decode（Fig. 8 & Table 7, p. 10–11）**：持平 `FA2_Paged`，较 vLLM paged decode 快 **1.53×–1.99×**，较 `FI_Paged` 快最高 **1.23×**。
  - **离线长上下文（427 条 arXiv-Summarization, 64K–192K, Fig. 9 p. 11）**：吞吐较 `FA2_Paged` 提 **1.13×–1.18×**、较 `FI_Paged` 提 **1.14×–1.23×**。
  - **在线服务（512 请求, 22K–45K, Fig. 10 p. 12）**：中位端到端延迟降 **28%–42%**。
  - **H100 FA3 零改动移植（Fig. 11, p. 12）**：开箱跑通 FA3，吞吐较 `FA2_Paged` 高 **1.26×–1.50×**（Yi-6B 8.90 vs 5.93 req/min）。
  - **细粒度页 batch 收益（Fig. 15, p. 13, OpenChat 7 QPS）**：64 KB vs 2 MB 将最大 BS 从 187/203/56 提至 240/258/68（**1.21×–1.28×**）。

#### (7) 对方方案的已知局限与盲区
1. **仅限 KV Cache，不涉权重存储/冷启/弹性降精度**：完全未触及磁盘检查点冷启 TTFT、权重位平面逐层驱逐或权重/KV 共享显存弹性腾挪。
2. **强依赖魔改 NVIDIA 闭源外围的开源 UVM 内核驱动**（锁死 CUDA 12.1 + `CAP_SYS_ADMIN`），云原生容器多租户部署门槛高；且不支持 KV swap 到主机内存（Sec 5.3.3 留待未来工作）及 prefix 共享写时复制。
3. **无并发异步 DMA 升级与实时读核/回收竞态的 RCU/代际栅栏协议**：`step()` 在调度主线程迭代间隙同步检查，不面对运行中动态升降精度引起的读者-写者-回收者三方竞态。
4. **零确定性计算或可审计回放能力**。

#### (8) 与我方对应方案（BitPlane-OS, B.1）的硬核逐维对照
- **对方碾压/领先我们的地方**：
  1. **真实生产级推理引擎全链路评测与长上下文规模**：vAttention 完整接入 vLLM + FA2/FA3/FlashInfer，在真实 A100/H100 上跑通 192K 上下文、Yi-34B、512 请求在线泊松到达轨迹，并深度改造了 64 KB NVIDIA UVM 驱动；我方 `BitPlane-OS` 仅用 stock 2 MiB CUDA VMM，30B/70B VMM 回收为合成显存微基准，KV 弹性池仅测物理回收速度未接端到端长上下文注意力精度，且未接入 vLLM/SGLang 真实多租户在线调度流。
- **我方领先或具备真实增量的地方**：
  1. **作用于权重位平面的零拷贝精度降级驱逐**：vAttention 用 VMM 给 KV 做按需分配；我方用 VMM 对齐 `VA_P0/P1/P2`，在 KV 暴涨压力下 `cuMemUnmap`/`cuMemRelease` 物理回收 49.6%–66.3% 线性权重显存（实测 Qwen3-4B 2.07 ms，合成 70B-TP2 16.38 ms，0 临时 scratch）且保持 `P0` 持续在线服务。
  2. **显式三方并发安全状态机（Epoch-RCU + generation fencing）**：在并发后台 DMA 升级与实时推理下完成 10/10 过期回调拦截（0.68 ms RCU quiesce）。
  3. **打通磁盘 CoW 位平面前缀冷启（`BitPlane-FS`）与跨 TP 确定性 `Q32 int64` 运行时**：vAttention 均未涉及。
- **本质重叠**：二者同以 CUDA VMM 解耦 GPU 虚拟地址与物理 HBM 页来管理 LLM 显存；“用 CUDA VMM 做 LLM 弹性显存管理”本身已被 GMLake (ASPLOS ’24) 与 vAttention (ASPLOS ’25) 充分确立（**P**）。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正建议与方向 A 启示
- **判定修正建议**：`B.1` 当前判定为 **`P`**，精读 vAttention 后**确认 `P` 准确无误**（在单 VMM 机制层已被 GMLake/vAttention 先行确立，具体是否保留“位平面 VMM 逐平面驱逐 + CoW 存储”窄组合增量需结合下述 Poppins/Tangram/Foundry 综合定性）。
- **对方向 A 启示**：vAttention 证明了 64 KB 细粒度 GPU 页在规则张量访存下几乎零 TLB 惩罚（0.98×–1.02×）；下一代自研原生整数芯片的片上 MMU/位平面槽式内存控制器可直接把硬件页/槽粒度做到 4 KB–64 KB（消除 CUDA VMM 2 MiB 对齐对逐层精细驱逐的限制），同时原生硬件支持按位平面指针页表原子切换，省去软件层 `EpochRcuController` + 驱动 `ioctl` 往返开销。

---

### 5. `2612.15109` — Poppins (arXiv Dec 2026, 16 页，已读第 1–16 页全文)

**题录**：Tiancheng Hu, Zijing Xu, Yilong Luo, Jin Qin, Shijiao Yu, Junhao Hu, Yuzheng Wang, Xiangyun Deng, Yang Liu, Zhongzhe Hu, Tao Xie* (PKU / Tsinghua / ICT-CAS / HUST / SJTU / Huawei / Fudan), *"Poppins: Why Move So Many Bytes? Accelerating Serverless LLM Cold Starts with Lossless Compression"*, `arXiv:2612.15109v2 [cs.DC]` (10 Dec 2026), 16 pages (含附录 S1–S2).

#### (1) 核心问题与适用前提
- **核心问题**：在 Serverless 多模型推理中，预热 worker 与离线 KV/CUDA Graph 物化几乎消除了控制面冷启开销，使**权重加载占冷启总延迟高达 96%**（原生 vLLM 14B–72B 为 50%–79%，Fig. 2 p. 3），受限于 SSD / PCIe / RDMA 物理 I/O 带宽墙。
- **适用前提**：
  - 要求**位精确无损恢复原生浮点权重**（BF16/FP16/FP32/FP8）到 HBM 后再执行各层推理；
  - 检查点为只读静态资产（离线一次性压缩），部署于具备 NVMe SSD + GDS、大主机 DRAM、多卡 NVSwitch、多 400 Gbps RNIC (GDR) 的数据中心 GPU 集群。

#### (2) 数学原理、精确公式/定理与证明深度
- **证明深度**：无形式化定理证明；核心为浮点指数熵特征分析 + 原地零缓冲置换算法 + 集群解析延迟调度模型。
- **熵特征（Sec 2.2, p. 3）**：BF16 权重中 8-bit 指数熵仅 **2.7 bits**（rANS 可压 ~3×），而 1-bit 符号 + 7-bit 尾数熵高达 **7.9 bits**（不可压）。直接字节级 rANS 仅 1.22×，拆分平面仅压指数则稳定达 **1.48×**（覆盖 Mistral/Gemma/Qwen/Llama，Fig. 3a p. 3）。
- **Algorithm 1（p. 5，零缓冲原地分块位合并）**：将 HBM 目标片 `[E | R]` 划为 $2m$ 个 64 KiB 共享内存块；Pass 1 各线程块并行把 $(T[k], T[m+k])$ 读入共享内存合并为 2 个 BF16 块写回原槽（互不冲突）；Pass 2 按置换 $\pi(k)=2k, \pi(m+k)=2k+1$ 沿互不相交的块循环在共享内存内原地轮换，实现全合并 HBM 访问与 **0 字节额外 HBM scratch**。
- **集群解析调度目标（Sec 6, p. 7–8, Eq. 1）**：在候选 GPU 组 $V$ 与加载路径 $\pi\in\Pi(V)$ 上选择 $z_{V,\pi}\in\{0,1\}$，聚合有效带宽 $B_r(X)=\sum_{x\in X}b_{r,x}+\sum_{g\notin X}a_g b_{r,g}$；在被抢占实例剩余排空时间 $\tau_V=\max_{v\in V}\tau_v$ 内利用回收 KV 余量 $H_V$ 预加载 $w_{V,\pi}=\min(H_V, B(V,\pi)\tau_V, W_c)z_{V,\pi}$，最小化 $\sum_{V,\pi}(\tau_V z_{V,\pi} + t_{V,\pi})$（百节点集群求解 $<0.2\text{ ms}$）。

#### (3) 数值格式、编码、尺度与比特开销
- **4 KiB 对齐双平面无损检查点格式（Sec 4.1 & 7, p. 4, 8, Fig. 6）**：
  - 按执行序线性化所有权重张量（每张量 16 B 对齐），切成 32 MiB 统一 slice 条带化存多块 NVMe SSD；
  - 每片物理拆成两个 4 KiB 对齐 extent：压缩指数平面 `C`（含 4 KiB 对齐 256 项 `(offset, length)` 块索引头 + 256 个独立 64 KiB DietGPU rANS 压缩块）与未改动残差平面 `R`（16 MiB），外加 JSON manifest。
  - **多精度泛化（Sec 8.4, Fig. 13b p. 11–12）**：BF16（1 B E / 1 B R，1.48×）、FP32（1 B E / 3 B R）、FP16（高字节 E / 低字节 R）、FP8（成对抽 4+4 指数进 1 B E / 1 B R），四格式平均压缩比 **1.29×**、相对 SLLM 冷启提速 **1.53×**。
  - **零精度损失（100% 位精确原生权重）**，但加载入 HBM 后占用 **100% 原始权重显存**。

#### (4) 核心算法、在线/离线开销与复杂度
- **多级权重加载器（Sec 4）**：
  - *SSD (GDS)*：双平面解耦线程池——`R` 线程直写目标 HBM 片上半区，`C` 线程经 128 MiB 静态预注册暂存池（位于 VMM 池外，`<0.2%` HBM，避免 `cuFileBufRegister` 反复注册耗时数百 ms）读入并解压到下半区，两半乱序就绪即触发 Alg. 1 合并；
  - *Host DRAM*：利用全双工 PCIe 在 GDS 读盘同时异步 D2H 缓存压缩片（LRU 缓存容量提升 1.48×）；热唤醒用“拷贝流 + 高优先级解压恢复流 + 普通优先级 prefill 流”优先级解耦调度重叠逐层计算；空闲兄弟 GPU 通过 NVLink 聚合多条 PCIe 带宽；
  - *跨机 RDMA*：源 GPU 忙时直转对端主机压缩 DRAM（零在线压缩干扰）；源 GPU 闲时 NVLink 分发到兄弟 GPU 并行在线 rANS 压缩 + 多 RNIC GDR 传输绕过 Host Bridge 瓶颈（Fig. 7, p. 6）。
- **Fast Model Switcher（Sec 5, Fig. 8 p. 7）**：在 vLLM 块分配器上维护每 2 MiB VMM 页活跃块引用计数与基于历史 P95 输出长度的动态预留池；切换模型时把零引用 KV 页映射到新模型虚拟权重片的**非连续局部区间 `[C | 未映射空洞 | R]`** 以塞进更多压缩片，旧模型退场后映射空洞并就地解压合并。

#### (5) 硬件/内核/系统实现与真实吞吐延迟
- **代码与平台**：~4.8K C++ / ~2.4K CUDA / ~5.1K Python，集成 vLLM + DietGPU + NVIDIA GDS/GDR + CUDA Driver VMM + Ray。
- **集群规模**：5 节点 × 8× **H100 80 GiB = 40× H100**（NVSwitch, 双 Xeon 8457C, 1 TB DDR5, 512 GB pinned DRAM 缓存/机, PCIe Gen5×16, 4× 3.84 TB NVMe 理论带宽 28 GB/s, 两机配 8× 400 Gbps RDMA NIC）。
- **关键微基准实测**：
  - GPU rANS 解压吞吐（Fig. 3b, p. 3）：L40S / A100 / H100 / B200 达数百至 $>1,600\text{ GB/s}$，高出 I/O 带宽 1–2 个数量级。
  - **存储路径拆解（Table 2, p. 12, 14B 模型）**：Unaligned GDS 3.43 s (8.62 GB/s) | Unsplit rANS+GDS 2.25 s (13.14 GB/s) | Split-plane w/o dual-plane 1.89 s (15.61 GB/s) | Page-aligned Raw GDS 1.06 s (27.93 GB/s) | **Poppins 0.73 s（40.62 GB/s 有效带宽，突破 28 GB/s 物理 SSD 上限 1.45×！）**。

#### (6) 实验规模、模型、基准与精确量化结果
- **模型池与生产轨迹**：**34 个真实开源 BF16 LLM**（Table 1 & S1 p. 8, 16：14 个 7B–14B TP=1、10 个 24B–35B TP=2、10 个 49B–74B TP=4，共 2.30 TB 原始 $\to$ 1.56 TB 压缩）；两条真实生产轨迹 ServeGen（阿里云）与 Chatbot Arena（33K 对话）；对比 **vLLM、ServerlessLLM、BlitzScale (OSDI ’25)、Prism (OSDI ’26)**。
- **冷启延迟（Sec 8.2, Fig. 9 p. 9–10）**：
  - 本地 SSD：相对 SLLM 提速 **1.63×–1.80×**（均值 1.73×，有效带宽 41 GB/s），相对 vLLM **10.9×–42.7×**；
  - Host DRAM：均值快 **2.14×** (vLLM) / **1.89×** (SLLM) / **1.52×** (Prism)；8 卡 NVLink 聚合再提 2.76×，较 Prism w/ Agg. 快 **1.53×**；
  - 跨机 RDMA：较 BlitzScale 快 **1.45×**，多卡多 NIC 聚合再提 3.73×，较 BlitzScale w/ Agg. 快 **1.33×**；全层级均值 **1.59×**。
- **40-H100 端到端服务（Sec 8.3–8.4, Fig. 10–14 p. 10–12）**：
  - TTFT SLO 达成率最高提 **3.41×**（达 92.5% ServeGen / 92.0% Chatbot Arena vs 基线 $<76\%$），TPOT 最高提 **5.05×**，总吞吐最高提 **3.79×**（ServeGen 26.1K tok/s = 2.18× vs serverless / 30.4× vs vLLM；Chatbot Arena 2.77K tok/s = 2.51× / 34.6×）。
  - 集群 DRAM 命中率提至 **71.9%**，慢速 SSD 流量降 **2.24×**，GPU 加载停顿降 **1.69×**，FIFO 排队等待降 **3.20×**。

#### (7) 对方方案的已知局限与盲区
1. **不可前缀执行（受 1.48× 无损熵墙锁死）**：因尾数 7.9-bit 不可压，Poppins 必须将完整 `C` + `R`（约 67.6% BF16 字节）全部读入并无损解压后才能推理，无法像低位前缀那样只读 25%–35% 字节即吐出首个 token；在慢速网络文件系统（如 CephFS 0.3–0.6 GB/s）下提速上限被香农熵严格封死在 ~1.48×。
2. **不支持运行中模型自身权重 HBM 降级回收**：VMM 仅用于跨模型切换时复用空闲 KV 页预加载，一旦模型在服务中便占死 100% 原生 BF16 显存，无法在单模型突发 KV 暴涨时零拷贝卸载部分权重位平面腾出 50%–66% 显存。
3. **无 CoW 崩溃一致性提交 / Merkle 完整性审计 / 跨 TP 确定性执行**。

#### (8) 与我方对应方案（BitPlane-OS, B.1）的硬核逐维对照
- **对方碾压/领先我们的地方**：
  1. **系统工程规模与生产级评测全面碾压**：40× H100、34 个真实 7B–74B 模型、真实生产轨迹（ServeGen/Chatbot Arena）、GPUDirect Storage (40.62 GB/s)、GPUDirect RDMA、NVLink 带宽聚合、Ray 集群调度与 vLLM 深度集成；我方仅 1–4× H20、1–3 个 4B–8B 模型、`O_DIRECT` + `shm`（无 GDS/RDMA/集群调度器），30B/70B 仅合成显存微基准。
  2. **100% 无损原生精度与满速推理**：Poppins 零精度掉点且全速跑原生 vLLM；我方 Tier-1 冷启阶段 GSM8K 从 66% 跌至 56%（-10 pp），且 Tier-3 仍为 12-bit 有损（KL=0.0011），Fused Q32 延迟落后 cuBLAS 2.76×–56.0×。
  3. **静态解耦 I/O 缓冲 + VMM 局部片映射预加载（Fig. 8）+ 零缓冲原地合并（Alg. 1）** 工程细节极度精巧。
- **我方领先或具备真实结构差异的地方**：
  1. **前缀可执行突破 1.48× 无损熵墙**：我方冷启只读 `Plane 0`（线性字节 25.4%，整模型 32.6%–36.7%，I/O 缩减 2.72×–3.94×），在带宽受限的 4-shard CephFS 上实现 **3.37× TTFT 提速**（27.40→8.13 s）与 2.92× 完整 64-token 端到端提速，直接突破 Poppins 无法逾越的 1.48× 理论天花板。
  2. **单模型在线服务中的权重 HBM 逐平面零拷贝驱逐 + Epoch-RCU/代际栅栏**：Poppins 不能压缩在役模型 HBM，我方可在 2.07–16.38 ms 内释放 49.6%–66.3% 线性权重显存且维持 `P0` 持续服务。
  3. **CoW 崩溃一致性 + Merkle 审计 + Q32 跨 TP/CPU 逐比特确定性**。
- **本质重叠**：二者均采用“4 KiB 对齐分平面磁盘检查点 + JSON manifest + CUDA VMM 弹性页管理”来加速 LLM 冷启与显存管理（我方 OSDI 稿 Sec 7 已明确引用 `hu2026poppins`）。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正建议与方向 A 启示
- **判定修正建议**：**维持 `B.1 = P`**，并在表注中强化关键边界：Poppins 在“4 KiB 对齐分平面无损冷启 + VMM 切换 + GDS/RDMA 集群”维度以 40-H100 规模大幅领先；我方在 B.1 上唯一真实可辩护的差异化抓手是**“前缀可执行（突破 1.48× 熵墙）+ 在役模型逐平面 VMM 降级驱逐 + Epoch-RCU 并发栅栏 + 共享同一格式的 Q32 确定性线性核”**的统一抽象。
- **对方向 A 启示**：Poppins 的实验证明对 BF16/FP8 无损压缩最高只能做到 ~1.48×，且在 HBM 中仍需展开回 100% 位宽；下一代原生整数芯片若直接把 `Plane 0/1/2` 硬件化为原生执行格式（无需展开回 BF16），就能在**磁盘 I/O、主机 DRAM 缓存、HBM 驻留、片上访存四级同时获得 2.5×–4× 压缩红利**，这是无损浮点方案（Poppins/DFloat11/ZipServ）在信息论层面做不到的结构跃迁。

---

### 6. `2512.01357` — Tangram (arXiv Dec 2025, 13 页，已读第 1–13 页全文)

**题录**：Wenbin Zhu, Zhaoyan Shen, Zili Shao, Hongjun Dai, Feng Chen (山东大学 / CUHK / Indiana Univ.), *"Tangram: Accelerating Serverless LLM Loading through GPU Memory Reuse and Affinity"*, `arXiv:2512.01357v1 [cs.DC]` (1 Dec 2025), 13 pages.

#### (1) 核心问题与适用前提
- **核心问题**：即便叠加 SLLM 并行加载 + CRIU 上下文恢复（`SLLM-C`）+ Medusa 离线 profile（`SLLM-CM`），权重加载仍占 Serverless LLM 冷启 TTFT 高达 **72%**（Fig. 2, p. 1 & Sec 5.2 p. 9）。由于传统推理引擎以“独占 GPU + 预占全部剩余显存给 KV Cache”方式运行，而真实 KV 占用跨数据集波动达 **25×–137×**（Fig. 4b, p. 4），导致大量闲置显存被浪费，无法留存热门模型的张量。
- **适用前提**：
  - 依赖**多模型请求强时间局部性**与**显存存在可留存空间**（非高 batch 满载）；
  - 评测明确假设**主机 CPU 内存充足**（所有未命中张量直接从 CPU 内存加载，Sec 5.1 p. 9），**未测试冷磁盘 / 分布式文件系统 I/O**；单卡单模型（最大 20B，无 TP>1）。

#### (2) 数学原理、精确公式/定理与证明深度
- **证明深度**：无形式化定理证明（仅指出 MCMDKP 可由 0-1 背包归约得 NP-hard，Sec 3.2.2 p. 6）。
- **精确公式**：
  - **Eq. (1)（p. 5，多选多维背包 MCMDKP 模型）**：新张量集合 $T=\{t_1,\dots,t_N\}$（大小 $s_i$）、常驻非活跃张量 $T'=\{t'_1,\dots,t'_M\}$（大小 $s'_j$、驱逐代价 $c_j$、合并搬移代价 $m_j$），池容量 $S$，极小化 $\sum_{j=1}^M (c_j y_j + m_j z_j)$ 满足 $\sum s_i x_i \le S - \sum s'_j(1-y_j)$、$y_j+z_j\le 1$、$\sum x_i=N$。（注：Eq. 1 未写入空间连续性约束，连续布局交由 Alg. 1 启发式处理。）
  - **Eq. (2)（p. 6，张量驱逐代价）**：$c_j = p_m \cdot (s'_j / b_m) \cdot \alpha_m$（缺失概率 × 重载时间 × 时延敏感权重）。
  - **Eq. (3)（p. 8，亲和调度加载时间估计）**：$t_{\text{load}} = (S - S') / B$（$S'$ 为目标 GPU 上已驻留的可复用张量总字节）。

#### (3) 数值格式、编码、尺度与比特开销
- **零压缩 / 零量化 / 零位平面**：完整保留原始未压缩 FP16/BF16 模型张量；采用单一预分配 **`cudaMalloc` 统一显存池**（非 CUDA VMM），相邻张量按 8 MB 阈值合并拷贝。
- 元数据开销（Sec 5.7, p. 11）：Tensor Map 52 B/张量 + Region List 48 B/区间（总计 $<10^3$ 条目）；8 节点 RPC 状态查询耗时 16.3 ms。

#### (4) 核心算法、在线/离线开销与复杂度
- **张量级复用存储（Reuse Store, Sec 3.1 p. 4–5）**：以张量指纹索引哈希表，通过 **CUDA IPC API + `torch.from_blob`** 跨进程把复用显存句柄交给推理引擎。
- **两阶段加载启发式（Sec 3.2.2, Alg. 1 p. 6）**：
  - Stage 1（最小代价驱逐 MCE）：按 $c_j$ 升序贪心驱逐非活跃张量直至总空闲足够；
  - Stage 2（Partitioned-Gain Packing, PGP, Alg. 1）：从最坏情况 GlobalMerge 起步，递归尝试以常驻张量 $t'_p$ 为分割点切分子空间并用 Best-Fit Decreasing（`TryPacking`）装箱，将合并搬移开销削减 **93%**，CPU 求解耗时 $<1\text{ ms}$（Sec 5.4.1 p. 9, Fig. 10 p. 10）。（注：Alg. 1 第 21 行 `t'.size >= min(C1, C2)` 存在逻辑笔误，应为 `> max(C1, C2)`。）
- **按需 KV 分配（ElasticKV + E-Attention, Sec 3.3 p. 7）**：从同一 Unified Memory Pool 区域链表按需分配 KV 块（8/16/32 token/块），以 Free List + 批合并分摊开销；由于 KV 块与权重张量交错，扩展 PagedAttention 编写两个自定义 CUDA 内核（`reshape_and_cache_segment`、`segmented_attention`）配合额外 **Address Table（`PBN -> 物理地址`）**。
- **GPU 亲和调度器（Alg. 2, p. 8）**：遍历空闲 GPU 选择可复用张量最多、$(S-S')/B$ 最小的节点。

#### (5) 硬件/内核/系统实现与真实吞吐延迟
- **代码与环境**：基于 SLLM + vLLM + Ray，11,829 行 CPU + 725 行 CUDA；使用 `cudaMalloc` + `cudaMemcpy` + CUDA IPC（刻意避开 CUDA VMM）。
- **测试平台（Sec 5.1, p. 8）**：单机 1× **NVIDIA L40 (45 GB)** + Xeon 8480+ + 1 TB DDR4 + 7 TB SSD；多机 1 Controller + 8 Workers（每节点 1× **RTX 4090 24 GB** + 64 GB DDR4），CUDA 12.3 / PyTorch 2.5.0 / Ray 2.10.0。
- **推理吞吐开销（Table 1, p. 9 & Fig. 11b p. 10）**：按需 KV 分配使 decode 吞吐下降 **$<3.2\%$**（如 GPT-20B 223.06 vs 225.99 tok/s、Llama-8B 497.84 vs 507.82 tok/s）；BS=16 时 ODKV 归一化开销 $<0.041$，32 token/块时降至 `0.013`。

#### (6) 实验规模、模型、基准与精确量化结果
- **模型与负载**：8 个 1.3B–20B 模型（OPT-1.3B/6.7B/13B, Qwen-3B, Llama-3B/8B, Yi-9B, GPT-20B）；Azure Serverless 轨迹（Gamma 到达，L1–L4 局部性）+ ShareGPT/GSM8K/Alpaca/HumanEval；对比 SLLM / SLLM-C / SLLM-CM。
- **核心量化收益**：
  - 加载加速 **1.8×–6.2×**，总体 TTFT 降 **14%–60%**（摘要称 23%–55%，Sec 5.2 p. 9 正文为 14%–60%，Fig. 8 p. 10）；
  - `+ODKV` 将可复用显存提高 **2.3%–41%**（Fig. 11a p. 10），加载再提速 1.16×–2.6×（相对 `+Reuse`）与 1.9×–4×（相对 SLLM）；
  - 敏感性（Fig. 12a–b, p. 11）：当模型池 $>200\text{ GB}$ (BS=16) 时平均加载延迟保持在 SLLM 的 23%–56%；但 **BS=64 且低局部性 L1 时完全退化回 SLLM 基线（0 加速）**；
  - 8× RTX 4090 扩展（Fig. 13, p. 11）：P99 TTFT 较 SLLM-CM 降 **8%–54%**。

#### (7) 对方方案的已知局限与盲区
1. **对真正冷启动（首次加载 / 高切换 / BS=64）完全无效**：本质是“GPU 显存内张量暖缓存”；一旦显存无复用张量（Fig. 12a 最坏点），加载时间退化为 100% 原始 SLLM。
2. **无 CUDA VMM、无运行中模型显存降级、需物理搬移整理碎片**：基于静态 `cudaMalloc` 池，无法把释放的 HBM 归还给驱动/其他进程，也不能在当前运行模型 KV 暴涨时压缩其自身权重；PGP 仅减少而非消除碎片搬移拷贝。
3. **假设 CPU DRAM 无限、未测磁盘/CephFS、仅单卡模型（$\le 20\text{B}$，无 TP）**，且无 CoW 崩溃安全与确定性保障。

#### (8) 与我方对应方案（BitPlane-OS, B.1）的硬核逐维对照
- **对方领先我们的地方**：完整实现了多模型 GPU 亲和调度与跨模型张量缓存复用，并跑通 8 卡 Ray 集群 Azure 轨迹与 vLLM 引擎集成（decode 开销 $<3.2\%$）；我方无跨模型 GPU 亲和缓存调度器。
- **我方领先 / 逻辑独立的地方**：
  1. **真冷启字节削减**：我方无需 GPU 预留历史张量，直接从 NVMe/CephFS 仅读 `Plane 0`（25.4% 线性字节）即可启动推理（CephFS TTFT 3.37×），解决 Tangram 在冷态/高 BS 下失效的场景。
  2. **在役模型零拷贝 VMM 逐平面驱逐**：Tangram 仅能驱逐*非活跃*模型张量并靠 `cudaMemcpy` 搬移整理；我方用 CUDA VMM 对*运行中*模型实时卸载 `P1/P2`（释放 49.6%–66.3% 线性显存，0 scratch、0 数据搬移）并配 Epoch-RCU 并发栅栏。
  3. **CoW 磁盘格式 + Merkle 审计 + Q32 确定性执行**。
- **本质重叠**：**较弱（互补大于重叠）**。二者均以“打破独占预留、让权重与 KV 共享弹性显存”来降 TTFT，但 Tangram 走“未压缩张量暖缓存 + `cudaMalloc` 装箱 + 亲和调度”，我方走“渐进位平面前缀冷启 + CUDA VMM 逐平面降级”。二者完全可叠加（例如在 GPU 闲置区仅缓存冷模型的 `Plane 0`）。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正建议与方向 A 启示
- **判定修正建议**：**维持 `B.1 = P`**，但在表注中区分清楚：Tangram 并不覆盖位平面或 CUDA VMM 逐平面驱逐（它甚至不用 VMM，只用 `cudaMalloc` 缓存未压缩张量）；真正覆盖“弹性显存/冷启”主赛道的是 Poppins + Prism + vAttention + PagedWeight/DPS 组合。
- **对方向 A 启示**：在多模型 Serverless 场景下，Tangram 式“GPU 显存暖留存”与我方位平面正交结合可产生乘法收益——在剩余 HBM 里只留存非活跃模型的 `Plane 0`（占用仅为未压缩张量的 25.4%），即可将单卡可暖缓存的模型数提升 ~3.9×，冷唤醒瞬间零 I/O 启动再后台流式补齐 `P1/P2`。

---

### 7. `2604.06664` — Foundry (arXiv Apr 2026, 16 页，已读第 1–16 页全文)

**题录**：Xueshen Liu* (UMich), Yongji Wu*† (UC Berkeley), Yuncheng Yao (Duke), Danyang Zhuo (Duke), Ion Stoica (UC Berkeley), Z. Morley Mao (UMich), *"Foundry: Template-Based CUDA Graph Context Materialization for Fast LLM Serving Cold Start"*, `arXiv:2604.06664v1 [cs.DC]` (8 Apr 2026), 16 pages (含附录 A–B; 开源 `github.com/foundry-org/foundry`).

#### (1) 核心问题与适用前提
- **核心问题**：随着 RDMA 将权重加载压至 1–2 秒，**CUDA Graph 捕获与 `torch.compile` 初始化**成为弹性扩缩容与动态并行度热切换（DP/TP/EP）冷启动的主导瓶颈——Qwen3-14B (2×H200) 捕获耗时 29.4 s（占 49.9 s 总初始化近 60%，Fig. 1 p. 2），Qwen3-235B-A22B (EP8) 初始化高达 **650 s（约 10 分钟）**（Fig. 7 p. 9）。现有图物化方案（Medusa）依赖脆弱的逐内核指针补丁，遇到 Hopper/Blackwell 新版 cuBLAS 1,720 字节不透明参数结构体（Appendix B, p. 16）及混合 Dense+MoE 架构即告失效；NVIDIA `cuda-checkpoint` + CRIU 镜像庞大、不支持多卡 IPC（如 DeepEP）且无法保留并行度热切换时的在途请求状态。
- **适用前提**：
  - **显式排除权重加载时间**（Sec 6.2.1 p. 9 明确略去权重加载，仅测引擎与图初始化）；
  - 面向 PD 分离架构的 **Decode 实例**，要求 **KV Cache 大小预先固定**以保证内存布局一致（Sec 5.4 p. 8），仅支持 SPMD 并行（DP/TP/EP，**不支持流水线并行 PP**，Sec 4.2.2 p. 7）。

#### (2) 数学原理、精确公式/定理与证明深度
- **证明深度**：**无形式化定理或证明**，核心为系统级执行上下文不变量与 CUDA 驱动层拦截设计：
  1. **确定性单调 VMM 地址布局（Sec 4.1.1, p. 5–6）**：通过 `LD_PRELOAD` 拦截 CUDA 内存分配并重定向至固定基址的 VMM 连续单调递增区间；SAVE 阶段记录捕获窗口内瞬态中间缓冲区分配并在 LOAD 重放（说明仅关 ASLR 不够），LOAD 阶段按 SAVE 末偏移一次 VMM 预映射整段区域，将后续权重/KV/缓冲分配降为纳秒级指针递增（pointer bump），使不透明 1,720 B cuBLAS 结构体内的内嵌设备指针无需任何修补即天然有效。
  2. **Rank 内拓扑等价模板化（Sec 4.2.1, p. 6–7）**：512 个 batch size（BS 1–512）的 CUDA Graph 仅坍缩为 **12–25 个唯一拓扑**（95%–98% 靠 `cuGraphExecUpdate` 就地更新节点参数，Fig. 11 p. 10）；规避了多线程并行建图的 CUDA 驱动锁争抢（Appendix A Table 2 p. 15 实测 1→8 线程建 80 图总耗时反从 28.52 ms 增至 37.54 ms，单次 `AddNode` 延迟从 0.70 µs 涨至 7.31 µs）。
  3. **跨 Rank SPMD 模板共享（Sec 4.2.2, p. 7）**：单卡离线 SAVE 通过 NCCL/NVSHMEM stub 模拟通信，LOAD 时为各 rank 替换真实通信内核句柄与 rank ID，离线算力与归档体积随集群规模缩减 $P\times$（如 64 卡缩 64×）。

#### (3) 数值格式、编码、尺度与比特开销
- **模型精度无关**（评测覆盖 **BF16 与 FP8**，支持 DeepGEMM/DeepEP）；本身不做任何权重压缩、量化或磁盘权重格式创新。
- 二进制序列化图元数据（512 图解析 $<100\text{ ms}$，相比 JSON 秒级大幅加速，Sec 5.3 p. 8）+ 预链接 `cubin` 内核二进制 + `(module_hash, mangled_name)` 目录。
- **归档体积（Table 1, p. 12）**：Llama3-8B DP1 **976 MB**（vs `cuda-checkpoint` 3.9 GB）、Gemma3-12B DP1 **1.3 GB**（vs 6.6 GB）、Qwen3-14B DP1 **1.1 GB**（vs 3.7 GB，小 3.4×，总体小 4–5×）、**Qwen3-235B-A22B EP8 仅 2.2 GB**（其中内核二进制 1.4 GB、图元数据 0.8 GB，跨 rank 共享）。

#### (4) 核心算法、在线/离线开销与复杂度
- **SAVE（单卡离线一次）**：执行一次标准 warmup 与图捕获，`LD_PRELOAD` 钩子记录分配偏移、拦截 `cuModuleLoad`/`cuLibraryLoad` 提取内存中 `cubin` 并预链接可重定位代码段、检测 NVSHMEM 模块标记 `nvshmemx_cumodule_init`，按拓扑键归组并序列化为二进制归档。
- **LOAD（在线每 rank 独立）**：一次 VMM 预映射至末偏移 $\to$ 重载 `cubin` 二进制 $\to$ 主线程顺序构建 12–25 个模板图，同时多线程 CPU 并行准备其余 ~490 个图的参数集（无驱动争抢），且全过程与前台权重/KV 加载**异步并行**；推理命中非模板 BS 时执行一次 `cuGraphExecUpdate`（0.98–2.89 ms，较 `cuGraphInstantiate` 的 31.1–69.5 ms 快 **24×–32×**，较流捕获 59.7–198.6 ms 快数十倍，Fig. 10 p. 10）。

#### (5) 硬件/内核/系统实现与真实吞吐延迟
- **代码与环境**：~10K C++（`LD_PRELOAD` 驱动钩子 + PyTorch C++ 图扩展）+ ~2K Python，集成 **vLLM v0.11.2**、PyTorch 2.9、CUDA 13.1 (Driver 590.48)、NVSHMEM 3.3.24、DeepEP、DeepGEMM。
- **平台**：DGX **8× H200** (141 GB HBM/卡, Xeon 8480C, 2 TB RAM) + **8× B200** (Xeon 8570)，全 NVLink + 本地 NVMe。
- **冷启初始化延迟（Fig. 7–8, p. 9）**：
  - Dense (H200)：Qwen3-14B DP1–DP8 **36–48 s $\to$ 1.7–1.8 s**（-95%–96%）；Llama3-8B **28 s $\to$ 1.3 s**（-95%）；Gemma3-12B **45 s $\to$ 2.0 s**（-95%）；Qwen3-32B **59.4 s $\to$ 2.3 s**；
  - MoE BF16 (H200)：Qwen3-30B-A3B EP2–EP8 **112–154 s $\to$ 2.7–2.8 s**（-97%–98%）；**Qwen3-235B-A22B EP8：650 s $\to$ 3.9 s（-99%！）**（甚至远快于不开图的 eager 模式 62 s）；
  - MoE FP8 (H200)：Qwen3-30B-A3B **72–83 s $\to$ 2.8–2.9 s**（-96%）；Qwen3-235B-A22B **136–146 s $\to$ 3.5 s**（-97%）；
  - 对比 `cuda-checkpoint`（单卡，Fig. 8）：Foundry 1.3–2.3 s vs `cuda-checkpoint` 5.7–6.1 s（快 **2.6×–4.4×**）。

#### (6) 实验规模、模型、基准与精确量化结果
- 6 个主流模型（Llama3-8B、Gemma3-12B、Qwen3-14B、Qwen3-32B、Qwen3-30B-A3B、Qwen3-235B-A22B），覆盖 BF16/FP8、DP1–8/EP2–8、512 张图（BS 1–512）、**H200 与 B200 双代硬件**。
- **零 TPOT 退化（Fig. 9, p. 10）**：在 H200 与 B200 上 BS 16–512 全区间 TPOT 曲线与原生 vLLM 捕获图完全重合，生成 token 逐字一致。

#### (7) 对方方案的已知局限与盲区
1. **不优化权重加载、不压缩权重、不支持动态显存弹性回收**：评测刻意略去权重 I/O 时间；且为维持确定性指针布局**必须预先固定 KV Cache 容量与单调递增内存布局**（Sec 5.4），与运行中动态收缩/重映射权重显存存在架构张力。
2. **不支持流水线并行 PP**，且归档强绑定具体 GPU 架构 / CUDA 驱动 / 并行配置（跨代或换并行需重新单卡 SAVE）。
3. **无磁盘 CoW 崩溃一致性 / Merkle 审计 / 跨 TP 浮点数值确定性**：仅保证同配置下与原版 vLLM 行为一致，不解决 batch/TP/跨硬件浮点累加漂移。

#### (8) 与我方对应方案（BitPlane-OS, B.1）的硬核逐维对照
- **对方碾压/领先我们的地方**：
  1. **攻克大规模引擎/图冷启主矛盾（最高 650 s $\to$ 3.9 s，235B MoE，8×H200/B200）**：我方 `BitPlane-OS` Sec 6 评测显式假设 CUDA 上下文与内核已预热（承认引擎冷启编译正交），而 Foundry 在 235B MoE + DeepEP + DeepGEMM 上彻底解决了该 30–650 s 级瓶颈。
  2. **`LD_PRELOAD` VMM 确定性地址分配 + 预链接 `cubin` 恢复** 实现了真正的库无关（library-agnostic）上下文物化。
- **我方领先 / 完全正交的地方**：
  1. **磁盘前缀可执行权重存储 (`BitPlane-FS` CoW + Merkle) + 在役逐平面 VMM 权重回收 (49.6%–66.3% HBM) + Epoch-RCU 并发栅栏 + Q32 跨 TP/CPU 确定性数学**：Foundry 既不减权重 I/O 字节、也不做 HBM 降级回收、更无数值确定性。
- **本质重叠**：**几乎为零（高度互补）**！二者虽都调用 CUDA VMM，但目标截然相反：Foundry 用 VMM **锁定静态单调虚拟布局**以保住 CUDA Graph 指针不失效；`BitPlane-OS` 用 VMM **动态解绑/释放 `VA_P1/P2` 物理页**以腾出 HBM。值得一提的是，因我方 `VA_P0/P1/P2` 虚拟基址稳定不变，理论上可与 Foundry 的确定性布局框架叠加组合。

#### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正建议与方向 A 启示
- **判定修正建议**：**维持 `B.1 = P`**，同时建议修正 `CLAIMS_VS_PRIOR_ART.md` 的 `B.1` 先驱归类说明：在 4 篇被列先驱中，**真正直接重叠的是 `vAttention`（VMM 显存管理）与 `Poppins`（4 KiB 分平面冷启 + VMM 预加载）**，外加我方 OSDI 稿 Sec 7 自引的 `PagedWeight` / `DPS` / `Prism`；而 **`Tangram`（非 VMM 张量暖缓存）与 `Foundry`（CUDA Graph 上下文物化、略去权重加载）实为正交/互补组件**，不应笼统混为一谈。
- **对方向 A 启示**：在真集群冷启中，“权重 I/O（BitPlane-FS / Poppins）”与“执行图与内核初始化（Foundry）”缺一不可。若我方为下一代原生整数芯片设计系统栈，应将 **确定性固定基址 VMM 槽位（Foundry 思路）** 与 **按平面物理页热插拔（BitPlane-OS 思路）** 统一：对每个 `Tier ∈ {1,2,3}` 预物化少量共享拓扑的执行图模板，既享有 `Plane 0` 极速前缀启动，又消除 512 组图捕获的分钟级开销。

---

## 三、全单元横向对比总表（我方方案 + 7 篇精读先驱 × 核心维度）

| 方案 / 文献 | 目标域与核心问题 | 数学/形式化深度 | 数值格式与压缩/存储形态 | 核心算法与系统机制 | 真实实现与硬件规模 | 精确代表性量化结果 | 关键局限 / 盲区 | 与我方关系定位 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **我方 `BitPlane-VR` (A.8)** | 双目注视点 3DGS 表示 + 突发丢包无线 UEP + 定点物理 | Prop. 1（含重建支集外扩 FP16 双目包围球覆盖 + MSE/CR）、Lemma 1（随时调度）、Prop. 2（Q24/Q32 无溢出界） | 单副本 slice-major Radix-16 `Hybrid-RHT` + 自包含 `Base P0+`（Dir+P0+Geo8）+ `P1-` + `P2` | 离心率分层 4/8/12b；`GF(256)` Cauchy MDS 平面级 UEP；Q24/Q32 整数物理 | CPU 精确 EWA + 1×H20 未融合 PyTorch 原型 + x86/H20 物理验证 | 65K 512² F-PSNR 34.00/34.19 dB @ 4.93–4.96× vs FP32；1.05M 活跃载荷 39.54 MB (6.26×)，孤立解码 4.53 ms p99；UEP 30–35% 丢包冻结降 11.6–18.6×；物理 10K tick 0 bit 差 | **未融合 E2E 121.4 ms 慢于 FP16 (117.8 ms)**；无眼动检测、无真 HMD/真场景 (T&T/Mip-NeRF360)、无用户研究、无线为仿真 | 主张 `A.8`（**维持 `P / U`**） |
| **`2507.04147` A3FR** (ICS ’25) | 3DGS 眼动注视点渲染的 CPU 眼动–GPU 渲染并行流水 | 无严格证明；Eq. (1)–(5) 圆包含与期望误差半径 | 原始未压缩 FP32 3DGS + 中间投影/排序缓冲常驻显存 | 6 层早退 `A3FR-ViT` 卸载 CPU + 异步增量渲染 + SIR + 4 级 $2\times 2$ AMR | 原生修改 CUDA 3DGS 光栅化器（$32\times 32$ tile, 4 CG）；Xeon + T4 / 降频模拟 Orin NX + Quest Pro 用户研究 | 4 真实场景 720p–1440p：T4 1080p 17–23 ms，模拟 Orin NX 38–55 ms（最高 ~2× vs FRR）；Quest Pro 2IFC ($n=8$) 49.4%±8.2% | 无 3DGS 压缩、仅单目、无客观 PSNR/SSIM、仅注视阶段（无最坏覆盖界）、远未达 90–120 Hz 双目 | A.8 像素采样与眼动流水先驱（**互补大于重叠**） |
| **`2509.11807` EyeNexus** (arXiv ’25) | 无线云 VR 游戏的眼动自适应码率与空间压缩 | 无定理；Eq. (1)–(6) AADT 变形 + 高斯宏块 QO + 延迟梯度 AIMD | H.264 8-bit 无限 GOP + NVENC `CONSTQP` Emphasis Map（2D 像素视频流） | 200 Hz OpenXR 眼动上行 + HLSL FSC + Rust AIMD 调 $C$ + MediaCodec 解码 + GLSL FSD | ALVR + SteamVR + RTX 4090 + 真实 Wi-Fi/5G + **Meta Quest Pro / Quest 3** | MTP 均值 69 ms（5G 降最高 70.9% vs CGFVE）；EW-PSNR 36.2–37.3 dB；$n=14$ IRB 用户研究晕动症 1.00 ($p<0.005$) | 无 FEC/UEP（无限 GOP 惧突发丢包）、MTP 69–90 ms (72 Hz)、仅 2D 视频非 3DGS、过滤 $<10\text{ Mb/s}$ | A.8 无线眼动 VR 强工程先驱（2D 视频层 vs 我方 3DGS 位平面层） |
| **`2412.10456` FovealNet** (IEEE VIS ’25) | 压低眼动 DNN 长尾 P95 误差以缩减 TFR 注视半径 | 无定理；Eq. (1)–(5) LogSumExp 平滑极大值 + 延迟映射 $U(\cdot)$ | 标准 FP32 8 层 ViT（1.06–2.80 GFLOPs），无量化/场景表示 | 瞳孔 LCC 裁剪（去 >64.8% 像素）+ 注意力 token 剪枝 + 3–8 层多分辨率早退 | RTX 4090D 训练 + **GPGPU-sim 仿真 Adreno 650** + 离线相加渲染延迟 | OpenEDS2020 P95 误差 $8.21^\circ\to 2.31^\circ$；MS-COCO FovVideoVDP JND 0.07 vs 0.5/1.5；仿真总延迟 10.2–10.4 ms ($\ge 1.42\times$) | 非真机集成、用 MS-COCO 2D 模糊测画质、$N\ge 150$ 溢出 `Inf`、无 3DGS/无线/用户研究 | 严格上游眼动前端（**暴露我方缺失 $\Delta\theta_{P95}$ 裕量**） |
| **我方 `BitPlane-OS` (B.1)** | LLM 前缀冷启 CoW 存储 + 逐平面 VMM 驱逐 + 跨 TP 确定性线性核 | Thm. 1（全局预 NCCL 无溢出界）、Thm. 2（批/组对齐 TP/跨硬件阿贝尔不变性） | 4 KiB 对齐无洞双射 12-bit Radix-16（`P0/P1/P2`）+ `E5M3-Ceil` + `H128` | CoW+Merkle `BitPlane-FS`；多进程 `shm` 后台流式升级；Epoch-RCU + 代际栅栏 VMM 驱逐；`Q32 int64` GEMM | 1–4× NVIDIA H20 + NVMe + 4-shard CephFS + x86 CPU 回放 | Qwen3-4B 冷启 TTFT NVMe 0.91 s (5.83× vs HF)、CephFS 8.13 s (3.37× vs BF16, 64-tok E2E 2.92×)；升级 p99 363 ms；VMM 回收 66.3% 线性 HBM 2.07–16.38 ms (10/10 栅栏)；TP=4 / CPU 回放 0 失配 | 无 GDS/RDMA/集群调度；4B–8B 实测（30B/70B VMM 为合成）；T1 冷启 GSM8K -10 pp；Fused Q32 慢于 cuBLAS 2.76–56×；缺注意力确定性 | 主张 `B.1`（**维持 `P`**） |
| **`2405.04437` vAttention** (ASPLOS ’25) | 保留 KV Cache 虚拟连续性的动态 GPU 物理页管理（替代 PagedAttention） | 无定理；$2N$ 虚拟缓冲与页组需求计数 | 标准 FP16/BF16 KV Cache，无量化/权重管理 | CUDA VMM + 魔改开源 NVIDIA UVM 驱动（64–256 KB 页）+ 异步重叠/延迟回收/预分配 | vLLM v0.2.7 + FA2/FA3/FlashInfer；1–2× A100 80 GB & 1–2× H100 | 192K prefill 提速 1.24–1.36×；decode 较 vLLM 快 1.53–1.99×；离线长上下文 1.13–1.23×；H100 FA3 零改动 1.26–1.50×；64 KB 提 BS 1.21–1.28× | 仅限 KV Cache，不涉权重/冷启/精度驱逐；强依赖修改内核 UVM 驱动 (`CAP_SYS_ADMIN`)；无并发升级 RCU | B.1 的 CUDA VMM 范式直接先驱（KV 侧 vs 我方权重位平面侧） |
| **`2612.15109` Poppins** (arXiv Dec ’26) | 无损压缩突破 Serverless LLM 冷启 SSD/PCIe/RDMA 带宽墙 | 无定理；Alg. 1 原地零缓冲置换 + Eq. (1) 集群解析调度 | 4 KiB 对齐双平面无损（rANS 压指数 `C` + 原始尾数 `R`），BF16 1.48× / 4 格式均值 1.29× | 双平面 GDS + 128 MiB 静态 I/O 缓冲 + 零缓冲原地合并 + 压缩 DRAM/多卡 RDMA + VMM 零引用 KV 页局部预加载 | vLLM + DietGPU + GDS/GDR + Ray；**5×8 = 40× H100**，34 真实 7B–74B 模型 | 14B GDS 有效带宽 **40.62 GB/s**（超 28 GB/s 物理盘 1.45×）；冷启均值 1.59×（最高 42.7× vs vLLM）；TTFT/TPOT/吞吐最高 3.41×/5.05×/3.79× | **受 1.48× 熵墙限制不可前缀执行**；不能对运行中模型做权重 HBM 降级驱逐；无 CoW/确定性 | B.1 **最强直接竞争先驱**（工程规模碾压；我方凭前缀执行与在役降级差异化） |
| **`2512.01357` Tangram** (arXiv Dec ’25) | 利用 GPU 闲置显存跨模型张量复用与亲和调度降冷启 | 无定理；Eq. (1) MCMDKP + Eq. (2)–(3) 驱逐/亲和模型 | 未压缩原始 FP16/BF16 张量；静态 `cudaMalloc` 池（非 VMM） | Reuse Store + CUDA IPC + MCE 驱逐 + PGP 分区装箱（降合并 93%）+ ElasticKV/E-Attention + GPU 亲和调度 | SLLM + vLLM + Ray；1×L40 (45 GB) + 8×RTX 4090 (24 GB)，8 模型 (1.3B–20B) | 加载快 1.8–6.2×，TTFT 降 14–60%；ODKV 增复用空间 2.3–41%；8 卡 P99 TTFT 降 8–54%；decode 开销 <3.2% | 真冷启 / BS=64+L1 退化为 1.0× SLLM；无 VMM / 需拷贝整理；假定 CPU DRAM 充足、未测磁盘/TP | B.1 弱重叠/互补先驱（GPU 暖缓存可与我方 `Plane 0` 叠加） |
| **`2604.06664` Foundry** (arXiv Apr ’26) | 持久化 CUDA Graph 拓扑与执行上下文，消除分钟级图捕获冷启 | 无定理；单调确定性 VMM 地址 + 拓扑等价模板 + 单卡 SPMD 跨 rank 共享 | 模型格式无关（BF16/FP8）；二进制图元数据 (<100 ms 解析) + 预链接 `cubin`（0.98–2.2 GB） | `LD_PRELOAD` 重定向 VMM 单次预映射 + `cuModuleLoad` 二进制提取 + 12–25 模板 `cuGraphExecUpdate` (24–32×) + 通信 stub | vLLM v0.11.2 + DeepEP/DeepGEMM；**8×H200 & 8×B200**，6 模型至 **235B MoE** | Qwen3-235B-A22B EP8 初始化 **650 s $\to$ 3.9 s (-99%)**；Dense 降 95–96%；比 `cuda-checkpoint` 快 2.6–4.4× 且小 4–5×；TPOT 零损失 | **略去权重加载**、要求固定静态 KV 布局（不利动态弹性）、不支持 PP、无数值确定性 | B.1 正交/互补组件（解决引擎/图捕获冷启，与我方权重 I/O 互补） |

---

## 四、对 `CLAIMS_VS_PRIOR_ART.md` 判定的最终审计意见与方向 A 路线启示

### 1. 判定修正汇总（`verdict_revisions`）
- **`A.8`（BitPlane-VR）**：**维持 `P / U`（不升级、不降级）**，建议修订先驱列表与边界说明：
  1. 现有 3 篇中，**`EyeNexus` (2509.11807)** 与 **`A3FR` (2507.04147)** 分别在“无线眼动自适应 VR 传输（真实 Quest Pro + 5G）”和“3DGS 眼动并行渲染（真实 CUDA 光栅化器 + 4 真实场景）”维度大幅领先我方工程实证；
  2. **`FovealNet` (2412.10456)** 实为纯上游眼动追踪 ViT 前端（GPGPU-sim + MS-COCO），并不直接重叠我方下游 3DGS 位平面表示，但暴露了我方 Prop. 1 尚未将真实眼动 P95 误差 $\Delta\theta_{P95}$ 纳入离心率安全裕量的缺陷；
  3. 应在 `A.8` 先驱栏补齐更贴近 3DGS 表示与丢包的先驱（VRSplat、VR-Splatting、ProGS、Tao et al. 2026 packet-loss 3DGS），明确我方窄差异（单副本 `Hybrid-RHT` + `Base P0+` + 平面级 UEP）仍因缺少原生融合 CUDA 光栅化器与真实多视角数据集对标而处于 **`U`**。
- **`B.1`（BitPlane-OS / BitPlane-Store）**：**维持 `P`（不升级、不降级）**，建议修订先驱归类与精确边界：
  1. 现有 4 篇中，**`Poppins` (2612.15109)** 是最硬核的直接竞争先驱（同样做 4 KiB 对齐分平面磁盘检查点 + CUDA VMM 预加载，且达到 40×H100 / 34 模型 / 40.62 GB/s GDS 工业级规模），**`vAttention` (2405.04437)** 是 CUDA VMM 应用于 LLM 服务的核心先驱；
  2. **`Tangram` (2512.01357)**（静态 `cudaMalloc` 未压缩张量暖缓存）与 **`Foundry` (2604.06664)**（略去权重 I/O、专注 CUDA Graph 上下文物化）实为**正交互补先驱**而非直接机制重叠；
  3. 必须在 `B.1` 先驱栏补充我方 OSDI 稿 Sec 7 已引用的 **`PagedWeight`、`DPS`、`Prism` (OSDI ’26)**（直接覆盖“动态权重/位平面 HBM 回收”），同时如实记录我方相比 `Poppins` 的唯一真实物理边界差异：**前缀可执行打破 1.48× 无损熵墙（CephFS 3.37× TTFT）+ 在役模型零拷贝逐平面 VMM 回收 + Epoch-RCU/代际栅栏 + 同格式共享 Q32 跨 TP/CPU 确定性**。

### 2. 对方向 A（下一代原生整数芯片与理论发文）的可执行启示
1. **打破“无损熵墙”的硬件结构红利（来自 `Poppins` 对照）**：`Poppins` 用 40×H100 证明了浮点尾数 7.9-bit 不可压缩导致无损冷启理论上限被钉死在 ~1.48× 且 HBM 仍占 100% 位宽。下一代原生整数芯片应将 `Plane 0/1/2` 做成**硬件原生执行存储格式**（片上解包直接进整数 MMA，无需展开回 BF16），从而在磁盘、Host DRAM、HBM 驻留、片上带宽四级同步吃满 2.5×–4× 压缩红利，彻底避开无损浮点方案的信息论天花板。
2. **硬件细粒度页/槽与固定虚拟槽位合一（来自 `vAttention` + `Foundry` 对照）**：`vAttention` 证明 64 KB 页在规则张量访存下几乎零 TLB 惩罚（0.98×–1.02×），`Foundry` 证明固定单调虚拟基址可消除分钟级图捕获开销。自研位平面槽式内存控制器（关联 `C.2`）可直接提供 4 KB–64 KB 硬件页粒度 + 固定 `VA_P0/P1/P2` 基址槽位，使逐层精细驱逐无需 2 MiB 对齐浪费，且无需修改 OS 内核 UVM 驱动即可兼容静态执行图模板。
3. **VR 3DGS 与 LLM 跨领域收敛的真实工程底线（来自 `A3FR` + `EyeNexus` + `FovealNet` 对照）**：任何基于“软件未融合原型 + 合成数据”的硬件/系统叙事在顶会评审面前都会被真机系统（A3FR 原生 CUDA 光栅化器、EyeNexus 真 Quest Pro + 5G、Poppins 40×H100、Foundry 235B MoE）碾压。方向 A 论文必须优先打通原生硬件/内核融合路径（消除 BitPlane-VR 未融合 1,204 MB 峰值与 BitPlane-OS Fused Q32 相对 cuBLAS 的 2.8×–56× 差距），并将眼动 P95 尾部误差 $\Delta\theta_{P95}$ 与带宽自适应 UEP 闭环纳入形式化边界。
