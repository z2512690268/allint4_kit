# U09 学术精读审计报告：A.7 BitPlane-3DGS 渐进压缩 + Slab LoD vs LapisGS / PCGS / HAC / HAC++ / SCAR-GS

- **任务单元**：`U09_A.7_3DGS_Progressive`
- **对应主张编号**：`A.7`（`CLAIMS_VS_PRIOR_ART.md` 当前判定：`P / U`）
- **精读文献清单（全部 5 篇逐页全文读毕，零漏页）**：
  1. **LapisGS** (`arXiv:2408.14823v2`, 3DV 2025, 16 页，已读 1–16 页)
  2. **PCGS** (`arXiv:2503.08511v1`, AAAI 2026, 15 页，已读 1–15 页)
  3. **HAC** (`arXiv:2403.14530v3`, ECCV 2024, 27 页，已读 1–27 页)
  4. **HAC++** (`arXiv:2501.12255v4`, IEEE TPAMI 2025, 18 页，已读 1–18 页)
  5. **SCAR-GS** (`arXiv:2601.04348v2`, 2026, 16 页，已读 1–16 页)
- **我方对照基线核验**：
  - 稿件：`14_SIGGRAPH2027_BitPlane3DGS/paper/main.tex`（485 行全文核对）
  - 总表：`allint4-kit-repo/docs/prior_art/CLAIMS_VS_PRIOR_ART.md`（A.7 条目及口径核对）

---

## 零、我方 BitPlane-3DGS 当前实态快照（审计基线）

在逐篇对照前，先客观锁定 `main.tex` 的真实边界（避免对照漂移）：
- **定位**：免训练（training-free）、单流严格字节前缀渐进压缩 + 显存 Slab 管理的标准 59 通道 SH 3DGS 表示（236 B/G 原始 FP32，`.ply` 为 248 B/G）。
- **核心机制**：3D 10-bit Morton 排序分块（$G=128$）$\to$ 精确存储均值中心化（3 个 FP32 位置均值 + 56 个 FP16 属性均值）$\to$ 1-bit/通道 **Crest-Gated RHT-128**（仅当 $\|\Phi_b\tilde{x}\|_\infty < \|\tilde{x}\|_\infty$ 时旋转，stride-2 SplitMix64 确定性符号）$\to$ 上取整 FP16 共享尺度（可选定制 E8M0）$\to$ 3 个互不相交的 Radix-16 `INT4` 位平面 Arena（Plane 0/1/2）+ 4 段式序列化 + 位置通道提升至 8-bit（`Geo8`，+1.50 B/G）或 12-bit（`Geo12`，再 +1.50 B/G）。
- **精确码率**：`Stage-0 Base+Geo8` = **9.133 B/G**（25.84×，仅 DC 颜色）；`P0+Geo8` = **33.086 B/G**（7.13×）；`P0+1` = **61.086 B/G**（3.86×）；`P0+1+2` = **90.586 B/G**（2.61×）；外加 13 B/块常驻控制目录（0.102 B/G）与可选 FP16 XOR 无损补丁（+45.44 B/G）。
- **核心理论**：Theorem 1（变换域 $\ell_\infty$ 包络 $\kappa_{\mathrm{fp16}}=\frac{16}{15}(1+2^{-10})$、$\kappa_{\mathrm{e8m0}}=\frac{32}{15}$、Parseval $\ell_2$ 恒等式、$k$-稀疏与 Rademacher 界；并显式承认属性域 $\ell_\infty$ 有 $\sqrt{G}$ 放大与 $0.03125s$ 过冲）、Theorem 2（共享深度序下的 $\alpha$-合成紧致扰动引理，条件性成立，位置量化引起的深度换序不在其内）、Proposition 1（严格字节前缀包含 + 单块 $O(1)$ 零拷贝逻辑摘除）。
- **LoD 与 GPU 实测**：精确 6 平面视锥裁剪（Eq. 8）+ 量化膨胀 Minkowski 球（Eq. 7）+ 两遍 Arena 容量感知分配器（Algorithm 1）。在 NVIDIA H20（96 GB）上，2.10M 基元编码 **19.41 ms**、解码 **7.90 ms**、全量 50% 块 Algorithm 1 驱逐 **419 $\mu$s**（比匹配 50% 重编码快 3.99×）、物理压缩释放 **59.44 MB** 耗时 **1.09 ms**、pinned host 逐比特恢复耗时 **24.51 ms**。
- **硬伤（稿件 Section 5 已自承）**：
  1. **无真实公开数据集评测**：离线环境无 Mip-NeRF360 / Tanks&Temples / DeepBlending / BungeeNeRF 检查点，也无 AlexNet LPIPS 权重；仅测 4 个程序化场景（65K–1.05M，$512\times 512$）与 3 个极短 360 步 16K 基元 Adam 场景（$256\times 256$）；
  2. **无直接对标 SOTA 编解码器**：未直接评测官方 SPZ v4、HAC/HAC++、PCGS、LapisGS、SCAR-GS、MesonGS、FlexGaussian、PLEDGE；
  3. **无融合压缩光栅化核**：解码仍须展开为稠密 FP32 缓冲，1.05M/2.10M 基元峰值解码分配高达 **1.89 GB / 3.75 GB**；
  4. **无界宽块几何崩溃**：在稀疏 18 m 无界场景 `Trained-OutdoorFoliage`（$p_{95}$ 块径 22.99 m），`Geo8` 因近平面裁剪翻转导致 PSNR 崩至 **17.05 dB**（而 `SPZ-Inspired` 为 51.26 dB），开启 `Geo12` 也仅拉回至 33.31 dB（View 0 仍 18.48 dB）。

---

## 一、论文精读 1：LapisGS (`arXiv:2408.14823v2`, 3DV 2025)

**文献信息**：Yuang Shi, Géraldine Morin, Simone Gasparini, Wei Tsang Ooi (NUS, IRIT–Univ. Toulouse, IPAL), *LapisGS: Layered Progressive 3D Gaussian Splatting for Adaptive Streaming*, 10 Feb 2025, 全文 16 页（正文 p.1–8，参考文献 p.9–10，附录 p.11–16）。

### (1) 核心问题与适用前提
- **核心问题**：面向 XR 带宽自适应流式传输，构建一种可累积叠加（cumulative）的多分辨率 3DGS 分层表示，避免像空间树层次结构（Hierarchical 3DGS / Octree-GS）那样为每个 LOD 层独立存储互不共享的高斯副本（p.1–2, Fig. 1–2）。
- **适用前提**：
  - 必须**从多视角图像金字塔从头逐层训练**（training-coupled），无法免训练压缩已有 `.ply` 3DGS 模型；
  - 面向静态场景，预设固定离散分辨率阶梯（实验为 $8\times, 4\times, 2\times, 1\times$ 下采样共 $N+1=4$ 层，$L_0\dots L_3$，p.4–5）；
  - 假设带宽/设备适配主要靠**分辨率缩放 + 基元数量增减 + 不透明度插值**完成，而非属性比特精度压缩。

### (2) 数学原理、精确公式/定理与证明深度
- **无任何定理或数学证明**（纯启发式训练与系统工程框架），全文仅 4 个核心公式：
  - **Eq. (1)（p.4）多尺度图像金字塔**：$D_i = \{(V_m^i, X_m^i)\}_{m=1}^M$，$i\in\{0,\dots,N\}$。
  - **Eq. (2)（p.4）累积增强层表示**：
    $$G_i = G_0 + \sum_{k=1}^{i} \Delta G_k, \quad i \in \{1, 2, \dots, N\}$$
    训练第 $i$ 层 $\Delta G_i$ 时，**冻结**所有前置层 $\{G_0, \Delta G_1, \dots, \Delta G_{i-1}\}$ 的位置、尺度、旋转、SH 参数，**仅开放前置层的不透明度（opacity）继续优化**（p.4）。
  - **Eq. (3)（p.4）渲染损失**：
    $$\mathcal{L}_{\Delta G_i} = \lambda \sum_{m=1}^{M} \mathcal{L}_1(\hat{X}_m^i, X_m^i) + (1-\lambda)\sum_{m=1}^{M}\mathcal{L}_D(\hat{X}_m^i, X_m^i), \quad \lambda = 0.2$$
    （注意权重反置：普通 3DGS 是 $0.8\,\mathcal{L}_1 + 0.2\,\mathcal{L}_{\text{D-SSIM}}$，LapisGS 改为 $0.2\,\mathcal{L}_1 + 0.8\,\mathcal{L}_{\text{D-SSIM}}$ 以抑制低频早停与模糊，p.4）。
  - **Eq. (4)（p.5）连续层过渡插值**：给定目标分辨率 $r_t \in [r_i, r_{i+1})$，计算
    $$t(r_t) = \frac{r_t - r_i}{r_{i+1} - r_i}$$
    在相邻层 $L_i$ 与 $L_{i+1}$ 之间对每个 splat 的不透明度做逐 splat 线性插值，并推广到附录 Sec. 6（p.11, Fig. 8–9）的注视点/距离自适应连续渲染。

### (3) 数值格式、编码、尺度与比特开销
- **零量化、零熵编码、零位平面压缩**：直接基于官方 Inria 3DGS 代码库（p.5），每个高斯保持标准原始 FP32 59 属性（236 B/G 显存，248 B/G `.ply`）。
- **压缩机制**：仅靠（a）低分辨率基底层 $G_0$ 基元少、增强层 $\Delta G_i$ 增量复用，（b）不透明度动态衰减后用**占有图（Occupancy Map $O_i$）**剔除不透明度 $< 0.005$ 的冗余低层高斯（p.5）。
- **开销盲区**：每一层 $L_i$ 都需存储/传输该层对应的**更新后前置层不透明度向量**及**二值占有图 $O_i$**，但论文未给出任何精确字节分解或每基元比特开销；Fig. 1（p.1）给出单个示例绝对大小：Single-scale 3DGS = **103.8 MB**，Multiscale 4 个独立模型 = 10.08 / 21.83 / 50.85 / 103.8 MB，LapisGS = **10.08 ($L_0$) / 12.5 ($L_1$) / 26.0 ($L_2$) / 59.9 MB ($L_3$)**——即全分辨率 $L_3$ 仅比原始未压缩 FP32 缩小 **1.73×**！

### (4) 核心算法、在线/离线开销与复杂度
- **离线训练**：4 个串联阶段（$L_0 \to L_1 \to L_2 \to L_3$），各阶段继承原始 3DGS 超参（p.5），在单卡 NVIDIA A100 上运行，但**全文未报告训练耗时**。
- **在线解码与渲染**：无需熵解码或反变换，按占有图掩码过滤高斯、按 Eq. (4) 线性插值不透明度后送入标准 3DGS 光栅化器。**全文未报告编码时间、解码时间、渲染 FPS 与 GPU 显存占用**。

### (5) 硬件/内核/系统实现
- 直接复用官方 Inria 3DGS CUDA/PyTorch 光栅化管线（p.5），无定制压缩 CUDA 核、无 Triton/RTL/VMM 内存池实现。
- 网络流式系统（DASH 动态传输）不在本文实现与评测范围内，推迟至后续论文 LTS（MMSys 2025, Ref. [30], p.8）。

### (6) 实验规模、模型、基准与精确量化结果
- **评测集**：共 19 个场景（p.5）= Synthetic Blender 8 个 + **Mip-NeRF360 仅 7 个**（由附录 Table 7 p.15 可证实：Treehill, Room, Bonsai, Counter, Kitchen, Flowers, Garden，**缺失 Bicycle 和 Stump**）+ Tanks&Temples 2 个 + DeepBlending 2 个。
- **对比基线**：仅对比自家三种非压缩变体（Single、Multiscale、Downsample），**未对比任何 3DGS 压缩或渐进压缩 SOTA**（如 LightGaussian、HAC、GoDe 等）。
- **评测口径审计（关键发现）**：
  - **完全省略 PSNR**（p.6 称 PSNR 对模糊不敏感）；
  - **$L_0/L_1/L_2$ 是在下采样 $8\times/4\times/2\times$ 的低分辨率 GT 上评测**，而非全分辨率 GT（因此 $L_0$ SSIM 反而高于 $L_3$）；
  - **非常规 $\Delta\text{Size}$ 百分比公式**：p.6 注明以**较小的新模型大小为分母** `(LapisGS - Multiscale)/LapisGS`，导致 Tables 1–4 出现 `-132.56%`、Table 7 出现 `-400.09%` 等视觉夸张数字（按标准相对缩减应为 $-57.0\%$ 与 $-80.0\%$）。
- **核心量化数据（Tables 1–4, p.6；Size 已按 Single=1.000 归一化）**：
  - **Synthetic Blender (Table 1)**：Single $L_3$ SSIM 0.969 / LPIPS 0.027 / Size 1.000；LapisGS $L_0$ 0.984 / 0.014 / 0.127，$L_1$ 0.981 / 0.015 / 0.141，$L_2$ 0.970 / 0.026 / 0.252，$L_3$ **0.970 / 0.044 / 0.430**（比 Single 缩 2.33×，但 LPIPS 恶化 +63%）。
  - **Mip-NeRF360 7 场景 (Table 2)**：Single $L_0$ 0.635 / 0.201 / 1.000，$L_3$ 0.918 / 0.124 / 1.000；LapisGS $L_0$ **0.957 / 0.052 / 0.239**（摘要宣称“SSIM 提升 50.71%、LPIPS 提升 286.53%、仅 23% 大小”即来源于此低分辨率 $L_0$ 对比：$(0.957-0.635)/0.635=50.71\%$，$(0.201-0.052)/0.052=286.54\%$），$L_3$ **0.925 / 0.161 / 0.568**（缩 1.76×，LPIPS 从 0.124 恶化至 0.161）。
  - **Tanks&Temples (Table 3)**：Single $L_3$ 0.923 / 0.106 / 1.000；LapisGS $L_3$ **0.916 / 0.163 / 0.608**（仅缩 1.64×，SSIM 降、LPIPS 大幅恶化）。
  - **DeepBlending (Table 4)**：Single $L_3$ 0.959 / 0.171 / 1.000；LapisGS $L_3$ **0.951 / 0.219 / 0.544**（缩 1.84×，SSIM 降、LPIPS 恶化）。
  - **Freeze 消融 (Table 5 p.7, Tables 6–9 p.15)**：冻结旧层不透明度会导致模型膨胀 2.2×–3.0×（按其公式 $\Delta\text{Size}$ 为 $-118.9\%$ 至 $-201.5\%$）；但在 Synthetic $L_3$（Table 6 p.15）中，LapisGS 在全部 8 个场景上的 LPIPS **反而劣于 Freeze**（$+6.74\%$ 至 $+108.65\%$）。

### (7) 对方方案的已知局限与盲区
1. **无任何属性比特压缩**：全分辨率仍占原始 FP32 的 43%–60.8%（压缩率仅 1.6×–2.3×），在真实带宽受限场景下文件依然高达数十至数百 MB；
2. **全分辨率感知质量退化**：4 个数据集的 $L_3$ LPIPS 全面劣于标准单尺度 3DGS；
3. **训练耦合 + 增补基元冗余**：必须 4 阶段重训，且每升级一层都需传输新增完整 FP32 高斯 + 新不透明度表，并非同构基元精度渐进；
4. **评测指标与系统数据严重缺口**：缺 PSNR、缺 Bicycle/Stump、缺训练/解码/FPS/VRAM 实测、低层评估仅测下采样分辨率。

### (8) 与我方 BitPlane-3DGS 的硬核逐维对照
- **对方领先我们的地方**：
  1. 在 19 个**真实公开数据集**（Synthetic Blender、Mip-NeRF360 7 景、T&T、DB）上完整跑通并报告了真实 AlexNet LPIPS 与端到端渲染视觉对比；
  2. **多分辨率抗锯齿与连续不透明度插值过渡**（Eq. 4）天然支持无 popping 连续 LOD 切换，而我方离散 Tier 0/1/2/3 的时间连续轨迹防跳变尚未实测验证；
  3. 渲染端直接运行官方原生 3DGS 光栅化器，无额外解码展开开销。
- **我方领先 / 真实窄增量**：
  1. **属性比特级渐进压缩**：我方 `Stage-0` 达 25.84×（9.13 B/G）、`P0+Geo8` 达 7.13×（33.09 B/G）、`P0+1+2` 达 2.61×（90.59 B/G，保真度超 FP16），压缩率与单流零基元复制特性远胜 LapisGS（1.6×–2.3× 且需增发新基元）；
  2. **严格免训练（19.4 ms 编码 2.10M）**：可直接压缩任意存量标准 3DGS `.ply`，无需 4 阶段重训；
  3. **可量化的 GPU 显存 Slab 原地驱逐与物理释放**：我方实测 $419\,\mu\text{s}$ 视锥驱逐 + $1.09\,\text{ms}$ 物理释放 59.44 MB，LapisGS 无显存池管理。
- **本质重叠**：二者均以“单一渐进流支持自适应流式传输与视点相关 LOD”为高层目标，但在机制上**逻辑独立、可解耦叠加**（LapisGS 做的是**基元数量/分辨率域**分层，BitPlane-3DGS 做的是**属性位平面精度域**分层；理论上可将 BitPlane 编码套在 LapisGS 的每层基元上）。

### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与方向 A 启示
- **判定修正**：LapisGS **并不覆盖**我方属性位平面压缩或免训练 Slab 驱逐（它甚至不是量化编解码器），因此 LapisGS 本身不是导致 A.7 降为 `P` 的主因；但它在真实公开集评测完整度上反衬出我方 `U`（缺真实场景验证）的硬伤。
- **方向 A 启示**：LapisGS 提示了一个高价值问题——**离散位平面 Tier 切换时的时间域视觉跳变（popping）**。在下一代整数光栅化/硬件 LoD 中，应把“不透明度/残差权重平滑插值”与“位平面 Slab 渐进加载”解耦结合，并直接在 Mip-NeRF360/T&T/DB 上与 LapisGS 做同字节预算全分辨率对照。

---

## 二、论文精读 2：PCGS (`arXiv:2503.08511v1`, AAAI 2026)

**文献信息**：Yihang Chen, Mengyao Li, Qianyi Wu, Weiyao Lin, Mehrtash Harandi, Jianfei Cai (SJTU, Monash, SHU), *PCGS: Progressive Compression of 3D Gaussian Splatting*, 11 Mar 2025, 全文 15 页（正文 p.1–8，参考文献 p.9–10，附录 p.11–15）。开源代码：`github.com/YihangChen-ee/PCGS`。

### (1) 核心问题与适用前提
- **核心问题**：解决 HAC/HAC++ 等单码率神经压缩方法必须为每个目标码率重新训练、不同码率比特流互不兼容无法复用的痛点（p.1, Fig. 1），提出**单次训练产出单一渐进比特流**的 3DGS 压缩框架，同时渐进提升锚点/高斯**数量（quantity）**与属性量化**精度（quality）**（p.2）。
- **适用前提**：
  - 强耦合于 **Scaffold-GS + HAC++** 架构（神经锚点 $x^a \in \mathbb{R}^3$、特征 $f^a \in \mathbb{R}^{D_a}$、尺度 $l \in \mathbb{R}^6$、偏移 $o \in \mathbb{R}^{3K}$、二值多分辨率哈希网格 $\mathcal{H}$ 与神经解码 MLP）；
  - 需**端到端重新训练 30k–40k 步**（单场景 14–94 分钟），**非免训练**，不能直接编码标准 SH 3DGS `.ply`；
  - 客户端须先下载并完整解码全局 Header（含全部有效锚点 GPCC 坐标、$\mathcal{H}$、MLPs、全部层掩码 $m^g$，p.7 & p.11），再逐级累加解码 $s=1,2,\dots,S$。

### (2) 数学原理、精确公式/定理与证明深度
- 无正式定理证明，但给出严谨的渐进掩码单调性与三进位平面（trit-plane）路径统一构造：
  - **Eq. (3)–(4)（p.4）单调非递减渐进掩码**：
    $$m_s^g = \mathbb{1}\!\left[\operatorname{Sig}\!\left(f_{\text{base}}^m + \sum_{l=1}^{s}\operatorname{Sfp}(f_l^m)\right) > \epsilon^m\right], \qquad \Delta m_s^a = m_s^a - m_{s-1}^a$$
    用 Softplus 保证掩码随层级 $s$ 严格单调非递减（通过 STE 反传），锚点掩码 $m_s^a$ 由其下属高斯是否至少存在一个有效高斯导出；$\Delta m_s^a=1$ 表示本层新激活锚点，否则为前层已解码锚点（待精化）或未激活。
  - **Eq. (5)–(6)（p.5）首次解码的均匀取整 + 高斯熵模型**：
    $$q_s, \mu_s, \sigma_s = \operatorname{MLP}(f^h, \lambda_s), \qquad p^G(\hat{f}_s) = \int_{\hat{f}_s - q_s/2}^{\hat{f}_s + q_s/2} \phi(x \mid \mu_s, \sigma_s)\,dx$$
    训练期加均匀噪声、测试期 $\operatorname{Round}(f, q_s)$。
  - **Eq. (7)–(8)（p.5）后续层三进位平面（Trit-Plane）精化 + 三项分布（Trinomial）熵模型**：
    已知前层重建值 $\hat{f}_{s-1}$ 与步长 $q_{s-1}$，真实值必落于 $[\hat{f}_{s-1}-q_{s-1}/2, \hat{f}_{s-1}+q_{s-1}/2)$，等分为三个子区间中点 $\{\hat{f}_s^c\}_{c=1,2,3} = \{\hat{f}_{s-1}-\frac{q_{s-1}}{3}, \hat{f}_{s-1}, \hat{f}_{s-1}+\frac{q_{s-1}}{3}\}$，取最近中点 $\hat{f}_s = \hat{f}_s^{u}$ 并更新 $q_s = q_{s-1}/3$；用 MLP 预测三项分布概率：
    $$p^T(\hat{f}_s) = p_s^u, \qquad \{p_s^c\}_{c=1,2,3} = \operatorname{MLP}(\hat{f}_{s-1}, f^h, \lambda_s)$$
  - **关键数学统一技巧（p.5–6, Fig. 3b）**：训练时锚点首次出现的层级不确定，理论上会形成下三角多路径组合；PCGS 巧妙将第 $s$ 层首次解码步长设为 $q_s = q_1 / 3^{s-1}$，由于每次三等分恰好对齐嵌套三进格点，**无论锚点在哪一层首次解码，其在第 $s$ 层的量化结果 $\hat{f}_s$ 完全等价于以 $q_s$ 直接取整**，从而把多路径坍缩为单路径，免去掩码加权枚举！
  - **Eq. (9)–(10)（p.6）增量熵损失与总损失**：
    $$b_s = m_s^a \Delta m_s^a \sum_{f\in\{f^a,l\}}\sum_{j=1}^{D_f}(-\log_2 p^G(\hat{f}_{s,j})) + m_s^a(1-\Delta m_s^a)\sum_{f\in\{f^a,l\}}\sum_{j=1}^{D_f}(-\log_2 p^T(\hat{f}_{s,j})) + \sum_{k=1}^{K}\Delta m_{s,k}^g\sum_{j=1}^{3}(-\log_2 p^G(\hat{o}_{s,3k+j}))$$
    $$\text{Loss} = \mathcal{L}_{\text{Scaffold}} + \lambda_s \frac{1}{N(D_a+6+3K)}(\mathcal{L}_{\text{entropy}} + \mathcal{L}_{\text{hash}})$$
    （注意：偏移 $o$ 仅增量增加数量，不做三进位平面精化，p.6；消融 Fig. 5 证实对 $o$ 做渐进量化反而损毁 R-D）。

### (3) 数值格式、编码、尺度与比特开销
- **比特流结构（p.7–8, Fig. 6, p.11）**：
  - **全局 Header**：全部有效锚点坐标 $x^a$（GPCC 统一无损压缩，不分层发送以保留跨锚点空间互信息）、二值哈希网格 $\mathcal{H}$（AE）、全部高斯级掩码 $m^g$（AE）、解码 MLPs（32-bit 原生，Synthetic-NeRF 上约 0.5 MB，p.11）。具体示例（Fig. 6 p.8）：Room Header **1.27 MB**（总 11.10 MB），Truck Header **1.31 MB**（总 10.90 MB），Amsterdam Header **2.60 MB**（总 27.74 MB）。
  - **Level $s=1$**：首层锚点属性 $f^a, l$ 与偏移 $o$（高斯分布算术编码，占比最大）。
  - **Level $s\ge 2$**：已有锚点的 $f^a, l$ 三进位残差（三项分布 AE，每通道 $\le \log_2 3 \approx 1.585$ 比特上界，经上下文预测后远低于 1.585 比特）+ 新激活锚点/高斯的 $f^a, l, o$（高斯分布 AE）。
- **压缩倍数与等效 B/G**：Mip-NeRF360 上原始 3DGS 为 750.9 MB（约 3.175M 高斯），PCGS 40k 从 **12.19 MB ($s=1$)** 渐进到 **25.34 MB ($s=4$)**——对应 **61.6× 到 29.6×** 压缩率，折合原始 3DGS 基元仅 **3.84–7.98 B/G**！

### (4) 核心算法、在线/离线开销与复杂度
- **离线训练（Tables I–VI, p.11–14）**：每步随机采样一个层级 $s$ 及对应 $\lambda_s$。
  - **40k 步训练耗时**：Mip-NeRF360 平均 **4,044 s（67.4 min）**（Bicycle 5,570 s，Garden 5,647 s）；BungeeNeRF **3,946 s（65.8 min）**；T&T **2,447 s（40.8 min）**；DeepBlending **2,214 s（36.9 min）**；Synthetic-NeRF **1,215 s（20.3 min）**。
  - **30k 步训练耗时（Table VI p.14）**：Mip-NeRF360 **2,704 s（45.1 min）**，BungeeNeRF **2,807 s**，T&T **1,675 s**，DB **1,670 s**，Synthetic **843 s**。
- **在线编解码耗时（Tables I–VI, p.11–14；增量计量）**：
  - **Mip-NeRF360 (40k, Table IV)**：$s=1$（含 Header）编码 **13.0 s**、解码 **20.5 s**（Bicycle 达 33.9 s！）；增量层 $s=2/3/4$ 编码 **2.4 / 2.5 / 2.8 s**、解码 **2.6 / 2.8 / 3.4 s**（四层累计解码 **29.3 s**）。
  - **BungeeNeRF (40k, Table III)**：$s=1$ 编码 **13.3 s**、解码 **19.0 s**；$s=2/3$ 增量解码 **2.9 / 3.9 s**。
  - **T&T / DB / Synthetic**：$s=1$ 解码分别为 **9.6 s / 4.9 s / 1.6 s**；增量层解码 **0.2–1.7 s**。

### (5) 硬件/内核/系统实现
- 基于 PyTorch + HAC++ 仓库实现（p.6），算术编码（AE）与 GPCC 几何编码运行于 CPU 串行路径（故解码长达 20–34 秒）。
- **未报告渲染 FPS 与运行时 GPU 显存**（继承 HAC++/Scaffold-GS，须完整解码当前层级全部锚点到显存并通过 MLP 推理产出高斯后再光栅化；无 GPU 融合位平面解码核，无视锥相关按块显存 Slab 驱逐）。

### (6) 实验规模、模型、基准与精确量化结果
覆盖 5 大真实/合成标准数据集（Mip-NeRF360 9 景、Tanks&Temples 2 景、DeepBlending 2 景、BungeeNeRF 6 景、Synthetic-NeRF 8 景，共 27 场景），对比 17 种基线（Table VII p.15）。
- **Mip-NeRF360 (Table IV 40k & Table VI 30k & Table VII)**：
  - 3DGS：27.46 dB / 0.812 / 0.222 / **750.9 MB**；Scaffold-GS：27.50 / 0.806 / 0.252 / **253.9 MB**；
  - GoDe（渐进基线，30k+30k）：27.07 (7.5 MB) $\to$ 27.75 (19.7 MB)，LPIPS 0.336 $\to$ 0.284；
  - **PCGS (40k, Table IV)**：$s=1$ **27.81 dB / 0.8079 / 0.2404 / 12.19 MB** $\to$ $s=2$ **27.93 / 0.8103 / 0.2377 / 16.14 MB** $\to$ $s=3$ **27.95 / 0.8109 / 0.2366 / 20.56 MB** $\to$ $s=4$ **27.96 / 0.8111 / 0.2361 / 25.34 MB**（注意 Table VII p.15 汇总行写 27.82/12.05 MB 和 27.96/24.74 MB，与 Table IV 有微小版本差异，审计中如实指出）。
  - **PCGS (30k, Table VI)**：27.69 (12.64 MB) $\to$ 27.81 (16.68 MB) $\to$ 27.83 (21.22 MB) $\to$ 27.83 (26.17 MB)，几乎追平单码率 SOTA HAC++（27.60 @ 8.34 MB $\to$ 27.82 @ 18.48 MB）与 HEMGS（60k/码率）。
- **Tanks&Temples (Table I 40k)**：3DGS 23.69 / 431.0 MB；PCGS **24.50 (5.67 MB) $\to$ 24.58 (7.52 MB) $\to$ 24.59 (9.87 MB)**（**43.7×–76.0× 压缩且 PSNR +0.90 dB**）。
- **DeepBlending (Table II 40k)**：3DGS 29.42 / 663.9 MB；PCGS **30.19 (3.26 MB) $\to$ 30.34 (4.35 MB) $\to$ 30.38 (5.81 MB)**（**114×–204× 压缩且 PSNR +0.96 dB**）。
- **BungeeNeRF (Table III 40k)**：3DGS 24.87 / 1616 MB；PCGS **26.89 (12.97 MB) $\to$ 27.10 (17.47 MB) $\to$ 27.15 (22.82 MB)**（**70.8×–124.6× 压缩且 PSNR +2.28 dB**）。
- **Synthetic-NeRF (Table V 40k)**：3DGS 33.80 / 68.46 MB；PCGS **33.21 (1.43 MB) $\to$ 33.68 (1.82 MB) $\to$ 33.77 (2.28 MB)**。
- **消融（Fig. 5 p.7）**：去渐进掩码（高码率停滞）、去渐进量化（码率跨度极窄）、三项改高斯概率（显著劣于三项分布）、直接 Round 替代三进精化（显著恶化）、叠加历史总码率/保真损失（均恶化）。

### (7) 对方方案的已知局限与盲区
1. **严重训练耦合与高训练成本**：单场景需 45–94 分钟训练（40k 步），无法免训练压缩已有 `.ply` 资产；
2. **首层解码极慢（20–34 秒）**：受限于串行 CPU 算术编码 + GPCC + MLP 上下文推断，无法做到毫秒级 TTFT 或交互式流式解码；
3. **有效渐进跨度偏窄、高保真天花板固定**：在 Mip-NeRF360 上 $s=1 \to s=4$ 仅提升 **+0.15 dB**（27.81 $\to$ 27.96 dB，见 Table IV），因为 $s=1$ 已打包全部锚点坐标 Header + 60–72% 锚点，缺乏类似我方 Stage-0 的超低延迟预览层，且受限于训练时预设的 3–4 个 $\lambda_s$，无法渐进逼近无损 FP16/FP32（60+ dB）；
4. **无视点相关空间随机访问与显存 Slab 驱逐**：全场景按全局层级串联熵编码，无法按视锥局部跳过或 $O(1)$ 卸下远景块的精细位平面释放显存；
5. **绑定 Scaffold-GS 架构**：不兼容标准 SH 3DGS 渲染管线。

### (8) 与我方 BitPlane-3DGS 的硬核逐维对照
- **对方碾压我们的地方**：
  1. **码率–失真（R-D）绝对统治力**：在 Mip-NeRF360/BungeeNeRF 等真实无界大场景上，PCGS 用 **12–25 MB**（等效 ~4–8 B/G）即超越原版 750–1,616 MB 3DGS 的 PSNR；我方哪怕只用 `P0+Geo8`（33.09 B/G）在 3.175M 基元上也要 **105 MB**（大 4×–8×），`P0+1+2` 高达 **288 MB**（大 11×–23×）；
  2. **三进位平面嵌套精化 + 上下文三项熵建模**直接证明了“渐进标量位平面精化”在 3DGS 中已存在高度成熟的顶会先驱；
  3. **27 个真实/标准公开场景完备评测**（含全部 PSNR/SSIM/LPIPS 与 17 种 SOTA 对比），我方目前为 0 真实公开场景。
- **我方领先 / 真实窄增量**：
  1. **免训练与毫秒级编解码（1,000× 级延迟优势）**：我方 2.10M 基元 GPU 编码 **19.4 ms**、解码 **7.9 ms**；PCGS 需 ~67 分钟训练 + **20–34 秒**解码；
  2. **定址无熵编码分块结构支持 $O(1)$ 视锥相关 GPU Slab 驱逐与物理显存释放**（$419\,\mu\text{s}$ + $1.09\,\text{ms}$ 释放 59.44 MB）；PCGS 为全局串行算术编码流，完全不具备分块随机访问和按视锥卸精度能力；
  3. **极宽保真动态范围与标准 3DGS 兼容性**：我方直接兼容原生 59 通道 SH `.ply`，从 9.13 B/G 粗预览一路无级精化至 61–79 dB（超越 FP16，甚至借 XOR 补丁逐比特还原 FP16），而 PCGS 无法突破 Scaffold-GS 的 ~28 dB 渲染天花板。
- **本质重叠**：二者在“单比特流零重复增量位/三进位平面精化”范式上**高度重叠**（Radix-16 4-bit 位平面 vs Radix-3 Trit-Plane），均利用粗糙层定位区间、精细层细分网格。

### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与方向 A 启示
- **判定修正**：PCGS 是决定 A.7 必须保持 **`P / U`** 的**第一号直接先驱**。建议在 A.7 备注中明确写清：“渐进标量位平面精化范式已被 PCGS（Trit-Plane + 增量熵编码）覆盖；我方真实窄增量仅限于**免训练标准 SH 3DGS 的定址固定步长位平面 + 峰度门控 RHT-128 + 视锥驱动 $O(1)$ GPU Slab 显存驱逐**，且尚未在真实公开数据集上与 PCGS/HAC++ 同台实测”。
- **方向 A 启示**：不要拿无熵编码的 BitPlane-3DGS 和 PCGS 硬拼静态文件 MB 大小（信息论上无上下文算术编码必然输 4×–10×），必须将叙事与硬件价值锚定在 **“微秒级随机访问 + GPU 显存带宽/容量实时弹性伸缩 + 免训练原生整数光栅化”**，同时若要兼顾网络线缆大小，可探索**块级独立轻熵编码（每 128-高斯块可独立并行 GPU 解码）**作为线缆层可选外壳。

---

## 三、论文精读 3：HAC (`arXiv:2403.14530v3`, ECCV 2024)

**文献信息**：Yihang Chen, Qianyi Wu, Weiyao Lin, Mehrtash Harandi, Jianfei Cai (SJTU & Monash), *HAC: Hash-grid Assisted Context for 3D Gaussian Splatting Compression*, 3 Jul 2024, 全文 27 页（正文 p.1–14，参考文献 p.15–17，附录 p.18–27）。

### (1) 核心问题与适用前提
- **核心问题**：3DGS 高斯（及 Scaffold-GS 锚点）在空间上稀疏无序，难以直接建立空间上下文模型以消除属性冗余；而紧凑多分辨率哈希网格 $\mathcal{H}$ 天然结构化，二者存在显著空间互信息。HAC 用二值哈希网格的插值特征作为**条件概率上下文**而非直接替换锚点特征（直接替换在 Synthetic-NeRF 上使 PSNR 从 33.41 跌至 32.85 dB 且降 FPS，Fig. 3 右 p.8），实现端到端率失真优化压缩（p.1–4, 8）。
- **适用前提**：绑定 Scaffold-GS 锚点框架（$D_a=50, K=10$，关闭 feature bank），单码率独立训练（每个 $\lambda_e$ 需单独重训 30k 步），非免训练、非渐进。

### (2) 数学原理、精确公式/定理与证明深度
- 无正式定理证明，核心为变分率失真与条件高斯熵模型（Eqs. 1–9, p.5–10）：
  - **Eq. (3)（p.7）联合概率分解**：
    $$p(\mathcal{A}, x^a, \mathcal{H}) = p(\mathcal{A} \mid x^a, \mathcal{H})\,p(x^a, \mathcal{H}) \approx p(\mathcal{A} \mid f^h)\,p(\mathcal{H}), \qquad f^h := \operatorname{Interp}(x^a, \mathcal{H})$$
  - **Eq. (4)–(5)（p.8）自适应量化模块（AQM）**：
    $$\hat{f}_i = \begin{cases} f_i + \mathcal{U}(-\tfrac{1}{2}, \tfrac{1}{2})\cdot q_i & \text{Training}\\ \operatorname{Round}(f_i / q_i)\cdot q_i & \text{Testing} \end{cases}, \qquad q_i = Q_0\,(1 + \operatorname{Tanh}(r_i)), \quad r_i = \operatorname{MLP}_q(f_i^h)$$
    步长 $q_i \in (0, 2Q_0)$，基步长 $Q_0 = (1, 0.001, 0.2)$ 分别对应 $f^a, l$（经 Sigmoid 后，fn.1 p.8）$, o$。
  - **Eq. (6)–(7)（p.9）条件高斯概率积分与属性熵损失**：
    $$\mu_i, \sigma_i = \operatorname{MLP}_c(f_i^h), \qquad p(\hat{f}_i) = \Phi_{\mu_i,\sigma_i}\!\left(\hat{f}_i + \frac{q_i}{2}\right) - \Phi_{\mu_i,\sigma_i}\!\left(\hat{f}_i - \frac{q_i}{2}\right)$$
    $$\mathcal{L}_{\text{entropy}} = \sum_{f\in\{f^a,l,o\}}\sum_{i=1}^{N}\sum_{j=1}^{D} \bigl(-\log_2 p(\hat{f}_{i,j})\bigr)$$
    （$\operatorname{MLP}_q$ 与 $\operatorname{MLP}_c$ 共享单个 3 层 ReLU MLP，p.5, 10）。
  - **Eq. (8)（p.9）二值哈希网格熵损失**：$\mathcal{H}$ 参数经 STE 二值化为 $\{-1,+1\}$，统计 $+1$ 频率 $h_f$：
    $$\mathcal{L}_{\text{hash}} = M_+ (-\log_2 h_f) + M_- (-\log_2(1-h_f))$$
  - **Eq. (9)（p.10）总损失**：
    $$\text{Loss} = \mathcal{L}_{\text{Scaffold}} + \lambda_e \frac{1}{N(D^a+6+3K)}(\mathcal{L}_{\text{entropy}} + \mathcal{L}_{\text{hash}}) + \lambda_m \mathcal{L}_m$$
    引入 Lee et al. [22] 可学习 STE 偏移掩码损失 $\mathcal{L}_m$（$\lambda_m=5\times 10^{-4}$），所有下属偏移皆被剪除时同步剪除整颗锚点；$\lambda_e \in [5\times 10^{-4}, 4\times 10^{-3}]$。

### (3) 数值格式、编码、尺度与比特开销
- **3D-2D 混合二值哈希网格 $\mathcal{H}$**（p.10）：12 层 3D（分辨率 16–512，表长上限 $2^{13}$）+ 4 层 2D 三平面（分辨率 128–1024，表长上限 $2^{15}$），特征维 $D_h=4$，1-bit 二值化再算术编码（实测仅占 **0.15 MB**）。
- **5 部分码流分解（BungeeNeRF $\lambda_e=4\times 10^{-3}$ 总 ~18.50 MB, p.12）**：
  - 锚点属性 $\mathcal{A}$（AE）：**14.90 MB**（$f^a$ 8.76 MB、$l$ 2.52 MB、$o$ 3.62 MB）；
  - 锚点坐标 $x^a$（**16-bit 未压缩原始存储**）：**2.77 MB**；
  - 偏移掩码（AE）：**0.52 MB**；MLPs（32-bit 原生）：**0.16 MB**；哈希网格 $\mathcal{H}$（AE）：**0.15 MB**。
- **每参数平均比特（Supp Table A, p.19）**：BungeeNeRF 上 $f^a$ **3.03 b**、$l$ **7.27 b**、$o$ **4.56 b**；Synthetic-NeRF 上 $f^a$ **1.33 b**、$l$ **3.58 b**、$o$ **3.76 b**。

### (4) 核心算法、在线/离线开销与复杂度
- **3 阶段训练调度（Supp Fig. A, p.18–19）**：0–3k 步纯 Scaffold-GS；3k–10k 步加 $Q_0$ 噪声（3k–4k 暂停锚点生长，4k–15k 恢复）；10k–30k 步锁定坐标范围并启用完整 HAC，**每步随机采样 5% 锚点计算熵损失**以控显存与加速训练（Supp A.2 p.19）。
- **实测开销（RTX 4090, Sec. 4.5 p.14）**：
  - **训练时间**：BungeeNeRF **27.6 min**（3DGS 38.2 min，Scaffold-GS 15.1 min，比 Scaffold-GS 慢 ~0.9×）；Synthetic-NeRF **9.0 min**（3DGS 3.4 min，Scaffold-GS 4.4 min）。
  - **编解码时间**：Synthetic-NeRF **0.87 s**；BungeeNeRF（$\lambda_e=4\times 10^{-3}$）**26.7 s**（**超过 90% 耗费在单线程 CPU 算术编码 AE**）。
  - **渲染速度**：解码后**直接丢弃哈希网格 $\mathcal{H}$**，零额外渲染开销；BungeeNeRF **283 FPS**（原版 3DGS 75 FPS，Scaffold-GS 232 FPS）；Synthetic-NeRF **341 FPS**（3DGS 401，Scaffold-GS 326）。

### (5) 硬件/内核/系统实现
- PyTorch + Scaffold-GS CUDA 光栅化器 + 单线程 CPU 算术编码（torchac 类实现）；无定制压缩渲染 CUDA 核、无并行 GPU 熵解码、无显存 Slab 管理。

### (6) 实验规模、模型、基准与精确量化结果
单张 RTX 4090 上评测 5 大公开数据集共 27 场景（Table 1 p.11，完整逐场景表见附录 Tables B–H p.20–26）：
- **Synthetic-NeRF (8 景)**：3DGS 33.80 / 0.970 / 0.031 / 68.46 MB $\to$ **HAC-low 33.24 / 1.18 MB，HAC-high 33.71 / 1.86 MB**（37×–58×）。
- **Mip-NeRF360 (9 景)**：3DGS 27.49 / 0.813 / 0.222 / 744.7 MB $\to$ **HAC-low 27.53 / 15.26 MB，HAC-high 27.77 / 21.87 MB**（Table C $\lambda_e=0.0005$ 达 **27.83 / 25.01 MB**，30×–49× 且超原版 PSNR）。
- **Tanks&Temples (2 景)**：3DGS 23.69 / 431.0 MB $\to$ **HAC-low 24.04 / 8.10 MB，HAC-high 24.40 / 11.24 MB**（38×–53×）。
- **DeepBlending (2 景)**：3DGS 29.42 / 663.9 MB $\to$ **HAC-low 29.98 / 4.35 MB，HAC-high 30.34 / 6.35 MB**（105×–153×）。
- **BungeeNeRF (6 景)**：3DGS 24.87 / 1616 MB $\to$ **HAC-low 26.48 / 18.49 MB，HAC-high 27.08 / 29.72 MB**（54×–87×）。
- **全集平均**：相比原版 3DGS **>75× 压缩**、相比 Scaffold-GS **>11× 压缩**，同时维持或超越保真度。

### (7) 对方方案的已知局限与盲区
1. **严格单码率、非渐进**：切换码率须重新训练 10–30 分钟并生成互不兼容的新文件；
2. **非免训练、绑定 Scaffold-GS**：无法直接压缩现有 `.ply` 3DGS 资产；
3. **锚点坐标 $x^a$ 未压缩**（16-bit 占 BungeeNeRF 总码流 15%），且缺少锚点内部通道间相关性建模（这两点正是 HAC++ 改进的靶子）；
4. **单线程 CPU 算术解码慢（26.7 s）**，不支持分块随机访问、不支持流式首帧预览、不支持视锥相关显存 Slab 卸载；
5. 额外偏移掩码损失 $\mathcal{L}_m$ 需手动调节 $\lambda_m$ 权重，跨码率泛化弱。

### (8) 与我方 BitPlane-3DGS 的硬核逐维对照
- **对方碾压我们的地方**：静态文件压缩率 **>75×**（Mip-NeRF360 15–22 MB vs 我方 `P0+Geo8` ~105 MB / `P0+1+2` ~288 MB），渲染速度高达 **283–341 FPS**（靠 Scaffold-GS 锚点预过滤 + 掩码剪枝，且解码后丢弃哈希网格），且在 27 个真实/标准场景上全面领先原版 3DGS。
- **我方领先 / 真实窄增量**：免训练（19 ms vs 28 min）、单流渐进（9.13 $\to$ 90.59 B/G）、毫秒级 GPU 解码（7.9 ms vs 26.7 s CPU AE）、视锥相关 $O(1)$ GPU Slab 显存驱逐、兼容原生 59 通道 SH 3DGS。
- **本质重叠**：目标均是解决 3DGS 庞大存储开销；但技术路线完全分叉——HAC 是**训练耦合神经上下文熵编码（单码率静态归档极限）**，BitPlane-3DGS 是**免训练变换域定址位平面（流式 + 实时显存管理）**。

### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与方向 A 启示
- **判定修正**：HAC 与 HAC++ 构成 3DGS 静态压缩的绝对天花板标尺；我方在 `CLAIMS_VS_PRIOR_ART.md` A.7 必须保留 `U` 直到在真实 Mip-NeRF360 / T&T / DB 上公开报出我方 vs HAC/HAC++ 的精确大小、编码耗时、解码耗时与 PSNR/SSIM/LPIPS 权衡表（坦承“线缆大 4×–10×，换取免训练 + 1000× 解码加速 + 渐进 + GPU Slab 驱逐”）。
- **方向 A 启示**：HAC 证明了**空间结构先验（哈希网格/Morton 邻域）**对 3DGS 属性冗余压缩的巨大威力；我方目前仅用 Morton 块内均值中心化 + 块内 RHT-128，完全没有利用**块间空间预测残差**或**通道内相关性**，这是免训练路线在不牺牲随机访问前提下最值得深挖的压缩率提升口。

---

## 四、论文精读 4：HAC++ (`arXiv:2501.12255v4`, IEEE TPAMI 2025)

**文献信息**：Yihang Chen, Qianyi Wu, Weiyao Lin, Mehrtash Harandi, Jianfei Cai (SJTU & Monash), *HAC++: Towards 100X Compression of 3D Gaussian Splatting*, 11 Feb 2025, 全文 18 页（正文 p.1–14，参考文献与作者简介 p.14–16，附录逐场景表 A–E p.17–18）。开源代码：`github.com/YihangChen-ee/HAC-plus`。

### (1) 核心问题与适用前提
- **核心问题**：在 ECCV 2024 HAC 基础上，进一步消除四大剩余冗余：（1）同一锚点特征向量 $f^a$ 内部的通道间相关性未被利用；（2）空间上下文与内部上下文缺乏自适应融合；（3）独立掩码损失 $\mathcal{L}_m$ 需要手工调参 $\lambda_m$ 且未直接反映锚点级比特节省；（4）16-bit 锚点坐标 $x^a$ 未经几何熵压缩（p.1–2, 6–7）。目标冲破 **100× 压缩率**。
- **适用前提**：与 HAC 相同，严格绑定 Scaffold-GS 神经锚点框架，单码率端到端训练（30k–60k 步，单卡 NVIDIA L40s 耗时 38–88 分钟），**非免训练、非渐进**。

### (2) 数学原理、精确公式/定理与证明深度
- 无正式定理证明，核心为四项精确概率与可微码率公式（Sec. III-D/E/G, p.6–7）：
  - **Eq. (7)（p.6）锚点内因果分组上下文模型（Intra-Anchor Context）**：将 50 维特征 $f^a$ 划分为 $N_c=5$ 组（每组 $c=10$ 通道），逐组由已解码前缀通道与空间上下文共同预测当前组分布参数：
    $$\mu_{i,n_c}^c, \sigma_{i,n_c}^c, \pi_{i,n_c}^c = \operatorname{MLP}_a\!\left(\hat{f}_{i,[0, n_c c - c)}^a,\; \mu_i^s,\; \sigma_i^s,\; \pi_i^s\right)$$
    （仅施加于 $f^a$；Table III 消融证实施加到 $l$ 仅省 0.1% BD-rate，施加到 $o$ 反而恶化 +0.9% BD-rate）。
  - **Eq. (8)（p.6）空间+内部双分量高斯混合模型（GMM）融合**：
    $$p(\hat{f}_i^a) = \sum_{l\in\{s,c\}} \theta_i^l \left[\Phi\!\left(\hat{f}_i^a + \frac{q_i}{2} \;\middle|\; \mu_i^l, \sigma_i^l\right) - \Phi\!\left(\hat{f}_i^a - \frac{q_i}{2} \;\middle|\; \mu_i^l, \sigma_i^l\right)\right], \qquad \theta_i^l = \frac{\exp(\pi_i^l)}{\sum_{v\in\{s,c\}}\exp(\pi_i^v)}$$
    （Table III 证实去掉 GMM 改为拼接融合导致 BD-rate 恶化 **+5.7%**）。
  - **Eq. (9)–(11)（p.6–7）可微掩码感知比特率 + 显式锚点级掩码**：
    高斯级 STE 掩码 $m_i = \operatorname{sg}(\mathbb{1}[\operatorname{Sig}(f_i^m)>\epsilon_m]-\operatorname{Sig}(f_i^m))+\operatorname{Sig}(f_i^m) \in \mathbb{R}^K$，取均值 $\bar{m}_i = \frac{1}{K}\sum_{k=1}^K m_{i,k}$ 导出锚点级掩码：
    $$m_i^a = \operatorname{sg}\!\left(\mathbb{1}[\bar{m}_i > 0] - \bar{m}_i\right) + \bar{m}_i$$
    直接乘入锚点熵损失（彻底取消独立掩码损失 $\mathcal{L}_m$ 及超参 $\lambda_m$）：
    $$b_i = m_i^a \sum_{f\in\{f^a, l\}}\sum_{j}(-\log_2 p(\hat{f}_{i,j})) + m_i^a \sum_{k=1}^{K} m_{i,k} \sum_{j=1}^{3}(-\log_2 p(\hat{o}_{i,3k+j}))$$
  - **Eq. (13)（p.7）统一率失真总损失**：$\text{Loss} = \mathcal{L}_{\text{Scaffold}} + \frac{\lambda}{N(D_a+6+3K)}(\mathcal{L}_{\text{entropy}} + \mathcal{L}_{\text{hash}})$，$\lambda \in [0.5\times 10^{-3}, 4\times 10^{-3}]$。
  - **GPCC 无损点云压缩**（p.7, 9）：对 16-bit 量化锚点坐标 $x^a$ 用 MPEG G-PCC 无损编码，节省 **14.0% BD-rate**（Table III）。

### (3) 数值格式、编码、尺度与比特开销
- **Mip-NeRF360 精确字节与每参数比特分解（Tables VI, VII, VIII, p.12）**：
  - **低码率 $\lambda=4\times 10^{-3}$（总 8.34 MB；有效锚点 342,049 / 571,923，锚点保留率 59.6%，高斯保留率 11.8%）**：
    - $x^a$（GPCC）：0.67 MB（**5.53 b/维**）；$f^a$（GMM+AE）：4.00 MB（**1.90 b/维**）；$l$：1.48 MB（**6.00 b/维**）；$o$：1.47 MB（**5.93 b/维**）；$\mathcal{H}$：0.09 MB；$m$：0.30 MB（0.72 b/维）；MLPs：0.33 MB。
  - **高码率 $\lambda=0.5\times 10^{-3}$（总 18.48 MB；有效锚点 491,852 / 560,425，锚点保留率 86.5%，高斯保留率 31.4%）**：
    - $x^a$：0.91 MB（5.19 b/维）；$f^a$：9.54 MB（3.23 b/维）；$l$：2.52 MB（7.15 b/维）；$o$：4.49 MB（6.72 b/维）；$\mathcal{H}$：0.12 MB；$m$：0.56 MB（0.94 b/维）；MLPs：0.33 MB。
  - 折合原版 3DGS 的 3.175M 基元，HAC++ 低/高码率仅消耗 **2.63 B/G 和 5.82 B/G**！

### (4) 核心算法、在线/离线开销与复杂度
- **训练开销与迭代收益（单卡 NVIDIA L40s 48 GB, Tables X & XII, p.13–14）**：
  - Mip-NeRF360 30k 步训练：**2,384 s（低码率）/ 2,278 s（高码率）**，比 Scaffold-GS（1,286 s）增加 **+81%**；峰值训练显存 **10.87 / 11.66 GB**（仅比 Scaffold-GS 9.69 GB 增 +16%，得益于 5% 锚点采样）。
  - 延长训练至 40k / 50k / 60k 步（3,307 s / 4,224 s / 5,294 s），BD-rate 可再降 **$-17.5\%$ / $-25.6\%$ / $-32.9\%$**（Table XII p.14）。
- **编解码时间分解（Tables IV, V, IX, p.12）**：
  - Mip-NeRF360（~408K 有效锚点）：编码 **9.80 s（低）– 18.10 s（高）**；解码 **15.77 s（低）– 30.86 s（高）**。高码率解码 30.86 s 中：$f^a$ 占 **14.97 s（49%）**、$l$ 占 **7.46 s（24%）**、$o$ 占 **6.55 s（21%）**、$x^a$（GPCC）占 **1.18 s（4%）**、$\mathcal{H}$ 0.01 s、$m$ 0.02 s、MLP 等 0.67 s（2%）。
  - Synthetic-NeRF：编码 0.80–1.57 s，解码 1.18–2.36 s；BungeeNeRF：编码 12.44–18.62 s，解码 18.67–28.58 s。
- **推理渲染效率（Table XI, p.13）**：
  - Mip-NeRF360：3DGS 3,175k 基元 / **99 FPS**；Scaffold-GS 5,674k / **135 FPS**；HAC++ 低码率 **682k 有效高斯 / 151 FPS**，高码率 **1,853k / 130 FPS**（解码后移除哈希网格，且激进掩码剪枝加速渲染）。

### (5) 硬件/内核/系统实现
- PyTorch + Scaffold-GS CUDA 光栅化器 + CPU 算术编码（因 $N_c=5$ 因果分组呈串行查表，解码慢于编码）+ MPEG GPCC 外部编解码器。无 GPU 并行熵解码、无融合压缩渲染核、无按视锥显存卸载。

### (6) 实验规模、模型、基准与精确量化结果
单卡 L40s 上 5 大数据集 27 场景（Table II p.9，逐场景详表 Appendix Tables A–E p.17–18）：
- **Synthetic-NeRF (8 景)**：3DGS 33.80 / 68.46 MB $\to$ **HAC++ 32.77 (0.76 MB, 4e-3) / 33.03 (0.88 MB, 3e-3) $\to$ 33.76 (1.84 MB, 0.5e-3)**（37×–90×）。
- **Mip-NeRF360 (9 景)**：3DGS 27.46 / 0.812 / 0.222 / 750.9 MB $\to$ **HAC++ 27.60 / 0.803 / 0.253 / 8.34 MB（90×）$\to$ 27.82 / 0.811 / 0.231 / 18.48 MB（40.6×）**。
- **Tanks&Temples (2 景)**：3DGS 23.69 / 431.0 MB $\to$ **HAC++ 24.22 (5.18 MB, 83×) $\to$ 24.32 (8.63 MB, 50×)**。
- **DeepBlending (2 景)**：3DGS 29.42 / 663.9 MB $\to$ **HAC++ 30.16 (2.91 MB, 228×) $\to$ 30.34 (5.28 MB, 126×)**。
- **BungeeNeRF (6 景)**：3DGS 24.87 / 1616 MB $\to$ **HAC++ 26.78 (11.75 MB, 137.5×) $\to$ 27.17 (20.82 MB, 77.6×)**。
- **全组件 BD-rate 消融（Mip-NeRF360, Table III p.11）**：去 AQM（失真崩盘无法算 BD-rate）；去 HAC 空间上下文 **+63.3%**；去自适应偏移掩码 **+31.4%**；去锚点内上下文 **+14.7%**；去 GPCC **+14.0%**；改用独立掩码损失 **+9.6%**；去锚点级掩码 **+9.3%**；去 GMM 融合 **+5.7%**。

### (7) 对方方案的已知局限与盲区
1. **单码率重训僵化**：每换一个码率须重训 38–88 分钟，无法渐进传输或复用前缀；
2. **串行解码延迟高（15.8–30.9 s）**：因果 $N_c=5$ 分组 + CPU 算术解码查表造成加载卡顿，完全不适合交互式流媒体首帧秒开；
3. **非免训练、不兼容标准 3DGS**：绑定 Scaffold-GS 锚点 + MLP；
4. **无视点相关 LoD 与动态显存回收**：渲染前必须全量解码全部有效锚点到显存，无 $O(1)$ 局部精度降级；
5. **作者自承局限（Sec. VI p.14）**：训练耗时较 Scaffold-GS 增 +81%，且锚点间仅通过哈希网格间接建模。

### (8) 与我方 BitPlane-3DGS 的硬核逐维对照
- **对方碾压我们的地方**：**>100× 静态压缩率**（Mip-NeRF360 8.34 MB / DeepBlending 2.91 MB / BungeeNeRF 11.75 MB，折合 2.6–5.8 B/G），同时反超原版 3DGS PSNR 并达 **130–151 FPS** 渲染；我方无熵编码位平面在静态归档体积上毫无胜算（大 6×–15×）。
- **我方领先 / 真实窄增量**：免训练（19.4 ms vs 38–88 min）、单文件严格字节前缀渐进（支持 9.13 B/G 极速预览至 90.59 B/G 65+ dB 近似无损）、GPU 毫秒级解码（7.9 ms vs 15.8–30.9 s CPU AE）、视锥 $O(1)$ GPU Slab 显存驱逐与恢复、直接兼容标准 SH `.ply`。
- **本质重叠**：二者同属 3DGS 压缩领域，但处于**截然不同的系统帕累托象限**：HAC++ 统治“离线训练 + 极小静态归档 + 高速渲染”，BitPlane-3DGS 瞄准“免训练 + 毫秒编解码 + 单流渐进 + 运行时显存弹性管理”。

### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与方向 A 启示
- **判定修正**：支持维持 **`P / U`**，并在 A.7 证据缺口中明确要求：未来真机评测必须把 HAC++ 列为“训练耦合静态压缩上界锚点”，把 PCGS 列为“训练耦合渐进压缩锚点”，把官方 SPZ v4 / FlexGaussian / PLEDGE / FCGS 列为“免训练/前馈同赛道直接对手”。
- **方向 A 启示**：HAC++ 的 Table III 消融极具启发——**GPCC 几何编码单点即省 14% BD-rate，而我方 `Trained-OutdoorFoliage` 的致命软肋恰恰也是宽块几何位置量化**。面向原生整数芯片与 SIGGRAPH 修订，应将“位置通道”从块局部 `Geo8` 升级为**全局/八叉树分层定点前缀（如 24-bit 拆分为 12+6+6 或 16+8）**，彻底消灭无界场景近平面翻转，同时保持纯整数位操作与定址随机访问。

---

## 五、论文精读 5：SCAR-GS (`arXiv:2601.04348v2`, 2026)

**文献信息**：Diego Revilla, Pooja Suresh, Ooi Wei Tsang, Anand Bhojan (NUS & Univ. of Deusto), *SCAR-GS: Spatial Context Attention for Residuals in Progressive Gaussian Splatting*, 12 Aug 2026, 全文 16 页（正文 p.1–14，参考文献 p.15–16）。

### (1) 核心问题与适用前提
- **核心问题**：针对 PCGS 采用逐通道独立标量三进位平面量化、未能利用锚点特征向量内部跨维相关性这一潜在局限（p.1, 3–4），改用**残差矢量量化（RVQ-VAE）**将锚点特征分解为粗基底层 + 连续高频残差层，并用**多分辨率哈希网格驱动的空间查询注意力 GRU（Spatial-Query Attention GRU）**对 RVQ 码本索引做自回归条件熵编码（p.4–6）。
- **适用前提**：
  - 同样绑定 Scaffold-GS + HAC++ 2D/3D 混合二值哈希网格 + PCGS 几何三进位平面体系（Sec. 3.1, 3.5 p.5–6）；
  - 需 **40k 步三阶段课程学习（Curriculum Learning）单场景重训**（在 A100/H100 上完成），**非免训练**；
  - 锚点几何（$o, s$）仍沿用 PCGS 的三进位平面渐进码率损失 + GPCC 锚点坐标（p.6, 8）。

### (2) 数学原理、精确公式/定理与证明深度
- 无正式定理证明，核心为 RVQ-VAE + 空间查询注意力 GRU 熵模型 + 课程注入公式（Sec. 3.2–3.7, p.5–8）：
  - **双码本 RVQ（Sec. 3.2, 4.1, p.5, 10）**：$N=4$ 个量化阶段，使用 1 个粗糙码本 $C_{\text{coarse}}$ + 1 个跨残差层共享的残差码本 $C_{\text{residual}}$，各含 **1,024 项**（原始 10 bit/索引），渐进重建 $f_i^{(m)} = \operatorname{Decoder}(\sum_{j=1}^m k_j)$（p.8）。
  - **梯度回传：Rotation Trick**（Fifty et al., ICLR 2025, Sec. 3.3 p.5）替代 STE，以保留编码器输出与码本向量间的几何方向/幅值信息。
  - **空间查询注意力 + 多层 GRU 自回归熵模型（Sec. 3.4, p.6）**：
    $$Q = W_Q h_{\text{spatial}}, \quad K = W_K G_{<m}, \quad V = W_V G_{<m}, \qquad c_{\text{attn}} = \operatorname{Softmax}\!\left(\frac{QK^\top}{\sqrt{d_{\text{model}}}}\right)V$$
    以静态空间哈希特征 $h_{\text{spatial}}$ 作为 Query 去检索前序残差索引的 GRU 隐状态 $G_{<m}$，预测下一索引 $k_m$ 的条件分布 $P_\psi(k_m \mid k_{<m}, h_{\text{spatial}}, x)$。
  - **三项优化目标（Sec. 3.5, p.6–7）**：
    $$\mathcal{L}_{\text{scene}} = (1-\lambda_{\text{ssim}})\mathcal{L}_1 + \lambda_{\text{ssim}}(1-\text{SSIM}), \qquad \mathcal{L}_{\text{feat}} = \mathbb{E}\!\left[-\sum_{m=1}^{M}\log_2 P_\psi(k_m \mid k_{<m}, h_{\text{spatial}}, x)\right]$$
    $$\mathcal{L}_{\text{rate}} = \mathcal{L}_{\text{feat}} + \mathcal{L}_{\text{hash}} + \mathcal{L}_{\text{scale}} + \mathcal{L}_{\text{offset}}, \qquad \mathcal{L}_{\text{VQ}} = \mathcal{L}_1(f_{\text{cont}}, f_q) + \lambda_{\text{commit}}\,\beta\|z_e(x)-\operatorname{sg}(e)\|_2^2$$
    （RVQ-VAE 由独立优化器更新，辅以 SoundStream 的 EMA 死码替换与 LayerNorm 稳定特征尺度，p.7–8）。
  - **三阶段课程学习（Sec. 3.6, p.7）**：Phase 1（0–10k）纯连续 $f_{\text{cont}}$ 热身 + 尺度/偏移均匀噪声；Phase 2（10k–30k）软量化线性插值 $f_{\text{render}} = (1-\beta)f_{\text{cont}} + \beta\operatorname{sg}[f_q + (f_{\text{cont}}-\operatorname{sg}[f_{\text{cont}}])]$（$\beta: 0\to 1$）；Phase 3（30k–40k）硬量化（$\beta=1$）+ 激活熵模型与 $\mathcal{L}_{\text{rate}}$。

### (3) 数值格式、编码、尺度与比特开销
- **Header & Base Layer ($m=1$, Sec. 3.7 p.8)**：二值 2D+3D 哈希网格、Zstandard 压缩的解码 MLP 权重（$\Phi$）、基础可见性掩码、GPCC 编码的锚点位置、第 1 级 RVQ 索引 $k_1$（经算术编码）。
- **Refinement Layers ($m=2,3,4$)**：差分可见性掩码（仅传本层新激活高斯索引，零重复）+ 残差索引 $k_m$（GRU+Attention 条件算术编码）+ 几何三进位更新。
- **未提供组件级字节拆分表**（相比 HAC++/PCGS，未披露码本存储开销、Header 占比或每参数比特数）。

### (4) 核心算法、在线/离线开销与复杂度
- **离线训练**：单场景 40k 步三阶段课程训练（A100 / H100 GPU），**全文未报告任何训练耗时**。
- **在线编解码**：每传输层需跑一次多阶段自回归 GRU + Spatial-Query Attention + 算术解码 + RVQ-VAE Decoder + Scaffold-GS MLP；作者在 p.10–11 坦承 **“Encoding and decoding times are higher, but runtime efficiency was not the focus”**，且**全文未提供任何编码时间、解码时间、FPS 或显存实测数值**。

### (5) 硬件/内核/系统实现
- PyTorch 原型实现，运行于 NVIDIA A100 / H100（p.10），依赖 Zstandard + MPEG GPCC + 算术编码；无定制 CUDA 核、无实时流式客户端、无视点相关自适应传输或 GPU 显存 Slab 管理（Sec. 6 p.14 明确将网络流式与视点自适应推迟至未来工作）。

### (6) 实验规模、模型、基准与精确量化结果
仅评测 **2 个数据集**（Mip-NeRF360 与 BungeeNeRF 的 5 个场景——正文 p.9 仅列 Amsterdam, Bilbao, Hollywood, Pompidou, Quebec，省略 Rome），对比仅 2 个基线（PCGS 与 GoDe），结果见 Table 1（p.10）：
- **Mip-NeRF360 (40k iters, Table 1)**：
  - **SCAR-GS**：`ss0` **11.71 MB (25.20 dB / 0.7679 / 0.2812)** $\to$ `ss1` **13.54 MB (26.54 / 0.7807 / 0.2565)** $\to$ `ss2` **15.36 MB (27.09 / 0.8013 / 0.2463)** $\to$ `ss3` **19.73 MB (27.27 / 0.8052 / 0.2416)**；
  - **PCGS (Table 1 同表对照)**：`ss0` **12.19 MB (27.81 dB / 0.8079 / 0.2404)** $\to$ `ss1` **15.40 MB (27.93 / 0.8103 / 0.2377)** $\to$ `ss2` **20.56 MB (27.95 / 0.8109 / 0.2366)** $\to$ `ss3` **25.34 MB (27.96 / 0.8111 / 0.2361)**；
  - **GoDe**：LOD0 3.76 MB (25.28 / 0.7189 / 0.4009) $\to$ LOD4 20.63 MB (27.30 / 0.8040 / 0.2927) $\to$ LOD7 73.73 MB (27.42 / 0.8110 / 0.2684)。
- **BungeeNeRF (Table 1)**：
  - **SCAR-GS**：`ss0` **11.76 MB (23.76 dB / 0.7832 / 0.2890)** $\to$ `ss1` **14.02 MB (25.43 / 0.8300 / 0.2461)** $\to$ `ss2` **16.40 MB (26.09 / 0.8460 / 0.2297)**；
  - **PCGS**：`ss0` **12.97 MB (26.89 dB / 0.8636 / 0.2234)** $\to$ `ss1` **17.47 MB (27.10 / 0.8696 / 0.2167)** $\to$ `ss2` **22.82 MB (27.15 / 0.8717 / 0.2132)**。
- **关键硬核审计发现（严防被摘要措辞误导）**：
  - 在 Table 1 的两个数据集上，**PCGS 仅凭最底层 `ss0`（12.19 MB / 27.81 dB / 0.8079 / 0.2404；12.97 MB / 26.89 dB / 0.8636 / 0.2234）就全指标严格帕累托支配（Pareto-dominates）SCAR-GS 的最高层 `ss3/ss2`（19.73 MB / 27.27 dB / 0.8052 / 0.2416；16.40 MB / 26.09 dB / 0.8460 / 0.2297）**！
  - SCAR-GS 所称“更平滑的质量增长斜率（smoother quality gains）”，本质上是因为其基底层 `ss0` 掉点极惨（比 PCGS 低 2.61–3.13 dB），后面缓慢爬坡仍未追上 PCGS 的起点。
- **消融实验（Tables 2–6, p.11–14；仅在单个场景 Bicycle、$\lambda_{\text{ssim}}=0.2$ 上完成）**：
  - 熵模型（Table 2）：MLP 19.3 MB / 24.5 dB；Branched MLP 22.4 MB / 24.6 dB；GRU 21.9 MB / 24.4 dB；GRU+Attn **18.0 MB / 24.7 dB / 0.73 / 0.29**；
  - RVQ vs 单级 VQ-4096（Table 3）：VQ 20.8 MB / 24.4 dB vs RVQ **18.0 MB / 24.7 dB**；
  - Rotation Trick vs STE（Table 4）：STE 16.9 MB / 24.6 dB vs Rotation **18.0 MB / 24.7 dB**（大 6% 换 +0.1 dB 与稳定性）；
  - 课程学习 vs 冷启动（Table 5）：Cold Start 13.7 MB / 24.4 dB / 0.70 / 0.34 vs Curriculum **18.0 MB / 24.7 dB / 0.73 / 0.29**；
  - 混合 2D+3D vs 纯 3D 哈希网格（Table 6）：3D 14.9 MB / 24.5 dB / 0.70 / 0.33 vs Hybrid **18.0 MB / 24.7 dB / 0.73 / 0.29**。

### (7) 对方方案的已知局限与盲区
1. **R-D 曲线被 PCGS 全线帕累托碾压**：最高层既比 PCGS 首层更大、PSNR/SSIM/LPIPS 又全部更差；
2. **训练与解码开销黑箱**：40k 步三阶段课程训练 + 双优化器 + GRU+Attention 自回归解码，零耗时/FPS/显存实测报告；
3. **评测与消融单薄**：仅测 2 个数据集（缺 Synthetic-NeRF、T&T、DB 且 BungeeNeRF 漏 Rome），所有消融仅做单场景 Bicycle，无开源代码；
4. **无免训练能力、无视锥相关 LoD / 显存驱逐、仍高度依赖 PCGS 几何三进位平面与 GPCC**。

### (8) 与我方 BitPlane-3DGS 的硬核逐维对照
- **对方领先我们的地方**：在 Mip-NeRF360 和 BungeeNeRF 等真实无界大场景上，其 11.7–19.7 MB 的总码流仍比我方无熵编码位平面小 **5×–15×**，且已完成真实公开场景 LPIPS/SSIM/PSNR 评测。
- **我方领先 / 真实窄增量**：免训练（19.4 ms vs 40k 步课程重训）、毫秒级 GPU 解码（7.9 ms vs 高延迟 GRU+Attention 串行算术解码）、极高保真渐进天花板（61–79 dB vs SCAR-GS 最高仅 27.27 dB）、精确理论误差包络 + 视锥 $O(1)$ GPU Slab 显存驱逐 + 完整系统吞吐/显存实测数据。
- **本质重叠**：概念上均属于“3DGS 单流渐进残差细化”，但 SCAR-GS 是**神经隐空间 RVQ + 自回归 GRU 熵编码**，我方是**显式属性变换域定址 Radix-16 位平面**；且从 SCAR-GS 败给 PCGS 的教训可见，**简单的标量嵌套位平面（PCGS/BitPlane）往往比复杂的神经网络 RVQ-VAE 具有更强的保真下界与工程鲁棒性**。

### (9) 对 `CLAIMS_VS_PRIOR_ART.md` 判定的修正与方向 A 启示
- **判定修正**：SCAR-GS 虽在 R-D 上劣于 PCGS，但进一步证实“渐进残差 3DGS 压缩”赛道在 2025–2026 已非常拥挤（LapisGS、GoDe、PCGS、SCAR-GS、PLEDGE），**彻底断绝将 BitPlane-3DGS 包装为“首个渐进 3DGS 压缩框架”的可能**，维持 A.7 = **`P / U`** 完全正确。
- **方向 A 启示**：SCAR-GS 试图用复杂神经网络（RVQ-VAE + GRU + Attention）取代标量渐进量化却在 R-D 与速度上双输给 PCGS，这反过来**强力背书了方向 A 的核心第一性原理——简单、规整、硬件友好的嵌套标量位平面（Bit-Plane / Trit-Plane）在延迟、保真天花板与确定性上显著优于重型神经码本**。

---

## 六、对 `CLAIMS_VS_PRIOR_ART.md` A.7 的精确修正建议与方向 A 可执行路线

### 1. `CLAIMS_VS_PRIOR_ART.md` A.7 判定与文字修正清单
当前总表条目：
> `| A.7 | BitPlane-3DGS 渐进压缩 + Slab LoD（SIGGRAPH 稿） | 仓库代码为 512 高斯合成场景；稿件称 4 场景 | LapisGS [2408.14823]、PCGS [2503.08511]、HAC [2403.14530]、HAC++ [2501.12255]、SCAR-GS [2601.04348] | **P / U**（需真实场景对 HAC++/PCGS） |`

经 5 篇全文精读与 `main.tex` 核对，提出 **4 项具体修正**：
1. **保持总判定 `P / U` 不升级**（绝不可升为 `N`）：渐进压缩范式已被 PCGS（Trit-Plane + 增量掩码）、LapisGS（多层累积）、GoDe、SCAR-GS 及同期免训练 PLEDGE 覆盖；且我方至今零真实公开数据集评测、零 LPIPS、零与 SOTA 直接对标、解码仍须展开稠密 FP32。
2. **修正陈旧证据描述**：将“仓库代码为 512 高斯合成场景；稿件称 4 场景”更新为“稿件含 4 程序化场景（65K–1.05M, $512^2$）+ 3 极短 360 步 16K Adam 场景（$256^2$）+ H20 2.10M 编解码/驱逐实测；**仍缺真实 Mip-NeRF360/T&T/DB 检查点、缺 LPIPS、缺稠密 FP32 展开外的融合光栅化核（峰值显存 1.89–3.75 GB）**”。
3. **补齐近邻先驱表（关键漏项）**：本单元 5 篇中有 4 篇（HAC/HAC++/PCGS/SCAR-GS）都是**训练耦合 Scaffold-GS 神经编码器**，LapisGS 无属性压缩；真正与我方“免训练标准 SH `.ply` 压缩”同赛道的直接对手——**PLEDGE**（同期免训练误差界渐进 3DGS）、**FlexGaussian**（免训练 INT4/INT8 混合精度）、**SPZ v3/v4**（工业界固定码率标准）、**MesonGS**（后训练属性变换 + RAHT）、**FCGS**（`2410.08017`, ICLR 2025 前馈 3DGS 压缩）、**GoDe**（`2501.13558`）——应补充写入 A.7 先驱栏。
4. **精准界定我方唯一真实的窄增量（供论文定位）**：不是“更高压缩率”（线缆比 HAC++/PCGS 大 4×–15×），也不是“首个渐进 3DGS”，而是 **“免训练标准 59 通道 SH 3DGS 的三合一交集”**：(a) 面向 3DGS 双峰峰度的 1-bit **Crest-Gated RHT-128**（含精确 FP16/E8M0 变换域包络）；(b) **无熵编码定址 4 段位平面 Arena**（19 ms GPU 编码 / 7.9 ms 解码，比 PCGS/HAC++ 快 1,000×–3,000×）；(c) **精确 6 平面视锥驱动的 $O(1)$ 单块 GPU Slab 显存驱逐与物理回收**（419 $\mu$s + 1.09 ms 释放 59.44 MB）。

### 2. 对方向 A（下一代原生整数芯片与顶会理论发文）的可执行启示
1. **立刻补齐“两座大山”才能投 SIGGRAPH / TOG**：
   - **山一（真实数据闭环）**：在 Mip-NeRF360（9 景）+ Tanks&Temples（2 景）+ DeepBlending（2 景）官方预训练 3DGS `.ply` 上直接跑通 BitPlane-3DGS，同表列出官方 **SPZ v4、FlexGaussian、MesonGS、PCGS、HAC++** 的 PSNR/SSIM/LPIPS、线缆大小、编码耗时、解码耗时、运行 VRAM 与 FPS，诚实画清“免训练毫秒流式 + 实时显存弹性”与“离线重训极限归档”的帕累托边界。
   - **山二（融合压缩光栅化核）**：把 `P0+Geo8` / `P0+1` / `P0+1+2` 的位平面反量化 + 逆 RHT-128 **直接融合进 CUDA EWA Tile 光栅化核（或逐块 Shared-Memory 解包）**，彻底消除 1.89–3.75 GB 的稠密 FP32 展开峰值——这是验证“原生整数/位平面渲染引擎”能否真正落地的唯一硬门禁。
2. **修复无界场景宽块几何软肋**：借鉴 HAC++/PCGS 的全局定点几何思想，把位置通道从块局部 8-bit 改为**全局 24-bit 拆分为定址 12+6+6（或按块直径自适应提升）**，彻底根治 `Trained-OutdoorFoliage` 的近平面裁剪翻转。
3. **原生整数芯片级启示**：PCGS（20–34 s CPU 串行 AE）和 SCAR-GS（重型 GRU+Attention）暴露了“熵编码与实时渲染显存访问不兼容”的根本物理矛盾；下一代原生整数图形/AI 芯片若内置 **Radix-16 槽式位平面内存控制器 + 硬件定长 128 点 Hadamard 蝶形单元（零乘法，896 次加减）**，可直接把 3DGS 显存带宽砍掉 4×–8×，并天然复用与 LLM KV-Cache / 权重完全统一的位平面硬件原语。

---

## 七、横向对比总表（BitPlane-3DGS vs 本单元全部 5 篇先驱）

| 维度 | **我方 BitPlane-3DGS** (`main.tex`) | **LapisGS** (`2408.14823`, 3DV'25) | **PCGS** (`2503.08511`, AAAI'26) | **HAC** (`2403.14530`, ECCV'24) | **HAC++** (`2501.12255`, TPAMI'25) | **SCAR-GS** (`2601.04348`, 2026) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **底层表示** | 标准 59-ch SH 3DGS（`.ply` 直通） | 标准 59-ch SH 3DGS（4 累积层） | Scaffold-GS 神经锚点 + 二值哈希网格 | Scaffold-GS 神经锚点 + 二值哈希网格 | Scaffold-GS 神经锚点 + 二值哈希网格 | Scaffold-GS 锚点 + 2D/3D 哈希网格 |
| **是否免训练** | **是（Training-Free）** | 否（4 阶段从头逐层训练） | 否（单次 30k–40k 步训练） | 否（每码率 30k 步独立训练） | 否（每码率 30k–60k 步独立训练） | 否（40k 步 3 阶段课程训练） |
| **渐进机制** | 严格字节前缀 4 段 Radix-16 位平面（同基元精化） | 累积新增 FP32 基元层 + 动态不透明度 + 占有图 | 单调渐进掩码（增数量）+ **Trit-Plane**（增精度） | **无（严格单码率）** | **无（严格单码率）** | 差分掩码（增数量）+ 4 级双码本 **RVQ-VAE**（增精度） |
| **核心变换 / 量化 / 熵编码** | 3D Morton + 1-bit Crest-Gated RHT-128 + Radix-16 INT4（**无熵编码**） | **无量化、无熵编码**（保持 FP32） | AQM + 嵌套三进位平面 + 高斯/三项条件 AE + GPCC | AQM + 空间哈希条件高斯 AE（$x^a$ 16-bit 原生） | AQM + 空间/锚点内因果分组 GMM AE + GPCC | 4×1024 双码本 RVQ + Rotation Trick + Spatial-Query GRU AE + PCGS 几何 Trit + GPCC |
| **理论证明深度** | **较深**：Thm 1（变换域包络/Parseval/$k$-稀疏/Rademacher）、Thm 2（共享序合成界）、Prop 1 | 无定理/证明（仅 4 个启发式公式） | 无正式定理（但有 $q_s=q_1/3^{s-1}$ 路径坍缩构造） | 无正式定理（变分 R-D 建模） | 无正式定理（变分 R-D + 可微掩码率） | 无正式定理（经验组件拼接） |
| **Mip-NeRF360 体积 & 保真度** | **未测**（程序化 9.13–90.59 B/G，折合 3.175M 约 29–288 MB） | 7 景（缺 Bicycle/Stump）：$L_3$ 占原始 56.8%（~1.76×），SSIM 0.925 / LPIPS 0.161，无 PSNR | 9 景 40k：**12.19→25.34 MB**（30×–62×），PSNR **27.81→27.96 dB**，LPIPS 0.240→0.236 | 9 景 30k：**15.26–21.87 MB**（34×–49×），PSNR **27.53–27.77 dB**，LPIPS 0.238–0.230 | 9 景 30k：**8.34–18.48 MB**（41×–**90×**），PSNR **27.60–27.82 dB**，LPIPS 0.253–0.231 | 9 景 40k：11.71→19.73 MB，PSNR 25.20→27.27 dB（**被 PCGS `ss0` 帕累托支配**） |
| **BungeeNeRF 体积 & 保真度** | **未测** | 未测 | 6 景 40k：**12.97→22.82 MB**（71×–125×），PSNR **26.89→27.15 dB** | 6 景 30k：**18.49–29.72 MB**（54×–87×），PSNR **26.48–27.08 dB** | 6 景 30k：**11.75–20.82 MB**（78×–**138×**），PSNR **26.78–27.17 dB** | 5 景 40k：11.76→16.40 MB，PSNR 23.76→26.09 dB（**被 PCGS `ss0` 支配**） |
| **编码 / 解码延迟** | **GPU 9.9–19.4 ms 编 / 4.0–7.9 ms 解**（1.05M–2.10M, H20） | 未报告（训练耗时未报；无解码开销） | Mip360：$s=1$ **13.0 s 编 / 20.5 s 解**（Bicycle 33.9 s）；增量 2.4–3.4 s | Bungee：**26.7 s**（>90% 单线程 CPU AE）；Synth 0.87 s | Mip360：**9.8–18.1 s 编 / 15.8–30.9 s 解**（CPU AE + GPCC） | **未报告**（作者自承更慢） |
| **渲染 FPS & 显存管理** | **缺融合光栅化核**（解包 FP32 峰值 **1.89–3.75 GB**）；但具备 **$419\,\mu\text{s}$ 精确 6 平面视锥 $O(1)$ GPU Slab 驱逐 + 1.09 ms 物理释放 59.44 MB** | 未报告 FPS；支持逐 splat 不透明度连续过渡与注视点自适应，无显存池管理 | 未报告 FPS；无分块随机访问、无视锥相关 GPU 显存 Slab 卸载 | **283 FPS**（Bungee）/ **341 FPS**（Synth）；全量解码后丢弃 $\mathcal{H}$，无视锥卸载 | **130–151 FPS**（Mip360，vs 3DGS 99 FPS）；全量解码后丢弃 $\mathcal{H}$，无视锥卸载 | 未报告 FPS；无视锥自适应与显存卸载 |
| **最大短板** | 零真实公开集评测、无融合渲染核、宽块 `Geo8` 近平面翻转、静态线缆大 4×–15× | 无属性量化压缩（仅 1.6×–2.3×）、$L_3$ LPIPS 全面恶化、缺 PSNR 与系统实测 | 训练 45–94 min、首层解码 20–34 s、渐进幅度窄（+0.15 dB）、无视锥显存卸载 | 单码率重训、26.7 s CPU 解码、不支持渐进与标准 `.ply` | 单码率重训（38–88 min）、16–31 s 解码、不支持渐进与标准 `.ply` | R-D 被 PCGS 全线支配、零耗时/FPS 数据、单场景消融 |
