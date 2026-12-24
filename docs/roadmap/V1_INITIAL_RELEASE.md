# AllINT4 路线图 · V1（初次发布创世版历史归档）

> [⬅️ 返回双版本路线图入口](README.md) · [🚀 跳转 V2 全栈终极闭环版](V2_CLOSED_LOOP_ARCHITECTURE.md) · [⬅️ 返回仓库首页](../../README.md)
>
> **归档说明**：本文档忠实保留 **AllINT4 Kit V1 初次公开发布阶段**（对应仓库早期提交 `9624030 → a963e54 → 7fbd656` 及初版 30 页专著与 Zenodo 预印本）的原始架构设计与研究路线图，作为项目历史坐标永久存档，不做回溯改写。

---

## 一、V1 创世初心：打破“行式浮点二选一”的初始假说

V1 初次发布时，整个项目围绕一个最朴素的工程与数学直觉展开：

> **能不能把 Hugging Face 现成大模型转换成一套不依赖原权重、跨 CPU / NVIDIA CUDA / 国产加速器通用的纯 `INT4` 列式打包格式，并把同一套 `INT4` 算术延伸到训练、超算 `FP64` 与硬件模拟？**

---

## 二、V1 初版仓库的 4 大原始板块结构

在 V1 初次发布版本（如提交 `a963e54`）中，代码与材料按“实验涌现顺序”自然分成了 4 个相对独立的板块：

```text
allint4_kit (V1 Initial Release Layout)
├── Root (convert.py, run.py, verify.py, kernels/)
│   └── 初始纯 INT4 大模型转换与离线推理工具包（CPU / CUDA / 某国产芯片）
├── train_hpc_kit/
│   ├── Pure-INT4 Training 原型实验系列 (T1 – T8)
│   ├── Post-IEEE-754 Supercomputing 超算原语系列 (HPC-1 – HPC-8)
│   ├── Zero-Magic KKT 预算分配实验 (G1 / G2)
│   └── Surprise-Driven 惊奇度学习与弹性精度实验 (S1 / S2a / S2b / S3)
├── live_demo/
│   └── 离线 3-Tab 交互演示网页 + 真实 H20 轨迹 + 纯 INT4 时空芯片模拟器 v2.0
└── paper/
    └── 初版 30 页（后增补至 42 页）、6 图大一统专著 PDF（Zenodo 初始版）
```

---

## 三、V1 初始一键复现目标（历史快照）

V1 发布时定义了第一批 `./reproduce.sh` 复现入口，用于向社区证明纯 INT4 并非纸上谈兵：
* `./reproduce.sh cpu-sim`：零依赖 CPU 纯 INT4 时空芯片模拟器；
* `./reproduce.sh web-demo`：本地 100% 离线 3-Tab 交互演示（嵌入真实 H20 数据）；
* `./reproduce.sh gpu-smoke`：30 秒 CUDA GPU 冒烟测试（Training + HPC + KKT）；
* `./reproduce.sh demo-a`：纯 INT4 具身世界反转（Exp-S3）；
* `./reproduce.sh demo-b`：弹性 `4.5b ↔ 8.06b` 切换与零漂移 GRPO（Exp-S1）；
* `./reproduce.sh demo-c`：1024 体混沌物理仿真 + FP128/FSM/HBM 对比（HPC-4）。

---

## 四、V1 阶段已验证的早期里程碑与遗留缺口

### V1 已立住的核心基石
1. **列式 Radix-16 比特平面原型**：验证了用有符号高位 + 无符号低位 INT4 渐进叠加精度，支持单卡推理与跨平台部署。
2. **早期跨界概念验证**：跑通了 `T1–T8` 训练原型、`HPC-1–HPC-8` 超算原型与 `S1–S3` 惊奇度原型，并发布了首个在线交互 Demo（[allint4-live-demo](https://z2512690268.github.io/allint4-live-demo/)）。
3. **初版专著与独立数学审稿启动**：完成首版 30 页专著，并在首轮严格记忆隔离数学审计中暴露出若干需要收紧的边界定理（例如单边 vs 整行误差、相关丢包上界、离散 MCKP 凸包、前缀溢出反例等）。

### V1 尚未闭合的关键缺口（正是催生 V2 重构的直接动因）
1. **底层位宽的终极地基未锁死**：尚未用 7nm/45nm 真实门级综合 + 鸽笼原理彻底回答“为什么是 `INT4` 而不是 `FP4_E2M1`、`INT3`、`INT6`”。
2. **千亿生产级真机闭环尚未跑穿**：尚未在 **64 卡 125B 完整 `196K` 长上下文训练**中正面冲穿 BF16 显存悬崖，也尚未在 **8 卡高并发 349 题长思考生产推理**与 **裸机 `1.05–1.66 TB/s` 512-bit SIMD 大一统核** 上完成端到端压测。
3. **原生零浮点架构缩放天梯未走完**：尚未完成从 `309M → 1.03B → 6.48B → 64.77B`（64 卡全 240 层 `0.0%` BF16 回退）的原生多模态纯整数缩放实证。
4. **十大跨界系统与真实 RTL 综合尚未系统工业化**：`BitPlane-ANN` C++ SIMD、`BitPlane-3DGS` 210 万图元 GPU、`BitPlane-VR` 120Hz、`ZeroFloat-ZKML`、`BitPlane-Type`、`BitPlane-Store` CUDA VMM、`rtl_ucmc_npu` 零浮点芯片综合等均在 V1 之后逐步攻克并统一纳入工业级 6 目录仓库结构。
5. **知识资产分散、缺少统一总账与大众科普闭环**：数据分散在各实验日志中，缺少单一事实源数据总账、26 篇系统化科普全集以及面向大众的高完播视频系列。

---

> 👉 **继续阅读重构后的终极闭环版本**：[**V2 · 全栈终极闭环架构（6 层统一计算栈）**](V2_CLOSED_LOOP_ARCHITECTURE.md) · [**全栈统一数据总账**](../MASTER_DATA_LEDGER.md)
