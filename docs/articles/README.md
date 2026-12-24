# INT4 统一计算系列 · 27 篇全栈科普与真机实战全集

> **简明说明：** [AllINT4 简明说明（做了什么、跑出了什么、没做成什么）](00_start_here_3min_overview.md)  
> 本目录收录论文 ***INT4 Is All You Need: A Unified Theory of Computing***（[🔥 最新版 v3.0 PDF](../paper/AllINT4_Grand_Unified_Monograph_v3.pdf) · [arXiv:2612.34098v3](https://arxiv.org/abs/2612.34098) · [Zenodo v3.0](https://doi.org/10.5281/zenodo.25569629)）的 **27 篇中文深度科普与真机实录全集**——覆盖底层理论、原生纯整数架构、十大前沿应用领域、核心地基证明、零浮点训练引擎、智能密度定律、边际密度翻转相变定律（674,016 次全集盲测）与诚实负结果总复盘。篇篇配有通俗物理图像、实测数据、诚实工程边界与 30 秒本地可复现指令，且全部支持站内一键上下篇互跳。  
> [⬅️ 返回仓库首页](../../README.md) · [🌐 浏览器在线交互演示](https://z2512690268.github.io/allint4-live-demo/) · [📊 全栈实测与诚实边界总表](../RESULTS.zh-CN.md) · [🔥 直达第 27 篇（今日最新）](27_margin_density_flip_law_and_bstar_phase_transition.md)

---

## 一、核心理论与大模型底层（第 1 – 10 篇）

| 篇目 | 文章标题（点击直读） | 核心看点与实测亮点 | 知乎连载 |
| :---: | :--- | :--- | :---: |
| **第 1 篇** | [为什么行式 IEEE-754 让我们在带宽与精度间被迫二选一？](01_columnar_int4_bitplanes.md) | 列式平衡 Radix-16（INT4）比特平面原理总览 | [已发布](https://zhuanlan.zhihu.com/p/2118652283546293857) |
| **第 2 篇** | [只有 16 个数字的 INT4，凭什么能算全宇宙的 exp、sin、Softmax 甚至真 FP64？](02_universal_functions_on_int4.md) | 竖切装数字 → 竖式乘加 → 剥洋葱查口袋表 + 多项式/牛顿迭代 | [已发布](https://zhuanlan.zhihu.com/p/2118771235714752922) |
| **第 3 篇** | [矩阵里某一行突然大一百万倍怎么办？零魔数闭式公式 + ldexp 做到 0/128 失败](03_zero_magic_closed_form_ldexp.md) | `ldexp` 零比特舍入左行均衡 + 零魔数 $`\tau^*(K)`$ | [已发布](https://zhuanlan.zhihu.com/p/2118814679497820067) |
| **第 4 篇** | [从理论到真机：裸机无损解包打到 1.35 TB/s、64 卡 196K 长上下文冲穿 BF16 显存墙](04_silicon_1350gbs_and_64gpu_196k.md) | 国产 96 GB 芯片 512-bit SIMD 大一统核 + 64 卡 125B 实录 | 排期更新 |
| **第 5 篇** | [大模型的 Q、K、V 究竟怎么被 INT4 化的？为什么前人做 3-bit / 2.5-bit 小数比特没做出我们的效果？](05_qkv_int4_vs_fractional_bits.md) | `Q/K/V` 性格剖析、前人 4 堵硬墙、RoPE 后正交 $`H_{128}`$ | [已发布](https://zhuanlan.zhihu.com/p/2118814807210121033) |
| **第 6 篇** | [“连续精度量化”究竟是怎么做到的？前人把重要 Token 抽出去加比特，为什么一放回 Attention 就全乱了？](06_continuous_precision_and_attention_order.md) | `Q/K/V` 分开调精、“原地叠楼”平行页 + `O(1)` 连续滑动位宽 | [已发布](https://zhuanlan.zhihu.com/p/2118814917578995657) |
| **第 7 篇** | [模型「结构」本身怎么被 INT4 化？消融完备了吗？最终形态是固定的吗？](07_pure_integer_architecture_and_ablation.md) | 拆掉 `RMSNorm/RoPE/Softmax/SwiGLU`、坦诚消融缺口与开放演化 | 排期更新 |
| **第 8 篇** | [UCMC-Ω 架构是如何被发现的？从“给浮点打量化补丁”到彻底删掉 RMSNorm、RoPE 与 SwiGLU](08_how_ucmc_omega_was_discovered.md) | 第一性原理审问 4 大浮点老器官与 `0.000000000000` 因果零泄露 | 排期更新 |
| **第 9 篇** | [UCMC-Ω 到底有哪些反直觉性质？从 309M 到 64.77B（64 卡全纯整数）的实测缩放天梯](09_ucmc_omega_properties_and_scaling.md) | 零 RoPE 4× 外推、240 层零 RMSNorm 稳幅与 `309M→64.77B` 总表 | 排期更新 |
| **第 10 篇** | [大模型如何无损压缩到理论极限？看懂压缩曲线上的「两个全局最优点」](10_lossless_compression_limit_and_two_optima.md) | BF16 指数水分 vs 香农尾数墙、`~12.0 bit` 无损与 `~4.2 bit` 功能最优点合二为一 | 排期更新 |

---

## 二、全栈十大前沿领域应用（第 11 – 20 篇）

| 篇目 | 文章标题（点击直读） | 核心看点与实测亮点 | 知乎连载 |
| :---: | :--- | :--- | :---: |
| **第 11 篇** | [网络传输：列式 INT4 比特平面如何重塑传输层？全面硬核对标 TCP 与 UDP](11_bitplane_networking_vs_tcp_udp.md) | `Q0` 严格高优 `P0+GF(256)` 零 `NaN` + `Q1` 拾荒泄洪、30% 丢包卡顿降 `18.6×` | 排期更新 |
| **第 12 篇** | [超算与科学计算：无原生 FP64 的 AI 芯片，如何用 INT4 跑出真 FP64（Staged 2.95×）甚至 FP128？](12_hpc_super_fp64_and_fp128.md) | 某国产芯片 Staged `1.753` / E2E `0.025 TFLOPS` FP64、Staged `0.415` / E2E `0.006` FP128、跨厂商 `SHA-256` 零漂移 | 排期更新 |
| **第 13 篇** | [向量数据库（BitPlane-ANN）：3,000 万次检索 0 误杀，比 FP32_Flat_CPP 快 7.35×（R1 8 线程）/ 5.355×（R3 8 线程），O(1) 降级快 73 万倍！](13_vector_database_bitplane_ann.md) | 严格区间上下界早停剪枝、100% Recall@10、AVX2/AVX-512/NEON C++ 核 | 排期更新 |
| **第 14 篇** | [3D 图形学（BitPlane-3DGS）：210 万高斯图元压 7.47×，不到一半字节击败 VQ-3DGS，253 µs 零拷贝 LoD！](14_3d_graphics_bitplane_3dgs.md) | 峰值门控 `Crest-Gated RHT-128`（4 场景 `65K–1.05M` 图元近等字节领先标量 INT4 `+20.3~+24.0 dB`）、编码快 `47.4×` | 排期更新 |
| **第 15 篇** | [虚拟现实与空间计算（BitPlane-VR）：眼动注视点双目解包 p99=7.15 ms、30% 丢包仅 1.25% 黑屏、10,000 帧物理零漂移！](15_virtual_reality_bitplane_vr.md) | 显存降 `6.53×`、调度仿真 120 Hz 零丢帧（未融合 E2E `141.04 ms`）、比 EEP 黑屏低 `18.6×`（点估计）、物理同步降 `69.33×` | 排期更新 |
| **第 16 篇** | [密码学、零知识证明与同态加密（ZeroFloat-ZKML）：去掉浮点后，R1CS 约束直降 6.00×（归档）/6.35×，FHE 深度暴降 9.33×！](16_cryptography_zerofloat_zkml.md) | BN254 有限域 `0` 比特逼近误差、归档 `19,236 vs 115,348`（`6.00×`）、Plonkish 查表缩 `52.2×`/`37.3×`、`5/5` 拦伪造 | 排期更新 |
| **第 17 篇** | [操作系统、渐进存储、弹性显存与金融级确定性审计（BitPlane-Store + Q32-Runtime）](17_os_storage_vmm_and_deterministic_audit.md) | `O_DIRECT` 冷启快 `7.36×`、CUDA VMM `16 ms` 回收 `66%` HBM、纯 CPU==GPU 逐比特审计 | 排期更新 |
| **第 18 篇** | [硬件芯片 RTL、内存控制器与依赖精度类型系统（rtl_ucmc_npu + BitPlane-DMA + BitPlane-Type）](18_hardware_rtl_dma_and_precision_types.md) | `0` FPU/SFU NPU 综合主频 `1.685×`（`364.3 MHz`）、`7.859×` TOPS/mm²、HBM3e 仿真 `3.347×`（10 档 `1.341×–4.067×`）、`10.5 万`次类型校验 `0` 违规 | 排期更新 |
| **第 19 篇** | [世界模型（World Models）与 JEPA：列式 INT4、无 RoPE 外推与零漂移物理如何补齐具身智能最后四块拼图？](19_world_models_and_jepa.md) | `P0/P1` 潜空间多尺度预测、`Q32` 千步零漂移推演、`UCMC-Ω` 4× 时间外推与 120 Hz 端侧随时截断 | 排期更新 |
| **第 20 篇** | [惊奇度门控（O(1) 记忆）与大模型强化学习（RL / GRPO / PPO）策略深度剖析](20_surprise_gating_and_rl_policy.md) | `458,760` 次进位降级 `0` 误差、`Qwen3-8B / Llama-3.1-8B` 32K KV 恒定 `40–46 MB`（省 `89.8×–94.9×`，`Qwen2.5-7B` 负结果 `0/3`） | 排期更新 |

---

## 三、地基证明、训练引擎、智能密度与诚实边界（第 21 – 27 篇）

| 篇目 | 文章标题（点击直读） | 核心看点与实测亮点 | 知乎连载 |
| :---: | :--- | :--- | :---: |
| **第 21 篇** | [为什么底层最优位宽偏偏是 INT4，而不是 INT2、INT3、INT6 或 FP4？（含 Hadamard vs FFT）](21_why_int4_beats_fp4_int3_int6_and_fft.md) | `FP4_E2M1` 鸽笼定理（`p_8 > 3.61%` 被反杀）、波峰因子比特税定律 `Theorem 1B`、7nm/45nm 综合相图与 `H_128` 零乘法频域 | 排期更新 |
| **第 22 篇** | [零浮点优化器（OrthFisherE8M0SRAdamW）：排掉 4,185× FP16 下溢大坑，纯整数千亿训练跑赢 BF16](22_zero_float_optimizer_and_e8m0_underflow.md) | `E8M0` 纯移位指数 + 无偏随机舍入 + 2 步 Newton-Schulz 正交化、状态压 `3.94×`、64 卡 125B `19/19` 步 Loss 全胜 BF16 | 排期更新 |
| **第 23 篇** | [智能密度定律（Theorem S9）与香农事实天花板：冷事实 ≤ 1 bit/bit vs 算法核冲破 13.5 bit/bit](23_intelligence_density_and_shannon_fact_ceiling.md) | 16 审计模型（`0.8B–358B`，AllINT4 $`\gamma=0.8929, R^2=0.9831`$ / 基线 $`\gamma=0.7852, R^2=0.9449`$ ）与 14 款 H20 子集（`0.8B–35B`，AllINT4 $`\gamma=0.8874, R^2=0.9629`$ / 基线 $`\gamma=0.8932, R^2=0.9301`$ ）、`Lab J v2` `153 万` OOD 比特与稀疏解耦 `10.21× / 126.5×` | 排期更新 |
| **第 24 篇** | [旧模型的“零训练无损换壳”（Theorem S10）：阻尼共形谐波核、共享嵌套词表与账面稳在 7.13 GB 的 32K 引擎](24_zero_training_structural_absorption_and_shared_vocab.md) | `Qwen3-8B` 3 抽检层（L0/18/35）吸收 `cosine=1.000000`（L35 `max_abs=0.01123`，`all_layers_bit_exact_pass=false`）、`32K` KV `45.84 MB`（`94.9×`，总显存两位小数读数稳在 `7.13 GB`）、词表砍半 `1.97×` | 排期更新 |
| **第 25 篇** | [千卡集群三大隐藏引擎：免反量化集合通信、随机矩阵理论（RMT）救场与多选背包下凸包定理](25_collectives_rmt_rescue_and_mckp_convex_hull.md) | `INT8` EP All-to-All `1.68×`、`E8M0` ReduceScatter `3.88×`、Matrix Bernstein `20/20` 逆转秩-1 对抗矩阵与 `Auto-MCKP` 跳级发现 | 排期更新 |
| **第 26 篇** | [坦白局：我们踩过的所有大坑、反例与“诚实负结果”总复盘](26_honest_negative_results_and_engineering_boundaries.md) | `(u,-u,u)` 溢出反例、Hopper `27B c=32` 算力墙（`0.81×`）、默认 BF16 `0/4` 自漂移、XPU 显存碎片坑与真机/综合/仿真三层透明总账 | 排期更新 |
| **第 27 篇 · 最新** | [维持大模型的智能，究竟需要多少 bit？——边际密度翻转定律、临界位宽 $`b^*(M,\epsilon)`$ 与 674,016 次全集盲测](27_margin_density_flip_law_and_bstar_phase_transition.md) | 零自由参数 Margin-Density Flip Law、6 模型 × 14,042 MMLU × 7 档精度（`6/6 R²=0.9971–0.9997`）、2,638 题全集 GSM8K 配对与 `E_top^act` 诚实证伪 | 排期更新 |
