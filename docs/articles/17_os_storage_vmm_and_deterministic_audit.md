# 【INT4 统一计算系列 · 第 17 篇】操作系统、渐进存储、弹性显存与金融级确定性审计（`BitPlane-Store` + `Q32-Runtime`）

<!-- SERIES_NAV_START -->
> **📚 [INT4 统一计算 26 篇全集总目录](README.md)** · [论文 arXiv:2612.34098](https://arxiv.org/abs/2612.34098) · [开源仓库](../../README.md) · [在线演示](https://z2512690268.github.io/allint4-live-demo/)  
> **快速跳转**：[第1篇](01_columnar_int4_bitplanes.md) · [第2篇](02_universal_functions_on_int4.md) · [第3篇](03_zero_magic_closed_form_ldexp.md) · [第4篇](04_silicon_1350gbs_and_64gpu_196k.md) · [第5篇](05_qkv_int4_vs_fractional_bits.md) · [第6篇](06_continuous_precision_and_attention_order.md) · [第7篇](07_pure_integer_architecture_and_ablation.md) · [第8篇](08_how_ucmc_omega_was_discovered.md) · [第9篇](09_ucmc_omega_properties_and_scaling.md) · [第10篇](10_lossless_compression_limit_and_two_optima.md) · [第11篇](11_bitplane_networking_vs_tcp_udp.md) · [第12篇](12_hpc_super_fp64_and_fp128.md) · [第13篇](13_vector_database_bitplane_ann.md) · [第14篇](14_3d_graphics_bitplane_3dgs.md) · [第15篇](15_virtual_reality_bitplane_vr.md) · [第16篇](16_cryptography_zerofloat_zkml.md) · **第17篇(本篇)** · [第18篇](18_hardware_rtl_dma_and_precision_types.md) · [第19篇](19_world_models_and_jepa.md) · [第20篇](20_surprise_gating_and_rl_policy.md) · [第21篇](21_why_int4_beats_fp4_int3_int6_and_fft.md) · [第22篇](22_zero_float_optimizer_and_e8m0_underflow.md) · [第23篇](23_intelligence_density_and_shannon_fact_ceiling.md) · [第24篇](24_zero_training_structural_absorption_and_shared_vocab.md) · [第25篇](25_collectives_rmt_rescue_and_mckp_convex_hull.md) · [第26篇](26_honest_negative_results_and_engineering_boundaries.md)  
> ⬅️ 上一篇：[第 16 篇 · 密码学、零知识证明与同态加密（`ZeroFloa...](16_cryptography_zerofloat_zkml.md) | 📚 [返回 26 篇总目录](README.md) | ➡️ 下一篇：[第 18 篇 · 硬件芯片 RTL、内存控制器与依赖精度类型系统（...](18_hardware_rtl_dma_and_precision_types.md)
<!-- SERIES_NAV_END -->

---

大模型上线生产环境后，基础设施团队天天被三个极其现实的系统噩梦折磨：

1. **冷启动慢到怀疑人生**：一个千亿参数模型权重几百 GB，容器扩容重启时必须把整份 BF16 权重从磁盘全读进显存，动辄卡住几分钟才能吐出第一个 Token（TTFT 灾难）；
2. **高并发流量突增直接 OOM 雪崩**：突然涌进一批 128K 长上下文请求，KV Cache 暴涨 20 GB，传统显存池除了把请求踢掉或直接 OOM 崩进程，毫无办法；
3. **跨卡/跨批“薛定谔输出”（金融与医疗审计噩梦）**：在默认 BF16 下，哪怕权重 1 比特不差，**同一句提示词在 `Batch=1` 和 `Batch=32`、或者 `TP=1` 和 `TP=4` 下跑出来的结果居然不一样**（我们在 H20 真机实测 `Qwen3-8B` 默认 BF16，1024-token 长生成连续两次完全一致率甚至是 **`0 / 4`**！）——这在需要严格复现的金融风控与合规审计场景里是绝对红线！

把列式 `INT4` 比特平面下沉到操作系统 `O_DIRECT` 文件系统、GPU 虚拟内存（CUDA VMM）和 `Q32 int64` 确定性运行时后，这三大生产噩梦被**一套统一系统彻底终结**！

---

## 一、三大系统级武器

### 1. `4 KiB` 对齐 `O_DIRECT` 渐进式存储（`BitPlane-Store`）：冷启动快 `5.91× – 7.36×`！
* 磁盘上的模型权重严格按 `4 KiB` 操作系统物理页对齐，纵向拆成 **`P0`（4-bit 启动层）**、**`P1`（精修层）**、**`P2`（无损尾层）**；
* 容器冷启动时，只需用 `O_DIRECT` 先把极轻的 `P0` 层加载进显存，**立刻就能对外提供服务吐出首字**；同时后台异步流式把 `P1 / P2` 读入，在 **`4.3 ms` 内原子切换升级至 Tier-3 满平面精度**（归档实测 `PPL 34.098 vs 34.0988`，保留两位小数同为 `34.10`，`KL = 0.001181`，Top-1 一致率 `98.05%`）！

### 2. CUDA VMM 物理页零拷贝弹性显存回收：**`0.78 – 16.38 ms` 瞬间腾出 `66.3%` 显存，抗住 `+20 GiB` 突增 `0` OOM！**
* 把权重与 KV Cache 的 `P0 / P1 / P2` 分别映射到独立的 **CUDA VMM `2 MiB` 物理显存页**；
* 一旦突发高并发让 KV Cache 瞬间暴涨 `+20 GiB`，操作系统/运行时无需在线重定量、无需拷贝显存，只需直接 `cuMemUnmap` 释放掉 `P2 / P1` 精修平面对应的物理页——**`0.78 – 16.38 ms` 内瞬间收回 `49.6% – 66.3%` 显存**（比在线重定量快 **`65× – 74×`**），**`8.30 ms` 平稳扛住 `+20 GiB` KV 突增 `0` OOM！**

### 3. `Q32 int64` 逐比特零漂移审计运行时（`Q32-Runtime`）：**纯 CPU 监管复算 == GPU 集群逐比特一致！**
* 矩阵乘改用渐进 1/2/3 平面 CUDA `__dp4a` 整数点积 + **`Q32 int64` 精确整数累加**；
* 因为整数加法严格满足结合律，无论 **`Batch = 1..64`**、**`TP = 1..4`**、**`DP = 1..4`** 还是 Prefill/Decode 怎么切分，四维漂移全部严格为 **`0.000000e+00`**！
* **最硬核的合规审计能力**：监管机构根本不需要买昂贵的 GPU 集群去复核——拿一台普通纯 CPU 服务器跑一遍监管复算，**纯 CPU 输出与 4× H20 GPU 集群输出逐比特 100% 一致**，而线上审计额外开销仅 **`+2.7% ~ +10.4%`**！

---

## 二、4× NVIDIA H20 真机实测战绩与诚实边界

| 系统维度 | 4× H20 真机实测结果 | 对比基线 |
|---|---|---|
| **冷启动 TTFT（`BitPlane-Store`）** | **快 `5.91× – 7.36×`**（对比同 8 线程 `O_DIRECT` BF16 快 `2.01×–3.70×`） | `4.3 ms` 原子升级至 Tier-3（`PPL 34.098 vs 34.0988`，两位小数相同、`KL=0.001181`、Top-1 `98.05%`） |
| **CUDA VMM 弹性显存回收** | **`0.78 – 16.38 ms`** 零拷贝回收 **`49.6% – 66.3%` HBM** | 比在线重定量快 **`65× – 74×`**，`8.30 ms` 抗 `+20 GiB` 突增 `0` OOM |
| **四维确定性（`B / TP / DP / 重放`）** | 80 层 70B `TP=1 == TP=2 == TP=4` **`0.000000e+00` 漂移** | 默认 BF16 1024-tok 连跑两次完全一致率仅 `0/4` |
| **跨硬件监管复算审计** | **纯 CPU == GPU 逐比特 100% 一致** | 审计运行时开销仅 `+2.7% ~ +10.4%` |

* **诚实边界**：CUDA VMM 的物理显存解绑要求按硬件 `2 MiB` 页粒度对齐；当前 `Q32` 确定性审计内核基于 CUDA `__dp4a` 整数指令实现，将其进一步下沉进 Hopper Tensor Core `mma` 主循环以冲刺超大 Batch Prefill 峰值吞吐，属于下一阶段算子优化工作。

---

## 三、30 秒本地一键复现

```bash
git clone https://github.com/z2512690268/allint4_kit.git
cd allint4_kit
python3 allint4/systems/bitplane_store.py
python3 allint4/systems/q32_runtime.py
```

<!-- SERIES_FOOTER_START -->
---

⬅️ 上一篇：[第 16 篇 · 密码学、零知识证明与同态加密（`ZeroFloa...](16_cryptography_zerofloat_zkml.md) | 📚 [返回 26 篇总目录](README.md) | ➡️ 下一篇：[第 18 篇 · 硬件芯片 RTL、内存控制器与依赖精度类型系统（...](18_hardware_rtl_dma_and_precision_types.md)
<!-- SERIES_FOOTER_END -->
