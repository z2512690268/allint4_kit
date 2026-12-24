# 🧭 AllINT4 十大计算机领域专家直达索引

**简体中文** | [English](README.en.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md)

[← 返回中文主目录](../../README.md) · [全栈 13 领域实测与诚实边界](../RESULTS.zh-CN.md) · [全平台移植指南](../PORTING_GUIDE.zh-CN.md)

**同一块底层地基革命**——用**列式 Radix-16 `INT4` 比特平面 + 零魔数 $`\tau^*(K)`$ + 精确 `int64` (`Q32`) 可结合累加 + 零浮点原生架构**取代传统行式 IEEE-754 浮点数——同时击穿了现代计算机科学 **10 大核心领域**的瓶颈。

点击你的专业方向，2 分钟直达本领域**核心痛点、突破机理、实测数据、诚实边界与一行可运行代码**：

| 序号 | 计算机领域 | 专属专家指南 | 核心代码 / RTL 入口 | 已验证代表性收益 |
| :-: | :--- | :--- | :--- | :--- |
| **01** | **大模型推理、纯整数训练与原生架构** | [01_llm_inference_and_training.md](01_llm_inference_and_training.md) | [allint4/core/](../../allint4/core/) · [allint4/inference/](../../allint4/inference/) | `24` 物理导出模型省 `2.48 TB`（`2.31×`；`25` 模型熵估算总库）；64×某国产芯片 125B SFT 方案一 `20/20` 提速（`-5.71%`），方案二 **`19/19` 步降损 `-4.9%` 且更快**；`UCMC-Ω v2` `309M/1B/7B` 全面领先 |
| **02** | **高性能计算与超 FP64 / FP128 科学计算** | [02_hpc_super_fp64.md](02_hpc_super_fp64.md) | [allint4/hpc/](../../allint4/hpc/) | 无 FP64 的 某国产芯片 跑出 **`1.753` Staged / `0.025` E2E TFLOPS** 真 FP64（Staged 口径 H20 原生 `2.95×`）、`N=512` `0`-ULP FP64/FP128、百万 PDE 与混沌多体 **H20==某国产芯片 `SHA-256` 完全一致** |
| **03** | **向量数据库与零误杀检索** | [03_vector_databases.md](03_vector_databases.md) | [bitplane_ann.py](../../allint4/systems/bitplane_ann.py) · [bitplane_ann_core.cpp](../../allint4/systems/bitplane_ann_core.cpp) | **`3,000 万`次精确检测 `0` 误杀**（6/6 对抗 IEEE-754 反例加固）、GIST-1M 对比 `FP32_Flat_CPP` 快 **`7.35×`（R1 8T）/ `5.355×`（R3 8T）/ `3.449×`（R3 1T）**、`O(1)` 零拷贝降级 |
| **04** | **操作系统、渐进存储、弹性显存与监管审计** | [04_os_storage_and_determinism.md](04_os_storage_and_determinism.md) | [bitplane_store.py](../../allint4/systems/bitplane_store.py) · [q32_runtime.py](../../allint4/systems/q32_runtime.py) | 8 线程 `O_DIRECT` 冷启快 **`5.91×–7.36×`**；CUDA VMM `0.78–16.38 ms` 回收 **`49.6%–66.3%`** HBM；4 维 **`0.00e+00` 漂移**与 `GPU==CPU` 复算 |
| **05** | **分布式网络、集合通信与抗丢包传输** | [05_networking_and_collectives.md](05_networking_and_collectives.md) | [bitplane_comm.py](../../allint4/systems/bitplane_comm.py) · [bitplane_pet_comm.py](../../allint4/systems/bitplane_pet_comm.py) | 零反量化 `INT8` EP All-to-All 快 **`1.68×`**；渐进 Checkpoint 线性层线速缩减 **`3.879×`**（全模型 `3.034×`；实测含重建 E2E TTFT `0.943×` netregime / `0.266×` NVLink）；`GF(256)` 35% 丢包 `0` 错 |
| **06** | **计算机体系结构、内存控制器与零浮点芯片** | [06_hardware_rtl_and_asic.md](06_hardware_rtl_and_asic.md) | [rtl_ucmc_npu/](../../hardware/rtl_ucmc_npu/) · [rtl_bitplane_dma/](../../hardware/rtl_bitplane_dma/) | **18 个可综合 Verilog 模块**：零浮点 `UCMC-Ω` 核心（**`100%` 消除 SFU、ASAP7 峰值 `7.859× TOPS/mm²` / `4.938× TOPS/W`、309M 端到端 `2.207×`**）；`BitPlane-DMA` `584.7 MHz`（`1.66%`/`1.71%` SRAM） |
| **07** | **计算机图形学与渐进式 3D 高斯泼溅** | [07_3d_graphics_3dgs.md](07_3d_graphics_3dgs.md) | [bitplane_3dgs.py](../../allint4/systems/bitplane_3dgs.py) | 峰值门控 `RHT-128` + 2D 渐进 3DGS：真 H20 GPU **210 万图元 `7.47×` 总显存压缩（`66.29 MB`；CUDA alloc `65.73 MB` = `7.53×`）**、解码 `314.6M G/s`、`253 µs` 零拷贝 LoD、`0`-ULP FP16 |
| **08** | **虚拟现实、注视点 120 Hz 渲染与多人物理** | [08_virtual_reality_xr.md](08_virtual_reality_xr.md) | [bitplane_vr.py](../../allint4/systems/bitplane_vr.py) | 真 H20 210 万图元注视点降显存 **`6.48×–6.53×`**、双目解包 **`p99=7.15 ms`**（调度仿真 `0.00%` 丢帧；未融合 E2E `141.04 ms`）、30% 丢包黑屏 **`1.25%`**（35% 为 `3.5%`）、`Q32` 万帧零漂移降同步带宽 **`69.33×`** |
| **09** | **密码学、零知识机器学习证明与同态加密** | [09_cryptography_zkml_fhe.md](09_cryptography_zkml_fhe.md) | [zerofloat_zkml.py](../../allint4/systems/zerofloat_zkml.py) | 真实 BN254 R1CS/Plonkish 电路编译器：**`0` 比特逼近误差**、归档 R1CS 少 **`6.00×`**（早期配置 `6.35×`）、查表小 **`52.2×`**（早期 `37.3×`）、FHE 深度降 **`9.33×`** |
| **10** | **编程语言、精度类型系统与形式化验证** | [10_programming_languages_verification.md](10_programming_languages_verification.md) | [precision_type_checker.py](../../allint4/systems/precision_type_checker.py) | 依赖比特平面类型检查器：**`105,000` 次对抗 `0` 违规**（拦 `5,788` 次溢出）、Llama/Qwen/HPC 降算力 **`1.8×–5.3×`**、小图达全局最优 **`100%`（`200/200`）** |

> **📚 分方向技术报告（严格审核中）：** 各领域独立技术报告均正在进行多轮独立对抗审稿（特别致谢 **GPT-6.3-Astra (xhigh)** 的严格零反例核验），将在每一处公式、基线规约与诚实边界全部清零后再陆续公开。
