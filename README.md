# allint4_kit

> **致歉与说明（2026-12-26）**  
> 本项目此前的文档、科普文章与部分实验叙述存在过度夸大项目作用与适用边界的问题，对此向所有关注、测试或阅读过本仓库的读者诚恳致歉。  
> 现已将已证伪、缺乏真实规模验证或存在夸大表述的模块与文档全部清理，仓库中仅保留数学或工程上相对清晰、可能具有一定实用或参考价值的组件及原始数据，供交流学习与批评指正。

列式 Radix-16 `INT4` 位平面算术、`Q32` 确定性整数累加、零浮点 `E8M0` 优化器、量化翻转律基准数据及相关窄领域原型库。

---

## 保留模块与作用

### 1. 核心库（`allint4/core/`）
| 模块 | 作用 |
|---|---|
| [zero_magic_slicing.py](allint4/core/zero_magic_slicing.py) | 列式无洞 Radix-16 位平面编解码、`H128` 哈达玛旋转与 `E8M0` 共享指数，支持 `O(1)` 丢弃高阶位平面。 |
| [q32_deterministic.py](allint4/core/q32_deterministic.py) | `Q32` 纯整数结合律累加与溢出守卫，用于跨 batch / 跨硬件 `0 ULP` 线性层确定性复现（商用浮点 GPU 吞吐慢于原生浮点）。 |
| [pure_int_lib.py](allint4/core/pure_int_lib.py) | `Q8..Q52` 动态定点纯 `int64` 基础算子库与源码零浮点 AST 审计工具。 |
| [int_nonlinear.py](allint4/core/int_nonlinear.py) / [triton_pure_int.py](allint4/core/triton_pure_int.py) | 纯 `int64` 的 `RMSNorm`、`SiLU` 与单遍 `E8M0` 移位在线 Softmax（CPU / Triton）。 |
| [zero_exp_attention.py](allint4/core/zero_exp_attention.py) | 无 `exp` 有限支集纯整数注意力核原型（`quad_inner` / `cubic_inner`）。 |
| [orthfisher_e8m0_adamw.py](allint4/core/orthfisher_e8m0_adamw.py) | 零浮点状态优化器（`2.03125 B/param`，相对 FP32 AdamW 压缩状态显存 `3.94×`）。 |
| [pure_int_train.py](allint4/core/pure_int_train.py) | 小模型纯整数端到端前向/反向/更新参考闭环（非商用 GPU 加速）。 |
| [layer1_jacobian_kl.py](allint4/core/layer1_jacobian_kl.py) | 方向雅可比量化 KL 估计器与层间误差耦合诊断工具。 |

### 2. NVIDIA CUDA 打包推理工具（`allint4/inference/` & `hardware/kernels/`）
| 模块 | 作用 |
|---|---|
| [convert.py](allint4/inference/convert.py) / [source_adapters.py](allint4/inference/source_adapters.py) | 将 `BF16/FP16/FP32/FP8/NVFP4/MXFP4` 权重离线打包为单份列式位平面 `safetensors`（支持多精度切分）。 |
| [run.py](allint4/inference/run.py) / [backend_ops.py](allint4/inference/backend_ops.py) / [verify.py](allint4/inference/verify.py) | NVIDIA CUDA (`__dp4a` / Triton) 与 CPU 回退推理运行器及校验工具（不含非 NVIDIA 加速器原生算子；高并发慢于原生 BF16 / MARLIN / QServe）。 |
| [kv_cache.py](allint4/inference/kv_cache.py) / [deltanet_ops.py](allint4/inference/deltanet_ops.py) / [multigpu_tp.py](allint4/inference/multigpu_tp.py) | `Blk32` 量化 KV Cache、DeltaNet 算子与张量并行辅助。 |
| [moe_bitplane_l3.py](allint4/inference/moe_bitplane_l3.py) / [pure_int_llm.py](allint4/inference/pure_int_llm.py) / [sandbox.py](allint4/inference/sandbox.py) | MoE 位平面分级加载原型、纯整数推理原型及零浮点沙箱检查。 |

### 3. 窄领域工程与硬件原型（`allint4/systems/`、`allint4/hpc/`、`hardware/rtl_*`）
| 模块 | 作用 |
|---|---|
| [bitplane_store.py](allint4/systems/bitplane_store.py) / [q32_runtime.py](allint4/systems/q32_runtime.py) / [cuda_bitplane_q32.cu](allint4/systems/cuda_bitplane_q32.cu) | 基于 `O_DIRECT` 与 CUDA VMM 的逐位平面冷启加载与显存回收原型。 |
| [precision_type_checker.py](allint4/systems/precision_type_checker.py) | 基于精确有理数/整数区间的依赖精度静态类型检查器（不含硬件代码生成）。 |
| [bitplane_ann.py](allint4/systems/bitplane_ann.py) / [bitplane_ann_core.cpp](allint4/systems/bitplane_ann_core.cpp) | CPU SIMD 确定性零误杀位平面向量检索原型（低中维有效，4096D 各向异性向量退化慢于 FP32）。 |
| [zerofloat_zkml.py](allint4/systems/zerofloat_zkml.py) / [spartan_hyrax_bn254.cpp](hardware/kernels/spartan_hyrax_bn254.cpp) | BN254 有限域零浮点 R1CS / Plonkish 小规模证明原型。 |
| [allint4_hpc.py](allint4/hpc/allint4_hpc.py) / [allint4_hpc_ext.cpp](allint4/hpc/allint4_hpc_ext.cpp) / [super_fp64_ir.py](allint4/hpc/super_fp64_ir.py) | 跨设备 `SHA-256` 确定性多切片高精度定点线性代数参考实现（仅作精度与确定性参考，吞吐不具竞争力）。 |
| [rtl_int4_datapath/](hardware/rtl_int4_datapath/) / [rtl_bitplane_dma/](hardware/rtl_bitplane_dma/) / [bitplane_dma_sim.py](allint4/systems/bitplane_dma_sim.py) | 可综合 Verilog-2001 `INT4` 乘加单元、`E8M0` 优化器单元与位平面 DMA 控制器（仅门级综合，非流片）。 |

### 4. 评测脚本、原始数据与文献审计（`benchmarks/`、`data/archive/`、`docs/`）
| 目录 / 文件 | 作用 |
|---|---|
| [benchmarks/reproduce_three_term_law.py](benchmarks/reproduce_three_term_law.py) / [eval_mmlu_fisher_pareto_h20.py](benchmarks/eval_mmlu_fisher_pareto_h20.py) | 复现 6 模型全量 MMLU（14,042 题）边际密度翻转律与 Fisher Pareto 评测。 |
| [benchmarks/train/](benchmarks/train/) / [benchmarks/hpc/](benchmarks/hpc/) | 短程训练与确定性 HPC 评测脚本。 |
| [data/archive/](data/archive/) | 10 个领域共 118 份脱敏原始实测 JSON（含完整 6 模型 MMLU / GSM8K 数据与 SHA-256 校验脚本 `query_archive.py`）。 |
| [docs/prior_art/](docs/prior_art/) | 647 篇 arXiv 文献账本、查询工具与 145 篇全文精读报告。 |
| [docs/audit/](docs/audit/) | 内部红队审查与自审勘误记录。 |

---

## 快速自检

```bash
./reproduce.sh stdlib-tests     # 纯 Python 标准库单测（71 项）
./reproduce.sh all-cpu-tests    # 标准库 + NumPy HPC + C++ SIMD ANN 单测
./reproduce.sh archive-verify   # 校验 data/archive/ 全部 118 份 JSON 的 SHA-256
./reproduce.sh torch-tests      # PyTorch / Transformers 推理与核心单测（61 项）
```
