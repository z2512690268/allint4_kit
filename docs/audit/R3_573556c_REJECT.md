# AllINT4 Kit 独立终局审计报告

**第三轮独立复核 · 只读审计 · 2026-12-23**

| 审计属性 | 结果 |
|---|---|
| **最终裁决** | **REJECT** |
| 目标提交 | `573556c0b975e8f9389cabf50f1bf02fec689426` |
| 对照提交 | `795b4978bc4cdd98da5ce5a3c3e38d56e0061c1e` |
| 初始提交 | `649dfacd0d3a07a4962a22e726e76cc763c290ad` |
| HEAD 与本地 `origin/main` | 均严格等于目标提交 |
| 跟踪文件完整性 | **476/476 通过** |
| 本轮变更重放 | **21/21 文件逐字节一致** |
| 工作区 | 审计前、审计后均干净 |
| 仓库既有测试 | **159 项通过**，各套件及运行方式见下文 |
| Verilog 综合 | **19/19 文件通过 Yosys 通用综合及结构检查** |
| SAT | **25 项性质或定向证明通过** |
| UCMC RTL 与黄金模型差分 | **1,280 个时钟步，161,440 个输出位，0 差异** |
| 归档 JSON | **196/196 通过严格解析及清单核验** |
| 本轮确认的未闭环 P0 | **0 项** |
| 本轮确认的必须修复 P1 | **13 项** |
| 专用硬件签核 | 尚需 H20、Domestic-Accel、实际多卡互联及 PDK 环境 |
| 审计方式 | 独立、单一路径、未修改仓库文件 |

---

## 一、终局裁决

# **REJECT**

目标提交确实修复了上一轮发现的多项关键问题。其中，**RTL FIFO 原子背压、优化器次正规步长、版本化 HF sidecar 文件解析、CleanEngine 去重存储核算，以及部分 Transformers 5.27.1 接口兼容问题，均取得了可独立复现的实质性改善。**

特别是上一轮的 `R-P0-01`，本轮已经通过原子接收、计数守恒、背压活性、环形队列指针一致性、未消费槽位保护及定向端到端负载守恒验证。我没有发现足以维持该项 P0 裁决的证据。

但是，本轮新增的对抗测试又发现了 **13 项必须修复的 P1**，涉及显存安全判定、真实物理包核算、极值数值正确性、跨样本掩码隔离、长上下文空间复杂度、缓存生命周期、CUDA 快速路径、Domestic-Accel 多块计算及真实 Transformers 模型推理。

其中若干问题已直接在本机 CPU 上触发错误输出、无穷值、NaN 或运行时异常，无须依赖对 GPU 行为的推测。

根据本次审稿要求，只要存在一项未闭环 P1，就不能签发全仓 ACCEPT。

### 1.1 阻断项总览

| 编号 | 级别 | 必须修复的问题 | 证据 |
|---|---|---|---|
| F-P1-01 | P1 | Auto-KV 求解器施加静态显存上限，但工作负载检查仍可错误返回 `SAFE` | CPU 实跑、独立字节复算 |
| F-P1-02 | P1 | UCMC 物理包格式和实际字节变化未传递至 Bootstrap 安全预算 | 真实 Llama 完整权重转换 |
| F-P1-03 | P1 | `2^125` 权重通过打包后，CleanEngine 前向产生 NaN/Inf，KV 逆旋转发生近 8 倍失真 | CPU 实跑 |
| F-P1-04 | P1 | AWQ 逆缩放仍能使有限输入的 UCMC 反量化结果变为 Inf | CPU 实跑 |
| F-P1-05 | P1 | 一个 batch 或 attention head 的掩码能够改变另一个 batch/head 的输出 | CPU 实跑 |
| F-P1-06 | P1 | CUDA Flash 快速路径错误丢弃混合全开行与因果行掩码 | 实际 Python 分派捕获、CUDA 源码核对 |
| F-P1-07 | P1 | 一维掩码触发平方级临时张量，破坏长上下文分块内存约束 | TorchDispatch 实测 |
| F-P1-08 | P1 | AllINT4 物理缓存持续持有完整原始 prefill，存储接口漏计其字节 | CPU 实跑、底层 storage 去重 |
| F-P1-09 | P1 | 32-token 封块清理后，普通单 token 解码仍能静默改变输出 | CPU 实跑 |
| F-P1-10 | P1 | Domestic-Accel 单尾块已修复，多块 softmax/PV 仍与通用路径不一致 | Triton 源码 CPU 重放、独立算式 |
| F-P1-11 | P1 | 顶层脚本导入方式与新增相对导入不兼容，影响 CUDA Flash 和 KV Proxy | CPU 导入复现、分派捕获 |
| F-P1-12 | P1 | ColdCache 淘汰后，真实 Transformers 默认 RoPE 位置重复 | 未修改的真实 Qwen3、Llama |
| F-P1-13 | P1 | Transformers 5.27.1 的 GQA 折叠路径与封块查询检查不兼容 | 未修改的真实 Qwen3、Llama |

---

## 二、审计环境与证据等级

### 2.1 实际运行环境

| 组件 | 本机实测 |
|---|---|
| 操作系统 | macOS 27.0.1，Build 26A434 |
| CPU 架构 | arm64 |
| 系统 Python | 3.9.6 |
| 数值计算 Python | 3.12.16 |
| PyTorch | 2.9.1 |
| NumPy | 2.5.5 |
| Transformers | **5.27.1** |
| C++ 编译器 | Apple Clang 21.0.0 |
| RTL 工具 | YoWASP Yosys 0.72，Git `fef57373c` |
| JavaScript | 系统 JavaScriptCore `jsc` |
| CUDA 可用性 | `torch.cuda.is_available() == False` |
| NVIDIA H20 | 不可用 |
| 某国产 AI 芯片 | 不可用 |
| DomAccel SDK | 缺少 `xpu/runtime.h` |
| PDK、物理设计签核工具 | 未提供 |

### 2.2 证据等级

| 等级 | 定义 |
|---|---|
| **A-SAT** | 对确定的布尔/时序性质使用 Yosys SAT 求解，结果为 `SUCCESS`。证明范围以实际输入约束和时序深度为限。 |
| **A-CPU** | 本机运行目标提交代码，直接观察返回值、异常、张量、底层存储或模型输出。 |
| **A-Native** | 本机实际调用已有原生动态库，或者使用 Clang 对目标源码进行编译期检查。 |
| **B-Gate** | 读取目标 RTL 的综合网表，在独立门级时序解释器中逐拍执行，与 Python 黄金模型比较。 |
| **B-Replay** | 提取目标 Triton、CUDA 或 JavaScript 的实际算式，进行 CPU 或分派层重放。 |
| **B-I/O** | 保留业务代码和断言，使用内存文件系统或进程内调用替代只读沙盒不允许的写盘行为。 |
| **C-Static** | 源码、调用链、配置、数学公式、文档和归档之间的静态交叉核对。 |
| **D-Hardware** | 必须通过真实 GPU、DomAccel、多卡集群或物理设计环境取得的证据。 |

### 2.3 只读执行约束

整个审计使用以下环境原则。

```bash
export PYTHONDONTWRITEBYTECODE=1
export GIT_OPTIONAL_LOCKS=0
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
```

审计期间未执行 `git checkout`、`git reset`、`git clean`、依赖安装、仓库文件写入或提交操作。

以下运行细节关系到证据边界。

- PyTorch Dynamo 所需的临时 Python 模块在内存中生成。
- Transformers 5.27.1 使用本机已有依赖，模型使用真实随机初始化的 Qwen3 和 Llama。
- 没有修改 Transformers 的模型前向代码、缓存更新 ABI、注意力计算或 RoPE 位置生成逻辑。
- YoWASP 使用内存脚本和禁用临时缓存写入的运行包装，Yosys WASM 核心保持原样。
- BitPlane-FS 写盘、目录切换及故障注入使用内存文件系统。互斥测试仍调用实际 `fcntl.flock`。
- HPC 在禁用扩展和加载已有扩展两种模式下分别执行。没有重新构建仓库中的动态库。
- CPU 烟测保留真实模型、真实量化、真实 safetensors 序列化、真实推理及原测试断言，磁盘操作和子进程边界使用内存替身。

因此，本报告不将文件系统故障注入等同于真实设备断电恢复，也不将 Triton CPU 重放等同于 Domestic-Accel 实机执行。

---

## 三、基线及仓库完整性

### 3.1 Git 对象与工作区

执行以下检查。

```bash
git rev-parse HEAD
git rev-parse origin/main
git rev-parse 795b497
git status --porcelain=v1 -uall
git diff --check 795b497..573556c
git fsck --no-dangling --no-reflogs --no-progress 573556c
```

结果如下。

```text
HEAD
573556c0b975e8f9389cabf50f1bf02fec689426

origin/main
573556c0b975e8f9389cabf50f1bf02fec689426

795b497
795b4978bc4cdd98da5ce5a3c3e38d56e0061c1e

git status --porcelain=v1 -uall
<empty>

git diff --check
<empty>

git fsck
<empty>
```

网络受限，本次验证了本地远程跟踪引用 `origin/main`，没有重新连接远程 Git 服务查询实时引用。

### 3.2 476 份跟踪文件对象核验

对 `git ls-tree -rz HEAD` 中每一个文件，重新读取工作树字节并计算 Git blob 对象摘要。

```python
from pathlib import Path
import hashlib
import subprocess

tree = subprocess.check_output(
    ["git", "ls-tree", "-rz", "HEAD"]
).split(b"\0")

checked = 0
for item in tree:
    if not item:
        continue
    meta, name = item.split(b"\t", 1)
    expected = meta.split()[2].decode()
    data = Path(name.decode()).read_bytes()
    actual = hashlib.sha1(
        b"blob " + str(len(data)).encode() + b"\0" + data
    ).hexdigest()
    assert actual == expected
    checked += 1

assert checked == 476
```

**结果为 476/476 一致。**

| 文件类型 | 数量 |
|---|---:|
| Python | 108 |
| JSON | 205 |
| Markdown | 72 |
| MP3 | 46 |
| Verilog | 19 |
| CUDA | 11 |
| C++ | 6 |
| Shell | 2 |
| PDF | 2 |
| TXT | 2 |
| HTML | 1 |
| 无扩展名 | 2 |
| **合计** | **476** |

额外检查结果：

- 全部 108 个 Python 文件通过内存 `compile()`。
- Verilog 文件中识别出 42 个 `module` 声明。
- 45 个 benchmark Python 文件全部纳入静态检查。
- 两个 Shell 文件均通过 `bash -n`。
- 仓库中已有三个 Git 忽略的本机动态库，分别用于 HPC、ANN 和 CPU SIMD。它们不属于上述 476 个 Git 对象。

### 3.3 `795b497..573556c` 全部变更

实际变更统计：

```text
21 files changed, 542 insertions(+), 212 deletions(-)
```

本次逐文件读取旧版 Git blob、解析 unified diff 的全部 hunk，在内存中重放后与目标工作树文件逐字节比较。

| 文件 | 新增 | 删除 | 重放 |
|---|---:|---:|---|
| `allint4/hpc/allint4_hpc.py` | 15 | 2 | 通过 |
| `allint4/inference/backend_ops.py` | 144 | 102 | 通过 |
| `allint4/inference/convert.py` | 7 | 3 | 通过 |
| `allint4/inference/kv_cache.py` | 31 | 13 | 通过 |
| `allint4/systems/bitplane_store.py` | 13 | 4 | 通过 |
| `allint4/systems/ucmc_silicon_sim.py` | 4 | 3 | 通过 |
| `allint4/ucmc/auto_kv_budget.py` | 30 | 8 | 通过 |
| `allint4/ucmc/ucmc_clean_engine.py` | 59 | 25 | 通过 |
| `allint4/ucmc/ucmc_converter.py` | 101 | 13 | 通过 |
| `benchmarks/README.md` | 1 | 1 | 通过 |
| `benchmarks/hpc/exp_hpc_dom_accel_true_fp64_unlock.py` | 10 | 4 | 通过 |
| `benchmarks/hpc/hpc6_7_8_quad_fsm_bitplane.py` | 6 | 0 | 通过 |
| `data/archive/README.md` | 1 | 1 | 通过 |
| `demo/index.html` | 3 | 3 | 通过 |
| `docs/articles/12_hpc_super_fp64_and_fp128.md` | 1 | 1 | 通过 |
| `docs/domains/02_hpc_super_fp64.md` | 1 | 1 | 通过 |
| `hardware/kernels/dom_accel_triton_ops.py` | 60 | 12 | 通过 |
| `hardware/rtl_int4_datapath/README.md` | 1 | 1 | 通过 |
| `hardware/rtl_int4_datapath/cluster4_i4c_pipe4_arb4_sh7.v` | 9 | 7 | 通过 |
| `hardware/rtl_ucmc_npu/ucmc_e8m0_opt_unit.v` | 7 | 6 | 通过 |
| `tests/test_v22_training_and_ucmc.py` | 38 | 2 | 通过 |

**完整性结论：基线成立，21 个文件的变更与目标提交完全一致。**

---

## 四、全量既有测试及补充实测

### 4.1 既有测试计数

| 测试文件 | 实跑数量 | 结果 |
|---|---:|---|
| `tests/test_auto_bootstrap.py` | 14 | PASS |
| `tests/test_core_5tracks.py` | 5 | PASS |
| `tests/test_bitplane_comm.py` | 6 | PASS |
| `tests/test_bitplane_dma.py` | 7 | PASS |
| `tests/test_zerofloat_zkml.py` | 6 | PASS |
| `tests/test_precision_type_checker.py` | 35 | PASS |
| `tests/test_ucmc_silicon.py` | 16 | PASS |
| `tests/test_bitplane_vr.py` | 15 | PASS |
| **标准库套件小计** | **104** | **PASS** |
| `tests/test_bitplane_3dgs.py` | 7 | PASS |
| `tests/test_core.py` | 6 | PASS |
| `tests/test_allint4_hpc.py` | 11 | PASS |
| `tests/test_bitplane_and_q32.py` | 8 | PASS |
| `tests/test_v22_training_and_ucmc.py` | 11 | PASS |
| `tests/test_bitplane_ann.py` | 12 | PASS |
| **总计** | **159** | **PASS** |

计数说明：

1. `test_bitplane_3dgs.py` 和 `test_bitplane_ann.py` 通过其脚本入口实际执行，避免 unittest discovery 发现零项时误报通过。
2. 两种 HPC 后端的重复执行没有重复计入 159。
3. 文件系统依赖的测试在前述内存 I/O 环境运行。
4. 单独的 CLI 烟测、独立差分、SAT、压力测试和本报告新增的 13 个反例均未计入 159。

**159 个既有测试全部通过，与本次 REJECT 裁决同时成立。** 当前测试集尚未覆盖下文列出的输入组合。

### 4.2 数值、原生接口和系统模块

| 项目 | 实测结果 |
|---|---|
| Q32 Fraction 随机差分 | 20,000 个向量，6,654 个精确域、13,346 个 OOD，0 mismatch |
| Deferred-offset INT4 | 全 65,536 对组合及原有边界检查通过 |
| BF16 Radix-16 exact codec | 65,536/65,536，0 位错，观测压缩比 1.423× |
| OrthFisher FP32/BF16 状态恢复 | 零浮点持久张量，压缩比 3.94× |
| OrthFisher tiny-gradient | 20 步相对差 `3.37e-03` |
| HPC 纯 NumPy | 11/11 通过 |
| HPC 已有 C++ 动态库 | 11/11 通过 |
| ANN | 12/12 通过 |
| `benchmarks/smoke_test.py` | 3 项通过，包含 41.95 dB、100 seeds、`3.76e-16` |
| CPU simulator | 观测 `264.024 nJ` 与 `8.358 nJ` |
| 多模态 codec-test | 通过 |
| T6 独立整数参考 | 90 组输入，0 差异 |

原生 HPC 长度检查通过直接调用 `allint4_exact_superacc_dot_checked` 验证。

| 输入 | 返回值 | `out_err` |
|---|---:|---:|
| 长度 2 对长度 1 | NaN | 1 |
| 非零长度、空指针 | NaN | 1 |
| 两个负长度 | NaN | 1 |
| 两个零长度 | 0 | 0 |
| `[1.25,-2]` 与自身 | 5.5625 | 0 |

### 4.3 C++ 编译期验证

执行 Clang C++17 语法及类型检查，关闭浮点乘加收缩。

```bash
clang++ -std=c++17 -ffp-contract=off -fsyntax-only <source.cpp>
```

| 文件 | 结果 |
|---|---|
| `allint4/hpc/allint4_hpc_ext.cpp` | PASS |
| `allint4/systems/bitplane_ann_core.cpp` | PASS |
| `hardware/kernels/cpu_simd_g128_gemm.cpp` | PASS |
| `hardware/kernels/spartan_hyrax_bn254.cpp` | PASS |
| `hardware/kernels/dom_accel_triton_ops.py` | 缺少 DomAccel SDK |
| `hardware/kernels/dom_accel_triton_ops.py` | 缺少 DomAccel SDK |

后两份文件的编译阻断均为：

```text
fatal error: 'xpu/runtime.h' file not found
```

没有据此认定目标 C++ 源码存在编译缺陷。必须在具备对应 SDK 的环境中完成验证。

### 4.4 Epoch-RCU 升级与驱逐

目标文件：

- `allint4/systems/q32_runtime.py:445–483`
- `allint4/systems/q32_runtime.py:690–737`
- `tests/test_bitplane_and_q32.py:240–342`

既有 25 个 `sys.settrace` 交错及并发压力测试通过。

独立增加六线程压力：

- 两个升级线程。
- 两个驱逐线程。
- 两个读取线程。
- 每线程 200 轮。
- 升级线程在 `begin_upgrade()` 和 `finish_upgrade_dma()` 之间主动让出执行时间。
- 使用实际 `commit_upgrade` 和 `evict_to_tier`。
- 在转换互斥区核验 plane 指针及 tier 不变量。

本次观测：

```text
upgrade attempts = 400
committed        = 390
exceptions       = 0
threads alive    = 0
```

另外 10 次升级被代际隔离机制拒绝。并发调度导致具体成功次数可变化。

**结论：原 CPU 交错反例闭环。** CUDA stream、DMA 提交与 VMM 回收仍需设备实测。

### 4.5 BitPlane-FS 故障注入

目标文件：

- `allint4/systems/bitplane_store.py:457–489`
- `allint4/systems/bitplane_store.py:674–834`
- `allint4/systems/bitplane_store.py:896–922`

在原测试的真实业务逻辑上，将第三代模型的 `tokenizer.json` 删除，确保旧代根目录仍保留第二代同名 sidecar。

| 注入点 | 核验结果 |
|---|---|
| 首次 `safe_open` 失败 | 保持旧代 |
| `post_meta_pre_extents` | 保持旧代、恢复通过 |
| `mid_extent` | 保持旧代、恢复通过 |
| `post_extents_pre_manifest` | 保持旧代、恢复通过 |
| `truncated_manifest_tmp` | 保持旧代、恢复通过 |
| `post_commit_pre_root_sync` | 已提交第三代，缺失 tokenizer 不回退旧代 |
| 恢复后旧 sidecar 清理 | 通过 |
| 双写者互斥 | 通过 |

`get_hf_meta_path()` 的旧反例已修复。

`get_hf_meta_dir()` 在版本目录整体缺失时仍存在回退根目录的行为，详见第八节非阻断观察。

### 4.6 真实 Transformers 5.27.1

独立构造真实模型：

```python
vocab_size = 128
hidden_size = 128
intermediate_size = 256
num_hidden_layers = 2
num_attention_heads = 4
num_key_value_heads = 2
head_dim = 32
```

| 模型 | 缓存 | 4-token 首次前向 | 259-token 多次更新 |
|---|---|---|---|
| Qwen3ForCausalLM | UCMCSurpriseColdCache | 有限 | 有限 |
| Qwen3ForCausalLM | AllINT4DynamicCache | 有限 | 有限 |
| LlamaForCausalLM | UCMCSurpriseColdCache | 有限 | 有限 |
| LlamaForCausalLM | AllINT4DynamicCache | 有限 | 有限 |

多次更新长度使用：

```python
[31, 1, 1, 30, 1, 64, 1, 129, 1]
```

该测试显式传递绝对 `position_ids`。ColdCache 使用 `W_ctx=32`、`M_cold=16`，最终物理存储长度为 52，普通物理缓存长度为 259。

进一步执行真实小型 Qwen3 AWQ 校准与转换。

```text
AWQ scale entries  = 14
int4_fused         = 14
int8_s2            = 1
embed_int4         = 1
original bytes     = 1,313,920
packed bytes       = 194,176
compression        = 6.77x
```

普通前向和显式位置的缓存前向均产生有限 logits。

但默认位置生成以及带掩码的 GQA 解码存在独立错误，分别见 F-P1-12、F-P1-13。

### 4.7 `tests/smoke_cpu.py`

本机完成原脚本的以下逻辑链：

```text
随机两层 Llama + 真实 tokenizer
    → convert.main()
    → safetensors 序列化
    → 隐藏原始模型
    → run.main() --sandbox
    → verify.main()
    → 原脚本全部 assertions
```

实际观测：

```text
convert
    hooked=14
    compression=3.54x
    d_RoPE=16

run
    int_mm=424
    banned=0/0

verify
    Gate 1 Sandbox   banned_gemm=0, banned_sdpa=0
                     int_mm_calls=2302
    Gate 2 Causal    rev17=0.00e+00, rev32=0.00e+00
    Gate 3 Cache     pos31=0.00e+00, pos35=0.00e+00
    Gate 5 Gen       16 tokens generated

smoke all assertions passed
```

**证据等级为 B-I/O 与 A-CPU。**

未实际创建源模型目录或目标 checkpoint 目录，未实际启动独立 CLI 子进程。三个业务入口、真实模型、量化过程、缓存及验收断言均执行。

CUDA Exact-i64 的 Gate 4 未在本机完成。

### 4.8 CleanEngine 36 层存储核算

使用 36 层、8 个 KV heads、D=128、BF16、`n_sink=4`、`W_ctx=256`、`M_cold=256`。

首次更新 516 tokens，随后每层再更新 32 tokens。独立遍历所有持久 Tensor，并按 `(device, untyped_storage().data_ptr())` 去重。

| 状态 | KV payload | 辅助状态 | 接口总量 | 独立 storage 总量 |
|---|---:|---:|---:|---:|
| 首次更新 | 48,365,568 B | 544,768 B | 48,910,336 B | 48,910,336 B |
| 续次更新 | 48,365,568 B | 544,768 B | 48,910,336 B | 48,910,336 B |

KV payload 等于精确 **46.125 MiB**。

`R-P1-10` 对应的 CleanEngine 存储去重问题闭环。这一结论只适用于 `UCMCSurpriseColdCache`；另一个物理缓存 `AllINT4KVLayer` 仍存在 F-P1-08。

### 4.9 DeltaNet、TP、EP

使用 CPU 真实算子进行独立检查。

| 组件 | 输入或方式 | 最大差异 |
|---|---|---:|
| `int4_recurrent_gated_delta_rule` | T=65，64+1 分段，未来翻转 | 0 |
| `int4_chunk_gated_delta_rule` | 同上 | 0 |
| `int4_recurrent_kimi_delta_attention` | 同上 | 0 |
| `int4_chunk_kimi_delta_attention` | 同上 | 0 |
| TP 列分片 | K 分别为 128、384、512，两个逻辑 rank | 0 |
| TP 行分片 | 同上 | 0 |
| EP | 5 experts、2 个逻辑 rank、keep_ratio=1 | 0 |
| EP | 5 experts、2 个逻辑 rank、keep_ratio=0.5 | 0 |

TP、EP 测试使用实际分片代码和 CPU 推理，独立合并各 rank 的局部结果。没有启动 NCCL、RDMA 或真实多进程 GPU 通信。

---

## 五、RTL 综合、形式化证明与黄金模拟器

### 5.1 19 份 Verilog 全量综合

执行的综合流程为：

```yosys
read_verilog hardware/rtl_*/*.v
hierarchy -check
synth -noabc
check -assert
stat
```

结果：

```text
Yosys 0.72
Git SHA fef57373c
19 Verilog files
42 module declarations
19 unique warnings
45 total warnings
check -assert passed
Logfile hash 97434d47a2
```

#### BitPlane-DMA

| 文件 | 综合 |
|---|---|
| `hardware/rtl_bitplane_dma/bp_aos_baseline_ctrl.v` | PASS |
| `hardware/rtl_bitplane_dma/bp_aux_reasm_cdc.v` | PASS |
| `hardware/rtl_bitplane_dma/bp_burst_coalescer.v` | PASS |
| `hardware/rtl_bitplane_dma/bp_dma_engine_sram_top.v` | PASS |
| `hardware/rtl_bitplane_dma/bp_dma_engine_top.v` | PASS |
| `hardware/rtl_bitplane_dma/bp_soa_dir_ctrl.v` | PASS |
| `hardware/rtl_bitplane_dma/bp_soa_dir_sram_ctrl.v` | PASS |
| `hardware/rtl_bitplane_dma/bp_tau_threshold_unit.v` | PASS |
| `hardware/rtl_bitplane_dma/bp_wave_bucket_sched.v` | PASS |

#### INT4 Datapath

| 文件 | 综合 |
|---|---|
| `hardware/rtl_int4_datapath/cluster4_i4c_pipe4_arb4_sh7.v` | PASS |
| `hardware/rtl_int4_datapath/pe_q32_g128_pipe4_23b_arb4_sh7.v` | PASS |
| `hardware/rtl_int4_datapath/pe_tile_int4_comp_i8.v` | PASS |
| `hardware/rtl_int4_datapath/pe_tile_int4_defcorr.v` | PASS |

#### UCMC NPU

| 文件 | 综合 |
|---|---|
| `hardware/rtl_ucmc_npu/baseline_bf16_sfu_core.v` | PASS |
| `hardware/rtl_ucmc_npu/ucmc_conformal_mixer.v` | PASS |
| `hardware/rtl_ucmc_npu/ucmc_core_top.v` | PASS |
| `hardware/rtl_ucmc_npu/ucmc_e8m0_opt_unit.v` | PASS |
| `hardware/rtl_ucmc_npu/ucmc_h128_butterfly.v` | PASS |
| `hardware/rtl_ucmc_npu/ucmc_int4_systolic_pe.v` | PASS |

本次综合覆盖通用逻辑综合、层次检查和结构检查。没有重新执行 ASAP7/Nangate 标准单元映射、布局布线、STA、功耗签核或 CDC 专项签核。

### 5.2 FIFO 全局原子背压

核心修复位于：

`hardware/rtl_int4_datapath/cluster4_i4c_pipe4_arb4_sh7.v:91–92`

```verilog
assign stall_out   = |fifo_full;
wire [3:0] push_ok = stall_out ? 4'b0000 : grp_done;
```

本轮在内存中向原 RTL 添加只读观测线及影子寄存器，没有修改目标仓库文件。

#### 实际 SAT 清单

| SAT 编号 | 性质或取值 | 结果 |
|---|---|---|
| S01 | 原子握手恒等式、grant one-hot、禁止 grant 空队列 | SUCCESS |
| S02 | `stall_out=1` 时 `push_ok=0` | SUCCESS |
| S03 | 合法 0…4 计数下一步仍合法，四路计数守恒 | SUCCESS |
| S04 | 前四拍连续背压，第五拍必解除 | SUCCESS |
| S05 | 四路全满且持续保持全部请求，第五拍全部接受 | SUCCESS |
| S06 | 上轮双事务定向反例，最终累加值 136 | SUCCESS |
| S07 | 六笔不同标签负载的 37 拍端到端守恒 | SUCCESS |
| S08 | reset 后队列为空且读写指针关系成立 | SUCCESS |
| S09 | 任意合法环形状态，禁止覆盖未消费槽位，选择出的 payload 与 FIFO 头一致 | SUCCESS |
| S10 | 任意合法状态一步后，指针推进、环形关系、计数及全部槽位 payload 更新正确 | SUCCESS |

新加的 S08–S10 证明使用以下队列关系，对四个队列分别检查。

\[
0\leq c_i\leq4
\]

\[
(w_i-r_i)\bmod4=c_i\bmod4
\]

\[
c_i'=c_i+\operatorname{push}_i-\operatorname{grant}_i
\]

\[
w_i'=(w_i+\operatorname{push}_i)\bmod4
\]

\[
r_i'=(r_i+\operatorname{grant}_i)\bmod4
\]

对物理槽位 \(j\)，若发生写入，另外证明：

\[
(j-r_i)\bmod4\geq c_i
\]

同时逐位验证每个槽位的 `d`、`mx`、`mw`、`sh`，检查写入时采用接受拍的输入，未写入时保持原值。

三项补充证明的求解规模：

```text
97,823 variables / 272,631 clauses
98,375 variables / 272,630 clauses
207,312 variables / 579,318 clauses

3 × SUCCESS
Logfile hash f659385a9b
```

六笔端到端序列使用：

```text
d  = 1
mw = 8
sh = 0
mx = 9, 10, 11, 12, 13, 14
```

接受拍为 4、5、6、7、9、13，背压期间保持请求。第 37 拍：

\[
8(9+10+11+12+13+14)=552
\]

四路累加器均为 552，FIFO 全空。

**R-P0-01 裁决：闭环。**

证明边界为 FIFO 接收协议、环形存储和上述端到端轨迹。上游必须保持待接受事务的有效 payload；`en` 对 PE 内部计算的控制仍应遵循相应接口调度约定。本报告不额外假设 `stall_out` 能自动冻结所有上游计算。

### 5.3 E8M0 优化器与 Q32 sticky OOD

核心路径：

- `hardware/rtl_ucmc_npu/ucmc_e8m0_opt_unit.v:244–263`
- `allint4/systems/ucmc_silicon_sim.py:883–900`
- `hardware/rtl_int4_datapath/pe_q32_g128_pipe4_23b_arb4_sh7.v:84` 起

| SAT 编号 | 性质或定向反例 | 结果 |
|---|---|---|
| S11 | 优化器 step 子电路与 520-bit 扩展独立参考等价 | SUCCESS |
| S12 | 次正规 `w_out=744`，seed 自由 | SUCCESS |
| S13 | 原标准向量 `w_out=-24` | SUCCESS |
| S14 | `m=-63.75` 的随机进位分支一 | SUCCESS |
| S15 | `m=+63.75` 的随机进位分支一 | SUCCESS |
| S16 | unsigned `v=127.75` 的随机进位分支一 | SUCCESS |
| S17 | `-126` 下界半量的上舍入分支 | SUCCESS |
| S18 | `m=-63.75` 的随机进位分支二 | SUCCESS |
| S19 | `m=+63.75` 的随机进位分支二 | SUCCESS |
| S20 | unsigned `v=127.75` 的随机进位分支二 | SUCCESS |
| S21 | `-126` 下界半量的下舍入分支 | SUCCESS |
| S22 | Q32 溢出后 sticky 保持的 7 拍轨迹 | SUCCESS |
| S23 | 任意已置位状态下一拍保持 | SUCCESS |
| S24 | reset 清除 `ood_flag` | SUCCESS |

S11 对以下输入域进行组合证明：

- signed 10-bit `net_sh`。
- 7-bit `m_mag_c`。
- 8-bit `v_q_new`。
- 4-bit `lr_sh`。
- 正负符号。

独立参考为：

\[
\text{step}=
\begin{cases}
0,&m=0\ \text{或}\ v=0\\
\operatorname{sign}(m)\min\left(
2^{14}\gg lr,\;
\left\lfloor |m|2^{net\_sh}\right\rfloor
\right),&\text{其余情况}
\end{cases}
\]

另从 Python 黄金模型提取真实 step 算式，穷举：

\[
1024\times128\times16=2,097,152
\]

组移位、尾数与学习率组合，未发现差异。

#### 次正规反例

```python
from allint4.systems.ucmc_silicon_sim import E8M0OptUnitModel

for seed in range(65536):
    u = E8M0OptUnitModel()
    u.lfsr = seed
    u.step(1, 1000, 1, -126, 1, -126, 17, -126, 3, 4, 2, 0)
    valid, w, *_ = u.step(*([0] * 12))
    assert valid == 1
    assert w == 744
```

**实跑 65,536/65,536 通过。**

另外进行五组完整 65,536 seed 枚举。

| 输入 | 实测期望 |
|---|---:|
| `m=64,g=63,beta1_sh=2` | `63.75` |
| `m=-64,g=-63,beta1_sh=2` | `-63.75` |
| `v=128,abs(g)=127,beta2_sh=2` | `127.75` |
| 下界半量 | `5.877471754111438e-39` |
| 上述次正规步长反例 | 所有 seed 均为 `744` |

**R-P1-01 裁决：闭环。**

### 5.4 H128 136 拍形式化证明

第 S25 项：

```yosys
read_verilog hardware/rtl_ucmc_npu/ucmc_h128_butterfly.v
prep -top ucmc_h128_butterfly -flatten
memory_map
async2sync
opt

sat -seq 136 -set-init-zero \
    -set rst_n 1 -set-at 1 rst_n 0 \
    -set in_valid 1 -set x_in 32767 \
    -set frame_sync 0 -set scale_div128_en 0 \
    -prove-skip 135 \
    -prove out_valid 1 \
    -prove y_out 4194176 \
    -prove out_idx 0 \
    -prove out_ovf 0
```

独立数学参考：

\[
32767\times128=4,194,176
\]

实际求解：

```text
7,006,118 variables
19,056,172 clauses

SAT proof finished - no model found: SUCCESS!
Logfile hash 393df6ee66
```

### 5.5 四份 UCMC RTL 文件的七个模块逐周期、逐比特比对

对每个目标模块执行独立综合：

```yosys
read_verilog hardware/rtl_ucmc_npu/ucmc*.v
synth -top <module> -flatten -noabc
write_json
```

将综合网表直接读入内存，解释组合门、MUX、带 enable 的 DFF、异步复位及同时更新语义。使用固定随机种子 `573556`，按上升沿更新寄存器，再与对应 Python 模型的全部输出端口逐位比较。

| RTL 模块 | Python 黄金模型 | 时钟步 | 比较位数 | 差异 |
|---|---|---:|---:|---:|
| `ucmc_h128_butterfly` | `H128ButterflyModel` | 320 | 10,240 | 0 |
| `ucmc_int4_systolic_pe` | `INT4SystolicPEModel` | 160 | 11,520 | 0 |
| `ucmc_e8m0_block_accum` | `E8M0BlockAccumModel` | 160 | 8,160 | 0 |
| `ucmc_tau_slice_ctrl` | `TauSliceCtrlModel` | 160 | 1,120 | 0 |
| `ucmc_int4_systolic_tile4x4` | `INT4SystolicTile4x4Model` | 160 | 103,840 | 0 |
| `ucmc_conformal_mixer` | `ConformalMixerModel` | 160 | 16,160 | 0 |
| `ucmc_e8m0_opt_unit` | `E8M0OptUnitModel` | 160 | 10,400 | 0 |
| **合计** | | **1,280** | **161,440** | **0** |

这些差分覆盖气泡、valid、清零、权重装载、符号模式、累加、指数、不同衰减和优化器随机状态。

该结果是明确通过的门级轨迹差分；其余任意无限时序的全状态等价性没有由上述有限轨迹单独证明。

---

## 六、前两轮问题闭环矩阵

### 6.1 第一轮 `649dfac` 的 1 P0、15 P1 与 5 项一致性问题

第一轮编号按可识别的原审稿问题、回归测试及两次修复内容归并。部分第一轮问题在仓库内没有保留完整原报告标题，因此表内使用对应技术问题名称，避免把重建的标题当作原文。

| 第一轮编号 | 技术问题 | 本轮复核 | 状态 |
|---|---|---|---|
| P0-01 | 4-tile FIFO 容量、拥塞、覆盖及守恒 | S01–S10 | **闭环** |
| P1-01 | E8M0 SR 进位、unsigned v、下界偏差 | 完整 seed、S11–S21 | **闭环** |
| P1-02 | UCMC 黄金模型与 RTL 位级行为 | 七模块门级差分、H128 SAT | **已验证覆盖范围通过** |
| P1-03 | Q32 sticky OOD | S22–S24 | **闭环** |
| P1-04 | Epoch-RCU 升级与驱逐竞态 | 25 交错、六线程独立压力 | **CPU 闭环** |
| P1-05 | BitPlane-FS HF 事务、崩溃和写锁 | 六类故障点、sidecar、并发写者 | **逻辑闭环，物理持久性待测** |
| P1-06 | Auto-KV 三类预算低估 | 原测试通过，新增静态池及物理包反例 | **未闭环** |
| P1-07 | 物理 KV 尾部持有大块原始 storage | 显式清理后通过，真实前向后仍持有 | **未闭环** |
| P1-08 | 非因果掩码污染 | 原单样本用例通过，新增跨 batch/head 与 CUDA 反例 | **未闭环** |
| P1-09 | Domestic-Accel 32-token 边界和 Prefill/Decode | 原封块分区通过，多块 PV 失败 | **未闭环** |
| P1-10 | OrthFisher 状态恢复与零浮点持久状态 | FP32、BF16 原自测通过 | **闭环** |
| P1-11 | HPC/ANN 形状与原生接口边界 | 纯 Python、已有原生库、Clang | **本机覆盖通过** |
| P1-12 | UCMC CleanEngine 自包含转换与缓存核算 | 正常转换及存储通过，极值路径失败 | **未闭环** |
| P1-13 | Theorem S9 全集与 H20 子集 | 四组独立 log-log 回归 | **闭环** |
| P1-14 | JSON 非有限值与 archive manifest | 196 份归档严格解析通过 | **闭环** |
| P1-15 | 基准等价性及发布口径 | T5 静态、T6 90 组实测、HPC 边界 | **原定向项通过，硬件待测** |

第一轮一致性复核：

| 编号 | 问题域 | 结果 |
|---|---|---|
| C-01 | 测试数量与入口 | 104 项标准库、7 项 3DGS、11 项 HPC 等已复核 |
| C-02 | S9 16/14 模型口径 | 归档、总账和回归一致 |
| C-03 | 基准精度和硬件表述 | 已检查更新的经验精度边界 |
| C-04 | Demo 算术、截断和展示口径 | 8,214 组乘法一致 |
| C-05 | JSON、文档路径、隐私与发布材料 | 自动检查通过，隐私保证范围见第九节 |

### 6.2 第二轮 `795b497` 闭环矩阵

| 第二轮编号 | 上轮问题及本轮要求 | 实测结论 | 状态 |
|---|---|---|---|
| R-P0-01 | FIFO 全局原子背压、持续请求、零重复、守恒 | 10 项相关 SAT 成功 | **闭环** |
| R-P1-01 | `w_out=744`、次正规步长与移位裁剪 | 全 seed、组合 SAT、2,097,152 组 Python 算式通过 | **闭环** |
| R-P1-02 | 版本化 `hf_meta` 缺失 sidecar 读取旧代根目录 | 已构造第三代缺失 tokenizer 并注入提交后故障 | **原例闭环** |
| R-P1-03 | 非标准 head_dim、池容量和单请求、静态比例 | 投影维度与原求解修复，工作负载仍错误判安全 | **未闭环，F-P1-01** |
| R-P1-04 | 实际包格式、位宽、MCKP skip policy | 128 分组和零开销原例通过，小维度及实际预算仍失配 | **未闭环，F-P1-02** |
| R-P1-05 | `2^125` 权重无 Inf/NaN | 常规 converter 原例通过，真实 forward、KV 和 AWQ 失败 | **未闭环，F-P1-03/04** |
| R-P1-06 | 历史封块 mask 拒绝、未来 query 隔离 | 原例通过，跨 batch/head 及 CUDA 混合掩码仍失败 | **未闭环，F-P1-05/06/07** |
| R-P1-07 | 重复读取幂等、清理后显式拒绝 | 因果原例通过，普通 decode 和实际驻留字节仍失败 | **未闭环，F-P1-08/09** |
| R-P1-08 | Domestic-Accel RNE、tail PV、CUDA 统一封块 | 单尾块通过，多块 PV 和顶层 CLI 路径失败 | **未闭环，F-P1-10/11** |
| R-P1-09 | Transformers 5.27.1 两模型两缓存与烟测 | 原始短序列通过，默认位置和 GQA 封块解码失败 | **未闭环，F-P1-12/13** |
| R-P1-10 | CleanEngine 首次与续次物理存储去重 | 两次均为 48,910,336 B | **闭环** |
| R-P1-11 | S9 archive README 的目录口径 | 16/14 及四个回归结果一致 | **闭环** |

### 6.3 第二轮 N 项

| 编号 | 问题 | 本轮实测 | 状态 |
|---|---|---|---|
| N-01 | DD106/FP128 与 `certified_exact=True` 的语义 | 均抛出 ValueError | 通过 |
| N-02 | DoubleDouble 的 hi/lo 形状验证 | A/B 两端及 transpose 两个方向均拒绝错误形状 | 通过 |
| N-03 | HPC 测试数量 | 实跑 11，三个修改位置一致 | 通过 |
| N-04 | `hpc6_7_8` 最高位 carry | S=1 时 −9、8 拒绝，−8、7 正确编码 | 通过 |
| N-05 | Demo 切片精度和三角调度表述 | `17×17,S=2` 两端均为 288，展示已标出截断 | 通过 |

---

## 七、必须修复的 P1 及最小反例

以下反例均针对 `573556c0b975e8f9389cabf50f1bf02fec689426`。

复现时，使用安装了 PyTorch、NumPy、Transformers 5.27.1 的环境，从仓库根目录运行，并预先设置 `PYTHONDONTWRITEBYTECODE=1`。

为减少重复，部分反例使用以下公共导入：

```python
import torch

from allint4.inference.backend_ops import (
    portable_blk32_e5m3_q2p2_sdpa as sd
)
from allint4.inference.kv_cache import AllINT4KVLayer as Layer
from allint4.ucmc import ucmc_clean_engine as ce
from allint4.ucmc import ucmc_converter as cv

torch.set_grad_enabled(False)
```

### F-P1-01　Auto-KV 工作负载检查绕过静态显存上限

**证据等级：A-CPU**

**位置**

- `allint4/ucmc/auto_kv_budget.py:177–208`
- `allint4/ucmc/auto_kv_budget.py:413–440`
- `allint4/ucmc/auto_kv_budget.py:451–481`
- `allint4/ucmc/auto_kv_budget.py:497–510`
- `allint4/ucmc/ucmc_converter.py:718–741,768–775`

修复后的求解器实施联合约束：

\[
M_{\mathrm{static}}\leq0.90M_{\mathrm{HBM}}
\]

\[
M_{\mathrm{peak}}\leq0.96M_{\mathrm{HBM}}
\]

但 `check_requested_kv_tokens()` 的末端判定依然只比较 projected peak 与总 ceiling。

#### 最小复现

```python
from allint4.ucmc.ucmc_converter import build_ucmc_manifest

cfg = dict(
    model_type="llama",
    hidden_size=4096,
    intermediate_size=11008,
    num_hidden_layers=32,
    num_attention_heads=32,
    num_key_value_heads=32,
    head_dim=128,
    vocab_size=32000,
)

b = build_ucmc_manifest(
    "audit",
    cfg,
    hbm_gib=192,
    max_ctx_len=131072,
    max_running_reqs=5,
)["zero_tuning_bootstrap"]

print(b["safe_max_total_tokens"])
print(b["safe_mem_fraction_static"])
print(b["full_concurrency_tokens"])
print(b["full_concurrency_kv_verdict"])
print(b["full_concurrency_kv_check"]["projected_peak_gib"])
```

实测：

```text
649728
0.9
655360
SAFE
182.75
```

完整并发请求比静态安全池容量多：

\[
655360-649728=5632\text{ tokens}
\]

实际 KV 字节为每 token `277872.64 B`，五个请求需要 `169.6 GiB` KV。

结合权重约 `3.645 GiB` 和既定 `1 GiB` 静态运行预留：

\[
169.6+3.645+1=174.245\text{ GiB}
\]

静态上限为：

\[
192\times0.90=172.8\text{ GiB}
\]

**静态超出约 1.445 GiB，接口仍给出 SAFE。**

另一个直接反例：

```python
from allint4.ucmc.auto_kv_budget import *

ledger = compute_deterministic_kv_budget(
    192, 4,
    FLAGSHIP_KV_SPECS["mla_moe_600b"],
    65 * GIB,
    max_running_reqs=8,
)

t = ledger["safe_max_total_tokens"] + 64

print(ledger["safe_max_total_tokens"])
print(t)
print(check_requested_kv_tokens(ledger, t)["verdict"])
```

实测：

```text
47673216
47673280
SAFE
```

该输入实际超出静态预算 `98,297.6 B`。

**修复验收条件**

工作负载检查、并发检查、环境覆盖检查与自动求解器必须共享完全相同的静态和峰值可行性定义。并发检查还应返回正确的 workload scope。

---

### F-P1-02　UCMC 真实物理容器与安全预算继续失配

**证据等级：A-CPU**

**位置**

- `allint4/ucmc/ucmc_converter.py:618–660`
- `allint4/ucmc/ucmc_converter.py:813–840`
- `allint4/ucmc/ucmc_converter.py:978–1004`
- `allint4/ucmc/ucmc_converter.py:1016–1059`

本轮加入 `physical_container_format`，但存在两个关联错误。

#### 反例 A：实际分组 64，声明分组 128

```python
import torch
from allint4.ucmc import ucmc_converter as cv

cfg = dict(
    model_type="llama",
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=32,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=32,
    vocab_size=128,
)

name = "model.layers.12.self_attn.q_proj.weight"

p = cv.convert_state_dict_to_ucmc(
    {name: torch.ones(64, 64)},
    cfg,
    max_vram_overhead_pct=0,
)

print(p["tensor_specs"][name])
print(p["physical_container_format"])
print(p["manifest"]["unified_fields"]["core_field"])
```

实测：

| 字段 | 值 |
|---|---:|
| `tensor_specs.group_size` | 64 |
| `physical_container_format.group_size` | 128 |
| `physical_container_format.core_bits_per_param` | 4.25 |
| `actual_packed_bytes` | 2,304 |
| `actual_effective_bits_per_param` | 4.5 |

实际分组由 `min(group_size,K)` 决定，但容器级字段根据请求的默认分组重新计算。

\[
4+\frac{32}{64}=4.5
\]

当 K=65 时，实际分组为 64、填充到 128，实测有效位宽为 `8.8615`。容器依然声明统一的 128 分组及核心 4.25 位。

#### 反例 B：完整 Llama 权重大小变化，安全 token 上限完全不变

```python
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from allint4.ucmc import ucmc_converter as cv

cfg = dict(
    model_type="llama",
    hidden_size=256,
    intermediate_size=1024,
    num_hidden_layers=8,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=64,
    vocab_size=128,
    tie_word_embeddings=False,
)

m = LlamaForCausalLM(LlamaConfig(**cfg)).to(torch.bfloat16)

for g in (128, 64, 32, 16):
    p = cv.convert_state_dict_to_ucmc(
        m.state_dict(), cfg,
        group_size=g,
        max_vram_overhead_pct=0,
    )
    b = p["manifest"]["zero_tuning_bootstrap"]
    print(
        g, p["packed_bytes"],
        b["safe_max_total_tokens"],
        b["safe_mem_fraction_static"],
        b["kv_budget_verdict"],
    )
```

实际输出：

```text
128 4238336 41516352 0.8849 SAFE
64  4484096 41516352 0.8849 SAFE
32  4975616 41516352 0.8849 SAFE
16  5958656 41516352 0.8849 SAFE
```

该模型的原预算权重估算为 `4,124,672 B`。

Bootstrap 给出的峰值距离 ceiling 只剩约 `87,982.08 B`，实际物理包分别比估算多：

| 分组 | 多出的权重字节 | 将实际包代回原账本后超出 ceiling |
|---|---:|---:|
| 128 | 113,664 | 25,681.92 B |
| 64 | 359,424 | 271,441.92 B |
| 32 | 850,944 | 762,961.92 B |
| 16 | 1,833,984 | 1,746,001.92 B |

这已经构成明确的错误安全承诺。

**修复验收条件**

完整物理包生成后，使用实际部署的分片权重、scale、padding、AWQ、passthrough 与 skip-layer 字节重新求解 Bootstrap。存在多种有效分组时，应明确记录混合布局，避免单一字段错误描述实际容器。

---

### F-P1-03　有限极值通过转换后，真实前向仍产生 NaN/Inf

**证据等级：A-CPU**

**位置**

- `allint4/ucmc/ucmc_clean_engine.py:228–245`
- `allint4/ucmc/ucmc_clean_engine.py:258–282`
- `allint4/ucmc/ucmc_clean_engine.py:459–499`
- `hardware/kernels/fused_triton_w4a16_w8a16.py:188–199`

本轮修复通过预缩放避免 Hadamard 正向转换溢出。真实消费路径仍有未保护的 `q * scale`。

#### 最小反例 A：Linear

```python
import torch
from allint4.ucmc import ucmc_clean_engine as ce

A = 2.0 ** 125

for dtype in (torch.float32, torch.bfloat16):
    w = torch.nn.Linear(128, 1, bias=False, dtype=dtype)
    w.weight.data.fill_(A)

    q = ce.UCMCFusedInt4Linear(w)

    x = torch.zeros(2, 128, dtype=dtype)
    x[1, 0] = 1.0 / A

    print(w(x))
    print(q(x))
```

FP32、BF16 均实测：

```text
原始 Linear
[[0.],
 [1.]]

UCMCFusedInt4Linear
[[nan],
 [inf]]
```

零输入产生 NaN，单个有效通道的期望输出 1 变为 Inf。

#### 最小反例 B：KV 逆旋转

```python
A = 2.0 ** 125
H = ce._get_cached_hadamard(128, torch.device("cpu"))

x = torch.full((1, 1, 1, 128), A)
pk, sc = ce.pack_kv_int4(x, H)

print(sc)
print(sc * 7)

for dtype in (torch.float32, torch.bfloat16):
    y = ce.unpack_kv_int4(pk, sc, H, dtype)
    print(dtype, y.max().item() / A)
```

实测：

```text
scale             6.8747e+37
scale * 7         inf
FP32 ratio        7.999999523162842
BF16 ratio        7.96875
```

该常量向量在 Hadamard 域中只有一个主要非零分量。正确的反量化应恢复原常量，而 `unpack_kv_int4` 在第 488 行执行：

```python
deq = (q * scf) @ Hf.t()
```

先产生 overflow，再通过最终 clamp 将结果压成最大有限值。

因此，`torch.isfinite(out)` 通过不能证明该路径数值正确。

**修复验收条件**

针对旋转后的极值，应在逆旋转及实际线性消费路径中保留安全缩放次序，或者在超出可支持域时明确拒绝。至少应验证零输入输出、单位缩放输入输出及常量 KV round-trip 的相对误差。

---

### F-P1-04　AWQ 逆缩放后仍可产生非有限权重

**证据等级：A-CPU**

**位置**

- `allint4/ucmc/ucmc_converter.py:978–991`
- `allint4/ucmc/ucmc_converter.py:1076–1105`

`_unpack_sym_int4_groups()` 已增加输出有限性检查，但该检查之后还有 inverse AWQ。

#### 最小复现

```python
import torch
from allint4.ucmc import ucmc_converter as cv

A = 2.0 ** 125

w = torch.tensor(
    [[0.0, A, A, A]],
    dtype=torch.bfloat16,
)

s = torch.tensor([1e-4, 1.0, 1.0, 1.0])

p = cv.convert_state_dict_to_ucmc(
    {"x.weight": w},
    awq_scales={"x": s},
)

z = cv.dequantize_ucmc_state_dict(p)["x.weight"]

print(z)
print(torch.isfinite(z).all())
```

实测：

```text
tensor([[       inf, 4.1016e+37, 4.1016e+37, 4.1016e+37]])
tensor(False)
```

原始第一列为精确零，经过低比特旋转误差和逆 AWQ 放大后变成正无穷。

关键代码：

```python
w = w * packed[f"{name}.inv_awq"].float().unsqueeze(0)
```

最终输出没有再次检查。

**修复验收条件**

有限性检查必须覆盖完整反量化链的最后一步，包括 AWQ 恢复、最终 dtype 转换及所有物理格式分支。

---

### F-P1-05　掩码分类跨 batch、跨 head 串扰

**证据等级：A-CPU**

**位置**

- `allint4/inference/backend_ops.py:1296–1342`
- `allint4/inference/backend_ops.py:1630–1636`

本轮将掩码分类改为逐 query，但分类向量仍只有 `[Tq]`。

关键逻辑为：

```python
_is_row_open = m_3d.all(dim=-1).all(dim=0)
_is_row_causal = (m_3d == _ref_c).all(dim=-1).all(dim=0)
```

其中 `all(dim=0)` 跨越展平后的 batch/head 维度。

#### 最小复现

```python
import torch
from allint4.inference.backend_ops import (
    portable_blk32_e5m3_q2p2_sdpa as sd
)

q, k, v = torch.zeros(3, 2, 1, 34, 32)

q[..., 16] = 1
k[:, :, 0, 16] = 1
k[:, :, 31, 16] = -100
v[:, :, 0, :] = 1

for visible in (True, False):
    m = torch.ones(2, 1, 34, 34, dtype=torch.bool).tril()
    m[1, 0, 32, 0] = visible

    y = sd(q, k, v, attn_mask=m, is_causal=True, scale=1)
    print(y[0, 0, 32, 0].item())
```

实测：

```text
0.025811249390244484
0.0806933343410492
```

只修改第二个样本的掩码，第一个样本的 Q/K/V 和掩码完全未变，其输出发生改变。

完整补充对照：

| 变化位置 | 掩码类型 | 观察样本输出是否变化 |
|---|---|---|
| 另一 batch 的未来行 33 | bool | 否 |
| 另一 batch 的同一行 32 | bool | **是** |
| 另一 batch 的同一行 32 | float / −Inf | **是** |
| 另一 head 的同一行 32 | bool | **是** |
| 另一 head 的同一行 32 | float / −Inf | **是** |

因此，上轮未来 query 行泄漏的定向反例已修复，独立 batch/head 的隔离仍被破坏。

**修复验收条件**

量化路径选择应保持独立的 `[B,Hq,Tq]` 或等价广播语义，任何其他样本或 head 的掩码均不得改变本样本的量化方式和输出。

---

### F-P1-06　CUDA Flash 丢弃混合全开行与因果行掩码

**证据等级：B-Replay、C-Static**

**位置**

- `allint4/inference/backend_ops.py:1331–1342`
- `allint4/inference/backend_ops.py:1385–1404`
- `allint4/inference/backend_ops.py:1478–1493`
- `hardware/kernels/cuda_flash_decode_u8_kv.cu:71–72`
- `hardware/kernels/cuda_flash_prefill_u8_kv.cu:439,656`

#### 最小数学反例

```python
q, k, v = torch.zeros(3, 1, 1, 3, 32)
v[:, :, 2] = 1

mask = torch.tensor([
    [1, 0, 0],
    [1, 1, 1],
    [1, 1, 1],
], dtype=torch.bool)

print(sd(q, k, v, attn_mask=mask, is_causal=False, scale=1))
```

第 0 行只能看到 token 0，其目标输出为零。第 1 行和第 2 行可看到全部 token。

CPU 路径首通道实测：

```text
[-5.3644e-07, 3.3319e-01, 3.3319e-01]
```

误差处于当前量化算式的有效范围。

CUDA 快速路径的决策却为：

```text
q_std_causal = [True, True, True]
_mask_ok     = True
_force_causal = False
```

最终内核只收到一个 `is_causal` 布尔值，没有收到原掩码。

使用 `unittest.mock.patch.object` 将设备查询替换为 CUDA 分派条件，保留实际 Python 分类代码，并使用只记录参数的 launcher 进行捕获。

| 掩码 | launcher 收到的 causal 标志 |
|---|---:|
| 上述混合掩码 | 0 |
| 完全开放 | 0 |
| 标准下三角掩码 | 1 |

前两种情况传给 launcher 的形状、控制参数及 Q/K/V 内容等价，内核没有区分这两种掩码的信息。

对应 CUDA 代码：

```cpp
const int max_k_pos =
    is_causal ? q_pos : (total_tk - 1);
```

因此，混合掩码的第 0 行会被当作全开放处理，读取本应屏蔽的未来 token。

**该缺陷由实际分派参数和内核接口共同确定。** 本机未执行 CUDA 指令，报告不将上述推导记作 GPU 实测数值。

**修复验收条件**

只有整张有效掩码能够被同一个全局 causal 标志完整表达时，才可进入当前快速路径。其余情况应保留完整掩码语义或转入通用路径。

---

### F-P1-07　一维 padding 掩码导致平方级显存分配

**证据等级：A-CPU**

**位置**

- `allint4/inference/backend_ops.py:1266–1273`
- `allint4/inference/backend_ops.py:1312–1341`

新增的掩码分类在流式分块之前构造：

```python
_qi = torch.arange(Tq, device=query.device)[:, None] + _past_tmp
_ki = torch.arange(Tk, device=query.device)[None, :]
_ref_c = (_ki <= _qi).unsqueeze(0)
```

对于一维 `[Tk]` 掩码，由广播比较继续物化完整 `[Tq,Tk]` 张量。

#### 最小复现

```python
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from allint4.inference.backend_ops import (
    portable_blk32_e5m3_q2p2_sdpa as sd
)

class Stop(Exception):
    pass

class Watch(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        r = func(*args, **(kwargs or {}))
        if torch.is_tensor(r) and r.numel() >= n * n:
            print(func, tuple(r.shape), r.untyped_storage().nbytes())
            if func == torch.ops.aten.eq.Tensor:
                raise Stop
        return r

for n in (1024, 2048, 4096):
    q = torch.zeros(1, 1, n, 32)
    mask = torch.ones(n, dtype=torch.bool)
    mask[0] = False

    try:
        with Watch():
            sd(q, q, q, attn_mask=mask, is_causal=True)
    except Stop:
        pass
```

实际底层分配：

| T | 一维 mask 原始字节 | `aten.le` 实际字节 | `aten.eq` 实际字节 |
|---:|---:|---:|---:|
| 1,024 | 1,024 | 1,048,576 | 1,048,576 |
| 2,048 | 2,048 | 4,194,304 | 4,194,304 |
| 4,096 | 4,096 | 16,777,216 | 16,777,216 |

由相同张量形状可直接外推：

| 长度 | 两个布尔矩阵合计 |
|---:|---:|
| 32,768 | 2 GiB |
| 65,536 | 8 GiB |
| 131,072 | 32 GiB |
| 196,608 | 72 GiB |

本机没有申请上述长上下文的完整巨型矩阵。表中后三列长上下文数据是根据实测 allocation 形状得到的数学外推。

该额外内存发生在原有 `chunk_k` 流式注意力循环之前，输入仅为一维 padding mask。

**修复验收条件**

一维和广播掩码应以线性空间或分块方式分类。不得为了识别标准因果掩码，预先物化完整二次方矩阵。

---

### F-P1-08　AllINT4 KV 缓存持有完整 prefill，物理核算漏计

**证据等级：A-CPU**

**位置**

- `allint4/inference/kv_cache.py:1–8`
- `allint4/inference/kv_cache.py:263–288`
- `allint4/inference/kv_cache.py:462–490`
- `allint4/inference/kv_cache.py:539–544`
- `allint4/inference/backend_ops.py:1689–1692`
- `tests/test_v22_training_and_ucmc.py:234–255`

当前实现为了重复调用幂等，在 SDPA 结束后保留：

```python
self._recent_raw_k
self._recent_raw_v
```

它们可以直接引用完整 BF16 prefill，或者引用更大父张量的底层 storage。

`memory_bytes()`、`physical_storage_bytes()` 与 `total_kv_bytes()` 均没有覆盖这两份持有的原始张量。

#### 最小复现

```python
import torch
from allint4.inference.kv_cache import AllINT4KVLayer
from allint4.inference.backend_ops import (
    portable_blk32_e5m3_q2p2_sdpa as sd
)

def resident_bytes(layer):
    storages = {}

    for value in vars(layer).values():
        tensors = value if isinstance(value, list) else [value]

        for t in tensors:
            if torch.is_tensor(t):
                st = t.untyped_storage()
                storages[(st.device, st.data_ptr())] = st.nbytes()

    return sum(storages.values())

layer = AllINT4KVLayer()

k = torch.zeros(1, 1, 32769, 128, dtype=torch.bfloat16)
v = k.clone()
p = layer.update(k, v)

sd(
    torch.zeros(1, 1, 1, 128, dtype=torch.bfloat16),
    *p,
    scale=1,
    is_causal=True,
)

del k, v

print(layer.physical_storage_bytes())
print(resident_bytes(layer))

layer.clear_recent_raw()
print(resident_bytes(layer))
```

实测：

```text
5227008
22004736
5227008
```

漏计：

\[
22,004,736-5,227,008
=16,777,728\text{ B}
=16\text{ MiB}
\]

独立边界结果：

| 场景 | 接口报告 | 实际持有 | 显式 clear 后 |
|---|---:|---:|---:|
| T=32、D=32 | 1,552 B | 5,648 B | 1,552 B |
| T=32,769、D=128 | 5,227,008 B | 22,004,736 B | 5,227,008 B |
| 从 4,096-token 父张量取 3 tokens，D=32 | 384 B | 524,672 B | 384 B |

既有测试在核算前主动执行 `clear_recent_raw()`，因而没有覆盖当前实际前向后的驻留状态。

这里还存在相关的位宽声明失配：

`allint4/inference/convert.py:281–287,524`

对 D=128、完整封块、已清理 raw 的实际存储：

| RoPE 维度 | `b_KV_effective` 默认声明 | 实测物理位宽 |
|---:|---:|---:|
| 16 | 4.5625 | 4.984375 |
| 64 | 5.3125 | 5.5 |

该位宽按 K 与 V 的标量总数计算，包括物理 scale 和 min 元数据。

**修复验收条件**

必须定义原始 KV 的所有权与释放时机，使真实前向后的持久状态满足公开内存承诺。任何仍被缓存持有的 raw storage 均应进入物理驻留统计。测试必须同时覆盖未显式清理和显式清理两个阶段。

---

### F-P1-09　封块清理后普通解码静默改变结果

**证据等级：A-CPU**

**位置**

- `allint4/inference/backend_ops.py:1287–1293`
- `allint4/inference/kv_cache.py:325–356`
- `allint4/inference/kv_cache.py:412–438`

上轮反例在 `is_causal=True` 时已得到正确的显式拒绝。但真实单 token 解码经常使用 `is_causal=False`，因为最后一个 query 本身可以访问全部既有 KV。

此时当前代码只调用 `_check_causal_slice`，跳过了同块 raw K 要求。

#### 最小复现

```python
q, k, v = torch.zeros(3, 1, 1, 32, 32)

q[..., 16] = 1
k[:, :, 0, 16] = 1
k[:, :, 31, 16] = -100
v[:, :, 0] = 1

layer = Layer()
p = layer.update(k, v)

def f():
    return sd(q[:, :, :1], *p, scale=1)[0, 0, 0, 0].item()

print(f(), f())

layer.clear_recent_raw()

print(f())
```

实测：

```text
0.08315885066986084 0.08315885066986084
0.0320119634270668
```

对于完全相同的最后一个 query，清理 raw 后，从逐 token K 静默切换为已封块 K。

将 `is_causal=True` 加入同一调用，则按新修复正确抛出 `ValueError`。

**修复验收条件**

同块 raw K 的必要性应根据实际查询位置及量化表示确定。最后一个 query 的等价全开放解码不能绕过该检查。

---

### F-P1-10　Domestic-Accel 多块 PV 与通用注意力仍不等价

**证据等级：B-Replay**

**位置**

- `hardware/kernels/dom_accel_triton_ops.py:273–303`
- `hardware/kernels/dom_accel_triton_ops.py:307–334`
- `hardware/kernels/dom_accel_triton_ops.py:407–476`
- `hardware/kernels/dom_accel_triton_ops.py:577–595`
- `allint4/inference/backend_ops.py:1646–1687`

本轮新 `_rnear` 及单尾 PV 已取得正确修复。

对 `[-127.5,127.5]` 范围内 511 个半整数/整数点重放，RNE 与 `torch.round` 差异为零。

使用实际 Triton 函数体提取并在 CPU 实现其 load、store、bitcast、整数转换及归约语义，比较结果：

```python
q = torch.zeros(1, 1, 1, 32)
k = torch.zeros(1, 1, T, 32)
v = k.clone()

v[..., 0] = 0.5
v[..., 1] = 15
```

| T | Domestic-Accel 源码重放首通道 | 通用路径首通道 | 最大绝对差 |
|---:|---:|---:|---:|
| 2 | −0.017578125 | −0.017578125 | 0 |
| 4 | −0.017578125 | −0.017578125 | 0 |
| 16 | −0.017578125 | −0.017578125 | 0 |
| 31 | 0.029800415 | 0.029800415 | 0 |
| 33 | 0.023887634 | −0.017578125 | **0.041465759** |
| 34 | 0.006248951 | −0.017578125 | **0.023827076** |
| 48 | −0.016275883 | −0.017578125 | **0.001302719** |
| 63 | −0.029532909 | 0.005735125 | **0.035268035** |

#### 更小的独立数学反例

令 T=33，Q=K=0，并令：

```python
v = torch.zeros(1, 1, 33, 32)
v[..., 1] = -8
v[..., 2] = 7
v[:, :, -1, 0] = 7
```

所有 token 满足 `vs=1`、`vzeff=0`。首通道只有尾部 token 非零。

通用路径先进行局部 softmax，再合并两个块。尾块输入概率为 1，其最终贡献乘以 `1/33`。

Domestic-Accel 当前实现先产生全局 softmax，尾块直接使用 `1/33`。

以下独立标量代码复现该差异：

```python
def pv_q(p, comp, scale):
    r = p * comp / scale
    q0 = max(-7, min(7, round(r)))
    q1 = max(-7, min(7, round((r - q0) * 16)))
    return (q0 + q1 / 16) * scale / comp

portable = 7 * pv_q(1, 1, 0.140625) / 33
dom_accel = 7 * pv_q(1 / 33, 64, 0.28125)

print(portable, dom_accel)
```

对应源码重放：

```text
portable = 0.21253551542758942
Domestic-Accel     = 0.21148681640625
```

根因是量化算子与概率归一化的顺序不同，不能假设量化满足任意实数倍的齐次性。

另有 sealed PV bias 使用直接浮点求和，而通用路径使用三切片量化重构的问题。

**修复验收条件**

统一 sealed 和 tail 的局部归一化、概率量化、bias 处理及 online-softmax 合并顺序。至少在 `T=31,32,33,34,48,63,64,65` 上进行真实 Domestic-Accel 比对。

---

### F-P1-11　独立 CLI 模式的相对导入回归

**证据等级：A-CPU、B-Replay**

**位置**

- `allint4/inference/kv_cache.py:120–131`
- `allint4/inference/backend_ops.py:1412–1420`
- `allint4/inference/run.py:16–28`
- `allint4/inference/verify.py:24–29`
- `reproduce.sh:133`

该仓库支持两套导入方式：

```python
from .backend_ops import ...
```

以及脚本入口使用的：

```python
from backend_ops import ...
```

新增的函数内部导入没有保持该兼容性。

#### 最小 CPU 复现

```python
import sys
import torch

sys.path.insert(0, "allint4/inference")

import kv_cache

q = torch.zeros(1, 1, 3, 32)
k = q.clone()
v = q.clone()

p = kv_cache.AllINT4KVLayer().update(k, v)

torch.nn.functional.scaled_dot_product_attention(q, *p)
```

本机实测：

```text
ImportError: attempted relative import with no known parent package
```

触发位置为：

```python
from .backend_ops import portable_blk32_e5m3_q2p2_sdpa
```

此外，在顶层模块 `import backend_ops` 方式下，通过实际 CUDA Flash 分派条件重放，dense K/V 进入：

```python
from .kv_cache import AllINT4KVLayer
```

同样触发上述异常。

`reproduce.sh infer-verify` 的官方调用方式正是：

```bash
PYTHONPATH=allint4/inference \
    python allint4/inference/verify.py ...
```

CPU 烟测能够通过，是因为对应的 GPU dense Flash 分支没有被执行，且推理入口会替换 SDPA 分派。

**修复验收条件**

所有延迟导入应同时支持 package 和独立脚本入口。增加独立进程形式的 CPU Proxy 测试，并在真实 CUDA 环境执行官方 `infer-verify`。

---

### F-P1-12　ColdCache 淘汰后真实模型默认位置编码重复

**证据等级：A-CPU，真实 Transformers 5.27.1**

**位置**

- `allint4/ucmc/ucmc_clean_engine.py:542–563`
- `allint4/ucmc/ucmc_clean_engine.py:619–628`
- `allint4/ucmc/ucmc_clean_engine.py:747–780`

外部接口参照：

- Transformers 5.27.1 `models/qwen3/modeling_qwen3.py:381–382`
- Transformers 5.27.1 `models/llama/modeling_llama.py:378–379`

当前缓存内部维护 `_seen_tokens`，但：

```python
def get_seq_length(self, layer_idx=0):
    return self._stored_len(...)
```

返回的是压缩后物理长度。

真实 Qwen3、Llama 在用户没有传 `position_ids` 时使用：

```python
past_seen_tokens = cache.get_seq_length()
position_ids = torch.arange(...) + past_seen_tokens
```

#### 最小复现

```python
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from allint4.ucmc.ucmc_clean_engine import UCMCSurpriseColdCache

torch.manual_seed(795)

model = Qwen3ForCausalLM(Qwen3Config(
    vocab_size=128,
    hidden_size=128,
    intermediate_size=256,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
)).eval()

def run(explicit):
    cache = UCMCSurpriseColdCache(
        2, 32, torch.device("cpu"),
        W_ctx=32, M_cold=16,
    )

    positions = []

    def observe(mod, args, kwargs):
        p = args[1] if len(args) > 1 else kwargs["position_ids"]
        positions.append(p[0, -1].item())

    h = model.model.rotary_emb.register_forward_pre_hook(
        observe, with_kwargs=True
    )

    with torch.no_grad():
        for start, n in ((0, 64), (64, 1), (65, 1)):
            ids = torch.arange(start, start + n)[None]
            kw = {"position_ids": ids} if explicit else {}
            out = model(
                input_ids=ids,
                cache=cache,
                use_cache=True,
                **kw,
            )

    h.remove()
    print(positions, cache.get_seq_length(), cache._seen_tokens)
    return out.logits

a = run(False)
b = run(True)
print((a - b).abs().max().item())
```

实际结果：

| 模型 | 默认实际 RoPE 位置 | 显式绝对位置 | 最大 logits 差异 |
|---|---|---|---:|
| Qwen3 | `[63,52,52]` | `[63,64,65]` | **0.18237295746803284** |
| Llama | `[63,52,52]` | `[63,64,65]` | **0.012658081948757172** |

两个模型分别固定 `torch.manual_seed(795)`。

缓存报告的物理长度为 52，内部 `_seen_tokens=66`。

`run_chunked_generate_with_cache()` 显式传递位置，因此绕过了该问题。直接使用公开缓存与真实模型时仍会出现错误。

**修复验收条件**

区分逻辑绝对位置、当前可访问的物理 KV 长度与 mask 长度。应满足真实模型在相同输入、相同缓存策略下，默认位置生成与显式绝对位置生成的结果一致。

---

### F-P1-13　真实 Transformers GQA 折叠解码与封块校验冲突

**证据等级：A-CPU，真实 Transformers 5.27.1**

**位置**

- `allint4/inference/kv_cache.py:120–131`
- `allint4/inference/kv_cache.py:325–356`
- `allint4/inference/backend_ops.py:1275–1293`
- Transformers 5.27.1 `integrations/sdpa_attention.py:117–128,183–196`

这是在真实模型多步生成中发现的新问题。

当 query 的原始长度为 1，存在显式 attention mask，且使用 GQA 时，Transformers 5.27.1 可以执行 `pack_gqa()`，将部分注意力头折叠到 query 张量的第三维。

对 4 个 query heads、2 个 KV heads 的测试模型，实际捕获：

```text
原始解码 query
[1, 4, 1, 32]

GQA 折叠后的 query
[1, 2, 2, 32]

KV
[1, 2, 33, 32]

attention_mask
[1, 1, 1, 33]
```

仓库把折叠后的 `2` 解释为两个连续时间位置，错误地要求之前已封块的第 31 个位置仍保有 raw K。

#### 最小复现

```python
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from allint4.inference.kv_cache import AllINT4DynamicCache

torch.manual_seed(795)

m = Qwen3ForCausalLM(Qwen3Config(
    vocab_size=128,
    hidden_size=128,
    intermediate_size=256,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
)).eval()

with torch.no_grad():
    c = AllINT4DynamicCache()

    m(
        input_ids=torch.arange(32)[None],
        cache=c,
        use_cache=True,
    )

    m(
        input_ids=torch.tensor([[91]]),
        attention_mask=torch.ones(1, 1, 1, 33, dtype=torch.bool),
        cache=c,
        use_cache=True,
    )
```

实际错误：

```text
ValueError:
Cannot answer query inside a sealed 32-token block
without recent raw K
(required for exact same-block parity & causality):
q_pos=[31..32], sealed=[0..31],
required raw K [0..31].
```

输入掩码全部为 True，没有任何历史 key 需要屏蔽。

使用完全相同的模型分别进行无掩码和全开放四维掩码测试：

| Prefill 长度 | Qwen3 无掩码 | Qwen3 全开掩码 | Llama 无掩码 | Llama 全开掩码 |
|---:|---|---|---|---|
| 31 | PASS | PASS | PASS | PASS |
| 32 | PASS | **异常** | PASS | **异常** |
| 33 | PASS | PASS | PASS | PASS |
| 63 | PASS | PASS | PASS | PASS |
| 64 | PASS | **异常** | PASS | **异常** |

对于通过的长度，无掩码与全开掩码 logits 最大差异均为零。

另外，包含真实左 padding 的 `generate()` 在本次 30、31、32、33、63、64、65 token 输入中也触发拒绝，部分属于历史封块掩码隔离的主动限制。以上全开掩码反例已经排除了该混淆因素。

**修复验收条件**

保持实际 query 时间维的语义，兼容 Transformers 的 packed GQA 表示。不能简单取消历史封块保护，否则会重新引入上一轮的因果性和掩码泄漏问题。

---

## 八、补充观察与非阻断事项

以下项目没有作为额外 P0/P1 重复计数，但建议在下一轮修复时一并处理。

### N3-01　版本化 HF 目录整体缺失时，两个公开接口的行为不一致

位置：

- `allint4/systems/bitplane_store.py:457–473`
- `allint4/systems/bitplane_store.py:475–489`
- `allint4/systems/bitplane_store.py:896–904`

版本目录整体缺失时：

- `get_hf_meta_path()` 坚持返回版本目录中的文件路径。
- `get_hf_meta_dir()` 可能回退到根目录。
- `recover_and_verify_store()` 会明确拒绝缺失目录。

建议三个接口对已声明版本目录、但目录实际缺失的情况采用一致的 fail-closed 语义。

### N3-02　Proxy 的 SDPA 参数支持范围应明确

位置：

`allint4/inference/kv_cache.py:120–131`

代理分派提取 `attn_mask`、`is_causal` 和 `scale`，没有实现非零 `dropout_p` 的对应语义。

在推理专用场景下，预期 dropout 为零。建议对非零值显式拒绝，避免被作为通用训练 SDPA 使用时静默改变语义。

### N3-03　KV 原始 Tensor 的所有权应明确

位置：

`allint4/inference/kv_cache.py:265–273`

首个 prefill 在没有已有 tail 时，可以直接保留调用方 Tensor 的引用。对 32-token 测试，更新后修改原 K，实际观察到同一 KVProxy 的输出发生变化。

建议文档和实现明确缓存是否拥有不可变快照，以及调用方何时可以复用输入缓冲区。此问题与 F-P1-08 的生命周期设计相关。

### N3-04　历史 Domestic-Accel HPC Benchmark 的推荐调用示例

位置：

`benchmarks/hpc/exp_hpc_dom_accel_true_fp64_unlock.py:1–10`

经验精度适用范围已得到改善。但示意写法：

```python
AllInt4Engine(..., precision="fp64", certified_exact=True)
```

容易使读者误以为两个参数属于构造器。

实际参数属于 `matmul()`。

```python
engine = AllInt4Engine(device="cpu")
result = engine.matmul(
    A, B,
    precision="fp64",
    certified_exact=True,
)
```

### N3-05　归档提供的是 SHA-256 截断前缀

`data/archive/MANIFEST.json` 使用字段：

```json
"sha256_16": "c5f45d4fb7fa2e13"
```

对应 SHA-256 摘要前 16 个十六进制字符。

本轮全部匹配。公开材料应准确说明当前清单保存了 64-bit 摘要前缀。若需要完整的归档内容寻址和长期独立验证，可另外保留 64 个十六进制字符的完整摘要。

---

## 九、文档、归档数据与演示页面

### 9.1 196 份归档 JSON

实际检查：

- Python 严格 `parse_constant` 拒绝 NaN、Infinity、−Infinity。
- Python `object_pairs_hook` 检查重复键。
- JavaScriptCore `JSON.parse()`。
- 检查清单路径集合。
- 检查 domain。
- 检查 `size_bytes`。
- 检查 `sha256_16`。
- 检查已记录的 `top_keys`。
- 逐文件比较工作树与目标提交 Git 对象字节。

结果：

| 核验项 | 结果 |
|---|---:|
| 仓库全部 JSON | 205 |
| 归档原始结果 JSON | 196 |
| 归档 domain | 13 |
| 实际归档总字节 | **5,117,003 B** |
| MANIFEST 总字节 | **5,117,003 B** |
| Python 严格解析 | 205/205 |
| JavaScriptCore 解析 | 205/205 |
| 归档文件集合 | 196/196 |
| 大小与摘要前缀 | 196/196 |
| 已记录 top_keys | 0 mismatch |
| Git blob 内容 | 196/196 |

核心复现：

```python
from pathlib import Path
import hashlib
import json

root = Path("data/archive")

def reject(x):
    raise ValueError(x)

def unique(pairs):
    assert len(dict(pairs)) == len(pairs)
    return dict(pairs)

manifest = json.loads(
    (root / "MANIFEST.json").read_bytes(),
    parse_constant=reject,
    object_pairs_hook=unique,
)

assert len(manifest["files"]) == 196

total = 0

for record in manifest["files"]:
    p = root / record["path"]
    b = p.read_bytes()

    assert len(b) == record["size_bytes"]
    assert hashlib.sha256(b).hexdigest()[:16] == record["sha256_16"]

    obj = json.loads(
        b,
        parse_constant=reject,
        object_pairs_hook=unique,
    )

    total += len(b)

assert total == manifest["total_bytes"] == 5117003
```

JavaScriptCore 独立解析：

```bash
"$JSC" -e '
for (const f of arguments)
    JSON.parse(read(f));
print(arguments.length)
' -- $(git ls-files '*.json')
```

输出：

```text
205
```

### 9.2 Theorem S9 独立回归

原始文件：

`data/archive/13_intelligence_density_and_zero_train/theorem_s9_real_zoo_intelligence_density.json`

计算方式：

\[
x_i=\log N_i
\]

\[
y_i=\log\rho_{\mathrm{static},i}
\]

\[
\gamma=-\operatorname{slope}(x,y)
\]

\[
R^2=\operatorname{corr}(x,y)^2
\]

复现代码：

```python
import json
import numpy as np
from pathlib import Path

p = next(Path("data/archive").glob("13*/theorem_s9_real_zoo*.json"))
rows = json.loads(p.read_text())["rows"]

for subset in (
    rows,
    [r for r in rows if r["platform"] == "H20"],
):
    for precision in ("base", "i4"):
        x = np.log([r["n_total_b"] for r in subset])
        y = np.log([
            r["rho_static_" + precision]
            for r in subset
        ])

        gamma = -np.polyfit(x, y, 1)[0]
        r2 = np.corrcoef(x, y)[0, 1] ** 2

        print(len(subset), precision, gamma, r2)
```

实测：

| 数据集 | 精度 | 独立复算 γ | 独立复算 R² | 文档口径 |
|---|---|---:|---:|---|
| 全 16 模型 | 基线 | 0.7852357665 | 0.9449253269 | 0.7852 / 0.9449 |
| 全 16 模型 | AllINT4 | 0.8928594526 | 0.9831320790 | 0.8929 / 0.9831 |
| 14 个 H20 模型 | 基线 | 0.8931889573 | 0.9300573109 | 0.8932 / 0.9301 |
| 14 个 H20 模型 | AllINT4 | 0.8874256836 | 0.9628602683 | 0.8874 / 0.9629 |

`data/archive/README.md:47` 与 `docs/MASTER_DATA_LEDGER.md:25,109–113` 的本轮修订口径一致。

**R-P1-11 闭环。**

该结论说明给定归档数据与所述回归系数相符。回归本身不能独立证明跨架构、跨硬件的普适因果定律。密度中显含参数量 \(N\) 的分母结构仍需保留在理论解释中。

### 9.3 Markdown、链接与隐私

| 检查 | 实测结果 |
|---|---|
| Markdown 文件 | 72 |
| 提取的本地文件引用 | 1,811 |
| 不存在的本地目标 | **0** |
| 带文件名的跨文档锚点 | 6，已检查对应标题 |
| 提取的外部链接 | 109 |
| Demo 本地静态资源引用 | 3，全部存在 |
| Demo 直接 fetch 的 JSON 路径 | 7，全部存在 |
| `/Users/<name>/` 与 `/home/<name>/` 路径扫描 | 文本范围未发现 |
| 常见 API token、私钥头 | 文本范围未发现 |
| PDF | 2 份，均可解析 |
| MP3 | 46 份，文件头及可读 ID3 元数据扫描 |

识别出的类似 IPv4 的文本包括 `0.0.0.0`、`127.0.0.1` 和版本号形式的 `12.3.1.4`。

**隐私证据边界：**

本轮没有在文本文件扫描中发现需要作为阻断项上报的本机绝对路径、常见 API 密钥或私钥材料。

两份 PDF 含署名作者元数据及各一处邮箱形式的文本。仅根据署名论文中的联系方式，不能认定为未授权隐私泄漏，也不能替作者证明其公开授权状态。

MP3 已进行文件头与可读元数据检查，没有对全部音轨逐秒人工听审。外部 URL 未联网验证。故本报告不签发无条件的“隐私零泄漏”和“所有外部链接当前有效”保证。

### 9.4 Demo 与 Python 模拟器

目标文件：

- `demo/index.html:2993–3054`
- `demo/index.html:3138–3157`
- `demo/spacetime_intel_sim.py:88–145`
- `demo/spacetime_intel_sim.py:165–185`

实测：

- JavaScriptCore 成功编译完整内联脚本。
- 实际提取 BigInt 乘法实现，并与 Python 模拟器独立差分。
- S 取 `1,2,3,6,14,29`。
- 两个乘数分别遍历 `−18…18`。

样本总数：

\[
6\times37\times37=8,214
\]

结果：

```text
8,214 comparisons
0 mismatches
```

关键反例：

```text
输入    17 × 17
S       2
JS      288
Python  288
真值    289
```

本轮页面已经明确标记 S=2 上三角截断及稠密三角调度上限，原误导性展示得到修正。

Python `run_self_tests()` 通过，包括：

```text
N=17 across 16 chiplets
dot=17.000000000000
drift=0.0e+00
S=1 PASS
div0 / sqrt(-1) PASS
```

JS 使用 192-bit 固定精度，Python 模拟器使用 60-bit 固定精度，两者的高级除法、开方及极端指数域没有通过上述整数乘法差分取得全面等价证明。

### 9.5 PDF 快照

| 文件 | 实际页数 | 公开引用 |
|---|---:|---|
| `demo/paper/AllINT4_Grand_Unified_Monograph.pdf` | 39 | Demo v1 快照 |
| `docs/paper/AllINT4_Grand_Unified_Monograph.pdf` | 42 | 主 README 专著 |

两份 PDF 内容不同，各自页数与公开标注相符。使用 PDF 文本提取进行了页数、元数据、文本和本机路径检查；没有执行完整逐页视觉排版签核。

### 9.6 Benchmark 和复现脚本

45 个 benchmark Python 文件均通过静态语法检查。重点复核：

| 路径 | 结论 |
|---|---|
| `benchmarks/train/t5_grpo_zero_drift.py` | 使用 FP64 GEMM 模拟整数点积的实现及范围说明已辨明，真实 GPU 训练未复跑 |
| `benchmarks/train/t6_train_kernel_bench.py` | 冷热分区及三角乘法独立 CPU 整数参考 90 组通过 |
| `benchmarks/hpc/exp_hpc_dom_accel_true_fp64_unlock.py` | 已限定历史经验精度及极端输入保证范围 |
| `benchmarks/hpc/hpc6_7_8_quad_fsm_bitplane.py` | 最高位 carry 反例通过 |
| `benchmarks/smoke_test.py` | 本机三个检查项通过 |
| `reproduce.sh` | Shell 检查通过，BF16 exact codec 和 CPU 模拟器通过 |
| `demo/launch_demo.sh` | Shell 检查通过 |

T6 的独立输入覆盖：

```python
K = (0, 1, 2, 15, 16, 17, 31, 32, 33, 64, 127, 128, 129, 512, 1025)
rho = (0, 0.001, 0.125, 0.5, 0.99, 1)
```

对每个分区，独立参考为：

\[
Y=A_0B_0^\top+
\frac{A_{0,h}B_{1,h}^\top+A_{1,h}B_{0,h}^\top}{16}
\]

90 组均与 `triphase_split_mm()` 相符。

**本节没有把全部 45 个硬件实验认定为已重新执行。** 对多卡训练、数据集下载、模型推理、H20/Domestic-Accel 性能和功耗结果，本轮能够建立的主要是脚本静态一致性和归档可解析性。

---

## 十、专用硬件及后续签核边界

以下事项无法由本机 arm64 CPU 环境完成。

| 待签核项目 | 必需环境 | 验收重点 |
|---|---|---|
| CUDA Flash Decode 与 Prefill | NVIDIA H20 或对应 CUDA GPU | 混合 mask、32-token 边界、dense/cache、DP4A/MMA 路径 |
| Exact-i64 / Exact-i128 | NVIDIA GPU、对应原生内核 | B1/B8 一致性、五 limb 跨 rank 归约、溢出边界 |
| Domestic-Accel Triton | 某国产 AI 芯片 | RNE、sealed/tail PV、多个 32-token 块、不同 softmax 分区 |
| Domestic-Accel accel_sdk | DomAccel SDK 和 Domestic-Accel | 两份缺少 `xpu/runtime.h` 的源文件及实际执行 |
| TP/EP | 多卡 NCCL/accel_sdk | 真实 collective、rank 空分片、不同设备和通信顺序 |
| Epoch-RCU | CUDA、多 stream、VMM | DMA 并发提交、设备事件、真实 unmap 和物理回收 |
| BitPlane-FS | 可写持久介质、实际文件系统 | fsync、原子 rename、电源故障、跨进程互斥 |
| H20/Domestic-Accel 基准 | 对应模型、硬件与数据集 | 性能、功耗、吞吐、延迟及准确率 |
| RTL 物理签核 | ASAP7、Nangate、相同工艺角 | STA、面积、功耗、拥塞、CDC、存储宏与时序闭合 |
| 完整公开材料 | 联网及人工内容检查 | 外链可达、音轨隐私、PDF 逐页视觉及授权信息 |

本次没有获得这些设备的独立实机结果。归档中的历史值应作为既有实验记录引用，不能冠以本轮独立复测通过。

---

## 十一、下一轮必须满足的验收条件

建议将本报告的 13 项反例直接固化为持续回归测试。

| 验收门 | 最低验收要求 |
|---|---|
| G1 · 静态显存安全 | `192 GiB / 5×131072` 反例正确判定静态容量不足 |
| G2 · 物理容器预算 | 实际分组、实际分片字节与 Bootstrap 一致 |
| G3 · 极值 Linear/KV | `2^125` 输入的零输出、单位输出及常量恢复正确 |
| G4 · AWQ 完整链 | 有限输入不得静默产生非有限输出 |
| G5 · batch/head 隔离 | 改变其他 batch/head 的掩码，本位置输出逐位不变 |
| G6 · CUDA mask | 混合全开和因果行不能被错误归约成单个 causal 标志 |
| G7 · 长上下文内存 | 一维 mask 分类没有平方级临时矩阵 |
| G8 · 物理 KV 驻留 | 前向后直接遍历 storage 与公开字节接口一致 |
| G9 · 封块清理 | 普通单 token decode 在缺失必要 raw 时显式拒绝或保持正确表示 |
| G10 · Domestic-Accel | 33、34、48、63 等多块 PV 与参考算式一致 |
| G11 · CLI | 官方顶层脚本及 package 两种导入方式均通过 |
| G12 · ColdCache | 淘汰后默认 RoPE 位置等于真实逻辑位置 |
| G13 · GQA | 两模型在 32/64 prefill 后，全开 mask 与无 mask 的 decode 均成功且一致 |

同时必须保持：

- 159 项既有测试继续通过。
- 当前 25 项 SAT 证明继续通过。
- 门级差分维持零差异。
- 196 份归档继续满足严格 JSON 与摘要一致性。
- 新增物理布局及数值规格变化同步更新测试、清单和公开文档。

对于不得在本机执行的设备路径，应由具备对应硬件的复核者补齐实际记录。无法执行本身没有被作为本轮新增 P1 计数。

---

## 十二、最终签署

### 12.1 可确认事项

1. 目标提交、工作区、476 个跟踪文件及本轮 21 个变更文件完整一致。
2. 上一轮全局 FIFO 原子背压 P0 已取得实质性闭环。
3. 优化器 `w_out=744` 及移位、SR、unsigned v、次正规边界取得独立验证。
4. 全部 19 份 RTL 通过通用综合与结构检查。
5. 159 项既有测试通过。
6. 196 份原始归档通过严格解析和清单核对。
7. S9 16 模型及 14 个 H20 模型的独立回归一致。
8. 真实 Transformers 5.27.1 短序列原反例通过。
9. CleanEngine 两次更新的 36 层物理驻留总量核算准确。

### 12.2 不予签署事项

本次没有获得以下结论所需的证据：

- 所有合法工作负载均符合 Auto-KV 的联合安全上限。
- 物理容器与 Bootstrap 的实际部署字节完全一致。
- 所有公开支持的有限数值在真实转换和推理链中都保持有效。
- 所有注意力掩码均满足 batch/head/因果隔离。
- AllINT4 KV 的实际常驻内存符合公开压缩承诺。
- CUDA、Domestic-Accel 与通用注意力的全部有效输入表示一致。
- Transformers 5.27.1 两种缓存均能正确覆盖真实长序列默认位置及 GQA 解码。
- 全部 45 个 benchmark 硬件实验已重新执行。
- 全部文档数字、外部链接、PDF 和音频内容均取得无条件发布保证。

### 12.3 唯一终局裁决

| 最终指标 | 结果 |
|---|---|
| 已确认未闭环 P0 | **0** |
| 已确认必须修复 P1 | **13** |
| 补充非阻断观察 | **5** |
| 既有仓库测试失败 | **0/159** |
| 已执行 SAT 证明失败 | **0/25** |
| 已执行门级差分错误 | **0/161,440 bit** |
| 仓库文件改动 | **0** |
| 审计结束时工作区 | **干净** |
| **最终裁决** | **REJECT** |

**审计提交**

```text
573556c0b975e8f9389cabf50f1bf02fec689426
```

**正式审稿意见**

该提交已经消除了上一轮最严重的 RTL 原子背压问题，并显著提高了软件、硬件和归档之间的一致性。然而，本轮对真实模型、实际底层存储和极值数值消费路径的独立复核，仍然发现了可以确定复现的错误安全判定、数值溢出、掩码隔离失效及真实解码异常。

这些缺陷具有实际功能影响，不能通过既有测试全绿、历史实验结果或增加免责声明消除。

**依据用户指定的零 P0、零必须修复 P1 验收标准，本提交不具备全仓无保留 ACCEPT 条件。最终裁决为 REJECT。**