# AllINT4 Kit 第六轮独立全仓终局审计报告

**Round 6 Independent Full-Repository Verification**

| 审计属性 | 本轮记录 |
|---|---|
| 目标仓库 | `allint4_kit` |
| 目标 Commit | `be495fb724083017e305861e187ded87e94cde3c` |
| 对照 Commit | `94c9fa0466644ef8378278472fcc8b7c5dc07cbd` |
| 目标 Git Tree | `e81f01b16578a0c77bcc151c20c1adaa2fbf2971` |
| 审计日期 | 2026-12-23 |
| 审计模式 | 单一独立审稿人、只读沙盒、离线验证、连续上下文 |
| 已确认 P0 | **0** |
| 必须修复 P1 | **11** |
| 全量单元测试 | **177/177 PASS** |
| 真实 packed GQA logits | **54/54 PASS** |
| 非零 dropout 拒绝 | **18/18 PASS** |
| Domestic-Accel 随机完整源码重放 | **312/312 PASS** |
| RTL 综合 | **19/19 文件，42 个模块** |
| Yosys SAT | **25/25 PASS** |
| Git Blob 完整性 | **484/484 PASS** |
| 严格 JSON | **205/205 PASS** |
| 原始归档完整性 | **196/196 PASS** |
| 最终裁决 | **REJECT** |

---

# 一、终局裁决

# **REJECT**

本轮严格锚定不可变提交 `be495fb724083017e305861e187ded87e94cde3c`，完成了第五轮全部 12 道验收门的重新执行，并进一步构造了同指数多组抵消、跨样本归约分支、组内极端动态范围、偏置抵消、因果掩码广播、CUDA prefill/decode 切换、旧动态库 ABI、真实 Transformers 批量 padding 和标准 `DynamicCache` 等扩展反例。

第五轮的全部具体原始反例均取得了预期的修复结果。特别是：

- `649dfac` 真实旧 GDN 账本的 4.5 GiB 漏计已经消失。
- `d39ddf9` 的 GiB-only 旧账本已经对舍入不确定性采取保守拒绝。
- 第五轮双分组溢出及三分组有限残余的定向反例已经通过。
- 原始 AWQ 极值激活和 BF16 次正规跨样本反例已经通过。
- CUDA 的 `rd % 4` guard、DP4A `cur_blk`、FP32 minimum 缓冲区及原始未来 V 分派反例已经修复。
- ColdCache 的二次方持久掩码及原始四维 padding 泄漏已经修复。
- 普通多 query 不再仅凭 `_last_update_len == 1` 被直接识别成折叠 GQA。
- 既有生产加载入口的 54 对 logits 及 18 次 dropout 拒绝继续通过。

然而，扩大输入范围和跨模块验证后，本轮确认 **11 项必须修复的独立 P1**。

其中：

- **8 项**具有本机直接执行的 CPU 或真实 Transformers 反例。
- **3 项**具有 CUDA 分派、实际张量算式重放或确定性源码证据，仍需 NVIDIA GPU 实机复核。
- **0 项**达到本轮已确认 P0 的证据门槛。

即使暂时排除全部 3 项 CUDA 相关问题，剩余 8 项本机实测问题仍足以独立否决本提交。

本轮没有编辑、创建或删除仓库文件，没有建立审稿分支，没有提交修复补丁。

## 1.1 必须修复问题总表

| 编号 | 关联验收门 | 必须修复缺陷 | 证据 |
|---|---|---|---|
| R6-P1-01 | G5-01、02 | Auto-KV 接受零或负的 KV 字节成本，公开 CLI 可签发虚假 SAFE，非法 ceiling 也可使求解器与检查器矛盾 | A-CPU |
| R6-P1-02 | G5-03 | 同指数五分组抵消的精确结果为 5，当前归约可返回 `-Inf` | A-CPU |
| R6-P1-03 | G5-03 | 有限偏置能够将结果拉回可表示域，但当前实现先恢复溢出的点积再加 bias | A-CPU |
| R6-P1-04 | G5-04、05 | 同一分组中的零权重极值激活能使另一个有效通道完全下溢，输出从 1 变为 0 | A-CPU |
| R6-P1-05 | G5-03、05 | 新归约仍使用整个 batch 的全局快速路径判据，另一行零权重激活使本行输出从 0 变为 1 | A-CPU |
| R6-P1-06 | G5-04、05 | CUDA FP16 Hadamard 旋转在进入 Triton guard 前已产生 Inf，零权重 `M=4/5` 返回 NaN | B-Replay、C-Static |
| R6-P1-07 | G5-06 | `is_causal=True` 时，合法 1D–4D 广播掩码与显式展开不等价，未来掩码位能够改变早期输出 | A-CPU |
| R6-P1-08 | G5-08、09 | CUDA DP4A 已采用两子空间和后缩放，MMA prefill 仍使用单一整行量化与提前缩放，31→32 边界破坏同前缀等价 | B-Replay、C-Static |
| R6-P1-09 | G5-09 | Flash minimum 缓冲区由 FP16 变为 FP32，但动态库名称与加载 ABI 未版本化，可静默加载旧解释器 | B-Replay、C-Static |
| R6-P1-10 | G5-10、11 | 两样本共享二维 padding mask 时，ColdCache 的有效性查找失效，被遮蔽 token 再次污染真实模型 decode logits | A-HF |
| R6-P1-11 | G5-12 | 已获真实 `pack_gqa` 标签的 dense K/V 路径仍未解折叠，生产 packed 模型搭配 Transformers `DynamicCache` 出现 logits 差异 | A-HF、A-CPU |

同一根因在 CleanEngine 和底层 fused 实现中重复出现时只计一项。

---

# 二、六轮审计演进

| 轮次 | Commit | 已确认 P0 | 必须修复 P1 | 测试数 | 裁决 |
|---|---|---:|---:|---:|---|
| R1 | `649dfac` | 1 | 15 | 历史归档口径 | REJECT |
| R2 | `795b497` | 1 | 11 | 159 | REJECT |
| R3 | `573556c` | 0 | 13 | 159 | REJECT |
| R4 | `607d7c1` | 0 | 11 | 159 | REJECT |
| R5 | `94c9fa0` | 0 | 12 | 168 | REJECT |
| **R6** | **`be495fb`** | **0** | **11** | **177** | **REJECT** |

前五轮数据依据目标提交中的历史审稿归档和本会话的历史结果核对。

本轮已经连续第四轮没有确认新的 RTL P0。FIFO 原子背压、E8M0 极端指数及下界舍入、Q32 sticky flag 和 H128 极值性质均维持通过。

当前主要未闭环问题集中在以下接缝：

1. 数学上可表示的结果与实际 FP32 中间计算顺序。
2. 量化与归约快速路径的逐样本独立性。
3. 掩码广播语义与物理封块表示选择。
4. CUDA 多条执行路径之间的数值一致性。
5. Transformers 标准缓存和定制物理缓存之间的调用语义。
6. 公开安全预算与输入合法性验证。

---

# 三、实际环境与证据等级

## 3.1 环境

| 项目 | 实测值 |
|---|---|
| 操作系统 | macOS 27.0.1 |
| CPU 架构 | ARM64 |
| 系统 Python | 3.9.6 |
| 科学计算 Python | 3.12.16 |
| PyTorch | 2.9.1 |
| NumPy | 2.5.5 |
| Transformers | **5.27.1** |
| Yosys | YoWASP 0.72，`fef57373c` |
| C++ 编译器 | Apple Clang 21.0.0 |
| JavaScript | JavaScriptCore `jsc` |
| CUDA | `torch.cuda.is_available() == False` |
| NVIDIA H20 | 不可用 |
| 某国产 AI 芯片 | 不可用 |
| DomAccel SDK | 缺少 `xpu/runtime.h` |
| PDK、STA | 不可用 |

## 3.2 证据分类

| 等级 | 适用范围 |
|---|---|
| **A-CPU** | 本机实际执行目标代码，取得数值、异常、存储或接口结果 |
| **A-HF** | Transformers 5.27.1 真实模型前向、真实张量、真实转换与缓存计算 |
| **A-SAT** | 实际 Yosys SAT 求解，限于列出的输入域、状态假设和展开深度 |
| **B-Replay** | 从目标源码提取算式进行 CPU 重放，或捕获真实 Python launcher 的参数、分支及底层缓冲区 |
| **C-Static** | 依据可达代码路径、ABI、索引、数学公式直接判定 |
| **H-Pending** | 必须由目标 GPU、DomAccel、专用 SDK、集群或物理设计环境完成的验证 |

## 3.3 只读执行方法

所有 Python 调用均设置了：

```bash
export PYTHONDONTWRITEBYTECODE=1
export GIT_OPTIONAL_LOCKS=0
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export ALLINT4_DISABLE_CPP_EXT=1
```

只读沙盒没有可写临时目录。因此，本轮对以下需要临时写入的执行设施采用了内存适配。

- Python 依赖初始化时的临时模块。
- 依赖临时目录的存储及文件系统测试。
- smoke 测试的临时目录、safetensors 和子进程调用。
- YoWASP 启动器的临时目录及缓存管理。
- Yosys 形式化 harness。
- Domestic-Accel Triton 算式重放。

Yosys 使用本机已有的 WebAssembly 编译缓存。没有修改 YoWASP 的安装文件或缓存文件。

真实模型层、模型前向、物理量化、KV 缓存、真实 runner、目标 Python 算式、RTL 和 SAT 求解均实际执行。

磁盘断电恢复、真实 `fsync` 持久性、完整独立 CLI 进程环境、真实 GPU 指令及新编译本地动态库仍在本轮证据范围之外。

---

# 四、Git 基线与对象完整性

## 4.1 Git 基线

开始和结束时均重新执行了以下检查。

```bash
git rev-parse HEAD
git rev-parse origin/main
git rev-parse 'HEAD^{tree}'
git status --porcelain -uall
git diff --check 94c9fa0..HEAD
git fsck --full --no-dangling
```

实测：

```text
HEAD
be495fb724083017e305861e187ded87e94cde3c

origin/main
be495fb724083017e305861e187ded87e94cde3c

HEAD^{tree}
e81f01b16578a0c77bcc151c20c1adaa2fbf2971

git status --porcelain -uall
<empty>

git diff --check
<empty>

git fsck --full --no-dangling
<empty>
```

本轮验证的是本地保存的 `origin/main` 引用。审计期间没有执行网络 fetch。

工作区存在与上一轮相同的三个既有 ignored 动态库。

```text
allint4/hpc/liballint4_hpc_ext.dylib
allint4/systems/libbitplane_ann.dylib
hardware/kernels/libcpu_simd_g128_gemm_abi2_i32perm.dylib
```

它们未计入 Git 跟踪文件。使用这些既存库的测试不构成对其二进制构建来源的独立证明。

## 4.2 全部 484 个跟踪文件

| 类型 | 数量 |
|---|---:|
| JSON | 205 |
| Python | 110 |
| Markdown | 78 |
| MP3 | 46 |
| Verilog | 19 |
| CUDA | 11 |
| C++ | 6 |
| Shell | 2 |
| PDF | 2 |
| TXT | 2 |
| HTML | 1 |
| 无扩展名 | 2 |
| **合计** | **484** |

使用以下对象构造方法独立核对工作区原始字节。

```python
from pathlib import Path
import hashlib
import subprocess

target = "be495fb724083017e305861e187ded87e94cde3c"

rows = subprocess.check_output([
    "git", "ls-tree", "-rz", target
]).decode().rstrip("\0").split("\0")

assert len(rows) == 484

for row in rows:
    meta, filename = row.split("\t", 1)
    data = Path(filename).read_bytes()

    blob = (
        b"blob "
        + str(len(data)).encode()
        + b"\0"
        + data
    )

    assert hashlib.sha1(blob).hexdigest() == meta.split()[2]
```

**484/484 Git Blob 完全一致。**

110 份 Python 源码另行使用内存 `compile()` 检查，全部通过。

## 4.3 全部变更文件

| 文件 | 新增行 | 删除行 |
|---|---:|---:|
| `allint4/inference/backend_ops.py` | 30 | 28 |
| `allint4/inference/kv_cache.py` | 51 | 5 |
| `allint4/ucmc/auto_kv_budget.py` | 22 | 11 |
| `allint4/ucmc/ucmc_clean_engine.py` | 225 | 90 |
| `docs/audit/R5_94c9fa0_REJECT.md` | 2,838 | 0 |
| `docs/audit/README.md` | 2 | 1 |
| `hardware/kernels/cuda_flash_decode_u8_kv.cu` | 193 | 83 |
| `hardware/kernels/cuda_flash_prefill_u8_kv.cu` | 6 | 6 |
| `hardware/kernels/fused_triton_w4a16_w8a16.py` | 76 | 21 |
| `tests/test_r5_gates.py` | 249 | 0 |
| **总计** | **3,692** | **245** |

本轮从旧 Blob 出发，逐文件在内存中解析 unified diff 并重放全部 hunk，验证上下文、删除行、新增行和最终文件原始字节。

**10/10 文件完全重放成功。**

以下文件集合与第五轮目标保持字节一致。

- 全部 RTL。
- 原有测试文件。
- `benchmarks/`。
- `data/`。
- `demo/`。
- `hardware/kernels/dom_accel_triton_ops.py`。

---

# 五、全量单元测试及生产模型验证

## 5.1 全量测试结果

| 测试文件 | 执行数 | 结果 |
|---|---:|---|
| `tests/test_auto_bootstrap.py` | 14 | PASS |
| `tests/test_core_5tracks.py` | 5 | PASS |
| `tests/test_bitplane_comm.py` | 6 | PASS |
| `tests/test_bitplane_dma.py` | 7 | PASS |
| `tests/test_zerofloat_zkml.py` | 6 | PASS |
| `tests/test_precision_type_checker.py` | 35 | PASS |
| `tests/test_ucmc_silicon.py` | 16 | PASS |
| `tests/test_bitplane_vr.py` | 15 | PASS |
| `tests/test_bitplane_3dgs.py` | 7 | PASS |
| `tests/test_bitplane_ann.py` | 12 | PASS |
| `tests/test_core.py` | 6 | PASS |
| `tests/test_allint4_hpc.py` | 11 | PASS |
| `tests/test_bitplane_and_q32.py` | 8 | PASS |
| `tests/test_v22_training_and_ucmc.py` | 11 | PASS |
| `tests/test_r4_gates.py` | 9 | PASS |
| `tests/test_r5_gates.py` | 9 | PASS |
| **总计** | **177** | **177 PASS** |

其中：

- 158 项通过 unittest 执行，未报告 unittest skip、failure 或 error。
- `test_bitplane_3dgs.py` 的 7 个脚本式测试实际执行通过。
- `test_bitplane_ann.py` 的 12 个脚本式测试实际执行通过，报告 `ARM64_NEON_SDOT`。

没有将未满足设备条件的 GPU 内部分支计为设备实测。

本轮仍覆盖了核心算术、HPC、ANN、RCU、BitPlane 存储、OrthFisher 状态恢复、训练与 UCMC、Codec、预算及推理回归测试。

## 5.2 新增 `test_r5_gates.py` 的覆盖边界

本文件新增 9 个测试方法。

| 第五轮门 | 新增测试实际覆盖 | 本轮额外检验 |
|---|---|---|
| G5-01 | 模拟缺少 recurrent slot 的旧账本 | 真实 `git show` 历史模块 |
| G5-02 | 人工构造 GiB-only 账本 | 真实旧提交和精确差值 |
| G5-03 | 双组抵消、三组残余 | 同指数五组、排列变化、偏置 |
| G5-04 | 原始 AWQ 极值及零权重 | 同组极端动态范围、微小 AWQ 权重 |
| G5-05 | 原始 BF16 两样本 | 多组快速归约跨样本 |
| G5-06 | T=34 掩码 | T=35、36、63，显式 causal、未来掩码位 |
| G5-07 | 四个非四对齐 rd | 0 至 32 的全部偶数，dense 与 proxy |
| G5-08 | 没有独立 kernel 数值测试方法 | DP4A 两 query 源码及 launcher |
| G5-09 | 未来 V 分派次数 | FP32 指针内容、MMA 与 DP4A 算式、旧 ABI |
| G5-10 | 首次 prefill 驻留 | 两次续写及 transient 状态 |
| G5-11 | 两模型、单 batch 四维掩码 | 多位置、浮点掩码、两样本、物理掩码 |
| G5-12 | 普通多 query 拒绝 | 真实 packed 模型、标准 DynamicCache、真实标签 |

尤其值得注意，当前 CleanEngine 的 CPU 前向已经直接进入本地 FP32 实现。仅将 `ce.fused_w4a16_linear` 替换为 `None`，在 CPU 上不能保证覆盖底层 fused 文件中的独立实现。

本轮对适合直接对照的未旋转物理包另外调用了 `fused_w4a16_linear()`。

## 5.3 `tests/smoke_cpu.py`

在内存 I/O 适配下重新执行原始 smoke 主要流程及断言。

| 项目 | 实测结果 |
|---|---|
| 两层随机 Llama | PASS |
| 实际 INT4 转换 | PASS |
| 物理 safetensors 序列化与加载 | PASS |
| 源模型隐藏后的 packed 加载 | PASS |
| Runner Sandbox | `banned=0/0` |
| Runner 整数矩阵调用 | 424 |
| Verify Gate 1 | `banned_gemm=0, banned_sdpa=0` |
| Verify 整数矩阵调用 | 2,302 |
| Verify Gate 2 | `rev17=0, rev32=0` |
| Verify Gate 3 | `pos31=0, pos35=0` |
| Verify Gate 5 | 成功生成 16 tokens |
| 原始 smoke 主要断言 | PASS |

**证据评级为 A-HF，具有只读 I/O 适配。**

## 5.4 真实 packed 模型物理位宽

除原始 smoke Llama 外，另外生成并实际转换以下 8 个模型。

```python
vocab_size = 128
hidden_size = 128
intermediate_size = 256
num_hidden_layers = 2
num_attention_heads = 4
num_key_value_heads = 2
head_dim = 32, 64, 128, 256
```

模型类别分别为真实 `Qwen3ForCausalLM` 和 `LlamaForCausalLM`。

每个模型均使用实际 converter、实际 runner 和完整封块去重 storage 进行检查。

| D | rd | 实测每头封块字节 | manifest 字节 | 实测 `b_KV` | manifest `b_KV` |
|---:|---:|---:|---:|---:|---:|
| 32 | 16 | 1,552 | 1,552 | 6.062500 | 6.062500 |
| 64 | 16 | 2,736 | 2,736 | 5.343750 | 5.343750 |
| 128 | 16 | 5,104 | 5,104 | 4.984375 | 4.984375 |
| 256 | 16 | 9,840 | 9,840 | 4.8046875 | 4.8046875 |

两种模型和额外的 smoke 模型共 9 个实例均取得正确的实际物理与 manifest 对照结果。

## 5.5 生产加载入口 GQA 与 dropout

实际调用：

```python
model, manifest, _ = run.load_packed_model(
    packed_dir,
    torch.device("cpu"),
)

cache = run.make_allint4_cache(model)
```

针对全部 9 个模型分别执行：

```text
prefill = 31, 32, 33, 63, 64, 65
```

比较相同 decode token 在无掩码与四维全开掩码下的输出。

| 验证项目 | 结果 |
|---|---:|
| 实际 packed 模型数 | 9 |
| 每模型长度数 | 6 |
| logits 对照数 | **54/54** |
| 最大绝对差 | **0** |
| Dense 非零 dropout 拒绝 | 9/9 |
| Proxy 非零 dropout 拒绝 | 9/9 |
| **非零 dropout 合计** | **18/18** |

以上结果在 `AllINT4DynamicCache` 路径下成立。

本轮另行使用 Transformers 自带 `DynamicCache`，发现生产加载入口仍存在独立问题，详见 R6-P1-11。

---

# 六、RTL 综合与形式化 SAT

## 6.1 全部 19 份 RTL 综合

实跑指令：

```yosys
read_verilog hardware/rtl_*/*.v
hierarchy -check
synth -noabc
check -assert
stat
```

| 目录 | 文件数 | 结果 |
|---|---:|---|
| `hardware/rtl_bitplane_dma/` | 9 | PASS |
| `hardware/rtl_int4_datapath/` | 4 | PASS |
| `hardware/rtl_ucmc_npu/` | 6 | PASS |
| **合计** | **19** | **PASS** |

实测共识别 42 个 module。

```text
Yosys 0.72
Git revision fef57373c

Warnings
19 unique messages
45 total

Logfile hash
97434d47a2

Reported synthesis time
106.52 s
```

综合日志标识与第五轮相同。`check -assert` 没有报告使本轮综合失败的问题。

本项证明了逻辑综合和相应结构检查通过，未覆盖标准单元映射、工艺时序、DRC、布线、面积和实际功耗。

## 6.2 Cluster4 与 FIFO 的 10 项 SAT

目标：

```text
hardware/rtl_int4_datapath/cluster4_i4c_pipe4_arb4_sh7.v
```

本轮重新从原始 RTL 建立内存 harness，暴露原子握手、计数、读写指针及全部 16 个物理 FIFO 槽位的 payload 性质。

| 编号 | 性质 | 求解范围 | 结果 |
|---|---|---|---|
| C01 | 全局原子握手和 one-hot grant | 任意组合输入 | PASS |
| C02 | `stall_out ⇒ push_ok == 0` | 任意组合输入 | PASS |
| C03 | 合法 occupancy 与计数守恒 | 2 拍 | PASS |
| C04 | 连续背压四拍后必解除 | 5 拍，初始计数合法 | PASS |
| C05 | 四 FIFO 全满、四请求持续持有后解除并同时接受 | 5 拍 | PASS |
| C06 | reset 后 ring 与 skid 状态 | 复位约束 | PASS |
| C07 | 禁止覆盖未读 payload，正确读取队头 | 合法 ring 状态 | PASS |
| C08 | 读写指针、计数、全部槽位数据转移 | 2 拍 | PASS |
| C09 | 双事务累计值 136 | 11 拍 | PASS |
| C10 | 多事务持续背压及排空，每路 552 | 37 拍 | PASS |

代表性性质：

```yosys
sat -seq 1 \
    -set stall_out 1 \
    -prove push_ok 0
```

```yosys
sat -seq 5 \
    -set rst_n 1 \
    -set-at 1 legal 1 \
    -set-at 1 fifo_full 15 \
    -set grp_done 15 \
    -prove-skip 4 \
    -prove stall_out 0 \
    -prove push_ok 15
```

其中 `legal` 表示每个 FIFO 计数位于 0 至 4，ring 检查使用：

\[
wr_i=(rd_i+cnt_i)\bmod4
\]

payload 转移检查覆盖：

\[
\{d[22:0],mx[3:0],mw[3:0],sh[6:0]\}
\]

每槽共 38 bits。

实测：

```text
SAT SUCCESS   10
SAT FAIL       0
Logfile hash  c3d3c03ee0
Reported time 20.14 s
```

## 6.3 E8M0、Q32、H128 的 15 项 SAT

| 编号 | 性质 | 结果 |
|---|---|---|
| E01 | 目标 step 子电路与 520-bit 独立移位参考 miter 等价 | PASS |
| E02 | 次正规 `w_out=744`，seed 自由 | PASS |
| E03 | 原始标准向量 `w_out=-24`，seed 自由 | PASS |
| E04–E07 | seed 0 下的 ±63.75、unsigned 127.75、-126 半量 | 4/4 PASS |
| E08–E11 | seed 65535 下对应的另一舍入分支 | 4/4 PASS |
| Q01 | 七拍过载 sticky `ood_flag` | PASS |
| Q02 | 任意已置位状态下一拍保持 | PASS |
| Q03 | reset 清零 | PASS |
| H01 | H128 全 32767 极值、输出序号及无溢出 | PASS |

E8M0 定向向量结果：

| seed | 输入类别 | `w_out` | `m_q_out` | `m_exp_out` | `v_q_out` | `v_exp_out` |
|---|---|---:|---:|---:|---:|---:|
| 自由 | 次正规原反例 | 744 | 1 | -126 | 16 | -126 |
| 自由 | 标准向量 | -24 | 64 | 0 | 128 | -1 |
| 0 | 负 mantissa 进位 | 1024 | -64 | 0 | 255 | -2 |
| 0 | 正 mantissa 进位 | -1024 | 64 | 0 | 255 | -2 |
| 0 | unsigned v 进位 | -254 | 127 | -2 | 128 | 0 |
| 0 | 次正规半量 | 0 | 1 | -126 | 192 | -2 |
| 65535 | 负 mantissa 另一分支 | 1024 | -127 | -1 | 255 | -2 |
| 65535 | 正 mantissa 另一分支 | -1024 | 127 | -1 | 255 | -2 |
| 65535 | unsigned v 另一分支 | -508 | 127 | -2 | 255 | -1 |
| 65535 | 次正规半量另一分支 | 0 | 0 | -126 | 192 | -2 |

H128 复证：

```yosys
read_verilog hardware/rtl_ucmc_npu/ucmc_h128_butterfly.v
prep -top ucmc_h128_butterfly -flatten
memory_map
async2sync
opt

sat -seq 136 \
    -set-init-zero \
    -set rst_n 1 \
    -set-at 1 rst_n 0 \
    -set in_valid 1 \
    -set x_in 32767 \
    -set frame_sync 0 \
    -set scale_div128_en 0 \
    -prove-skip 135 \
    -prove out_valid 1 \
    -prove y_out 4194176 \
    -prove out_idx 0 \
    -prove out_ovf 0
```

\[
32767\times128=4,194,176
\]

实测：

```text
SAT SUCCESS   15
SAT FAIL       0
Logfile hash  4209bd5d9f
Reported time 18.03 s
```

## 6.4 形式化总账

| 组件 | 本轮实际通过 |
|---|---:|
| Cluster/FIFO | 10 |
| E8M0 | 11 |
| Q32 sticky flag | 3 |
| H128 | 1 |
| **合计** | **25/25** |

本轮未发现新的 RTL P0 或必须修复的 RTL P1。

上一轮及更早历史中的完整 UCMC 门级 161,440-bit 比较没有在本轮重做。其历史结果与本轮实际重新执行的综合和 SAT 分开保留。

---

# 七、第五轮 G5-01 至 G5-12 逐项闭环矩阵

| 验收门 | 原始定向反例 | 本轮扩展结果 | 结论 |
|---|---|---|---|
| G5-01 | 真实旧 GDN 账本三入口均恢复正确 | 另发现非法零成本输入可得到 SAFE | **原例通过，关联 R6-01** |
| G5-02 | GiB-only 账本不确定区间返回未验证 | 历史账本实际加载对照通过 | **通过** |
| G5-03 | 双组抵消和三组有限残余通过 | 五组同指数排列、偏置抵消、跨样本路径失败 | **部分闭环，R6-02、03、05** |
| G5-04 | 极值激活和 AWQ 逆缩放不再产生原 NaN | 组内动态范围与 FP16 旋转仍有错误 | **部分闭环，R6-04、06** |
| G5-05 | 原始 `2^-131` BF16 示例恢复 | 整个 batch 决定归约算法 | **部分闭环，R6-05** |
| G5-06 | 原始 `T=34`、`Mk=1`、`Mq=1` 通过 | T=35 起显式 causal 广播不等价 | **未完全通过，R6-07** |
| G5-07 | 非四对齐有效 rd 全部退出 Flash | 68 组 guard 对照通过 | **B-Replay 通过，H-Pending** |
| G5-08 | DP4A 改为 `q_pos/32`，原始分界正确 | MMA 与 DP4A 仍存在其他数值差异 | **原例通过，关联 R6-08** |
| G5-09 | 未来 V 不再使 FP16 minimum guard 切换 | MMA 仍未统一两子空间，旧 `.so` ABI 存在兼容风险 | **部分闭环，R6-08、09** |
| G5-10 | 两模型首次及续次 storage 统计一致 | 三种长度、18 次状态对照通过 | **通过** |
| G5-11 | 原始四维掩码、物理掩码及浮点掩码隔离通过 | 两样本共享二维 mask 仍污染解码 | **部分闭环，R6-10** |
| G5-12 | 五种普通多 query 输入均正确拒绝，54/54 和 18/18 通过 | 标准 DynamicCache 和真实 GQA tag 组合失败 | **部分闭环，R6-11** |

---

## 7.1 G5-01、G5-02 历史账本完整复跑

使用：

```python
import subprocess
import sys
import types

from allint4.ucmc import auto_kv_budget as kv

def historical_budget(ref):
    m = types.ModuleType("budget_" + ref)
    sys.modules[m.__name__] = m

    source = subprocess.check_output([
        "git", "show",
        ref + ":allint4/ucmc/auto_kv_budget.py",
    ])

    exec(source, m.__dict__)
    return m
```

本轮实际加载了该模块路径历史上的以下版本：

```text
d39ddf9
bc4b04c
785db00
97d96b2
83fad4f
649dfac
795b497
573556c
607d7c1
94c9fa0
be495fb
```

### G5-01

```python
old = historical_budget("649dfac")

ledger = old.compute_deterministic_kv_budget(
    80,
    1,
    old.FLAGSHIP_KV_SPECS["hybrid_gdn_328b"],
    20 * kv.GIB,
    max_running_reqs=256,
)
```

| 检查入口 | 峰值 GiB | 静态 GiB | verdict |
|---|---:|---:|---|
| 池容量 `256*6144` | 79.985 | 71.160 | OOM_RISK |
| 并发 `6144,256` | 79.985 | 71.160 | OOM_RISK |
| 显式 `[6144]*256` | 79.985 | 71.160 | OOM_RISK |

其余受检历史版本在同例中也得到相同的三个风险裁决。

**此前漏计的 4.5 GiB 已补齐。**

### G5-02

```python
old = historical_budget("d39ddf9")

ledger = old.compute_deterministic_kv_budget(
    80,
    1,
    old.FLAGSHIP_KV_SPECS["mla_moe_600b"],
    20 * kv.GIB,
    max_running_reqs=192,
)
```

检查 16,372,800 tokens 以及：

```python
lengths = [131072] * 124 + [119872]
```

| 账本 | 插值峰值减 ceiling | 池入口 | 显式分布 |
|---|---:|---|---|
| `d39ddf9` | -530,317.312 B | UNVERIFIED_LEGACY_LEDGER | UNVERIFIED_LEGACY_LEDGER |
| 精确字节账本 | +6,400 B | OOM_RISK | OOM_RISK |

旧账本的虚假 SAFE 已消失。

### SWA 扩展

固定随机 seed 94，重复执行 1,000 个组合。

覆盖窗口 0、4096、8192、32768，不同上下文、并行请求数、显式 SWA 字节及非整数 token 费率。

逐一比较：

- `swa_bytes` 独立复算。
- Pool、concurrent、request_lengths 三入口峰值。
- 三入口静态占用。
- `SAFE` 与 0.90 静态、0.96 峰值上限的联合关系。

**1,000/1,000 PASS。**

---

## 7.2 G5-03、04、05 原始数值反例

| 示例 | FP32 | BF16 |
|---|---:|---:|
| 两组 \(+2^{129},-2^{129}\) | 0 | 0 |
| 三组 \(+2^{129},5,-2^{129}\)，关闭旋转 | 5 | 5 |
| 同例开启旋转 | 5.0000042915 | 5 |
| AWQ 原始激活，零权重 | 0 | 0 |
| 原始 BF16 次正规独立性 | 0.015625 | 0.015625 |

AWQ 非零原始样例，权重 \(2^{-12}\)、激活 \(2^{125}\)、scale \(10^{-4}\)：

| 实现 | FP32 输出 |
|---|---:|
| 原始 Linear | \(1.329227995784916\times10^{36}\) |
| Hadamard 开 | \(1.3292271242751282\times10^{36}\) |
| Hadamard 关 | \(1.088903546638985\times10^{36}\) |

关闭 Hadamard 时约有 18.08% 的相对误差，能够通过本提交新增测试的 25% 误差阈值。

原始非有限问题已经消失。AWQ 的小权重量化精度另见 N6-01。

---

## 7.3 G5-07、08、09 CUDA 分派复核

通过 Python 硬件入口拦截，在 CPU storage 上只读检查 launcher 实际收到的：

```text
Q
K_RAW / V_RAW
kb_min / v_min
nb
raw_start
T_raw
total_tk
D
rd
past_offset
is_causal
```

检查长度：

```text
31, 32, 33, 63, 64, 65
```

对每个长度分别执行 dense、proxy 和 `Tq=1/Tq=Tk`。

共完成 24 个基本组合及以下 7 个增量更新组合。

| 更新 | 完整封块数 | raw_start | T_raw |
|---|---:|---:|---:|
| 31 → 33 | 1 | 0 | 33 |
| 32 → 33 | 1 | 32 | 1 |
| 32 → 65 | 2 | 32 | 33 |
| 63 → 65 | 2 | 32 | 33 |
| 65 → 97 | 3 | 64 | 33 |
| 30 → 96 | 3 | 0 | 96 |
| 32 → 64 | 2 | 32 | 32 |

所有已捕获的 raw K/V 均与预期张量片段一致。

所有受检非空 `kb_min`、`v_min` 的 FP32 数值均与对应原始张量 minimum 一致。

### 非四对齐维度

对：

```text
rd = 0,2,4,6,...,30,32
```

分别执行：

- `Tq=1`。
- `Tq=33`。
- dense。
- proxy。

共 \(17\times2\times2=68\) 个组合。

所有非四对齐 rd 均退出 Flash，四对齐 rd 均符合预期选择。

**68/68 PASS。**

### 非因果多 query

`D=32,Tq=2,Tk=33,rd=16` 实际 launcher：

```text
nb          = 1
raw_start   = 0
T_raw       = 33
past_offset = 31
is_causal   = 0
```

目标 CUDA 代码：

```cpp
const int cur_blk = q_pos / 32;
```

位置 31 和 32 已正确映射为不同 block。

### 未来 V 的 FP32 minimum

实际测试：

```text
-8
-65504
-65505
-131072
```

上述四个 V 值均进入相同 DP4A 分派。

Portable 早期 query 的第一通道均为：

```text
6.9521484375
```

因此原始 `65504` 分派切换反例已修复。

本轮在 MMA prefill 仍发现独立路径差异，详见 R6-P1-08。

---

## 7.4 G5-10、11 真实 ColdCache 验证

使用真实 Transformers 5.27.1 的 Qwen3 和 Llama，固定 seed 795。

```python
vocab_size = 128
hidden_size = 128
intermediate_size = 256
num_hidden_layers = 2
num_attention_heads = 4
num_key_value_heads = 2
head_dim = 32
W_ctx = 32
M_cold = 16
```

独立去重 storage 遍历全部 cache 字段中的张量、列表、元组及字典。

| 模型 | Prefill | 首次公开/实测字节 | Decode 1 | Decode 2 |
|---|---:|---:|---:|---:|
| Qwen3 | 64 | 45184 / 45184 | 45184 | 45184 |
| Qwen3 | 512 | 45184 / 45184 | 45184 | 45184 |
| Qwen3 | 1024 | 45184 / 45184 | 45184 | 45184 |
| Llama | 64 | 45184 / 45184 | 45184 | 45184 |
| Llama | 512 | 45184 / 45184 | 45184 | 45184 |
| Llama | 1024 | 45184 / 45184 | 45184 | 45184 |

全部 18 个检查点的公开统计与 storage 实测完全一致。

每次完成模型前向后：

```text
_step_has_padding_mask = False
```

此前持有的 `_step_mask_4d` 二次方 tensor 已被移除。

下列掩码变异测试也取得零 logits 差异。

- 单 batch 的四维 bool mask。
- 单 batch 的四维 `0/-inf` mask。
- 四维 prefill 接二维后续 decode。
- 真正淘汰后的物理对齐四维 mask。
- 显式两样本二维 mask。
- 显式两样本四维 mask。
- 原始固定位置 10 及其他 sink、eviction、ctx 位置。
- 默认 RoPE 与显式绝对 position IDs。

本轮在两样本共享一个二维 mask 的情形中发现新的隔离缺口。

---

# 八、Domestic-Accel 完整随机源码重放

目标：

```text
hardware/kernels/dom_accel_triton_ops.py
```

本轮重新提取目标提交中的原始函数进行 CPU 重放。

```text
_e5m3_ceil_t
_decode_e5m3_u8_t
_rnear
_pow2_comp_exp_t
_exp2_i32_t
_dom_accel_prep_qr_k
_dom_accel_prep_qb_k
_dom_accel_qkt_sealed_k
_dom_accel_prep_p_blk_k
_dom_accel_pv_sealed_k
_dom_accel_tail_pv_k
_dom_accel_tail_qkt_k
resolve_dom_accel_decode_k_plan
_triton_dom_accel_u8_kv_decode_sdpa_impl
```

对 Triton 指针、masked load/store、program ID、bitcast、整数位运算及浮点标量算式采用内存适配，执行原源码中的 QK、PV、封块、尾块及 online-softmax 合并顺序。

## 8.1 原始反例

```text
Portable 第一通道     5.5029296875
Domestic-Accel 重放第一通道     5.5029296875
最大绝对差            0
```

## 8.2 312 个随机组合

固定：

```python
torch.manual_seed(795)
```

| D | rd | Hq | Hk | dtype | 通过数 |
|---:|---:|---:|---:|---|---:|
| 32 | 16 | 1 | 1 | FP32 | 52/52 |
| 64 | 0 | 1 | 1 | FP32 | 52/52 |
| 64 | 64 | 2 | 1 | FP32 | 52/52 |
| 128 | 16 | 4 | 2 | FP32 | 52/52 |
| 128 | 64 | 2 | 1 | BF16 | 52/52 |
| 96 | 16 | 1 | 1 | FP32 | 52/52 |

长度：

```text
2,4,16,31,32,33,34,48,63,64,65,95,129
```

scale：

```text
D**-0.5
0.3
1.0
0.1234567
```

最终实测：

| 项目 | 结果 |
|---|---:|
| 非零随机 Q/K/V 全路径 | **312/312** |
| 最大绝对差 | **0** |
| RNE 负数及半整数探测 | 511/511 |
| 历史八个 PV 长度 | 8/8 |
| 历史 PV 最大误差 | 0 |

**B-Replay 通过。**

Domestic-Accel vendor Triton 编译、真实 DomAccel 指令、设备数据布局和执行性能仍为 H-Pending。

---

# 九、新发现及残留的 11 项 P1

以下反例均锚定第六轮目标提交。

为节省重复，除特殊说明外，数值和推理反例共用以下环境。

```python
import math
import torch
import torch.nn.functional as F

from unittest.mock import patch

from allint4.ucmc import ucmc_clean_engine as ce
from allint4.inference import backend_ops as bo
from allint4.inference.kv_cache import (
    AllINT4KVLayer,
    allint4_sdpa_dispatch,
)

torch.set_grad_enabled(False)

sd = bo.portable_blk32_e5m3_q2p2_sdpa
```

建议独立进程运行不同主题的复现，避免生产 runner 对全局 SDPA 的替换影响其他测试。

---

## R6-P1-01　Auto-KV 对非法存储成本仍可签发虚假 SAFE

**严重度 P1 · A-CPU**

### 位置

`allint4/ucmc/auto_kv_budget.py`

- 第 96–108 行。
- 第 148–152 行。
- 第 205–225 行。
- 第 245–248 行。
- 第 458–461 行。
- 第 578–616 行。
- 第 628–650 行。

### 根因

公开 CLI 接收浮点型 `--kv-dtype-bytes`，未对其严格正值和有限性进行域验证。

求解 token 数时使用：

```python
raw_tokens = int(
    available_kv_bytes // max(1.0, kv_b_per_tok)
)
```

但生成和检查物理占用时又使用未归一化的 `kv_b_per_tok`。

因此零字节或负字节的非法配置会被静默当成有效物理模型。

### 最小复现

```bash
PYTHONDONTWRITEBYTECODE=1 \
python3 allint4/ucmc/auto_kv_budget.py \
  --preset mla_moe_600b \
  --hbm-gib 80 \
  --tp 1 \
  --weight-gib 20 \
  --max-running-reqs 192 \
  --kv-dtype-bytes 0 \
  --check-tokens 20000000
```

实测：

```text
safe_max_total_tokens    39231842048
kv_pool_allocated        0 GiB
projected_peak_gib       40.262
effective_request_safe   true
verdict                  SAFE
```

该 preset 明确存在完整 KV 层，其每 token 真实存储成本不能为零。

同一配置使用默认的合法 `kv_dtype_bytes=1`：

```text
safe_max_total_tokens    16372736
20000000-token peak      84.894 GiB
verdict                  OOM_RISK
```

进一步检查底层 API：

```python
from allint4.ucmc.auto_kv_budget import *

r = resolve_auto_kv_budget(
    "mla_moe_600b",
    env_override_keys=(),
    hbm_gib=80,
    tp=1,
    weight_bytes_per_rank=20 * GIB,
    max_running_reqs=192,
    kv_bytes_per_token_override=-100,
)

print(r["ledger"]["memory_ledger_gib"])
print(r["effective_request_safe"])
```

实测安全容量仍为 39,231,842,048，峰值报告为负 3,613.488 GiB，`effective_request_safe=True`。

同族问题还包括 `safety_ceiling_ratio=1.1`。

```text
safe_max_total_tokens    18417280
projected_peak_gib       81.362
physical HBM             80
auto_budget_feasible     true
effective_request_safe   false
```

求解器与检查器对同一份账本得出相互矛盾的安全结论。

### 验收条件

1. 对存在实际 KV 层的配置，拒绝非有限、零或负的有效每 token 成本。
2. 对非法 HBM、workspace、ratio、上下文及并发参数实施统一域校验。
3. 求解器与独立检查器使用相同物理上限。
4. 不允许出现物理负占用或超过物理 HBM 却标记 `feasible_zero_oom=True`。
5. 保持已经修复的全部历史账本结果。

---

## R6-P1-02　同指数多分组抵消仍可产生负无穷

**严重度 P1 · A-CPU**

### 位置

- `allint4/ucmc/ucmc_clean_engine.py:279–325`
- `allint4/ucmc/ucmc_clean_engine.py:404–407`
- `hardware/kernels/fused_triton_w4a16_w8a16.py:165–212`
- `hardware/kernels/fused_triton_w4a16_w8a16.py:252–257`

### 根因

新实现使用有效指数降序排序，然后逐组执行 FP32 mantissa 加法及重新归一化。

排序可以解决第五轮 `[+A,5,-A]` 的特定次序。

但多个项具有相同有效指数时，降序排序无法保证大数抵消期间保留所有必要的低位。

本轮使用可以被当前 INT4 数字及 power-of-two scale 精确表示的权重构造反例，排除权重量化误差。

### 最小复现

```python
w = torch.nn.Linear(
    640, 1, bias=False, dtype=torch.float32
)
w.weight.zero_()

for i in range(4):
    w.weight[0, 128*i] = 2.0 ** 100
    w.weight[0, 128*i + 1] = 7 * 2.0 ** 100

w.weight[0, 512:514] = torch.tensor([1., 7.])

f = ce.UCMCFusedInt4Linear(
    w,
    use_hadamard=False,
)

a = 2.0 ** 60
b = a + 2.0 ** 37

x = torch.zeros(1, 640)

for terms in (
    [a, b, -a, -b, 5.],
    [a, -a, b, -b, 5.],
):
    x[0, ::128] = torch.tensor(terms)

    exact = math.fsum(
        x[0, i].item() * w.weight[0, i].item()
        for i in range(640)
    )

    print("reference", exact)
    print("clean", f(x))

    print(
        "fused",
        ce.fused_w4a16_linear(
            x, f.qweight, f.scales,
            gsize=f.gsize,
        ),
    )
```

### 实测

| 输入排列 | 精确参考 | CleanEngine | fused CPU |
|---|---:|---:|---:|
| `[a,b,-a,-b,5]` | 5 | `-Inf` | `-Inf` |
| `[a,-a,b,-b,5]` | 5 | 5 | 5 |

其中前四个有效分组的数学结果为：

\[
2^{160},\quad
2^{160}+2^{137},\quad
-2^{160},\quad
-2^{160}-2^{137}
\]

精确和为零。

将权重指数从 100 降低到 50，第一种排列仍然输出：

```text
-1.5474250491067253e26
```

将权重指数降低到 0，则得到：

```text
-137438953472.0
```

正确结果仍为 5。

### 验收条件

1. 同指数、同符号连续累加及随后反向抵消必须纳入测试。
2. 对可精确表示的物理包，禁止有限残余变成非有限输出。
3. 保证多个分组排列下的数学抵消不会因为丢失关键位而产生灾难性错误。
4. 可使用具备补偿能力的指数分桶、可靠的高精度回退，或对无法保证安全的域明确拒绝。
5. CleanEngine 与底层 fused CPU 实现必须分别实测。

---

## R6-P1-03　分组结果恢复早于 bias，使有限最终输出先溢出

**严重度 P1 · A-CPU**

### 位置

- `allint4/ucmc/ucmc_clean_engine.py:284–292`
- `allint4/ucmc/ucmc_clean_engine.py:320–325`
- `allint4/ucmc/ucmc_clean_engine.py:407–410`
- `hardware/kernels/fused_triton_w4a16_w8a16.py:169–177`
- `hardware/kernels/fused_triton_w4a16_w8a16.py:257–260`

### 根因

新算法将归一化后的点积恢复为普通 FP32 数值，再在外部加上 bias。

当未加 bias 的数学点积超出 FP32，但加入有限 bias 后重新落入可表示域时，中间恢复已经产生 Inf。

### 最小复现

```python
for dt in (torch.float32, torch.bfloat16):
    w = torch.nn.Linear(
        128, 1, bias=True, dtype=dt
    )

    w.weight.zero_()
    w.weight[0, :2] = torch.tensor([1., 7.])
    w.bias.fill_(-(2.0 ** 127))

    x = torch.zeros(1, 128, dtype=dt)
    x[0, 0] = 2.0 ** 127
    x[0, 1] = 2.0 ** 125

    f = ce.UCMCFusedInt4Linear(
        w, use_hadamard=False
    )

    ref = F.linear(
        x.double(),
        w.weight.double(),
        w.bias.double(),
    )

    print(f.scales)
    print(ref)
    print(f(x))
```

### 实测

```text
实际物理 scale       1
实际第一个 packed byte 249

FP64 参考            2.9774707105582116e38
FP32 当前输出        Inf
BF16 当前输出        Inf
```

数学推导：

\[
2^{127}+7\cdot2^{125}-2^{127}
=
7\cdot2^{125}
\]

最终值能够由 FP32 和 BF16 表示。

权重 `[1,7]` 的实际 scale 为 1，两个数字均能精确编码。

普通低精度 Linear 也可能在这个例子中先溢出，因此本轮使用 FP64 数学参考验证最终结果。

### 验收条件

1. 在可安全表示的公共指数域内合并 bias。
2. 对可表示的最终结果避免先物化 Inf。
3. 同时覆盖单分组、多分组、正负 bias 和 FP32/BF16。
4. 无法计算的扩展域应明确报错。

---

## R6-P1-04　组内无关极值导致有效小激活完全下溢

**严重度 P1 · A-CPU**

### 位置

- `allint4/ucmc/ucmc_clean_engine.py:369–389`
- `allint4/ucmc/ucmc_clean_engine.py:404–407`
- `hardware/kernels/fused_triton_w4a16_w8a16.py:229–241`
- 同文件第 252–257 行。

### 根因

本轮改为逐样本、逐分组预缩放，消除了第五轮的 AWQ 首次乘法溢出。

但每个组仍使用一个 `amax` 决定整个组的缩放。

即使某个极大激活只对应零权重，它仍然可决定组内其他激活的缩放指数，使真正参与点积的微小通道提前下溢。

### 最小复现

```python
for dt in (torch.float32, torch.bfloat16):
    w = torch.nn.Linear(
        128, 1, bias=False, dtype=dt
    )
    w.weight.zero_()

    w.weight[0, 0] = 2.0 ** 125
    w.weight[0, 2] = 7 * 2.0 ** 125

    f = ce.UCMCFusedInt4Linear(
        w, use_hadamard=False
    )

    x = torch.zeros(1, 128, dtype=dt)
    x[0, 0] = 2.0 ** -125

    for z in (0., 2.0 ** 125):
        x[0, 1] = z

        print(
            w(x).item(),
            f(x).item(),
            f.scales.item(),
        )
```

### 实测

| dtype | 零权重位置的激活 | 原始 Linear | 量化输出 |
|---|---:|---:|---:|
| FP32 | 0 | 1 | 1 |
| FP32 | \(2^{125}\) | 1 | **0** |
| BF16 | 0 | 1 | 1 |
| BF16 | \(2^{125}\) | 1 | **0** |

实际物理 scale 为：

```text
4.253529586511731e37 = 2^125
```

实际前两个 packed bytes：

```text
137, 143
```

权重数字可精确恢复。

当 `x[0,1]=2^125` 时，新算法选择：

\[
x_{\rm shift}=125-20=105
\]

有效通道的预缩放结果为：

\[
2^{-125}\cdot2^{-105}=2^{-230}
\]

远低于 FP32 最小次正规数。

该有效项在乘上大权重之前已经消失。

### 验收条件

1. 安全预缩放必须考虑组内动态范围。
2. 大激活只出现在零权重通道时，不得改变其余可精确计算的点积。
3. 增加组内指数跨度、稀疏数字、零权重通道及 AWQ 的联合测试。
4. 如果采用有限支持域，超出域时必须显式拒绝。

---

## R6-P1-05　整个 batch 的快速归约选择仍破坏样本独立性

**严重度 P1 · A-CPU**

### 位置

- `allint4/ucmc/ucmc_clean_engine.py:293–300`
- `hardware/kernels/fused_triton_w4a16_w8a16.py:178–187`

### 根因

新实现存在整个 tensor 的全局判据：

```python
if (
    bool((comb_shift.abs() <= 20.0).all().item())
    and bool((term_safe.abs() <= 1e24).all().item())
):
    return (
        term_safe * torch.exp2(comb_shift)
    ).sum(dim=-1)
```

某一行出现异常指数时，其他行也由普通 `sum()` 切换至指数排序归约。

这重新引入了第五轮要求消除的跨样本数值耦合。

### 最小复现

```python
for dt in (torch.float32, torch.bfloat16):
    w = torch.nn.Linear(
        512, 1, bias=False, dtype=dt
    )

    w.weight.fill_(1)
    w.weight[:, 384:] = 0

    f = ce.UCMCFusedInt4Linear(
        w, use_hadamard=False
    )

    x = torch.zeros(2, 512, dtype=dt)

    x[0, 0] = 2.0 ** 26
    x[0, 128] = 1
    x[0, 256] = -(2.0 ** 26)

    a = f(x)

    x[1, 384] = 2.0 ** 48

    b = f(x)

    print(a.flatten().tolist())
    print(b.flatten().tolist())
```

### 实测

```text
FP32
[0.0, 0.0]
[1.0, 0.0]

BF16
[0.0, 0.0]
[1.0, 0.0]
```

开启 Hadamard 后：

```text
FP32
[0.0, 0.0]
[1.0000008344650269, 0.0]

BF16
[0.0, 0.0]
[1.0, 0.0]
```

底层 fused CPU 独立调用在关闭旋转时产生同样的跨行变化。

第一行数学结果为：

\[
2^{26}+1-2^{26}=1
\]

第二行变化完全处于零权重分组，始终应输出零。

相同的第一行因为另一行的输入幅值而改变结果。

### 验收条件

1. 保证归约算法选择逐样本独立。
2. 对相同输入行，独立运行、与零样本混合、与极值样本混合必须保持一致。
3. 同步检查逐输出通道的全局判据是否产生类似干扰。
4. FP32、BF16、Hadamard 开关及两条实现均应覆盖。
5. 保留第五轮原始 `2^-131` 次正规样例。

---

## R6-P1-06　FP16 Hadamard 在 Triton guard 之前已溢出

**严重度 P1 · B-Replay、C-Static**

### 位置

- `allint4/ucmc/ucmc_clean_engine.py:333–364`
- `hardware/kernels/fused_triton_w4a16_w8a16.py:290–324`

### 根因

目标 CleanEngine 在使用 CUDA 时，先通过输入幅值判断是否允许 Triton 路径：

```python
(_x_max * _a_max) < min(
    1e12, _fmax_x * 0.25
)
```

对于 FP16：

\[
65504\times0.25=16376
\]

因此全 8192 的输入可以通过该判据。

随后代码执行 FP32 Hadamard，并将旋转结果提前转换回 FP16：

```python
xh = (
    xh.float().reshape(...) @ H
).reshape(...).to(orig_dtype)
```

全常量输入的首个旋转通道为：

\[
8192\sqrt{128}\approx92681.9
\]

超过 FP16 上限。

底层 fused guard 即使随后识别 Inf 并回退，也已经失去了原始有限输入。

### 只读 CPU 分派重放

```python
import fused_triton_w4a16_w8a16 as ft

w = torch.nn.Linear(
    128, 1,
    bias=False,
    dtype=torch.float16,
)
w.weight.zero_()

f = ce.UCMCFusedInt4Linear(w)

for m in (4, 5):
    x = torch.full(
        (m, 128),
        8192.,
        dtype=torch.float16,
    )

    print("CPU", f(x))

    with (
        patch.object(
            torch.Tensor,
            "is_cuda",
            property(lambda t: True),
        ),
        patch.object(ft, "HAS_TRITON", True),
    ):
        print("CUDA guard replay", f(x))
```

本轮还在进入底层 fused 函数前截获了 `xh` 实际张量。

### 实测

| M | 普通 CPU | 传入 fused 的旋转首通道 | CUDA 分派重放 |
|---:|---:|---:|---|
| 4 | 0 | Inf | NaN |
| 5 | 0 | Inf | NaN |

将输入改为 4096，结果为零。

将输入改为 16384，外层判据改走安全回退，结果也为零。

因此存在一个中间幅度区间，能够通过外层 guard，却在旋转转换时损坏数据。

本例不依赖实际执行 `tl.dot`。非有限中间结果已在进入 kernel 之前产生。

### 验收条件

1. 对旋转后的实际动态范围进行安全验证。
2. 不能将已经含 Inf 的旋转激活作为回退计算的输入。
3. 极值场景须保留原始张量，必要时重新执行安全旋转。
4. H20 上分别验证 `M=4/5`、4096、8192、16384 和阈值邻域。
5. 零权重的所有输出必须严格为零或明确拒绝。

---

## R6-P1-07　显式因果广播掩码仍存在未来位置干扰

**严重度 P1 · A-CPU**

### 位置

`allint4/inference/backend_ops.py`

- 第 1346–1377 行。
- 第 1384–1403 行。
- 第 1703–1719 行。

### 根因

`Mq=1` 的线性空间分类器在 `is_causal=True` 时，检查当前 query 之前是否已有被遮蔽 key。

其核心判据为：

```python
q_ok_4d = row_all_open | (
    q_pos_1 < first_masked
)
```

显式展开的 `Mq=Tq` 分支则要求整行全开，或整行恰好等于标准 causal mask。

该分支没有先忽略 `is_causal=True` 已经必然屏蔽的未来位置。

因此，同一个数学掩码改变广播形状后，会在 sealed K 与 raw K 之间切换。

更严重的是，修改一个当前 query 完全不可见的未来掩码位，也可以改变该 query 的输出。

### 最小复现

```python
q, k, v = torch.zeros(3, 1, 1, 35, 32)

q[..., 16] = 1
k[:, :, 0, 16] = 1
k[:, :, 31, 16] = -100
v[:, :, 0, :] = 1

for visible in (True, False):
    m = torch.ones(35, dtype=torch.bool)
    m[-1] = visible

    a = sd(
        q, k, v,
        attn_mask=m,
        is_causal=True,
        scale=1,
    )

    b = sd(
        q, k, v,
        attn_mask=m.expand(
            1, 1, 35, 35
        ).clone(),
        is_causal=True,
        scale=1,
    )

    print(
        visible,
        a[0, 0, 32, 0].item(),
        b[0, 0, 32, 0].item(),
    )
```

### 实测

```text
True   0.025811249390244484  0.025811249390244484
False  0.025811249390244484  0.0806933343410492
```

当前 query 为位置 32，唯一变化的 key mask 为位置 34。

标准因果规则已经禁止位置 32 访问位置 34。

但显式展开的结果发生变化。

### 扩展结果

| T | `is_causal` | bool | `0/-inf` 浮点 |
|---:|---|---|---|
| 34 | False | PASS | PASS |
| 34 | True | PASS | PASS |
| 35 | True | FAIL | FAIL |
| 36 | True | FAIL | FAIL |
| 63 | True | FAIL | FAIL |

以下四种广播表示在失败场景中均与显式展开不一致：

```text
[T]
[1,T]
[1,1,T]
[1,1,1,T]
```

### 验收条件

1. 显式 causal 与广播 causal 分类必须基于相同的有效可见 key 集合。
2. 已经由 causal 规则屏蔽的未来 mask 位不得决定当前 query 的 K 表示。
3. 1D–4D 广播与显式展开的结果必须逐元素一致。
4. 保留 `Mk=1` 的跨样本独立性。
5. 保留此前广播分类的线性空间保证。

---

## R6-P1-08　CUDA MMA prefill 与 DP4A decode 仍采用不同 QK 量化公式

**严重度 P1 · B-Replay、C-Static**

### 位置

`allint4/inference/backend_ops.py`

- 第 1300–1307 行。
- 第 1542–1550 行。
- 第 1659–1667 行。

`hardware/kernels/cuda_flash_decode_u8_kv.cu`

- 第 86–109 行。
- 第 265–362 行。
- 第 511–527 行。
- 第 665–755 行。

`hardware/kernels/cuda_flash_prefill_u8_kv.cu`

- 第 149–154 行。
- 第 523–575 行。
- 第 582–612 行。
- 第 654–678 行。

### 根因

普通 DP4A 和 split-K 路径在本轮已经将 raw Q/K 拆分为 RoPE 与 bulk 两个独立子空间。

DP4A 源码最终执行：

```cpp
score = (sc_r + sc_b) * attn_scale;
```

但 MMA prefill 只修改了 FP32 minimum 的数据类型。

其 Q 仍在第 154 行提前乘 `attn_scale`：

```cpp
s_Q[r][d] = Q[...] * attn_scale;
```

随后，第 530–532 行仍对完整 D 计算单一 Q scale。K 在第 558–560 行也采用单一整行 scale。

当输入由 31 个 token 扩展到 32 个 token，Python dispatcher 可以从 DP4A 切换为 MMA。

两条路径对已经存在的完全相同前缀使用了不同量化算法。

### 最小输入

```python
q, k, v = torch.zeros(3, 1, 1, 32, 32)

q[..., 0] = 1
q[..., 16] = 1024

k[:, :, 0, 0] = 8

v[..., 1] = -8
v[..., 2] = 7
v[:, :, 0, 0] = 7

for n in (31, 32):
    y = sd(
        q[:, :, :n],
        k[:, :, :n],
        v[:, :, :n],
        rope_dims=16,
        scale=1,
        is_causal=True,
    )

    print(n, y[0, 0, 30, 0].item())
```

普通 CPU 实测：

```text
31  6.9521484375
32  6.9521484375
```

真实 Python launcher 选择捕获：

| Tq/Tk | 选择路径 | nb | raw_start | T_raw |
|---|---|---:|---:|---:|
| 31/31 | DP4A | 0 | 0 | 31 |
| 32/32 | MMA | 1 | 0 | 32 |
| 1/32 | DP4A | 1 | 0 | 32 |

观察固定位置 30。未来位置 31 不允许改变该位置的因果输出。

### 可复现标量公式

下面的重放代码实现了本例涉及的 E5M3 scale、RNE、两 slice 重建以及单一非零 V 通道的 PV 公式。

```python
import math

def scale_e5m3(amax):
    raw = min(
        122880.,
        max(2.0 ** -15, abs(amax) / 7.4375),
    )

    m, e = math.frexp(raw)

    return (
        1 + math.ceil((2*m - 1)*8) / 8
    ) * 2.0 ** (e - 1)

def q2(value, amax):
    scale = scale_e5m3(amax)
    r = value / scale

    def digit(x):
        return max(-7, min(7, round(x)))

    hi = digit(r)
    lo = digit((r - hi) * 16)

    return (hi + lo / 16) * scale

for scale in (1., 32 ** -0.5):
    score_dp = q2(1., 1.) * q2(8., 8.) * scale

    score_mma = (
        q2(scale, 1024 * scale)
        * q2(8., 8.)
    )

    for score in (score_dp, score_mma):
        result = (
            q2(1., 1.) * 7
            / (1 + 30 * math.exp(-score))
        )
        print(score, result)
```

### 重放结果

| scale | 路径 | QK score | 第一输出通道 |
|---|---|---:|---:|
| 1 | DP4A | 8.031280517578125 | 6.9459217146 |
| 1 | MMA | 0 | 0.2262474798 |
| \(32^{-1/2}\) | DP4A | 1.4197432289 | 0.8498039058 |
| \(32^{-1/2}\) | MMA | 0 | 0.2262474798 |

在 `scale=1` 的情形中，单一整行 Q 量化令原本有用的 RoPE 通道完全消失。

以上是目标源码的确定性算式重放和分派捕获。尚未在 NVIDIA GPU 上读取真实 PTX 执行结果。

### 验收条件

1. MMA prefill 与 DP4A 的 raw RoPE、bulk 分别执行相同量化规则。
2. 统一 scale 的施加位置。
3. 对 sealed bulk 和 protected RoPE 同时检查公式一致性。
4. 在 H20 上比较相同的第 30 个位置及完整前缀。
5. 至少覆盖 `T=31,32,33,63,64,65`、非零 Q/K/V、默认 scale 与非二次幂 scale。
6. 功能未统一前，不能通过全局关闭历史封块保护来掩盖差异。

---

## R6-P1-09　CUDA Flash FP32 minimum 升级缺少 ABI 隔离

**严重度 P1 · B-Replay、C-Static**

### 位置

`allint4/inference/backend_ops.py`

- 第 213–237 行。
- 第 525–550 行。
- 第 1475–1486 行。
- 第 1529–1559 行。

旧提交与新提交的对应文件：

```text
hardware/kernels/cuda_flash_decode_u8_kv.cu
hardware/kernels/cuda_flash_prefill_u8_kv.cu
```

### 根因

第五轮 CUDA kernel 将 minimum 指针解释为：

```cpp
const __half* kb_min
const __half* v_min
```

当前提交升级为：

```cpp
const float* kb_min
const float* v_min
```

但 Python loader 仍然使用相同动态库名称：

```text
liballint4_cuda_flash_u8.so
liballint4_cuda_flash_prefill_u8.so
```

参数仍通过 `ctypes.c_void_p` 传递。

现有 `_jit_cuda_so()` 仅按文件是否存在及修改时间判断是否需要重新构建。

当旧 `.so` 的 mtime 等于或晚于当前 CUDA 源码，或部署只携带二进制时，loader 可能直接载入旧 ABI。

旧库会将实际 FP32 minimum 数组按 FP16 解读。此时不会因为函数名或 `void*` 参数数量变化而自动报错。

### 最小加载决策复现

```python
import os
import ctypes
from unittest.mock import patch

from allint4.inference import backend_ops as bo

with (
    patch.object(os.path, "exists", return_value=True),
    patch.object(os.path, "getmtime", return_value=333),
    patch.object(ctypes, "CDLL", lambda p: p),
    patch.object(
        bo.subprocess,
        "run",
        side_effect=AssertionError,
    ),
):
    print(bo._jit_cuda_so(
        "cuda_flash_decode_u8_kv.cu",
        "liballint4_cuda_flash_u8.so",
        "/virtual",
    ))

    print(bo._jit_cuda_so(
        "cuda_flash_prefill_u8_kv.cu",
        "liballint4_cuda_flash_prefill_u8.so",
        "/virtual",
    ))
```

实际结果为两份已有 `.so` 路径被直接返回，没有调用重构建分支。

### 数据解释反例

```python
import struct

raw = struct.pack("<f", 1.0)

print(struct.unpack("<ee", raw))
```

实测：

```text
(0.0, 1.875)
```

一个 FP32 的 `1.0` 经过旧 FP16 指针解释后，首两个读取值变成 `0` 和 `1.875`。

该问题在当前干净 ARM64 仓库没有实际旧 NVIDIA `.so`，属于真实可达的升级部署兼容性缺陷。其加载决定和字节解释已经完成本机验证。

### 验收条件

1. 为 Flash decode 与 prefill 增加明确的 ABI 版本标识。
2. 采用 CUDA 源内容摘要、ABI 版本或导出版本检查，防止载入旧 FP16 minimum 内核。
3. 对相同 mtime、旧库 mtime 更新、源文件缺失及重建失败情况执行测试。
4. 在 H20 上将第五轮动态库置于受控测试环境，验证第六轮无法静默使用其旧指针语义。

---

## R6-P1-10　ColdCache 共享二维 padding mask 时重新发生归档污染

**严重度 P1 · A-HF**

### 位置

`allint4/ucmc/ucmc_clean_engine.py`

- 第 734–750 行。
- 第 817–828 行。
- 第 830–846 行。
- 第 848–875 行。
- 第 972–987 行。
- 第 1041–1055 行。

### 根因

当前实现已经正确处理显式 `[B,T]` 的二维掩码，并增加了四维 mask 到逻辑 key 有效性的恢复。

但对于实际 batch 为 2、传入 `[1,T]` 二维共享掩码的情况，预处理接受了该输入，注意力计算可以广播。

保存的 mask 仅有一个 Python 列表行。

```python
cache._step_mask_2d_py = m2d.tolist()
```

后续 `_lookup_step_valid()` 要求：

```python
len(self._step_mask_2d_py) == B
```

条件不成立时，函数可能返回 `None`。

被遮蔽 token 随后重新进入背景统计和 cold center。

### 真实 Transformers 最小复现

```python
import torch

from transformers import (
    Qwen3Config,
    Qwen3ForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
)

from allint4.ucmc import ucmc_clean_engine as ce

torch.set_grad_enabled(False)

def make_model(Config, Model):
    torch.manual_seed(795)

    return Model(Config(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
    )).eval()

def evaluate(model, pad_token):
    cache = ce.UCMCSurpriseColdCache(
        2, 32,
        torch.device("cpu"),
        W_ctx=32,
        M_cold=16,
    )

    outs = []

    for start, n in (
        (0, 48),
        (48, 1),
        (49, 1),
    ):
        ids = (
            torch.arange(start, start+n)[None]
            % 128
        ).repeat(2, 1)

        if start == 0:
            ids[0, 10] = pad_token

        mask = torch.ones(
            2, start+n,
            dtype=torch.bool,
        )
        mask[:, 10] = False

        if start == 0:
            mask = mask[:1]

        result = model(
            input_ids=ids,
            attention_mask=mask,
            cache=cache,
            use_cache=True,
        )

        outs.append(result.logits[0, -1])

    return torch.stack(outs)

for C, L in (
    (Qwen3Config, Qwen3ForCausalLM),
    (LlamaConfig, LlamaForCausalLM),
):
    model = make_model(C, L)

    a = evaluate(model, 0)
    b = evaluate(model, 7)

    print(
        L.__name__,
        (a-b).abs().amax(dim=-1).tolist(),
    )
```

### 实测

| 模型 | Prefill 末位 | Decode 1 | Decode 2 |
|---|---:|---:|---:|
| Qwen3 | 0 | 0.028377681970596313 | 0.026272594928741455 |
| Llama | 0 | 0.013346001505851746 | 0.013833180069923401 |

改成完整 `[2,T]` mask 后，两模型所有差异归零。

改成完整两样本四维掩码后，也全部归零。

如果后续步骤继续传 `[1,T]`，当前实现还可能在拼接已保留的两样本逻辑索引和单样本当前索引时抛出张量形状错误。

本项允许仓库明确声明不支持二维 mask 的 batch 广播。但当前入口已经接受并完成了 prefill，也已经修改冷缓存状态，因此需要在状态更新前处理该情况。

### 验收条件

1. 如支持共享二维 mask，必须在预处理阶段将其规范化到真实 batch。
2. 如不支持，必须在任何 cache 状态修改前明确拒绝。
3. 不允许有效性查找因 batch 长度不同静默降级为 `None`。
4. 两个真实模型的 prefill 和后续 decode 被屏蔽 token 变异差异必须为零，或产生明确安全拒绝。
5. 继续保持 45,184 字节的精确物理 storage 对照。

---

## R6-P1-11　真实 tagged GQA 在 dense K/V 上仍错误执行

**严重度 P1 · A-CPU、A-HF**

### 位置

- `allint4/inference/kv_cache.py:85–126`
- `allint4/inference/kv_cache.py:156–187`
- `allint4/inference/run.py:922–928`

Transformers 5.27.1 的相关调用位于：

```text
transformers/integrations/sdpa_attention.py:31–39
transformers/integrations/sdpa_attention.py:118–125
transformers/integrations/sdpa_attention.py:183–197
```

### 根因

本轮新增真实 `pack_gqa()` 的标签：

```python
out._allint4_packed_gqa_rep = int(
    num_key_value_groups
)
```

该修复可以正确区分原始普通多 query 与真正折叠的 GQA。

但是，统一 dispatcher 只有在满足以下附加条件时才解折叠：

```python
isinstance(key, AllINT4KVProxy)
```

因此 Transformers 真正调用 `pack_gqa()`，但使用普通 dense K/V 时，可信标签被忽略。

生产 runner 的全局 SDPA 替换同样会接管这种调用。

### 最小张量反例

```python
from transformers.integrations import (
    sdpa_attention as sa
)

from allint4.inference.kv_cache import (
    allint4_sdpa_dispatch as dispatch
)

q, k, v = torch.zeros(3, 1, 1, 33, 32)
q = q[:, :, :2]

q[..., 16] = 1
k[:, :, 0, 16] = 1
k[:, :, 31, 16] = -100
v[:, :, 0, :] = 1

unfolded = q.transpose(1, 2).contiguous()

folded = sa.pack_gqa(unfolded, 2)

print(
    getattr(folded, "_allint4_packed_gqa_rep", None)
)

ref = sd(
    unfolded, k, v,
    scale=1,
)

got = dispatch(
    folded, k, v,
    scale=1,
)

print(ref[0, :, 0, 0].tolist())
print(got[0, 0, :, 0].tolist())
```

实测：

```text
真实 pack_gqa 标记
2

正确 unfolded 结果
[0.025811249390244484, 0.025811249390244484]

当前 dense dispatcher
[0.0806933343410492, 0.025811249390244484]
```

该标签由 Transformers 的实际函数产生，没有人工伪造。

### 生产 packed 模型验证

本轮在此前转换验证通过的真实模型上，将缓存改为：

```python
from transformers import DynamicCache

model, manifest, _ = run.load_packed_model(
    packed_dir,
    torch.device("cpu"),
)

def one(n, masked):
    cache = DynamicCache(config=model.config)

    model(
        input_ids=torch.arange(n)[None],
        cache=cache,
        use_cache=True,
    )

    kwargs = {}

    if masked:
        kwargs["attention_mask"] = torch.ones(
            1, 1, 1, n+1,
            dtype=torch.bool,
        )

    return model(
        input_ids=torch.tensor([[91]]),
        cache=cache,
        use_cache=True,
        **kwargs,
    ).logits

for n in (31, 32, 33, 63, 64, 65):
    print(
        n,
        (one(n, False) - one(n, True))
        .abs().max().item(),
    )
```

### 真实 logits 最大绝对差

| 模型 | 31 | 32 | 33 | 63 | 64 | 65 |
|---|---:|---:|---:|---:|---:|---:|
| smoke Llama，D=128 | 0 | **0.017578125** | 0 | 0 | **0.01202392578125** | 0 |
| Qwen3，D=32 | 0 | **0.01171875** | 0 | 0 | **0.01171875** | 0 |
| Llama，D=32 | 0 | **0.0087890625** | 0 | 0 | **0.00787353515625** | 0 |

扩展结果为 18 对中 12 对通过、6 对失败。

在位置 32，实际截获两层的调用形态：

```text
无掩码
(q_length=1, tag=None, key=Tensor)

全开掩码
(q_length=2, tag=2, key=Tensor)
```

这与前述 dispatcher 条件完全对应。

本项与已经通过的 54/54 `AllINT4DynamicCache` 结果相互独立。

### 验收条件

1. 真正带有 `pack_gqa` 标签的 query 在 dense 和 proxy K/V 上均保持原始逻辑 query 长度。
2. 标准 Transformers `DynamicCache` 和 `AllINT4DynamicCache` 的两类模型均需测试。
3. 保留普通多 query 的历史 raw K 保护。
4. 所有 `31,32,33,63,64,65` 测试中的无掩码与全开掩码 logits 必须一致。
5. 保持非零 dropout 显式拒绝。
6. 对 tagged query 的一维及其他广播掩码形状提供一致处理或明确拒绝。

---

# 十、严格 JSON、归档、文档与隐私

## 10.1 严格 JSON

本轮重新执行全部 205 份 JSON 的双解析器检查。

Python 侧：

```python
import json

def reject_constant(value):
    raise ValueError(value)

def reject_duplicates(pairs):
    if len(pairs) != len(dict(pairs)):
        raise ValueError("duplicate key")
    return dict(pairs)

obj = json.loads(
    raw,
    parse_constant=reject_constant,
    object_pairs_hook=reject_duplicates,
)
```

JavaScriptCore 侧对每个文件执行：

```javascript
JSON.parse(readFile(filename))
```

| 项目 | 实测 |
|---|---:|
| 全部 JSON | 205 |
| Python 严格解析 | 205/205 |
| JavaScriptCore 解析 | 205/205 |
| 重复对象键 | 0 |
| 非标准 JSON 常量 | 0 |
| 原始归档严格解析 | 196/196 |

## 10.2 MANIFEST

目标：

```text
data/archive/MANIFEST.json
```

本轮重新计算完整 SHA-256：

```text
e5d9f20a1c27d2832f527d1fb2c03da716f2f21b88217b194569af926bf4e6b2
```

| 项目 | 实测 |
|---|---:|
| 原始文件总数 | 196 |
| 领域数 | 13 |
| 原始总字节 | 5,117,003 |
| 路径集合差异 | 0 |
| `size_bytes` 不一致 | 0 |
| `domain` 不一致 | 0 |
| `top_keys` 前八项不一致 | 0 |
| `sha256_16` 不一致 | 0 |

**196/196 PASS。**

清单公开字段依旧使用 SHA-256 前 16 个十六进制字符。本轮计算完整摘要后核对对应截断值。

## 10.3 Markdown 本地链接

| 项目 | 实测 |
|---|---:|
| Markdown 文件 | 78 |
| 本地文件和 HTML 引用 | 1,817 |
| 本地缺失路径 | 0 |
| 具有明确目标文件的锚点 | 6 |
| 锚点标题核对 | 6/6 |
| 外部 URL 引用 | 109 |

本轮未联网验证外部 URL 的可达性。

## 10.4 审稿归档隐私扫描

对 `docs/audit/` 内全部 6 份文件检查了：

- 本地工作站及用户绝对路径。
- 工具缓存和环境路径。
- 用户标识及电子邮件格式。
- API token、常见访问密钥和私钥标记。
- IP 地址及外部 URL。

| 文件 | 字节数 | 结果 |
|---|---:|---|
| `R1_649dfac_REJECT.md` | 50,385 | 未发现敏感命中 |
| `R2_795b497_REJECT.md` | 79,045 | 未发现敏感命中 |
| `R3_573556c_REJECT.md` | 78,649 | 仅原有示例文本 |
| `R4_607d7c1_REJECT.md` | 74,868 | 未发现敏感命中 |
| `R5_94c9fa0_REJECT.md` | 76,428 | 仅前轮引用的示例文本 |
| `README.md` | 2,689 | 未发现敏感命中 |

IP 模式仅命中 R3 第 2323 行和 R5 第 2439–2441 行的以下示例：

```text
0.0.0.0
127.0.0.1
12.3.1.4
```

**没有发现需要阻断发布的用户路径或凭据泄漏。**

该结论覆盖本轮实际审查和扫描的归档内容。

## 10.5 逐字归档一致性

本轮独立计算的完整摘要：

| 归档 | SHA-256 |
|---|---|
| R1 | `fb0412358d6c0e1bc33b576ce7a9f5527ccdce861b4815c82985bc46793d9a7c` |
| R2 | `646ab6c090ab20ff6a0598d637d942b6fd362fdd0d91b813fc510e8119a59b94` |
| R3 | `b19b3c3f22f89214e64facc72ef5d201e6a29f2d833ee18fb74b11f5991b0b2f` |
| R4 | `34bf3450d1068f7c2f9dcf255ef5df1cc32f03f7642b94335c23a2cc3c291424` |
| R5 | `396853244bd3198332aba255b7c9761225809e2d137d79e8feafeea55b34274c` |

### R1–R4

逐一与 `94c9fa0` 中对应 Git Blob 比较。

**4/4 原始字节完全一致。**

R5 文件中所记载的前四轮 SHA-256 也全部与本轮计算吻合。

### R5

本轮确认：

- 文件大小 76,428 字节。
- 2,838 行。
- 目标 Commit、对照 Commit 和历史 Git Tree 一致。
- 第五轮 12 项 P1 标题完整。
- 12 道下一轮验收门完整。
- 核心反例、主要数值、测试数、硬件边界和最终裁决与第五轮会话记录一致。
- 没有发现连续 28 条非空行的重复拼接块。

归档中的部分 Python 代码围栏是用于解释根因的单行条件或不完整表达式，不能单独 `compile()`，不构成原始复现脚本损坏。

当前没有可独立读取并进行逐字节哈希比较的原始聊天消息外部导出。本轮可以确认上述归档结构和可见内容的一致性，并签署当前文件摘要，无法额外证明其与原始消息序列化字节的完全等同关系。

---

# 十一、其他全仓层级复核

## 11.1 Theorem S9 原始数据重新拟合

从以下原始数据重新读取：

```text
data/archive/13_intelligence_density_and_zero_train/
theorem_s9_real_zoo_intelligence_density.json
```

采用：

\[
\gamma=-\operatorname{slope}(\log N,\log\rho)
\]

\[
R^2=\operatorname{corr}(\log N,\log\rho)^2
\]

实际重新拟合：

| 样本 | 精度 | 模型数 | \(\gamma\) | \(R^2\) |
|---|---|---:|---:|---:|
| 全部 | base | 16 | 0.785235766485 | 0.944925326947 |
| 全部 | i4 | 16 | 0.892859452576 | 0.983132078997 |
| H20 | base | 14 | 0.893188957349 | 0.930057310940 |
| H20 | i4 | 14 | 0.887425683612 | 0.962860268296 |

与第五轮数据一致。

## 11.2 Clang C++ 验证

采用：

```bash
clang++ -std=c++17 \
  -ffp-contract=off \
  -fsyntax-only SOURCE.cpp
```

| 文件 | 结果 |
|---|---|
| `allint4/hpc/allint4_hpc_ext.cpp` | PASS |
| `allint4/systems/bitplane_ann_core.cpp` | PASS |
| `hardware/kernels/cpu_simd_g128_gemm.cpp` | PASS |
| `hardware/kernels/spartan_hyrax_bn254.cpp` | PASS |
| `hardware/kernels/dom_accel_triton_ops.py` | SDK 缺失 |
| `hardware/kernels/dom_accel_triton_ops.py` | SDK 缺失 |

Domestic-Accel 文件阻塞位置：

```text
hardware/kernels/dom_accel_triton_ops.py:20
hardware/kernels/dom_accel_triton_ops.py:12
```

错误：

```text
fatal error: 'xpu/runtime.h' file not found
```

本轮没有将缺少 SDK 的两份文件计为编译通过，也没有据此将其判定为源代码缺陷。

## 11.3 Benchmark 与模拟器

本轮确认全部 45 份 `benchmarks/` Python 脚本均包含在 110 份源码编译检查中，且 benchmark 文件与第五轮完全一致。

两份 shell 文件通过：

```bash
bash -n reproduce.sh
bash -n demo/launch_demo.sh
```

`demo/index.html` 的内联 JavaScript 通过 `jsc` 函数构造语法检查。

实际再次运行 `demo/spacetime_intel_sim.py`，取得：

| 模拟架构 | 模型总能量 nJ | 相对 FP64 |
|---|---:|---:|
| Legacy Taylor | 1,374.104 | 1.08× |
| Legacy FP64 Newton | 1,486.364 | 1.00× |
| INT4 + HBM | 264.024 | 5.63× |
| Future 3D INT4 | 8.358 | 177.84× |

这些为给定模型假设下的模拟值。

本轮没有重跑全部依赖实际外部模型、NVIDIA 多卡、Domestic-Accel 集群和外部服务的 benchmark，也没有对 46 个 MP3、两份 PDF 和全部浏览器互动重新进行内容级人工查验。

这些未变化的文件均已完成 Git Blob 校验。

---

# 十二、非阻断观察

以下事项独立记录，不纳入上述 11 项 P1 总数。

## N6-01　AWQ 缩小均匀小权重后可能使整个 INT4 分组归零

位置：

- `allint4/ucmc/ucmc_clean_engine.py:239–242`
- `allint4/ucmc/ucmc_converter.py:841–844`
- `allint4/ucmc/ucmc_converter.py:977–1000`

最小实测：

```python
w = torch.nn.Linear(
    128, 1, bias=False,
    dtype=torch.float32,
)

w.weight.fill_(2.0 ** -20)

x = torch.full((1, 128), 2.0 ** 13)
s = torch.full((128,), 1e-4)

f = ce.UCMCFusedInt4Linear(
    w,
    awq_scale=s,
    use_hadamard=False,
)

print(w(x))
print(f(x))
print(f.qweight.unique())
```

结果：

```text
原始 Linear         1.0
无 AWQ              1.0
AWQ                 0.0
packed bytes        [136]
```

开启 Hadamard 后，当前 AWQ 全组仍为零。

独立调用 `convert_state_dict_to_ucmc()` 和 `dequantize_ucmc_state_dict()`，在 `proj.weight` 和 `model.layers.1.self_attn.q_proj.weight` 两种权重名称下也都得到了完全为零的反量化权重。

根因为 `scales_safe.clamp_min(1e-8)`。

该现象产生了 100% 的示例相对误差，但当前仓库没有给出这一极小 AWQ 权重域必须达到的定量精度契约。因此，本轮将其保留为明确的质量缺陷和进一步验收项，没有单独提升为 P1。

建议对零组和非零微小组使用不同的比例处理，并记录或拒绝整组意外归零。

## N6-02　`test_r5_gates.py` 尚未真正覆盖全部实现路径

位置：

```text
tests/test_r5_gates.py:1
tests/test_r5_gates.py:66–116
tests/test_r5_gates.py:161–193
```

现有测试的主要缺口包括：

- 模拟旧账本与真实历史账本的差异。
- 新 CPU 前向已经绕过 `fused_w4a16_linear`，patch 为 `None` 无法独立覆盖底层实现。
- 缺少 G5-08 实际数值分界测试。
- 未来 V 检查只核对 launcher 数量。
- 缺少 DP4A 与 MMA 的跨长度前缀比较。
- 缺少标准 Transformers `DynamicCache` 路径。

## N6-03　新指数排序回退扩大中间存储与同步成本

位置：

- `allint4/ucmc/ucmc_clean_engine.py:295–325`
- `hardware/kernels/fused_triton_w4a16_w8a16.py:181–212`

对于：

```text
M = 4096
N = 14336
K = 4096
group_size = 128
```

单个 `[M,N,K/group_size]` FP32 张量仍然达到：

\[
4096\times14336\times32\times4
=
7\ {\rm GiB}
\]

同形状的 int64 `argsort` 索引理论上达到 14 GiB。

新实现还在部分路径中保留多个 mantissa、exponent、排序和 gather 结果。

本轮没有在完整生产模型上施压至设备 OOM，也未取得真实 allocator 峰值，因此将其作为工程风险保留。

## N6-04　ColdCache 的公开存储口径仍限于 Tensor Storage

本轮 45,184 字节的精确统计已经真实通过。

该口径不包含 Python `list`、`dict`、整数对象、模型框架和 allocator 元数据。后续文档中应持续使用“去重 Tensor Storage 字节”的精确定义。

## N6-05　Domestic-Accel 非二次幂 D 的编译风险仍待 SDK 复核

`D=96` 的 52 组 CPU 重放均已通过。

但 vendor Triton 对特定 `tl.arange` 长度、编译后布局及设备约束的实际支持仍未取得设备证据。

本项保持 H-Pending。

---

# 十三、硬件与证据边界

## 13.1 本轮取得直接执行证据的项目

| 项目 | 等级 |
|---|---|
| Git 引用、工作区、484 个 Blob | A-CPU |
| 10 份增量逐 hunk 重放 | A-CPU |
| 110 份 Python 源码编译 | A-CPU |
| 177 项单元测试 | A-CPU、A-HF，部分 I/O 适配 |
| 内存适配原始 smoke 流程 | A-HF |
| 9 个实际打包模型 | A-HF |
| 54 对 AllINT4DynamicCache GQA logits | A-HF |
| 18 次非零 dropout 拒绝 | A-HF |
| 标准 DynamicCache 额外 18 对 logits | A-HF |
| 两模型 ColdCache 驻留与 mask 变异 | A-HF |
| 真实历史预算模块及 1,000 个 SWA 组合 | A-CPU |
| 19 个 RTL 文件综合 | 实际 Yosys 执行 |
| 25 项 SAT | A-SAT |
| 205 份 JSON 严格双解析 | A-CPU |
| 196 份 MANIFEST 核对 | A-CPU |
| 1,817 条本地引用 | A-CPU |
| S9 回归 | A-CPU |
| 四份 C++ 语法检查 | A-CPU |
| 演示模拟器 | A-CPU |
| Domestic-Accel 312 组随机重放 | B-Replay |
| CUDA launcher、指针及 FP32 minimum | B-Replay |
| CUDA 分叉数值及 ABI 分析 | B-Replay、C-Static |

## 13.2 NVIDIA H20 必须补齐的验证

1. FP16 Hadamard 极值在真实 Triton GEMV 和 GEMM 上的行为。
2. 当前 CUDA DP4A、MMA、split-K 的逐通道对照。
3. 长度 31、32、33、63、64、65 下的同前缀一致性。
4. `rd=0,2,4,6,...,32` 的设备端正确性。
5. 真实 FP32 minimum ABI 及旧 `.so` 拒绝。
6. Flash raw、sealed、tail 与 GQA 的真实多 batch、多 head 对照。
7. 新指数排序实现的 HBM 峰值、CUDA Graph 和生产吞吐。
8. TP、EP、MoE、DeltaNet、训练、通信及集群性能。
9. 归档中历史 H20 实验的实际重新测量。

## 13.3 Domestic-Accel 必须补齐的验证

1. vendor Triton 和 DomAccel SDK 的实际编译。
2. 312 组 CPU 重放的设备端逐组对照。
3. RNE、非二次幂 scale、非标准 D。
4. 国产加速卡专有 ABI 和各原生接口。
5. 真实 Domestic-Accel 集群的并发、峰值及吞吐实验。

## 13.4 PDK 和生产环境

- 标准单元映射。
- STA、CDC 及复位结构签核。
- SRAM macro 时序和实际端口冲突。
- 物理布局布线及工艺功耗。
- 动态库从当前源文件重新构建。
- 真实文件系统掉电、原子替换及跨进程故障恢复。

本轮没有获得以上硬件和生产环境，因此没有签发相应通过结论。

---

# 十四、第七轮不可豁免验收条件

建议将以下 11 项作为下一轮明确的回归验收门。

| 门 | 对应缺陷 | 最低验收标准 |
|---|---|---|
| G6-01 | R6-P1-01 | 零及负 KV 成本、非法 ceiling 均不得签发虚假安全容量，求解器和独立检查器一致 |
| G6-02 | R6-P1-02 | 同指数五分组排列反例的精确有限残余 5 在两条实现下均正确或明确安全拒绝 |
| G6-03 | R6-P1-03 | 加入有限 bias 后数学结果为 \(7\cdot2^{125}\) 的输入不得提前产生 Inf |
| G6-04 | R6-P1-04 | 同组零权重极值通道不得使有效单位点积从 1 变为 0 |
| G6-05 | R6-P1-05 | 多组指数归约保持逐样本独立，改变无关样本不得改变当前输出 |
| G6-06 | R6-P1-06 | FP16 全 8192 激活、零权重、Hadamard、`M=4/5` 必须安全处理 |
| G6-07 | R6-P1-07 | `T=35,36,63` 显式 causal 下，1D–4D 掩码广播与展开一致，未来 mask 不影响历史位置 |
| G6-08 | R6-P1-08 | MMA、DP4A 和 split-K 统一 QK 量化规则，31→32 边界及默认 scale 同前缀验证通过 |
| G6-09 | R6-P1-09 | FP32 minimum 使用版本化 ABI，旧 FP16 动态库无法被静默加载 |
| G6-10 | R6-P1-10 | 两样本共享二维 mask 在冷归档全过程保持隔离，或在更新前明确拒绝 |
| G6-11 | R6-P1-11 | 真实 tagged GQA 同时支持标准 DynamicCache 和 AllINT4DynamicCache，普通多 query 保护继续有效 |

下一轮还应至少保持：

- 177/177 现有测试。
- 本轮新增反例对应的正式回归测试。
- 原始 12 道第五轮定向反例。
- 54/54 实际 packed GQA logits。
- 18/18 dropout 拒绝。
- 标准 DynamicCache 的新增 18 对模型验证。
- 312/312 Domestic-Accel 随机完整源码重放。
- 19/19 RTL 综合。
- 25/25 SAT。
- 205/205 严格 JSON。
- 196/196 原始归档与 MANIFEST。
- 当前提交全部 Git Blob 完整性。
- 整个审稿过程的只读性和最终工作区清洁度。

---

# 十五、最终签发

| 最终核定项目 | 结果 |
|---|---|
| 不可变目标 Commit | `be495fb724083017e305861e187ded87e94cde3c` |
| 对照 Commit | `94c9fa0466644ef8378278472fcc8b7c5dc07cbd` |
| HEAD 与本地 origin/main | 严格一致 |
| 工作区 | 干净 |
| Git Blob | 484/484 |
| 变更文件 | 10/10 |
| Python 源码 | 110/110 |
| 单元测试 | 177/177 |
| RTL 综合 | 19/19 |
| SAT | 25/25 |
| 严格 JSON | 205/205 |
| MANIFEST | 196/196 |
| 历史审计归档 Blob | R1–R4 完全一致 |
| R5 审稿归档 | 结构、摘要及可见内容核对通过 |
| AllINT4DynamicCache packed GQA | 54/54 |
| 非零 dropout | 18/18 |
| Domestic-Accel 随机源码重放 | 312/312 |
| 标准 Transformers DynamicCache 扩展 | **12/18** |
| 本轮已确认 P0 | **0** |
| 本机直接实测 P1 | **8** |
| CUDA 分派、重放及源码 P1 | **3** |
| 必须修复 P1 总数 | **11** |
| NVIDIA/Domestic-Accel 实机签核 | H-Pending |
| PDK 签核 | H-Pending |
| 审稿产生的仓库修改 | **0** |

本提交确实修复了第五轮列出的全部具体定向反例，新增 9 项正式测试也全部通过。原有 RTL 形式化结果、Domestic-Accel 源码重放、真实 packed 模型的定制物理缓存路径、原始归档和 Git 对象完整性均保持稳定。

但本轮进一步确认了有限结果溢出、跨样本数值耦合、有效通道静默下溢、未来掩码影响历史输出、共享 padding 掩码污染真实模型解码，以及生产 runner 的标准缓存 GQA 等问题。

这些缺陷中有多项已由真实 CPU 和 Transformers 5.27.1 模型直接复现。它们足以确定本提交尚未达到零 P0、零 P1 的无保留发布条件。

---

# 最终裁决：REJECT

**Commit `be495fb724083017e305861e187ded87e94cde3c`**

**0 个已确认 P0，11 个必须修复 P1。**

第六轮独立全仓终局审稿结束。最终复核确认目标 Commit 未变化，484 个 Git Blob 全部一致，工作区保持干净。