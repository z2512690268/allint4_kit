# AllINT4 Kit 第五轮独立全仓终局审计报告

**Round 5 Independent Full-Repository Verification**

| 审计属性 | 本轮记录 |
|---|---|
| 目标仓库 | `allint4_kit` |
| 目标 Commit | `94c9fa0466644ef8378278472fcc8b7c5dc07cbd` |
| 对照 Commit | `607d7c1e612ba66f5f2eeb5c1f7d70a306eabb1c` |
| 目标 Git Tree | `2f14e794686ae467d104e39a7ea856d85eb8fd81` |
| 审计日期 | 2026-12-23 |
| 审计模式 | 单一独立审稿人、只读沙盒、离线验证、连续上下文 |
| 已确认 P0 | **0** |
| 必须修复 P1 | **12** |
| 全量单元测试 | **168/168 PASS** |
| RTL 综合 | **19/19 文件，42 个模块** |
| Yosys SAT | **25/25 PASS** |
| Git Blob 完整性 | **482/482 PASS** |
| 原始归档完整性 | **196/196 PASS** |
| 最终裁决 | **REJECT** |

---

# 一、终局裁决

# **REJECT**

本轮对提交 `94c9fa0466644ef8378278472fcc8b7c5dc07cbd` 完成了第四轮全部 11 项 P1 的逐项复核、跨版本账本验证、真实 Transformers 模型验证、实际打包模型验证、RTL 综合与 SAT 复证，以及新增的数值、缓存、掩码和硬件分派对抗测试。

第四轮修复取得了实质性进展。此前导致拒绝的多个具体反例已经消失，包括原始 SWA 漏计、直接构造 AWQ 非有限权重、三维掩码歧义、Flash raw 与 tail 拼接遗漏、非标准 head dimension 的 manifest 位宽、Domestic-Accel 原始 QK 缩放反例、二维 padding mask 淘汰后泄漏，以及生产 runner 的原始 GQA 与 dropout 问题。

但是，扩展到同一公开接口支持的其他合法输入后，本轮确认了 **12 项独立的必须修复缺陷**。

其中：

- **9 项**具有本机 CPU 或真实 Transformers 模型上的直接可执行反例。
- **3 项**具有实际 Python 硬件分派参数、确定性 CUDA 源码索引或数值公式证据，尚待 NVIDIA GPU 实机复核。
- **0 项**达到本轮已确认 P0 的证据门槛。

即使暂时将全部 3 项 CUDA 问题移出裁决，剩余 9 项本机直接实测缺陷也已足以独立否决本提交。

本轮没有修改仓库文件，没有创建审稿分支，没有提交任何补丁。

## 1.1 必须修复问题总表

| 编号 | 关联第四轮问题 | 必须修复缺陷 | 证据 |
|---|---|---|---|
| R5-P1-01 | R4-P1-01 | 旧 Hybrid-GDN 账本的池容量检查漏计 4.5 GiB recurrent state，错误返回 SAFE | A-CPU |
| R5-P1-02 | R4-P1-01 | GiB-only 旧账本将三位小数峰值当成精确字节，真实超限仍返回 SAFE | A-CPU |
| R5-P1-03 | R4-P1-03、04 | W4A16 多分组在求和前分别恢复指数，数学结果为零时产生 NaN | A-CPU |
| R5-P1-04 | R4-P1-03、05 | AWQ 激活乘逆缩放先于安全归一化，有限输入和有限结果产生 NaN | A-CPU |
| R5-P1-05 | R4-P1-03 | Hadamard 激活的精度分支由整个 batch 决定，其他样本可使本样本输出从零变为非零 | A-CPU |
| R5-P1-06 | R4-P1-06 | 合法广播掩码仍造成跨 batch、跨 head 干扰，等价掩码形状产生不同输出 | A-CPU |
| R5-P1-07 | R4-P1-07 | CUDA DP4A 接受 `rd % 4 != 0` 的合法 CPU KV 格式，封块点积静默遗漏维度 | B-Replay、C-Static |
| R5-P1-08 | R4-P1-07 | CUDA DP4A 非因果多 query 使用末尾 key 决定所有 query 的封块边界 | B-Replay、C-Static |
| R5-P1-09 | R4-P1-07、09 | 未来 V 可通过全局 Flash 有限性分派改变早期因果输出的数值公式 | B-Replay、C-Static |
| R5-P1-10 | R4-P1-10 | ColdCache 持久保留二次方掩码，`total_cache_bytes()` 严重漏计 | A-HF |
| R5-P1-11 | R4-P1-10 | 四维 padding mask 下，被遮蔽 token 经冷归档参与统计并污染后续真实模型 logits | A-HF |
| R5-P1-12 | R4-P1-11 | 普通多 query 被误识为折叠 GQA，绕过历史封块 raw K 保护并静默改变输出 | A-CPU |

各项按独立触发条件、错误机制及修复责任划分。同一收缩错误在两个 CPU 回退实现中出现时只计一项。

---

# 二、五轮审计演进

前三轮及第四轮的历史结果依据目标仓库中的审计归档核对。第五轮结果来自本轮独立执行。

| 轮次 | Commit | P0 | 必须修复 P1 | 单元测试 | 裁决 |
|---|---|---:|---:|---:|---|
| R1 | `649dfac` | 1 | 15 | 历史归档口径 | REJECT |
| R2 | `795b497` | 1 | 11 | 159 | REJECT |
| R3 | `573556c` | 0 | 13 | 159 | REJECT |
| R4 | `607d7c1` | 0 | 11 | 159 | REJECT |
| **R5** | **`94c9fa0`** | **0** | **12** | **168** | **REJECT** |

本轮增加了 9 个正式回归测试，原有 159 项测试文件保持不变。

必须强调，审计发现数并不直接度量代码质量的变化。第四轮多个明确错误已经修复，本轮问题数仍然达到 12，主要原因是验证范围扩大到了更早的真实账本、分组之间的数值抵消、广播维度等价性、完整四维掩码生命周期及底层 kernel 的实际索引规则。

---

# 三、环境、只读约束与证据等级

## 3.1 实际执行环境

| 项目 | 本轮环境 |
|---|---|
| 操作系统 | macOS 27.0.1 |
| CPU 架构 | Apple ARM64 |
| 系统 Python | 3.9.6 |
| 科学计算 Python | 3.12.16 |
| PyTorch | 2.9.1 |
| NumPy | 2.5.5 |
| Transformers | **5.27.1** |
| RTL 工具 | YoWASP Yosys 0.72，`fef57373c` |
| C++ 编译器 | Apple Clang 21.0.0 |
| JavaScript | JavaScriptCore `jsc` |
| CUDA | `torch.cuda.is_available() == False` |
| NVIDIA H20 | 不可用 |
| 某国产 AI 芯片 | 不可用 |
| Domestic-Accel DomAccel SDK | 缺少 `xpu/runtime.h` |
| PDK、STA、物理设计环境 | 不可用 |

## 3.2 证据等级

| 等级 | 定义 |
|---|---|
| **A-CPU** | 在本机 CPU 上实际执行目标提交代码，并取得可复现的数值、异常、内存或接口结果 |
| **A-HF** | 在真实 Transformers 5.27.1 模型类、真实 PyTorch 张量及实际模型前向中取得结果 |
| **A-SAT** | Yosys SAT 实际求解，结论限于报告列明的性质、输入约束、展开深度与状态假设 |
| **B-Replay** | 从目标提交提取计算源码，使用 CPU 重放算式，或截获真实 Python launcher 的实际参数及缓冲区 |
| **C-Static** | 根据可达代码路径、数组索引、分支条件或代数公式直接证明的性质 |
| **H-Pending** | 需要 NVIDIA、Domestic-Accel、特定驱动、集群或 PDK 环境才能完成的验证 |

## 3.3 只读执行边界

全程使用了以下环境约束。

```bash
export PYTHONDONTWRITEBYTECODE=1
export GIT_OPTIONAL_LOCKS=0
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export ALLINT4_DISABLE_CPP_EXT=1
```

本轮使用内存执行以下工作。

- Python 源文件编译检查。
- 基于 `git show` 的历史模块加载。
- Yosys 形式化验证 harness。
- 只读沙盒中原本需要临时目录的单元测试。
- 真实小模型及 safetensors 的内存序列化和加载。
- CLI smoke 测试的文件系统和子进程适配。
- Domestic-Accel Triton 源码 AST 提取及 CPU 算式重放。

模型计算、实际物理打包、张量、量化、注意力、缓存以及目标代码的主要断言均实际执行。

文件系统适配没有验证真实磁盘断电、真实 `fsync` 持久性、跨进程崩溃恢复及生产文件系统语义。相关证据边界在后文保留。

---

# 四、基线与仓库完整性

## 4.1 Git 基线

本轮开始和结束时均实际检查了 Git 状态。

```bash
git rev-parse HEAD
git rev-parse origin/main
git rev-parse 'HEAD^{tree}'
git status --porcelain -uall
git diff --check 607d7c1..HEAD
git fsck --full --no-dangling
```

实测结果：

```text
HEAD
94c9fa0466644ef8378278472fcc8b7c5dc07cbd

origin/main
94c9fa0466644ef8378278472fcc8b7c5dc07cbd

HEAD^{tree}
2f14e794686ae467d104e39a7ea856d85eb8fd81

git status --porcelain -uall
<empty>

git diff --check
<empty>

git fsck --full --no-dangling
<empty>
```

`607d7c1..94c9fa0` 之间共有一个提交。

这里验证的是本地已有的 `origin/main` Git 引用。由于审计为离线只读模式，本轮没有执行 `git fetch`，没有向远端服务器重新查询引用。

工作区存在三个原已存在的 ignored 动态库。

```text
allint4/hpc/liballint4_hpc_ext.dylib
allint4/systems/libbitplane_ann.dylib
hardware/kernels/libcpu_simd_g128_gemm_abi2_i32perm.dylib
```

这些文件没有进入 Git Blob 统计。本轮没有重新构建或替换它们。使用既存动态库获得的运行结果不能单独证明其二进制与当前源文件来自同一次构建。

## 4.2 全部 482 个跟踪文件

| 文件类型 | 数量 |
|---|---:|
| JSON | 205 |
| Python | 109 |
| Markdown | 77 |
| MP3 | 46 |
| Verilog | 19 |
| CUDA | 11 |
| C++ | 6 |
| Shell | 2 |
| PDF | 2 |
| TXT | 2 |
| HTML | 1 |
| 无扩展名 | 2 |
| **合计** | **482** |

对每一个 Git tree 记录，直接读取工作区文件的原始字节，独立重建 Git Blob 对象表示，并与不可变提交中的对象 ID 比较。

核心检查如下。

```python
from pathlib import Path
import hashlib
import subprocess

target = "94c9fa0466644ef8378278472fcc8b7c5dc07cbd"

tree = subprocess.check_output(
    ["git", "ls-tree", "-rz", target]
).decode().rstrip("\0").split("\0")

assert len(tree) == 482

for row in tree:
    meta, name = row.split("\t", 1)
    data = Path(name).read_bytes()

    blob = (
        b"blob "
        + str(len(data)).encode()
        + b"\0"
        + data
    )

    assert hashlib.sha1(blob).hexdigest() == meta.split()[2]
```

**结果为 482/482 一致，差异为 0。**

109 份 Python 文件另行使用内存 `compile()` 检查，均通过。

## 4.3 全部 11 份增量文件

| 文件 | 新增行 | 删除行 |
|---|---:|---:|
| `allint4/inference/backend_ops.py` | 88 | 66 |
| `allint4/inference/convert.py` | 27 | 7 |
| `allint4/inference/kv_cache.py` | 87 | 39 |
| `allint4/inference/run.py` | 4 | 4 |
| `allint4/ucmc/auto_kv_budget.py` | 58 | 15 |
| `allint4/ucmc/ucmc_clean_engine.py` | 273 | 20 |
| `docs/audit/R4_607d7c1_REJECT.md` | 2,626 | 0 |
| `docs/audit/README.md` | 2 | 1 |
| `hardware/kernels/fused_triton_w4a16_w8a16.py` | 78 | 14 |
| `hardware/kernels/dom_accel_triton_ops.py` | 63 | 55 |
| `tests/test_r4_gates.py` | 223 | 0 |
| **合计** | **3,529** | **221** |

本轮额外逐文件解析 unified diff，在内存中从旧 Blob 重放每个 hunk，验证上下文、删除内容、新增行数及最终字节结果。

**11/11 文件重放结果与目标提交一致。**

以下目录或文件集合与第四轮目标完全相同。

- 全部 RTL 文件。
- 原有测试文件。
- `benchmarks/`。
- `data/`。
- `demo/`。

---

# 五、全量测试与真实模型结果

## 5.1 全量单元测试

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
| **合计** | **168** | **168 PASS** |

其中原有测试合计 159 项，新增测试 9 项。

真实 Transformers 依赖成功加载。`test_r4_gates.py` 中的 Qwen3 和 Llama 测试实际进入了模型计算分支。

本轮还覆盖了以下历史重点。

- Epoch-RCU 升级与驱逐交错及并发压力。
- BitPlane-FS 流式导入故障注入。
- 版本化 sidecar 缺失处理。
- FP32、BF16 OrthFisher 状态恢复。
- HPC DD106、Super-FP64/FP128 及形状校验。
- ANN Python 与现有 ARM64 NEON/SDOT 接口。
- UCMC 位平面模拟器、E8M0、H128 及混合器。
- Auto-Bootstrap、MCKP、Codec 和相关预算测试。

GPU 条件分支及依赖真实持久文件系统的语义没有获得等价的实机验证。

### 对 168/168 的解释

168/168 的结果可信，但覆盖范围尚不足以支持全仓零缺陷裁决。

`tests/test_r4_gates.py:1` 声称锁定全部 11 道第四轮验收门，实际新增了 9 个测试方法。

| 第四轮编号 | 新测试覆盖程度 |
|---|---|
| 01 | 人工删字段的账本，未覆盖全部历史生成格式 |
| 02 | 原始 SWA 规格已覆盖 |
| 03、04 | 合并为一个 CPU 测试，未执行真实 Triton |
| 05 | 直接构造 AWQ 原例已覆盖 |
| 06 | 三维掩码原例已覆盖，广播退化维度未覆盖 |
| 07 | 检查 launcher 覆盖范围，未验证 CUDA kernel 对这些位置的实际使用 |
| 08 | 验证 helper 与 storage，未经过真实完整模型 converter 和 runner |
| 09 | **没有独立 Domestic-Accel 重放测试** |
| 10 | 真实模型二维 padding 掩码，未覆盖四维掩码及完整驻留存储 |
| 11 | 手工替换 SDPA 后检查有限性，未通过生产 `run.load_packed_model()` 验证完整等价性 |

本轮对上述缺口进行了额外独立验证。

## 5.2 `tests/smoke_cpu.py`

在只读限制下，本轮使用内存文件系统和内存 safetensors 对原 smoke 流程进行适配。

实际执行了两层 Llama 模型以及以下入口。

```text
allint4/inference/convert.py
allint4/inference/run.py
allint4/inference/verify.py
```

保留了原 smoke 中隐藏源模型、检查物理包、沙盒执行及 verify 结果的主要断言。

| 检查 | 实测结果 |
|---|---|
| 实际随机两层 Llama | PASS |
| 真实 INT4 转换 | PASS |
| 独立物理权重序列化及加载 | PASS |
| 隐藏源模型后加载 | PASS |
| Sandbox | `banned=0/0` |
| Verify Gate 1 | `banned_gemm=0, banned_sdpa=0` |
| Verify Gate 2 | `rev17/rev32` 差异为 0 |
| Verify Gate 3 | `pos31/pos35` 差异为 0 |
| Verify Gate 5 | 成功生成 16 tokens |
| 原 smoke 主要断言 | PASS |

**证据评级为 A-HF，带只读 I/O 适配。**

本轮没有将该结果表述为未经适配的真实临时目录、真实 CLI 子进程和真实磁盘安装流程全部通过。

## 5.3 真实 packed 模型的 KV 位宽

在 smoke 的真实 Llama 之外，另行生成 Qwen3 与 Llama 各四个模型实例。

主要配置如下。

```python
vocab_size = 128
hidden_size = 128
intermediate_size = 256
num_hidden_layers = 2
num_attention_heads = 4
num_key_value_heads = 2
head_dim = 32, 64, 128, 256
```

每个模型实际执行转换、加载及生成完整 32-token KV block。清除 transient raw 后，对 layer 中所有张量底层 storage 去重，核对生成的 manifest。

`rd=16` 实测结果：

| `head_dim` | 每 KV head 每完整封块实测字节 | manifest 字节 | 实测 bits/scalar | manifest `b_KV_effective` |
|---:|---:|---:|---:|---:|
| 32 | 1,552 | 1,552 | 6.062500 | 6.062500 |
| 64 | 2,736 | 2,736 | 5.343750 | 5.343750 |
| 128 | 5,104 | 5,104 | 4.984375 | 4.984375 |
| 256 | 9,840 | 9,840 | 4.8046875 | 4.8046875 |

完整封块物理公式与以下代码一致。

- `allint4/inference/kv_cache.py:60–82`
- `allint4/inference/convert.py:296–307`
- `allint4/inference/convert.py:544–548`

当 \(0<r\le D\) 时：

\[
B_{\rm block}
=
21(D-r)+(32r+32)+(16D+160)
\]

\[
b_{\rm KV}
=
\frac{8B_{\rm block}}{2\times32\times D}
\]

当 \(r=0\) 时，额外去除 RoPE scale 的 32 字节。

本轮同时通过了 `rd=64` 的 helper/storage 对照。

**R4-P1-08 的原始物理位宽问题通过。**

该位宽的适用范围为完整封块，未包含未封尾块、最近 raw K/V、Python 容器、分配器碎片或 ColdCache 附加状态。

## 5.4 真实生产加载入口的 GQA 与 dropout

使用上述 8 个模型及 smoke 产生的 1 个模型，共 9 个实际 packed 模型。

调用生产入口：

```python
model, manifest, _ = run.load_packed_model(
    packed_dir,
    torch.device("cpu"),
)

cache = run.make_allint4_cache(model)
```

针对每个模型，分别执行：

```text
prefill = 31, 32, 33, 63, 64, 65
```

随后对同一 decode token 比较无掩码和四维全开掩码的输出。

| 验证项目 | 结果 |
|---|---:|
| 实际 packed 模型 | 9 |
| prefill 长度 | 6 |
| 对照 logits | **54/54** |
| 最大绝对差 | **0** |
| dense 非零 dropout 拒绝 | 9/9 |
| proxy 非零 dropout 拒绝 | 9/9 |
| 非零 dropout 合计 | **18/18** |

第四轮生产 runner 绕过 GQA 与 dropout 修复的原始反例已经闭环。

本轮新发现的 R5-P1-12 涉及其他合法多 query 输入被该 GQA 修复误识别的情况。

---

# 六、RTL 综合与 SAT 形式化复核

## 6.1 全部 RTL 综合

实跑综合指令的核心部分如下。

```yosys
read_verilog hardware/rtl_*/*.v
hierarchy -check
synth -noabc
check -assert
stat
```

| RTL 目录 | 文件数 | 结果 |
|---|---:|---|
| `hardware/rtl_bitplane_dma/` | 9 | PASS |
| `hardware/rtl_int4_datapath/` | 4 | PASS |
| `hardware/rtl_ucmc_npu/` | 6 | PASS |
| **总计** | **19** | **PASS** |

共识别 42 个 Verilog module。

本轮综合耗时约 100.08 秒，Yosys 输出 19 类 unique warnings、45 条 warnings，`check -assert` 未报告使综合失败的问题。

综合日志标识：

```text
97434d47a2
```

`synth -noabc` 证明了本轮逻辑综合和结构检查通过。其证据不覆盖标准单元映射后的频率、布线拥塞、时序收敛、功耗或工艺面积。

## 6.2 `cluster4_i4c_pipe4_arb4_sh7` 的 10 项 SAT

目标文件：

```text
hardware/rtl_int4_datapath/cluster4_i4c_pipe4_arb4_sh7.v
```

本轮通过内存形式化 harness 暴露内部 FIFO 状态、请求、grant、指针及 payload 性质，另对原始顶层做多拍端到端求解。

| 编号 | 性质 | 展开或约束 | 结果 |
|---|---|---|---|
| C01 | 原子握手及 grant 合法性 | 任意组合输入 | PASS |
| C02 | `stall_out == 1` 时 `push_ok == 0` | 任意组合输入 | PASS |
| C03 | FIFO 合法计数状态与下一拍守恒 | 2 拍 | PASS |
| C04 | 连续背压不能超过四拍 | 自合法状态展开 5 拍 | PASS |
| C05 | 四 FIFO 全满、四路持续持有请求时必解除背压并同时接受 | 5 拍 | PASS |
| C06 | 复位后 ring 与 skid 状态 | 复位约束 | PASS |
| C07 | 禁止覆盖未读 payload，正确读取 FIFO 头 | 合法 ring 任意状态 | PASS |
| C08 | 读写指针、计数、ring 及全部 payload 槽位转移 | 2 拍 | PASS |
| C09 | 双事务累计输出 | 11 拍，预期 136 | PASS |
| C10 | 满载、多事务、持续背压及排空 | 37 拍，每路 552，`skid_valid=0` | PASS |

代表性 SAT 条件：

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

`legal`、`fifo_full`、`push_ok` 等内部性质由本轮验证 harness 暴露。

日志标识：

```text
06a5686d24
```

## 6.3 E8M0、Q32 与 H128 的 15 项 SAT

| 编号 | 目标性质 | 结果 |
|---|---|---|
| E01 | `net_sh` 全域、mantissa、符号、unsigned `v`、clip 与 520-bit 参考 miter 等价 | PASS |
| E02 | 次正规原始反例，`w_out=744`，seed 自由 | PASS |
| E03 | 对照更新，`w_out=-24` | PASS |
| E04–E07 | seed=0 的正负边界、unsigned `v`、指数下界与半量舍入 | 4/4 PASS |
| E08–E11 | seed=65535 的对应边界及另一舍入分支 | 4/4 PASS |
| Q01 | 过载路径触发 sticky `ood_flag` | PASS |
| Q02 | 任意已置位 `ood_flag` 的保持性 | PASS |
| Q03 | 复位清除 `ood_flag` | PASS |
| H01 | 128 项全 32767 的 H128 极值输出 | PASS |

H128 另行强化复证：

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
128\times32767=4,194,176
\]

实测 SAT PASS。

日志标识：

```text
47b608c0a0
30822697a4
```

## 6.4 形式化总账

| 类别 | 通过数 |
|---|---:|
| Cluster/FIFO | 10 |
| E8M0 | 11 |
| Q32 sticky flag | 3 |
| H128 | 1 |
| **合计** | **25/25** |

补强的 H128 复证没有重复计入总数。

本轮没有发现新的 RTL P0。

本轮未重新执行第三轮的 161,440-bit 全部 UCMC 门级逐比特比较。RTL Blob 与上一提交一致、重新综合和上述 25 项 SAT 均通过，第三轮门级结果保留其历史证据身份。

---

# 七、第四轮 11 项 P1 逐项闭环矩阵

| 第四轮编号 | 原始复现 | 本轮扩展 | 终局状态 |
|---|---|---|---|
| R4-P1-01 | 原始 GQA、MLA 旧账本超限均正确拒绝 | 更早 GDN 账本及 GiB-only 账本产生 SAFE | **部分闭环，R5-01、02** |
| R4-P1-02 | 原始 4 GiB SWA 漏计已修复 | 1,000 组规格与三个入口对照通过 | **通过** |
| R4-P1-03 | `2^122 × 1/128` 双 CPU 路径有限 | 多分组抵消 NaN，BF16 跨样本分支不一致 | **部分闭环，R5-03、05** |
| R4-P1-04 | BF16、FP16 极值 `M=4/5` guard 分派符合原修复目的 | CPU fallback 仍有跨组非有限结果 | **原 guard 通过，H-Pending，关联 R5-03、04** |
| R4-P1-05 | 直接 AWQ `[0,A,A,A]` 原例明确拒绝 | 合法 AWQ 权重搭配极值激活产生 NaN | **部分闭环，R5-04** |
| R4-P1-06 | 原始三维 bool/float 掩码反例通过 | `K=1`、`Q=1` 广播等价性失败 | **部分闭环，R5-06** |
| R4-P1-07 | 全部原始 raw 与 tail 覆盖检查通过 | DP4A 维度遗漏、非因果封块分界、未来值改变分派 | **部分闭环，R5-07、08、09** |
| R4-P1-08 | 非 128 head dimension 的真实 packed manifest 恢复正确 | 9 个实际模型、完整封块 storage 对照通过 | **通过** |
| R4-P1-09 | Domestic-Accel 原始非零 QK 反例归零 | 312 组随机源码重放全部一致 | **B-Replay 通过，H-Pending** |
| R4-P1-10 | 原始二维 padding token 变异反例归零 | 真实四维掩码污染 logits，持久状态物理漏计 | **部分闭环，R5-10、11** |
| R4-P1-11 | 生产 runner GQA 与 dropout 原例通过 | 普通多 query 被错误折叠，绕过 raw 保护 | **部分闭环，R5-12** |

## 7.1 Auto-KV 原始及新增正向验证

以下真实历史模块通过 `git show` 加载。

```text
649dfac
795b497
573556c
607d7c1
94c9fa0
d39ddf9
```

第四轮原 GQA 示例：

```text
HBM                    192 GiB
max_running_reqs       5
context length         131072
weight_bytes           3914072064
projected_static       174.245 GiB
projected_peak         182.750 GiB
```

原始旧账本与新账本当前均返回 `OOM_RISK`。

原 MLA `47,673,280 tokens` 示例亦已正确拒绝。

原始 SWA 配置：

```python
spec = kv.ModelKVSpec(
    "mix", "gqa", 32, 16, 4096, 8, 128,
    sliding_window=4096,
    swa_bytes_per_token_per_rank=32768.0,
)
```

32 个并行请求的 SWA 应为：

\[
32\times4096\times32768
=
4,294,967,296\ {\rm B}
=
4\ {\rm GiB}
\]

在 1,460,224 个 page-aligned slots 下，三个入口当前结果一致。

| 入口 | 静态占用 GiB | 峰值 GiB | 裁决 |
|---|---:|---:|---|
| `check_requested_kv_tokens` | 72.236 | 80.768 | OOM_RISK |
| `check_concurrent_kv_workload` | 72.236 | 80.768 | OOM_RISK |
| `request_lengths=[45632]*32` | 72.236 | 80.768 | OOM_RISK |

进一步固定 seed 94，独立抽取了 1,000 组 SWA 组合，包括：

- 窗口长度 0、4096、8192、32768。
- 请求上下文 1024、4096、8192、131072。
- 并发 1、4、32、128。
- 显式请求字节与窗口推导字节同时存在。
- 非整数字节率。
- 不同 page-aligned 请求长度。

检查 SWA 字节独立复算、三入口静态与峰值字节完全一致，以及：

\[
\operatorname{SAFE}
\iff
B_{\rm peak}\le0.96H
\land
B_{\rm static}\le0.90H
\]

**新增 1,000/1,000 通过。**

## 7.2 W4A16 原始反例与 Triton guard

以下原始问题已经得到正向结果。

- FP32/BF16，128 个 `2^122` 激活和 `1/128` 权重，双 CPU 路径均返回有限值。
- 原始 AWQ 极值权重直接构造被明确拒绝。
- BF16 `2^125` 极值权重与 FP16 `8192` 极值权重，`M=4/5` 零激活 CPU 输出均为零。

另行截获真实 guard 决策。

| 权重类型 | M | 极值输入对应的分派 |
|---|---:|---|
| BF16，`2^125` | 4 | 安全回退 |
| BF16，`2^125` | 5 | 安全回退 |
| FP16，8192 | 4 | 保留 FP32 GEMV 路径 |
| FP16，8192 | 5 | 安全回退 |
| 普通数值范围 | 4 | 可选 GEMV |
| 普通数值范围 | 5 | 可选 GEMM |

该结果验证了现有 Python guard 的分支行为。真机 `tl.dot` 及其编译器生成代码仍需 H-Pending 验证。

## 7.3 CUDA Flash raw 与 tail

额外使用 Python launcher 拦截器，通过传入实际 CPU storage 的只读指针，核对：

```text
nb
raw_start
T_raw
total_tk
rd
K_RAW
V_RAW
past_offset
is_causal
```

对以下长度：

```text
31, 32, 33, 63, 64, 65
```

分别测试 dense、proxy 及 `Tq=1`、`Tq=Tk`。

共完成 24 组基本组合，以及 7 组额外增量更新组合，包括：

```text
31 → 33
32 → 33
32 → 65
63 → 65
65 → 97
30 → 96
32 → 64
```

实际捕获的 raw K/V 缓冲区和预期原始张量对应片段一致。

混合全开和因果行掩码未进入不能表达该掩码的全局 causal 快速路径。

**原始 R4-P1-07 的 tail 漏传问题在 Python launcher 层通过。**

后文 R5-P1-07 至 09 表明，launcher 传递正确的缓冲区依然不能保证 CUDA 源码按正确的维度、query 位置与算术规则使用这些缓冲区。

## 7.4 Domestic-Accel 完整 QK/PV 源码重放

目标文件：

```text
hardware/kernels/dom_accel_triton_ops.py
```

本轮从目标提交实际提取以下函数的计算逻辑，并进行 CPU 重放。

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

重放适配处理了指针索引、masked load/store、bitcast、整数运算、RNE、逐 program 执行及 online-softmax 合并。

### 原始两 token 非零 QK 反例

```python
q = torch.zeros(1, 1, 1, 32)
k = torch.zeros(1, 1, 2, 32)
v = torch.zeros_like(k)

q[..., 0] = 7.25
k[:, :, 0, 0] = 1

v[..., 1] = -8
v[..., 2] = 7
v[:, :, 0, 0] = 7
```

默认 scale 为 \(32^{-1/2}\)。

| 路径 | 第一输出通道 |
|---|---:|
| Portable | 5.5029296875 |
| R5 Domestic-Accel 源码重放 | 5.5029296875 |
| 最大绝对差 | **0** |

### 随机非零 Q/K/V

固定 `torch.manual_seed(795)`。

| D | rd | Hq | Hk | dtype |
|---:|---:|---:|---:|---|
| 32 | 16 | 1 | 1 | FP32 |
| 64 | 0 | 1 | 1 | FP32 |
| 64 | 64 | 2 | 1 | FP32 |
| 128 | 16 | 4 | 2 | FP32 |
| 128 | 64 | 2 | 1 | BF16 |
| 96 | 16 | 1 | 1 | FP32 |

长度：

```text
2, 4, 16, 31, 32, 33, 34, 48, 63, 64, 65, 95, 129
```

scale：

```text
D**-0.5
0.3
1.0
0.1234567
```

总组合数：

\[
6\times13\times4=312
\]

| 验证项目 | 结果 |
|---|---:|
| 随机非零 Q/K/V 完整重放 | **312/312** |
| 最大绝对差 | **0** |
| RNE 半整数及负值探测 | 511/511 |
| 旧 PV 八个长度反例 | 8/8 |
| 旧 PV 最大绝对差 | 0 |

**R4-P1-09 在本轮 B-Replay 证据范围内通过。**

`D=96` 的 CPU 重放结果不能证明 vendor Triton 对非二次幂 `tl.arange(0,D)` 的编译支持。该项保留为硬件编译验证风险。

---

# 八、本轮新增及残留的 12 项必须修复 P1

以下各反例均锚定目标提交。需要访问历史账本时明确指定额外的历史 Commit。

## 公共复现环境

以下 Python 反例均从仓库根目录运行，在可以导入目标仓库、PyTorch、NumPy 和 Transformers 5.27.1 的环境中使用。

```bash
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
```

数值与注意力反例共用：

```python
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

建议各反例使用独立 Python 进程，避免生产 runner 对全局 SDPA 的替换影响其他实验。

---

## R5-P1-01　旧 Hybrid-GDN 账本的默认池容量检查漏计 4.5 GiB

**严重度 P1 · A-CPU**

### 位置

`allint4/ucmc/auto_kv_budget.py`

- 第 157–166 行。
- 第 293–321 行。
- 第 323–347 行。
- 第 449–458 行。

### 根因

当前新账本在生成时已将 recurrent state slot 数量提升至请求并发上限。

旧账本进入 `_reaccount_non_kv_components()` 后，默认池容量入口仍然可能在第 320–321 行提前返回。

该提前返回仅补偿 SWA，未将旧账本实际记录的 Mamba/GDN slots 归一化到其声明的 `max_running_reqs`。

### 最小复现

历史账本加载函数：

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

执行：

```python
old = historical_budget("649dfac")

ledger = old.compute_deterministic_kv_budget(
    80,
    1,
    old.FLAGSHIP_KV_SPECS["hybrid_gdn_328b"],
    20 * kv.GIB,
    max_running_reqs=256,
)

pool = kv.check_requested_kv_tokens(
    ledger, 256 * 6144
)

workload = kv.check_concurrent_kv_workload(
    ledger, 6144, 256
)

for r in (pool, workload):
    print(
        r["allocated_tokens_page_aligned"],
        r["projected_peak_gib"],
        r["projected_static_gib"],
        r["verdict"],
    )
```

### 实测

```text
1572864  75.485  66.660  SAFE
1572864  79.985  71.160  OOM_RISK
```

两次检查的 page-aligned slots 完全相同。

请求长度 6144 没有超过账本的 `max_ctx_len`，并发没有超过账本声明的 256。

该模型每个 recurrent slot 使用 48 MiB。

\[
160\times48\ {\rm MiB}=7.5\ {\rm GiB}
\]

\[
256\times48\ {\rm MiB}=12\ {\rm GiB}
\]

漏计量为：

\[
(256-160)\times48\ {\rm MiB}=4.5\ {\rm GiB}
\]

使用目标提交重新生成同参数账本，两入口都正确返回 `OOM_RISK`。

### 验收条件

1. 旧账本首先执行 baseline recurrent state 归一化，再区分 pool 与 workload。
2. 对旧账本缺失或无法可靠重建的必要字段明确返回未验证状态。
3. 上述旧账本的三个检查入口均不得返回 SAFE。
4. 新账本的当前正确结果不得回退。

---

## R5-P1-02　GiB-only 旧账本的峰值舍入可导致错误 SAFE

**严重度 P1 · A-CPU**

### 位置

`allint4/ucmc/auto_kv_budget.py`

- 第 397–401 行。
- 第 455–458 行。
- 第 461–486 行。
- 第 499–504 行。

### 根因

本轮新增了旧账本静态权重的三位小数舍入不确定性保护。

但对于缺失 `memory_ledger_bytes` 的历史账本，峰值检查仍然直接执行：

```python
base_fixed_bytes = (
    float(ledger["memory_ledger_gib"]["fixed_non_kv_total"])
    * GIB
)
```

历史 `fixed_non_kv_total` 已经被舍入为三位小数。将它重新乘以 GiB 无法恢复被舍弃的精度。

这会使峰值检查出现虚假的安全余量。

### 最小复现

使用 R5-P1-01 的 `historical_budget()`。

```python
old = historical_budget("d39ddf9")

for mod in (old, kv):
    ledger = mod.compute_deterministic_kv_budget(
        80,
        1,
        mod.FLAGSHIP_KV_SPECS["mla_moe_600b"],
        20 * kv.GIB,
        max_running_reqs=192,
    )

    n = 16372800

    r = kv.check_requested_kv_tokens(
        ledger, n
    )

    print(
        ledger["safe_max_total_tokens"],
        r["verdict"],
        r["projected_peak_bytes"]
        - r["safety_ceiling_bytes"],
    )
```

历史模块完整 SHA：

```text
d39ddf97818f9992bdfc51c26d7dbcba8c1fdc12
```

### 实测

```text
16372736  SAFE      -530317.31199646
16372736  OOM_RISK     6400.0
```

历史账本与当前账本计算的安全容量均为 16,372,736 tokens。

待检查容量恰好额外增加一个 64-token page。

显式分布同样可以复现。

```python
lengths = [131072] * 124 + [119872]

assert sum(lengths) == 16372800
assert len(lengths) == 125
assert max(lengths) == 131072
```

该分布满足：

\[
125\le192
\]

\[
L_{\max}=131072
\]

两份账本的固定占用分别为：

```text
旧账本公开字段    40.262 GiB
实际精确占用      40.26249985694885 GiB
```

静态占用约 67.438 GiB，没有触及静态上限。真正发生错误的是峰值约束。

### 验收条件

1. 对只能恢复舍入数值的账本应用保守的峰值误差区间。
2. 同时考虑固定占用、HBM、ceiling 和每 token 字节的历史舍入精度。
3. 当无法证明剩余空间足够时，返回 `UNVERIFIED_LEGACY_LEDGER` 或更保守的风险状态。
4. 上述池容量与显式请求分布均不得返回 SAFE。

---

## R5-P1-03　W4A16 跨分组抵消仍产生 NaN

**严重度 P1 · A-CPU**

### 位置

- `allint4/ucmc/ucmc_clean_engine.py:322–354`
- `hardware/kernels/fused_triton_w4a16_w8a16.py:175–201`

### 根因

当前实现先对每个分组独立进行指数归一化和安全点积。

随后对每个分组恢复其原始指数，最后执行：

```python
y = y_grp.sum(dim=-1)
```

当独立分组的结果超过 FP32 最大值，但不同分组之间可以精确抵消时，恢复指数阶段已经产生正负 Inf，最终归约得到 NaN。

### 最小复现

```python
for dtype in (torch.float32, torch.bfloat16):
    w = torch.nn.Linear(
        256, 1, bias=False, dtype=dtype
    )
    w.weight.fill_(1.0)

    x = torch.full(
        (1, 256),
        2.0 ** 122,
        dtype=dtype,
    )

    x[:, 128:] *= -1

    for had in (True, False):
        f = ce.UCMCFusedInt4Linear(
            w, use_hadamard=had
        )

        print("reference", w(x))
        print("normal", f(x))

        with patch.object(
            ce, "fused_w4a16_linear", None
        ):
            print("alternative", f(x))
```

### 实测

| dtype | Hadamard | 原始 Linear | 正常入口 | 禁用 fused 后 |
|---|---|---:|---:|---:|
| FP32 | 开 | 0 | NaN | NaN |
| FP32 | 关 | 0 | NaN | NaN |
| BF16 | 开 | 0 | NaN | NaN |
| BF16 | 关 | 0 | NaN | NaN |

数学结果为：

\[
128\cdot2^{122}-128\cdot2^{122}=0
\]

但每个分组独立恢复后的绝对值达到：

\[
128\cdot2^{122}=2^{129}
\]

超过 FP32 可表示范围。

关闭 Hadamard 后依然失败，说明该问题独立于旋转量化误差。

### 验收条件

1. 在公共可表示指数域中完成跨分组归约，或使用可证明安全的分块累加策略。
2. 对无法支持的输入显式拒绝，禁止静默输出 NaN。
3. 两条 CPU 路径及 Hadamard 开关均应覆盖。
4. 增加两组、三组、非相邻抵消及带有限残余项的测试。

---

## R5-P1-04　AWQ 在安全归一化之前溢出

**严重度 P1 · A-CPU**

### 位置

- `allint4/ucmc/ucmc_clean_engine.py:245–264`
- `allint4/ucmc/ucmc_clean_engine.py:284–301`
- `allint4/ucmc/ucmc_clean_engine.py:315–318`
- `hardware/kernels/fused_triton_w4a16_w8a16.py:259–268`

### 根因

当前构造阶段已经验证逆 AWQ 后的权重能否落入有限域。

但前向阶段仍在安全激活归一化之前执行：

```python
xh = xh.float() * self.inv_awq
```

另一条回退路径同样先乘逆 AWQ。

因此即使原始激活、原始权重、逆 AWQ 后的有效权重和最终输出均有限，中间激活仍可先溢出。

### 最小复现

```python
for dtype in (torch.float32, torch.bfloat16):
    w = torch.nn.Linear(
        128, 1, bias=False, dtype=dtype
    )
    w.weight.fill_(2.0 ** -12)

    s = torch.full((128,), 1e-4)

    x = torch.full(
        (1, 128),
        2.0 ** 125,
        dtype=dtype,
    )

    for had in (True, False):
        f = ce.UCMCFusedInt4Linear(
            w,
            awq_scale=s,
            use_hadamard=had,
        )

        print(w(x))
        print(f(x))

        with patch.object(
            ce, "fused_w4a16_linear", None
        ):
            print(f(x))
```

### 实测

```text
原始 Linear        1.329227995784916e36
正常入口           NaN
另一 CPU 回退       NaN
```

FP32、BF16、Hadamard 开关均复现。

还可将权重改成：

```python
w.weight.zero_()
```

有限正确结果为零，当前路径仍可能产生 NaN。

原始非零权重示例的数学结果为：

\[
128\times2^{125}\times2^{-12}=2^{120}
\]

在 FP32 和 BF16 的正常表示范围内。

但中间逆缩放：

\[
2^{125}\times10^4
\]

已经超过 FP32 上限。

### 验收条件

1. 将逆 AWQ 纳入激活的指数归一化过程。
2. 在首次可能溢出的乘法之前完成安全范围处理。
3. 保留第四轮直接构造非法 AWQ 权重的拒绝逻辑。
4. 双 CPU 路径、Hadamard 开关、零权重及有限非零结果均不得产生非有限值。

---

## R5-P1-05　BF16 激活精度分支存在跨样本干扰

**严重度 P1 · A-CPU**

### 位置

`allint4/ucmc/ucmc_clean_engine.py:290–310`

### 根因

当前代码对整个输入使用：

```python
if bool((x_blk_amax > 1e30).any().item()):
```

任一 batch 样本、任一分组出现极值时，整个 batch 改为 FP32 override 路径。

在未触发该路径时，普通分组先经过原 dtype 的 Hadamard 结果回写。

因此，同一行输入在同一模型中的输出会受到其他样本幅值影响。

本轮构造了两个完全分离的权重分组，使另一行的大激活完全位于零权重分组，从而排除了另一行真实点积溢出的干扰。

### 最小复现

```python
dt = torch.bfloat16

w = torch.nn.Linear(
    256, 1, bias=False, dtype=dt
)

w.weight[:, :128] = 2.0 ** 125
w.weight[:, 128:] = 0

f = ce.UCMCFusedInt4Linear(w)

x = torch.zeros(2, 256, dtype=dt)
x[0, 0] = 2.0 ** -131

print("reference A", w(x))
print("quantized A", f(x))

x[1, 128] = 2.0 ** 115

print("reference B", w(x))
print("quantized B", f(x))
```

### 实测

```text
reference A    [0.015625, 0.0]
reference B    [0.015625, 0.0]

quantized A    [0.0,      0.0]
quantized B    [0.015625, 0.0]
```

第一行的所有输入与对应权重完全没有变化。

第二行唯一发生改变的激活对应零权重，其数学输出始终为零。

第一行却从完全丢失数值变为恢复正确数值。

对于 `2^-125` 的第一行激活，也可复现：

```text
[1.015625, 0.0]
[1.000000, 0.0]
```

普通幅值第一行和固定随机 seed 的扩展例也存在较小差异。

### 验收条件

1. 选择数值路径时保持逐样本或逐分组独立性。
2. 对相同输入行，单独计算、与零样本拼批、与极值样本拼批应遵循一致的量化规则。
3. 上述零权重隔离样例必须消除第一行从零到非零的变化。
4. 重新检查 BF16 次正规数在 Hadamard 旋转后的提前下溢。

---

## R5-P1-06　广播掩码仍产生跨 batch/head 干扰及等价性失败

**严重度 P1 · A-CPU**

### 位置

`allint4/inference/backend_ops.py`

- 第 1253–1285 行。
- 第 1334–1351 行。
- 第 1352–1368 行。
- 第 1370–1394 行。
- 第 1701–1717 行。

### 根因

当前实现已经统一三维掩码的右对齐解释。

但 `_normalize_attn_mask_4d()` 明确允许 key 维度为 1。在后续分类中，一旦全局掩码并非全开，且 `Mk != Tk`，所有 batch/head/query 的 `q_std_causal_bh` 会被共同清零。

另外，`Mq=1` 的非因果广播掩码分类只识别全开行，未识别该广播行恰好等于某个 query 的标准因果前缀的情况。

同一数学掩码因此可能沿不同的物理 K 表示执行。

### 公共输入

```python
q, k, v = torch.zeros(3, 2, 2, 34, 32)

q[..., 16] = 1
k[:, :, 0, 16] = 1
k[:, :, 31, 16] = -100
v[:, :, 0, :] = 1
```

### 反例 A　改变另一个 batch 的掩码

```python
m = torch.ones(
    2, 1, 1, 1, dtype=torch.bool
)

a = sd(q, k, v, attn_mask=m, scale=1)

m[1, 0, 0, 0] = False

b = sd(q, k, v, attn_mask=m, scale=1)

print(a[0, 0, 32, 0].item())
print(b[0, 0, 32, 0].item())
```

实测：

```text
0.02162287011742592
0.07836979627609253
```

第 0 个 batch 的真实掩码没有改变。

将 mask 改为：

```python
m = torch.ones(
    1, 2, 1, 1, dtype=torch.bool
)
```

只改变第 1 个 head，同样会改变第 0 个 head 的输出。

### 反例 B　同一掩码广播前后输出不同

```python
m = torch.ones(34, dtype=torch.bool)
m[-1] = False

a = sd(q, k, v, attn_mask=m, scale=1)

b = sd(
    q, k, v,
    attn_mask=m.expand(2, 2, 34, 34),
    scale=1,
)

print(a[0, 0, 32, 0].item())
print(b[0, 0, 32, 0].item())
```

实测：

```text
0.0806933343410492
0.025811249390244484
```

下列四种表示均能复现相同差异。

```text
[34]
[1,34]
[1,1,34]
[1,1,1,34]
```

bool 与对应的 `0/-inf` 浮点掩码均存在等价性问题。

### 验收条件

1. 保证所有合法的 1D、2D、3D、4D 广播表示与其显式展开表示产生一致结果。
2. 保证 `[B,Hq,Tq]` 每个位置的分类独立。
3. `Mk=1` 时不得因其他样本关闭而重分类当前样本。
4. `Mq=1` 时仍需识别恰好匹配标准 causal 前缀的 query。
5. 保持此前实现的线性空间分类约束，禁止为广播掩码物化完整 \(T_qT_k\) 临时矩阵。

---

## R5-P1-07　CUDA DP4A 忽略非四对齐 RoPE 与 bulk 尾部维度

**严重度 P1 · A-CPU 参考、B-Replay 分派、C-Static kernel**

### 位置

- `allint4/inference/kv_cache.py:60–82`
- `allint4/inference/backend_ops.py:1437–1444`
- `allint4/inference/backend_ops.py:1524–1559`
- `hardware/kernels/cuda_flash_decode_u8_kv.cu:40–41`
- 同文件第 100、147、163、172–187、843、870–876 行。

### 根因

KV 物理格式允许正偶数 head dimension 和偶数有效 `rope_dims`。

CUDA DP4A kernel 的源码注释明确要求：

```text
D % 4 == 0
rd % 4 == 0
```

Python guard 验证了 `D % 32 == 0`，没有验证 `rd % 4 == 0`。

封块 RoPE 点积使用：

```cpp
for (int j = 0; j < (rd >> 2); ++j)
```

bulk 点积也使用整数截断后的：

```cpp
D_bulk >> 2
```

对 `D=32, rd=2`：

\[
rd\gg2=0
\]

两维 RoPE 的点积循环一次也不会执行。

### 最小复现

```python
q = torch.zeros(1, 1, 1, 32)
q[..., 1] = 1

k, v = torch.zeros(2, 1, 1, 33, 32)
v[:, :, 0, :] = 1

for x in (0.0, 8.0):
    k[:, :, 0, 1] = x

    layer = AllINT4KVLayer(rope_dims=2)

    layer.update(
        k[:, :, :32],
        v[:, :, :32],
    )

    pair = layer.update(
        k[:, :, 32:],
        v[:, :, 32:],
    )

    y = sd(
        q, *pair,
        rope_dims=2,
        scale=1,
        is_causal=True,
    )

    print(y[0, 0, 0, 0].item())
```

CPU 实测：

```text
0.030075056478381157
0.9898564219474792
```

实际 Python launcher 参数捕获：

```text
nb          = 1
raw_start   = 32
T_raw       = 1
total_tk    = 33
D           = 32
rd          = 2
```

此例所有 bulk Q 均为零，唯一变化发生在第 1 个 RoPE 通道。

目标 CUDA 源码在该输入上不会对该通道执行封块 RoPE 点积。因此，上述两个输入在该 CUDA 点积路径下无法得到应有的差异。

### 验收条件

1. 对不满足 CUDA kernel 对齐要求的有效 `rd` 显式退出快速路径，或实现尾部维度计算。
2. 检查 `rd=2,6,10,14,18,30` 等合法偶数。
3. 对 dense、proxy、prefill、decode 和 split-K 路径分别验证。
4. 在 H20 上确认任何有效维度均不会被静默遗漏。

---

## R5-P1-08　CUDA DP4A 非因果多 query 使用了错误的封块分界

**严重度 P1 · A-CPU 参考、B-Replay 分派、C-Static kernel**

### 位置

- `allint4/inference/backend_ops.py:1300–1307`
- `allint4/inference/backend_ops.py:1538–1559`
- `allint4/inference/backend_ops.py:1693–1711`
- `hardware/kernels/cuda_flash_decode_u8_kv.cu:60–72`
- 同文件第 116–123、264–286 行。

### 根因

Portable 的封块规则为：

\[
k_{\rm blk}<q_{\rm blk}
\]

即使用当前 query 的位置决定哪些 K 应使用 sealed 表示。

CUDA DP4A 代码使用：

```cpp
const int q_pos = past_offset + qi;

const int max_k_pos =
    is_causal ? q_pos : (total_tk - 1);

const int cur_blk = max_k_pos / 32;
```

`is_causal=False` 时，所有 query 共用最后一个 key 的 block 索引。

这会把某些 query 的同块 raw K 错误替换为 sealed K。

### 最小复现

```python
q, k, v = torch.zeros(3, 1, 1, 33, 32)
q = q[:, :, :2]

q[..., 16] = 1
k[:, :, 0, 16] = 1
k[:, :, 31, 16] = -100
v[:, :, 0, :] = 1

out = sd(
    q, k, v,
    scale=1,
    is_causal=False,
)

print(out[0, 0, :, 0])
```

Portable 实测：

```text
[0.0806933343410492, 0.025811249390244484]
```

实际捕获到的 CUDA DP4A 分派：

```text
Tq           = 2
Tk           = 33
nb           = 1
raw_start    = 0
T_raw        = 33
rd           = 16
past_offset  = 31
is_causal    = 0
```

两个 query 完全相同，分别对应位置 31 和 32。

规范所要求的当前 block 索引为：

```text
query 0    31 // 32 = 0
query 1    32 // 32 = 1
```

CUDA 现有代码对两个 query 都计算：

```text
cur_blk = (33 - 1) // 32 = 1
```

两个 query 的实际 CUDA 输入向量、可见 key 范围及封块决策全部相同。除输出地址外，kernel 没有其他能够恢复该差异的 query 位置判据。

### 验收条件

1. 将可见 key 上界与 query 所属 block 分开计算。
2. 直接使用实际 `q_pos` 决定同块 raw 与历史 sealed 的边界。
3. 复核 `Tq=2,3,31` 且跨封块边界的非因果调用。
4. 无掩码、全开掩码及等价 dense/proxy 调用应遵循相同规则。

---

## R5-P1-09　未来 V 值可以通过 CUDA 快速路径选择改变早期因果输出

**严重度 P1 · A-CPU 参考、B-Replay 算式与分派、C-Static kernel**

### 位置

- `allint4/inference/backend_ops.py:1186–1208`
- `allint4/inference/backend_ops.py:1477–1484`
- `allint4/inference/backend_ops.py:1585–1589`
- `allint4/inference/backend_ops.py:1659–1665`
- `hardware/kernels/cuda_flash_decode_u8_kv.cu:86–100`
- 同文件第 267–307、318–335、348–385 行。

### 根因

本轮在验证 Flash raw 覆盖后，进一步检查了快速路径与 fallback 的数值规则。

Python 分派会检查完整封块的 V minimum 能否用 FP16 保存。

```python
if bool((vm.abs().amax() <= 65504.0).item()):
    v_min_h = vm.to(torch.float16).contiguous()
else:
    _flash_fp16_ok = False
```

该判定包含当前 query 尚不可见的未来 V。

同时，普通 CUDA DP4A raw 路径对整个 D 做一次 Q 量化，而 Portable 路径分别量化 RoPE 与 bulk 子空间。

因此，改变未来 V 可能使早期 query 在两套不同公式之间切换。

### 最小复现输入

```python
q = torch.zeros(1, 1, 2, 32)
k, v = torch.zeros(2, 1, 1, 32, 32)

q[..., 0] = 1
q[..., 16] = 1024

k[:, :, 0, 0] = 8

v[..., 1] = -8
v[..., 2] = 7
v[:, :, 0, 0] = 7

for future in (-8.0, -131072.0):
    v[:, :, 31, 1] = future

    y = sd(
        q, k, v,
        scale=1,
        is_causal=True,
    )

    print(y[0, 0, 0, 0].item())
```

`Tq=2`、`Tk=32`，第一个 query 对应逻辑位置 30。

位置 31 的 V 在该 query 中严格不可见。

CPU 通用路径实测：

```text
future = -8          6.9521484375
future = -131072     6.9521484375
```

实际分派捕获：

| 未来 V | 当前 Python 决策 |
|---|---|
| `-8` | 进入 DP4A |
| `-131072` | 退出 DP4A，执行通用路径 |

第一种情况的 launcher 参数：

```text
B            = 1
Hq           = 1
Hk           = 1
Tq           = 2
nb           = 1
raw_start    = 0
T_raw        = 32
total_tk     = 32
D            = 32
rd           = 16
past_offset  = 30
is_causal    = 1
scale        = 1.0
```

### CUDA 公式重放

CUDA raw 路径对整个 Q 求：

\[
s_Q=
\operatorname{E5M3ceil}
\left(\frac{1024}{7.4375}\right)
=144
\]

有效的 RoPE 通道 \(q_0=1\) 被量化为：

\[
q_{0,0}=\operatorname{RNE}(1/144)=0
\]

\[
q_{0,1}=\operatorname{RNE}(16/144)=0
\]

因此第一通道上真正有用的 QK 信号消失。

当前 query 的 31 个可见 key 获得相同分数。其 DP4A PV 公式在该构造中的第一通道为：

\[
\frac{(7+2/16)\cdot0.140625\cdot7}{31}
=
0.2262474798387097
\]

另一种未来 V 触发的 Portable 路径保留 RoPE 独立子空间，实际第一通道为：

\[
6.9521484375
\]

这不是普通的最后一位舍入差异。目标源码给出了由未来值改变当前路径、继而改变早期注意力表示的确定性机制。

**0.2262474798387097 为 CUDA 源码算式重放值，尚未在 NVIDIA 芯片读取实际输出。**

### 验收条件

1. 对 CUDA raw Q/K 使用与公开 Portable 规则一致的子空间量化与缩放顺序，或提供其他能够证明早期输出不受未来分派影响的实现。
2. 在同一因果前缀中，仅改变未来 K/V 的极值不得改变此前 query 的结果。
3. 分别验证 DP4A、MMA prefill、split-K 与通用 fallback 切换。
4. 增加 `65504` 附近的上下界及 BF16/FP32 未来值测试。
5. 在 H20 上实测上述两个输入，报告逐通道差异。

---

## R5-P1-10　ColdCache 持久掩码造成二次方存储与严重漏计

**严重度 P1 · A-HF**

### 位置

`allint4/ucmc/ucmc_clean_engine.py`

- 第 634–649 行。
- 第 697–704 行。
- 第 737–756 行。
- 第 817–834 行。
- 第 848–865 行。

### 根因

ColdCache 接收到非全开的二维 padding mask 后，会构造物理四维掩码，并将其保存在：

```python
self._step_mask_2d
self._step_mask_4d
self._layer0_step_k_logical
```

模型前向完成后，这些字段仍然持有底层张量 storage。

`total_cache_bytes()` 的张量枚举不包含上述字段，导致公开的去重物理驻留统计显著低于实际值。

对于完整 prefill，`_step_mask_4d` 为：

\[
[B,1,T,T]
\]

其实际持有空间随输入长度二次增长。

### 真实模型公共配置

本项和下一项共用以下代码。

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

def models():
    for Config, Model in (
        (Qwen3Config, Qwen3ForCausalLM),
        (LlamaConfig, LlamaForCausalLM),
    ):
        torch.manual_seed(795)

        config = Config(
            vocab_size=128,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
        )

        yield Model(config).eval()
```

独立物理去重函数：

```python
def resident_bytes(obj):
    def walk(x):
        if isinstance(x, torch.Tensor):
            yield x.untyped_storage()
        elif isinstance(x, dict):
            for v in x.values():
                yield from walk(v)
        elif isinstance(x, (tuple, list)):
            for v in x:
                yield from walk(v)

    storages = {
        (s.device, s.data_ptr()): s.nbytes()
        for s in walk(vars(obj))
    }

    return sum(storages.values())
```

### 最小复现

```python
for model in models():
    for n in (64, 512, 1024):
        cache = ce.UCMCSurpriseColdCache(
            2,
            32,
            torch.device("cpu"),
            W_ctx=32,
            M_cold=16,
        )

        ids = torch.arange(n)[None] % 128

        mask = torch.ones(
            1, n, dtype=torch.bool
        )
        mask[0, 0] = False

        model(
            input_ids=ids,
            attention_mask=mask,
            cache=cache,
            use_cache=True,
        )

        print(
            n,
            cache.total_cache_bytes(),
            resident_bytes(cache),
        )
```

### 实测

两个真实模型获得相同结果。

| Prefill 长度 | `total_cache_bytes()` | 实际去重 storage | 漏计 |
|---:|---:|---:|---:|
| 64 | 45,184 B | 49,856 B | 4,672 B |
| 512 | 45,184 B | 311,936 B | 266,752 B |
| 1,024 | 45,184 B | 1,102,976 B | 1,057,792 B |

当 \(T=1024\)：

| 被遗漏字段 | 实际持有字节 |
|---|---:|
| `_step_mask_2d` | 1,024 |
| `_step_mask_4d` | 1,048,576 |
| `_layer0_step_k_logical` | 8,192 |
| **合计** | **1,057,792** |

且：

\[
45184+1057792=1102976
\]

即实际驻留约为公开统计的 **24.41 倍**。

该统计还没有把 Python 整数列表的对象开销算入，因此属于保守结果。

### 验收条件

1. 在最后一层完成后释放只属于当前 step 的掩码和逻辑位置临时张量。
2. 对需要持续保存的状态，必须纳入公开的 physical storage 统计。
3. 非全开 padding mask 的长期驻留不得随历史 prefill 长度保持二次方增长。
4. 对 `T=64,512,1024` 增加逐张量 storage 去重断言。
5. 同时验证首次更新、续次更新、全开掩码、非全开掩码及异常退出后的清理行为。

---

## R5-P1-11　四维 padding mask 经冷归档污染真实模型后续 logits

**严重度 P1 · A-HF**

### 位置

`allint4/ucmc/ucmc_clean_engine.py`

- 第 624–633 行。
- 第 919–942 行。
- 第 952–974 行。
- 第 976–992 行。

### 根因

收到四维 attention mask 后，当前 wrapper 执行：

```python
cache._step_mask_2d = None
cache._step_mask_4d = attention_mask
```

随后，在冷归档中判断淘汰 token 是否有效时，仅从 `_step_mask_2d` 生成 `ev_valid`。

结果是四维掩码中明确不可见的 token 可以进入：

- 冷归档 K/V center。
- 背景均值。
- surprise score。
- 冷归档量化。
- top-k 候选。

即使注意力的最终 softmax 仍然遮蔽该 token，它已经通过缓存统计和量化中心影响其他有效 token。

### 最小复现

使用 R5-P1-10 的真实模型公共配置。

整个实验从 prefill 到后续两次 decode 始终使用四维掩码。

```python
def eval_pad(model, pad_token):
    cache = ce.UCMCSurpriseColdCache(
        2,
        32,
        torch.device("cpu"),
        W_ctx=32,
        M_cold=16,
    )

    outputs = []

    for start, length in (
        (0, 48),
        (48, 1),
        (49, 1),
    ):
        ids = torch.arange(
            start, start + length
        )[None] % 128

        if start == 0:
            ids[0, 10] = pad_token

        valid = torch.ones(
            1, start + length,
            dtype=torch.bool,
        )
        valid[0, 10] = False

        causal = torch.ones(
            length,
            start + length,
            dtype=torch.bool,
        ).tril(start)

        mask = valid[:, None, None, :] & causal

        result = model(
            input_ids=ids,
            attention_mask=mask,
            cache=cache,
            use_cache=True,
        )

        outputs.append(result.logits[0, -1])

    return torch.stack(outputs)

for model in models():
    a = eval_pad(model, 0)
    b = eval_pad(model, 7)

    print(
        model.__class__.__name__,
        (a - b).abs().amax(dim=-1).tolist(),
    )
```

### 实测

| 模型 | Prefill 最后位置 | Decode 1 | Decode 2 |
|---|---:|---:|---:|
| Qwen3 | 0 | 0.028377823531627655 | 0.026272594928741455 |
| Llama | 0 | 0.013345889747142792 | 0.013833343982696533 |

两个实验唯一改变的输入是被持续屏蔽的 `input_ids[0,10]`。

Prefill 末位 logits 完全一致，说明原始注意力遮蔽生效。

进入冷归档后的两个步骤则出现显著差异。

该例选用 48-token prefill，冷归档容量尚能保存相应的被淘汰 token，后续测试期间不存在必须通过逻辑长度与物理长度不匹配解释该结果的情况。

### 进一步边界验证

继续覆盖 prefill 46、47、48、49、50。

位置 4、10 及部分位置 14 的四维遮蔽变异可重复影响后续 decode。仍留在 active context 的位置 20、31 在相应构造中保持零差异，从侧面定位了冷归档边界。

另以 64-token prefill 触发真正的 cold top-k 淘汰，位置 31 的变异在 Qwen3 上可产生：

```text
[0, 0.0529556796, 0.0350952893]
```

作为对照，当前二维逻辑 padding mask 在以下位置均通过隔离验证。

```text
0, 3, 4, 10, 20, 31, 32, 50, 62
```

Qwen3、Llama 的默认 RoPE 位置与显式绝对位置也保持零差异。

### 验收条件

1. 支持四维 padding 掩码时，必须在冷归档统计、center、ranking 和后续合并全过程排除无效 token。
2. 对无法唯一恢复 token 有效性的通用四维掩码，必须在修改缓存之前显式拒绝。
3. 仅屏蔽 softmax 不满足本项验收。
4. 上述两种真实模型和所有 decode step 的被屏蔽 token 变异差异必须为零，或明确拒绝该输入。
5. 保持已修复的二维逻辑位置和 RoPE 行为。

---

## R5-P1-12　普通多 query 被误识为折叠 GQA，绕过 raw K 保护

**严重度 P1 · A-CPU**

### 位置

- `allint4/inference/kv_cache.py:85–141`
- `allint4/inference/kv_cache.py:204–218`
- `allint4/inference/kv_cache.py:382`
- `allint4/inference/kv_cache.py:417–448`
- `allint4/inference/run.py:922–928`

### 根因

为兼容 Transformers 5.27.1 的 `pack_gqa()`，当前统一 dispatcher 根据以下条件推测 query 的第三维属于折叠后的 GQA heads。

```python
not is_causal
and query.ndim == 4
and query.shape[2] > 1
and isinstance(key, AllINT4KVProxy)
and query.shape[1] == key.shape[1]
and key.layer._last_update_len == 1
```

但这些条件也可以由普通的多 query attention 满足。

缓存最后一次更新长度为 1，无法证明任意后续调用的 query 长度也必定为 1。

错误重排会把两个不同的逻辑 query 位置变为同一位置上的两个 head。

### 最小复现

```python
q, k, v = torch.zeros(3, 1, 1, 33, 32)
q = q[:, :, :2]

q[..., 16] = 1
k[:, :, 0, 16] = 1
k[:, :, 31, 16] = -100
v[:, :, 0, :] = 1

dense = sd(
    q, k, v,
    scale=1,
    is_causal=False,
)

layer = AllINT4KVLayer()

layer.update(
    k[:, :, :32],
    v[:, :, :32],
)

pair = layer.update(
    k[:, :, 32:],
    v[:, :, 32:],
)

proxy = F.scaled_dot_product_attention(
    q,
    *pair,
    scale=1,
    is_causal=False,
)

print(dense[0, 0, :, 0].tolist())
print(proxy[0, 0, :, 0].tolist())
```

### 实测

```text
dense
[0.0806933343410492, 0.025811249390244484]

proxy
[0.025811249390244484, 0.025811249390244484]
```

上述调用使用一个物理 KV head，提供两个普通 query。其第一 query 应位于第 31 个位置。

直接调用底层 Portable 路径：

```python
sd(q, *pair, scale=1, is_causal=False)
```

会触发现有的封块 raw K 保护，明确报告缺少该位置所需的 recent raw K。

经过统一 dispatcher 的调用却先将形状改为：

```text
[1,1,2,32] → [1,2,1,32]
```

随后绕过必要的 raw 覆盖检查。

补充掩码实验还出现了不同广播形状下的行为不一致。

| 掩码 | 行为 |
|---|---|
| 无掩码 | 静默重排并产生错误输出 |
| 一维全开 `[33]` | 触发 raw K 保护 |
| 二维全开 `[1,33]` | 静默重排 |
| 三维全开 `[1,1,33]` | 静默重排 |
| 四维全开 `[1,1,1,33]` | 静默重排 |

### 验收条件

1. 使用可信的 GQA 折叠来源、模型头数配置或显式调用上下文识别 `pack_gqa()`。
2. 无法区分普通多 query 与折叠 GQA 时不得静默改变 query 的逻辑意义。
3. 对需要历史 raw K 的普通调用，保持原有错误拒绝或返回与正确 dense 结果一致的输出。
4. 重新执行本轮全部 54 对真实模型 logits 等价性验证。
5. 保持 18/18 非零 dropout 拒绝结果。

---

# 九、JSON、MANIFEST、Markdown 与审稿归档

## 9.1 严格 JSON

整个仓库跟踪 JSON 共 205 份。

| 分类 | 数量 |
|---|---:|
| `data/archive/` 原始归档 | 196 |
| `data/archive/MANIFEST.json` | 1 |
| 其他 JSON | 8 |
| **合计** | **205** |

独立使用两个解析器：

- Python `json.loads`，启用 `parse_constant` 拒绝非标准常量，并检查重复对象键。
- JavaScriptCore `JSON.parse()`。

Python 核心检查：

```python
import json

def reject_constant(value):
    raise ValueError(value)

def reject_duplicate_keys(pairs):
    if len(pairs) != len(dict(pairs)):
        raise ValueError("duplicate JSON keys")
    return dict(pairs)

obj = json.loads(
    raw_bytes,
    parse_constant=reject_constant,
    object_pairs_hook=reject_duplicate_keys,
)
```

| 检查 | 结果 |
|---|---:|
| Python 严格解析 | 205/205 |
| JavaScriptCore 严格解析 | 205/205 |
| 原始归档 | 196/196 |
| 重复对象键 | 0 |
| 非标准常量 | 0 |

## 9.2 MANIFEST

文件：

```text
data/archive/MANIFEST.json
```

重新计算完整 SHA-256：

```text
e5d9f20a1c27d2832f527d1fb2c03da716f2f21b88217b194569af926bf4e6b2
```

| 验证项 | 实测 |
|---|---:|
| 原始文件数 | 196 |
| 领域数 | 13 |
| 原始字节总数 | 5,117,003 |
| 路径集合差异 | 0 |
| `size_bytes` 差异 | 0 |
| `domain` 差异 | 0 |
| `top_keys` 前八项差异 | 0 |
| `sha256_16` 差异 | 0 |

**196/196 PASS。**

公开 manifest 中保存的是 SHA-256 的前 16 个十六进制字符。此次独立计算完整摘要后核对了公开截断字段。公开清单的校验强度受其字段长度限制。

## 9.3 Markdown 链接

| 检查 | 结果 |
|---|---:|
| 受检 Markdown | 77 |
| 本地文件及 HTML 引用 | 1,816 |
| 不存在的本地路径 | 0 |
| 带明确目标文件的锚点 | 6 |
| 对应标题核对 | 6/6 |
| 外部 URL 引用 | 109 |

六个锚点对应：

- `docs/articles/README.md` 第 8、25、42 行。
- `docs/MASTER_DATA_LEDGER.md` 第 12、122、140 行。

标题规范化后的锚点与引用匹配。

109 条外部 URL 未联网访问。本轮不签发远端资源可用性结论。

## 9.4 `docs/audit/` 隐私脱敏

本轮扫描全部 5 个审稿归档相关文件。

覆盖的敏感信息模式包括：

- 本地用户主目录及工作站路径。
- 审稿工具缓存和绝对环境路径。
- 用户名、工作站标识、邮件地址。
- 常见 API token、访问密钥、私钥及 Bearer 凭证。
- IP 地址和外部 URL。

| 文件 | 字节数 | 结果 |
|---|---:|---|
| `R1_649dfac_REJECT.md` | 50,385 | 未发现敏感命中 |
| `R2_795b497_REJECT.md` | 79,045 | 未发现敏感命中 |
| `R3_573556c_REJECT.md` | 78,649 | 仅第 2323 行公开示例 |
| `R4_607d7c1_REJECT.md` | 74,868 | 未发现敏感命中 |
| `README.md` | 2,389 | 未发现敏感命中 |

R3 第 2323 行的匹配项为：

```text
0.0.0.0
127.0.0.1
12.3.1.4
```

分别属于公开地址示例及版本号式文本。

**未发现需要阻断发布的个人敏感信息或凭据泄漏。**

该结论限于本轮实际扫描的内容及可识别模式，不构成对任何潜在隐写信息或全部外部资源的绝对零泄漏证明。

## 9.5 逐字归档一致性

各审计文件当前完整 SHA-256 如下。

| 文件 | SHA-256 |
|---|---|
| R1 | `fb0412358d6c0e1bc33b576ce7a9f5527ccdce861b4815c82985bc46793d9a7c` |
| R2 | `646ab6c090ab20ff6a0598d637d942b6fd362fdd0d91b813fc510e8119a59b94` |
| R3 | `b19b3c3f22f89214e64facc72ef5d201e6a29f2d833ee18fb74b11f5991b0b2f` |
| R4 | `34bf3450d1068f7c2f9dcf255ef5df1cc32f03f7642b94335c23a2cc3c291424` |

### R1–R3

逐字节比较 `607d7c1` 中的归档 Blob 与当前目标 Blob。

**3/3 完全一致。**

### R4

本轮确认：

- 74,868 字节。
- 2,626 行。
- 目标 SHA 正确。
- 对照 SHA 正确。
- 历史目标 Tree 与实际 Git Tree 一致。
- `R4-P1-01` 至 `R4-P1-11` 完整且顺序正确。
- 原始反例、主要数值、SAT 分类及裁决与历史材料相符。
- 未发现连续 28 条非空行的重复拼接块。
- 未发现冲突标记或明显截断。

但本轮没有独立于仓库归档之外的、带完整原始字节流或原始签名的第四轮回复导出。

因此可确认当前 R4 归档的结构及内容一致性，并提供可供未来核对的完整摘要。**无法独立签署“与最初消息逐字节完全一致，仅替换指定路径”这一更强声明。**

---

# 十、其他仓库层级交叉验证

## 10.1 Theorem S9 回归复算

直接从原始归档读取：

```text
data/archive/13_intelligence_density_and_zero_train/
theorem_s9_real_zoo_intelligence_density.json
```

重新计算：

\[
\gamma=-\operatorname{slope}(\log N,\log\rho)
\]

\[
R^2=\operatorname{corr}(\log N,\log\rho)^2
\]

实测：

| 数据范围 | 精度 | 模型数 | \(\gamma\) | \(R^2\) |
|---|---|---:|---:|---:|
| 全部 | base | 16 | 0.785235766485 | 0.944925326947 |
| 全部 | i4 | 16 | 0.892859452576 | 0.983132078997 |
| H20 | base | 14 | 0.893188957349 | 0.930057310940 |
| H20 | i4 | 14 | 0.887425683612 | 0.962860268296 |

可复现脚本：

```python
import json
import numpy as np
from pathlib import Path

p = next(Path("data/archive").glob(
    "13*/theorem_s9_real_zoo*.json"
))

rows = json.loads(p.read_text())["rows"]

for subset in (
    rows,
    [r for r in rows if r["platform"] == "H20"],
):
    for precision in ("base", "i4"):
        x = np.log([
            r["n_total_b"] for r in subset
        ])

        y = np.log([
            r["rho_static_" + precision]
            for r in subset
        ])

        gamma = -np.polyfit(x, y, 1)[0]
        r2 = np.corrcoef(x, y)[0, 1] ** 2

        print(len(subset), precision, gamma, r2)
```

保持 16 模型全样本与 14 模型 H20 子集的区别。

## 10.2 Clang C++ 检查

本轮使用 C++17、禁止 FP contraction、`-fsyntax-only` 进行只读语法验证。

| 文件 | 结果 |
|---|---|
| `allint4/hpc/allint4_hpc_ext.cpp` | PASS |
| `allint4/systems/bitplane_ann_core.cpp` | PASS |
| `hardware/kernels/cpu_simd_g128_gemm.cpp` | PASS |
| `hardware/kernels/spartan_hyrax_bn254.cpp` | PASS |
| `hardware/kernels/dom_accel_triton_ops.py` | SDK 缺失 |
| `hardware/kernels/dom_accel_triton_ops.py` | SDK 缺失 |

两份 Domestic-Accel 文件的具体阻塞分别位于：

```text
hardware/kernels/dom_accel_triton_ops.py:20
hardware/kernels/dom_accel_triton_ops.py:12
```

错误为：

```text
fatal error: 'xpu/runtime.h' file not found
```

语法验证不等于完成链接、生成可执行文件、运行向量化指令或确认硬件 ABI。

## 10.3 Demo 与模拟器

- `demo/index.html` 内联 JavaScript 通过 JavaScriptCore 语法构造检查。
- 七个直接 fetch 的本地 JSON 存在且严格解析成功。
- 两份 shell 文件通过 `bash -n`。
- 实际重新运行 `demo/spacetime_intel_sim.py`。

模拟器结果：

| 项目 | 实测 |
|---|---:|
| FP64 异步抵消顺序漂移 | \(4.768\times10^{-7}\) |
| INT4 SuperAcc 顺序漂移 | 0 |
| INT4 SuperAcc 示例相对误差 | \(2.68\times10^{-14}\) |

400-step 模拟：

| 架构 | Pre | Adapt | Post | Physics | 模型总能量 nJ |
|---|---:|---:|---:|---:|---:|
| Legacy Taylor | 100.0% | 43.0% | 37.5% | 0.0% | 1,374.104 |
| Legacy FP64 Newton | 100.0% | 43.0% | 37.5% | 100.0% | 1,486.364 |
| INT4 + HBM | 100.0% | 62.3% | 75.0% | 100.0% | 264.024 |
| Future 3D INT4 | 100.0% | 62.3% | 75.0% | 100.0% | 8.358 |

对应模型中的能量比为 5.63× 和 177.84×。

这些数值属于指定参数和假设下的模拟器结果，不具备实际芯片功耗测量的证据等级。

## 10.4 Benchmark 与未变更层级

本轮确认：

- `benchmarks/` 下 45 份 Python 脚本进入全仓源码编译和 Git 对象校验。
- 与第四轮相比没有 benchmark Blob 变化。
- 全部 19 份 RTL、196 份原始数据、演示文件及既有测试未发生版本差异。
- 核心、HPC、系统、UCMC、推理、训练及实验性模块均纳入跟踪文件完整性和相应可执行测试检查。

本轮没有实际执行所有要求多卡 GPU、Domestic-Accel、外部权重、特定服务环境的 benchmark。没有重新生成这些硬件归档，也没有独立重测其中所有性能数字。

对应的历史性能结果只能保留原始归档的证据等级。

---

# 十一、非阻断观察

以下项目独立记录，没有增加前文 12 项 P1 的计数。

## N5-01　新增回归测试的覆盖声明超过实际覆盖

位置：

```text
tests/test_r4_gates.py:1
```

新增测试已经明显改善了回归防护，但仍缺少 Domestic-Accel 原始源码重放测试、实际生产加载入口的完整 logits 等价测试，以及本文多个广播与极值场景。

建议将经过验证的验收门数量和单元测试方法数量分别披露。

## N5-02　审计 README 中的硬件验证措辞需要保持时态准确

位置：

```text
docs/audit/README.md:12–13
```

当前第五轮条目为 In Progress，包含 live NVIDIA H20 和 Domestic-Accel 验证的工作描述。

本轮实际环境无法进行真实 H20 或 Domestic-Accel 执行。该条目在后续归档时应区分 CPU、源码重放及待实机验证状态。

## N5-03　Domestic-Accel 非二次幂 D 的 vendor Triton 编译支持需要实测

位置：

- `allint4/inference/backend_ops.py:1570–1580`
- `hardware/kernels/dom_accel_triton_ops.py:177–220`
- 同文件第 356 行及相关 `tl.arange` 调用。

当前 guard 允许 `D=96`。CPU 源码重放已经通过。

标准 Triton 中 `tl.arange` 的长度约束可能与此类直接使用 D 的表达方式冲突。由于本轮无法验证 Domestic-Accel vendor 编译器的实际支持范围，该项保留为 H-Pending，未计为确认 P1。

## N5-04　W4A16 通用回退仍有明显中间存储放大风险

位置：

- `allint4/ucmc/ucmc_clean_engine.py:345–354`
- `hardware/kernels/fused_triton_w4a16_w8a16.py:191–201`

本轮新增指数安全处理仍显式生成分组维度的 FP32 中间结果。

对于：

```text
M = 4096
N = 14336
K = 4096
group_size = 128
```

单个 `[M,N,K/group_size]` FP32 张量的理论大小为：

\[
4096\times14336\times32\times4
=
7\ {\rm GiB}
\]

多组指数调整、`torch.where` 及临时结果可能继续放大峰值。

本轮未在完整生产模型上实际施压至 OOM，因此将其保留为内存工程风险。

## N5-05　公开归档缺少独立原始回复摘要

当前仓库已能对归档本身进行 Git Blob 核对，但无法仅凭归档内容证明它与最初消息的逐字脱敏关系。

后续如需要公开签署 verbatim archival consistency，建议同时保存原始回复的独立摘要、明确的脱敏替换清单及脱敏后摘要。

---

# 十二、本机与专用硬件的证据边界

## 12.1 本轮实际完成

| 项目 | 证据等级 |
|---|---|
| HEAD、origin/main、tree、Git 清洁度 | A-CPU |
| 482 个跟踪文件独立 Blob 校验 | A-CPU |
| 11 个增量文件逐 hunk 重放 | A-CPU |
| 109 份 Python 源码编译 | A-CPU |
| 168 项单元测试 | A-CPU、A-HF，含只读适配 |
| 内存适配后的 smoke 主流程 | A-HF |
| 实际 Qwen3、Llama 模型前向 | A-HF |
| 真实 packed 模型转换、加载及 manifest 核算 | A-HF |
| 54 对 GQA decode logits | A-HF |
| 18 次非零 dropout 拒绝 | A-HF |
| 旧账本和新增 SWA 对照 | A-CPU |
| 19 份 RTL 综合 | A-SAT 工具实际执行 |
| 25 项 SAT | A-SAT |
| 四份 C++ 语法检查 | A-CPU |
| 205 份 JSON 双解析器检查 | A-CPU |
| 196 份归档及 manifest 校验 | A-CPU |
| Theorem S9 重新拟合 | A-CPU |
| 演示模拟器 | A-CPU |
| Domestic-Accel 312 组非零随机 QK/PV | B-Replay |
| CUDA Flash launcher 参数和 raw storage | B-Replay |
| CUDA DP4A 数组范围及公式 | C-Static、B-Replay |

## 12.2 NVIDIA H20 必须完成的实机复核

1. CUDA Flash raw、tail、sealed block 真实数据的逐通道输出差异。
2. `rd=2,6,10,14` 等非四对齐维度的 fallback 或正确 kernel 处理。
3. 非因果多 query 跨 32-token 边界的实际输出。
4. 只改变未来 V 极值时的历史因果输出稳定性。
5. DP4A、MMA、split-K、通用路径之间的切换。
6. Triton `M=4/5` 下的实际 FP16、BF16 权重展开及 accumulation。
7. 真实 HBM allocator、CUDA Graph、并发工作负载峰值。
8. 实际 TP/EP、通信、吞吐、P99、能耗与完整模型精度。

## 12.3 某国产 AI 芯片 必须完成的实机复核

1. vendor Triton 对目标 kernel 的实际编译。
2. `D=96` 等特殊形状约束。
3. RNE、非二次幂 scale、sealed bulk、RoPE 及 tail 的实际指令执行。
4. 312 组 CPU 源码重放用例的设备级对照。
5. 国产加速卡专有 SDK ABI 兼容性。
6. 真实 Domestic-Accel 集群上的并行、吞吐及功耗验证。

## 12.4 PDK 及真实生产环境必须完成的复核

- 标准单元库映射。
- STA、时钟约束、CDC 和复位结构的完整签核。
- SRAM macro 及真实存储时序。
- 物理布局布线、面积和功耗。
- 原生动态库重新构建及运行时 ABI。
- 真实文件系统持久性与跨进程崩溃恢复。

本轮没有获得这些环境，因而没有对相应结果签署硬件通过结论。

---

# 十三、第六轮不可豁免验收条件

下一轮至少应保留下列 12 道验收门。

| 门 | 对应 P1 | 最低验收标准 |
|---|---|---|
| G5-01 | R5-P1-01 | `649dfac` 真实 GDN 旧账本补齐 4.5 GiB，三个入口无错误 SAFE |
| G5-02 | R5-P1-02 | `d39ddf9` 旧账本的 16,372,800-token 例拒绝 SAFE，峰值舍入不确定性受控 |
| G5-03 | R5-P1-03 | 正负 `2^129` 分组抵消示例在两条 CPU 路径下返回零或明确拒绝 |
| G5-04 | R5-P1-04 | `2^125` 激活与 `1e-4` AWQ scale 组合不产生 NaN，零权重输出为零 |
| G5-05 | R5-P1-05 | BF16 `2^-131` 第一行不受第二行零权重分组极值影响 |
| G5-06 | R5-P1-06 | 所有合法 1D–4D mask 与显式展开等价，跨 batch/head 严格隔离 |
| G5-07 | R5-P1-07 | 非四对齐有效 rd 的 CUDA 路径无遗漏维度 |
| G5-08 | R5-P1-08 | `Tq=2,Tk=33` 普通非因果 query 正确使用各自的同块 raw K |
| G5-09 | R5-P1-09 | 未来 V 从 `-8` 变为 `-131072` 不影响任何历史因果位置 |
| G5-10 | R5-P1-10 | ColdCache 首次及续次前向后公开 storage 统计与真实去重驻留完全一致 |
| G5-11 | R5-P1-11 | 真实 Qwen3、Llama 全程四维 padding mask 变异隔离为零或明确安全拒绝 |
| G5-12 | R5-P1-12 | 普通多 query 不被错误识别为 GQA，同时保持 54/54 packed 模型等价和 18/18 dropout 拒绝 |

此外，下一轮应保持：

- 既有 168/168 单元测试。
- 新增针对上述反例的正式回归测试。
- 19/19 RTL 综合。
- 25/25 SAT。
- Domestic-Accel 312/312 完整随机重放。
- 196/196 归档及 MANIFEST 一致性。
- 全部跟踪文件 Blob 与目标不可变提交一致。
- 审稿前后工作区清洁。
- 明确区分 CPU、形式化、源码重放及硬件实测证据。

---

# 十四、最终签发

| 最终核定项目 | 结果 |
|---|---|
| 不可变目标 Commit | `94c9fa0466644ef8378278472fcc8b7c5dc07cbd` |
| 对照 Commit | `607d7c1e612ba66f5f2eeb5c1f7d70a306eabb1c` |
| HEAD 与本地 origin/main | 一致 |
| 工作区 | 干净 |
| Git Blob | 482/482 |
| 增量文件 | 11/11 |
| Python 编译 | 109/109 |
| 单元测试 | 168/168 |
| RTL 综合 | 19/19 |
| 形式化 SAT | 25/25 |
| JSON 双解析 | 205/205 |
| Archive MANIFEST | 196/196 |
| 真实 packed GQA logits | 54/54 |
| 非零 dropout 拒绝 | 18/18 |
| Domestic-Accel 随机完整源码重放 | 312/312 |
| 已确认 P0 | **0** |
| 本机直接实测 P1 | **9** |
| CUDA 分派与确定性源码 P1 | **3** |
| 必须修复 P1 总数 | **12** |
| GPU 实机签核 | H-Pending |
| PDK 签核 | H-Pending |
| 仓库修改 | **0** |

本提交已经具备比第四轮更完善的回归测试、更加准确的 KV 完整封块物理核算，以及经过大规模 CPU 源码重放验证的 Domestic-Accel 注意力修复。

但仍然存在错误的内存安全判定、有限输入产生 NaN、跨样本数值干扰、广播掩码语义不一致、CUDA 封块索引错误、冷缓存长期物理漏计及真实模型被遮蔽 token 泄漏。

这些问题中有多项可以在普通 CPU 上直接复现，无须等待专用硬件即可确定其阻断性质。

依据本轮指定的零 P0、零 P1 签发标准，当前提交不满足 ACCEPT 条件。

---

# 最终裁决：REJECT

**Commit `94c9fa0466644ef8378278472fcc8b7c5dc07cbd`**

**0 个已确认 P0，12 个必须修复 P1。**

第五轮独立终局审稿结束。仓库保持只读，最终 Git 工作区检查干净。