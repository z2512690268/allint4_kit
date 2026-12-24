# AllINT4 Kit 第七轮独立全仓终局审计报告

**Round 7 Independent Full-Repository Verification**

| 审计属性 | 本轮记录 |
|---|---|
| 目标仓库 | `allint4_kit` |
| 目标 Commit | `175d19ce5adda1865b40b8dce92063b7e224f749` |
| 对照 Commit | `be495fb724083017e305861e187ded87e94cde3c` |
| 目标 Git Tree | `841240992663be3d61cf668ba78c5bb93137f2b2` |
| 审计日期 | 2026-12-23 |
| 审计模式 | 单一独立审稿人、只读沙盒、离线验证、连续上下文 |
| 已确认 P0 | **0** |
| 必须修复 P1 | **15** |
| 全量单元及脚本测试 | **188/188 PASS** |
| 真实 packed GQA，AllINT4DynamicCache | **54/54 PASS** |
| 真实 packed GQA，DynamicCache | **18/18 PASS** |
| 非零 dropout 拒绝 | **18/18 PASS** |
| Domestic-Accel 随机完整源码重放 | **312/312 PASS** |
| RTL 综合 | **19/19 文件，42 个模块** |
| Yosys SAT | **25/25 PASS** |
| 严格 JSON 双解析 | **205/205 PASS** |
| 原始数据 MANIFEST | **196/196 PASS** |
| Git Blob 首尾完整性 | **486/486 PASS，首尾一致** |
| 最终裁决 | **REJECT** |

---

# 一、终局裁决

# **REJECT**

提交 `175d19ce5adda1865b40b8dce92063b7e224f749` 不满足全仓无保留终局 ACCEPT 条件。

本轮确认了大量实质性修复。特别是：

- 第六轮最小五分组抵消反例已经能在两条 CPU 实现上精确恢复有限残余。
- 有限 bias 跨越 FP32 中间溢出的原始反例已经修复。
- 原始 FP16 Hadamard 全 8192 激活反例已经修复。
- 原始显式 causal 广播 mask 反例已经修复。
- CUDA Flash 两个动态库入口已经具有独立的版本标识、源码散列及运行时 ABI 检查。
- 原始 ColdCache 共享二维 padding mask 泄漏反例已经修复。
- 上轮失败的标准 Transformers `DynamicCache` 真实模型 GQA 对照已经全部通过。
- 新增 11 个 `test_r6_gates.py` 回归测试全部通过。
- RTL 的结构综合及原有 25 项形式化性质继续通过。

但是，在扩展输入域、改变缓存构造方式、改变同批其他样本、直接调用底层 fused 入口、连续加载不同模型，以及核对 CUDA 不同执行分支后，仍确认了 **15 项必须修复的 P1**。

其中：

- **8 项具有 A-CPU 或 A-HF 直接执行证据。**
- **7 项具有 B-Replay 或 C-Static 确定性分派、算法或地址计算证据，实际 GPU 数值与运行时行为仍为 H-Pending。**

即使完全排除后一组，直接在本机执行确认的问题也已经足以独立决定 REJECT。

## 1.1 必须修复问题总表

| 编号 | 缺陷概要 | 主要证据 | 裁决 |
|---|---|---|---|
| R7-P1-01 | Auto-KV 独立检查器仍接受非法容量账本和矛盾工作负载参数，能够签发虚假 SAFE | A-CPU | 必修 |
| R7-P1-02 | Hadamard 快速路径在识别抵消之前丢失有效信号，零权重通道使输出从 1 变为 0 | A-CPU | 必修 |
| R7-P1-03 | 独立 Triton fused 入口未对乘积与累加范围实施联合保护，有限结果仍可变为 NaN/Inf | B-Replay | 必修 |
| R7-P1-04 | Triton 与精确回退仍按整个 batch 选择，改变无关样本可改变当前样本输出 | B-Replay | 必修 |
| R7-P1-05 | FP16 AWQ 激活及 W4A16 GEMM scale 下溢，非零线性映射被静默清零 | B-Replay | 必修 |
| R7-P1-06 | `Tq > Tk` 时显式 causal mask 仍存在未来位置干扰 | A-CPU | 必修 |
| R7-P1-07 | 自定义 mask 下同一物理 KV 缓存重复读取不幂等，raw 清理后静默改变数值 | A-CPU | 必修 |
| R7-P1-08 | 已可信标记的 GQA 在一次性多 token 更新的 Proxy 上仍被错误解释 | A-CPU / A-HF | 必修 |
| R7-P1-09 | KVProxy 对 batch/head 等不支持的切片静默返回原对象，产生错误注意力结果 | A-CPU | 必修 |
| R7-P1-10 | ColdCache masked 均值计算存在跨样本分支污染、有限值溢出及异常后半提交状态 | A-CPU / A-HF | 必修 |
| R7-P1-11 | `run.load_packed_model()` 全局覆盖 SDPA，加载第二个模型改变第一个模型的 logits | A-HF | 必修 |
| R7-P1-12 | CUDA Flash launcher 未验证完整的 Q/K/V 物理维度契约 | B-Replay / C-Static | 必修 |
| R7-P1-13 | CUDA 全局 mask 分派切换不同 sealed QK 数值公式，未来 mask 仍可改变历史查询 | B-Replay / C-Static | 必修 |
| R7-P1-14 | CUDA split-K 与非 split-K 的 P 量化依赖不同 running maximum，破坏严格 prefill/decode 等价 | B-Replay / C-Static | 必修 |
| R7-P1-15 | CUDA MMA raw-V 使用有限 `±1e30` 极值哨兵，超出该范围的有限输入与 DP4A 分歧 | B-Replay / C-Static | 必修 |

本报告对相同根因引起的多个反例合并计数。例如，独立 Triton 入口的五分组 NaN 与 bias 前溢出统一计入 R7-P1-03。

---

# 二、七轮审计演进

历史轮次记录来自本提交中的 `docs/audit/` 归档。本轮结果来自本次重新执行。

| 轮次 | 不可变目标 | P0 | P1 | 裁决 | 重要进展 |
|---|---|---:|---:|---|---|
| R1 | `649dfac` | 1 | 15 | REJECT | 首轮全仓数学、系统、RTL、归档一致性审计 |
| R2 | `795b497` | 1 | 11 | REJECT | 物理缓存、真实 Transformers、RTL 极值与握手复核 |
| R3 | `573556c` | 0 | 13 | REJECT | Cluster 原子背压闭环，25 项 SAT 通过 |
| R4 | `607d7c1` | 0 | 11 | REJECT | 扩展 Auto-KV、AWQ、mask、Flash、ColdCache |
| R5 | `94c9fa0` | 0 | 12 | REJECT | 168 项测试、312 项 Domestic-Accel 重放及真实 packed GQA |
| R6 | `be495fb` | 0 | 11 | REJECT | 177 项测试及 12 道 R5 原始反例闭环 |
| **R7** | **`175d19c`** | **0** | **15** | **REJECT** | **188 项测试、72 对真实 GQA logits、25 项 SAT，扩展输入域仍发现阻断项** |

不同轮次的缺陷计数不能直接解释为仓库质量的单调变化。本轮扩大了数值参考域、独立 kernel 调用、缓存生命周期、不同 checkpoint 共存和 GPU 分派路径的复核范围。

---

# 三、环境、方法与证据等级

## 3.1 实际执行环境

| 项目 | 实际环境 |
|---|---|
| 主机 | macOS 27.0.1，ARM64 |
| 系统 Python | Python 3.9.6 工具环境 |
| 主审计 Python | Python 3.12.16 |
| PyTorch | 2.9.1 |
| NumPy | 2.5.5 |
| Transformers | **5.27.1** |
| ANN SIMD | ARM64_NEON_SDOT |
| Yosys | YoWASP Yosys 0.72，Git `fef57373c` |
| C++ | Apple Clang 21.0.0 |
| JavaScript | JavaScriptCore `jsc` |
| NVIDIA CUDA | 不可用 |
| Domestic-Accel DomAccel 硬件及 SDK | 不可用 |
| ASIC PDK | 不可用 |

## 3.2 证据分类

| 等级 | 定义 |
|---|---|
| **A-CPU** | 在目标提交上直接执行实际 Python、PyTorch、NumPy、CPU 原生接口或本地工具 |
| **A-HF** | 真实 Transformers 5.27.1 模型构造、前向、缓存、物理转换和加载 |
| **A-SAT** | 实际 Yosys 综合与 SAT 求解器在明确前提下完成性质证明 |
| **B-Replay** | 执行提取的实际 kernel 算式、CPU 指令语义适配，或捕获真实 Python launcher 分派 |
| **C-Static** | 可以由源代码、类型、索引范围和接口契约直接确定的性质 |
| **H-Pending** | 必须在 H20、Domestic-Accel、实际操作系统存储环境或 PDK 完成的实机签核 |

## 3.3 只读执行约束

审计执行环境始终包含：

```bash
export GIT_OPTIONAL_LOCKS=0
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export ALLINT4_DISABLE_CPP_EXT=1
export TOKENIZERS_PARALLELISM=false
```

本轮未创建、修改或删除仓库文件，未执行 Git 切换、提交、拉取、重置或清理操作，未启动其他审稿代理。

沙盒不存在可写临时目录。为完成测试，采用以下内存适配：

1. 将 Torch 导入过程中需要生成的临时 Python 模块放入内存模块表。
2. 将单元测试中的临时目录、文件内容、rename、replace 和锁操作映射到内存对象及线程锁。
3. 对 smoke 中的模型、tokenizer 和 safetensors 使用内存序列化与反序列化。
4. 将 CLI 子进程边界映射为同进程独立入口执行。
5. Yosys 使用只读预开放目录，通过标准输入传递形式化脚本及额外 harness。
6. 对 Triton 源码重放适配 program ID、指针、masked load/store、bitcast、整数位运算和 dot 语义。

这些适配保留了实际被测模型与算法计算，同时存在明确证据边界：

- 未验证真实文件系统的断电持久性、目录 `fsync` 或内核 `flock`。
- 未重新构建 CPU 动态库。实际使用本机已有被 Git 忽略的原生库。
- 未执行 GPU kernel 编译、PTX 调度、GPU 数值或设备并发测试。
- 未对生产模型权重进行网络下载。

---

# 四、Git 基线、不可变性与全仓完整性

## 4.1 起始与结束核验

两次分别执行了：

```bash
git rev-parse HEAD origin/main 'HEAD^{tree}'
git status --porcelain -uall
git diff --check
git diff --cached --check
git fsck --full --no-dangling
```

| 检查项 | 审计开始 | 审计结束 |
|---|---|---|
| HEAD | `175d19ce5adda1865b40b8dce92063b7e224f749` | 相同 |
| 本地 `origin/main` | `175d19ce5adda1865b40b8dce92063b7e224f749` | 相同 |
| HEAD Tree | `841240992663be3d61cf668ba78c5bb93137f2b2` | 相同 |
| 跟踪文件 | 486 | 486 |
| 工作区 Blob 一致 | 486/486 | 486/486 |
| `status --porcelain` | 空 | 空 |
| `git fsck` | PASS | PASS |
| 工作树及索引 whitespace 检查 | PASS | PASS |

对照提交为：

```text
be495fb724083017e305861e187ded87e94cde3c
```

其 Git Tree 为：

```text
e81f01b16578a0c77bcc151c20c1adaa2fbf2971
```

`origin/main` 核验针对本机已有远端跟踪引用。由于离线只读约束，本轮没有执行远端 fetch 或在线查询。

## 4.2 全部 486 个跟踪文件的 Blob 验证

独立按 Git Blob 编码规则重新计算文件内容对象 ID。

复现方法：

```python
import hashlib
import os
import pathlib
import subprocess

def git(*args):
    return subprocess.check_output(["git", *args])

rows = git("ls-tree", "-rz", "HEAD").split(b"\0")[:-1]

for row in rows:
    meta, name = row.split(b"\t", 1)
    mode, kind, expected = meta.split()

    data = pathlib.Path(os.fsdecode(name)).read_bytes()
    actual = hashlib.sha1(
        b"blob %d\0" % len(data) + data
    ).hexdigest().encode()

    assert kind == b"blob"
    assert actual == expected, name

print(len(rows))
```

实测：

```text
486
```

仓库文件分类：

| 类型 | 数量 |
|---|---:|
| JSON | 205 |
| Python | 111 |
| Markdown | 79 |
| MP3 | 46 |
| Verilog | 19 |
| CUDA | 11 |
| C++ | 6 |
| Shell | 2 |
| PDF | 2 |
| TXT | 2 |
| HTML | 1 |
| 无扩展名 | 2 |
| **合计** | **486** |

## 4.3 全部变更文件

```text
10 files changed, 4336 insertions(+), 337 deletions(-)
```

本轮还从上一提交的文件内容出发，逐个解析 unified diff hunk，在内存中重建全部 10 个目标文件，并对照当前 Blob 完成字节比较。

| 变更文件 | 新增 | 删除 | 重建 |
|---|---:|---:|---|
| `allint4/inference/backend_ops.py` | 102 | 12 | PASS |
| `allint4/inference/kv_cache.py` | 66 | 24 | PASS |
| `allint4/ucmc/auto_kv_budget.py` | 104 | 27 | PASS |
| `allint4/ucmc/ucmc_clean_engine.py` | 326 | 100 | PASS |
| `docs/audit/R6_be495fb_REJECT.md` | 2886 | 0 | PASS |
| `docs/audit/README.md` | 2 | 1 | PASS |
| `hardware/kernels/cuda_flash_decode_u8_kv.cu` | 4 | 0 | PASS |
| `hardware/kernels/cuda_flash_prefill_u8_kv.cu` | 241 | 80 | PASS |
| `hardware/kernels/fused_triton_w4a16_w8a16.py` | 268 | 93 | PASS |
| `tests/test_r6_gates.py` | 337 | 0 | PASS |

RTL、原始归档数据、既有 benchmark、演示页及模拟器均未发生目标提交间的内容变更。

**Git 基线及工作区完整性验收通过。**

---

# 五、全量测试与真实 Transformers 验证

## 5.1 全量测试结果

实际执行 `unittest` discovery，并补充两个具有脚本式入口的测试文件。

| 测试文件 | 用例数 | 结果 |
|---|---:|---|
| `tests/test_precision_type_checker.py` | 35 | PASS |
| `tests/test_ucmc_silicon.py` | 16 | PASS |
| `tests/test_bitplane_vr.py` | 15 | PASS |
| `tests/test_auto_bootstrap.py` | 14 | PASS |
| `tests/test_allint4_hpc.py` | 11 | PASS |
| `tests/test_r6_gates.py` | 11 | PASS |
| `tests/test_v22_training_and_ucmc.py` | 11 | PASS |
| `tests/test_r4_gates.py` | 9 | PASS |
| `tests/test_r5_gates.py` | 9 | PASS |
| `tests/test_bitplane_and_q32.py` | 8 | PASS |
| `tests/test_bitplane_dma.py` | 7 | PASS |
| `tests/test_bitplane_comm.py` | 6 | PASS |
| `tests/test_core.py` | 6 | PASS |
| `tests/test_zerofloat_zkml.py` | 6 | PASS |
| `tests/test_core_5tracks.py` | 5 | PASS |
| **unittest 合计** | **169** | **PASS** |
| `tests/test_bitplane_ann.py` | 12 | PASS |
| `tests/test_bitplane_3dgs.py` | 7 | PASS |
| **全量合计** | **188** | **PASS** |

实际执行摘要：

```text
Ran 169 tests in 24.503s
OK

failures = 0
errors   = 0
skipped  = 0

ANN script tests   = 12/12
3DGS script tests  = 7/7
```

需要注明，部分用例内部具有 CUDA 可用性判断，并打印了无 GPU 的跳过信息。这些判断没有被 unittest 记为 decorator-level skip，因此 `skipped=0` 不能理解为所有 GPU 子分支都已执行。

附加确认：

- Radix-16 全码点无损相关验证通过。
- Q32 CPU 多 batch、TP 模拟结果通过。
- Epoch-RCU 25 个定向交错及并发压力通过。
- BitPlane-FS 代际提交及 HF 崩溃注入在内存适配下通过。
- ANN 原生接口形状、非法输入及极值测试通过。
- OrthFisher FP32/BF16 状态加载后 persistent floating state tensor 数为 0。

OrthFisher 的实际测试输出：

```text
float_state_tensors = 0
compression         = 3.94x
tiny-grad 20-step relative diff = 3.37e-03
NS kappa            = 20.0 -> 10.5
```

## 5.2 `tests/smoke_cpu.py`

使用原 smoke 构造的两层随机 Llama，实际执行 converter、packed runner、sandbox 和 verifier。

```text
Model       source
Device      cpu
d_RoPE      16
banned      0/0
```

| Verify Gate | 实测 |
|---|---|
| Gate 1 Sandbox | `banned_gemm=0, banned_sdpa=0` |
| Gate 2 Causal | `rev17=0.00e+00, rev32=0.00e+00` |
| Gate 3 Cache | `pos31=0.00e+00, pos35=0.00e+00` |
| Gate 5 Gen | 完成 16 tokens 生成 |

Gate 1 报告的整数矩阵调用数为 2302。

**内存适配 CPU smoke 通过。**

## 5.3 真实物理打包模型

除 smoke 模型外，构造真实 Transformers 5.27.1 的：

- `Qwen3ForCausalLM`
- `LlamaForCausalLM`

两类模型均使用：

```python
vocab_size = 128
hidden_size = 128
intermediate_size = 256
num_hidden_layers = 2
num_attention_heads = 4
num_key_value_heads = 2
head_dim = 32, 64, 128, 256
```

通过实际 `convert.py` 入口完成物理打包，经 `run.load_packed_model()` 加载，再通过物理缓存验证完整封块并清除多余 raw 引用。

| D | rd | 实测每头每封块字节 | manifest 字节 | 实测 bits/scalar |
|---:|---:|---:|---:|---:|
| 32 | 16 | 1,552 | 1,552 | 6.0625000 |
| 64 | 16 | 2,736 | 2,736 | 5.3437500 |
| 128 | 16 | 5,104 | 5,104 | 4.9843750 |
| 256 | 16 | 9,840 | 9,840 | 4.8046875 |

8 个显式维度模型与 1 个 smoke 模型均满足存储核算一致性。

## 5.4 72 对生产入口 GQA logits

对每个模型分别执行：

```text
prefill = 31, 32, 33, 63, 64, 65
decode token = 91
```

比较无掩码与四维全开布尔掩码的 logits。

| 模型 | D | AllINT4DynamicCache | DynamicCache |
|---|---:|---:|---:|
| Smoke Llama | 128 | 6/6 | 6/6 |
| Qwen3 | 32 | 6/6 | 6/6 |
| Qwen3 | 64 | 6/6 | — |
| Qwen3 | 128 | 6/6 | — |
| Qwen3 | 256 | 6/6 | — |
| Llama | 32 | 6/6 | 6/6 |
| Llama | 64 | 6/6 | — |
| Llama | 128 | 6/6 | — |
| Llama | 256 | 6/6 | — |
| **合计** | | **54/54** | **18/18** |

两类缓存所有上述对照均满足：

\[
\max |\mathrm{logits}_{\mathrm{unmasked}}
-\mathrm{logits}_{\mathrm{open}}|=0
\]

另外完成：

| 项目 | 结果 |
|---|---:|
| Dense 非零 dropout 拒绝 | 9/9 |
| Proxy 非零 dropout 拒绝 | 9/9 |
| 真实 `pack_gqa`，四种 mask 广播秩与多组 head 数 | 24/24 |
| 随机 portable prefill/cache，7 个长度 × 4 种 scale | 28/28 |

**第六轮生产 DynamicCache 的 6/18 原始失败已闭环。**

额外发现的 Proxy 生命周期、切片及多模型共存问题见 R7-P1-08、09、11。

---

# 六、全 19 份 RTL 综合与 25 项 SAT

## 6.1 RTL 综合

实跑 Yosys 流程：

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
| **合计** | **19** | **PASS** |

Yosys 实际统计：

```text
Yosys 0.72
Git revision fef57373c

Modules     42
Warnings    19 unique, 45 total
Time        99.72 s
Log hash    7f76b55bc3
```

本轮展开并排序了 Verilog 文件路径后执行综合。日志散列是本轮运行对应的日志标识。

`check -assert` 未发现导致综合失败的结构问题。

## 6.2 Cluster4 与 FIFO 的十项 SAT

目标：

```text
hardware/rtl_int4_datapath/cluster4_i4c_pipe4_arb4_sh7.v
```

实际从原始 RTL 构造内存 harness，加入计数、ring、payload 转移及接受性质。原始逻辑未被修改。

| 编号 | 性质 | 约束范围 | 结果 |
|---|---|---|---|
| C01 | 全局接受方程、one-hot grant、有效 grant | 任意当前输入 | SUCCESS |
| C02 | `stall_out ⇒ push_ok == 0` | 任意当前状态 | SUCCESS |
| C03 | FIFO 计数合法性及增减守恒 | 2 拍 | SUCCESS |
| C04 | 连续四拍背压后必解除 | 5 拍，初始 occupancy 合法 | SUCCESS |
| C05 | 四 FIFO 全满且请求持续保持时，第 5 拍同时接受 | 5 拍 | SUCCESS |
| C06 | reset 后计数、指针及 skid payload 清零 | 2 拍 | SUCCESS |
| C07 | 不覆盖未读槽位，grant 正确选择队头 | 合法 ring 状态 | SUCCESS |
| C08 | 全部 16 个槽位、指针、计数转移 | 2 拍 | SUCCESS |
| C09 | 两笔定向事务最终累计 136 | 11 拍 | SUCCESS |
| C10 | 四路各六笔定向事务最终累计 552 | 37 拍 | SUCCESS |

关键不变量：

\[
0\leq cnt_i\leq4
\]

\[
wr_i=(rd_i+cnt_i)\bmod4
\]

\[
cnt_i'=cnt_i+push_i-grant_i
\]

每个槽位验证的 payload 为：

\[
\{d[22:0],mx[3:0],mw[3:0],sh[6:0]\}
\]

共 38 bits，16 个槽位。

代表性 SAT 命令：

```yosys
sat -verify -seq 1 \
    -set stall_out 1 \
    -prove push_ok 0
```

```yosys
sat -verify -seq 5 \
    -set rst_n 1 \
    -set-at 1 legal 1 \
    -set-at 1 fifo_full 15 \
    -set grp_done 15 \
    -prove-skip 4 \
    -prove stall_out 0 \
    -prove push_ok 15
```

两笔定向轨迹采用有效 mantissa 8、9，`mw=8`，`d=1`：

\[
8(8+9)=136
\]

六笔轨迹：

\[
8(9+10+11+12+13+14)=552
\]

实际最大一项求解规模：

```text
4,077,060 variables
11,528,180 clauses
```

汇总：

```text
SAT SUCCESS  10
SAT FAIL      0
Log hash      e662bd8a4d
Time          21.43 s
```

第六轮之前的 FIFO P0 没有在本轮复现。

## 6.3 E8M0、Q32、H128 的十五项 SAT

| 编号 | 性质 | 结果 |
|---|---|---|
| E01 | 原始 step 子电路与独立 520-bit 宽移位及 clip 参考等价 | SUCCESS |
| E02 | 次正规原反例 `w_out=744`，seed 自由 | SUCCESS |
| E03 | 标准向量 `w_out=-24`，seed 自由 | SUCCESS |
| E04 | seed 0，负 mantissa carry | SUCCESS |
| E05 | seed 0，正 mantissa carry | SUCCESS |
| E06 | seed 0，unsigned v carry | SUCCESS |
| E07 | seed 0，次正规半量 | SUCCESS |
| E08 | seed 65535，负 mantissa 另一分支 | SUCCESS |
| E09 | seed 65535，正 mantissa 另一分支 | SUCCESS |
| E10 | seed 65535，unsigned v 另一分支 | SUCCESS |
| E11 | seed 65535，次正规半量另一分支 | SUCCESS |
| Q01 | 过载发生后 `ood_flag` 保持至第 7 拍 | SUCCESS |
| Q02 | 任意已置位状态下一拍仍置位 | SUCCESS |
| Q03 | reset 清除 sticky OOD | SUCCESS |
| H01 | H128 全 32767 输入的第一个输出及无溢出 | SUCCESS |

E8M0 定向向量结果：

| seed | 输入类别 | `w_out` | `m_q_out` | `m_exp_out` | `v_q_out` | `v_exp_out` |
|---|---|---:|---:|---:|---:|---:|
| 自由 | 次正规原反例 | 744 | 1 | −126 | 16 | −126 |
| 自由 | 标准向量 | −24 | 64 | 0 | 128 | −1 |
| 0 | 负 carry | 1024 | −64 | 0 | 255 | −2 |
| 0 | 正 carry | −1024 | 64 | 0 | 255 | −2 |
| 0 | unsigned v carry | −254 | 127 | −2 | 128 | 0 |
| 0 | 次正规半量 | 0 | 1 | −126 | 192 | −2 |
| 65535 | 负另一分支 | 1024 | −127 | −1 | 255 | −2 |
| 65535 | 正另一分支 | −1024 | 127 | −1 | 255 | −2 |
| 65535 | unsigned v 另一分支 | −508 | 127 | −2 | 255 | −1 |
| 65535 | 次正规另一分支 | 0 | 0 | −126 | 192 | −2 |

H128 复证：

```yosys
read_verilog hardware/rtl_ucmc_npu/ucmc_h128_butterfly.v
prep -top ucmc_h128_butterfly -flatten
memory_map
async2sync
opt

sat -verify -seq 136 \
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

最大求解规模：

```text
7,006,118 variables
19,056,172 clauses
```

实测：

```text
SAT SUCCESS  15
SAT FAIL      0
Log hash      049f416049
Time          19.11 s
```

## 6.4 独立 Fraction 算术差分

实际执行：

```bash
python3 hardware/rtl_int4_datapath/testbench_fraction_diff.py
```

| 项目 | 实测 |
|---|---:|
| DefCorr 穷举 | 65,536，错误 0 |
| Composable PE | 2,000，错误 0 |
| Q32 随机向量 | 20,000 |
| Exact 域 | 6,654 |
| OOD 捕获 | 13,346 |
| Q32 mismatch | **0** |

## 6.5 形式化证据边界

**19/19 综合及 25/25 SAT 通过。**

这些证明覆盖上述明确列出的性质和状态前提。没有从中推导以下结论：

- 全部 RTL 对任意周期、任意环境的无限时域正确性。
- 所有 DMA CDC 时序及全部异步组合的形式化闭环。
- 本轮重新完成第三轮归档中的 161,440-bit 全门级差分。
- 工艺映射、STA、功耗、面积、布线、DRC 或芯片量产签核。

---

# 七、第六轮 G6-01 至 G6-11 逐项闭环复核

| 验收门 | 原始定向反例 | 扩展检查 | 本轮结论 |
|---|---|---|---|
| G6-01 | 零、负、NaN、Inf KV 成本及非法 solver ceiling 均拒绝 | checker 对矛盾账本和非法工作负载仍有旁路 | **部分闭环，R7-01** |
| G6-02 | CPU 五组精确抵消恢复 5 | 独立 Triton 调用仍可 NaN | **部分闭环，R7-03** |
| G6-03 | FP32/BF16 bias 后有限结果正确 | 重分配激活和权重指数后，独立 Triton 入口提前溢出 | **部分闭环，R7-03** |
| G6-04 | 原始非旋转零权重极值通道通过 | Hadamard 快速路径仍可丢失单位点积 | **部分闭环，R7-02** |
| G6-05 | 两条 CPU 实现原始 batch 反例通过 | CUDA 路径全局选择导致跨样本输出变化 | **部分闭环，R7-04** |
| G6-06 | FP16 全 8192、零权重、M=4/5 通过 | AWQ 及 GEMM scale 存在反向下溢 | **原例闭环，R7-05 仍阻断** |
| G6-07 | T=35/36/63，1D–4D 显式 causal 全通过 | 负 past offset、物理缓存重复读及 CUDA 路由存在问题 | **部分闭环，R7-06/07/13** |
| G6-08 | MMA raw QK 已统一两子空间和 post-dot scale | split-K PV、极端 raw-V、不同后端 sealed-QK 仍有数值分歧 | **原始 QK 修复，端到端未闭环** |
| G6-09 | ABI v2、源码散列、旧库拒绝及重建分派通过 | 实机动态链接待核验 | **本机闭环** |
| G6-10 | 真实 Qwen3/Llama 共享 2D mask 原例通过 | batch 内其他样本可改变本样本冷归档，masked sum 可溢出 | **部分闭环，R7-10** |
| G6-11 | 真实 DynamicCache 18/18，AllINT4 54/54 | 一次性更新 Proxy、切片及多模型共存仍不安全 | **部分闭环，R7-08/09/11** |

## 7.1 G6-01 历史账本与 SWA

通过 `git show` 在内存中加载 `auto_kv_budget.py` 的全部 12 个历史版本：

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
175d19c
```

分别运行历史 GDN 与 MLA 原始反例。

| 项目 | 结果 |
|---|---|
| GDN 256 请求 × 6144，pool | 12/12 OOM_RISK |
| GDN 256 请求 × 6144，concurrent | 12/12 OOM_RISK |
| GDN 显式 `[6144]*256` | 12/12 OOM_RISK |
| MLA 16,372,800 tokens | 11 个 OOM_RISK，最早版本 UNVERIFIED |
| MLA `[131072]*124+[119872]` | 11 个 OOM_RISK，最早版本 UNVERIFIED |
| 新增随机 SWA 账本检查 | 1,000/1,000 PASS |

当前直接 CLI 复验：

```bash
python3 allint4/ucmc/auto_kv_budget.py \
  --preset mla_moe_600b \
  --hbm-gib 80 \
  --tp 1 \
  --weight-gib 20 \
  --max-running-reqs 192 \
  --kv-dtype-bytes 0 \
  --check-tokens 20000000
```

正确拒绝：

```text
ValueError: Invalid kv_dtype_bytes (must be > 0.0): 0.0
```

合法 `kv_dtype_bytes=1` 对相同请求给出：

```text
projected_peak_gib = 84.894
verdict = OOM_RISK
```

## 7.2 G6-02 至 G6-06 的正向复验

对五个分组同时排列激活和对应权重，避免改变原始线性映射。

| 权重指数 | 排列数 | CleanEngine CPU | 独立 fused CPU |
|---:|---:|---:|---:|
| 0 | 120 | 120/120 | 120/120 |
| 50 | 120 | 120/120 | 120/120 |
| 100 | 120 | 120/120 | 120/120 |

**720 次输出均精确等于 5。**

原 bias 极值反例：

\[
2^{127}+7\cdot2^{125}-2^{127}
=7\cdot2^{125}
\]

FP32 和 BF16 两条 CPU 实现均输出：

```text
2.9774707105582116e+38
```

原同组单位点积反例均输出 `1.0`。

全 8192、零权重、Hadamard、FP16、M=4/5 原例均恢复为 0，未复现上轮的 NaN。

## 7.3 G6-07 广播 mask 正向扩展

本轮额外运行：

```text
B=2
Hq=4
Hk=2
D=32
T=35,36,63,65,257
```

四种 mask 形状：

```text
[T]
[1,T]
[Hq,1,T]
[B,Hq,1,T]
```

每种同时测试 bool 及 `0/-inf`，对照完整实体化四维掩码，并比较最后一个 key 的掩码变化对历史查询的影响。

**40/40 通过。**

## 7.4 G6-08 与 G6-09 CUDA 分派

实际捕获 Python launcher：

| 项目 | 结果 |
|---|---:|
| 31/32/33/63/64/65，dense/Proxy，causal/noncausal | 24/24 |
| 跨封块增量更新的 raw-K/raw-V 物理内容 | 9/9 |
| D=32/64/128 非四对齐偶数 rd 拒绝进入 Flash | 56/56 |
| 封块 `kb_min` 与 `v_min` FP32 内容 | 已核对 |
| ABI 缺失、旧版本、当前版本、过高版本 | 两个入口均通过定向检查 |

实际解析出的动态库文件名：

```text
liballint4_cuda_flash_u8_abi2_f32min_0466c19b5396.so
liballint4_cuda_flash_prefill_u8_abi2_f32min_sub2_b94346055f2c.so
```

运行时查询符号：

```text
allint4_flash_u8_abi_version
allint4_flash_prefill_u8_abi_version
```

两个当前版本均为 2。

上一轮的未版本化 FP16 旧库静默接受问题，本轮没有复现。

针对 G6-08 的原始不平衡 RoPE/Bulk 输入，本轮重算 raw QK：

| scale | 两子空间 score | 同一前缀 portable T=31 | portable T=32 |
|---|---:|---:|---:|
| 1 | 8.031280518 | 6.952148438 | 6.952148438 |
| \(32^{-1/2}\) | 1.419743229 | 0.845947266 | 0.845947266 |

源码的 MMA raw Q 已在量化前保留未缩放值，随后分别处理两个子空间并在点积重建后施加 `attn_scale`。

本项的实际 H20 kernel 执行仍待完成。

## 7.5 G6-10 ColdCache

真实 Qwen3、Llama，均使用：

```python
UCMCSurpriseColdCache(
    2,
    32,
    torch.device("cpu"),
    W_ctx=32,
    M_cold=16,
)
```

### 共享 mask 与 padding 隔离

对两个模型、T=48/64、七个 padding 位置及三种传递方式执行交叉验证。

覆盖了 sink、eviction 边界、冷归档候选区和近期 context。

三种方式：

- 全过程共享 `[1,T]`。
- prefill 共享、随后展开 `[B,T]`。
- 显式物理对齐的四维 mask。

对照显式绝对 `position_ids`，改变被屏蔽 token 的 ID。

**84/84 组合通过。**

### Resident storage

| 模型 | Prefill | Prefill 后 | Decode 1 | Decode 2 |
|---|---:|---:|---:|---:|
| Qwen3 | 64 | 45,184 | 45,184 | 45,184 |
| Qwen3 | 512 | 45,184 | 45,184 | 45,184 |
| Qwen3 | 1024 | 45,184 | 45,184 | 45,184 |
| Llama | 64 | 45,184 | 45,184 | 45,184 |
| Llama | 512 | 45,184 | 45,184 | 45,184 |
| Llama | 1024 | 45,184 | 45,184 | 45,184 |

独立遍历缓存对象中的 Tensor，以底层 storage 地址去重。

18/18 满足：

\[
\operatorname{total\_cache\_bytes}()
=\operatorname{resident\_tensor\_storage\_bytes}
=45184
\]

该度量不包含 Python list、dict、整数对象、allocator 空闲块和运行时临时 workspace。

---

# 八、Domestic-Accel 随机完整源码重放

目标：

```text
hardware/kernels/dom_accel_triton_ops.py
```

通过 AST 提取实际 kernel 函数和生产 decode 实现，在 CPU 上适配 Triton 基本指令语义。

覆盖：

```text
_get_buf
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
_dom_accel_tail_qkt_k
_dom_accel_tail_pv_k
resolve_dom_accel_decode_k_plan
_triton_dom_accel_u8_kv_decode_sdpa_impl
```

使用真实 `AllINT4KVLayer` 进行封块、尾块和 storage 组织。

固定：

```python
torch.manual_seed(795)
```

长度：

```text
2, 4, 16, 31, 32, 33, 34, 48, 63, 64, 65, 95, 129
```

Scale：

```text
D**-0.5
0.3
1.0
0.1234567
```

| D | rd | Hq | Hk | dtype | 通过数 | 最大绝对差 |
|---:|---:|---:|---:|---|---:|---:|
| 32 | 16 | 1 | 1 | FP32 | 52/52 | 0 |
| 64 | 0 | 1 | 1 | FP32 | 52/52 | 0 |
| 64 | 64 | 2 | 1 | FP32 | 52/52 | 0 |
| 128 | 16 | 4 | 2 | FP32 | 52/52 | 0 |
| 128 | 64 | 2 | 1 | BF16 | 52/52 | 0 |
| 96 | 16 | 1 | 1 | FP32 | 52/52 | 0 |
| **合计** | | | | | **312/312** | **0** |

额外的 RNE 半整数检查：

```text
511/511 PASS
```

因此，本轮确认 Domestic-Accel 对上述正常几何和数值范围的 QK、PV、raw-K、sealed-K、tail 以及 online-softmax 合并逻辑，与 portable 结果逐元素一致。

证据等级为 **B-Replay**。

Domestic-Accel 实际 DomAccel 编译、D=96 的供应商 Triton 支持、设备异步调度、跨 stream workspace 共享及性能仍为 H-Pending。

---

# 九、新发现及残留的 15 项必须修复 P1

以下复现脚本均以目标提交仓库根目录为工作目录。

通用导入：

```python
import math
import torch

from allint4.ucmc import auto_kv_budget as kv
from allint4.ucmc import ucmc_clean_engine as ce
from allint4.inference import backend_ops as bo
from allint4.inference.kv_cache import (
    AllINT4KVLayer,
    allint4_sdpa_dispatch,
)
import hardware.kernels.fused_triton_w4a16_w8a16 as ft

torch.set_grad_enabled(False)
torch.set_num_threads(1)

sd = bo.portable_blk32_e5m3_q2p2_sdpa
```

---

## R7-P1-01　Auto-KV 独立检查器仍可对非法账本及矛盾工作负载签发 SAFE

**证据等级：A-CPU**

**涉及文件**

- `allint4/ucmc/auto_kv_budget.py:465–476`
- `allint4/ucmc/auto_kv_budget.py:480–525`
- `allint4/ucmc/auto_kv_budget.py:531–588`
- `allint4/ucmc/auto_kv_budget.py:618–645`

### 反例 A　非法账本绕过物理 HBM 限制

```python
a = kv.compute_deterministic_kv_budget(
    80, 1,
    kv.FLAGSHIP_KV_SPECS["mla_moe_600b"],
    20 * kv.GIB,
    max_running_reqs=192,
)

mb = dict(a["memory_ledger_bytes"])
mb["hbm_bytes"] = 0
mb["safety_ceiling_bytes"] = 88 * kv.GIB

bad = dict(a, memory_ledger_bytes=mb)

r = kv.check_requested_kv_tokens(
    bad,
    18_000_000,
)

print(
    r["projected_peak_gib"],
    r["projected_static_gib"],
    r["verdict"],
)
```

实测：

```text
80.431 71.069 SAFE
```

账本顶层仍记录 80 GiB HBM，峰值为 80.431 GiB，独立检查器却签发 SAFE。

原因是 `hbm_bytes=0` 被接受，随后：

```python
eff_limit_bytes = (
    min(ceiling_bytes, hbm_bytes)
    if hbm_bytes > 0.0
    else ceiling_bytes
)
```

人为损坏的零值被解释为缺失物理容量信息，并恢复使用失真的 88 GiB ceiling。

### 反例 B　零请求数与正 token 数

```python
for n in (None, 0, 1):
    r = kv.check_requested_kv_tokens(
        a,
        16_000_000,
        num_requests=n,
    )
    print(
        n,
        r["scope"],
        r["allocation_mode"],
        r["projected_peak_gib"],
        r["verdict"],
    )
```

实测：

| num_requests | scope | 峰值 GiB | verdict |
|---|---|---:|---|
| None | pool_capacity_within_ledger_max_ctx | 75.968 | SAFE |
| 0 | workload_requests | 75.968 | SAFE |
| 1 | workload_requests | 98.669 | OOM_RISK |

`num_requests=0` 与正 token 数构成相互矛盾的实际 workload。当前代码却按 pool 计算，并将结果标为 workload SAFE。

### 反例 C　负并发参数被截断

```python
print(
    kv.check_concurrent_kv_workload(
        a, 131072, -1
    )["verdict"]
)
```

实测：

```text
SAFE
```

### 验收门 G7-01

1. 已存在的精确 `hbm_bytes` 必须严格正且有限。
2. 校验 ceiling、静态上限、HBM 和账本顶层范围的一致性。
3. 非法账本必须拒绝或标为未验证。
4. 正 token 数与零请求数的组合必须明确拒绝。
5. 负并发数、负 context、非整数长度必须在输入边界拒绝。
6. 保持全部合法历史账本与 1,000 组 SWA 正向用例。

---

## R7-P1-02　Hadamard 快速路径丢失有效单位点积

**证据等级：A-CPU**

**涉及文件**

- `allint4/ucmc/ucmc_clean_engine.py:373–414`
- `allint4/ucmc/ucmc_clean_engine.py:441–455`
- `allint4/ucmc/ucmc_clean_engine.py:575–591`

### 最小反例

```python
for dt in (torch.float32, torch.bfloat16):
    w = torch.nn.Linear(
        128, 1,
        bias=False,
        dtype=dt,
    )

    w.weight.zero_()
    w.weight[:, ::2] = 1

    f = ce.UCMCFusedInt4Linear(
        w,
        use_hadamard=True,
    )

    x = torch.zeros(1, 128, dtype=dt)
    x[0, 2] = 1

    print("base", f(x).item())

    x[0, 1] = 2.**26
    x[0, 3] = -(2.**26)

    print("changed", f(x).item())
    print("reference", w(x).item())
```

实测：

| dtype | 原输入 | 只修改零权重通道 | 原始 Linear |
|---|---:|---:|---:|
| FP32 | 1.0000005960 | **0** | 1 |
| BF16 | 1 | **0** | 1 |

该构造在物理打包之后：

```text
qweight 前五字节 = [255,136,136,136,136]
```

对应旋转域仅有前两个非零、相等的 INT4 权重。两个相关 Hadamard 分量在奇数输入通道上的贡献严格抵消。因此，通道 1、3 对量化后线性算子的有效权重同样为零。

继续改变无关激活幅度：

| 指数 | BF16 输出 |
|---:|---:|
| 26 | 0 |
| 30 | 0 |
| 39 | 0 |
| 40 | 1 |

### 根因

快速路径先执行：

```python
x_clean = (
    x_clean.reshape(M, G, gsize)
    @ hadamard_H.float()
).reshape(M, K)
```

然后才计算：

```python
abs_bound = (
    x_clean.abs()
    @ w_clean.abs().t()
)
```

有效信号已经在第一次 FP32 旋转中丢失。旋转后 `abs_bound` 也可能等于 0，导致 `cell_cancel` 无法识别原始抵消。

指数达到 40 后，`row_x_bad` 将该样本送往整数精确路径，输出重新恢复。

### 验收门 G7-02

- 对 FP32/BF16，使用上述实际打包权重，保持改变零有效权重通道前后的输出一致。
- 覆盖 Hadamard 前抵消、AWQ 前抵消及 Hadamard 后抵消。
- 快速路径判定必须能够识别旋转前发生的有效位丢失。
- 保持无偏置、带 bias、不同 K 和不同分组数的正确性。

---

## R7-P1-03　独立 Triton fused 入口仍产生有限结果对应的 NaN/Inf

**证据等级：B-Replay / C-Static，H20 待实机确认**

**涉及文件**

- `hardware/kernels/fused_triton_w4a16_w8a16.py:58–88`
- `hardware/kernels/fused_triton_w4a16_w8a16.py:124–157`
- `hardware/kernels/fused_triton_w4a16_w8a16.py:464–499`
- `hardware/kernels/fused_triton_w4a16_w8a16.py:507–543`

本轮提取并执行了两个实际 Triton kernel 函数的源码主体，适配 `tl.load`、`tl.store`、grid、dtype conversion 及 FP32 dot 累加。

### 反例 A　五分组有限抵消

以下为供真实 CUDA 环境直接复核的最小输入。

```python
dt = torch.bfloat16

w = torch.nn.Linear(
    640, 1,
    bias=False,
    dtype=torch.float32,
)

w.weight.zero_()

for i in range(5):
    scale = 2.**100 if i < 4 else 1.
    w.weight[0, 128*i:128*i+2] = (
        torch.tensor([1., 7.]) * scale
    )

f = ce.UCMCFusedInt4Linear(
    w,
    use_hadamard=False,
).cuda()

a = 2.**60
b = a + 2.**37

for M in (4, 5):
    x = torch.zeros(
        M, 640,
        dtype=dt,
        device="cuda",
    )
    x[:, ::128] = torch.tensor(
        [a, b, -a, -b, 5.],
        dtype=dt,
        device="cuda",
    )

    print(f(x)[0])

    print(ft.fused_w4a16_linear(
        x, f.qweight, f.scales
    )[0])
```

CPU 实际源码重放结果：

| dtype | M | CleanEngine 包装入口 | 独立 fused 入口 |
|---|---:|---:|---:|
| FP32 | 4 | 5 | **NaN** |
| FP32 | 5 | 5 | 5 |
| BF16 | 4 | 5 | **NaN** |
| BF16 | 5 | 5 | **NaN** |

### 反例 B　有限 bias 恢复前的提前溢出

```python
dt = torch.bfloat16

w = torch.nn.Linear(
    128, 1,
    bias=True,
    dtype=dt,
)

w.weight.zero_()
w.weight[0, :2] = (
    torch.tensor([1., 7.]) * 2.**67
)
w.bias.fill_(-(2.**127))

f = ce.UCMCFusedInt4Linear(
    w,
    use_hadamard=False,
)

x = torch.zeros(4, 128, dtype=dt)
x[:, :2] = torch.tensor([
    2.**60,
    2.**58,
])
```

精确数学结果：

\[
2^{60}2^{67}
+7\cdot2^{58}2^{67}
-2^{127}
=7\cdot2^{125}
\]

实际重放：

| dtype | M | 包装入口 | 独立 fused |
|---|---:|---:|---:|
| FP32 | 4 | \(2.97747071\times10^{38}\) | **Inf** |
| BF16 | 4 | 同左 | **Inf** |
| BF16 | 5 | 同左 | **Inf** |

### 根因

直接入口的 guard 检查了单独的 `_eff_x_max` 和 `_s_max`，但没有联合约束：

\[
|x|\cdot |q|\cdot s
\]

以及组内累加、组间累加和 bias 加入之前的最大中间范围。

包装入口拥有更严格的外层 guard，不能自动覆盖独立底层 API。

### 验收门 G7-03

- 两个公开执行入口应用一致的数值安全条件。
- 同时检查乘积、中间归约、bias 与最终 dtype 的可表示范围。
- M=1、4、5、16、64 均验证有限抵消。
- 两组反例分别恢复 5 与 \(7\cdot2^{125}\)，或在任何破坏性计算前明确拒绝。
- H20 上额外核验真实 Triton 编译产生的指令行为。

---

## R7-P1-04　CUDA 执行路径选择仍造成跨样本污染

**证据等级：B-Replay / C-Static**

**涉及文件**

- `allint4/ucmc/ucmc_clean_engine.py:534–573`
- `hardware/kernels/fused_triton_w4a16_w8a16.py:78–86`
- `hardware/kernels/fused_triton_w4a16_w8a16.py:143–154`
- `hardware/kernels/fused_triton_w4a16_w8a16.py:471–499`

### 最小反例

```python
dt = torch.bfloat16

w = torch.nn.Linear(
    512, 1,
    bias=False,
    dtype=dt,
)

w.weight.fill_(1)
w.weight[:, 384:] = 0

f = ce.UCMCFusedInt4Linear(
    w,
    use_hadamard=False,
)

for M in (4, 5):
    x = torch.zeros(M, 512, dtype=dt)

    x[0, :384:128] = torch.tensor([
        2.**26,
        1.,
        -(2.**26),
    ])

    x2 = x.clone()
    x2[-1, 384] = 2.**48
```

第一个样本数学结果为：

\[
2^{26}+1-2^{26}=1
\]

改变的是最后一个样本中权重严格等于零的通道。

实际源码重放：

| dtype | M | `x` 第一个输出 | `x2` 第一个输出 |
|---|---:|---:|---:|
| FP32 | 4 | **0** | **1** |
| FP32 | 5 | 1 | 1 |
| BF16 | 4 | **0** | **1** |
| BF16 | 5 | **0** | **1** |

普通 CPU 路径的对应结果始终为 1。

### 根因

`UCMCFusedInt4Linear.forward` 仍通过全张量最大值决定整个 batch 是否进入 Triton。

一个无关样本的极端值改变了其他样本所使用的累加算法。

### 验收门 G7-04

必须同时验证以下不变量：

\[
f(x_0)=f([x_0,x_1])_0
\]

\[
f([x_0,x_1])_0
=f([x_0,x_1'])_0
\]

覆盖：

- FP32、BF16、FP16。
- M=4/5 的 GEMV/GEMM 边界。
- 不同输出通道的独立性。
- 含零权重、极值激活及确定性抵消的输入。

---

## R7-P1-05　FP16 下溢将非零线性映射静默清零

**证据等级：B-Replay / C-Static**

**涉及文件**

- `allint4/ucmc/ucmc_clean_engine.py:551–573`
- `hardware/kernels/fused_triton_w4a16_w8a16.py:130–150`
- `hardware/kernels/fused_triton_w4a16_w8a16.py:480–488`

### 反例 A　FP16 scale 下溢

```python
w = torch.nn.Linear(
    128, 1,
    bias=False,
    dtype=torch.float16,
)

w.weight.fill_(2.**-23)

f = ce.UCMCFusedInt4Linear(
    w,
    use_hadamard=False,
)

for M in (4, 5):
    x = torch.full(
        (M, 128),
        8192.,
        dtype=torch.float16,
    )
```

实际物理 scale：

```text
1.7029899268550253e-08
```

该数小于 FP16 最小次正规数的一半，转换为 FP16 后得到 0。

真实数学结果：

\[
128\cdot8192\cdot2^{-23}=0.125
\]

源码重放：

| M | CPU | Triton 重放 |
|---:|---:|---:|
| 4 | 0.125 | 0.125 |
| 5 | 0.125 | **0** |

原因是 GEMM 路径先将 `sc` 转成 `dot_dtype`，随后才与 INT4 digit 相乘。GEMV 保留了 FP32 scale。

### 反例 B　AWQ 与 Hadamard 激活下溢

```python
w = torch.nn.Linear(
    128, 1,
    bias=False,
    dtype=torch.float16,
)
w.weight.fill_(1./16)

f = ce.UCMCFusedInt4Linear(
    w,
    awq_scale=torch.full((128,), 1e4),
    use_hadamard=True,
)

x = torch.full(
    (4, 128),
    2.**-16,
    dtype=torch.float16,
)
```

精确输出：

\[
128\cdot2^{-16}\cdot2^{-4}
=2^{-13}
=0.0001220703125
\]

实际重放：

| M | Hadamard | CPU | Triton 分派重放 |
|---:|---|---:|---:|
| 4 | 开 | 0.0001220703125 | **0** |
| 5 | 开 | 0.0001220703125 | **0** |
| 5 | 关 | 0.0001220703125 | **0** |

### 验收门 G7-05

- 同时保护溢出和下溢。
- FP16 scale、AWQ 后激活、Hadamard 后激活在转换 dtype 前必须检查有效信号是否丢失。
- 不允许仅依赖 `torch.isfinite()` 判定数值安全。
- 保持上述两个确定性非零结果。

---

## R7-P1-06　负 past offset 时未来 mask 仍干扰历史查询

**证据等级：A-CPU**

**涉及文件**

- `allint4/inference/backend_ops.py:1414–1458`
- `allint4/inference/backend_ops.py:1785–1809`

### 最小反例

```python
T = 35

k, v = torch.zeros(2, 1, 1, T, 32)
q = torch.zeros(1, 1, T+1, 32)

q[..., 16] = 1
k[:, :, 0, 16] = 1
k[:, :, 31, 16] = -100
v[:, :, 0, :] = 1

for flag in (True, False):
    m = torch.ones(T, dtype=torch.bool)
    m[-1] = flag

    y = sd(
        q, k, v,
        attn_mask=m,
        is_causal=True,
        scale=1.,
    )

    print(y[0, 0, 33, 0].item())
```

实测：

```text
0.025811249390244484
0.0806933343410492
```

这里 `Tk=35`，`Tq=36`，所以：

\[
past\_off=-1
\]

查询索引 33 对应逻辑位置 32，key 34 完全位于未来。即使按另一种常见的左上对齐 causal 定义，key 34 也位于查询 33 的未来。

结果不应依赖该 key 的 mask。

| Tk | Tq | 全开 | 仅最后一位关闭 |
|---:|---:|---:|---:|
| 35 | 36 | 0.0258112494 | 0.0806933343 |
| 36 | 37 | 0.0258112494 | 0.0806933343 |
| 63 | 64 | 0.0258112494 | 0.0806933343 |

1D mask 与完整展开四维 mask 均复现。

### 根因

负偏移分支直接使用整行 `row_all_open`，没有按照各查询实际可见 key 分类。

### 验收门 G7-06

- 为 `Tq > Tk` 定义完整且一致的 causal 对齐规则。
- 使用每个查询的有效可见集合进行分类。
- 如果该输入域不受支持，在计算前一致拒绝。
- 对所有被接受的形状，未来 mask 的改动不能改变历史输出。

---

## R7-P1-07　同一物理缓存和自定义 mask 连续调用结果不同

**证据等级：A-CPU**

**涉及文件**

- `allint4/inference/backend_ops.py:1494–1525`
- `allint4/inference/backend_ops.py:1684–1709`
- `allint4/inference/backend_ops.py:1793–1803`
- `allint4/inference/backend_ops.py:1857–1859`
- `allint4/inference/kv_cache.py:596–614`
- `allint4/inference/kv_cache.py:620–639`

### 最小反例

```python
T = 34

q, k, v = torch.zeros(3, 1, 1, T, 32)

q[..., 16] = 1
k[:, :, 0, 16] = 1
k[:, :, 31, 16] = -100
v[:, :, 0, :] = 1

m = torch.ones(T, dtype=torch.bool)
m[32] = False

L = AllINT4KVLayer(16)
kp, vp = L.update(k, v)

def read(a, b):
    return sd(
        q[:, :, -1:],
        a, b,
        attn_mask=m,
        scale=1.,
    )[0, 0, 0, 0].item()

print("dense", read(k, v))
print("first", read(kp, vp))
print("again", read(kp, vp))
```

实测：

```text
dense 0.0806933343410492
first 0.0806933343410492
again 0.025811249390244484
```

扩展：

| Tk | Dense | 第一次 Proxy | 第二次 Proxy |
|---:|---:|---:|---:|
| 34 | 0.0806933343 | 0.0806933343 | **0.0258112494** |
| 35 | 0.0783697963 | 0.0783697963 | **0.0216228701** |
| 63 | 0.0433885418 | 0.0433885418 | **0.0039011359** |
| 64 | 0.0427078903 | 0.0427078903 | **0.0037905155** |

### 根因

当前自定义 mask 使 `q_std_causal_bh=False`，因此该查询依赖 per-token K 表示。

第一次读取时，`unpack_chunk()` 还能覆盖历史封块中的 raw-K。调用结束后，由 `trim_recent_raw_after_sdpa()` 清除了相关 raw 引用。

第二次读取没有检测到这一表示需求已经无法满足。由于真正被屏蔽的 key 32 不在第一个历史封块内，现有不可逆 mask 检查允许继续执行，最终以已经量化的 K 静默替换原来的 raw K。

### 验收门 G7-07

- 相同调用必须重复得到相同结果。
- 一次性 prefill、分块 prefill 和增量 decode 采用一致的 K 表示。
- raw 清理导致所需语义不能实现时，必须明确拒绝。
- 不允许自动释放 storage 后静默退化为另一种注意力映射。

---

## R7-P1-08　可信 tagged GQA 在多 token 更新的 Proxy 上仍被误解释

**证据等级：A-CPU / A-HF**

**涉及文件**

- `allint4/inference/kv_cache.py:106–125`
- `allint4/inference/kv_cache.py:155–179`
- `allint4/inference/kv_cache.py:220–228`
- `allint4/inference/kv_cache.py:469–471`

### 最小反例

使用 Transformers 实际 `pack_gqa`。

```python
from transformers.integrations import sdpa_attention as sa

q, k, v = torch.zeros(3, 1, 1, 33, 32)
q = q[:, :, :2]

q[..., 16] = 1
k[:, :, 0, 16] = 1
k[:, :, 31, 16] = -100
v[:, :, 0, :] = 1

u = q.transpose(1, 2).contiguous()
fold = sa.pack_gqa(u, 2)

assert fold._allint4_packed_gqa_rep == 2

L = AllINT4KVLayer(16)
kp, vp = L.update(k, v)

ref = sd(u, k, v, scale=1.)

got = allint4_sdpa_dispatch(
    fold, kp, vp,
    scale=1.,
)

print(ref[0, :, 0, 0])
print(got[0, 0, :, 0])
```

实测：

```text
reference
[0.025811249390244484, 0.025811249390244484]

tagged + single update(33)
[0.0806933343410492, 0.025811249390244484]
```

相同输入改为两次更新：

```python
L = AllINT4KVLayer(16)
L.update(k[:, :, :32], v[:, :, :32])
kp, vp = L.update(k[:, :, 32:], v[:, :, 32:])
```

得到：

```text
[0.025811249390244484, 0.025811249390244484]
```

第一次错误执行后，再次调用相同 Proxy 还会因需要不存在的 raw K 而拒绝。

### 根因

查询已经携带可信折叠标记，但 Proxy 路径额外要求：

```python
key.layer._last_update_len == 1
```

当该条件不成立时，代码没有明确拒绝不一致状态，而是将两个 GQA head 当作两个时间位置继续执行。

### 验收门 G7-08

- 真正 tagged 的 GQA 不应由最后一次 cache update 的长度重新推断语义。
- 支持受声明的单次更新、多次更新及重复读取。
- 如果缓存生命周期与 tagged 查询不兼容，必须首先拒绝。
- 保持未标记普通多 query 的防误判保护及现有 72 对生产 logits。

---

## R7-P1-09　KVProxy 忽略 head 和 batch 切片

**证据等级：A-CPU**

**涉及文件**

- `allint4/inference/kv_cache.py:240–243`
- `allint4/inference/kv_cache.py:264–281`
- `allint4/inference/backend_ops.py:1675–1698`

### 最小反例

```python
k = torch.zeros(1, 2, 1, 32)
v = k.clone()

v[:, 0] = 1
v[:, 1] = 7

q = torch.zeros(1, 2, 1, 32)

L = AllINT4KVLayer(16)
kp, vp = L.update(k, v)

kd = k[:, :1, :, :]
vd = v[:, :1, :, :]

ks = kp[:, :1, :, :]
vs = vp[:, :1, :, :]

print(kd.shape, ks.shape)

print(sd(q, kd, vd)[0, :, 0, 0])
print(sd(q, ks, vs)[0, :, 0, 0])
```

实测：

```text
dense shape = [1,1,1,32]
proxy shape = [1,2,1,32]

dense = [1.0000605583, 1.0000605583]
proxy = [1.0000605583, 6.9997553825]
```

### 根因

`AllINT4KVProxy.__getitem__` 仅检查 sequence 维的特殊切片，未识别的索引最终直接执行：

```python
return self
```

不受支持的 head、batch 或其他维度切片可以被静默吞掉。

### 验收门 G7-09

1. 完整实现被支持的切片语义，或对所有不支持的切片明确抛出异常。
2. 不能把实际选取子集的请求当作 identity view。
3. 保持 prefix slice、repeat_kv、GQA repeat 和已封块边界保护。
4. 对每种支持的 view 逐项比较实际 shape、逻辑 head 映射和 dense 参考输出。

---

## R7-P1-10　ColdCache masked 均值存在跨样本污染及有限值溢出

**证据等级：A-CPU / A-HF**

**涉及文件**

- `allint4/ucmc/ucmc_clean_engine.py:1198–1217`
- `allint4/ucmc/ucmc_clean_engine.py:1255–1284`
- `allint4/ucmc/ucmc_clean_engine.py:1297–1302`
- `allint4/ucmc/ucmc_clean_engine.py:1325–1331`

### 反例 A　真实 Llama 的跨样本冷归档污染

```python
from transformers import LlamaConfig, LlamaForCausalLM

torch.manual_seed(795)

model = LlamaForCausalLM(
    LlamaConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
    )
).eval()

seq = torch.randint(
    0, 128, (2, 65),
    generator=torch.Generator().manual_seed(347),
)

def run(pad_position):
    cache = ce.UCMCSurpriseColdCache(
        2, 32,
        torch.device("cpu"),
        W_ctx=32,
        M_cold=16,
    )

    outputs = []

    for start, n in ((0, 64), (64, 1)):
        m = torch.ones(
            2, start+n,
            dtype=torch.bool,
        )

        m[1, pad_position] = False

        r = model(
            input_ids=seq[:, start:start+n],
            attention_mask=m,
            cache=cache,
            use_cache=True,
        )

        outputs.append(r.logits[0, -1].clone())

    return torch.stack(outputs), cache

a, ca = run(60)
b, cb = run(10)

print((a-b).abs().amax(-1))
print(
    (ca.cold_v_pk[0][0] != cb.cold_v_pk[0][0])
    .sum()
)
```

只改变了第二个样本的 padding mask。第一个样本的全部 token、位置和 mask 保持完全不变。

实测：

```text
sample 0 prefill logits max diff = 0
sample 0 decode logits max diff  = 0.0015470236539840698

sample 0 cold_v_pk changed bytes = 1
```

### 根因

```python
if ev_valid is not None and not bool(ev_valid.all().item()):
    cur_mean = (ev_kf * vm4).sum(...) / v_cnt
else:
    cur_mean = (ev_kf / float(ev_n)).sum(...)
```

判断覆盖整个 batch。

改变某一个样本的有效性，其他所有样本都会切换浮点归约顺序。微小的 FP32 舍入差异可以跨越 INT4 分组的离散量化边界，最终改变实际冷归档字节及后续 logits。

### 反例 B　有限极值使 masked mean 溢出

```python
for dt in (torch.float32, torch.bfloat16):
    for pad in (45, 10):
        c = ce.UCMCSurpriseColdCache(
            1, 32,
            torch.device("cpu"),
            W_ctx=32,
            M_cold=16,
        )

        x = torch.zeros(
            2, 2, 48, 32,
            dtype=dt,
        )

        x[0] = 2.**125

        m = torch.ones(2, 48, dtype=torch.bool)
        m[1, pad] = False

        c._step_mask_2d_py = m.tolist()
        c._step_has_padding_mask = True

        try:
            c.update(x, x, 0)
        except ValueError as e:
            print(e)

        print(
            c.get_seq_length(),
            c._stored_len(),
            c.bg_mean[0][0, 0, 0, 0].item(),
        )
```

实测：

| dtype | 仅第二个样本遮蔽位置 | 逻辑长度 | 物理长度 | 第一个样本 bg_mean |
|---|---:|---:|---:|---:|
| FP32 | 45 | 48 | 48 | \(4.25352908\times10^{37}\) |
| FP32 | 10 | 48 | 36 | **Inf** |
| BF16 | 45 | 48 | 48 | \(4.25352908\times10^{37}\) |
| BF16 | 10 | 48 | 36 | **Inf** |

异常：

```text
ValueError: pack_kv_int4 received non-finite center tensor
```

数学均值应为 \(2^{125}\)，完全可由 FP32 表示。

异常发生时，逻辑计数已推进，sink、ctx 部分状态已经更新，冷存储尚未完成提交，缓存处于不一致状态。

### 验收门 G7-10

- masked 和 unmasked 统计使用稳定、逐样本一致的归约语义。
- 有限平均值不能因先求和而提前溢出。
- 只改变其他 batch 成员时，当前样本的 cold payload、中心和 logits 应保持一致。
- 验证失败时不得留下半提交的长度、索引或冷归档。
- 保持 84 个隔离对照和 18 个 resident storage 检查通过。

---

## R7-P1-11　加载第二个 packed 模型改变第一个模型的推理结果

**证据等级：A-HF**

**涉及文件**

- `allint4/inference/run.py:919–934`
- `allint4/inference/convert.py:296–307`

### 根因

生产加载入口直接修改全进程的：

```python
F.scaled_dot_product_attention = lambda ...: (
    allint4_sdpa_dispatch(
        ...,
        rope_dims=rd,
        ...
    )
)
```

`rd` 捕获的是最近一次加载的模型的 manifest 配置。

已加载的旧模型在 dense K/V 路径上继续调用这一全局函数，从而使用另一个模型的 RoPE 子空间划分。

### 最小复现

准备同一随机 Llama 的两个物理 checkpoint：

```bash
python3 allint4/inference/convert.py \
  --model SOURCE \
  --out PACKED_A

python3 allint4/inference/convert.py \
  --model SOURCE \
  --out PACKED_B \
  --b-kv 8
```

本轮使用 smoke 的两层 Llama 配置。

```python
from allint4.inference import run

A, ma, _ = run.load_packed_model(
    "PACKED_A",
    torch.device("cpu"),
)

ids = torch.arange(34)[None]

def forward():
    return A(
        input_ids=ids,
        use_cache=False,
    ).logits.clone()

y = forward()

B, mb, _ = run.load_packed_model(
    "PACKED_B",
    torch.device("cpu"),
)

z = forward()

print(ma["auto_rope_dims"])
print(mb["auto_rope_dims"])
print((y-z).abs().max())
```

实际：

```text
A rd = 16
B rd = 128
```

| 对模型 A 执行的验证 | 加载 B 之后的最大 logits 差 |
|---|---:|
| 普通 dense forward，T=34 | **0.0498046875** |
| 标准 DynamicCache，prefill=33，decode=91 | **0.02734375** |
| AllINT4DynamicCache，同样输入 | 0 |

随后再次加载 A 配置：

```text
dense logits difference        = 0
DynamicCache difference        = 0
AllINT4DynamicCache difference = 0
```

反向恢复实验确定了全局配置覆盖是实际原因。

### 验收门 G7-11

1. 模型级 SDPA 选择必须绑定具体模型实例。
2. 加载其他 checkpoint 不得改变已加载模型的行为。
3. 支持 A→B→A、交错推理、不同 `rd` 及不同 head_dim。
4. 原生 Transformers 模型的 SDPA 行为不应受到无关 packed 模型加载的永久影响。
5. 保持现有两类缓存的 72 对 logits 对照。

---

## R7-P1-12　CUDA Flash launcher 缺少完整物理维度验证

**证据等级：B-Replay / C-Static**

**涉及文件**

- `allint4/inference/backend_ops.py:1389–1406`
- `allint4/inference/backend_ops.py:1530–1569`
- `allint4/inference/backend_ops.py:1616–1658`
- `allint4/inference/kv_cache.py:431–471`
- `hardware/kernels/cuda_flash_decode_u8_kv.cu:60–72,302–314,951–986`
- `hardware/kernels/cuda_flash_prefill_u8_kv.cu:143–154,586–592,908–928`

### 问题

当前入口主要校验 K/V 序列长度和部分 Flash 约束，没有在传递裸数据指针之前完整确认：

- Query 与 K/V 的实际 batch 维度。
- `Hq` 与 `Hk` 的整除关系。
- K 和 V 的 head 数。
- K、V 与 Q 的物理 head_dim。
- 所声明的广播是否真的已物化为 kernel 期望的内存布局。

### 安全复现方式

本轮仅在 CPU 上以捕获函数替代 native launcher，检查真实分派传递的几何参数，不在 GPU 上执行不满足契约的 kernel。

```python
from types import SimpleNamespace
from unittest.mock import patch
import contextlib

calls = []

def capture(*args):
    calls.append(args[13:-1])

fake = SimpleNamespace(
    launch_flash_u8_kv_dp4a=capture,
)

with (
    patch.object(
        torch.Tensor,
        "is_cuda",
        property(lambda t: True),
    ),
    patch.object(
        torch.cuda,
        "device",
        lambda *a: contextlib.nullcontext(),
    ),
    patch.object(
        torch.cuda,
        "current_stream",
        lambda *a: SimpleNamespace(cuda_stream=0),
    ),
    patch.object(
        bo.BACKEND,
        "flash_u8_lib",
        fake,
    ),
):
    q = torch.zeros(2, 1, 1, 32)
    k = torch.zeros(1, 1, 1, 32)
    v = torch.zeros_like(k)

    sd(q, k, v)

print(calls)
```

实测捕获：

| 输入 | 实际分派 |
|---|---|
| Q batch=2，K/V batch=1，T=1 | DP4A |
| Q batch=2，K/V batch=1，T=32 | MMA |
| Hq=3，Hk=2 | DP4A |
| Q/K D=32，V D=16，T=1 | DP4A |

第一组实际 K 和 V 分别只有 32 个 FP32 元素，launcher 却声明 `B=2,Hk=1,T_raw=1,D=32`。

第二组也存在 1024 个实际元素对应 2048 个声明逻辑元素的问题。

现有 kernel 按传入的统一几何计算地址，没有对应的 batch 广播 stride 参数。

这已经可以从分派和源码确定物理布局不一致。具体 GPU 异常表现本轮没有执行，也不作实机事故推断。

### 验收门 G7-12

- 在调用 native kernel 前集中验证完整 Q/K/V 几何、device、dtype 和地址布局。
- 所支持的广播须采用正确 stride 或显式物化。
- 对不支持的 `Hq/Hk`、V 宽度及异构 shape 立即拒绝或安全回退。
- 使用合法输入完成 H20 设备侧的边界与内存访问检查。
- 禁止把不满足布局契约的输入传给 CUDA 或 Domestic-Accel kernel。

---

## R7-P1-13　CUDA 全局 mask 分派仍可导致未来位置影响历史输出

**证据等级：B-Replay / C-Static**

**涉及文件**

- `allint4/inference/backend_ops.py:1414–1493`
- `allint4/inference/backend_ops.py:1524–1543`
- `allint4/inference/backend_ops.py:1632–1658`
- `allint4/inference/backend_ops.py:1711–1730`
- `hardware/kernels/cuda_flash_prefill_u8_kv.cu:199–299`
- `hardware/kernels/cuda_flash_decode_u8_kv.cu:127–190`

### 最小输入

```python
q, k, v = torch.zeros(3, 1, 1, 35, 32)

q[..., 16] = 1
q[..., 17] = 1024

k[:, :, 0, 16] = 8

v[..., 1] = -8
v[..., 2] = 7
v[:, :, 0, 0] = 7

m = torch.ones(35, dtype=torch.bool)
```

比较：

```python
for flag in (True, False):
    m[-1] = flag

    y = sd(
        q, k, v,
        rope_dims=16,
        attn_mask=m,
        is_causal=True,
        scale=1.,
    )

    print(y[0, 0, 32, 0])
```

这里改变的 key 34 位于查询 32 的未来。

CPU portable 实测：

```text
True  -> 0.21253551542758942
False -> 0.21253551542758942
```

CPU 对实际 CUDA launcher 的捕获：

| 最后一位 mask | 分派 |
|---|---|
| True | CUDA MMA |
| False | portable fallback |

### 根因

当前 raw-QK 子空间公式已经统一，但 sealed bulk 仍存在两个不同的计算流程。

Portable 路径对重建后的 K 和 Q 分别进行子空间量化。

CUDA Flash sealed bulk 使用：

\[
Q'_d=Q_d\,s_{K,d}
\]

随后量化 \(Q'\)，并单独加入：

\[
\sum_d Q_d(k_{\min,d}+8s_{K,d})
\]

量化不具备任意可交换性。这两个流程具有不同的有效量化算子。

对上述输入，按源码标量重放得到：

```text
bulk scale at d=16       = 0.5625
bulk scale at d=17       = 2^-15

reconstructed q'_16      = 0.5615234375
reconstructed q'_17      = 0.029296875

sealed score for k0      = 7.884765625
sealed score for k1..31  = 0.0234375
```

对应 CUDA 数学重放输出约为：

```text
6.9282969093
```

portable 输出为：

```text
0.2125355154
```

两个数的差距已经远超最后一位浮点舍入误差。

本轮确认的是分派差异及两个源码公式的数值分歧。实际 GPU 输出须由 H20 验证。

### 验收门 G7-13

- 对相同的可见 Q/K/V，未来 mask 不能通过全局分派改变历史结果。
- 统一不同后端的 sealed bulk 与 protected RoPE 数值约定，或对明确支持的不同精度实现给出可验证的因果隔离策略。
- 覆盖全开 mask、仅未来位置为 False、等价四维展开及混合 batch/head mask。
- 在 H20 上直接验证完整历史前缀。

---

## R7-P1-14　CUDA split-K 的 P 量化依赖局部最大值，破坏严格 prefill/decode 等价

**证据等级：B-Replay / C-Static**

**涉及文件**

- `hardware/kernels/cuda_flash_decode_u8_kv.cu:193–215`
- `hardware/kernels/cuda_flash_decode_u8_kv.cu:482–496`
- `hardware/kernels/cuda_flash_decode_u8_kv.cu:602–620`
- `hardware/kernels/cuda_flash_decode_u8_kv.cu:842–880`
- `hardware/kernels/cuda_flash_decode_u8_kv.cu:951–978`
- `hardware/kernels/cuda_flash_prefill_u8_kv.cu:435–476`
- `allint4/inference/backend_ops.py:1380–1388`

### 最小构造

```python
T = 513

q, k, v = torch.zeros(3, 1, 1, T, 32)

q[..., 0] = 7
k[:, :, 0, 0] = 7

v[..., 1] = -8192
v[..., 2] = 7168
v[:, :, 128, 0] = 7168

scale = 1. / 49.
```

比较最后一个查询的：

```python
prefill = sd(
    q, k, v,
    scale=scale,
    is_causal=True,
)

decode = sd(
    q[:, :, -1:],
    k, v,
    scale=scale,
    is_causal=True,
)
```

实际 launcher 捕获：

```text
prefill
Tq=513, nb=16, past_offset=0, MMA

decode
Tq=1, nb=16, past_offset=512, DP4A launcher
```

根据 C++ launcher 条件，decode 满足 split-K 激活条件。

### 算式重放

上述构造中第一个 key 的 score 为 1，其余为 0，令：

\[
r=e^{-1}
\]

完整流水先看到全局最大 score，后续目标块的有效 P 输入为 \(r\)。

split-K 则在不包含该最大 score 的独立分片中先以局部最大值 0 量化 P，最后再以 \(r\) 进行分片合并。

设 \(Q_2\) 为实际 E5M3 两切片量化重建算子。

两条路径的有效项分别是：

\[
Q_2(1024r)
\]

和：

\[
rQ_2(1024)
\]

可复现标量计算：

```python
import math

def q2(x):
    raw = min(
        122880.,
        max(2.**-15, abs(x)/7.4375),
    )

    m, e = math.frexp(raw)
    s = math.ceil(m*16)/16 * 2.**e

    def digit(t):
        return max(-7, min(7, round(t)))

    z = x/s
    hi = digit(z)
    lo = digit((z-hi)*16)

    return (hi+lo/16)*s

r = math.exp(-1)

print(q2(1024*r))
print(r*q2(1024))

print(7*q2(1024*r)/(1+512*r))
print(7*r*q2(1024)/(1+512*r))
```

实测：

```text
377.0
377.44430664189986

13.936838846719182
13.953263860158666
```

差值：

\[
0.016425013439484
\]

这一差异由量化位置导致，即使将其余浮点加法视作精确运算仍存在。

### 验收门 G7-14

- 使用一致的固定块局部 softmax、P 量化及后续合并定义。
- 改变 split 数量不得改变所声明的严格数值映射。
- 验证 `nb=15,16,17,31,32,64` 以及精确封块和非空尾块。
- 对相同最后一个查询直接比较 MMA、DP4A、split-K、portable 及实际 cached decode。

---

## R7-P1-15　CUDA MMA raw-V 的有限极值哨兵破坏前缀一致性

**证据等级：B-Replay / C-Static**

**涉及文件**

- `hardware/kernels/cuda_flash_prefill_u8_kv.cu:772–806`
- `hardware/kernels/cuda_flash_prefill_u8_kv.cu:830–850`
- `hardware/kernels/cuda_flash_decode_u8_kv.cu:374–385`
- `allint4/inference/backend_ops.py:1632–1640`

### 最小输入

```python
q, k, v = torch.zeros(3, 1, 1, 32, 32)

v[:, :, 0, :] = 2.**125

for T in (31, 32):
    y = sd(
        q[:, :, :T],
        k[:, :, :T],
        v[:, :, :T],
        is_causal=True,
    )

    print(y[0, 0, 30, 0])
```

查询索引 30 的有效前缀完全相同。

实际分派捕获：

```text
T=31 -> DP4A
T=32 -> MMA
```

### 根因

DP4A 使用实际向量值初始化：

```cpp
float mn = vp[0], mx = vp[0];
```

MMA 使用：

```cpp
float mn = 1e30f, mx = -1e30f;
```

当全部 V 通道都为 \(2^{125}\) 时，MMA 得到的 minimum 固定为 \(10^{30}\)，已经不属于实际输入的最小值。

对零 Q/K，查询 30 的理想均值为：

\[
\frac{2^{125}}{31}
\approx1.3721063182\times10^{36}
\]

错误 minimum 形成的主要输出量级约为：

\[
\frac{10^{30}}{31}
\approx3.2258064516\times10^{28}
\]

另外，错误 minimum 还会导致极大的量化比值进入 `rintf` 后的 INT32 转换。这里不对实际设备的越界浮点转整数结果作具体断言。

### 验收门 G7-15

- 使用真实有效样本初始化或适当的正负无穷归约单位元。
- 在所有量化整数转换前实施有效范围保护。
- 覆盖全正、全负、常量向量、\(2^{100}\)、\(2^{125}\) 和正常量级对照。
- 相同查询的 `31→32`、`63→64`、`64→65` 前缀必须保持承诺的一致性。
- 对无法支持的数值域，在任一 kernel 执行前一致拒绝。

---

# 十、严格 JSON、MANIFEST、文档与隐私审计

## 10.1 全部 205 份 JSON

使用 Python 和 JavaScriptCore 两套独立解析器。

Python 侧额外拒绝：

- `NaN`。
- `Infinity`。
- `-Infinity`。
- 解析后溢出为非有限值的浮点数。
- 重复对象键。

核心复现：

```python
import json
import math

def reject(value):
    raise ValueError(value)

def no_duplicate_keys(items):
    d = dict(items)
    if len(d) != len(items):
        raise ValueError("duplicate JSON object key")
    return d

def finite_float(s):
    v = float(s)
    if not math.isfinite(v):
        raise ValueError(s)
    return v

def strict_load(text):
    return json.loads(
        text,
        parse_constant=reject,
        parse_float=finite_float,
        object_pairs_hook=no_duplicate_keys,
    )
```

JavaScriptCore 侧：

```javascript
for (const file of files) {
    JSON.parse(readFile(file));
}
```

| 检查 | 通过 |
|---|---:|
| Python 严格解析 | 205/205 |
| Python 重复键检查 | 205/205 |
| Python 有限数值检查 | 205/205 |
| JavaScriptCore JSON.parse | 205/205 |

## 10.2 `data/archive/MANIFEST.json`

MANIFEST 的完整 SHA-256：

```text
e5d9f20a1c27d2832f527d1fb2c03da716f2f21b88217b194569af926bf4e6b2
```

| 项目 | 实测 |
|---|---:|
| 原始归档文件数 | 196 |
| 领域数 | 13 |
| 总字节 | 5,117,003 |
| 相对路径匹配 | 196/196 |
| 文件长度匹配 | 196/196 |
| domain 目录匹配 | 196/196 |
| `sha256_16` 匹配 | 196/196 |
| `top_keys` 匹配 | 196/196 |
| 多余未列出的归档 JSON | 0 |
| MANIFEST 列出但实际缺失 | 0 |

MANIFEST 保存的是每个文件 SHA-256 的前 16 个十六进制字符。本轮按这一实际数据格式验证，没有将其描述为逐文件完整 256-bit 摘要对照。

文件完整 SHA-1 Git Blob 另行完成了首尾一致性验证。

## 10.3 第六轮审计报告归档

目标文件：

```text
docs/audit/R6_be495fb_REJECT.md
```

| 项目 | 结果 |
|---|---|
| 文件大小 | 76,956 bytes |
| 文本行数 | 2,886 |
| 上轮 Commit | 正确 |
| 上轮 Tree | 正确 |
| 上轮裁决 | REJECT |
| 上轮 P0 数 | 0 |
| 上轮 P1 数 | 11 |
| R6-P1-01 至 11 | 全部存在 |
| G6-01 至 11 | 全部存在 |
| 上轮 177/177 | 正确 |
| 上轮 25/25 SAT | 正确 |
| 上轮 312/312 Domestic-Accel | 正确 |
| 上轮 484 Blobs | 正确 |

完整 SHA-256：

```text
e86851f590ebed75ca664c309a4d9dcfd630dc87f80331287609b1dba8f0e39a
```

R1 至 R5 的历史报告与 `be495fb` 逐字节相同。

R6 报告的章节、缺陷编号、反例数值、环境、证据等级、验收门和结论与可取得的上一轮记录相符。

必须保留一个独立证据限制：本轮没有一份来自原始会话系统、经过独立认证的上一轮助手消息完整字节导出，因此无法进一步证明脱敏前后每一个标点和空白字符均完全相同。

可以签发的结论为：

**归档内容与上轮可取得证据一致，当前归档文件的字节身份已经固定。**

## 10.4 隐私扫描

覆盖整个 `docs/audit/` 的 7 个跟踪文件，包括 README。

扫描项目包含：

- 本机真实用户名和绝对工作目录。
- 用户目录及临时目录。
- 会话标识。
- 邮箱。
- 网络地址形式的文本。
- 常见访问令牌格式。
- 私钥头标识。
- 本机虚拟环境路径。

人工复核命中项均为泛化路径示例、HF 环境变量名称、回环/监听地址和版本号形式的说明文本。

**未发现需要在公开发布前移除的真实本机用户名、个人绝对路径或访问凭据。**

该结论限于本次扫描类型和可见文本内容，不扩展为对所有可能编码方式的绝对信息安全证明。

## 10.5 Markdown 链接

本轮检查全部 79 份 Markdown，排除 fenced code block 中的示例链接后，核对相对路径及本地锚点。

| 检查项 | 结果 |
|---|---:|
| 本地 Markdown 链接 | 1,818 |
| 缺失目标 | **0** |
| 本地锚点 | 6 |
| 对应章节存在 | 6/6 |

外部 URL 未进行在线可用性检查。

---

# 十一、其他全仓层级复核

## 11.1 Theorem S9 原始回归

重新读取：

```text
data/archive/13_intelligence_density_and_zero_train/
theorem_s9_real_zoo_intelligence_density.json
```

计算：

\[
\gamma=-\operatorname{slope}(\log N,\log\rho)
\]

\[
R^2=\operatorname{corr}(\log N,\log\rho)^2
\]

实际结果：

| 子集 | 精度 | 模型数 | \(\gamma\) | \(R^2\) |
|---|---|---:|---:|---:|
| 全部 | base | 16 | 0.785235766485 | 0.944925326947 |
| 全部 | i4 | 16 | 0.892859452576 | 0.983132078997 |
| H20 | base | 14 | 0.893188957349 | 0.930057310940 |
| H20 | i4 | 14 | 0.887425683612 | 0.962860268296 |

归档 verdict 中的 H20 14 模型子集 \(0.8932/0.8874\) 及对应 \(R^2\) 与实际重算相符。

本轮没有发现该项重复混淆全部 16 模型和 H20 14 模型的数值回归。

## 11.2 Python 与 C++ 检查

全部 111 个 Python 文件均通过内存 `compile()`，包括全部 45 个 benchmark Python 脚本。

使用 Apple Clang 21，显式指定本机 SDK，运行：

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

两个 Domestic-Accel C++ 文件均受到本机缺少 `xpu/runtime.h` 的限制，不能据此判断其 DomAccel 编译成功或失败。

## 11.3 Shell、网页与模拟器

通过：

```bash
bash -n reproduce.sh
bash -n demo/launch_demo.sh
```

`demo/index.html` 的内联 JavaScript 已通过 JavaScriptCore 函数构造语法检查。

重新实跑：

```bash
python3 demo/spacetime_intel_sim.py
```

| 模拟架构 | 总能量 nJ | 相对 FP64 |
|---|---:|---:|
| Legacy BF16 + HBM Taylor | 1,374.104 | 1.08× |
| Legacy BF16 + FP64 Newton | 1,486.364 | 1.00× |
| INT4 + HBM | 264.024 | 5.63× |
| Future 3D INT4 | 8.358 | 177.84× |

该结果与上轮模拟器口径保持一致。

它们属于给定假设下的模拟能量账本，不能解释为真实 H20、Domestic-Accel 或 3D 芯片功耗测量。

---

# 十二、非阻断观察

以下项目没有额外计入 15 项 P1，但建议后续修订。

## N7-01　Triton 文件概述与实际 dispatch 阈值不一致

`hardware/kernels/fused_triton_w4a16_w8a16.py:13–15` 的概述仍描述 `M<=32` 与 `M>32`。

实际执行分支位于：

```text
hardware/kernels/fused_triton_w4a16_w8a16.py:507–527
```

当前边界为 `M<=4` 与 `M>4`。

建议同步源文件注释和实际 kernel 调度条件，避免后续研究者在错误的边界设计实验。

## N7-02　新增测试对 G6-08 的验证仍以源码字符串为主

`tests/test_r6_gates.py:205–214` 主要通过特定字符串是否存在确认 CUDA MMA 修复。

这不能覆盖：

- 实际 MMA fragment 索引。
- 量化前后 scale 的完整数值映射。
- sealed 与 raw 在同一查询中的组合。
- split-K 合并顺序。
- 多个 kernel 之间的数值一致性。

本轮 R7-P1-13、14、15 均能够在相关源码字符串检查通过的情况下继续存在。

## N7-03　整数精确回退的运行成本尚需生产评估

新回退实现使用：

- `need_exact.nonzero(...).cpu().tolist()`。
- CPU 上的 Python 整数精确乘积。
- 按需要处理的 `(sample, output_channel)` 单元逐项循环。
- 对涉及列执行 Hadamard 符号矩阵整数乘法。

它显著加强了极值数值稳定性，但真实大模型上的设备同步、峰值 CPU 内存、主机往返和长尾时延仍需要专门测量。

本轮未实测足以确定其生产吞吐上限的数据，因此没有将潜在性能成本单独判为 P1。

## N7-04　ColdCache 的公开 storage 指标具有明确计量范围

当前数据证明了 persistent Tensor Storage 去重核算的一致性。

建议继续在 API 和文档中区分：

- KV payload。
- Auxiliary tensor state。
- Python 索引对象。
- 前向临时 workspace。
- PyTorch allocator reserved memory。

## N7-05　Domestic-Accel 非二次幂维度保留设备编译签核

D=96 的 CPU 算式重放通过。

供应商 Triton 对 `tl.arange(0, D)`、非二次幂向量长度、资源占用和编译合法性的支持仍需设备 SDK 验证。

---

# 十三、证据边界及待完成的硬件签核

## 13.1 已取得本机执行证据

| 项目 | 等级 | 状态 |
|---|---|---|
| Git 首尾及 Blob | A-CPU | PASS |
| 全部 10 个变更文件的 diff 重建 | A-CPU | PASS |
| 188 项测试 | A-CPU / A-HF | PASS |
| 内存适配 smoke | A-HF | PASS |
| 两类缓存共 72 对 packed logits | A-HF | PASS |
| 18 次 dropout 拒绝 | A-HF | PASS |
| 真实 ColdCache 隔离及 storage | A-HF | 原例 PASS，扩展发现缺陷 |
| 独立 W4A16 CPU 数值极值 | A-CPU | 原例 PASS，扩展发现缺陷 |
| RTL 综合 | A-SAT | 19/19 PASS |
| RTL 约束性质 | A-SAT | 25/25 PASS |
| Domestic-Accel 源码算式重放 | B-Replay | 312/312 PASS |
| CUDA launcher 捕获 | B-Replay | 原例 PASS，扩展发现缺陷 |
| CUDA/Triton 数值及布局分析 | B-Replay / C-Static | 存在阻断项 |
| JSON 双解析及 MANIFEST | A-CPU | PASS |
| Python、Shell、内联 JS | A-CPU | PASS |
| CPU 可用 C++ 语法 | A-CPU | 4/4 PASS |

## 13.2 H20 待签核

至少需要：

1. 独立 `fused_w4a16_linear` 的实际 GEMV/GEMM 极值测试。
2. M=4/5 的 FP16、BF16 以及 FP32 回退边界。
3. AWQ 与 Hadamard 前后的溢出、下溢及抵消保护。
4. 新版 Flash ABI 的清洁构建、旧版本拒绝和生产加载。
5. CUDA MMA、DP4A、split-K 的相同前缀及相同缓存数值对照。
6. 多 batch、多 head、自定义 mask 和未来位置隔离。
7. 经严格形状验证后进行设备内存边界检查。
8. TP/EP、多 stream、跨设备、长上下文的真实并发。
9. 长时间分配器峰值、设备缓存、延迟和吞吐。
10. 实际功耗、每 token 能量与归档性能声明复测。

## 13.3 Domestic-Accel 待签核

- 实际 DomAccel SDK 编译。
- 两个国产加速卡专有 C++ 入口。
- 312 组与本轮完全相同的真实 kernel 数值对照。
- D=96 等非二次幂维度。
- 分片、尾块、异步执行和 stream workspace 生命周期。
- 多卡生产模型与实际通信数据。

## 13.4 PDK 与生产存储环境待签核

- ASIC technology mapping、STA、CDC、面积与功耗。
- 实际 BitPlane-FS 文件锁及多进程并发。
- `fsync`、目录原子提交、进程终止和断电恢复。
- 全部生产 benchmark 的外部权重、硬件和服务依赖。
- 46 份 MP3、两份 PDF 的人工内容复核及完整浏览器交互验收。

以上不可执行项均已绑定具体边界，没有被计为本轮通过的实机结果。

---

# 十四、下一轮不可豁免验收门

后续若提交新的不可变版本，建议至少固定以下 15 项回归门。

| 验收门 | 对应缺陷 | 最低验收标准 |
|---|---|---|
| G7-01 | R7-P1-01 | 非法 HBM、ceiling、零请求正 tokens、负并发均不得签发虚假 SAFE |
| G7-02 | R7-P1-02 | Hadamard 有效零权重通道改变时保持单位点积，覆盖 FP32/BF16 |
| G7-03 | R7-P1-03 | 独立 Triton fused 与 CleanEngine 均恢复五组残余 5 和有限 bias 结果 |
| G7-04 | R7-P1-04 | Triton 路径改变无关样本不得改变当前样本输出 |
| G7-05 | R7-P1-05 | FP16 scale 及 AWQ 下溢反例保留 0.125 和 \(2^{-13}\) |
| G7-06 | R7-P1-06 | 负 past offset 的 causal mask 保持未来隔离或明确拒绝 |
| G7-07 | R7-P1-07 | 自定义 mask 的物理缓存读取幂等，禁止 raw 清理后静默改变语义 |
| G7-08 | R7-P1-08 | 可信 tagged GQA 支持单次多 token 更新及分步更新的等价结果 |
| G7-09 | R7-P1-09 | Proxy 切片按真实维度执行，或在不支持时明确拒绝 |
| G7-10 | R7-P1-10 | ColdCache 逐样本独立、masked mean 有限、失败更新原子性 |
| G7-11 | R7-P1-11 | 多 packed checkpoint 共存，A→B→A 时原模型 logits 保持一致 |
| G7-12 | R7-P1-12 | native launcher 物理几何契约完整，非法布局在调用前阻止 |
| G7-13 | R7-P1-13 | mask 引起的后端分派变化不得改变历史查询输出 |
| G7-14 | R7-P1-14 | split-K、非 split-K 和完整 prefill 具有一致的 P 量化及合并定义 |
| G7-15 | R7-P1-15 | CUDA MMA 与 DP4A 的有限极值 raw-V 前缀一致 |

并保持以下既有基线：

- 188/188 已有测试。
- 11 道第六轮原始反例。
- 第五轮 12 个定向回归目标。
- 全部历史 Auto-KV 账本检查。
- 1,000/1,000 SWA 对照。
- 54/54 AllINT4DynamicCache packed logits。
- 18/18 DynamicCache packed logits。
- 18/18 dropout 拒绝。
- 真实 ColdCache 共享 mask、物理四维 mask 及 storage 对照。
- 312/312 Domestic-Accel 随机完整源码重放。
- 19/19 RTL 综合。
- 25/25 Yosys SAT。
- 205/205 严格 JSON。
- 196/196 MANIFEST。
- 新版本全部 Git Blob 首尾一致性。
- 审稿全过程只读及工作区清洁。

---

# 十五、最终签发

## 审计对象

```text
Repository
allint4_kit

Commit
175d19ce5adda1865b40b8dce92063b7e224f749

Git Tree
841240992663be3d61cf668ba78c5bb93137f2b2

Compared against
be495fb724083017e305861e187ded87e94cde3c
```

## 审计结果

| 项目 | 最终结论 |
|---|---|
| 原始 11 道 R6 定向测试 | 全部通过 |
| R6 全部语义验收门 | 未全部闭环 |
| 真实 CPU/HF 执行确认的阻断项 | 8 |
| 源码重放及静态确认的阻断项 | 7 |
| 已确认 P0 | **0** |
| 必须修复 P1 | **15** |
| 新发现 RTL P0 | 0 |
| 已验证 SAT 性质失败 | 0 |
| 已验证 JSON 格式错误 | 0 |
| 已验证 MANIFEST 不一致 | 0 |
| Git Blob 不一致 | 0 |
| 仓库文件修改 | **0** |
| 全仓 ACCEPT 条件 | **不满足** |

本轮已经取得明确证据，说明该提交对上一轮定向问题进行了有效修复。尤其是整数精确回退、ABI 隔离、真实 DynamicCache GQA 和共享 padding mask 原始反例，均取得了实质进展。

与此同时，Hadamard 快速路径的信号丢失、同一物理缓存的重复读取变化、可信 GQA 的错误解释、ColdCache 跨样本污染以及真实 packed 模型之间的全局配置覆盖，均为本机已经直接执行确认的功能性缺陷。

这些问题无需等待 H20 或 Domestic-Accel 实机结果即可确定其发布阻断性质。

按照本轮预先确定的裁决标准，零 P0 无法抵消任何一项仍未闭环的必须修复 P1。

---

# 最终裁决：REJECT

**0 个已确认 P0，15 个必须修复 P1。**

**审计严格绑定不可变提交 `175d19ce5adda1865b40b8dce92063b7e224f749`。**

**审计结束时 HEAD、origin/main、Git Tree、全部 486 个跟踪文件 Blob 及工作区清洁度与审计开始时完全一致。**