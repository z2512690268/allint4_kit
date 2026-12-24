# AllINT4 Kit 第四轮独立终局审计报告

**Independent Final Adversarial Audit · Round 4**

| 审计属性 | 结果 |
|---|---|
| **最终裁决** | **REJECT** |
| 目标提交 | `607d7c1e612ba66f5f2eeb5c1f7d70a306eabb1c` |
| 对照提交 | `573556c0b975e8f9389cabf50f1bf02fec689426` |
| Git Tree | `e002c02ea326c3060b753ba54f2372ba4dbab547` |
| 审计日期 | 2026-12-23 |
| 审计模式 | 单一独立审稿人、连续审计、只读沙盒、无代码修复 |
| **确认 P0** | **0** |
| **必须修复 P1** | **11** |
| 非阻断观察 | 4 |
| Git 跟踪对象 | **480/480 一致** |
| 增量补丁重放 | **15/15 一致** |
| 既有测试 | **159/159 PASS** |
| RTL 综合 | **19/19 文件通过** |
| 形式化 SAT | **25/25 SUCCESS** |
| 严格归档 JSON | **196/196 PASS** |
| 全仓跟踪 JSON | **205/205 PASS** |
| Transformers | 真实 5.27.1，Qwen3、Llama |
| NVIDIA H20 / 某国产 AI 芯片 实机 | 本机不可用 |
| 仓库改动 | **0** |

---

## 一、终局裁决

# **REJECT**

提交 `607d7c1e612ba66f5f2eeb5c1f7d70a306eabb1c` 未达到用户规定的 **0 P0、0 P1** 无保留验收标准。

第四轮确实修复了上一轮的大量问题。尤其是 RTL 原子背压、Auto-KV 新账本静态上限、物理容器实际字节、标准四维掩码隔离、广播掩码线性空间分类、KV 原始存储释放、Domestic-Accel 多块 PV、默认 RoPE 位置以及未修改 Transformers 的直接代理分派，均取得了可复现的进展。

继续跨模块验证后，仍确认以下 11 项发布阻断问题。其中 8 项具有本机 CPU 直接执行证据，另外 3 项具有内核源码重放或真实分派参数证据。

即使完全排除需要专用硬件进一步复核的 3 项，现有 CPU 反例也已足以独立决定本轮裁决。

### 1.1 必须修复问题总表

| 编号 | 级别 | 关联验收门 | 问题 | 主要证据 |
|---|---|---|---|---|
| R4-P1-01 | P1 | G1 | 当前检查器读取上一提交真实生成的账本时，静态约束仍可被跳过 | CPU、跨提交复现 |
| R4-P1-02 | P1 | G1 | 自定义 SWA 规格在池容量检查与实际并发检查间漏计 4 GiB | CPU、独立字节复算 |
| R4-P1-03 | P1 | G3 | CleanEngine 新收缩顺序使有限激活、有限权重、有限数学结果产生 Inf，原单位输出也未精确恢复 | CPU FP32/BF16 |
| R4-P1-04 | P1 | G3 | Triton W4A16 prefill 仍先展开极值权重，生成 Inf 后参与浮点点积 | 源码、真实物理权重、CPU 算式 |
| R4-P1-05 | P1 | G4 | Converter 已拒绝的 AWQ 反例仍可通过 CleanEngine 直接构造入口产生 Inf | CPU FP32/BF16 |
| R4-P1-06 | P1 | G5 | 三维可广播掩码的分类与实际使用沿不同维度解释，造成跨 batch/head 干扰及被遮蔽 K 泄漏 | CPU、bool/float |
| R4-P1-07 | P1 | G8、G6 | KV 原始存储拆分后 CUDA Flash 丢失未封块尾部 K/V | 真实分派参数、CUDA 索引核对 |
| R4-P1-08 | P1 | G8 | 非 128 维 attention head 的物理 KV 位宽仍被错误写入正式 manifest | 真实打包 Llama、storage 实测 |
| R4-P1-09 | P1 | G10 | Domestic-Accel QK 量化前缩放与通用路径量化后缩放不等价，默认 scale 即可触发 | Triton 完整源码 CPU 重放 |
| R4-P1-10 | P1 | G12 | ColdCache 淘汰后将非连续保留位置当成连续窗口，真实 padding mask 失效 | 真实 Qwen3、Llama |
| R4-P1-11 | P1 | G13、N3-02 | `run.load_packed_model()` 的全局 SDPA 替换绕过 GQA 修复和 dropout 拒绝 | 真实打包 Llama、双模型复现 |

以上编号按独立触发条件及修复责任划分。同一个数值问题在两条 CPU 回退路径重复出现时只计一项。

---

## 二、四轮审计演进

前三轮结果依据本提交新增的 `docs/audit/` 归档核对。本轮数据来自当前目标提交的重新执行。

| 轮次 | 不可变提交 | P0 | P1 | 非阻断项 | 裁决 |
|---|---|---:|---:|---:|---|
| R1 | `649dfac` | 1 | 15 | 5 | REJECT |
| R2 | `795b497` | 1 | 11 | 5 | REJECT |
| R3 | `573556c` | 0 | 13 | 5 | REJECT |
| **R4** | **`607d7c1`** | **0** | **11** | **4** | **REJECT** |

### 2.1 关键演进

| 审计领域 | 当前状态 |
|---|---|
| RTL FIFO 原子接受、计数、覆盖和活性 | R3 修复在 R4 保持，重新执行 10 项 SAT 成功 |
| E8M0 优化器算术 | R3 修复保持，重新执行 11 项 SAT 成功 |
| Q32 sticky OOD | 保持通过 |
| H128 基准轨迹 | 保持通过 |
| Epoch-RCU、BitPlane-FS、OrthFisher | 既有回归测试保持通过 |
| Auto-KV | 原始 `192 GiB / 5×131072` 例修复，旧账本与 SWA 扩展规格仍有错误安全判定 |
| 物理 UCMC 容器 | 实际分组、实际打包字节与 Bootstrap 有效贯通 |
| CleanEngine 极值 | 原 NaN/Inf 的部分路径修复，仍存在有限输入溢出及 AWQ 入口不一致 |
| Attention mask | 原严格四维案例修复，三维广播语义仍不一致 |
| KV 存储 | 原始张量所有权及驻留统计修复，CUDA launcher 跨层契约出现新回归 |
| Domestic-Accel | 原 PV 多块反例修复，完整非零 QK 路径仍有偏差 |
| Transformers | 直接代理 GQA 修复，生产入口及淘汰后的 padding 语义仍未闭环 |
| 文档与归档 | 新增审计档案可读，目标文件对象完整，严格 JSON 与摘要前缀全部吻合 |

---

## 三、环境、只读约束与证据等级

### 3.1 实际运行环境

| 组件 | 本轮环境 |
|---|---|
| 操作系统 | macOS 27.0.1，26A434 |
| 架构 | arm64 |
| 系统 Python | 3.9.6 |
| Torch Python | 3.12.16 |
| PyTorch | 2.9.1 |
| NumPy | 2.5.5 |
| Transformers | 5.27.1 |
| Yosys | YoWASP Yosys 0.72，`fef57373c` |
| C++ 编译器 | Apple Clang 21.0.0 |
| JavaScript | JavaScriptCore `jsc` |
| CUDA | 不可用 |
| Domestic-Accel Domestic-Accel | 不可用 |

### 3.2 证据等级

| 等级 | 含义 |
|---|---|
| **A-Git** | 目标 Git 对象、实际文件、差异重放及仓库状态的直接验证 |
| **A-CPU** | 本机真实 Python、Torch、NumPy 或原生可用实现执行结果 |
| **A-HF** | 真实 Transformers 5.27.1 模型前向、缓存、掩码或打包模型执行结果 |
| **A-SAT** | YoWASP Yosys 实际执行的组合或有界时序形式化证明 |
| **A-Synth** | 实际 Yosys 读取、层次检查、综合及结构检查 |
| **B-Replay** | 提取实际内核函数体，以 CPU 实现对应算术、访存和位转换语义 |
| **B-Dispatch** | 执行实际 Python 分派逻辑，记录硬件 launcher 接收参数 |
| **C-Static** | 代码路径、类型、索引、公式和接口契约的静态核对 |
| **H-Pending** | 需要目标 GPU、DomAccel、集群或 PDK 环境复核 |

### 3.3 实际只读执行边界

本轮所有 Python 运行均设置：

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

同时采用以下执行方式。

- 没有修改、创建、删除或提交仓库文件。
- 没有执行依赖安装、模型下载或远程仓库同步。
- PyTorch Dynamo 所需临时 Python 模块通过内存生成。
- 需要文件写入的 BitPlane-FS 测试使用内存文件系统替身，同时保留实际 `fcntl.flock` 互斥调用。
- ANN 使用机器上预先存在的原生动态库。
- HPC 测试采用禁用自动编译扩展的路径。
- YoWASP 使用内存脚本及禁止临时缓存写入的运行包装。
- `tests/smoke_cpu.py` 使用内存文件、内存 safetensors 和进程内 CLI 调用替代真实磁盘及子进程边界，保留实际模型、量化、推理和原测试断言。
- CUDA launcher 捕获过程中没有读取未初始化的模拟输出。

本报告直接在会话中提供，适合保存为 `docs/INDEPENDENT_AUDIT_REPORT.md`。依据只读要求，本轮未向仓库写入报告。

---

## 四、基线与仓库完整性

### 4.1 Git 基线

本轮开始和结束均核对提交及工作区。

```bash
git rev-parse HEAD
git rev-parse origin/main
git rev-parse 'HEAD^{tree}'
git status --porcelain=v1 --untracked-files=all
git diff --exit-code
git diff --cached --exit-code
git fsck --full --no-dangling
```

最终结果：

```text
HEAD
607d7c1e612ba66f5f2eeb5c1f7d70a306eabb1c

origin/main
607d7c1e612ba66f5f2eeb5c1f7d70a306eabb1c

HEAD^{tree}
e002c02ea326c3060b753ba54f2372ba4dbab547

git status --porcelain=v1 --untracked-files=all
<empty>

git diff
<empty>

git diff --cached
<empty>

git fsck
<empty>
```

**基线成立。**

`origin/main` 是本地远程跟踪引用。本机网络受限，本轮确认该引用的值与目标 SHA 完全一致。远端服务器的实时状态未通过联网再次取证。

仓库另有三个审计开始前已经存在的 ignored 原生动态库，分别属于 HPC、ANN 和 CPU SIMD。未将其计入当前 Git 提交的 480 个对象。

### 4.2 全部跟踪文件对象

| 文件类型 | 数量 |
|---|---:|
| Python | 108 |
| JSON | 205 |
| Markdown | 76 |
| MP3 | 46 |
| Verilog | 19 |
| CUDA | 11 |
| C++ | 6 |
| Shell | 2 |
| PDF | 2 |
| TXT | 2 |
| HTML | 1 |
| 无扩展名 | 2 |
| **合计** | **480** |

对每个文件重新读取原始字节，按照 Git blob 对象格式计算 SHA-1，与 `git ls-tree -rz` 的目标对象逐项比较。

可复现的核心脚本：

```python
import hashlib
import subprocess
from pathlib import Path

target = "607d7c1e612ba66f5f2eeb5c1f7d70a306eabb1c"

tree = subprocess.check_output(
    ["git", "ls-tree", "-rz", target]
)

count = 0
for item in tree.split(b"\0"):
    if not item:
        continue

    meta, name = item.split(b"\t", 1)
    expected = meta.split()[2].decode()
    data = Path(name.decode()).read_bytes()

    actual = hashlib.sha1(
        b"blob " + str(len(data)).encode() + b"\0" + data
    ).hexdigest()

    assert actual == expected, name
    count += 1

assert count == 480
print(count)
```

**实测 480/480 一致，0 个内容偏差。**

### 4.3 `573556c..607d7c1` 全部增量

对 15 个变化文件分别读取旧 Git blob，解析 unified diff 的所有 hunk，在内存中重放后与目标工作树逐字节比较。

| 文件 | 新增 | 删除 | 重放 |
|---|---:|---:|---|
| `README.md` | 1 | 0 | PASS |
| `allint4/inference/backend_ops.py` | 103 | 49 | PASS |
| `allint4/inference/convert.py` | 4 | 1 | PASS |
| `allint4/inference/kv_cache.py` | 89 | 21 | PASS |
| `allint4/systems/bitplane_store.py` | 5 | 5 | PASS |
| `allint4/ucmc/auto_kv_budget.py` | 57 | 17 | PASS |
| `allint4/ucmc/ucmc_clean_engine.py` | 31 | 7 | PASS |
| `allint4/ucmc/ucmc_converter.py` | 48 | 9 | PASS |
| `benchmarks/hpc/exp_hpc_dom_accel_true_fp64_unlock.py` | 2 | 2 | PASS |
| `docs/audit/R1_649dfac_REJECT.md` | 1,652 | 0 | PASS |
| `docs/audit/R2_795b497_REJECT.md` | 2,524 | 0 | PASS |
| `docs/audit/R3_573556c_REJECT.md` | 2,536 | 0 | PASS |
| `docs/audit/README.md` | 12 | 0 | PASS |
| `hardware/kernels/fused_triton_w4a16_w8a16.py` | 8 | 3 | PASS |
| `hardware/kernels/dom_accel_triton_ops.py` | 65 | 12 | PASS |
| **合计** | **7,137** | **126** | **15/15** |

额外验证：

```bash
git diff 573556c..607d7c1 -- 'hardware/rtl_*' tests
```

输出为空。

因此，本轮 RTL 与测试目录在 Git 对象层面均保持不变。

`git diff --check 573556c..607d7c1` 有 4 条 Markdown 行尾空白提示，具体位于：

- `README.md:24`
- `docs/audit/R1_649dfac_REJECT.md:3–4`
- `docs/audit/R2_795b497_REJECT.md:220`

均属于 Markdown 强制换行形式，本轮未将其判为功能缺陷。

---

## 五、全量既有测试

### 5.1 测试结果

| 文件 | 执行数量 | 结果 |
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
| `tests/test_core.py` | 6 | PASS |
| `tests/test_allint4_hpc.py` | 11 | PASS |
| `tests/test_bitplane_and_q32.py` | 8 | PASS |
| `tests/test_v22_training_and_ucmc.py` | 11 | PASS |
| `tests/test_bitplane_ann.py` | 12 | PASS |
| **合计** | **159** | **PASS** |

计数分解：

\[
104+7+36+12=159
\]

其中 3DGS、ANN 保留脚本式测试入口的计数规则。硬件条件不满足时跳过的内部 GPU 分支没有记为 GPU 验证成功。

### 5.2 补充实测

| 项目 | 结果 |
|---|---|
| 108 个 Python 文件内存 `compile()` | 全部通过 |
| 两个 Shell 脚本 `bash -n` | 全部通过 |
| Epoch-RCU 并发升级与驱逐交错 | 25 组交错通过 |
| BitPlane-FS HF 故障注入 | 内存文件系统下通过 |
| BitPlane-FS 写锁互斥 | 实际 flock 调用通过 |
| OrthFisher FP32、BF16 状态恢复 | 既有回归通过 |
| DD106 与 `DoubleDouble` 相关既有测试 | 通过 |
| HPC 推荐的 `certified_exact=True` 调用 | CPU 通过 |
| 真实 Qwen3、Llama | 模型前向及专项检查均实际执行 |
| `tests/smoke_cpu.py` | 内存 I/O 模式通过 |
| CleanEngine 36 层持久存储去重 | 首次、续次均通过 |

### 5.3 CPU 烟测

本轮保留 `tests/smoke_cpu.py` 的模型配置与全部原始断言，实际执行转换器、runner 和 verifier。

结果摘要：

```text
convert
hooked=14
d_RoPE=16

run
banned=0/0

Gate 1 Sandbox
banned_gemm=0
banned_sdpa=0
PASS

Gate 2 Causal
rev17=0.00e+00
rev32=0.00e+00
PASS

Gate 3 Cache
pos31=0.00e+00
pos35=0.00e+00
PASS

Gate 5 Gen
16 tokens generated
```

原烟测通过后，使用同一个已完成转换的真实 Llama 模型增加 G13 掩码测试，复现了 R4-P1-11。

这证明现有烟测的覆盖范围尚未包含本次发现的生产入口回归。

---

## 六、RTL 综合与形式化验证

### 6.1 全 RTL 综合

**证据等级 A-Synth**

本轮重新执行：

```yosys
read_verilog hardware/rtl_*/*.v
hierarchy -check
synth -noabc
check -assert
stat
```

| 指标 | 结果 |
|---|---:|
| Verilog 文件 | 19 |
| RTL module 声明 | 42 |
| 读取及层次检查 | PASS |
| 综合 | PASS |
| `check -assert` | PASS |
| 独立警告 | 19 |
| 警告累计 | 45 |
| 实测运行时间 | 约 105.13 秒 |
| Yosys 日志标识 | `f8b973eb8e` |

警告存在。综合结果不能标记为零警告，也不构成标准单元 PDK 时序收敛证明。

### 6.2 FIFO 与 cluster4

**证据等级 A-SAT**

目标模块：

```text
cluster4_i4c_pipe4_arb4_sh7
```

目标文件：

```text
hardware/rtl_int4_datapath/cluster4_i4c_pipe4_arb4_sh7.v
```

本轮重新构造并执行内部状态检查、独立参考逻辑及 FIFO 环形关系验证。

| SAT | 性质 | 结果 |
|---|---|---|
| S01 | 原子接受恒等式、grant one-hot、禁止空队列 grant | SUCCESS |
| S02 | `stall_out=1` 蕴含 `push_ok=0` | SUCCESS |
| S03 | 合法计数范围及四路下一拍计数守恒 | SUCCESS |
| S04 | 前四拍持续背压时第五拍解除 | SUCCESS |
| S05 | 四路全满且保持全部请求，限定时域内解除并接受 | SUCCESS |
| S06 | 历史双事务反例，最终累加 136 | SUCCESS |
| S07 | 六笔不同标签负载、37 拍端到端守恒，结果 552 | SUCCESS |
| S08 | reset 后空队列、有效标志和环形关系成立 | SUCCESS |
| S09 | 任意合法环形状态下未消费槽位不被覆盖，读出 payload 正确 | SUCCESS |
| S10 | 一步指针推进、计数、环形关系及全部槽位 payload 更新 | SUCCESS |

**FIFO 10/10 SUCCESS。**

本轮日志标识为 `755e64d1a3`。

其中 S03、S09、S10 对合法状态施加明确前提。S06、S07 为定向有界时序证明。各项证明的量词与初始状态约束保留，不将这些有限性质扩大解释为所有系统级状态下的无限时域正确性。

### 6.3 E8M0、Q32 与 H128

| SAT | 性质 | 结果 |
|---|---|---|
| S11 | E8M0 step 子电路与独立 520-bit 扩展参考等价 | SUCCESS |
| S12 | 极端次正规向量 `w_out=744`，seed 自由 | SUCCESS |
| S13 | 原始标准向量 `w_out=-24` | SUCCESS |
| S14 | `m=-63.75` 分支一 | SUCCESS |
| S15 | `m=+63.75` 分支一 | SUCCESS |
| S16 | unsigned `v=127.75` 分支一 | SUCCESS |
| S17 | 次正规下界 `-126` 半量上舍入 | SUCCESS |
| S18 | `m=-63.75` 分支二 | SUCCESS |
| S19 | `m=+63.75` 分支二 | SUCCESS |
| S20 | unsigned `v=127.75` 分支二 | SUCCESS |
| S21 | 次正规下界 `-126` 半量下舍入 | SUCCESS |
| S22 | Q32 溢出后 sticky 状态保持的七拍轨迹 | SUCCESS |
| S23 | 任意已置位状态下一拍保持 | SUCCESS |
| S24 | reset 后清除 `ood_flag` | SUCCESS |
| S25 | H128 第 136 拍输出 `4194176` | SUCCESS |

其余 15 项证明日志标识为 `80f808d7bd`。

S11 覆盖的组合输入域包括：

- signed 10-bit `net_sh`
- 7-bit `m_mag_c`
- 8-bit `v_q_new`
- 4-bit `lr_sh`
- 正负符号

### 6.4 形式化总账

| 分类 | SAT 数量 | 成功 | 失败 |
|---|---:|---:|---:|
| Cluster4 / FIFO | 10 | 10 | 0 |
| E8M0 | 11 | 11 | 0 |
| Q32 | 3 | 3 | 0 |
| H128 | 1 | 1 | 0 |
| **总计** | **25** | **25** | **0** |

**本轮确认 RTL P0 继续保持关闭。**

R3 报告记录的七个 UCMC 模块、1,280 个时钟步及 161,440 个输出位的门级差分结果，因 RTL 与对应既有测试未发生变更，可作为历史回归证据保留。本轮重新执行了综合与上述 25 项 SAT，没有重新生成完整的 161,440-bit 门级差分轨迹。

### 6.5 Clang 验证

采用 C++17、关闭浮点收缩、仅语法检查的方式。

| 文件 | 结果 |
|---|---|
| `allint4/hpc/allint4_hpc_ext.cpp` | PASS |
| `allint4/systems/bitplane_ann_core.cpp` | PASS |
| `hardware/kernels/cpu_simd_g128_gemm.cpp` | PASS |
| `hardware/kernels/spartan_hyrax_bn254.cpp` | PASS |
| `hardware/kernels/dom_accel_triton_ops.py` | 缺少 `xpu/runtime.h` |
| `hardware/kernels/dom_accel_triton_ops.py` | 缺少 `xpu/runtime.h` |

后两项属于本机缺少某国产芯片 SDK 的验证边界，未判为源代码编译错误，也未计入 Clang 通过数。

---

## 七、G1–G13 逐项验收矩阵

本节将上一轮原始反例的复跑结果，与本轮扩大输入域、切换生产入口后的结果分别记录。

| 验收门 | 原始定向验收 | 扩展对抗结果 | 最终状态 |
|---|---|---|---|
| G1 | 新账本正确识别静态上限及 scope | 历史账本、SWA 自定义规格错误判安全 | **未闭环** |
| G2 | 实际分组、混合分组、真实 packed bytes 与 Bootstrap 通过 | 部分描述性元数据仍保留旧值 | **核心验收通过** |
| G3 | 零输入恢复为 0，BF16 KV 常量恢复 | 单位结果偏差、CPU 新溢出、Triton prefill 旧溢出 | **未闭环** |
| G4 | Converter 转换和反量化均拒绝原非法结果 | CleanEngine 直接构造仍产生 Inf | **未闭环** |
| G5 | 原四维 batch/head 隔离通过 | 三维广播掩码仍泄漏 | **未闭环** |
| G6 | 混合行掩码退出 Flash，全开与因果正确分类 | 分类器原验收保持通过 | **通过** |
| G7 | 一维和 Q=1 广播分类为线性空间 | 131,072 长度实测通过 | **通过** |
| G8 | raw 释放、克隆、去重物理字节通过 | CUDA tail 遗失，非标准 D 的 manifest 位宽错误 | **跨层未闭环** |
| G9 | `is_causal=False` 单 token 幂等，清理后拒绝 | 原例与输入变异对照通过 | **通过** |
| G10 | 指定多块 PV 原反例全部归零 | 非零 QK 默认缩放时出现输出差异 | **端到端未闭环** |
| G11 | package 与独立顶层导入均成功 | CPU 代理及 Flash 分派入口通过 | **通过** |
| G12 | 淘汰后默认 RoPE 与显式位置一致 | 左 padding 掩码在淘汰后失效 | **跨层未闭环** |
| G13 | 未修改 Transformers 的两模型直接代理测试通过 | 生产 runner 的全局替换绕过修复 | **未闭环** |

### 7.1 G1 原始压力例

使用 R3 的 Llama 配置：

```python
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
```

实测：

| 指标 | R4 |
|---|---:|
| HBM | 192 GiB |
| 最大静态占比 | 0.90 |
| 安全 token 数 | 649,728 |
| 请求 token 数 | 655,360 |
| 预估峰值 | 182.750 GiB |
| 静态占用 | 174.245 GiB |
| 静态上限 | 172.800 GiB |
| 静态超额 | 约 1.445 GiB |
| `scope` | `workload_requests` |
| `verdict` | **OOM_RISK** |

额外采用 1,000 组随机有效的新账本，分别检查安全 token 数和增加 64 tokens 的结果，共 2,000 次独立静态及峰值公式对照，通过。

### 7.2 G2 物理容器与 Bootstrap

小维度和混合维度实测：

| 权重形状 | 实际核心分组 | `packed_bytes` | 有效核心位宽 |
|---|---|---:|---:|
| `[64,64]` | 64 | 2,304 | 4.5000 |
| `[64,65]` | 64 | 4,608 | 8.8615 |
| 三个 64 行矩阵，K 为 64、128、65 | `mixed`，使用 `[64,128]` | 11,264 | 5.4786 |

再以真实八层 Llama 完整 BF16 权重执行转换。

| 请求分组 | 实际打包字节 | Bootstrap 安全 token 数 |
|---:|---:|---:|
| 128 | 4,238,336 | 41,516,288 |
| 64 | 4,484,096 | 41,516,224 |
| 32 | 4,975,616 | 41,515,968 |
| 16 | 5,958,656 | 41,515,520 |

逐张量计算的物理打包字节与公开 `packed_bytes` 一致。分组减小时额外 scale 存储正确进入容量计算。

G2 的主要数字闭环成立。

### 7.3 G5、G6、G7 掩码专项

原四维掩码对照实测覆盖：

- `B=2,H=1`
- `B=1,H=2`
- `B=2,H=2`
- bool 掩码
- float / `-Inf` 掩码
- 另一 batch/head 的当前 query 行
- 另一 batch/head 的未来 query 行

原反例中指定位置的输出均保持：

```text
0.025811249390244484
```

G6 混合掩码：

```python
mask = torch.tensor([
    [True,  False, False],
    [True,  True,  True ],
    [True,  True,  True ],
])
```

| 掩码 | Flash launcher 捕获 |
|---|---|
| 完全开放 | `causal=0` |
| 标准下三角 | `causal=1` |
| 混合全开、因果行 | 不进入快速路径 |

混合例的 CPU 首通道输出为：

```text
[-5.3644e-07, 3.3319e-01, 3.3319e-01]
```

G7 使用 `TorchDispatchMode` 记录分类阶段的最大单个物理 storage，在进入实际注意力计算前停止追踪。

| Tk | 1D bool | 1D float | `[1,1,1,T]` bool | `[1,1,1,T]` float |
|---:|---:|---:|---:|---:|
| 1,024 | 8,192 B | 8,192 B | 8,192 B | 8,192 B |
| 4,096 | 32,768 B | 32,768 B | 32,768 B | 32,768 B |
| 32,768 | 262,144 B | 262,144 B | 262,144 B | 262,144 B |
| 131,072 | 1,048,576 B | 1,048,576 B | 1,048,576 B | 1,048,576 B |

这些指定输入的分类阶段最大单个临时 storage 为 `8×Tk` 字节，原平方级分配问题已经修复。

### 7.4 G8、G9 驻留存储与封块

独立遍历 layer 实际持有的所有 Tensor storage，按设备和数据指针去重。

| 场景 | update 后 | SDPA 后 | 显式 clear 后 |
|---|---:|---:|---:|
| T=32，D=32，BF16 | 5,648 | 5,648 | 1,552 |
| T=33，D=32，BF16 | 5,776 | 1,680 | 1,680 |
| T=64，D=32，BF16 | 11,296 | 7,200 | 3,104 |
| T=65，D=32，BF16 | 11,424 | 3,232 | 3,232 |
| T=1,025，D=32，BF16 | 180,864 | 49,792 | 49,792 |
| T=32,768，D=128，BF16 | 22,003,712 | 5,242,880 | 5,226,496 |
| T=32,769，D=128，BF16 | 22,004,224 | 5,227,008 | 5,227,008 |
| 4,096-token 父张量切出 3 tokens，D=32 | 384 | 384 | 384 |

单位均为字节。

上述测试中：

```python
layer.physical_storage_bytes() == resident_bytes(layer)
```

成立。

完整多块 prefill 另在 `T=33,64,65,129,256,257,1025` 下实际执行。封块边界保留至多一个紧凑 raw 块，存在未封块尾部时释放多余 raw。

G9 原始单 token 非因果解码实测：

```text
第一次             0.08315885066986084
第二次             0.08315885066986084
修改调用者原 K/V 后  0.08315885066986084
clear_recent_raw 后 ValueError
```

原始输入所有权和重复调用幂等性修复成立。

### 7.5 G10 Domestic-Accel PV 原始反例

使用实际 Triton 源码函数体重放：

- `_rnear`
- `_e5m3_ceil_t`
- `_decode_e5m3_u8_t`
- `_pow2_comp_exp_t`
- `_exp2_i32_t`
- `_dom_accel_prep_qr_k`
- `_dom_accel_prep_qb_k`
- `_dom_accel_qkt_sealed_k`
- `_dom_accel_tail_qkt_k`
- `_dom_accel_prep_p_blk_k`
- `_dom_accel_pv_sealed_k`
- `_dom_accel_tail_pv_k`
- `resolve_dom_accel_decode_k_plan`
- `_triton_dom_accel_u8_kv_decode_sdpa_impl`

对其中 load、store、mask、指针偏移、bitcast、整数转换和归约提供 CPU 对应语义。

511 个半整数或整数舍入点与 `torch.round` 比较，差异为零。

原始 `Q=K=0`、`v[...,0]=0.5`、`v[...,1]=15` 的重放结果：

| T | Domestic-Accel 源码重放首通道 | 通用路径首通道 | 最大绝对差 |
|---:|---:|---:|---:|
| 2 | −0.017578125 | −0.017578125 | 0 |
| 4 | −0.017578125 | −0.017578125 | 0 |
| 16 | −0.017578125 | −0.017578125 | 0 |
| 31 | 0.029800415 | 0.029800415 | 0 |
| 32 | −0.017578125 | −0.017578125 | 0 |
| 33 | −0.017578125 | −0.017578125 | 0 |
| 34 | −0.017578125 | −0.017578125 | 0 |
| 48 | −0.017578125 | −0.017578125 | 0 |
| 63 | 0.005735125 | 0.005735125 | 0 |
| 64 | −0.017578125 | −0.017578125 | 0 |
| 65 | −0.017578125 | −0.017578125 | 0 |
| 95 | −0.002117759 | −0.002117759 | 0 |

R3 的 `T=33` 独立概率反例也已经恢复一致：

```text
Domestic-Accel replay    0.21253551542758942
portable       0.21253551542758942
absolute diff  0
```

对同组长度使用随机 V、零 QK 的扩展重放，也得到零差异。

原 PV 修复成立。完整 QK 的新反例见 R4-P1-09。

### 7.6 G12、G13 真实 Transformers 5.27.1

两个模型均采用真实随机初始化的 Transformers 实现。

```python
torch.manual_seed(795)

cfg = Config(
    vocab_size=128,
    hidden_size=128,
    intermediate_size=256,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
)

model = Model(cfg).eval()
```

ColdCache 使用：

```python
UCMCSurpriseColdCache(
    2, 32, torch.device("cpu"),
    W_ctx=32,
    M_cold=16,
)
```

| 模型 | 默认 RoPE 观测 | 显式 RoPE 观测 | logits 最大差 |
|---|---|---|---:|
| Qwen3 | `[63,64,65]` | `[63,64,65]` | 0 |
| Llama | `[63,64,65]` | `[63,64,65]` | 0 |

未执行 `run.py` 全局 SDPA 替换时，G13 直接代理结果如下。

| Prefill 长度 | Qwen3 无掩码与全开掩码最大差 | Llama 无掩码与全开掩码最大差 |
|---:|---:|---:|
| 31 | 0 | 0 |
| 32 | 0 | 0 |
| 33 | 0 | 0 |
| 63 | 0 | 0 |
| 64 | 0 | 0 |

直接代理对 `dropout_p=0.5` 正确抛出 `ValueError`。

生产加载入口仍存在独立回归，详见 R4-P1-11。

---

# 八、必须修复问题与最小反例

以下脚本均以仓库根目录为工作目录。运行时须设置 `PYTHONDONTWRITEBYTECODE=1`。依赖 Torch 的脚本使用本机已安装 Torch 环境，模型脚本使用 Transformers 5.27.1。

---

## R4-P1-01　真实旧账本进入当前检查器后仍会错误判为 SAFE

**严重度 P1 · 证据 A-CPU**

### 位置

- `allint4/ucmc/auto_kv_budget.py:370–381`
- `allint4/ucmc/auto_kv_budget.py:437–450`
- `allint4/ucmc/auto_kv_budget.py:480`
- `allint4/ucmc/auto_kv_budget.py:491–521`

### 根因

当前程序仅在账本同时具备 `static_cap_bytes` 和 `weights_bytes` 时执行静态约束。

字段缺失时，第 446–449 行执行：

```python
static_cap_bytes = 0.90 * hbm_bytes
proj_static_bytes = 0.0
static_overflow_bytes = -1.0
```

上一不可变提交实际生成的 `memory_ledger_bytes` 不包含这两个新增静态字段。

当前函数接收旧账本后，直接将未验证的静态占用当作零处理。

### 最小复现

```python
import subprocess
import sys
import types
import allint4.ucmc.auto_kv_budget as kv

old = types.ModuleType("r3kv")
sys.modules[old.__name__] = old

exec(
    subprocess.check_output([
        "git", "show",
        "573556c:allint4/ucmc/auto_kv_budget.py",
    ]),
    old.__dict__,
)

for mod in (old, kv):
    spec = mod.ModelKVSpec(
        "audit", "gqa", 32, 32, 4096, 32, 128
    )

    ledger = mod.compute_deterministic_kv_budget(
        192, 1, spec, 3914072064.0,
        max_ctx_len=131072,
        max_running_reqs=5,
    )

    result = kv.check_concurrent_kv_workload(
        ledger, 131072, 5
    )

    print(
        ledger["safe_max_total_tokens"],
        result["verdict"],
        result["projected_static_gib"],
        result["projected_peak_gib"],
    )
```

### 实测

```text
649728 SAFE      0.000    182.75
649728 OOM_RISK  174.245  182.75
```

第二个独立例：

```python
ledger = old.compute_deterministic_kv_budget(
    192, 4,
    old.FLAGSHIP_KV_SPECS["mla_moe_600b"],
    65 * kv.GIB,
    max_running_reqs=8,
)

print(ledger["safe_max_total_tokens"])
print(kv.check_requested_kv_tokens(
    ledger, 47673280
)["verdict"])
```

结果：

```text
47673216
SAFE
```

用本提交生成同参数账本时，得到 `OOM_RISK`，静态超额约 98,297.6 字节。

### 修复验收条件

旧账本缺少精确静态字段时，应可靠重建约束，或明确返回不可验证状态。不得对无法建立静态安全性的输入签发 `SAFE`。

---

## R4-P1-02　SWA 规格使同一合法容量在两个检查入口相差 4 GiB

**严重度 P1 · 证据 A-CPU**

### 位置

- `allint4/ucmc/auto_kv_budget.py:152–153`
- `allint4/ucmc/auto_kv_budget.py:177–207`
- `allint4/ucmc/auto_kv_budget.py:289–307`

### 根因

`ModelKVSpec` 支持 `sliding_window` 与 `swa_bytes_per_token_per_rank`。

求解初始池容量时仅使用：

```python
swa_bytes = (
    float(max_running_reqs)
    * float(model_spec.swa_bytes_per_req)
)
```

当调用者通过滑窗长度和每 token 字节描述 SWA，而 `swa_bytes_per_req` 保持默认值时，初始预算计入零字节。

随后，显式请求检查重新推导 SWA 存储，得到非零值。默认池容量检查则在第 293–294 行提前返回。

### 最小复现

```python
from allint4.ucmc.auto_kv_budget import *

spec = ModelKVSpec(
    "mix", "gqa",
    32, 16, 4096, 8, 128,
    sliding_window=4096,
    swa_bytes_per_token_per_rank=32768.0,
)

ledger = compute_deterministic_kv_budget(
    80, 1, spec, 20 * GIB,
    max_ctx_len=131072,
    max_running_reqs=32,
)

n = 32 * 45632

for result in (
    check_requested_kv_tokens(ledger, n),
    check_concurrent_kv_workload(ledger, 45632, 32),
    check_requested_kv_tokens(
        ledger, request_lengths=[45632] * 32
    ),
):
    print(
        result["scope"],
        result["allocated_tokens_page_aligned"],
        result["projected_static_gib"],
        result["projected_peak_gib"],
        result["verdict"],
    )
```

### 实测

```text
pool_capacity_within_ledger_max_ctx
1460224 68.236 76.768 SAFE

workload_requests
1460224 72.236 80.768 OOM_RISK

workload_requests
1460224 72.236 80.768 OOM_RISK
```

独立复算：

\[
32\times4096\times32768
=4,294,967,296\ \mathrm{B}
=4\ \mathrm{GiB}
\]

本例的每个请求均未超过账本最大上下文，运行请求数也未超过账本最大并发数，且页对齐 token 总量完全相同。

当前 `safe_max_total_tokens=1,461,184`，`feasible_zero_oom=True`，账本却记录 `swa_bytes=0`。

### 修复验收条件

在初始预算、池级检查、单请求检查及并发检查间共用一致的 SWA 规格归一化方法。若要求调用者必须预先填充固定 SWA 字节，应对不完整规格显式验证并拒绝。

---

## R4-P1-03　CleanEngine 新收缩顺序使有限数学结果溢出

**严重度 P1 · 证据 A-CPU**

### 位置

- `allint4/ucmc/ucmc_clean_engine.py:258–289`
- `hardware/kernels/fused_triton_w4a16_w8a16.py:186–205`

### 原始 G3 复跑

```python
import torch
from allint4.ucmc import ucmc_clean_engine as ce

A = 2.0 ** 125

with torch.no_grad():
    for dtype in (torch.float32, torch.bfloat16):
        w = torch.nn.Linear(
            128, 1, bias=False, dtype=dtype
        )
        w.weight.fill_(A)
        f = ce.UCMCFusedInt4Linear(w)

        x = torch.zeros(2, 128, dtype=dtype)
        x[1, 0] = 1.0 / A

        print(w(x))
        print(f(x))
```

结果：

| dtype | 原始输出 | 当前量化输出 |
|---|---|---|
| FP32 | `[0,1]` | `[0,1.0000005960464478]` |
| BF16 | `[0,1]` | `[0,1.015625]` |

原始 NaN 已修复，用户要求的单位输出尚未精确恢复。

常量 KV 逆旋转结果：

| 输出 dtype | 恢复值与 \(2^{125}\) 比值 |
|---|---:|
| BF16 | 1.0 |
| FP32 | 1.0000008344650269 |

仅凭这些有限舍入误差，还需要结合量化误差规范判断严重度。以下新增溢出反例直接构成 P1。

### 新的最小反例

```python
import torch
from unittest.mock import patch
from allint4.ucmc import ucmc_clean_engine as ce

with torch.no_grad():
    for dtype in (torch.float32, torch.bfloat16):
        w = torch.nn.Linear(
            128, 1, bias=False, dtype=dtype
        )
        w.weight.fill_(1.0 / 128)

        f = ce.UCMCFusedInt4Linear(w)
        x = torch.full(
            (1, 128), 2.0 ** 122, dtype=dtype
        )

        print(dtype, w(x).item(), f(x).item())

        with patch.object(
            ce, "fused_w4a16_linear", None
        ):
            print("alternate", f(x).item())
```

实测：

```text
float32
5.316911983139664e+36
inf
alternate inf

bfloat16
5.316911983139664e+36
inf
alternate inf
```

对应的精确数学结果：

\[
\sum_{i=1}^{128}2^{122}\frac1{128}
=2^{122}
\]

FP32 原始结果有限，BF16 原始结果有限。

当前实现的主要中间量：

```text
Hadamard 激活最大值     约 6.0154e37
INT4 主数字             7
scale                   0.012626917101442814
```

在乘 scale 之前：

\[
6.0154\times10^{37}\times7
\gt \mathrm{FP32}_{\max}
\]

第 285–286 行和另一文件第 202 行的收缩顺序导致中间溢出。

### 修复验收条件

两种 CPU 入口均应处理大权重和大激活的双向数值范围。需要对中间收缩实施可恢复的指数归一化，或对超出可证明范围的运算明确拒绝。不得返回静默 Inf。

---

## R4-P1-04　Triton prefill 仍保留极值权重展开溢出

**严重度 P1 · 证据 B-Replay、C-Static、H-Pending**

### 位置

`hardware/kernels/fused_triton_w4a16_w8a16.py`

- 第 111 行
- 第 142–149 行
- 第 186–192 行
- 第 213 行
- 第 230–247 行

当 `M>4`、`K=128`、`gsize=128`、FP16/BF16、Triton 可用且张量位于 CUDA 时，执行 `_w4a16_fused_gemm_kernel`。

其核心计算仍然为：

```python
sc = tl.load(...).to(dot_dtype)

w_lo = (
    ((qw & 0x0F).to(tl.int32) - 8)
    .to(dot_dtype) * sc[:, None]
).trans()

acc += tl.dot(x_lo, w_lo, out_dtype=tl.float32)
```

### 最小物理算式复现

```python
import torch
from allint4.ucmc import ucmc_clean_engine as ce

with torch.no_grad():
    for dtype, A in (
        (torch.bfloat16, 2.0 ** 125),
        (torch.float16, 8192.0),
    ):
        w = torch.nn.Linear(
            128, 1, bias=False, dtype=dtype
        )
        w.weight.fill_(A)

        f = ce.UCMCFusedInt4Linear(w)
        x = torch.zeros(5, 128, dtype=dtype)

        digit = (f.qweight[0, 0].int() & 15) - 8
        decoded = (
            digit.to(dtype)
            * f.scales[0, 0].to(dtype)
        )

        print(
            dtype,
            f.scales[0, 0].item(),
            digit.item(),
            decoded.item(),
            (decoded * x[0, 0]).item(),
        )
```

实测：

```text
bfloat16  6.874747581109498e+37  7  inf  nan
float16   13240.2822265625       7  inf  nan
```

尤其是 FP16 全权重 8192 的输入，本身完全可由 FP16 表示。Hadamard 变换扩大动态范围后，Triton prefill 对权重的重新展开超过了 FP16 上限。

本轮在 CPU 上验证了真实 packed digit、真实 scale 和对应类型转换算式。尚未在 NVIDIA 硬件上执行 `tl.dot`。

### 修复验收条件

保证 GEMV、GEMM、CPU fallback 和 CleanEngine 直接回退对同一物理包具有一致的有限性约束。增加 `M=4/5` 两侧的切换测试，以及 BF16、FP16 两组上述零输入反例。

---

## R4-P1-05　AWQ 的防护没有覆盖 CleanEngine 直接构造入口

**严重度 P1 · 证据 A-CPU**

### 位置

- `allint4/ucmc/ucmc_clean_engine.py:203–210`
- `allint4/ucmc/ucmc_clean_engine.py:227–250`
- `allint4/ucmc/ucmc_clean_engine.py:258–289`
- `allint4/ucmc/ucmc_clean_engine.py:416–423`

对照已经修复的入口：

- `allint4/ucmc/ucmc_converter.py:995–1004`
- `allint4/ucmc/ucmc_converter.py:1135–1143`

本轮确认 R3 的原始 converter 反例已经在转换阶段抛出 `ValueError`。另外构造合法物理包后将逆 AWQ scale 改为危险值，反量化也会明确拒绝。

直接使用 `UCMCFusedInt4Linear` 时，未实施等效检查。

### 最小复现

```python
import torch
from allint4.ucmc import ucmc_clean_engine as ce

A = 2.0 ** 125

with torch.no_grad():
    for dtype in (torch.float32, torch.bfloat16):
        w = torch.nn.Linear(
            4, 1, bias=False, dtype=dtype
        )
        w.weight.copy_(
            torch.tensor([[0.0, A, A, A]])
        )

        s = torch.tensor([1e-4, 1.0, 1.0, 1.0])
        f = ce.UCMCFusedInt4Linear(
            w, awq_scale=s
        )

        x = torch.tensor(
            [[1.0, 0.0, 0.0, 0.0]],
            dtype=dtype,
        )

        print(dtype, w(x), f(x))
```

实测：

```text
float32   tensor([[0.]])  tensor([[inf]])
bfloat16  tensor([[0.]])  tensor([[inf]])
```

禁用 `fused_w4a16_linear` 后重复运行，仍返回 Inf。

原始第一列严格等于零，输入只激活该列，正确输出为零。AWQ 放大后的量化残差产生了非有限结果。

### 修复验收条件

统一 converter、CleanEngine 直接构造及 `_default_convert_to_final_v2` 使用的逆 AWQ 有限性校验。R3 原反例必须在所有公开转换入口得到有限结果或明确拒绝。

---

## R4-P1-06　三维掩码广播维度不一致，导致跨样本干扰与被遮蔽 K 泄漏

**严重度 P1 · 证据 A-CPU**

### 位置

`allint4/inference/backend_ops.py`

- 第 1253–1263 行
- 第 1319–1325 行
- 第 1384–1387 行
- 第 1677–1693 行

### 根因

对于 `[H,Tq,Tk]` 三维掩码，在 `B=H` 时，分类器优先执行：

```python
if int(m_dev.shape[0]) == B:
    m_4d = m_dev.unsqueeze(1)
```

因此分类阶段将首维视为 batch。

实际 `scores.masked_fill()` 和浮点加法继续使用原三维掩码。按照 PyTorch 广播规则，该首维与 head 维对应。

由此，分类器选择的 Blk32 / per-token 量化方式与实际遮蔽目标发生错位。

### 最小反例 A　改变另一 head 的掩码影响本 head

```python
import torch
from allint4.inference.backend_ops import (
    portable_blk32_e5m3_q2p2_sdpa as sd
)

q, k, v = torch.zeros(3, 2, 2, 34, 32)

q[..., 16] = 1
k[:, :, 0, 16] = 1
k[:, :, 31, 16] = -100
v[:, :, 0, :] = 1

m = torch.ones(2, 34, 34, dtype=torch.bool).tril()

for visible in (True, False):
    m[1, 32, 0] = visible

    a = sd(q, k, v, attn_mask=m, scale=1)
    b = sd(q, k, v, attn_mask=m[None], scale=1)

    print(a[1, 0, 32, 0].item())
    print(b[1, 0, 32, 0].item())
```

实测：

| 其他 head 的 key 0 | 三维掩码结果 | 显式四维广播结果 |
|---|---:|---:|
| 可见 | 0.025811249390244484 | 0.025811249390244484 |
| 遮蔽 | **0.0806933343410492** | 0.025811249390244484 |

bool 和 float / `-Inf` 均可复现。

### 最小反例 B　已经遮蔽的 K 改变输出

复用以上 Q/K/V：

```python
m = torch.ones(2, 34, 34, dtype=torch.bool).tril()
m[1, 32, 31] = False

for value in (0.0, -100.0):
    k[:, :, 31, 16] = value

    a = sd(q, k, v, attn_mask=m, scale=1)
    b = sd(q, k, v, attn_mask=m[None], scale=1)

    print(a[0, 1, 32, 0].item())
    print(b[0, 1, 32, 0].item())
```

实测：

| 已遮蔽 key 31 的值 | 三维掩码结果 | 显式四维广播结果 |
|---|---:|---:|
| 0 | 0.07940208911895752 | 0.0806933343410492 |
| −100 | **0.025811249390244484** | 0.0806933343410492 |

同一位置明确遮蔽了 key 31。仅改变被遮蔽 key 的值，输出仍显著改变。

### 修复验收条件

为所有支持的掩码维度建立唯一规范化结果，并在分类、不可逆历史块检查、实际 softmax 遮蔽三个阶段使用同一个规范化语义。对不能无歧义解释的特殊布局应明确拒绝。

---

## R4-P1-07　CUDA Flash 在封块加尾块的输入上丢失尾部 K/V

**严重度 P1 · 证据 B-Dispatch、C-Static、H-Pending**

这是本轮原始 KV 存储重构引入的明确跨层回归。

### 位置

`allint4/inference/kv_cache.py`

- 第 301–329 行

`allint4/inference/backend_ops.py`

- 第 1452–1466 行
- 第 1489–1500 行
- 第 1525–1538 行

`hardware/kernels/cuda_flash_decode_u8_kv.cu`

- 第 116–119 行
- 第 264–286 行
- 第 321 行
- 第 364–365 行
- 第 625–629 行

`hardware/kernels/cuda_flash_prefill_u8_kv.cu`

- 第 525 行
- 第 553–556 行
- 第 615–618 行
- 第 642–643 行
- 第 657–658 行

### 根因

本轮新 KV 实现将已封块部分和尾部独立克隆。

对于 `T=33`：

```text
sealed blocks       1
_recent_raw_k       [0,32)
_recent_raw_v       [0,32)
k_tail / v_tail     [32,33)
```

Flash launcher 的 Python 路径采用：

```python
if layer._recent_raw_k is not None:
    ...
elif layer.k_tail is not None:
    ...
```

当两部分同时存在时，第二部分不会被传给 launcher。

### 最小反例

```python
import torch
from allint4.inference.kv_cache import AllINT4KVLayer
from allint4.inference.backend_ops import (
    portable_blk32_e5m3_q2p2_sdpa as sd
)

k = torch.zeros(1, 1, 33, 32)
v = torch.zeros_like(k)
v[:, :, -1, :] = 33

layer = AllINT4KVLayer()
p = layer.update(k, v)

print(layer.n_full_blocks)
print(layer._recent_raw_start)
print(layer._recent_raw_k.shape)
print(layer.k_tail.shape)

q = torch.zeros(1, 1, 1, 32)
print(sd(q, *p, is_causal=True, scale=1)[0, 0, 0, 0])
```

CPU 通用参考首通道为约 `0.999815`。

此例的有效信息全部放在最后一个 token 中。

### 实际 launcher 参数捕获

使用 `unittest.mock.patch.object` 将设备查询替换为 CUDA 分派条件，并将两个 launcher 替换为仅记录参数的函数。保留原始 Python 分派、封块、缓冲区选择和指针构造逻辑。

以下为捕获结果的关键字段。

| 输入 Tk | Tq | 已封块数 | raw_start | T_raw | total_tk | 无表示覆盖的 token 数 |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 1 | 1 | 0 | 32 | 32 | 0 |
| 33 | 1 | 1 | 0 | 32 | 33 | **1** |
| 33 | 33 | 1 | 0 | 32 | 33 | **1** |
| 63 | 1 | 1 | 0 | 32 | 63 | **31** |
| 63 | 63 | 1 | 0 | 32 | 63 | **31** |
| 64 | 64 | 2 | 0 | 64 | 64 | 0 |
| 65 | 1 | 2 | 0 | 64 | 65 | **1** |
| 65 | 65 | 2 | 0 | 64 | 65 | **1** |

dense K/V 和物理 cache 两种入口均得到相同的错误覆盖范围。

可采用以下 launcher 捕获器复核：

```python
from unittest.mock import patch
import contextlib
import types
import torch

from allint4.inference import backend_ops as bo

def capture(*args):
    print(args[13:-1])

lib = types.SimpleNamespace(
    launch_flash_u8_kv_dp4a=capture,
    launch_flash_prefill_u8_kv_mma=capture,
)

with (
    patch.object(
        torch.Tensor, "is_cuda",
        property(lambda self: True),
    ),
    patch.object(
        torch.cuda, "current_stream",
        lambda *a: types.SimpleNamespace(cuda_stream=0),
    ),
    patch.object(torch.cuda, "device", contextlib.nullcontext),
    patch.object(bo.BACKEND, "flash_u8_lib", lib),
    patch.object(bo.BACKEND, "flash_prefill_u8_lib", lib),
):
    k = torch.zeros(1, 1, 33, 32)
    v = torch.zeros_like(k)
    v[:, :, -1] = 33

    bo.portable_blk32_e5m3_q2p2_sdpa(
        k, k, v, scale=1, is_causal=True
    )
```

本例捕获：

```text
(1, 1, 1, 33, 1, 0, 32, 33, 32, 16, 0, 1, 1.0)
```

CUDA 两套内核对 raw token 均存在以下索引约束：

```cpp
raw_idx >= 0 && raw_idx < T_raw
```

因此，token 32 的索引为 32，未满足 `<32`。

该位置也不属于唯一的 32-token 已封块。

即使不在 GPU 上读取输出，依靠输入覆盖范围就可以证明内核无法取得该尾部 V 的信息。

### 修复验收条件

必须让 CUDA Flash 实际接收所有必要的 raw 区间，或者在 raw 和 tail 并存时可靠退出快速路径。

建议强制加入以下条件：

\[
\mathrm{required\ raw\ positions}
\subseteq
\mathrm{launcher\ readable\ positions}
\]

并在 H20 上覆盖 `T=31,32,33,63,64,65` 的 dense、cache、prefill 和 decode 四组实测。

---

## R4-P1-08　正式 manifest 在非 D=128 模型上仍低估 KV 物理位宽

**严重度 P1 · 证据 A-CPU、A-HF**

### 位置

- `allint4/inference/convert.py:22–28`
- `allint4/inference/convert.py:281–290`
- `allint4/inference/convert.py:524–528`
- `allint4/inference/kv_cache.py:227–264`

本轮将 D=128 下的自动位宽改成正确的 `4.984375` 和 `5.5`。

但实际写入仍使用：

```python
eff_b_kv = 5.5 if auto_rope_dims == 64 else 4.984375
```

没有使用真实 head dimension。

### 最小物理复现

```python
import torch
from allint4.inference.kv_cache import AllINT4KVLayer

for d in (32, 64, 128, 256):
    for rd in (16, 64):
        layer = AllINT4KVLayer(rope_dims=rd)

        k = torch.zeros(
            1, 1, 32, d, dtype=torch.bfloat16
        )
        layer.update(k, k.clone())
        layer.clear_recent_raw()

        nbytes = layer.physical_storage_bytes()
        bits = nbytes * 8 / (2 * 32 * d)

        print(d, rd, nbytes, bits)
```

实测：

| D | d_RoPE | 实际字节 | 实际 bits/scalar | 自动声明值 |
|---:|---:|---:|---:|---:|
| 32 | 16 | 1,552 | **6.0625** | 4.984375 |
| 32 | 64，实际裁剪至 32 | 1,728 | **6.7500** | 5.5 |
| 64 | 16 | 2,736 | **5.34375** | 4.984375 |
| 64 | 64 | 3,264 | **6.3750** | 5.5 |
| 128 | 16 | 5,104 | 4.984375 | 4.984375 |
| 128 | 64 | 5,632 | 5.5000 | 5.5 |
| 256 | 16 | 9,840 | 4.8046875 | 4.984375 |
| 256 | 64 | 10,368 | 5.0625 | 5.5 |

### 真实打包模型验证

实际运行以下配置的 Llama 转换与加载：

```python
LlamaConfig(
    vocab_size=128,
    hidden_size=128,
    intermediate_size=256,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
)
```

正式 manifest 和真实物理存储：

```text
manifest b_KV_effective      4.984375
auto_rope_dims              16
实际 head_dim               32
每层直接去重 storage         3104 B
实际 bits/scalar             6.0625
```

每层含两个 KV heads，对应：

\[
\frac{3104\times8}{2\times32\times2\times32}
=6.0625
\]

当前 manifest 对该模型的实际物理占用低估约 17.8%。

### 修复验收条件

从实际 head dimension、有效 RoPE 维度、每块 scale/min dtype、K/V 分支及 padding 推导位宽。

公开字段还应区分完整封块平均位宽与包含 raw、尾部的运行时驻留字节。

---

## R4-P1-09　Domestic-Accel 非零 QK 的缩放顺序仍破坏 prefill/decode 等价性

**严重度 P1 · 证据 B-Replay、A-CPU、H-Pending**

### 位置

`hardware/kernels/dom_accel_triton_ops.py`

- 第 177–185 行
- 第 192–214 行
- 第 354–411 行，尤其第 361 行
- 第 575–591 行

`allint4/inference/backend_ops.py`

- 第 1186–1210 行
- 第 1545–1559 行
- 第 1565 行
- 第 1677–1688 行

### 根因

Domestic-Accel 尾部 QK 首先执行：

```python
q_vec = tl.load(...) * attn_scale
```

再对缩放后的 Q 实施 E5M3 和双切片 INT4 量化。

通用路径先量化原始 Q，完成整数点积后执行：

```python
scores = (sc_tok * scale).view(...)
```

记 Q 的双切片量化为 \(Q_2\)。通常有：

\[
Q_2(sq)\ne sQ_2(q)
\]

默认注意力缩放 \(s=1/\sqrt{D}\) 已足以触发该非交换性。

### 两个 token 的最小反例

```python
import torch
from allint4.inference.backend_ops import (
    portable_blk32_e5m3_q2p2_sdpa as sd
)

q = torch.zeros(1, 1, 1, 32)
k = torch.zeros(1, 1, 2, 32)
v = torch.zeros_like(k)

q[..., 0] = 7.25
k[:, :, 0, 0] = 1

v[..., 1] = -8
v[..., 2] = 7
v[:, :, 0, 0] = 7

s = 32 ** -0.5

portable = sd(q, k, v, scale=s)
pre_scaled = sd(q * s, k, v, scale=1.0)

print(portable.flatten()[:3])
print(pre_scaled.flatten()[:3])
print((portable - pre_scaled).abs().max())
```

在该两 token、单 RoPE 非零通道例中，提前缩放版本与提取的 Domestic-Accel 源码重放一致。

实测：

```text
portable
[5.5029296875, -8.0390625, 7.0341796875]

Domestic-Accel replay
[5.455078125, -7.984375, 6.986328125]

max_abs_diff
0.0546875
```

完整 Domestic-Accel 源码重放的首通道为 `5.455078125`，通用路径为 `5.5029296875`。

### 随机 V 与随机 QK 扩展

随机测试使用固定初始 seed 795，完整源码重放继续覆盖：

| T | 完整路径最大绝对差 |
|---:|---:|
| 2 | 0.00091552734375 |
| 33 | 0.00743885338306427 |
| 34 | 0.004806192591786385 |
| 48 | 0.009113013744354248 |
| 63 | 0.005630314350128174 |
| 65 | 0.0031185299158096313 |

原 G10 零 QK 用例下，缩放前后的差异被零值天然消除。因此，原 PV 反例全部通过仍不足以证明完整注意力等价。

### 修复验收条件

统一 QK 缩放与量化顺序，复核 sealed bulk、protected RoPE、tail 三个分支。需在目标 Domestic-Accel 上对默认 scale、非二次幂 scale 和非零真实 QK 实施完整 prefill/decode 一致性测试。

---

## R4-P1-10　ColdCache 淘汰后真实 padding mask 失效

**严重度 P1 · 证据 A-HF**

### 位置

`allint4/ucmc/ucmc_clean_engine.py`

- 第 568–580 行
- 第 647–663 行
- 第 672–684 行
- 第 719–749 行

### 根因

当前 `get_mask_sizes()` 返回：

```python
kv_offset = max(0, seen - stored)
return stored + q_len, kv_offset
```

它将压缩后的物理 KV 当作连续的逻辑后缀窗口。

真实 ColdCache 则按以下集合构造注意力视图：

\[
\text{Sinks}\cup
\text{Selected Cold Tokens}\cup
\text{Recent Context}\cup
\text{Current Tokens}
\]

这组物理位置包含最早的 sink 和非连续 top-k 冷 token。

单一 `kv_offset` 不能表达这种逻辑到物理的映射关系。

### 真实模型最小复现

```python
import torch
from transformers import (
    Qwen3Config, Qwen3ForCausalLM,
    LlamaConfig, LlamaForCausalLM,
)
from allint4.ucmc.ucmc_clean_engine import (
    UCMCSurpriseColdCache,
)

torch.set_grad_enabled(False)

for C, L in (
    (Qwen3Config, Qwen3ForCausalLM),
    (LlamaConfig, LlamaForCausalLM),
):
    torch.manual_seed(795)
    model = L(C(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
    )).eval()

    def evaluate(pad_token):
        cache = UCMCSurpriseColdCache(
            2, 32, torch.device("cpu"),
            W_ctx=32, M_cold=16,
        )

        out = []

        for start, n in ((0, 64), (64, 1), (65, 1)):
            ids = torch.arange(start, start+n)[None]

            if start == 0:
                ids[0, 0] = pad_token

            mask = torch.ones(
                1, start+n, dtype=torch.long
            )
            mask[0, 0] = 0

            result = model(
                input_ids=ids,
                attention_mask=mask,
                cache=cache,
                use_cache=True,
            )

            out.append(result.logits[0, -1])

        return torch.stack(out)

    diff = (
        evaluate(0) - evaluate(7)
    ).abs().amax(dim=-1)

    print(L.__name__, diff)
```

### 实测

| 模型 | 64-token prefill 最后位置 | 第一次 decode | 第二次 decode |
|---|---:|---:|---:|
| Qwen3 | 0 | **约 0.0585** | **约 0.0414** |
| Llama | 0 | **约 0.0523** | **约 0.0478** |

两次输入唯一的差异为逻辑位置 0 的 token ID。该位置在每一步都由用户 attention mask 明确遮蔽。

进一步记录真实 SDPA 接收参数：

```text
prefill
Q = [1,4,64,32]
K = [1,4,64,32]
mask 最后一行前五项 = [False, True, True, True, True]

decode
Q = [1,4,1,32]
K = [1,2,53,32]
attn_mask = None
```

64-token prefill 后：

```text
seen       64
stored     52
kv_offset  12
```

物理缓存保留了开头 4 个 sink，而连续偏移为 12 的掩码视图已经丢弃了逻辑位置 0 的遮蔽信息。

本轮默认 RoPE 位置始终为 `[63,64,65]`。因此，此反例已将逻辑位置修复与物理掩码映射错误明确分离。

### 修复验收条件

为保留的 sink、冷 token 和近期 token 维护实际逻辑索引，并按照这些索引采集用户掩码。

若当前 Transformers Cache ABI 无法表达这一布局，应在接收非平凡 padding 或自定义 mask 时明确拒绝。

必须满足被遮蔽位置的 token 内容变化不影响后续有效 token 输出。

---

## R4-P1-11　生产 runner 绕过 GQA 修复，并静默忽略非零 dropout

**严重度 P1 · 证据 A-HF、A-CPU**

### 位置

- `allint4/inference/run.py:919–930`
- `allint4/inference/run.py:933–935`
- `allint4/inference/kv_cache.py:120–169`
- `allint4/inference/backend_ops.py:1287–1291`

### 根因

本轮在 `AllINT4KVProxy.__torch_function__` 增加了：

1. 非零 dropout 显式拒绝。
2. Transformers 5.27.1 `pack_gqa()` 的 query 解折叠。
3. 对应的 mask reshape。
4. 完成 SDPA 后恢复折叠输出形状。

该修复在未修改 Transformers 的直接代理模式中成功。

但正式 `load_packed_model()` 仍然执行：

```python
F.scaled_dot_product_attention = (
    lambda q, k, v, attn_mask=None,
           dropout_p=0.0, is_causal=False,
           scale=None, enable_gqa=False:
        portable_blk32_e5m3_q2p2_sdpa(
            q, k, v,
            rope_dims=rd,
            attn_mask=attn_mask,
            is_causal=is_causal,
            scale=scale,
        )
)
```

该全局替换直接进入 portable SDPA。新加入的代理逻辑没有被执行。

### 最小复现

在独立 Python 进程中从当前提交提取并执行实际第 925 行赋值语句，避免手写替换函数造成差异。

```python
import ast
import torch
import torch.nn.functional as F

from transformers import (
    Qwen3Config, Qwen3ForCausalLM,
    LlamaConfig, LlamaForCausalLM,
)

from allint4.inference.kv_cache import (
    AllINT4DynamicCache,
)
from allint4.inference.backend_ops import (
    portable_blk32_e5m3_q2p2_sdpa,
)

torch.set_grad_enabled(False)
rd = 16

source = open(
    "allint4/inference/run.py",
    encoding="utf-8",
).read()

node = next(
    n for n in ast.walk(ast.parse(source))
    if isinstance(n, ast.Assign) and n.lineno == 925
)

exec(compile(
    ast.Module(body=[node], type_ignores=[]),
    "run.py",
    "exec",
))

for C, L in (
    (Qwen3Config, Qwen3ForCausalLM),
    (LlamaConfig, LlamaForCausalLM),
):
    torch.manual_seed(795)

    model = L(C(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
    )).eval()

    for n in (31, 32, 33, 63, 64):
        for masked in (False, True):
            cache = AllINT4DynamicCache()

            model(
                input_ids=torch.arange(n)[None],
                cache=cache,
                use_cache=True,
            )

            kw = {}
            if masked:
                kw["attention_mask"] = torch.ones(
                    1, 1, 1, n+1, dtype=torch.bool
                )

            try:
                model(
                    input_ids=torch.tensor([[91]]),
                    cache=cache,
                    use_cache=True,
                    **kw,
                )
                print(L.__name__, n, masked, "OK")
            except ValueError as exc:
                print(L.__name__, n, masked, exc)
```

### 实测

| Prefill | Qwen3 无 mask | Qwen3 全开 mask | Llama 无 mask | Llama 全开 mask |
|---:|---|---|---|---|
| 31 | PASS | PASS | PASS | PASS |
| 32 | PASS | **ValueError** | PASS | **ValueError** |
| 33 | PASS | PASS | PASS | PASS |
| 63 | PASS | PASS | PASS | PASS |
| 64 | PASS | **ValueError** | PASS | **ValueError** |

32-token 案例：

```text
q_pos=[31..32]
sealed=[0..31]
required raw K [0..31]
```

64-token 案例：

```text
q_pos=[63..64]
sealed=[0..63]
required raw K [32..63]
```

真实逻辑 query 只有一个 token。`pack_gqa` 折叠出的第二维时间长度被误当作两个连续 query。

### 完整 packed 模型交叉验证

另外，通过 `tests/smoke_cpu.py` 的真实转换、物理 safetensors 序列化及实际 `run.load_packed_model()` 加载同一两层 Llama，再执行：

```python
cache = run.make_allint4_cache(model)
```

得到相同结果：

```text
31    max_diff=0
32    ValueError
33    max_diff=0
63    max_diff=0
64    ValueError
```

这组复核排除了仅执行提取语句可能产生的误判。

### 非零 dropout

| 调用路径 | `dropout_p=0.5` |
|---|---|
| 原生 `F.scaled_dot_product_attention` + KV Proxy | 正确拒绝 |
| 正式 runner 完成全局替换以后 | **静默接受** |

### 修复验收条件

正式模型加载入口应与直接代理共用一致的 GQA、mask、dropout 分派逻辑。

需要对真实转换后的模型增加 G13，而不能只在未经过 `run.load_packed_model()` 的模型上验证。

不得通过取消历史封块保护来绕开异常。

---

## 九、N3-01 至 N3-05 闭环复核

| 原编号 | 上轮问题 | 本轮证据 | 结论 |
|---|---|---|---|
| N3-01 | 版本化 HF 目录整体缺失时公开接口不一致 | 缺失目录下两个路径接口都保留版本路径，恢复接口显式拒绝 | **闭环** |
| N3-02 | 非零 dropout 支持范围不明确 | 直接代理已拒绝，正式加载入口静默接受 | **部分闭环，纳入 R4-P1-11** |
| N3-03 | 原始 KV Tensor 所有权 | 独立 clone、父 storage 检查、原输入修改对照通过 | **闭环** |
| N3-04 | HPC 历史 benchmark 推荐 API 参数位置错误 | 调用已修改至 `matmul()`，本机实际执行通过 | **闭环** |
| N3-05 | SHA-256 清单只保留摘要前缀 | `sha256_16` 仍为 16 个十六进制字符，全部吻合 | **保留披露** |

### 9.1 N3-01

```python
from pathlib import Path
from allint4.systems.bitplane_store import (
    get_hf_meta_dir,
    get_hf_meta_path,
)

root = Path("/__missing__")
meta = {"hf_meta": {"dir": "g3"}}

print(get_hf_meta_dir(root, meta))
print(get_hf_meta_path(root, "config.json", meta))
```

实测：

```text
/__missing__/g3
/__missing__/g3/config.json
```

无版本声明的历史格式仍使用根目录。

### 9.2 N3-04

目标位置：

```text
benchmarks/hpc/exp_hpc_dom_accel_true_fp64_unlock.py:7,43
```

实际 CPU 验证：

```python
import torch
from allint4.hpc.allint4_hpc import AllInt4Engine

x = torch.tensor([[1., 2.]], dtype=torch.float64)

y = AllInt4Engine(device="cpu").matmul(
    x, x,
    precision="fp64",
    certified_exact=True,
)

print(y)
```

实测：

```text
[[5.]]
```

---

## 十、归档、文档与隐私验证

### 10.1 JSON 与 MANIFEST

**证据等级 A-CPU、A-Git**

| 项目 | 结果 |
|---|---:|
| 归档文件 | 196 |
| MANIFEST 声明文件 | 196 |
| 文件集合差异 | 0 |
| 数据领域 | 13 |
| 归档总字节 | 5,117,003 |
| `size_bytes` 不一致 | 0 |
| `sha256_16` 不一致 | 0 |
| `domain` 不一致 | 0 |
| `top_keys` 前八项不一致 | 0 |
| Python 严格解析失败 | 0 |
| 重复对象键 | 0 |
| JavaScriptCore 解析失败 | 0 |
| 全仓 JSON 双解析 | **205/205** |

核心复现：

```python
import json
import hashlib
import subprocess
from pathlib import Path

def reject_constant(value):
    raise ValueError(value)

def unique_keys(pairs):
    assert len(pairs) == len(dict(pairs))
    return dict(pairs)

paths = [
    Path(p)
    for p in subprocess.check_output(
        ["git", "ls-files", "*.json"]
    ).decode().splitlines()
]

objects = {
    p: json.loads(
        p.read_bytes(),
        parse_constant=reject_constant,
        object_pairs_hook=unique_keys,
    )
    for p in paths
}

root = Path("data/archive")
manifest = objects[root / "MANIFEST.json"]

got = {
    str(p.relative_to(root))
    for p in paths
    if root in p.parents and p.parent != root
}

expected = {r["path"] for r in manifest["files"]}

assert got == expected
assert len(got) == manifest["total_files"] == 196

total = 0

for row in manifest["files"]:
    p = root / row["path"]
    data = p.read_bytes()
    obj = objects[p]

    assert row["domain"] == p.parent.name
    assert len(data) == row["size_bytes"]
    assert (
        hashlib.sha256(data).hexdigest()[:16]
        == row["sha256_16"]
    )

    keys = list(obj)[:8] if isinstance(obj, dict) else []
    assert keys == row["top_keys"]

    total += len(data)

assert total == manifest["total_bytes"] == 5117003
assert len(objects) == 205
```

JavaScriptCore 复核：

```bash
"$JSC" -e '
for (let f of arguments) JSON.parse(read(f));
print(arguments.length);
' -- $(git ls-files '*.json')
```

实测输出 `205`。

当前摘要字段是 64-bit 长度的 SHA-256 前缀。报告不将 196/196 前缀匹配表述为 196 项完整 256-bit 摘要比对。

### 10.2 新增四份审计档案

| 文件 | 字节 | 结果 |
|---|---:|---|
| `docs/audit/R1_649dfac_REJECT.md` | 50,385 | PASS |
| `docs/audit/R2_795b497_REJECT.md` | 79,045 | PASS |
| `docs/audit/R3_573556c_REJECT.md` | 78,649 | PASS |
| `docs/audit/README.md` | 1,930 | PASS |

对新增文本检查：

- 个人主目录及完整工作站路径。
- 本机仓库目录、缓存目录及虚拟环境路径。
- 个人邮箱。
- 常见 API token、密钥字符串及私钥头。
- IP 地址及其他可能识别本机的信息。
- 外部 URL 和绝对路径。

复核到的路径候选包括操作系统 JavaScriptCore 路径、抽象工作目录以及隐私扫描规则中的 `<name>` 示例。IP 形式候选来自 R3 对本地回环地址、通配地址和版本号的说明。

**新增四份审计文件未发现可确认的私人工作站路径、个人凭据或密钥泄漏。**

全仓文本额外扫描中，作者署名和既有公开训练材料中的作者名称属于预期内容。一个大小写不敏感的疑似凭据前缀匹配位于模型编码数据，经上下文检查未确认其为真实凭据。

隐私扫描属于有限规则和人工复核证据。无法据此对全部二进制音频、PDF 内部对象及任意编码方式签发绝对零泄漏证明。

### 10.3 Markdown 和本地引用

| 项目 | 结果 |
|---|---:|
| Markdown 数量 | 76 |
| 提取的 Markdown 及 HTML 本地文件引用 | 1,815 |
| 缺失本地目标 | 0 |
| 外部链接引用 | 109 |
| 带文件路径的跨文档锚点 | 6 |
| Demo 直接 fetch 的本地 JSON | 7 |
| 缺失的直接 fetch 文件 | 0 |

六个跨文档锚点对应的目标标题已核对。

网络受限，109 条外部链接没有逐一发起 HTTP 请求。本节的链接完整性结论限于本地可解析目标。

---

## 十一、Theorem S9、演示与历史数据复核

### 11.1 Theorem S9

从以下原始归档重新读取：

```text
data/archive/13_intelligence_density_and_zero_train/
theorem_s9_real_zoo_intelligence_density.json
```

计算：

\[
\gamma=-\operatorname{slope}
\left(\log N,\log\rho\right)
\]

\[
R^2=\operatorname{corr}
\left(\log N,\log\rho\right)^2
\]

重新拟合结果：

| 数据范围 | 精度 | 模型数 | \(\gamma\) | \(R^2\) |
|---|---|---:|---:|---:|
| 全部 | base | 16 | 0.785235766485 | 0.944925326947 |
| 全部 | i4 | 16 | 0.892859452576 | 0.983132078997 |
| H20 | base | 14 | 0.893188957349 | 0.930057310940 |
| H20 | i4 | 14 | 0.887425683612 | 0.962860268296 |

复现代码：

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
        x = np.log([r["n_total_b"] for r in subset])
        y = np.log([
            r["rho_static_" + precision]
            for r in subset
        ])

        gamma = -np.polyfit(x, y, 1)[0]
        r2 = np.corrcoef(x, y)[0, 1] ** 2

        print(len(subset), precision, gamma, r2)
```

全 16 模型与 14 个 H20 子集可独立复现。二者具有不同的回归系数和拟合优度，公开引用时应继续保留准确的样本范围。

### 11.2 36 层 CleanEngine 驻留统计

使用 `36 layers / 8 KV heads / D=128 / W_ctx=256 / M_cold=256`，实际执行首次 640-token 更新和续次单 token 更新。

| 更新 | KV payload | 辅助状态 | 总计 | 独立去重遍历 |
|---|---:|---:|---:|---:|
| 首次 | 48,365,568 | 544,768 | 48,910,336 | 48,910,336 |
| 续次 | 48,365,568 | 544,768 | 48,910,336 | 48,910,336 |

单位为字节。

\[
48,365,568 / 2^{20}=46.125\ \mathrm{MiB}
\]

该项历史修复保持成立。

### 11.3 Demo 与模拟器

`demo/index.html` 内联 JavaScript 通过 `jsc` 的函数构造语法检查。七个直接 fetch 的本地 JSON 全部存在且通过严格 JSON 验证。

重新执行：

```bash
PYTHONDONTWRITEBYTECODE=1 \
python3 demo/spacetime_intel_sim.py
```

自检结果：

| 项目 | 结果 |
|---|---|
| N=17 跨 16 chiplets 点积 | 17.0 |
| N=17 整数顺序漂移 | 0 |
| S=1，正负极值 | PASS |
| 除零拒绝 | PASS |
| 负数平方根拒绝 | PASS |
| 256 项抵消实验 INT4 漂移 | 0 |
| 同例 FP64 顺序漂移 | 约 \(4.768\times10^{-7}\) |

400-step 模拟结果：

| 架构 | Pre | Adapt | Post | Physics | 总能量模型 nJ |
|---|---:|---:|---:|---:|---:|
| Legacy Taylor | 100.0% | 43.0% | 37.5% | 0.0% | 1,374.104 |
| Legacy FP64 Newton | 100.0% | 43.0% | 37.5% | 100.0% | 1,486.364 |
| INT4 + HBM | 100.0% | 62.3% | 75.0% | 100.0% | 264.024 |
| Future 3D INT4 | 100.0% | 62.3% | 75.0% | 100.0% | 8.358 |

原模拟器可重复产生相应数据。

模型能量比属于给定假设下的模拟结果，不能作为实际晶圆、封装系统或 H20/Domestic-Accel 的功耗实测证据。

本轮没有重新执行浏览器内完整音视频交互、外部推理服务或全部互动场景，也没有对 46 个 MP3 和两份 PDF 重新进行内容级人工审查。相关未变更文件的 Git blob 已完成校验。

---

## 十二、非阻断观察

### N4-01　UCMC 物理分组元数据仍有部分旧口径

位置：

- `allint4/ucmc/ucmc_converter.py:760`
- `allint4/ucmc/ucmc_converter.py:947–960`
- `allint4/ucmc/ucmc_converter.py:1056–1067`
- `allint4/ucmc/ucmc_converter.py:1083–1093`

`group_size`、`group_sizes_used`、实际核心位宽已正确更新。

但 `core_field.hadamard_block` 仍保留固定 128，部分描述仍引用 `4.0625b` 硬件目标；`embed_group_size` 也仍可代表请求值。

实际构造 `[8,32]` 的 embedding 权重：

```text
physical_container_format.embed_group_size = 64
tensor_specs.actual_group_size             = 32
```

由于实际 tensor spec 保持正确，且核心打包字节已计入预算，本轮将此项归为描述性元数据一致性问题。

### N4-02　CPU fallback 的中间张量具有显著内存放大

位置：

- `allint4/ucmc/ucmc_clean_engine.py:284–286`
- `hardware/kernels/fused_triton_w4a16_w8a16.py:198–202`

新实现显式生成 `[M,N,K/gsize]` 的 FP32 中间结果。

使用 `M=256,N=512,K=1024,gsize=128` 的实际 TorchDispatch 捕获：

```text
aten.bmm      [8,256,512]   4194304 B
aten.view     [256,512,8]   4194304 B
aten.mul      [256,512,8]   4194304 B
```

对于 `M=4096,N=14336,K=4096,gsize=128`，单个此类 FP32 中间张量的理论尺寸已经达到：

\[
4096\times14336\times32\times4
=7\ \mathrm{GiB}
\]

本轮未在实际生产规模模型上施压至 OOM，因此此项作为内存风险保留，建议使用分块收缩并将临时峰值纳入预算。

### N4-03　现有 159 项测试没有覆盖本轮 13 道完整验收门

Git 对照表明 `tests/` 与 R3 完全相同。

上一轮多个明确反例通过人工复核确认已经修复，但其自动化覆盖仍未进入本提交的测试目录。

尤其缺少：

- 跨版本 Auto-KV 账本。
- 非标准 head dimension 的真实 manifest。
- 真实打包模型的全开 GQA mask。
- CUDA sealed 加 tail 同时存在的 launcher 覆盖。
- 非零 QK 的 Domestic-Accel 缩放顺序。
- ColdCache 淘汰后的 padding 位置语义。

建议将本报告的全部阻断反例固化为自动化测试。

### N4-04　归档仍以截断摘要为公开校验字段

`data/archive/MANIFEST.json` 继续使用 `sha256_16`。

本轮 196 项完全一致。若将来希望提供长期、独立、完整摘要寻址能力，建议另外保留每个数据文件完整的 64 个十六进制 SHA-256 字符。

---

## 十三、本机与专用硬件的证据边界

### 13.1 本轮已经实际完成

- 两个 Git 引用和工作区状态复核。
- 480 个跟踪文件对象完整性验证。
- 15 份增量文件逐 hunk 内存重放。
- 108 个 Python 文件语法编译。
- 159 项既有测试。
- 19 份 RTL、42 个 module 的综合及结构检查。
- 25 项 SAT 形式化证明。
- 四个 C++ 翻译单元的 Clang 语法检查。
- 真实 Transformers 5.27.1 Qwen3 和 Llama 前向测试。
- 实际 UCMC 容器及实际打包 Llama 转换和推理。
- 内存 I/O 模式下的 CPU 烟测。
- 物理 storage 独立去重。
- 196 个归档文件的严格 JSON、长度、内容摘要前缀和清单核对。
- 205 个跟踪 JSON 的 Python 与 JavaScriptCore 双解析。
- Markdown 本地引用与新增审计报告脱敏扫描。
- S9 的 16/14 子集重新拟合。
- 时空智能模拟器和页面 JavaScript 语法验证。

### 13.2 已获得明确软件证据，仍需实机复核

| 项目 | 本轮证据 | 需要的实机验证 |
|---|---|---|
| W4A16 prefill 极值 | 真实 packed digit、scale、类型运算及 Triton 源码 | NVIDIA Triton GEMM |
| Flash sealed + tail | 实际 launcher 参数、CUDA 索引范围 | H20 DP4A、MMA prefill |
| Domestic-Accel QK 偏差 | 原 Triton 函数体完整 CPU 重放及独立算式 | Domestic-Accel Domestic-Accel |
| 多卡 TP / EP | 当前对象及历史证据 | 多卡真实 collective、负载与并发 |
| BitPlane-FS | 内存故障注入与真实 flock | 真实文件系统、fsync、设备掉电恢复 |
| ASIC 指标 | Yosys 综合、SAT | PDK、STA、功耗、布局布线及物理验证 |

### 13.3 本轮未签发验证结论的范围

本轮没有实际执行：

- NVIDIA H20 长上下文生产推理。
- 某国产 AI 芯片 Domestic-Accel Triton 编译及执行。
- Domestic-Accel accel_sdk SDK 原生编译。
- 八卡 125B 级 TP/EP 推理与吞吐压力。
- RDMA、真实网络拥塞和硬件级并发稳定性测试。
- 全部 45 个 benchmark 的目标硬件重新跑数。
- 全部历史实验的模型下载与数据集重新评测。
- 全部 Markdown 中每一项既有硬件性能数字的独立重新测量。
- ASIC PDK 下的物理实现及晶圆级验证。

上述范围保留原始归档和历史报告所提供的证据等级。

本轮 45 个 benchmark Python 文件属于全仓 108 个 Python 文件的静态编译范围。只有具备本机执行条件的相关测试、模拟器、推荐 API 和选定数值实验进行了实际运行。

---

## 十四、下一轮不可豁免的验收条件

建议将以下 11 道验收门直接写入持续回归体系。

| 新验收门 | 必须满足的结果 |
|---|---|
| G4-01 | 旧版真实账本缺少静态字段时，可靠重建或拒绝验证，禁止虚假 `SAFE` |
| G4-02 | 自定义 SWA 的 4 GiB 反例在求解器、默认池、显式请求和并发检查中一致 |
| G4-03 | 两种 CPU W4A16 回退对 `2^125` 权重和 `2^122` 激活的有限输出通过，不再出现静默 Inf |
| G4-04 | Triton GEMV/GEMM 在 `M=4/5`、BF16/FP16 极值切换上具有一致有限性 |
| G4-05 | AWQ 危险反例在 converter、直接 Linear、完整 CleanEngine 转换入口均安全处理 |
| G4-06 | 三维 `[H,Tq,Tk]` 与对应四维广播掩码输出一致，遮蔽位置内容变化保持无影响 |
| G4-07 | CUDA launcher 能覆盖每个必要的 sealed、same-block 和未封块 tail token |
| G4-08 | 实际转换模型在 D=32/64/128/256 下的 `b_KV_effective` 与独立物理字节核算一致 |
| G4-09 | Domestic-Accel 非零 QK、默认缩放和随机多块用例在相同算术契约下对齐 |
| G4-10 | ColdCache 淘汰后，改变 padding token 内容不影响任意后续有效 token 输出 |
| G4-11 | 真实 `load_packed_model()` 后，两个模型在 31/32/33/63/64 边界的等价掩码得到相同结果，非零 dropout 明确拒绝 |

同时保持以下现有回归基线：

```text
既有测试                    159/159 PASS
RTL 文件                    19/19 PASS
SAT                         25/25 SUCCESS
严格归档 JSON                196/196 PASS
MANIFEST 对照                196/196 PASS
Git 对象完整性               100%
新增审计文档脱敏             通过
```

若继续调整 RTL 或黄金模型，应重新执行门级逐周期、逐比特差分。若调整 CUDA 或 Domestic-Accel 算术，建议同时保存 CPU 参考、源码重放和目标硬件三组结果。

---

## 十五、最终签发

本轮可以确认以下结论。

**系统与硬件方面**，上一轮已关闭的 FIFO P0 没有复发。19 份 RTL 综合通过，25 项实际 SAT 证明成功。E8M0、Q32 和 H128 的已验证性质继续成立。

**软件与数值计算方面**，本次修改有效修复了多个上一轮阻断案例，但极值收缩、逆 AWQ、三维广播以及生产入口仍存在可直接复现的异常或错误结果。

**推理与跨层契约方面**，新增的 KV 存储所有权设计实现了真实字节去重和 raw 生命周期控制，同时改变了 CUDA Flash 消费侧依赖的数据覆盖范围。当前启动参数已经不足以表达含未封块尾部的完整输入。

**真实 Transformers 方面**，默认 RoPE 和直接代理 GQA 均已取得通过结果。ColdCache 的非连续物理布局与生产 runner 的全局 SDPA 替换分别暴露了独立的集成缺陷。

**归档与发布方面**，480 个 Git 对象全部一致，15 个增量文件全部可重放，新增审计报告未发现可确认的私人路径或凭据泄漏，196 个原始 JSON 的现有清单校验全部通过。

最终审计账本：

| 审计项目 | 结论 |
|---|---:|
| 目标提交一致 | 是 |
| 本地 `origin/main` 一致 | 是 |
| 审计结束工作区干净 | 是 |
| 审计过程仓库写入 | 0 |
| 真 P0 | **0** |
| 必须修复 P1 | **11** |
| 既有测试失败 | **0/159** |
| SAT 证明失败 | **0/25** |
| RTL 综合失败 | **0/19** |
| 严格归档 JSON 失败 | **0/196** |
| Git blob 不一致 | **0/480** |
| 满足无保留 ACCEPT 条件 | **否** |

---

# 最终裁决：REJECT

**目标 Commit SHA**

`607d7c1e612ba66f5f2eeb5c1f7d70a306eabb1c`

**裁决依据**

本轮确认 **0 项 P0、11 项必须修复的 P1**。其中多项已在本机真实 CPU、真实 Transformers 及正式物理打包模型上触发。

依据用户规定的独立裁决铁律，该不可变提交不能签发全仓无保留终局 ACCEPT。