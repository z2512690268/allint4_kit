# AllINT4 Kit 全仓独立终局审计报告

## 最终裁决：**REJECT**

| 审计项目 | 结果 |
|---|---|
| 目标提交 | `795b4978bc4cdd98da5ce5a3c3e38d56e0061c1e` |
| 对照提交 | `649dfacd0d3a07a4962a22e726e76cc763c290ad` |
| 审计日期 | 2026-12-23 |
| Git 基线、工作区与文件内容完整性 | **通过** |
| 本轮执行的仓库单元测试 | **159/159 通过** |
| Verilog 通用综合 | **19/19 文件、42 个源模块通过** |
| UCMC 黄金模型与 RTL 定向逐拍比对 | **665 拍，0 个输出位差异** |
| 归档 JSON 严格解析与清单校验 | **196/196 通过** |
| 确认的阻断级缺陷 | **1 个 P0，11 组 P1** |
| 最终发布建议 | **拒绝签发全仓无保留通过结论** |

本次修复解决了上一轮相当多的实质性问题。原 FIFO 丢数向量、E8M0 指定随机舍入向量、sticky OOD、RCU 升级驱逐交错、OrthFisher 状态恢复、三个 Auto-KV 低估场景、KV 尾部物理引用、32-token 首次封块以及归档 JSON 非标准常量等，均取得了可复核的正面结果。

但是，**修复后仍存在能从复位到达的 FIFO 全局背压死锁、RTL 与黄金模型共同实现的错误权重更新、缓存掩码隔离失效、错误的显存安全裁决，以及真实 Transformers 模型无法使用所声明缓存接口等阻断问题。**

其中 FIFO 问题已有本机 SAT 反例和状态保持证明。仅这一项就足以否决当前提交。

---

# 一、审计范围、环境与证据标准

## 1.1 审计方式

本轮采用单路独立审稿，在本地只读沙盒内完成。未修改仓库源代码、测试、归档、文档或 Git 索引，未启动其他审稿代理。

所有 Python 进程均设置了：

```bash
export PYTHONDONTWRITEBYTECODE=1
export GIT_OPTIONAL_LOCKS=0
export PYTHONNOUSERSITE=1
export ALLINT4_DISABLE_CPP_EXT=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
```

最后一个扩展开关用于防止 HPC 模块在审计过程中自动创建编译产物。相应地，报告中的 HPC Python 数值验证不能替代新版 C++ 扩展的实机执行。

本报告以用户给出的旧问题编号、当前提交中的回归测试和两提交之间的代码变更重建上一轮问题清单。当前可见上下文没有包含上一轮完整审稿报告原文，因此下文对旧问题采取可核验的编号及反例映射，无法断言逐字复刻了旧报告中的每一条原始命令。

## 1.2 实际工具环境

| 工具 | 本机实际环境 |
|---|---|
| 操作系统 | Darwin arm64，macOS 27.0.1 |
| 系统 Python | 3.9.6 |
| 数值环境 Python | 3.12.16 |
| PyTorch | 2.9.1 |
| NumPy | 2.5.5 |
| Transformers | 5.27.1，本地缓存离线载入 |
| YoWASP Yosys | 0.72，Git `fef57373c` |
| C++ 编译器 | Apple Clang 21.0.0 |
| JavaScript | JavaScriptCore `jsc` |
| PDF | 本地 PDF 解析与文本提取 |
| NVIDIA H20 | 不可用 |
| 某国产 AI 芯片 Domestic-Accel | 不可用 |
| NCCL、accel_sdk、CUDA 编译环境 | 不具备完整实机条件 |

复现时可使用以下环境变量。后续 Python 代码块均假设在仓库根目录、上述只读环境变量已经生效的条件下运行。

```bash
cd <REPO_ROOT>

export PYTHONDONTWRITEBYTECODE=1
export GIT_OPTIONAL_LOCKS=0
export ALLINT4_DISABLE_CPP_EXT=1

PY=<VENV_PYTHON>
YY=<YOWASP_YOSYS>
JSC=/System/Library/Frameworks/JavaScriptCore.framework/Versions/A/Helpers/jsc
```

## 1.3 证据等级

为避免把模拟结果扩大为硬件结论，本报告严格区分以下证据。

| 标记 | 含义 |
|---|---|
| **SAT** | Yosys 对实际 Verilog 电路完成的指定性质证明或反例求解 |
| **CPU** | 实际执行当前提交 Python／PyTorch／NumPy 代码所得结果 |
| **内存注入** | 真实业务代码配合内存文件系统、故障注入、或者只读条件下的 I/O 替身 |
| **Clang** | 对指定 C++ 源执行编译器语法及类型检查 |
| **源码重放** | 从实际核代码提取算术表达式，在 CPU 环境解释执行或独立手算 |
| **归档复算** | 直接读取原始归档数据，重新计算统计量及摘要 |
| **未实机** | 需要 H20、Domestic-Accel、PDK、CUDA 工具链或真实持久存储才能完成的验证 |

YoWASP 的 Python 包装层在审计进程内关闭了临时目录和编译缓存写入。Verilog 输入以及 Yosys WASM 核心未修改。Torch 的临时 Python 模块生成同样通过进程内内存替代，以适应只读沙盒。

---

# 二、Git 基线与全量变更完整性

## 2.1 提交与工作区

审计开始、结束均执行了提交和工作区检查。

```bash
git rev-parse HEAD
git rev-parse origin/main
git status --porcelain=v1 --untracked-files=all
git diff --shortstat 649dfac..795b497
```

实际结果：

```text
795b4978bc4cdd98da5ce5a3c3e38d56e0061c1e
795b4978bc4cdd98da5ce5a3c3e38d56e0061c1e

47 files changed, 2992 insertions(+), 564 deletions(-)
```

`git status` 输出为空。

`origin/main` 是本地保存的远程跟踪引用。本轮没有联网执行 `fetch`，因此可以确认本地引用与目标提交一致，不能单独证明远端服务器在审计结束瞬间的状态。

此外，对全部 **476 个 Git 跟踪文件**逐个读取内容，按照 Git blob 编码重算对象摘要，与目标提交的 `git ls-tree -rz` 进行比较。

结果为 **476/476 一致，0 个内容偏差**。

对 47 份文件的默认 Git diff 也进行了逐 hunk 内存重放。全部重放结果与目标提交文件逐字节一致。

## 2.2 全仓文件清点

| 类型 | 数量 |
|---|---:|
| Python | 108 |
| Markdown | 72 |
| Verilog | 19 |
| CUDA `.cu` | 11 |
| C++ `.cpp` | 6 |
| JSON | 205 |
| MP3 | 46 |
| PDF | 2 |
| Shell | 2 |
| HTML | 1 |
| TXT | 2 |
| 其他 | 2 |
| **合计** | **476** |

其中 benchmark 目录实际有 **45 个 Python 脚本**，归档目录有 **196 个原始 JSON**。

## 2.3 全部 47 个变更文件

以下文件均已纳入本轮差异审计。

| 分组 | 具体文件 |
|---|---|
| 总入口 | `README.md` |
| Core | `allint4/core/orthfisher_e8m0_adamw.py` |
| HPC | `allint4/hpc/allint4_hpc.py`、`allint4/hpc/allint4_hpc_ext.cpp` |
| Inference | `allint4/inference/backend_ops.py`、`allint4/inference/kv_cache.py` |
| Systems | `allint4/systems/bitplane_ann.py`、`bitplane_store.py`、`q32_runtime.py`、`ucmc_silicon_sim.py` |
| UCMC | `allint4/ucmc/auto_kv_budget.py`、`ucmc_clean_engine.py`、`ucmc_converter.py` |
| Benchmark 说明及实现 | `benchmarks/README.md`、`benchmarks/hpc/exp_hpc_dom_accel_true_fp64_unlock.py`、`benchmarks/train/t5_grpo_zero_drift.py`、`benchmarks/train/t6_train_kernel_bench.py` |
| 归档 | `data/archive/02_networking_and_rdma/exp_net2_wdm_kkt_uep.json`、`data/archive/03_hpc_super_fp64_fp128/ppopp27_r2_dom_accel_benchmarks.json`、`data/archive/MANIFEST.json` |
| 演示 | `demo/index.html` |
| 结果文档 | `docs/MASTER_DATA_LEDGER.md`、`docs/RESULTS.md`、`docs/RESULTS.zh-CN.md` |
| 专栏 | `docs/articles/01_columnar_int4_bitplanes.md`、`04_silicon_1350gbs_and_64gpu_196k.md`、`23_intelligence_density_and_shannon_fact_ceiling.md`、`24_zero_training_structural_absorption_and_shared_vocab.md`、`README.md` |
| 国际化 | `docs/i18n/README.de.md`、`README.en.md`、`README.es.md`、`README.fr.md`、`README.ja.md`、`README.ko.md`、`README.zh-CN.md` |
| 路线图 | `docs/roadmap/V2_CLOSED_LOOP_ARCHITECTURE.md` |
| Domestic-Accel | `hardware/kernels/dom_accel_triton_ops.py` |
| RTL | `hardware/rtl_int4_datapath/README.md`、`cluster4_i4c_pipe4_arb4_sh7.v`、`pe_q32_g128_pipe4_23b_arb4_sh7.v`、`hardware/rtl_ucmc_npu/ucmc_e8m0_opt_unit.v` |
| 复现入口 | `reproduce.sh` |
| 回归测试 | `tests/test_allint4_hpc.py`、`tests/test_bitplane_and_q32.py`、`tests/test_ucmc_silicon.py`、`tests/test_v22_training_and_ucmc.py` |

按文件类型统计为 19 份 Markdown、19 份 Python、3 份 JSON、3 份 Verilog、1 份 C++、1 份 HTML 和 1 份 Shell。

`git diff --check` 仍报告 9 份 Markdown 文件的行尾空格，其中存在 Markdown 显式换行用途。本报告不把这些格式问题列为阻断项。

---

# 三、上一轮 1 P0 + 15 P1 + 5 项一致性问题闭环表

为避免“原反例通过”被误解为“整个功能已获证明”，以下分别列出原回归结果和扩展攻击结果。

## 3.1 上一轮阻断问题

| 旧编号 | 旧问题对应范围 | 原反例复跑 | 本轮独立扩展复核 | 闭环裁定 |
|---|---|---|---|---|
| P0-01 | 四路 cluster skid FIFO 丢数、覆盖与背压 | 原 `72 vs 136` 已恢复为 `136` | 满载保持请求时持续重收，背压无法解除 | **未闭环，P0** |
| P1-01 | 四个 UCMC 黄金模拟器与 RTL 对齐 | H128、累加器、优化器、Mixer 指定向量通过 | 665 拍输出逐位一致，但优化器存在共同数值错误 | 指定对齐通过 |
| P1-02 | E8M0 SR、mantissa carry、unsigned v、次正规下界 | 指定 SAT 与全 seed 枚举通过 | 次正规状态下 Q1.14 步长放大 16 倍 | **未闭环，P1** |
| P1-03 | Q32 sticky `ood_flag` | 原 7 拍向量通过 | 任意已置位状态保持、复位清除通过 | **通过** |
| P1-04 | Epoch-RCU 升级与回收交错 | 原交错复跑通过 | 六线程压力无挂起或残余活动计数 | **CPU 范围通过** |
| P1-05 | BitPlane-FS HF 原子发布及写锁 | 原提交前失败及恢复场景通过 | 新代删除 sidecar 时仍可读取旧代文件 | **未闭环，P1** |
| P1-06 | Auto-KV 预算低估 | 三个旧反例全部修复 | 非标准 head_dim、默认单请求口径、静态比例耦合失效 | **未闭环，P1** |
| P1-07 | KV 尾部保留大块父 storage | 32769-token 反例通过 | 小切片物理 storage 也通过 | **通过** |
| P1-08 | 自定义掩码隔离 | dense 原反例及 packed mask 用例通过 | 历史封块污染、未来 mask 行改变过去输出 | **未闭环，P1** |
| P1-09 | Domestic-Accel 32-token 边界解码 | 原边界首次调用、9 组分区计划通过 | 重复调用改变输出，Domestic-Accel 尾部 PV 公式分歧 | **未闭环，P1** |
| P1-10 | OrthFisher checkpoint 恢复零浮点 | FP32/BF16 均通过 | 非整块长度、逐 tensor、续步一致性通过 | **通过** |
| P1-11 | HPC／ANN 原生调用维度边界 | 原非法维度通过 | DD106 辅助接口与认证标志仍有契约问题 | 指定原例通过 |
| P1-12 | UCMC-CleanEngine 转换与精确字节 | 合成模型转换、基本 payload 通过 | Transformers ABI、包格式、极值与物理去重仍失败 | **未闭环，P1** |
| P1-13 | Theorem S9 全样本与 H20 子集口径 | 正文与 Ledger 四组回归通过 | 归档目录仍将 H20 系数标为 16 模型 | **未闭环，P1** |
| P1-14 | 归档 JSON RFC 8259 合规 | 196/196 通过 | 全仓 205 JSON 双解析器通过，清单一致 | **通过** |
| P1-15 | T5、T6、Domestic-Accel 基准口径与算术说明 | 指定口径及算式复测通过 | 历史 Domestic-Accel S14 仍不具备一般正确舍入保证 | 指定修复通过，保留声明问题 |

## 3.2 上一轮五项一致性问题

| 编号 | 核查内容 | 实测结果 | 状态 |
|---|---|---|---|
| C-01 | HTML BigInt 与 Python 模拟器乘法语义 | `1.0625², S=2` 两端均为 `1.125`，但零 digit 时实际乘法计数仍不同 | **部分闭环** |
| C-02 | Qwen／Llama 生成文本、答案与哈希 | Exact-i64 分别 7/8、8/8，Qwen id=4 同答案异文本已披露 | **通过** |
| C-03 | Sili Pro 数据实际接入 | Pro 权重加载和推理代码存在，逐 tensor 数量一致 | **代码及数据通过** |
| C-04 | 主论文与 Demo PDF 页数 | 主版 42 页，Demo 快照 39 页，当前入口已区分 | **通过** |
| C-05 | 64 GPU 196K 长序列曲线 | 25 步、实际长度、均值、指定步 loss 和训练时间复算一致 | **通过** |

---

# 四、必须修复的 P0

## R-P0-01　四路 FIFO 在全满背压时持续接受部分请求，形成永久 stall 与重复累加

**严重度：P0**  
**证据等级：SAT + 可达轨迹 + 数值守恒反例**

### 精确位置

- `hardware/rtl_int4_datapath/cluster4_i4c_pipe4_arb4_sh7.v:1–4`
- 同文件 `:41–44`
- 同文件 `:86–90`
- 同文件 `:108–125`
- `hardware/rtl_int4_datapath/README.md:11`

关键实现：

```verilog
wire [3:0] tile_ready = (~fifo_full) | grant_oh;
wire [3:0] push_ok    = grp_done & tile_ready;
assign stall_out      = |(fifo_full & ~grant_oh);
```

### 失败机制

模块对外只暴露一个全局 `stall_out`，没有各路 `ready` 或独立接收确认。

假设四个 FIFO 均已满，四个 tile 同时提出下一组事务。上游观察到全局背压，保持请求与数据，等待背压解除。

此时 RTL 每拍仍然允许被仲裁授予的 tile 同时 pop 和 push。

因此：

1. 被授予的 FIFO 计数保持 4。
2. 其余三个 FIFO 计数也保持 4。
3. 下拍仲裁指针移动。
4. `stall_out` 始终为 1。
5. 被保持的请求按轮询顺序反复写入。

### 最小 SAT 复现

下面是实际验证过的缩短版 Yosys 脚本。可以在安装好 YoWASP 的环境中作为 `-p` 输入。

```yosys
read_verilog hardware/rtl_int4_datapath/pe_tile_int4_comp_i8.v hardware/rtl_int4_datapath/cluster4_i4c_pipe4_arb4_sh7.v
prep -top cluster4_i4c_pipe4_arb4_sh7 -flatten
memory_map
async2sync
opt

sat -seq 10 -set-init-zero -set rst_n 1 -set-at 1 rst_n 0 -set grp_done 15 -prove-skip 6 -prove fifo_full 15 -prove stall_out 1

sat -seq 10 -set-init-zero -set rst_n 1 -set-at 1 rst_n 0 -set grp_done 15 -prove-skip 6 -prove push_ok 0 -show stall_out,push_ok,grant_oh,fifo_full
```

第一条性质：

```text
SAT proof finished - no model found: SUCCESS!
```

第二条性质：

```text
SAT proof finished - model found: FAIL!
```

实际反例轨迹：

| 拍 | fifo_full | grant_oh | push_ok | stall_out |
|---:|---:|---:|---:|---:|
| 7 | 1111 | 0001 | 0001 | 1 |
| 8 | 1111 | 0010 | 0010 | 1 |
| 9 | 1111 | 0100 | 0100 | 1 |
| 10 | 1111 | 1000 | 1000 | 1 |

进一步验证全满状态的保持性质：

```yosys
sat -seq 2 -set rst_n 1 -set-at 1 fifo_full 15 -set grp_done 15 -prove fifo_full 15 -prove stall_out 1
```

结果为 `SUCCESS`。

结合从复位可达到全满状态，以及每个轮询指针值对应的 grant 和 push SAT 性质，可以直接归纳出持续保持请求时的永久背压。

### 实际数值守恒检查

使用每笔贡献 64 的确定性输入：

- 第 4–8 拍为五笔全局未背压事务。
- 第 9–12 拍保持同一组请求。
- 第 13 拍撤销请求，允许排空。

每路预期：

\[
5\times64=320
\]

实际每路：

\[
6\times64=384
\]

四路均发生额外累加。

### 已经修好的部分

本轮也验证了以下正向性质：

- 原来丢失的第二笔事务恢复，结果为 136。
- 四路分别在满载且未获 grant 时不写入，SAT 通过。
- 四路分别在满载、获得 grant 且有请求时允许同拍读写，SAT 通过。
- 主动在 `stall_out=1` 时将 `grp_done` 清零，再重新发送，六笔排空结果正确。
- 使用不同 mantissa 标签的六笔事务，守恒结果 552 正确。

问题出在全局接口协议。当前实现依赖外部主动屏蔽 `grp_done` 的脉冲式行为，而该要求没有成为明确、强制、经过验证的公开协议。

**闭环要求**：在对外可观察的握手边界上定义唯一接受事件。可以采用全局原子接受，或暴露每路 `ready` 并建立逐路握手，同时证明背压保持期间不会重复接受、每笔事务恰好提交一次、停止新增请求后能够排空。

---

# 五、必须修复的 P1

以下按根因分为 11 组。每组包含独立可复核的阻断依据。

## R-P1-01　E8M0 优化器错误地将次正规状态的权重步长提前饱和

**证据等级：CPU + SAT**

### 精确位置

- `hardware/rtl_ucmc_npu/ucmc_e8m0_opt_unit.v:234–262`
- `allint4/systems/ucmc_silicon_sim.py:883–900`

RTL：

```verilog
end else if (net_sh >= 10'sd8) begin
    step_raw = 16'd16384;
end
```

黄金模拟器：

```python
elif net_sh >= 8:
    step_raw = 16384
```

该捷径隐含使用了 `m_mag >= 64` 的归一化前提。然而修复后的指数下界允许 `m_mag=1` 等合法次正规值。

### 最小 CPU 反例

```python
from allint4.systems.ucmc_silicon_sim import E8M0OptUnitModel

o = E8M0OptUnitModel()
o.step(1, 1000, 1, -126, 1, -126, 17, -126, 3, 4, 2, 0)
print(o.step(*([0] * 12)))
```

实测：

```text
(1, -3096, 1, -126, 16, -126)
```

两个 EMA 都恰好可表示，不涉及随机舍入误差。

\[
m_{\rm new}=1\times2^{-126}
\]

\[
v_{\rm new}=16\times2^{-126}
\]

\[
net\_sh=-126-(-126)-4-2+14=8
\]

按代码注释所规定的 Q1.14 对齐和信赖域上限：

\[
step=\min(1\ll8,\;16384\gg2)=256
\]

因此：

\[
w_{\rm expected}=1000-256=744
\]

当前结果：

\[
w_{\rm actual}=1000-4096=-3096
\]

**步长放大 16 倍。**

### 最小 SAT 复现

```yosys
read_verilog hardware/rtl_ucmc_npu/ucmc_e8m0_opt_unit.v
prep -top ucmc_e8m0_opt_unit
async2sync
opt

sat -seq 5 -set rst_n 1 -set-at 1 rst_n 0 -set lfsr_seed_en 0 -set-at 2 lfsr_seed_en 1 -set valid_in 0 -set-at 3 valid_in 1 -set w_in 1000 -set g_q_in 1 -set g_exp_in -126 -set m_q_in 1 -set m_exp_in -126 -set v_q_in 17 -set v_exp_in -126 -set beta1_sh 3 -set beta2_sh 4 -set lr_sh 2 -set wd_sh 0 -prove-skip 4 -prove valid_out 1 -prove m_q_out 1 -prove m_exp_out -126 -prove v_q_out 16 -prove v_exp_out -126 -prove w_out -3096
```

`-3096` 得到 `SUCCESS`。

替换为正确数学结果 `744` 得到 `FAIL`。

这里没有约束 `lfsr_seed` 的数值，因此错误不依赖某个幸运或不幸的随机种子。

**结论**：随机舍入相关修复有效，但 RTL 和黄金模型共同违反权重更新公式。逐拍相等无法排除这一类共同错误。

---

## R-P1-02　BitPlane-FS 新代删除 HF 元数据文件后，读取接口仍可能混合两个提交代

**证据等级：内存故障注入 + CPU**

### 精确位置

- `allint4/systems/bitplane_store.py:428–454`
- 同文件 `:457–480`
- 同文件 `:819–825`
- `tests/test_bitplane_and_q32.py:359–449`

关键实现：

```python
cand = get_hf_meta_dir(store_dir, meta=meta) / filename
if cand.exists():
    return cand
return store_dir / filename
```

### 失败机制

当 generation 3 已经原子发布，而根目录便利副本仍保留 generation 2 的文件时：

- generation 3 包含新版 `config.json`。
- generation 3 有意删除 `tokenizer.json`。
- generation 2 的根目录 `tokenizer.json` 尚未清理。

此时 `get_hf_meta_path` 会将新配置和旧 tokenizer 同时交给读者。

### 最小只读复现

```python
from pathlib import Path
from unittest.mock import patch
from allint4.systems.bitplane_store import get_hf_meta_path

s = Path("/store")
meta = {
    "hf_meta": {
        "dir": "hf_meta_g3",
        "files": {"config.json": {}},
    }
}

present = {
    s / "hf_meta_g3/config.json",
    s / "tokenizer.json",
}

with patch.object(Path, "is_dir",
                  lambda p: p == s / "hf_meta_g3"), \
     patch.object(Path, "exists", lambda p: p in present):
    for n in ("config.json", "tokenizer.json"):
        print(get_hf_meta_path(s, n, meta))
```

实测：

```text
/store/hf_meta_g3/config.json
/store/tokenizer.json
```

### 实际故障注入结果

复用仓库 HF 测试的假模型目录构造流程，在第三代模型中省略 `tokenizer.json`，于 `post_commit_pre_root_sync` 注入崩溃。

读取结果：

```text
config.json       {"id": 3}
tokenizer.json    {"tok_id": 2}
```

执行恢复后，旧 tokenizer 被清除。

五个常规注入点的恢复代数均正确，但恢复前仍存在静默混代窗口。

**闭环要求**：一旦 manifest 已声明受版本控制的 `hf_meta`，该 generation 就必须是权威文件集合。缺失文件应返回缺失或抛出异常。根目录回退可以只保留给没有版本化元数据的旧格式。

---

## R-P1-03　Auto-KV 仍会给出无法兑现的 SAFE 与静态显存配置

**证据等级：CPU + 真实 Qwen3Config 结构核对**

本组存在三个独立边界。

### A. 合法 `head_dim` 导致权重低估

精确位置：

- `allint4/ucmc/ucmc_converter.py:529–556`
- 同文件 `:618–626`
- 同文件 `:644–657`
- 同文件 `:705–739`

权重估计使用：

```python
est_params_per_layer = (
    4 * hidden * hidden
    + 3 * hidden * (...)
)
```

但 KV 计算随后承认独立的 `head_dim`。

### 最小复现

```python
from allint4.ucmc.ucmc_converter import build_ucmc_manifest

cfg = dict(
    num_hidden_layers=32,
    hidden_size=4096,
    num_attention_heads=32,
    num_key_value_heads=32,
    head_dim=256,
    intermediate_size=11008,
    vocab_size=32000,
    tie_word_embeddings=False,
)

b = build_ucmc_manifest(
    "dense", cfg,
    hbm_gib=16,
    max_ctx_len=4096,
    max_running_reqs=1
)["zero_tuning_bootstrap"]

print(b["config_dimensions_verified"])
print(b["kv_budget_verdict"])
print(b["full_concurrency_kv_check"])
print(b["kv_budget_ledger"]["memory_ledger_gib"])
```

实测：

| 项目 | 返回值 |
|---|---:|
| config_dimensions_verified | True |
| kv_budget_verdict | SAFE |
| full_concurrency_kv_verdict | SAFE |
| 权重总估计 | 3.645 GiB |
| 满并发预计峰值 | 15.265 GiB |
| 安全阈值 | 15.360 GiB |

本轮另外使用 Transformers 真实 Qwen3 模型在 `meta` 设备建立同配置结构，得到单层注意力矩阵：

```text
Q  (8192, 4096)
K  (8192, 4096)
V  (8192, 4096)
O  (4096, 8192)
```

主干二维参数数目为：

\[
8,623,489,024
\]

即使全部仅按裸 4-bit 计费：

```python
print((4*4096*8192 + 3*4096*11008)*32/2/2**30)
```

也得到：

```text
4.015625 GiB
```

仅主干已经超过当前包含 embedding 和 head 在内的总权重估计。

按清单自身返回的 4.1875 bits/param 补回被遗漏的参数，额外需要：

\[
2,147,483,648\times4.1875/8
=1.046875\ \mathrm{GiB}
\]

满并发预计峰值从 15.265294 GiB 上升至约 **16.312169 GiB**，超过 16 GiB 物理容量。

这是预算公式层面的确定性反例，未在 GPU 上实际触发 OOM。

### B. 默认单请求调用与显式单请求调用产生相反裁决

精确位置：

- `allint4/ucmc/auto_kv_budget.py:320–338`
- 同文件 `:369–398`
- 同文件 `:413–425`

```python
from allint4.ucmc.auto_kv_budget import *

l = compute_deterministic_kv_budget(
    96, 4,
    FLAGSHIP_KV_SPECS["mla_moe_600b"],
    81 * GIB,
    max_running_reqs=8
)

t = l["safe_max_total_tokens"]

for kw in (
    {},
    {"num_requests": 1},
    {"request_lengths": [t]},
):
    a = check_requested_kv_tokens(l, t, **kw)
    print(t, a["verdict"], a["overflow_bytes"])
```

实测：

```text
252992 SAFE 0.0
252992 OOM_RISK 7683598.080001831
252992 OOM_RISK 7683598.080001831
```

无参数默认分支被文档描述为 pool-level／single-request default，但该路径没有根据单请求增长后的最大上下文重算页表。

如果默认接口仅表示独立 KV 池容量，就必须明确限制其语义，避免将这个 `SAFE` 用于单请求工作负载安全判定。

### C. `safe_mem_fraction_static` 无法容纳同时推荐的静态分配

精确位置：

- `allint4/ucmc/auto_kv_budget.py:184–198`
- `allint4/ucmc/ucmc_converter.py:491–508`

```python
from allint4.ucmc.auto_kv_budget import *

l = compute_deterministic_kv_budget(
    192, 4,
    FLAGSHIP_KV_SPECS["mla_moe_600b"],
    65 * GIB,
    max_running_reqs=8
)

m = l["memory_ledger_bytes"]

print(l["safe_max_total_tokens"])
print(l["safe_mem_fraction_static"])
print((65 * GIB + m["kv_pool_bytes"]) / GIB)
print((65 * GIB + m["swa_bytes"] + m["kv_pool_bytes"]) / GIB)
```

结果：

```text
48720512
0.9
173.72459228515623
174.13709227919577
```

而推荐比例能够容纳：

\[
192\times0.90=172.8\ \mathrm{GiB}
\]

连权重加 KV 都超过上限约 0.925 GiB。计入 SWA 和注释规定的 1 GiB runtime pad 后，缺口进一步增大。

**闭环要求**：由真实投影维度计算权重，对工作负载和内存池分别建模，将静态比例上限加入 token 求解约束，并在无法满足两种推荐值时明确报告降级或不可行。

---

## R-P1-04　UCMC 物理转换包与其随包 manifest 的格式、位宽及跳层策略不一致

**证据等级：CPU**

### 精确位置

- `allint4/ucmc/ucmc_converter.py:618–620`
- 同文件 `:753–760`
- 同文件 `:796–826`
- 同文件 `:874–880`
- 同文件 `:941–959`
- 同文件 `:971–985`

### A. 对外清单宣称 E5M3，实际写入 FP32 scales

```python
import torch
from allint4.ucmc.ucmc_converter import convert_state_dict_to_ucmc

cfg = dict(
    num_hidden_layers=32,
    hidden_size=4096,
    num_attention_heads=32,
    num_key_value_heads=32,
    intermediate_size=11008,
    vocab_size=32000,
)

name = "model.layers.12.q_proj.weight"
p = convert_state_dict_to_ucmc(
    {name: torch.ones(128, 128)}, cfg
)

print(p["packed_bytes"])
print(p["manifest"]["unified_fields"]["core_field"])
print(p["packed_state_dict"][name + ".scales"].dtype)
```

实测：

```text
8704
scale_format = E5M3-Ceil
bits_per_param = 4.0625
torch.float32
```

实际编码由以下操作产生：

```python
scales = (amax / 7.0).clamp_min(1e-8)
```

不存在对应的 E5M3 ceil 编码。

| 项目 | manifest 推导 | 实际物理包 |
|---|---:|---:|
| INT4 payload | 8192 B | 8192 B |
| 128 个 scale | 128 B | 512 B |
| 合计 | 8320 B | 8704 B |
| 实际 bits/param | 4.0625 | 4.2500 |

`packed_bytes` 这一字段对返回 tensor 的计数是正确的。错误发生在同一个转换包中同时存在两套不相容的格式说明。

### B. 自定义 MCKP 开销参数没有传递给随包 manifest

```python
name = "model.layers.31.q_proj.weight"

p = convert_state_dict_to_ucmc(
    {name: torch.ones(128, 128)},
    cfg,
    max_vram_overhead_pct=0
)

print(p["auto_mckp_s2_layers"])
print(p["manifest"]["zero_tuning_bootstrap"]
        ["auto_mckp_skip_layers"])
print(p["counts"])
```

实测：

```text
[]
[31]
{'int4_fused': 1, 'int8_s2': 0, ...}
```

第 971 行重新调用：

```python
build_ucmc_manifest(model_name, hf_config)
```

导致 manifest 使用默认策略。

**闭环要求**：区分目标硬件拓扑的理论格式与当前物理容器的实际格式。所有实际 dtype、group size、padding、Hadamard、AWQ 和跳层策略都应由最终打包结果统一导出，并据此重新核算位宽和预算。

---

## R-P1-05　UCMC 对合法有限 BF16 极值进行 Hadamard 转换时可产生 Inf scale 与 NaN 权重

**证据等级：CPU**

### 精确位置

- `allint4/ucmc/ucmc_converter.py:817–826`
- 同文件 `:829–840`
- 同文件 `:1003–1014`
- `allint4/ucmc/ucmc_clean_engine.py:227–236`
- 同文件 `:433–456`

### 最小复现

```python
import torch
from allint4.ucmc.ucmc_converter import (
    convert_state_dict_to_ucmc,
    dequantize_ucmc_state_dict,
)

w = torch.full(
    (1, 128), 2.0**125,
    dtype=torch.bfloat16
)

assert torch.isfinite(w).all()

p = convert_state_dict_to_ucmc({"x.weight": w})

print(p["packed_state_dict"]["x.weight.scales"])
print(dequantize_ucmc_state_dict(p)["x.weight"][0, 0])
```

实测：

```text
tensor([[inf]])
tensor(nan)
```

原因是归一化 \(H_{128}\) 对常量向量的最大旋转结果为：

\[
2^{125}\sqrt{128}> \mathrm{FP32}_{\max}
\]

虽然输入是完全合法的 BF16 有限数，Hadamard 乘法的中间值已经溢出。随后除以 7 的 scale 计算来得太晚。

同样的输入送入 `pack_kv_int4`，会触发：

```text
pack_kv_int4 produced non-finite float32 scale
```

这条路径至少显式失败。容器转换路径会产出可返回、可继续传播的无效对象。

本例属于极端数值边界，不意味着常规 Qwen 权重会达到该数量级。但对于接受任意有限张量且以数值可靠性为公开特征的转换工具，静默写入 Inf/NaN 仍属于必须修复的数据完整性问题。

**闭环要求**：在旋转前使用安全的二进制缩放，或清晰限制可接受的转换域并在生成容器之前拒绝越界输入。最终 scales 和重建权重应具备显式有限性检查。

---

## R-P1-06　自定义注意力掩码仍无法实现严格隔离

**证据等级：CPU**

### 精确位置

- `allint4/inference/backend_ops.py:1266–1273`
- 同文件 `:1287–1338`
- 同文件 `:1477–1491`
- 同文件 `:1586–1601`
- `allint4/inference/kv_cache.py:166–182`
- 同文件 `:304–337`
- 同文件 `:365–375`
- 同文件 `:398–411`

### A. 历史封块中被掩码禁止的 K 仍污染可见输出

```python
import torch
from allint4.inference.backend_ops import (
    portable_blk32_e5m3_q2p2_sdpa as sd
)
from allint4.inference.kv_cache import AllINT4KVLayer

q, k, v = torch.zeros(3, 1, 1, 33, 32)
q[..., 16] = 1
k[:, :, 0, 16] = 1
v[:, :, 0, :] = 1

mask = torch.ones(33, dtype=torch.bool)
mask[31] = False

for z in (0, -100):
    k[:, :, 31, 16] = z

    layer = AllINT4KVLayer()
    layer.update(k[:, :, :32], v[:, :, :32])
    layer.clear_recent_raw()

    proxy = layer.update(k[:, :, 32:], v[:, :, 32:])

    out = sd(
        q[:, :, -1:], *proxy,
        scale=1,
        attn_mask=mask,
        is_causal=False
    )

    print(out[0, 0, -1, 0].item())
```

实测：

```text
0.07940208911895752
0.025811249390244484
```

唯一改变的 K 位于被明确禁止的 token 31。

补充控制组：

| 输入形式 | z=0 | z=−100 |
|---|---:|---:|
| Dense K/V | 0.0806933343 | 0.0806933343 |
| 历史封块代理 | 0.0794020891 | 0.0258112494 |

布尔 mask、4D `-inf` mask，以及 `is_causal=True/False` 均能复现。

此次修复在 SDPA 处关闭了自定义 mask 的 block 量化选择。但是历史缓存的 `k_tok` 已由此前共享量化的 `kq_blk` 解码得到。被禁止 token 对共享量化参数的影响无法通过后续 score mask 消除。

### B. 未来 query 的 mask 行能够改变以前 query 的输出

```python
import torch
from allint4.inference.backend_ops import (
    portable_blk32_e5m3_q2p2_sdpa as sd
)

q, k, v = torch.zeros(3, 1, 1, 34, 32)
q[..., 16] = 1
k[:, :, 0, 16] = 1
k[:, :, 31, 16] = -100
v[:, :, 0, :] = 1

for allowed in (True, False):
    m = torch.ones(34, 34, dtype=torch.bool).tril()
    m[33, 0] = allowed

    print(sd(
        q, k, v,
        scale=1,
        attn_mask=m,
        is_causal=True
    )[0, 0, 32, 0].item())
```

实测：

```text
0.025811249390244484
0.0806933343410492
```

只有第 33 行 mask 被改变，第 32 行 query、K/V 和自身 mask 全部保持不变。

根因是 `_mask_ok` 针对完整 mask 全局计算。任意一行不再符合标准因果模板，就会为整批 query 切换量化路径。

这直接违反 `backend_ops.py:1273` 宣称的严格前缀一致性。

**闭环要求**：对自定义隔离范围保留独立可使用的 K 表示，或者在物理 KV 已不可逆地跨越隔离边界时明确拒绝请求。量化路径的选择不得依赖未来 query 的 mask 行。

---

## R-P1-07　同一个 32-token 已封块缓存连续读取两次，返回不同结果

**证据等级：CPU**

### 精确位置

- `allint4/inference/kv_cache.py:248–255`
- 同文件 `:304–337`
- 同文件 `:398–420`
- `allint4/inference/backend_ops.py:1451–1458`
- 同文件 `:1646–1649`
- `hardware/kernels/dom_accel_triton_ops.py:431–467`

### 最小复现

```python
import torch
from allint4.inference.backend_ops import (
    portable_blk32_e5m3_q2p2_sdpa as sd
)
from allint4.inference.kv_cache import AllINT4KVLayer

q, k, v = torch.zeros(3, 1, 1, 32, 32)
q[..., 16] = 1
k[:, :, 0, 16] = 1
k[:, :, 31, 16] = -100
v[:, :, 0, :] = 1

l = AllINT4KVLayer()
l.update(k[:, :, :31], v[:, :, :31])
l.clear_recent_raw()

proxy = l.update(k[:, :, 31:], v[:, :, 31:])

def f():
    return sd(
        q[:, :, -1:], *proxy,
        scale=1,
        is_causal=True
    )[0, 0, -1, 0].item()

print(f(), f())
```

实测：

```text
0.08315885066986084 0.0320119634270668
```

两次调用之间没有显式进行任何缓存更新或 `clear_recent_raw()`。

第一次调用结束时，SDPA 自行清除 `_recent_raw_k`。第二次调用时，`_check_causal_query` 因为 query 恰好处于 block-final 位置而放行，随后使用已封块近似值。

Domestic-Accel 新增的分区计划器对于缺少 raw 的精确边界会拒绝处理。通用路径却静默返回另一个结果。

原首次 decode 修复确实生效。额外测试 18 组普通随机配置，每组 65 个 token，涵盖 FP32/BF16、D=32/64/128 和三种 RoPE 宽度，正常逐 token decode 与 prefill 均得到零差异。

故障明确集中在**同一个封块状态的重复读取和接口承诺**。

**闭环要求**：保留必要的同块独立表示，或者将该代理定义并实现为可检测的单次消费对象。缺少 raw 而无法保证语义时应拒绝调用。

---

## R-P1-08　Domestic-Accel 与 CUDA 专用 Attention 路径仍缺少通用前向所承诺的数值等价性

**证据等级：Domestic-Accel 源码 CPU 重放 + CUDA 源码推导 + CPU 物理缓存验证**

本机没有 Domestic-Accel/H20，因此本项不声称获取了设备运行日志。以下算式差异可以从当前提交的核代码直接导出。

### A. Domestic-Accel 尾部 PV 的舍入与补偿不一致

精确位置：

- `hardware/kernels/dom_accel_triton_ops.py:47–48`
- 同文件 `:402–428`
- 同文件 `:529–545`
- `allint4/inference/backend_ops.py:1211–1250`
- 同文件 `:1455–1468`
- 同文件 `:1537–1540`
- 同文件 `:1621–1625`

最小输入：

```python
import torch
from allint4.inference.backend_ops import (
    portable_blk32_e5m3_q2p2_sdpa as sd
)

q, k, v = torch.zeros(3, 1, 1, 2, 32)
v[..., 0] = 0.5
v[..., 1] = 15.0

print(sd(
    q, k, v,
    scale=1.0,
    is_causal=True
)[0, 0, -1, :2])
```

通用 CPU prefill 与 CPU cached decode：

```text
[-0.017578125, 15.01171875]
```

本轮提取实际 Triton `_dom_accel_tail_pv_k` 和它调用的舍入、E5M3、补偿函数，在 CPU 上解释执行原有算式，结果为：

```text
[0.986328125, 15.013671875]
```

在长度 2、4、16 的均匀注意力输入上均重复得到上述差异。

其首维可以直接手算。

```text
P = 1/2
vmin = 0
vmax = 15
vs = 1
```

Domestic-Accel `_rnear(0.5)` 得到 1，而通用路径 `torch.round(0.5)` 得到 0。

Domestic-Accel 随后得到：

\[
q_v=1-8=-7
\]

\[
sp=9/64,\quad q_{p0}=7,\quad q_{p1}=2
\]

\[
2\left[-7(7+2/16)(9/64)(1/2)+4\right]
=0.986328125
\]

两条路径还具有逐 token 与逐块补偿、浮点 bias 与三切片 bias 的区别。只修一个 tie-breaking 规则不足以保证所有输入一致。

### B. CUDA Flash 的 dense 前向和物理 KV 解码使用不同 K 表示

精确位置：

- `allint4/inference/backend_ops.py:1348–1355`
- 同文件 `:1387–1418`
- 同文件 `:1425–1445`
- `hardware/kernels/cuda_flash_decode_u8_kv.cu:116–170`
- 同文件 `:265–307`
- 同文件 `:318–390`
- `allint4/inference/kv_cache.py:166–182`

使用以下输入，在支持 CUDA Flash 的机器上关闭可选 MMA prefill 路径，即可专门对照 DP4A 分支：

```python
import os
os.environ["ALLINT4_DISABLE_FLASH_PREFILL_MMA"] = "1"

import torch
from allint4.inference.backend_ops import (
    portable_blk32_e5m3_q2p2_sdpa as sd,
    BACKEND,
)
from allint4.inference.kv_cache import AllINT4KVLayer

assert BACKEND.flash_u8_lib is not None

for z in (0.0, 1.0):
    q, k, v = torch.zeros(3, 1, 1, 33, 32, device="cuda")
    q[..., 16] = 1
    k[:, :, 0, 16] = z
    k[:, :, 31, 16] = -100
    v[..., 1] = -8
    v[..., 2] = 7
    v[:, :, 0, 0] = 7

    pre = sd(q, k, v, scale=1, is_causal=True)

    l = AllINT4KVLayer()
    l.update(k[:, :, :32], v[:, :, :32])
    l.clear_recent_raw()
    p = l.update(k[:, :, 32:], v[:, :, 32:])

    dec = sd(
        q[:, :, -1:], *p,
        scale=1,
        is_causal=True
    )

    print(z, pre[0, 0, -1, 0], dec[0, 0, -1, 0])
```

本机已实际构造上述两个物理缓存。在 `z=0` 和 `z=1` 时，**全部 11 组相关缓存 tensor 逐位相等**。

原因是共享 K scale 均被量化为 7，两个值的编码都为 14。

然而 CUDA dense 路径在 `backend_ops.py:1411–1418` 将 `nb=0`、`rd_eff=0`，整段 K 通过 raw 逐 token 量化。该分支能够区分 0 和 1。

根据对应 CUDA 核的算式，在这个反例中：

\[
r=(7+2/16)\times9/64=1.001953125
\]

dense 路径两个首维结果预计约为：

\[
7r/32=0.2191772461
\]

与

\[
7r/(1+31e^{-r^2})\approx0.5674602759
\]

物理缓存已经将两个不同输入映射到完全相同的状态。通过该状态进行 cached decode，无法同时与上述两个不同的 dense 结果等价。

上述小数是源码推导值，具体 GPU 舍入末位和实测值仍需 H20 确认。

**闭环要求**：统一 dense、physical cache、Domestic-Accel、CUDA 的量化分区、舍入规则和 PV 补偿定义。在专用设备上加入边界、tie、共享量化碰撞及跨块对照测试。

---

## R-P1-09　Transformers 5.27.1 下两个正式缓存接口均无法用于真实模型前向

**证据等级：CPU，真实 Transformers 5.27.1，真实两层 Qwen3 与 Llama**

### 精确位置

- `requirements.txt:5`
- `allint4/ucmc/ucmc_clean_engine.py:484–497`
- 同文件 `:577–583`
- 同文件 `:728–733`
- `allint4/inference/kv_cache.py:475–490`
- `allint4/inference/run.py:933–935`
- `allint4/inference/verify.py:90–99`

仓库声明：

```text
transformers>=4.48
```

两个缓存的 `update` 只接受 `cache_kwargs`，而本地实际 Transformers 5.27.1 中 Qwen3 和 Llama 均以 `kwargs=kwargs` 调用。

### 最小离线复现

```python
import torch
import transformers
from transformers import Qwen3Config, Qwen3ForCausalLM
from allint4.ucmc.ucmc_clean_engine import UCMCSurpriseColdCache
from allint4.inference.kv_cache import AllINT4DynamicCache

print(transformers.__version__)

m = Qwen3ForCausalLM(Qwen3Config(
    vocab_size=128,
    hidden_size=128,
    intermediate_size=256,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
)).eval()

for c in (
    UCMCSurpriseColdCache(2, 32, torch.device("cpu")),
    AllINT4DynamicCache(),
):
    try:
        m(
            input_ids=torch.ones((1, 4), dtype=torch.long),
            past_key_values=c,
            use_cache=True
        )
    except Exception as e:
        print(type(c).__name__, repr(e))
```

实际输出：

```text
5.27.1

UCMCSurpriseColdCache
TypeError("UCMCSurpriseColdCache.update() got an unexpected keyword argument 'kwargs'")

AllINT4DynamicCache
TypeError("AllINT4DynamicCache.update() got an unexpected keyword argument 'kwargs'")
```

外部依赖实际触发位置为：

```text
transformers/models/qwen3/modeling_qwen3.py:253
transformers/models/llama/modeling_llama.py:252
```

### 端到端检查一：真实 Qwen3

额外构造两层 BF16 Qwen3，执行实际 AWQ 统计与 CleanEngine 原地转换。

| 项目 | 实测 |
|---|---:|
| INT4 Linear | 14 |
| INT8 Head | 1 |
| INT4 Embedding | 1 |
| 转换前参数和 buffer | 656,960 B |
| 转换后参数和 buffer | 192,576 B |
| 普通前向 logits | 有限 |
| 首次自定义缓存前向 | **TypeError** |

### 端到端检查二：仓库 `tests/smoke_cpu.py` 同款 Llama

为满足全程只读要求，在内存中使用原烟测的模型构造代码、真实 safetensors 序列化、转换器、加载器及 runner，替换持久化 I/O 和模型目录读取。

实测：

```text
Telemetry hooked=14
Packed safetensors=705704 B
run.py CPU generation
int_mm=424
banned=0/0
```

进入 `verify.py` 的物理 Cache gate 后，同样出现 `unexpected keyword argument 'kwargs'`。

仅在独立诊断进程内适配 `update` 的额外参数，再次执行验证器，得到：

```text
Gate 1 Sandbox   PASS
Gate 2 Causal    rev17=0.00e+00 rev32=0.00e+00
Gate 3 Cache     pos31=0.00e+00 pos35=0.00e+00
Gate 5 Gen       PASS
```

该诊断没有修改仓库文件，其目的在于定位失败边界。原提交本身仍不能通过该验证流程。

**闭环要求**：适配所支持 Transformers 版本的缓存 ABI，并把真实小型 Qwen3／Llama 模型的离线转换、前向、物理缓存和生成纳入自动化回归。若仅支持特定版本范围，需要使实际依赖声明与支持范围相符。

---

## R-P1-10　CleanEngine 首次驱逐的物理辅助状态重复计费，现有测试固定了错误期望

**证据等级：CPU，直接检查底层 storage**

### 精确位置

- `allint4/ucmc/ucmc_clean_engine.py:546–575`
- 同文件 `:628–637`
- `tests/test_v22_training_and_ucmc.py:465–475`

首次驱逐时：

```python
self.bg_mean[layer_idx] = cur_mean

self.cold_k_center[layer_idx] = (
    cur_mean.to(torch.float32).detach()
)
```

`cur_mean` 已是 FP32。`to(torch.float32)` 不需要新分配，`detach()` 也不复制 storage。

因此两个属性指向同一物理存储。

### 最小复现

```python
import torch
from allint4.ucmc.ucmc_clean_engine import UCMCSurpriseColdCache

c = UCMCSurpriseColdCache(1, 128, torch.device("cpu"))
x = torch.zeros(1, 8, 2048, 128, dtype=torch.bfloat16)
c.update(x, x.clone(), 0)

print(c.bg_mean[0].data_ptr() == c.cold_k_center[0].data_ptr())

ts = [c.H] + [
    t
    for a in vars(c).values()
    if isinstance(a, list)
    for t in a
    if torch.is_tensor(t)
]

physical = sum({
    (t.device, t.untyped_storage().data_ptr()):
        t.untyped_storage().nbytes()
    for t in ts
}.values())

print(c.total_cache_bytes(), physical)
```

实测：

```text
True
1422336 1418240
```

单层重复计入 4096 字节。

### 36 层实测

| 项目 | 字节 |
|---|---:|
| KV payload | 48,365,568 |
| KV payload MiB | 46.125 |
| 报告的辅助状态 | 544,768 |
| 报告的驻留总量 | 48,910,336 |
| 去重后的真实 tensor storage | 48,762,880 |
| **多计** | **147,456** |

差异恰好等于：

\[
36\times8\times128\times4=147456
\]

再次执行一次更新后，`bg_mean` 重新分配，两个统计值恢复一致。

**重要区分**：46.125 MiB 的 KV payload 计算已被实际验证为正确。本项针对明确声称物理辅助状态和总驻留量的接口，以及当前将同一 storage 重复计入的测试断言。

影响幅度有限，但本次修复以“精确物理字节核算”为验收内容，因此必须闭环。

---

## R-P1-11　Theorem S9 归档目录仍将 14 个 H20 样本的系数归给全部 16 个模型

**证据等级：归档独立复算**

### 精确位置

- `data/archive/README.md:47`
- `data/archive/13_intelligence_density_and_zero_train/theorem_s9_real_zoo_intelligence_density.json:3–12`
- 对照 `docs/articles/23_intelligence_density_and_shannon_fact_ceiling.md:41–52,94`
- 对照 `docs/MASTER_DATA_LEDGER.md:112–113`

归档目录第 47 行仍写：

> `Theorem S9` 16 模型智能密度反幂律（γ=0.8874, R²=0.9629）

这组数字属于 14 个 H20 模型的子集。

### 最小复算

```python
import glob
import json
import numpy as np

p = glob.glob(
    "data/archive/13*/theorem_s9_real_zoo*.json"
)[0]

rows = json.load(open(p))["rows"]

for r in (
    rows,
    [z for z in rows if z["platform"] == "H20"],
):
    for col in ("rho_static_i4", "rho_static_base"):
        x, y = np.log([
            [z[k] for z in r]
            for k in ("n_total_b", col)
        ])

        gamma = -np.polyfit(x, y, 1)[0]
        r2 = np.corrcoef(x, y)[0, 1] ** 2

        print(len(r), col, gamma, r2)
```

### 本轮独立回归结果

| 样本 | 密度 | γ | R² | γ 的 95% CI |
|---|---|---:|---:|---|
| 全部 16 | AllINT4 | 0.89285945 | 0.98313208 | [0.825820, 0.959899] |
| 全部 16 | 基线 | 0.78523577 | 0.94492533 | [0.676569, 0.893903] |
| H20 14 | AllINT4 | 0.88742568 | 0.96286027 | [0.777803, 0.997048] |
| H20 14 | BF16 基线 | 0.89318896 | 0.93005731 | [0.739129, 1.047249] |

同时确认：

- 16/16 行的 `reason_score_i4` 和 `reason_score_base` 都有变化。
- 差值范围为 −10.59 至 +6.35。
- H20 子集平均增益为 3.76785714。
- 新文章和 Ledger 的四组回归、四组置信区间均与复算一致。

原始 JSON 顶层仍以 `models_audited=16` 搭配 `0.8874/0.9629` 的未明确标注样本范围的 verdict。应保留原始数据的历史意义，同时在相邻说明或版本化的派生统计中清楚标识样本选择。

由于该问题直接涉及公开定理实证的样本范围，而且上一轮已将其列为重要统计口径问题，本轮判定为未闭环。

---

# 六、全量单元测试与独立 CPU 数值复核

## 6.1 仓库自带测试

本轮执行以下全部 14 个 `test_*.py` 测试文件对应的单元测试。

| 测试文件 | 通过数 | 结果 |
|---|---:|---|
| `tests/test_auto_bootstrap.py` | 14 | PASS |
| `tests/test_core_5tracks.py` | 5 | PASS |
| `tests/test_bitplane_comm.py` | 6 | PASS |
| `tests/test_bitplane_dma.py` | 7 | PASS |
| `tests/test_zerofloat_zkml.py` | 6 | PASS |
| `tests/test_precision_type_checker.py` | 35 | PASS |
| `tests/test_ucmc_silicon.py` | 16 | PASS |
| `tests/test_bitplane_vr.py` | 15 | PASS |
| **标准库主测试小计** | **104** | **PASS** |
| `tests/test_bitplane_3dgs.py` | 7 | PASS |
| `tests/test_allint4_hpc.py` | 11 | PASS |
| `tests/test_core.py` | 6 | PASS |
| `tests/test_v22_training_and_ucmc.py` | 11 | PASS |
| `tests/test_bitplane_and_q32.py` | 8 | PASS |
| `tests/test_bitplane_ann.py` | 12 | PASS |
| **总计** | **159** | **PASS** |

### 执行条件说明

- 需要创建临时目录或文件的测试，在内存文件系统中执行对应操作。
- HPC 测试关闭自动构建 C++ 扩展，使用 NumPy／Python 数值路径。
- ANN 使用本地已经存在的动态库，其核心 C++ 源文件未在本次目标提交中变更。
- 159 项通过包含上述环境适配条件。
- `tests/smoke_cpu.py` 属于额外 CLI 烟测，没有计入 159 项。其内存端到端重放在原版缓存 ABI 处真实失败。

因此，**159/159 PASS 和本报告的拒绝裁决同时成立。**

## 6.2 独立数学与算法验证

| 验证内容 | 本机实际结果 |
|---|---|
| Signed INT8 位平面组合 | 65,536 对穷举，0 错误 |
| INT12 组合覆盖 | 4096 码覆盖与非法空洞检查通过 |
| Zero-Magic 独立自测 | 4096 输出，0 bit mismatch |
| BitPlane 延迟偏移公式 | 65,536 对，0 错误 |
| Composable PE 窗口 | 2,000 组，0 错误 |
| Q32 随机差分 | 20,000 组，0 mismatch |
| Q32 精确域／OOD | 6654 精确，13346 OOD |
| MCKP 小实例 | 500 个随机问题与完整穷举最优值一致 |
| \(\tau^*(K)\) 区间 | 191 个 K × 两组 act_levels，95 位 Decimal 验证通过 |
| \(\tau^*(K)\) 区间宽度 | 小于 \(10^{-21}\) |
| 五 limb 有符号 Q127.32 → FP32 | 7236 个独立精确 RNE 用例，0 差异 |
| BF16 双模式 codec | 65,536/65,536 编码通过，0 位错 |
| 多模态 codec | 文本、8×8×3 图像、16-bit PCM 通过 |
| Bootstrap／Roofline | 原有主测试及指定配置路径通过 |

注意，`hardware/rtl_int4_datapath/testbench_fraction_diff.py` 是 Python `Fraction` 算术验证。其大规模向量结果属于数学参考测试，未计入 Verilog SAT 证明数量。

## 6.3 HPC Super-FP64／DD106／FP128

本轮对 `AllInt4Engine` 的 FP64 认证路径使用独立 `Fraction` oracle。

\[
C_{ij}^{*}
=
\operatorname{RN}_{64}
\left(
\sum_k
\operatorname{Fraction}(A_{ik})
\operatorname{Fraction}(B_{jk})
\right)
\]

结果：

| 项目 | 数量 |
|---|---:|
| 独立参考输出 | 1536 |
| 进入精确 fallback | 1330 |
| 由区间直接认证 | 206 |
| 位差异 | **0** |

额外覆盖：

- 最大有限 binary64。
- 最小次正规数。
- 极端指数相乘。
- 正负溢出至无穷。
- 极小负值舍入至负零。
- 强抵消与指数跨度。

上述补充向量在所测 `certified_exact=True, precision="fp64"` NumPy 路径中均正确。

其他 HPC 结果：

| 核查 | 结果 |
|---|---|
| 近奇异线性求解、IR | 仓库测试通过 |
| DD106 算术与 int64 恢复 | 仓库测试通过 |
| 变系数 Poisson | 仓库测试通过 |
| 特征值和 N-body 确定性 | 仓库测试通过 |
| HPC6 S29 Decimal-80 良条件 CPU 重放 | 相对误差约 \(3.793\times10^{-36}\) |
| HPC6 病态案例 | 真值相对误差约 \(3.793\times10^{-13}\) |
| 同一病态案例输入尺度误差 | 约 \(3.595\times10^{-36}\) |
| Split-K 1/8/16 | 所测重放结果一致 |

病态案例的条件数约 \(1.055\times10^{23}\)。对外引用时应保持上述两种误差分母的区别。

## 6.4 OrthFisher `load_state_dict`

目标代码：

`allint4/core/orthfisher_e8m0_adamw.py:116–121,165–217`

恢复测试覆盖：

- FP32 参数。
- BF16 参数。
- 64 和 65 元素。
- `uint8` 的 251、255 等高值。
- `int8` 的负 mantissa 与指数。
- 固定随机种子继续优化一步。
- 状态 tensor 的 dtype、payload、持久化内存字节。

实测：

| 参数长度 | 持久状态字节 | 浮点状态 tensor |
|---:|---:|---:|
| 64 | 130 B | 0 |
| 65 | 260 B | 0 |

恢复前后继续优化时，所测参数及整数状态逐位一致。

**该项确认修复有效。**

## 6.5 Epoch-RCU

目标代码：

`allint4/systems/q32_runtime.py:445–519,690–735`

除仓库自带的 25 次定向交错和压力测试外，本轮建立独立六线程压力模型。

| 操作 | 数量 |
|---|---:|
| 升级尝试 | 1400 |
| 驱逐 | 1400 |
| 并发读取 | 400 |
| 结束时 active upgrades | 0 |
| 最终 epoch | 1400 |
| 残余活动读者 | 0 |
| 死锁、超时、断言失败 | 0 |

检查了 `_tier` 与 `W1_T/W2_T` 在转换锁保护下的一致性，以及 generation token 失效后的提交隔离。

这一结果支持 CPU 并发逻辑已经修复。GPU DMA 提交、CUDA event 顺序以及真实 VMM 物理退映射仍须专用环境核对。

## 6.6 BitPlane-FS 崩溃注入与锁

| 注入阶段 | 恢复后的 generation | Merkle 检验 |
|---|---:|---|
| `post_meta_pre_extents` | 2 | PASS |
| `mid_extent` | 2 | PASS |
| `post_extents_pre_manifest` | 2 | PASS |
| `truncated_manifest_tmp` | 2 | PASS |
| `post_commit_pre_root_sync` | 3 | PASS |

写锁使用真实的 `fcntl.flock`，对既有只读文件的独立文件描述符执行互斥检查。

数据区、临时文件、替换和 GC 在内存中完成，`fsync` 没有产生物理持久化效果。本项证明了所测程序状态转换和互斥逻辑，不能替代断电、文件系统日志、NVMe 掉电保护和真实目录同步测试。

额外的缺失 sidecar 混代反例见 R-P1-02。

---

# 七、全部 RTL 综合与形式化清单

## 7.1 19 份 Verilog 通用综合

执行：

```yosys
read_verilog hardware/rtl_*/*.v
hierarchy -check
synth -noabc
check -assert
stat
```

结果：

```text
Verilog files    19
Source modules   42
Generic synth    PASS
check -assert    PASS
Elapsed          105.73 s
Yosys log hash   fdbcf8ff3c
```

### BitPlane DMA，9 份

| 文件，均位于 `hardware/rtl_bitplane_dma/` | 综合 |
|---|---|
| `bp_aos_baseline_ctrl.v` | PASS |
| `bp_aux_reasm_cdc.v` | PASS |
| `bp_burst_coalescer.v` | PASS |
| `bp_dma_engine_sram_top.v` | PASS |
| `bp_dma_engine_top.v` | PASS |
| `bp_soa_dir_ctrl.v` | PASS |
| `bp_soa_dir_sram_ctrl.v` | PASS |
| `bp_tau_threshold_unit.v` | PASS |
| `bp_wave_bucket_sched.v` | PASS |

### INT4 Datapath，4 份

| 文件，均位于 `hardware/rtl_int4_datapath/` | 综合 |
|---|---|
| `cluster4_i4c_pipe4_arb4_sh7.v` | PASS |
| `pe_q32_g128_pipe4_23b_arb4_sh7.v` | PASS |
| `pe_tile_int4_comp_i8.v` | PASS |
| `pe_tile_int4_defcorr.v` | PASS |

### UCMC NPU，6 份

| 文件，均位于 `hardware/rtl_ucmc_npu/` | 综合 |
|---|---|
| `baseline_bf16_sfu_core.v` | PASS |
| `ucmc_conformal_mixer.v` | PASS |
| `ucmc_core_top.v` | PASS |
| `ucmc_e8m0_opt_unit.v` | PASS |
| `ucmc_h128_butterfly.v` | PASS |
| `ucmc_int4_systolic_pe.v` | PASS |

通用综合通过说明指定源能够经过上述 Yosys 处理。它没有证明 CDC 正确性、PDK 时序、功耗、面积、任意并发下无死锁或全部模块功能完备。

## 7.2 定向 SAT 性质

| 模块 | 性质 | SAT 结果 |
|---|---|---|
| cluster4 | 原双事务 136 守恒 | SUCCESS |
| cluster4 | 各路满且未获 grant 不写入，4 组 | SUCCESS |
| cluster4 | 各路满、获 grant、同拍读写，4 组 | SUCCESS |
| cluster4 | 复位可达全满且持续 stall | SUCCESS |
| cluster4 | 全满且持续请求下一拍仍全满、stall | SUCCESS |
| cluster4 | 任意四个 RR 指针下对应 `push_ok` | SUCCESS |
| cluster4 | 全局 stall 时不接受新事务 | **FAIL，有反例** |
| pe_q32 | 原 7 拍异常后 sticky | SUCCESS |
| pe_q32 | 任意已置位状态下继续保持 | SUCCESS |
| pe_q32 | reset 清除 sticky | SUCCESS |
| E8M0 | 原 `w_out=-24` | SUCCESS |
| E8M0 | 正 `63.75` 对应 carry 两分支 | SUCCESS |
| E8M0 | 负 `63.75` 对应 carry 两分支 | SUCCESS |
| E8M0 | unsigned `v=127.75` 两分支 | SUCCESS |
| E8M0 | `-126` 下界半量舍入 | SUCCESS |
| E8M0 | 新反例实际 `w_out=-3096` | SUCCESS |
| E8M0 | 新反例正确公式 `w_out=744` | **FAIL，有反例** |
| H128 | 常量 512 输入，136 拍对应输出 65536 | SUCCESS |

这里 `SUCCESS` 表示给定性质被证明。其中证明错误实现实际输出以及证明永久 stall 的两项，恰好是缺陷成立的证据。

## 7.3 四个黄金模拟器与实际 RTL 逐周期比对

使用实际 Verilog 展开 SAT 轨迹，按时钟对齐后以对应输出信号的位宽比较 Python 模型输出。

| 模型 | 测试轨迹 | 拍数 | 位差异 |
|---|---|---:|---:|
| `H128ButterflyModel` | 默认 23b、常量输入与连续帧 | 264 | 0 |
| `H128ButterflyModel` | 16b、−32768、气泡及排空 | 274 | 0 |
| `E8M0BlockAccumModel` | 40-bit 边界、指数、清零与随机输入 | 50 | 0 |
| `E8M0OptUnitModel` | 原 Q1.14 向量及随机输入 | 37 | 0 |
| `ConformalMixerModel` | 负状态过零与随机输入 | 40 | 0 |
| **合计** | | **665** | **0** |

40-bit 累加器输入采用明确的 Verilog 40 位常量，避免 Yosys 默认十进制常量宽度影响结果。

H128 窄输出的大规模任意输入展开触及 WASM 资源限制。成功完成的 274 拍使用常量极值、气泡和排空组合。没有获得 H128 任意输入无界等价证明。

## 7.4 E8M0 随机舍入分布

本轮对五组指定输入各枚举 65,536 个 seed，共 **327,680 次 seed 级验证**。

| 输入语义 | 解码后期望值 | 复核 |
|---|---|---|
| 正 mantissa 边界 | 63.75 | PASS |
| 负 mantissa 边界 | −63.75 | PASS |
| 次正规正边界 | \(63.75\times2^{-126}\) | PASS |
| unsigned v 边界 | 127.75 | PASS |
| m、v 最小半量 | \(0.5\times2^{-126}\) | PASS |

这些结果确认了本次 SR carry 和下界修复的主要目标。其后的权重步长仍存在 R-P1-01。

---

# 八、推理、KV、TP／EP、DeltaNet 与底层核

## 8.1 KV 物理尾部

原反例实际复跑：

```python
import torch
from allint4.inference.kv_cache import AllINT4KVLayer

x = torch.zeros(
    1, 1, 32769, 128,
    dtype=torch.bfloat16
)

l = AllINT4KVLayer()
l.update(x, x.clone())
l.clear_recent_raw()
del x

print(l.k_tail.untyped_storage().nbytes())
print(l.v_tail.untyped_storage().nbytes())
print(l.memory_bytes(), l.physical_storage_bytes())
```

实测：

```text
256
256
5227008 5227008
```

尾部不再保留 32769-token 父 storage。

## 8.2 Domestic-Accel 切块计划

在 2 batches、3 KV heads、D=128 下验证：

| 总 token | 用于 QK 的历史完整块数 | raw K 起点 | raw K 长度 |
|---:|---:|---:|---:|
| 1 | 0 | 0 | 1 |
| 31 | 0 | 0 | 31 |
| 32 | 0 | 0 | 32 |
| 33 | 1 | 32 | 1 |
| 63 | 1 | 32 | 31 |
| 64 | 1 | 32 | 32 |
| 65 | 2 | 64 | 1 |
| 96 | 2 | 64 | 32 |
| 97 | 3 | 96 | 1 |

全部计划输出与实际输入 K 切片逐位相同。

可以据此确认修复后的物理块定位逻辑正确。R-P1-07 和 R-P1-08 分别涉及后续重复读取及真实计算公式。

## 8.3 其他推理功能实测

| 功能 | 实测范围 | 结果 |
|---|---|---|
| DeltaNet | recurrent 与 chunk 前缀 | 0 差异 |
| Kimi DeltaNet | recurrent 与 chunk 前缀 | 0 差异 |
| 两种 recurrent | 逐 token 与整段输出及最终 state | 相同 |
| Sandbox | 浮点 GEMM | 正确禁止 |
| Sandbox | 浮点 SDPA | 正确禁止 |
| Sandbox | 整数 GEMM | 正确放行 |
| `PackedTriPhaseLinear` TP | 2／4 路，K=128/384/512，行列切分 | 0 差异 |
| EP | 5 experts，EP=2/4/8 | 聚合 0 差异 |
| CPU cached decode | 18 组 × 65 token 普通随机向量 | 0 差异 |

TP／EP 在 CPU 上使用逻辑分片和本地归约代替实际集群通信。由此可以验证分片算式与组合结果，不能证明 NCCL 拓扑、通信时序和真实多卡同步。

## 8.4 底层 C++ 和 CUDA

对可用 C++ 源使用：

```bash
clang++ -std=c++17 -ffp-contract=off -fsyntax-only <source>
```

| 文件 | 本机结果 |
|---|---|
| `allint4/hpc/allint4_hpc_ext.cpp` | PASS |
| `allint4/systems/bitplane_ann_core.cpp` | PASS |
| `hardware/kernels/cpu_simd_g128_gemm.cpp` | PASS |
| `hardware/kernels/spartan_hyrax_bn254.cpp` | PASS |
| `hardware/kernels/dom_accel_triton_ops.py:20` | 缺少 `xpu/runtime.h` |
| `hardware/kernels/dom_accel_triton_ops.py:12` | 缺少 `xpu/runtime.h` |

另外，11 份 CUDA 源进入源代码检查范围，包括系统 Q32 kernel，以及 `hardware/kernels/` 中的 DP4A、G128、BMM、DeltaNet、MoE、Flash、FWHT 与激活量化核。

本机未执行 NVCC 编译，没有将 Clang 对普通 C++ 的通过扩大到 CUDA 或 DomAccel 成功编译。

## 8.5 E5M3 软件与硬件约定

发现并核查两个明确不同的约定：

- `allint4/inference/backend_ops.py:36–58` 使用 `0x00 = 2^-15` 的严格正数语义。
- `allint4/systems/q32_runtime.py:34–37,62–77` 使用 `0x00` 表示精确零，最小非零 code 为 1。

推理代码已经明确说明这个软硬件转换边界。因此这里没有单凭两者不同而判定 P1。

后续真实 host-to-RTL 集成仍需验证零块映射、最小非零块钳位或独立 zero-valid 位的传递。

---

# 九、UCMC 预算、MCKP、Roofline 与 Codec

## 9.1 上一轮三个预算反例

| 原场景 | 本轮实际结果 | 判定 |
|---|---|---|
| Hybrid GDN，512 个并发请求 | Mamba 状态 24 GiB，返回 OOM_RISK | 已修复 |
| 252551 tokens、8 requests 的最坏长度分布 | 超出 7,655,374.08 B | 已修复 |
| 对应显式长度分布 `[252544,1,1,1,1,1,1,1]` | 超出 7,654,926.08 B | 已修复 |
| 大 vocabulary、未绑定 embedding 与 head | 各预算 2 GiB，返回 OOM_RISK | 已修复 |

最坏页数上界计算与指定反例的关系正确。新增问题来自参数量建模、默认接口语义和静态比例约束。

## 9.2 MCKP、Roofline 与 Codec 边界

- 500 个独立小型 MCKP 随机实例与穷举最优目标一致。
- 已运行 Bootstrap 内建配置、缓存、阈值与预算测试。
- Roofline 解析器和 analytical profile 路径可以在本机验证。
- H20/Domestic-Accel 的真实带宽校准、small-M crossover 及设备自适应吞吐没有重测。
- `reproduce.sh v2-exact-test` 完成 65,536 个 BF16 码字验证，0 错误。
- 多模态原型 codec 的三类输入验证通过。

---

# 十、Benchmark 与复现入口审稿

## 10.1 覆盖清单

| 目录 | Python 文件数 |
|---|---:|
| `benchmarks/bpnet/` | 13 |
| `benchmarks/surprise_and_kkt/` | 13 |
| `benchmarks/hpc/` | 8 |
| `benchmarks/train/` | 8 |
| `benchmarks/` 根目录 | 3 |
| **合计** | **45** |

全部进入清点、AST／编译检查、运行依赖及写盘行为筛查。重点对修复脚本、CPU 可重放算式、公开结果对应归档进行深入检查。

全部 108 个 Python 文件在内存中执行语法编译检查通过。`reproduce.sh` 与 `demo/launch_demo.sh` 的 `bash -n` 检查通过。

实际 GPU 训练、推理服务、分布式通信以及需要外部模型、数据集和输出目录的脚本，没有在本机完整逐项运行。

## 10.2 实跑及 CPU 重放结果

| 脚本／功能 | 结果 |
|---|---|
| `benchmarks/smoke_test.py` | CPU 3/3，通过 |
| Smoke SQNR | 41.95 dB |
| Smoke Split-K | 100 seeds 通过 |
| Smoke S15 | 相对误差 \(3.76\times10^{-16}\) |
| `reproduce.sh v2-exact-test` | 65,536/65,536 |
| `reproduce.sh archive-query` | 196 JSON、13 域 |
| `reproduce.sh cpu-sim` | 执行通过 |
| `benchmarks/train/t5_grpo_zero_drift.py` | B=4 和 B=1 重新计算的指定整数算式一致 |
| `benchmarks/train/t6_train_kernel_bench.py` | 75 组 forward/dx/dw 对照通过 |
| `benchmarks/hpc/exp_hpc_dom_accel_true_fp64_unlock.py` | CPU 拦截实际 GEMM 次数 118 |
| `benchmarks/hpc/hpc6_7_8_quad_fsm_bitplane.py` | S29 与高精度对照、Split-K 重放通过 |
| `benchmarks/bpnet/exp_u8_highprec_audit.py` | 真实 CPU Decimal Q240 业务函数通过 |

## 10.3 T5 与 T6

### T5

`benchmarks/train/t5_grpo_zero_drift.py:6–13,39–40`

当前脚本已经说明使用 FP64 GEMM 进行整数范围内的精确模拟。

复核 B=4 与 B=1 的重算一致性通过。

其结果应解释为指定重算路径的 batch invariance。该测试无法单独证明已缓存的自回归生成 logits 与训练 learner logits 在所有硬件上相等。

### T6

`benchmarks/train/t6_train_kernel_bench.py:15–54,167–190`

直接从实际脚本 AST 提取嵌套业务函数，在 CPU 执行。

- 5 组形状。
- 5 个不同 rho。
- forward、dx、dw 三类计算。

共 75 个算式对照全部通过。原 16×16 单位阵反例得到修复后的 `0.0625`。

## 10.4 Domestic-Accel S14 的 118 次计数与数值声明

`benchmarks/hpc/exp_hpc_dom_accel_true_fp64_unlock.py:3–11,17–32,34–37,48–68`

当前切片执行次数确实为：

\[
\sum_{k=0}^{14}
\#\{(i,j):i+j=k,\;0\leq i,j\leq13\}
=118
\]

实测计数与说明相符。

但是，这个历史脚本的标题和函数说明仍使用 `TRUE IEEE-754 FP64` 等容易被扩大解释的表述。

下面两个普通 CPU 重放反例可以明确其适用边界：

```python
import numpy as np
import torch
from unittest.mock import patch
from benchmarks.hpc.exp_hpc_dom_accel_true_fp64_unlock import (
    dom_accel_int4_dgemm_true_fp64 as f
)

with patch.object(torch.cuda, "synchronize", lambda: None):
    for a, b in [
        ([[1., 2.**-57]], [[0., 1.]]),
        ([[2.**-537]], [[2.**-537]]),
    ]:
        a, b = np.array(a), np.array(b)
        print(f(a, b, device="cpu")[0][0, 0].hex())
        print((a @ b.T)[0, 0].hex())
```

实测：

```text
0x0.0p+0
0x1.0000000000000p-57

0x0.0p+0
0x0.0000000000001p-1022
```

第二个预期值为 binary64 最小正次正规数。

第一个反例来自共享行尺度下的小量丢失。第二个反例涉及第 68 行先构造最终二进制倍率引发的提前下溢。

该历史脚本可以支持限定输入分布上的经验相对误差陈述，无法支持普遍正确舍入保证。生产版 FP64 `certified_exact` 属于另一条已经独立验证的路径。

## 10.5 U8 高精度物理基准

本轮直接运行 `exp_u8_highprec_audit.py` 的两个实际 CPU 业务函数，跳过输出文件创建。

| 项目 | Yukawa | Gravity |
|---|---:|---:|
| 审计边数 | 524,288 | 262,016 |
| 修正后平均切片数 | 25.31 | 28.4848 |
| FP64 输入相对 L2 下界 | 2.668e−17 | 1.106e−14 |
| 修正后纯截断相对 L2 | 1.346e−38 | 7.375e−39 |
| 原 source-only 超界数 | 85 | 22 |
| 修正后 source-only 超界数 | **0** | **0** |
| 修正后最大比值 | 0.9628 | 0.9141 |

这里区分输入误差与切片截断误差非常重要。两者相差多个数量级。

---

# 十一、196 个原始 JSON、清单、Markdown、PDF 与隐私

## 11.1 归档完整性

归档实际分布：

| 域 | JSON |
|---|---:|
| 01 KV Cache and MCKP | 45 |
| 02 Networking and RDMA | 30 |
| 03 HPC Super-FP64/FP128 | 23 |
| 04 Architecture RTL and Simplex | 36 |
| 05 Unified Training and 196K | 13 |
| 06 Production Serving and Domestic-Accel | 3 |
| 07 Vector DB ANN | 10 |
| 08 OS Storage VMM | 7 |
| 09 Cryptography / ZKML / FHE | 3 |
| 10 Programming Languages / Types | 3 |
| 11 3D Graphics / 3DGS | 12 |
| 12 Virtual Reality / XR | 5 |
| 13 Intelligence Density and Zero Train | 6 |
| **合计** | **196** |

总字节数为 **5,117,003 B**。

### Python 严格 JSON 与摘要验证

核心复现逻辑：

```python
import hashlib
import json
from pathlib import Path

root = Path("data/archive")

def reject(x):
    raise ValueError(x)

def no_duplicates(pairs):
    d = dict(pairs)
    assert len(d) == len(pairs)
    return d

def load(p):
    return json.loads(
        p.read_text(encoding="utf-8"),
        parse_constant=reject,
        object_pairs_hook=no_duplicates,
    )

m = load(root / "MANIFEST.json")

actual = {
    str(p.relative_to(root)): p
    for p in root.glob("*/*.json")
}

assert len(actual) == len(m["files"]) == 196
assert set(actual) == {a["path"] for a in m["files"]}

for row in m["files"]:
    p = actual[row["path"]]
    obj = load(p)
    buf = p.read_bytes()

    assert row["domain"] == p.parent.name
    assert row["size_bytes"] == len(buf)
    assert row["sha256_16"] == hashlib.sha256(buf).hexdigest()[:16]

    keys = row.get("top_keys", [])
    assert keys == (list(obj)[:len(keys)] if isinstance(obj, dict) else [])

assert sum(p.stat().st_size for p in actual.values()) == m["total_bytes"]
```

实测：

```text
196/196 files
13/13 domains
5117003 bytes
duplicate keys = 0
size mismatches = 0
sha256_16 mismatches = 0
top_keys mismatches = 0
```

应注意，`MANIFEST.json` 当前保存的是 SHA-256 的前 16 个十六进制字符，即 64-bit 摘要前缀。这里已经逐文件计算 SHA-256 并核对实际保存部分，不能将该结果描述为已经与一份独立保存的完整 256-bit 摘要或数字签名核对。

### JavaScriptCore 独立解析

```bash
"$JSC" -e '
let n = 0
for (let f of arguments) {
    JSON.parse(read(f))
    n++
}
print(n)
' -- $(git ls-files '*.json')
```

实测：

```text
205
```

全仓 205 个 JSON 均能被 Python 严格解析器与 JavaScriptCore 接受。上一轮裸非有限数值问题已经处理。

## 11.2 Markdown 链接核查

72 份 Markdown 全部进入本地路径和链接扫描。

| 项目 | 结果 |
|---|---:|
| Markdown | 72 |
| 提取到的本地路径引用 | 1787 |
| 本地路径缺失 | **0** |
| 带 fragment 的引用 | 6 |
| 外部链接引用 | 101 |
| 不同外部地址 | 11 |

六个 fragment 对应标题进行了核查。

上述计数按照本轮 Markdown 及 HTML 属性提取规则计算。没有联网检查 11 个外部地址当前的 HTTP 状态。

## 11.3 文档与归档数值关联

对 196 个归档 JSON 展开数值叶，对 72 份 Markdown 提取小数形式，执行绝对值、百分比缩放和不同小数精度下的初筛。

| 项目 | 数量 |
|---|---:|
| 归档数值叶 | 123,102 |
| 文档中提取的非整数小数出现次数 | 3005 |
| 不同小数形式 | 638 |
| 未通过此规则直接匹配的不同形式 | 33 |

其中包含论文编号、独立计算的置信区间、实现变化后的 46.125 MiB 等，不能因一次字符串或数值匹配失败就判定数据虚假。

反过来，数值恰好出现在另一个归档中，也不能证明引用的样本、分母和实验条件正确。

本轮重点独立复算或定位了：

- Theorem S9 四组回归。
- 196K 训练曲线。
- Qwen 和 Llama 文本摘要。
- UCMC-CleanEngine 缓存字节。
- H20/Domestic-Accel staged 与 E2E 数据。
- 349 任务归档有效样本与 wall time。
- Sili Mini／Pro 物理参数数量。

对 `docs/RESULTS.md:87–99` 中部分 UCMC-Ω 结果，仍未能在现有归档内建立独立、唯一的原始数值定位关系。本轮将其保留为数据可追溯性缺口，没有据此推断相应实验造假。

**因此，本轮可以确认全量扫描完成以及关键数值复算结果，不能签字确认 72 份文档的每一个数字都已完成逐项、逐实验语义证明。**

## 11.4 HPC 公开吞吐核对

`docs/RESULTS.md:107–115` 与以下归档对应：

```text
data/archive/03_hpc_super_fp64_fp128/
    ppopp27_dom_accel_full_benchmarks.json
    ppopp27_h20_full_benchmarks.json
```

| 量 | 归档数值 |
|---|---:|
| Domestic-Accel N=8192，S=9 staged | 1.753 TFLOPS |
| Domestic-Accel 对应 E2E | 0.025 TFLOPS |
| H20 N=8192，S=9 staged | 0.848 TFLOPS |
| H20 对应 E2E | 0.017 TFLOPS |
| H20 native | 0.594 TFLOPS |

主 staged 指标可在相应 full benchmarks 第 630 行附近定位，H20 native 位于第 617 行附近。

当前结果文档已区分 N=512、S=12 的全矩阵测试与 N=8192、S=9 的抽样测试，也披露了 Domestic-Accel 对应 block mismatch。该区分应继续保留。

## 11.5 196K 训练归档

| 统计项 | 独立复算 |
|---|---:|
| 目标长度 | 196608 |
| 记录步数 | 25 |
| 有效总序列长度最小值 | 189200 |
| 有效总序列长度最大值 | 196200 |
| 平均 lm_loss | 0.433924 |
| step 22 | 0.4086 |
| step 24 | 0.4155 |
| 步时总和 | 15606.8 s |

当前正文已区分目标上下文长度、实际 pack 长度和不同 loss 位置。

349 任务归档另复核得到有效评分数 309/349、均值 5.1036、clean wall 等价时间 13199.4 秒，约 3.67 小时。经窗口调整后的时间为 15235.3 秒。两者应保持各自统计口径。

## 11.6 PDF 与隐私扫描

| 对象 | 结果 |
|---|---|
| `docs/paper/AllINT4_Grand_Unified_Monograph.pdf` | 42 页 |
| `demo/paper/AllINT4_Grand_Unified_Monograph.pdf` | 39 页 |
| 旧 30 页描述 | 主要入口已更新 |
| 当前可确认的私人主机绝对路径 | 未检出 |
| 当前可确认的私密令牌 | 未检出 |
| PDF 邮箱 | 存在公开学校联系信息 |
| `/workspace/YoWASP/` | 工具环境路径，未判为个人隐私泄漏 |

隐私扫描覆盖所有跟踪文件的可读文本、二进制可读字符串和两份 PDF 提取文本。

46 个 MP3 均进入文件与资源引用清点，但没有逐段听审全部语音内容。无法据此作出绝对零隐私泄漏保证。

---

# 十二、演示网页与模拟器

## 12.1 JavaScript 与静态资源

| 检查项 | 结果 |
|---|---|
| `demo/index.html` 整段 JS 在 JSC 解析 | PASS |
| HTML 静态 `href/src` 等引用 | 16 |
| 缺失本地静态资源 | 0 |
| HTML 元素 ID | 89 |
| 重复 ID | 0 |
| 静态 `getElementById` 找不到的 ID | 0 |
| 直接引用的 7 份 JSON 与论文 PDF | 均存在 |
| Showcase 显式 audio key | 12/12 对应存在 |
| MP3 文件清点 | 46 |

本轮未操作完整浏览器 UI、麦克风、多模态服务和远端推理服务器。

## 12.2 INT4 乘法与计量

位置：

- `demo/index.html:3034–3045`
- 同文件 `:3141,3152`
- `demo/spacetime_intel_sim.py:165–183`

实测：

| 输入 | S | HTML 结果 | Python 结果 | HTML 实际 digit 乘法 | Python／UI 计数 |
|---|---:|---:|---:|---:|---:|
| 1.0625 × 1.0625 | 2 | 1.125 | 1.125 | 3 | 3 |
| 1 × 1 | 2 | 1 | 1 | 1 | 3 |
| 0 × 2 | 6 | 0 | 0 | 0 | 21 |
| 17 × 17 | 2 | 288 | 288 | — | 3 |

JS 在第 3040、3043 行明确跳过零 digit。

UI 在第 3152 行仍显示固定：

```javascript
S * (S + 1) / 2
```

Python 在其循环中会调用所有相应的 `signed_int4_mac`，包括乘零。

网页可将固定计数明确标为“稠密三角调度乘法槽位”或理论上限。当前“单次乘若干次”的实际执行含义仍不够准确。

此外，第 3141 行的 `8-bit 精确` 容易被解释为 8-bit 输入无条件精确乘法。

反例：

\[
17\times17=289
\]

S=2 的三角截断返回 288。

这一项属于演示口径问题，本报告没有将它单独扩大为 P1。

## 12.3 生成文本与 Sili 权重

| 数据 | 复核 |
|---|---|
| Qwen Exact-i64 文本一致 | 7/8 |
| Llama Exact-i64 文本一致 | 8/8 |
| Qwen BF16 文本一致 | 6/8 |
| Llama BF16 文本一致 | 4/8 |
| 生成文本 SHA 前缀重算 | 一致 |
| Qwen id=4 | 两段文本不同，答案均为 `#### 20`，网页已披露 |

Sili 物理权重：

| 模型 | 参数 | INT4 payload |
|---|---:|---:|
| Mini | 7680 | 3840 B |
| Pro | 256544 | 128272 B |

`demo/index.html:3212–3221` 已加载 Pro 数据，推理选择逻辑也存在。

## 12.4 模拟器能耗

`reproduce.sh cpu-sim` 实跑通过。

| 模拟模式 | 能量 |
|---|---:|
| INT4 HBM | 264.024 nJ |
| INT4 3D | 8.358 nJ |

这些数据属于模拟器的能耗模型输出，不属于硅片或开发板的功率测量。

---

# 十三、其他需要修正的非阻断问题

下列事项具有实际复现依据，但本轮没有依靠降低严重度门槛来增加 P1 数量。

## N-01　DD106 接受 `certified_exact=True` 并原样返回认证标志

位置：

- `allint4/hpc/allint4_hpc.py:1383–1393`
- 同文件 `:1501,1536–1538,1618,1636`

```python
import numpy as np
from allint4.hpc.allint4_hpc import AllInt4Engine

e = AllInt4Engine(device="cpu")

for p in ("fp128", "dd106", "fp64"):
    z, t = e.matmul(
        np.array([[1., 2.**-80]]),
        np.array([[0., 1.]]),
        precision=p,
        certified_exact=True,
        return_stats=True
    )
    print(z, t["certified_exact"], t["ambiguous_fallback_count"])
```

实测：

```text
fp128   hi=0 lo=0   True 0
dd106   hi=0 lo=0   True 0
fp64    2^-80       True 1
```

代码文档确实将认证限定在 FP64。这次没有发现其承诺的 FP64 认证失败。

问题是 DD106 接受该不适用组合，统计对象又将请求标志原样作为 `certified_exact=True` 返回，调用方容易将其误认为已经完成认证。

建议拒绝该组合，或把 `certification_requested` 与 `certification_applied` 分开报告。

## N-02　DoubleDouble 的 hi／lo 形状验证不对称

位置：

`allint4/hpc/allint4_hpc.py:1394–1417`

```python
import numpy as np
from allint4.hpc.allint4_hpc import AllInt4Engine, DoubleDouble

e = AllInt4Engine(device="cpu")
a = DoubleDouble(
    np.ones((2, 2)),
    np.full((1, 1), 2.**-54)
)

print(e.matmul(a, np.eye(2), precision="dd106", n_slices=30))
```

实际 1×1 的低位部分广播至四个元素。默认 `transpose_b=True` 的 B 也会接受这种情况，`transpose_b=False` 的 B 会拒绝。

需要统一非法形状的处理规则。原 HPC／ANN dot 的长度不匹配问题已经修复，本例没有证明新版原生接口发生越界读取。

## N-03　部分 Markdown 仍保留旧测试总数

| 文件 | 行号 | 当前描述 | 正确值 |
|---|---:|---|---|
| `benchmarks/README.md` | 7 | 100 标准库、10 HPC | 104、11 |
| `docs/articles/12_hpc_super_fp64_and_fp128.md` | 51 | 10 个 HPC 单测 | 11 |
| `docs/domains/02_hpc_super_fp64.md` | 31 | 10 HPC unit tests | 11 |

`docs/RESULTS.md:153–154` 与 `reproduce.sh:32` 中相应的新版口径已经更新。

建议在公开说明中区分：

- 104 个标准库主测试。
- 7 个 3DGS 测试。
- 11 个 NumPy HPC 测试。
- 其余 37 个本轮执行的核心、训练、系统及 ANN 测试。

## N-04　Historical HPC Slice 编码缺少显式最高位 carry 检查

`benchmarks/hpc/hpc6_7_8_quad_fsm_bitplane.py:22–47`

调用：

```python
decimal_to_int4_slices(
    [Decimal("0.5")],
    0,
    2,
    device="cpu"
)
```

可得到 `[-8, 0]`，按该尺度重建为 −0.5。

现有脚本主业务路径会给指数额外留出 headroom，因此本轮没有证据表明它改变了已归档主跑分。

该辅助接口应当验证最高剩余 carry，或者在函数契约中明确要求调用者必须提供足够指数余量。

## N-05　演示页实际乘法次数与理论次数仍存在语义差异

见第十二节。连同 Domestic-Accel 历史 benchmark 的精度标题，建议在发布文档中对“位宽容量”“实际执行次数”“经验数值精度”“正确舍入”使用彼此明确的术语。

---

# 十四、仍需专用环境完成的复核

以下项目没有获得本机真实硬件证明。本报告不会借用历史归档来代替目标提交的重新实机执行。

| 专用环境 | 待复核内容 |
|---|---|
| NVIDIA H20 | CUDA DP4A、Flash prefill/decode、G128、FWHT、MoE、DeltaNet 的实际编译与运行 |
| 某国产 AI 芯片 Domestic-Accel | Triton 和 accel_sdk 编译、32-token 封块、尾块 PV、舍入与补偿公式 |
| H20/Domestic-Accel 多卡集群 | TP/EP、NCCL、Split-K、分布式 exact-i64、跨 rank 归约 |
| CUDA VMM | Epoch-RCU 与 DMA stream、event、物理 unmap 的真实竞争 |
| 真实文件系统与存储 | 断电、目录 fsync、rename 持久性、HF 大模型分片写入与恢复 |
| 工艺库与物理设计流程 | ASAP7／Sky130 映射、STA、面积、时钟频率、能耗与 PVT |
| 64 卡训练集群 | 196K 长序列训练、实际峰值显存、训练稳定性及吞吐 |
| 真实大模型与数据集 | 归档 NIAH、GSM8K、349 任务、专家路由与量化精度的完整重放 |
| 浏览器与音频设备 | 全量页面交互、音频内容和多模态服务端到端检查 |

上述未完成项限制了审计的正面证明范围。当前拒绝裁决已经有无需依赖这些设备的独立证据。

---

# 十五、重新送审前的最低闭环条件

| 优先级 | 必须满足的可验证条件 |
|---|---|
| P0 | 从复位可达到的全满状态下，保持请求不产生重复接收，握手守恒且最终能够解除背压 |
| P1-01 | E8M0 次正规反例输出 744，使用独立整数公式覆盖全部 shift、mantissa 和 clip 边界 |
| P1-02 | 新 generation 缺失 sidecar 时不能混入旧代内容 |
| P1-03 | 非标准 Q/K/V/O 维度、默认单请求语义和静态显存比例三项预算反例闭环 |
| P1-04 | 物理 UCMC manifest 与 tensor dtype、位宽、实际 skip policy 一致 |
| P1-05 | 有限极值不会生成包含 Inf/NaN 的有效转换包 |
| P1-06 | 历史封块 masked-token 污染与跨 query mask 分支泄漏均消除 |
| P1-07 | 同缓存重复调用保持等价，或在不可重放时明确拒绝调用 |
| P1-08 | Domestic-Accel 尾块与 CUDA dense/cache 量化协议实现统一并取得对应硬件回归证据 |
| P1-09 | 声明支持的 Transformers 版本上真实小模型转换、运行、物理缓存、验证链路通过 |
| P1-10 | 首次驱逐和后续更新阶段的物理存储统计都与 storage 去重结果一致 |
| P1-11 | 所有公开入口对 S9 的 16 模型与 14 H20 子集结果标注一致 |

---

# 十六、终局签署意见

本轮确认作者已经解决了大部分指定旧反例，并实质性提升了测试覆盖、归档可解析性、RTL 黄金模型对齐程度和多处系统接口的可靠性。

但当前提交仍有三类足以独立否决发布的直接证据：

1. **硬件层**，FIFO 在全局背压保持请求时，可由复位进入永久 stall，且存在重复接受和重复累加。
2. **数值层**，优化器 RTL 与黄金模拟器共同将正确的 256 步长错误放大为 4096，SAT 已确认这一行为。
3. **系统与推理层**，自定义 mask 仍存在跨 token 污染，显存预算可将超过物理容量的配置判为 SAFE，真实 Transformers 环境下物理缓存验证链路直接失败。

所有检查结束后，再次确认：

```text
HEAD          795b4978bc4cdd98da5ce5a3c3e38d56e0061c1e
origin/main   795b4978bc4cdd98da5ce5a3c3e38d56e0061c1e
git status    clean
Git blobs     476/476 matched
```

依据用户设定的零 P0、零必须修复 P1 的终局裁决标准，提交 `795b4978bc4cdd98da5ce5a3c3e38d56e0061c1e` 尚未达到签发条件。

# **最终裁决：REJECT**