# 终局审稿裁决：REJECT

**审稿对象**　`<REPO_ROOT>`  
**不可变提交**　`649dfacd0d3a07a4962a22e726e76cc763c290ad`  
**审稿方式**　单人单路、独立探索、全程只读、无子代理、无仓库修改。

本次审稿确认 **1 项 P0、15 项必须修复的 P1**。其中包括真实 RTL 的事务丢失、软件黄金模型与 RTL 的确定性分歧、并发回收竞态、错误的零 OOM 安全判定、注意力物理缓存及解码语义错误，以及实验数据与论文结论的不一致。

部分问题已经由 Yosys SAT 给出反例，部分已经在本机 CPU 上实际复现。即使完全排除所有尚未获得 GPU 真机验证的判断，剩余证据仍然足以否决本次提交。

---

## 一、审稿范围与证据等级

### 1. 仓库完整性

| 检查项 | 实际结果 |
|---|---:|
| HEAD 与指定提交一致 | 通过 |
| Git 跟踪文件 | 476 |
| 工作树文件逐个重算 Git blob 并与提交比对 | **476/476 一致** |
| 审稿结束时 `git status --porcelain` | 空 |
| Python 源文件 | 108 |
| Benchmark Python 脚本 | 45 |
| Verilog 源文件 | 19 |
| CUDA 源文件，含系统 Q32 核 | 11 |
| C++ 源文件 | 6 |
| Markdown 文档 | 72 |
| 原始归档 JSON | 196 |
| Demo JSON | 8 |
| PDF | 2 |
| MP3 | 46 |

所有 Python 进程均设置了 `PYTHONDONTWRITEBYTECODE=1`。没有修改仓库文件，没有提交、切换分支或生成审稿补丁。

### 2. 已实际执行的验证

| 验证内容 | 结果 | 证据边界 |
|---|---:|---|
| Python 语法及 Python 3.9 兼容语法解析 | 108/108 | 语法检查 |
| 标准库八组 unittest | **100/100 PASS** | 系统 Python 3.9.6，临时文件操作使用内存替代 |
| BitPlane-3DGS | **7/7 PASS** | CPU |
| NumPy HPC | **10/10 PASS** | 禁用自动编译的 C++ 扩展 |
| `test_core`、`test_v22_training_and_ucmc` | **10/10 PASS** | Torch CPU，临时模块在内存初始化 |
| BitPlane-ANN | **12/12 PASS** | 使用本机已有动态库，另做源码 Clang 检查 |
| BitPlane-Store / Q32 五项回归 | **5/5 PASS** | 其中 CoW 文件系统为内存模拟 |
| `benchmarks/smoke_test.py` | **3/3 PASS** | CPU |
| BF16 exact codec | **65,536/65,536** | 全码点往返，0 mismatch |
| 多模态 codec | 文本、图像、音频均通过 | 另验 int16 PCM 全值域 |
| Fraction 算术验证器 | 0 mismatch | Python 数学模型 |
| 全部 RTL 通用综合 | **通过** | Yosys 0.72，`synth -noabc` |
| Clang C++ 语法检查 | 4 个通过 | 其余 2 个缺少 DomAccel SDK |
| Demo JavaScript | 语法通过 | JavaScriptCore |
| `reproduce.sh`、`demo/launch_demo.sh` | 语法通过 | Bash |
| `./reproduce.sh archive-query` | 通过 | 归档检索 |
| `./reproduce.sh v2-exact-test` | 通过 | Torch、safetensors |

为了严格遵守只读约束，我对需要创建临时目录的测试采用了进程内替代。YoWASP 的启动包装也在内存中禁用了临时目录和缓存写入。**Yosys WASM、RTL 源码以及被审稿的算法文件均未修改。**

### 3. 独立追加的数值验证

这些验证与仓库现有测试分开进行。

| 独立验证 | 结果 |
|---|---:|
| `certified_exact=True` 与逐元素独立 `Fraction` 点积对照 | **1,496 个输出，0 位差** |
| 上述认证输出中的精确回退 | 1,287 个 |
| 上述认证输出中无需精确回退 | 209 个 |
| BF16/FP32 极端指数多切片矩阵乘法 | 324 个输出，0 位差 |
| 五 limb Q32 跨秩累加后转 FP32 的独立 RNE oracle | **6,823 个输入，0 位差** |
| MCKP 小规模组合穷举对照 | 500 组通过 |
| 有理数 `tau_star_interval` 与 100 位 Decimal 对照 | 193 个 K，0 越界 |
| DeltaNet、Kimi DeltaNet 分块前缀一致性 | 所测 18 个前缀均为 0 差异 |
| 32-token KV 块边界的普通 CPU prefill/decode | 所测普通输入一致 |

另外，HPC-6 的 `S=29` 计算在内存中只替换了设备与 CUDA 同步语句，使用 CPU 重算原始构造数据，得到：

- 病态点积相对真值误差 `3.793e-13`。
- 病态点积相对输入尺度误差 `3.595e-36`。
- 良态点积相对 Decimal-80 误差 `3.793e-36`。
- Split-K 1、8、16 的整数累加结果完全一致。

这组数值与归档一致。这里验证的是数值算法，未验证 H20 吞吐或延迟。

---

# 二、P0 阻断项

## P0-01　四路 INT4 集群的 skid buffer 在背压时覆盖未消费事务

**证据等级：Yosys SAT 实证，已复位重跑确认。**

**文件**

- `hardware/rtl_int4_datapath/cluster4_i4c_pipe4_arb4_sh7.v:40–48`
- `hardware/rtl_int4_datapath/cluster4_i4c_pipe4_arb4_sh7.v:73–94`
- `hardware/rtl_int4_datapath/README.md:11`

关键逻辑为：

```verilog
stall_out <= |(grp_done & skid_valid & ~grant_oh);

if (grp_done[k_wr]) begin
    skid_valid[k_wr] <= 1'b1;
    skid_d[k_wr]     <= pe_acc[k_wr][22:0];
    skid_mx[k_wr]    <= mx_bus[4 * k_wr +: 4];
    skid_mw[k_wr]    <= mw_bus[4 * k_wr +: 4];
    skid_sh[k_wr]    <= sh_bus[7 * k_wr +: 7];
end
```

`stall_out` 是寄存输出。发生冲突的同一个时钟沿，未获仲裁的旧条目已经被新条目覆盖。

### 最小反例

令 PE0、PE1 同时完成第一组，仲裁器先选择 PE0。下一拍 PE1 再提交一组。

两项 PE1 事务分别为：

\[
1\times 8\times 8=64
\]

\[
1\times 9\times 8=72
\]

正确累加结果应为 `136`。

以下是本机实际使用的复位版 SAT 核心脚本，可直接作为 Yosys `-p` 的内容复核。

```yosys
read_verilog hardware/rtl_int4_datapath/pe_tile_int4_comp_i8.v hardware/rtl_int4_datapath/cluster4_i4c_pipe4_arb4_sh7.v
prep -top cluster4_i4c_pipe4_arb4_sh7 -flatten
memory_map
async2sync
opt

sat -seq 11 -set-init-zero
    -set rst_n 1 -set-at 1 rst_n 0
    -set en 0 -set-at 2 en 2 -set-at 3 en 2
    -set pe_clr 2 -set out_clr 0
    -set a_signed 0 -set w_signed 0
    -set slice_shift 0 -set lane_mask 1
    -set a_packed 256'h10000000000000000
    -set w_packed 256'h10000000000000000
    -set grp_done 0
    -set-at 4 grp_done 3
    -set-at 5 grp_done 2
    -set mx_bus 136 -set-at 5 mx_bus 152
    -set mw_bus 136 -set sh_bus 0
    -prove q32_acc_bus[127:64] 136
    -prove-skip 10
    -show q32_acc_bus[127:64],stall_out,grp_done
```

复现时将 `sat` 及其参数连接为同一条 Yosys 命令。

**实际 SAT 输出**

```text
SAT proof finished - model found: FAIL!
```

| SAT 时间步 | `stall_out` | PE1 Q32 累加器 |
|---:|---:|---:|
| 4 | 0 | 0 |
| 5 | 0 | 0 |
| 6 | 1 | 0 |
| 10 | 0 | 72 |
| 11 | 0 | **72** |

旧事务的 `64` 已经丢失。

即使生产者在第 6 拍观察到 stall 并重试，第一个事务的内容也已经无法从 RTL 内恢复。仓库中没有找到足以排除此输入序列的已声明接口协议。

**判为 P0 的原因**：在当前公开的端口和背压约定下，硬件可以静默丢失已经提交的算术事务，从而产生错误的最终累加值。

**必须修复**：使未获 grant 的有效项保持稳定，只允许空槽或同拍出队的槽接受新事务。增加逐 tile 的事务守恒、稳定性和无丢失形式性质。

---

# 三、P1 阻断项——RTL 与软硬件一致性

## P1-01　UCMC 所称 bit-exact golden simulator 至少有四组确定性分歧

**证据等级：本机 Python 实跑，四组对应 RTL 行为均经 SAT 核验。**

`allint4/systems/ucmc_silicon_sim.py:2–16` 明确声明其为与硬化 Verilog 逐比特一致、逐周期准确的黄金模型。当前提交不满足这一约定。

### A. H128 位宽与尾排空行为不一致

**文件**

- `allint4/systems/ucmc_silicon_sim.py:125–148,176–201`
- `hardware/rtl_ucmc_npu/ucmc_h128_butterfly.v:149–166,206–241`
- `hardware/rtl_ucmc_npu/ucmc_core_top.v:162`
- `tests/test_ucmc_silicon.py:219–226`

Python 模型各级使用 `data_w=16`，RTL 默认内部和输出使用 `16+7=23` 位。集成顶层选择 16 位输出时，RTL 使用饱和与溢出检测。

```python
from allint4.systems.ucmc_silicon_sim import H128ButterflyModel

h = H128ButterflyModel(data_w=16)
print(h.transform_block([512] * 128)[:4])
```

本机实际输出：

```text
[0, 0, 0, 0]
```

精确 Hadamard 变换第一个输出应为：

\[
128\times512=65536
\]

Yosys 对默认 RTL 连续输入 `512`，复位后展开至 `-seq 136`，证明 `out_valid=1`、`out_idx=0`、`y_out=65536`，结果为 `SUCCESS`。

现有测试只使用 `[-128,127]` 的小幅输入，无法覆盖该溢出。

此外，Python 在 `in_valid=0` 时冻结全部流水级，而 RTL 允许已经形成的差值在空拍继续排空。两者逐周期语义也不一致。

### B. E8M0 跨块累加器加零会在 Python 中消除有效结果

**文件**

- `allint4/systems/ucmc_silicon_sim.py:315–348`
- `hardware/rtl_ucmc_npu/ucmc_int4_systolic_pe.v:156–198,207–235`

```python
from allint4.systems.ucmc_silicon_sim import E8M0BlockAccumModel

a = E8M0BlockAccumModel()
print(a.step(1, 1, 7, 0))
print(a.step(1, 0, 0, 40))
```

本机输出：

```text
(1, 7, 0)
(1, 0, 40)
```

RTL 对零输入执行旁路。SAT 已证明第二个结果仍是 `(7,0)`。

Python 同时使用算术右移，RTL 使用符号对称的向零截断。负数大幅右移时还会产生额外分歧。

### C. E8M0 优化器更新的二进制小数点相差 7 位

**文件**

- `allint4/systems/ucmc_silicon_sim.py:713–749`
- `hardware/rtl_ucmc_npu/ucmc_e8m0_opt_unit.v:191–219,221–261`

Python：

```python
net_sh = m_exp_new - v_exp_new - vq_lod - self.s1_lr_sh + 7
```

RTL：

```verilog
+ 10'sd14
```

最小复现：

```python
from allint4.systems.ucmc_silicon_sim import E8M0OptUnitModel

a = E8M0OptUnitModel()
a.step(1, 1000, 64, 0, 64, 0, 64, 0, 3, 5, 4, 0)
print(a.step(*([0] * 12)))
```

Python 实际结果：

```text
(1, 992, 64, 0, 128, -1)
```

完全相同的输入，RTL 经 SAT 证明：

```text
valid_out = 1
w_out     = 65512（16 位补码，即 -24）
```

两边的权重更新量分别是 `8` 和 `1024`，相差 **128 倍**。

软件还缺少 RTL 已实现的 underflow mantissa compensation、零分母保护、信赖域上限以及对称权重衰减。

### D. Conformal Mixer 的负状态衰减过零

**文件**

- `allint4/systems/ucmc_silicon_sim.py:553–561`
- `hardware/rtl_ucmc_npu/ucmc_conformal_mixer.v:199–210`

```python
from allint4.systems.ucmc_silicon_sim import ConformalMixerModel

c = ConformalMixerModel()
for i in range(4):
    print(c.step(
        int(i < 2), int(i == 0), 0,
        16384, 16384, -1, 0,
        decay_fine=1
    ), c.state_debug)
```

第二个有效结果：

| 实现 | `state_debug` | `y_core_out` |
|---|---:|---:|
| Python | 0 | 0 |
| RTL SAT | −1 | −1 |

RTL 对衰减越过零点做了钳位，软件仍保留旧实现。

### 对归档结论的影响

`data/archive/04_architecture_rtl_and_simplex/rtl_gate_verification.json:2–12,33–67` 记录了 `226,896` 个周期、`0` mismatch。

这份历史记录不能证明当前提交的上述黄金模型与 RTL 一致。历史测试通过的事实可以保留，但必须标明对应版本、输入域及模型实现。

**必须修复**：同步四个软件模型，并以同一批刺激对真实 RTL、软件黄金模型和数学 oracle 做三方差分测试。

---

## P1-02　E8M0 优化器的均匀随机数不等于末端舍入无偏

**证据等级：数学反例与 Yosys SAT 全种子证明。**

**文件**

- `hardware/rtl_ucmc_npu/ucmc_e8m0_opt_unit.v:3–11,176–200`
- `allint4/systems/ucmc_silicon_sim.py:700–717`
- `tests/test_ucmc_silicon.py:185–205`

这里的 65,536 状态均匀性测试是有价值的，但只能证明随机字节分布。

末端 mantissa 溢出处理引入了确定性偏差。

取：

```text
m_q_in   = 64
g_q_in   = 63
m_exp_in = g_exp_in = 0
beta1_sh = 2
```

真实 EMA 为：

\[
m'=64-\frac{64}{4}+\frac{63}{4}=63.75
\]

RTL 得到：

```text
m_abs  = 16320
m_rsh  = 7
m_base = 127
frac   = 128/256
```

理论随机舍入应有一半概率向上舍入。向上舍入产生 `128` 后，第 190 行将其钳为 `127`，第 192 行仍保持指数 `−1`。

最终所有随机种子均得到：

\[
127\times2^{-1}=63.5
\]

绝对偏差为 `−0.25`。

本机对该输入启用任意 `lfsr_seed`，Yosys SAT 已证明：

```yosys
-prove valid_out 1
-prove m_q_out 127
-prove m_exp_out 255
```

结果 `SUCCESS`。`255` 为有符号 8 位的 `−1`。

`64` 在 E8M0 表示域内完全可表示，当前逻辑遗漏了舍入进位后的规格化。

**必须修复**：向上舍入溢出 mantissa 时执行指数进位与 mantissa 重规格化，并覆盖 signed moment、unsigned moment 及指数下界。测试需要对解码后数值的期望进行验证。

---

## P1-03　独立 Q32 流水模块的 `ood_flag` 不满足文档声明的 sticky 语义

**证据等级：Yosys SAT 反例。**

**文件**

- `hardware/rtl_int4_datapath/README.md:10`
- `hardware/rtl_int4_datapath/pe_q32_g128_pipe4_23b_arb4_sh7.v:84–92`

文档明确使用了 sticky `ood_flag`。实际赋值为：

```verilog
ood_flag <= s3_ood | add_ovf;
```

它没有保留之前的异常。

最小刺激：

```text
复位后 en=1
tile_sel=0
mx0=mw0=8
sh0=56
acc_in=0

第一个输入 d0=2
后续输入 d0=0
```

首项为 `+2^63`，必须产生异常。

SAT 复现：

```yosys
sat -seq 7 -set rst_n 1 -set-at 1 rst_n 0
    -set en 1 -set tile_sel 0
    -set d0 0 -set-at 2 d0 2
    -set mx0 8 -set mw0 8
    -set sh0 56 -set acc_in 0
    -prove-skip 5 -prove ood_flag 1
    -show ood_flag
```

实际轨迹：

```text
时间步 6   ood_flag = 1
时间步 7   ood_flag = 0
SAT proof finished - model found: FAIL!
```

集群模块另有 `ood_sticky`，本项针对独立 `pe_q32` 模块的公开接口约定。

**必须修复**：实现真正的 sticky 及明确清除协议，或者将其定义为逐事务 pulse，并同步所有消费者和验证说明。

---

# 四、P1 阻断项——系统、存储与数值接口

## P1-04　Epoch-RCU 的升级提交与降级释放没有形成完整原子区间

**证据等级：本机双线程确定性复现。**

**文件**

- `allint4/systems/q32_runtime.py:444–470`
- `allint4/systems/q32_runtime.py:472–513`
- `allint4/systems/q32_runtime.py:683–710`
- `allint4/systems/q32_runtime.py:719–734`

控制器的 `commit_upgrade()` 确实持有 `_transition_mu`，但 `evict_to_tier()` 在获得这把锁之前就修改 `_tier`，并在释放这把锁之后才清除平面引用。

以下是经过本机验证的最小调度反例：

```python
import sys
import threading
import torch

from allint4.systems.q32_runtime import (
    EpochRcuController, BitPlaneProgressiveLinear
)

r = EpochRcuController()
w = torch.zeros(16, 1, dtype=torch.int32)
m = BitPlaneProgressiveLinear(
    128, 1, 128, w,
    torch.ones(1, 1, dtype=torch.uint8),
    rcu=r
)

g = r.begin_upgrade()
r.finish_upgrade_dma()

def schedule(f, event, arg):
    if (f.f_code is m.evict_to_tier.__func__.__code__
            and event == "line" and f.f_lineno == 702):
        t = threading.Thread(
            target=lambda: print(
                r.commit_upgrade(
                    g, lambda: m.attach_plane1(w.clone())
                )
            )
        )
        t.start()
        t.join()
    return schedule

sys.settrace(schedule)
m.evict_to_tier(1)
sys.settrace(None)

print(m.tier, m.W1_T)
m.forward_i64(torch.ones(1, 128))
```

实际结果：

```text
True
2 None
TypeError: unsupported operand type(s) for <<:
'NoneType' and 'int'
```

调度器只控制两条线程的交错顺序，没有篡改控制器状态。

`tests/test_bitplane_and_q32.py:201` 开始的既有测试验证了早先读者的等待机制，未覆盖此升级写者交错。

**必须修复**：将代际失效、降级发布、读者和 DMA 排空、指针解除引用统一到同一串行化区间中，并添加上述调度回归。

---

## P1-05　HF 流式 BitPlane-FS 打包不满足其声明的崩溃一致性

**证据等级：静态源码确认与内存文件系统故障注入。**

**文件**

- `allint4/systems/bitplane_store.py:54–64`
- `allint4/systems/bitplane_store.py:394–417`
- `allint4/systems/bitplane_store.py:554–591`
- `allint4/systems/bitplane_store.py:689–698`
- `allint4/systems/bitplane_store.py:703–720`
- `tests/test_bitplane_and_q32.py:167–199`

`pack_state_dict_to_bitplane_fs()` 使用 `writer_lock`，其已有崩溃测试通过。

真正的 HF 流式入口 `pack_hf_model_to_bitplane_fs()` 存在两个独立缺口：

1. 没有获取同一把 writer lock。
2. 在提交新世代 manifest 之前，直接覆盖当前目录的 `config.json`、tokenizer 和 generation config。

### 实际故障注入

在内存文件系统中执行：

```text
当前已提交 generation = 2
当前 config.json = {"id":2}

准备 generation = 3
新 config.json = {"id":3}

完成配置复制
在第一次 safe_open 权重时注入异常
执行 recover_and_verify_store()
```

本机结果：

```text
recovered generation = 2
config.json           = {"id":3}
```

恢复后的目录混合了两代模型。权重校验通过也无法恢复正确的配置和 tokenizer。

此外，两个并发 HF writer 可以同时通过 `_next_generation_id()` 选择相同代号，并以 `wb` 打开同名 extent。

**必须修复**：HF 路径使用同一写锁，将配置和 tokenizer 纳入不可变世代，最后统一原子切换活动 manifest。需要增加 HF 路径专属的故障注入和并发 writer 测试。

---

## P1-06　Auto-KV 的 `SAFE` 判定存在三类可复现的预算低估

**证据等级：本机 Python 实跑。**

以下反例使用公开函数，无 GPU 依赖。

### A. Hybrid GDN 并发槽漏计 16.5 GiB

**文件**

- `allint4/ucmc/auto_kv_budget.py:70–76`
- `allint4/ucmc/auto_kv_budget.py:141–145`
- `allint4/ucmc/auto_kv_budget.py:264–270`
- `allint4/ucmc/auto_kv_budget.py:284–290`

```python
from allint4.ucmc.auto_kv_budget import *

s = FLAGSHIP_KV_SPECS["hybrid_gdn_328b"]

l = compute_deterministic_kv_budget(
    96, 4, s, 65 * GIB,
    max_running_reqs=512
)

print(l["memory_ledger_bytes"]["mamba_bytes"] / GIB)
print(check_concurrent_kv_workload(l, 1024, 512))
print(check_concurrent_kv_workload(l, 1024, 513))
```

本机结果：

| 项目 | 数值 |
|---|---:|
| 固定预留槽数 | 160 |
| 每槽 | 48 MiB |
| 账面 recurrent state | 7.5 GiB |
| 512 个槽所需 | 24 GiB |
| 漏计 | **16.5 GiB** |
| 512 请求账面峰值 | 85.755 GiB |
| 512 请求判定 | **SAFE** |
| 补足槽后的峰值 | **102.255 GiB** |
| 513 请求账面峰值 | 102.309 GiB |
| 513 请求判定 | OOM_RISK |

同一个检查器在达到 513 请求后才突然补计原来漏掉的槽。

如果硬件只能提供 160 个槽，则 512 请求配置本身就必须被拒绝。

### B. 声称所有请求长度分布均安全，但页表按平均长度预留

**文件**

- `allint4/ucmc/auto_kv_budget.py:320–330`
- `allint4/ucmc/auto_kv_budget.py:369–392`

```python
from allint4.ucmc.auto_kv_budget import *

l = compute_deterministic_kv_budget(
    96, 4,
    FLAGSHIP_KV_SPECS["mla_moe_600b"],
    81 * GIB,
    max_running_reqs=8,
    max_ctx_len=131072
)

a = check_requested_kv_tokens(
    l, 252551, num_requests=8
)
b = check_requested_kv_tokens(
    l, 252551, request_lengths=[252544] + [1] * 7
)

print(a)
print(b)
```

| 口径 | 已分页 token | 判定 | 超安全线 |
|---|---:|---|---:|
| 声称最坏分布的 `num_requests=8` | 252,992 | **SAFE** | 0 |
| 实际可构造的八请求分布 | 252,992 | **OOM_RISK** | 7,654,926.08 bytes |

页数上界公式正确。错误出在第 386 行以平均上下文长度代替最大上下文长度，从而低估页表及其 contiguous staging 副本。

若 `max_ctx_len` 是硬约束，则检查器应拒绝超长请求。如果允许超基线重算，就必须按相应最坏分布计入页表。

### C. Converter 漏掉词嵌入与独立输出头，仍声明配置已验证

**文件**

- `allint4/ucmc/ucmc_converter.py:613–622`
- `allint4/ucmc/ucmc_converter.py:675–701`
- `allint4/ucmc/ucmc_converter.py:721–735`

```python
from allint4.ucmc.ucmc_converter import build_ucmc_manifest

cfg = dict(
    num_hidden_layers=32,
    hidden_size=4096,
    num_attention_heads=32,
    num_key_value_heads=32,
    intermediate_size=11008,
    vocab_size=262144,
    tie_word_embeddings=False
)

b = build_ucmc_manifest(
    "dense", cfg,
    hbm_gib=16,
    max_ctx_len=10240,
    max_running_reqs=1
)["zero_tuning_bootstrap"]

print(b["config_dimensions_verified"])
print(b["kv_budget_verdict"])
print(b["full_concurrency_kv_verdict"])
print(b["full_concurrency_kv_check"])
```

实际结果为：

```text
config_dimensions_verified = True
kv_budget_verdict = SAFE
full_concurrency_kv_verdict = SAFE
projected_peak = 15.307058715820313 GiB
safety_ceiling = 15.36 GiB
```

但 embedding 与独立 `lm_head` 即使全部按无任何元数据的最低 4-bit 计算，仍需：

\[
2\times262144\times4096\times4/8
=1\,073\,741\,824\text{ bytes}
=1\text{ GiB}
\]

补计之后：

\[
15.3070587+1=16.3070587\text{ GiB}
\]

已经超过 16 GiB 的物理容量。

这三项均为账本内在矛盾。本次没有声称在 GPU 上实际观察到 OOM。

**必须修复**：统一基线和查询阶段的内存核算函数。明确请求支持域，补齐所有驻留权重。对于无法确定的参数量和额外存储，返回 `UNVERIFIED_CONFIG` 或保守上界。

---

## P1-07　物理 KV 尾部会长期引用完整 BF16 预填充存储

**证据等级：本机 Torch 实跑。**

**文件**

- `allint4/inference/kv_cache.py:2–8`
- `allint4/inference/kv_cache.py:235–266`
- `allint4/inference/kv_cache.py:416–418`
- `allint4/inference/kv_cache.py:442–451`

```python
import torch
from allint4.inference.kv_cache import AllINT4KVLayer

l = AllINT4KVLayer()
x = torch.zeros(
    1, 1, 32769, 128,
    dtype=torch.bfloat16
)

l.update(x, x.clone())
l.clear_recent_raw()
del x

print(l.memory_bytes())
print(l.k_tail.untyped_storage().nbytes())
print(l.v_tail.untyped_storage().nbytes())
print(l.k_tail.numel() * 2)
```

实际输出：

```text
5227008
8388864
8388864
256
```

尾部只有一个 token。由于 `B=1,Hkv=1` 时切出的尾部视图本身已经连续，`.contiguous()` 可以直接返回原视图。

因此：

| 项目 | 实际数值 |
|---|---:|
| `memory_bytes()` 声称占用 | 5,227,008 bytes |
| 两个尾部的逻辑字节数 | 512 bytes |
| 两个尾部底层实际存储 | 16,777,728 bytes |
| 被漏计的底层存储 | **16 MiB/层** |
| 加入漏计后的当前存储 | **22,004,224 bytes** |

即使清空 `_recent_raw_k/v`，原始大张量仍被尾部持有。

该问题可发生于 MQA，或每个 TP rank 只有一个 KV head 的配置。下一次拼接可能解除引用，但不能消除预填充结束时逐层累积的驻留峰值。

**必须修复**：对封块后保留的尾部进行强制独立复制，并以底层 storage 去重后的物理字节数验证内存承诺。

---

## P1-08　被完全 mask 的 Key 仍能改变可见 token 的注意力输出

**证据等级：本机 Torch 实跑。**

**文件**

- `allint4/inference/backend_ops.py:1495–1512`
- `allint4/inference/backend_ops.py:1575–1590`
- `allint4/inference/kv_cache.py:171–182`

```python
import torch
from allint4.inference.backend_ops import (
    portable_blk32_e5m3_q2p2_sdpa as sd
)

q, k, v = torch.zeros(3, 1, 1, 33, 32)
q[..., 16] = 1
k[:, :, 0, 16] = 1
v[:, :, 0, :] = 1

mask = torch.ones(33, dtype=torch.bool)
mask[31] = False

for z in (0, -100):
    k[:, :, 31, 16] = z
    out = sd(q, k, v, scale=1,
             attn_mask=mask, is_causal=True)
    print(out[0, 0, -1, 0].item())
```

实际输出：

```text
0.07940208911895752
0.025811249390244484
```

唯一变化的是被完全屏蔽的第 31 个 Key。

根因是先将整个 32-token 块用于计算 `kmin/kmax` 和量化尺度，然后才应用 mask。屏蔽项因此可以污染同块其他有效 Key 的表示。

这会破坏 padding 内容不变性和 packed 独立样本的隔离语义。本反例没有证明普通无 mask 推理存在未来 token 泄漏，二者应分别评价。

**必须修复**：对存在非标准 mask 的情况采用隔离量化域、逐 token 量化，或能够排除被屏蔽值影响的兼容路径。

---

## P1-09　Domestic-Accel Triton 解码在精确封块位置失去 prefill/decode 等价所需的信息

**证据等级：CPU 表示碰撞实证，加 Domestic-Accel 源码静态证明。未使用 Domestic-Accel 真机。**

**文件**

- `allint4/inference/backend_ops.py:1266–1274,1445–1457,1577–1582`
- `allint4/inference/kv_cache.py:248–262,396–409`
- `hardware/kernels/dom_accel_triton_ops.py:399–409,429–450,470`
- `allint4/inference/verify.py:89–99,129–136`

软件约定是：同一个 32-token 块内部必须使用逐 token 表示。`pos=31` 是仓库明确设置的缓存一致性验收位置。

Domestic-Accel 快速路径却使用：

```python
nb = int(layer.n_full_blocks)
t_raw = int(layer.k_tail.shape[2]) if layer.k_tail is not None else 0
```

恰好封块时 `nb=1,t_raw=0`。该路径没有读取 `_recent_raw_k`，并在退出前清除了它。

### 两组输入的表示碰撞

```python
import torch
from allint4.inference.kv_cache import AllINT4KVLayer
from allint4.inference.backend_ops import (
    portable_blk32_e5m3_q2p2_sdpa as sd
)

layers = []

for z in (0, 1):
    q, k, v = torch.zeros(3, 1, 1, 48, 32)
    q[..., 16] = 1
    k[:, :, 0, 16] = z
    k[:, :, 31, 16] = -100
    v[:, :, 0, :] = 1

    l = AllINT4KVLayer()
    l.update(k[:, :, :31], v[:, :, :31])
    l.clear_recent_raw()
    proxy = l.update(k[:, :, 31:32], v[:, :, 31:32])

    print(sd(q, k, v, scale=1, is_causal=True)
          [0, 0, 31, 0].item())
    print(sd(q[:, :, 31:32], *proxy,
             scale=1, is_causal=True).flatten()[0].item())
    layers.append(l)
```

CPU 实际结果：

| 输入 | Prefill 第 31 位 | CPU cached decode |
|---|---:|---:|
| `z=0` | 0.0320119634 | 0.0320119634 |
| `z=1` | 0.0831588507 | 0.0831588507 |

进一步逐个比较 `_kb_q0`、`_kr_q0`、`_kr_q1`、`_kb_s`、`_kb_min`、`_kr_s`、`_v_q0`、`_v_s`、`_v_min`。

**九组封存张量全部逐元素相同，两个 `k_tail` 均为 `None`。**

两组查询也相同。Domestic-Accel 函数能够观察到的输入完全相同，参考输出却不同，因此该函数不可能同时满足两组参考结果。

这项结论来自信息丢失的确定性反例，不依赖 GPU 的浮点执行顺序。

**必须修复**：下一 token 恰好封块时，Domestic-Accel 路径必须保留并使用与约定一致的当前块逐 token 语义。增加 `31/32/63/64` 边界上的有损碰撞用例。

---

## P1-10　OrthFisher 的常规 checkpoint 恢复破坏零浮点持久状态

**证据等级：本机 PyTorch 2.9.1 实跑。**

**文件**

- `allint4/core/orthfisher_e8m0_adamw.py:112–156,179–187,214–218`
- `README.md:152`
- `docs/MASTER_DATA_LEDGER.md:81`

```python
import torch
from allint4.core.orthfisher_e8m0_adamw import (
    OrthFisherE8M0SRAdamW as O
)

for dtype in (torch.float32, torch.bfloat16):
    p = torch.nn.Parameter(torch.ones(64, dtype=dtype))
    p.grad = torch.ones_like(p)

    o = O([p])
    o.step()

    r = O([p])
    r.load_state_dict(o.state_dict())

    print(dtype, [
        (a.count_float_state_tensors(), a.state_memory_bytes())
        for a in (o, r)
    ])
```

本机实际结果：

| 参数类型 | 原始状态 | 恢复后状态 |
|---|---:|---:|
| FP32 | 0 个浮点张量，130 B | **4 个浮点张量，520 B** |
| BF16 | 0 个浮点张量，130 B | **4 个浮点张量，260 B** |

原因是继承的 `Optimizer.load_state_dict()` 按浮点参数类型转换非 `step` 状态张量。加载后，原先 `int8/uint8` 的四个持久张量均变成浮点。

后续 `step()` 可以重新量化，当前证据没有证明长期数值损坏。但恢复过程已经违反零浮点状态契约，并可能在大模型恢复峰值阶段造成不可接受的内存膨胀。

**必须修复**：恢复时保留四个状态字段原有整数 dtype，增加真正的保存、重新创建优化器、恢复、继续更新测试。

---

## P1-11　HPC 与 ANN 的公开原生接口缺少维度一致性验证

**证据等级：Python 错误结果实跑，原生访问风险静态确认。**

### A. 两个点积 API 对相同非法输入产生不同错误结果

**文件**

- `allint4/hpc/allint4_hpc.py:1103,1127–1140,1599–1613,1626–1665`
- `allint4/hpc/allint4_hpc_ext.cpp:171–178`

```python
from allint4.hpc.allint4_hpc import (
    exact_int64_dot, repro_fixed_dot
)

print(exact_int64_dot([1, 2], [3]))
print(repro_fixed_dot([1, 2], [3]))
```

禁用扩展后实跑：

```text
3.0
9.0
```

第一条通过 `zip` 截断，第二条触发 NumPy 广播。

C++ 分支只向原生函数传入 `a64.size`，未校验 `b64.size`。因此长度不匹配还可能造成原生数组越界读取。

我没有对原生扩展执行越界访问。

### B. ANN 使用索引维度切分错误形状的 Query

**文件**

- `allint4/systems/bitplane_ann.py:269–275,306–328,349–375`
- `allint4/systems/bitplane_ann_core.cpp:1880–1887,1940–1947`

```python
import numpy as np
from allint4.systems.bitplane_ann import BitPlaneIndex

idx = BitPlaneIndex(use_rotation=False)
idx.build_flat(np.array([
    [1, 0], [0, 1], [0, 0]
], dtype=np.float32))

q = np.array([
    [1, 0, 0],
    [1, 0, 0]
], dtype=np.float32)

print(idx.search(q, 1)[0])
print(idx.search(q[:, :2], 1)[0])
```

本机已有 ANN 动态库的实际输出：

```text
[[0]
 [1]]

[[0]
 [0]]
```

两条完全相同的三维查询被错误地解释成两个不同的二维查询。源码中原生行偏移固定使用 `idx->D_orig`。

该反例只使用更宽的合法分配数组，避免了越界操作。

**必须修复**：所有 ctypes 边界在传递指针之前检查数组维数、长度、索引维度、IVF centroid 和 assignment 的形状与范围。错误输入应明确拒绝。

---

# 五、P1 阻断项——实验可复现性与跨层数据真实性

## P1-12　UCMC-CleanEngine 的完整公开复现链缺失，且当前缓存格式无法复现文档字节数

**证据等级：静态入口检查、Python 导入实跑和 CPU 缓存实测。**

**文件**

- `allint4/ucmc/ucmc_clean_engine.py:3–16,80–85,417–424`
- `allint4/ucmc/ucmc_clean_engine.py:103–111,201–208,429–444`
- `allint4/ucmc/ucmc_converter.py:4–18,743–797`
- `docs/articles/24_zero_training_structural_absorption_and_shared_vocab.md:58–63,92`
- `docs/MASTER_DATA_LEDGER.md:26,113`
- `data/archive/13_intelligence_density_and_zero_train/ucmc_clean_engine_qwen3_8b.json:41–70`

### A. 必要转换器缺失

```python
from allint4.ucmc import ucmc_clean_engine as ce
from allint4.ucmc import ucmc_converter as cv

print(ce.collect_awq_scales)
print(ce.convert_to_final_v2)
print(hasattr(cv, "convert_state_dict_to_ucmc"))
```

本机结果：

```text
None
None
False
```

```bash
git ls-files '*ucmc_final_v2*'
```

没有结果。

完整 CLI 在完成两个 BF16 基线后，必然在第 418–421 行检查这个缺失模块并抛出 `ImportError`。

另一份 `ucmc_converter.py` 的头部声明提供完整状态字典转换，但实际实现主要为 manifest 描述与组合操作，缺少该函数。

### B. 当前代码的 Cache 已不再是归档的 45.84 MiB

```python
import torch
from allint4.ucmc.ucmc_clean_engine import (
    UCMCSurpriseColdCache
)

c = UCMCSurpriseColdCache(
    1, 128, torch.device("cpu")
)

x = torch.zeros(1, 8, 2048, 128, dtype=torch.bfloat16)
c.update(x, x.clone(), 0)

print(c._stored_len())
print(c.total_cache_bytes())
print(c.total_cache_bytes() * 36 / 2**20)
```

实际结果：

```text
516
1343488
46.125
```

当前实现把冷归档每 token 的 scale 存为 FP32。按 Qwen3-8B 的 36 层、8 KV 头和 128 维计算：

\[
36\cdot8\cdot2
\left(260\cdot128\cdot2+256\cdot(64+4)\right)
=46.125\text{ MiB}
\]

归档为 `45.84 MB`，对应的是更窄的历史 scale 存储口径。

而当前 `total_cache_bytes()` 还没有计入 `cold_score`、`bg_mean` 和两个 center 等持久状态。

同时，归档中的实际序列长度为 `3844/15438/30925`，不能直接理解为精确的 `4096/16384/32768`。

**必须修复**：恢复可公开执行的完整转换器，注明归档与当前实现的版本关系，按当前格式重新核算物理缓存与倍数，区分目标上下文长度和实际 token 数。

---

## P1-13　Theorem S9 的样本数量、模型范围和回归结果对应错误

**证据等级：直接从归档独立重算。**

**文件**

- `README.md:98`
- `docs/MASTER_DATA_LEDGER.md:25,110`
- `docs/roadmap/V2_CLOSED_LOOP_ARCHITECTURE.md:74`
- `docs/articles/23_intelligence_density_and_shannon_fact_ceiling.md:15,21,41–48,83`
- `data/archive/13_intelligence_density_and_zero_train/theorem_s9_real_zoo_intelligence_density.json:3–12,262–269,304–311`

文档反复宣称：

> 0.8B 至 35B，共 16 个真实模型，拟合得到 γ=0.8874、R²=0.9629。

实际 JSON 的 16 行包含两个额外的 Domestic-Accel 模型：

| 模型 | 总参数量 | 基线 |
|---|---:|---|
| Qwen3.8-Flash-Next | 328B | W8A8 |
| GLM-5.3-Flash | 358B | W8A8 |

独立复算：

```python
import glob
import json
import numpy as np

p = glob.glob(
    "data/archive/13*/theorem_s9_real_zoo*.json"
)[0]
r = json.load(open(p))["rows"]

for rows in (r, [z for z in r if z["platform"] == "H20"]):
    for metric in ("rho_static_base", "rho_static_i4"):
        x, y = np.log([
            [z[k] for z in rows]
            for k in ("n_total_b", metric)
        ])
        print(
            len(rows), metric,
            -np.polyfit(x, y, 1)[0],
            np.corrcoef(x, y)[0, 1] ** 2
        )
```

本机重算结果：

| 样本 | 密度列 | γ | R² |
|---|---|---:|---:|
| 全部 16 行 | 基线 | 0.785236 | 0.944925 |
| 全部 16 行 | AllINT4 | **0.892859** | **0.983132** |
| 仅 14 行 H20 | 基线 | 0.893189 | 0.930057 |
| 仅 14 行 H20 | AllINT4 | **0.887426** | **0.962860** |

文档中四舍五入后的两个拟合值，精确对应 **14 个 H20 样本**。

另外，文章第 48 行将位宽收益解释为“无损压到 4-bit，分子不变”。归档中：

```python
sum(
    z["reason_score_base"] != z["reason_score_i4"]
    for z in r
)
```

结果为 `16`。所有样本的两个分数均有差别。

该回归还需要注意数学解释：

\[
\rho_{\rm static}\propto \frac{S(N)}{bN}
\]

当分数 \(S(N)\) 随模型规模的增长弱于线性时，密度本身就会带来接近 `−1` 的斜率。高 \(R^2\) 单独不足以证明新的独立物理定律，更无法据此证明香农天花板之外的因果解释。

**必须修复**：将 16 个审计模型与 14 个拟合样本明确分开，提供筛选条件、实际回归脚本、分子变化和置信区间，修正全部文章及总账中的样本归属。

---

## P1-14　196 份原始归档中有两份不符合严格 JSON 标准

**证据等级：Python 严格解析及 JavaScriptCore `JSON.parse` 双重确认。**

**精确位置**

| 文件 | 行号 | 非法 JSON 值 |
|---|---:|---|
| `data/archive/02_networking_and_rdma/exp_net2_wdm_kkt_uep.json` | 411 | `Infinity` |
| `data/archive/03_hpc_super_fp64_fp128/ppopp27_r2_dom_accel_benchmarks.json` | 897 | `NaN` |
| 同上 | 913 | `NaN` |
| 同上 | 929 | `NaN` |

最小复现：

```python
import json
from pathlib import Path

def reject_constant(value):
    raise ValueError(value)

for p in Path("data/archive").glob("*/*.json"):
    try:
        json.loads(
            p.read_text(),
            parse_constant=reject_constant
        )
    except ValueError as e:
        print(p, e)
```

JavaScriptCore 实际输出：

```text
SyntaxError: JSON Parse error: Unexpected identifier "Infinity"
SyntaxError: JSON Parse error: Unexpected identifier "NaN"
```

严格结果为 **194/196 完全合法**。

Python 默认 `json.loads` 接受这些扩展数值，所以现有 Python 检索脚本通过，浏览器及严格 JSON 数据处理工具仍然会失败。

**必须修复**：保持原始实验物理含义，使用 `null` 配合显式状态字段，或使用有 schema 定义的字符串表示特殊值。更新 manifest，并在归档入口启用严格 JSON 校验。

---

## P1-15　部分 Benchmark 的实际计算路径与实验名称、文档及参考计算不一致

**证据等级：静态源码、循环计数与 CPU 算术差分。**

### A. Domestic-Accel FP64 Unlock 的 encoder 和 GEMM 指令口径

**文件**

- `benchmarks/hpc/exp_hpc_dom_accel_true_fp64_unlock.py:4–8,14–22,37–49,132–154`
- `benchmarks/README.md:67`

脚本称其使用 bitwise `uint64` 纯整数编码器以及 105 次切片 GEMM。

实际编码：

```python
E = np.ceil(np.log2(amax / 6.0)).astype(np.int64)
scale_step = np.ldexp(
    np.ones_like(X_np, dtype=np.float64),
    (E - shift).astype(np.int32)
)
M_i64 = np.rint(X_np / scale_step).astype(np.int64)
```

设备切片：

```python
torch.from_numpy(x).to(device=device, dtype=torch.float32)
```

设备乘法：

```python
torch.matmul(sa[i], sb_t[k - i]).round().to(torch.int64)
```

实际乘法循环的次数：

```python
print(sum(
    len(range(max(0, k-13), min(13, k)+1))
    for k in range(14, -1, -1)
))
```

结果为 **118**，文档头部为 105。

在数值界限成立时，FP32 可以精确表达这类小整数点积。因此这个发现不推翻其有限输入域的数值精度。但该脚本无法作为原生 INT4 硬件指令执行或纯位操作编码的直接证据。

### B. T6 训练计时主体与自己的参考函数计算不同

**文件**

- `benchmarks/train/t6_train_kernel_bench.py:32–63`
- `benchmarks/train/t6_train_kernel_bench.py:147–185`
- `benchmarks/README.md:51`

参考函数使用：

```python
y_hh + (y_hl + y_lh) * (1.0 / 16)
```

实际计时函数使用：

```python
y_hh + ((y_hl + y_lh) >> 4)
```

取 `16×16` 输入：

```text
A_hi = I
B_lo = I
A_lo = 0
B_hi = 0
rho  = 1
```

本机提取并执行源文件中的 `_run` 函数主体，得到：

| 实现 | 输出 `[0,0]` |
|---|---:|
| `triphase_split_mm` | 0.0625 |
| 实际计时 `_run` | **0** |

此外，README 第 51 行称 hot 和 cold 从第 0 列重叠，当前源码已经改成互斥分区。

### C. T5 的 Exact-i64 实验采用 FP64 GEMM 作为整数精确模拟

**文件**

- `benchmarks/train/t5_grpo_zero_drift.py:24–36,103–135`
- `benchmarks/README.md:50`

其前向核心为：

```python
acc_i64 = torch.matmul(
    xq.to(torch.float64),
    wq.to(torch.float64).t()
).to(torch.int64)
```

这能在限制的整数范围内实现精确点积。它没有直接测试仓库 CUDA Q32/i128 整数内核，也没有检验缓存采样与学习器重放之间的 logits 一致性。后一点在脚本头部已有说明，应当保留。

**必须修复**：三处实验分别明确标注原生指令、精确模拟、算法参考与 timing proxy 的边界。对于声称定量等价的路径，需要让实际被计时的代码通过同一个算术 oracle。

---

# 六、其他已确认的一致性问题

以下问题也应修复。本次裁决没有再将其单独累加为阻断项。

### 1. 网页计算器与模拟器的乘法截断区域不同

**文件**

- `demo/index.html:3034–3052,3152,3156`
- `demo/spacetime_intel_sim.py:165–180`

JS 使用：

```javascript
const jLim = Math.min(S, S - i + 1);
```

Python 使用：

```python
for j in range(S - i):
```

网页宣称一次乘法执行：

\[
S(S+1)/2
\]

本机在 JavaScriptCore 内存中对乘法表达式增加计数，未修改 HTML。

取：

```text
S = 2
a = b = 1.0625
```

结果：

| 实现 | 输出 | 实际 4×4 乘法 |
|---|---:|---:|
| 网页 JavaScript | 1.12890625 | **4** |
| Python 芯片模拟器 | 1.125 | **3** |
| 网页显示 | — | **3** |

两者具有不同的精度与算力成本，直接影响网页的精度滑杆解释和 MAC 数量说明。

### 2. 网页 Exact-i64 的归档结果存在一次真实文本漂移

`demo/data/demo_b_traces.json:3623–3627`

重新计算网页记录的全部 B1/B8 文本摘要后：

| 模型 | 有审计记录数 | BF16 文本完全相同 | Exact-i64 文本完全相同 |
|---|---:|---:|---:|
| Qwen3-4B | 8 | 6 | **7** |
| Llama3.1-8B | 8 | 4 | **8** |

Qwen 的 `id=4` 最终答案相同，但完整生成文本确实不同，归档两个摘要分别为：

```text
bc1df991eaabe248
9ed4ff22b23bebb9
```

`demo/index.html:3188–3191` 已经对这一情况显示警告。这一点处理正确，不能把该样本计为文本逐比特完全一致，也不能将其直接外推为其他模型的失败。

### 3. Sili Pro 数据没有接入初始化路径

`demo/index.html:767,845–846,2029–2030,3210–3232`

`siliProData` 初始化为 `null`，其使用分支存在，但页面初始化只加载 Mini、Ultra showcase 和其他实验数据，未找到对 `sili_pro_int4_brain.json` 的实际加载赋值。

`demo/data/sili_pro_int4_brain.json` 本身可以解析，验证到 256,544 个参数和 128,272 个打包权重字节。需要明确该版本是否属于当前可操作的演示功能。

### 4. 专著页数与 README 不一致

- `README.md:12,22,141` 声称 30 页。
- `docs/paper/AllINT4_Grand_Unified_Monograph.pdf` 实际为 **42 页**。
- `demo/paper/AllINT4_Grand_Unified_Monograph.pdf` 实际为 **39 页**。

Demo 版本有旧快照的说明，因此两个 PDF 页数不同本身可以接受。README 应引用当前对应的实际页数。

### 5. 196K 是目标上下文规格，归档有效打包长度有所不同

`data/archive/05_unified_training_and_196k/64gpu_196k_cp16_25steps_curve.json`

本机重算：

| 指标 | 归档重算结果 |
|---|---:|
| 步数 | 25，编号 0–24 连续 |
| 平均 LM Loss | 0.433924 |
| Step 22 | 0.4086 |
| Step 24 | 0.4155 |
| Step 24 梯度范数 | 0.1976 |
| 总训练步耗时 | 15,606.8 s |
| `pack_total_seqlen` 最小值 | 189,200 |
| `pack_total_seqlen` 最大值 | 196,200 |

`docs/MASTER_DATA_LEDGER.md:83–90` 的主要 loss 数字与记录吻合。

`docs/articles/04_silicon_1350gbs_and_64gpu_196k.md:44` 所用“完整未截断 196,608”需要更明确地区分配置上限、padding 长度与真实有效打包长度。归档没有直接证明每一步都有 196,608 个有效 token。

---

# 七、形式化、综合和编译的实际边界

## 已经证明或复现的 RTL 性质

| 性质 | Yosys 结果 |
|---|---|
| DMA 权重 scale 码 0 强制 T0 | SUCCESS |
| DMA 最小非零 scale 在指定阈值条件下进入 T2 | SUCCESS |
| Q32 精确 `−2^63` 不误报 OOD | SUCCESS |
| Q32 `+2^63` 正确报 OOD | SUCCESS |
| UCMC 已到最大切片数时不再升级 | SUCCESS |
| H128 连续输入 512，默认全宽首项为 65536 | SUCCESS |
| E8M0 加零保持累加值 7 | SUCCESS |
| E8M0 优化器指定输入输出 −24 | SUCCESS |
| E8M0 舍入边界对所有种子均产生 63.5 | SUCCESS，证明存在偏差 |
| Conformal Mixer 指定负状态输入输出 −1 | SUCCESS |
| 四路集群两笔事务应累加为 136 | **FAIL，实际 72** |
| 独立 Q32 的 sticky OOD 保持性质 | **FAIL** |

共执行了 **12 组有明确判定的 SAT 检查**。

上述 SAT 结果限定于各自的输入条件和时间展开深度。没有将有限展开的性质扩大解释为全芯片无界正确性。

## 已完成的综合

全部 19 个 RTL 文件实际执行：

```yosys
read_verilog hardware/rtl_*/*.v
hierarchy -check
synth -noabc
check -assert
stat
```

综合成功，耗时约 108 秒。

这验证了当前源码能通过通用逻辑综合与结构检查。它不能独立复现 ASAP7、Sky130 的标准单元映射、时序收敛、功耗以及布局布线后的面积。

## 已通过 Clang 检查的源文件

以下四个文件实际通过 Apple Clang 21 的 C++17 语法检查：

```text
allint4/hpc/allint4_hpc_ext.cpp
allint4/systems/bitplane_ann_core.cpp
hardware/kernels/cpu_simd_g128_gemm.cpp
hardware/kernels/spartan_hyrax_bn254.cpp
```

使用的核心参数：

```bash
clang++ -std=c++17 -ffp-contract=off -fsyntax-only
```

以下两个文件受限于本机不存在 `xpu/runtime.h` 和完整的某国产芯片 SDK：

```text
hardware/kernels/dom_accel_triton_ops.py
hardware/kernels/dom_accel_triton_ops.py
```

不能声明其通过了完整编译或设备执行。

---

# 八、归档、文档、链接与隐私审计

## 归档一致性

对 `data/archive/MANIFEST.json` 与全部 196 份原始数据进行逐文件核对。

| 检查项 | 结果 |
|---|---:|
| 文件数量 | 196 |
| 领域数量 | 13 |
| 原始文件字节总数 | 5,116,801 |
| 清单与实际路径集合 | 一致 |
| 每份文件大小 | 196/196 一致 |
| 每份文件所属 domain | 196/196 一致 |
| 每份文件 SHA-256 前 16 个十六进制字符 | 196/196 一致 |
| 每份文件 `top_keys` | 196/196 一致 |
| 重复 JSON 对象键 | 未检出 |
| 标准严格 JSON 解析 | **194/196** |

需要注意，清单字段为 `sha256_16`，保存的是完整 SHA-256 的前 16 个十六进制字符。此次验证按真实字段口径完成。

## 其他数据交叉核验

- 349 题生产归档的六个版本，按原始整数分子重新计算 scored、达到 5 分、达到 6 分及全题集分母比例，主要结果一致。
- V3 的 `309/349`、`187/309`、`119/309`、`187/349` 分母区别成立。
- Demo 的两份推理 trace 共 20 条，token 数、升级次数、翻转次数、平均位宽与 token 级记录一致。
- Demo 的 201 帧星系数据按 `0–10000`、每 50 步一帧排列，全部保存的两组 INT4 星体坐标一致。
- Mini 的 7,680 个权重与 3,840 个打包字节一致。
- Pro 的 256,544 个权重与 128,272 个打包字节一致。
- 64.77B 的 15 步集群日志未在归档中找到。`docs/articles/09_ucmc_omega_properties_and_scaling.md:69` 已明确披露这一点，本项没有判作数据造假。

## Markdown 与链接

对全部 72 个 Markdown 进行了链接和数字索引扫描，抽取到约 4,496 次带小数点的数字表达，以及归档中的 123,102 个有限数值叶节点。

已核验：

- 1,810 个本地 Markdown 链接，未发现目标路径缺失。
- 6 个不同的本地片段锚点，均与对应标题生成规则匹配。
- 对 109 个外部链接完成静态识别，受网络限制，未验证远程 HTTP 可达性。
- 已独立核对上述主要数学、性能、训练、存储及跨层数值，并找出 S9、CleanEngine、MAC 数量等实际不一致。

数字索引匹配本身无法证明同一数字属于同一个实验、模型、单位或分母。**本次没有把正则扫描冒充 72 份文档内每一个数字的完整语义验证。** 对缺少对应原始日志的实验，不能签署逐项复现通过。

## 隐私

静态扫描覆盖跟踪文本、归档、主要网页数据及音频可识别元数据，未发现足以确认的真实私钥、可用访问凭据、内部 IP 或个人工作目录泄漏。

需要保留三项边界：

1. 归档中 Yosys 编译版本包含公共构建环境路径，不应直接计为用户内部路径泄漏。
2. 公开作者姓名与明确署名属于公开研究身份，不能据此判隐私事故。
3. `benchmarks/README.md:37` 附近已披露可选 `edge_tts` 会将回复文本交给在线服务。使用该功能时不能承诺全部交互完全离线。

没有对全部 46 份音频逐段人工听审，也没有进行联网端到端隐私流量验证。因此只能给出**未检出已确认的敏感信息泄漏**这一结论，不能证明全仓绝对零泄漏。

---

# 九、本机无法实机复核的部分

本机没有 NVIDIA H20、某国产 AI 芯片、完整 CUDA/DomAccel SDK 或多卡集群。以下结论依赖静态检查、数学对照、CPU 等价计算或已有归档：

- CUDA `__dp4a`、Tensor Core、Triton 与 accel_sdk 原生执行。
- CUDA Flash prefill/decode、DeltaNet 融合核。
- TP/EP 的真实 NCCL/accel_sdk 通信，以及跨设备确定性。
- GPU VMM 映射解除、真实异步 DMA 和多流回收。
- 8 卡 125B 服务吞吐、64 卡 196K 和 64.77B 训练。
- 全部依赖生产模型、外部数据集及 GPU 的 benchmark。
- 需要创建真实 HF 权重目录的 `tests/smoke_cpu.py` 完整子进程链。
- ASIC 的标准单元 PDK 综合、真实 STA、功耗和后端物理实现。
- 外部链接在线可达性、PDF 全页视觉渲染与全部音频内容听审。

上述项目没有被计入本机实机通过项。

尤其要区分：

- `S=29` 的 116-bit 切片容量与特定数据上的 Decimal 误差，已有独立数值支持。
- HPC 库的 `fp128` 兼容别名实际为 `dd106`，源码已经披露，不能直接视为完整 IEEE binary128 实现。
- `demo/spacetime_intel_sim.py` 实跑得到 `264.024 nJ`、`8.358 nJ` 等模拟值，属于模型估算。
- 归档中的 GPU 和标准单元结果具有历史证据价值，尚未由本机重新测量。

---

# 十、最终裁定依据

本次提交中，核心多切片算术、认证 FP64 的受测范围、BF16 全码点双射、五 limb 的单次舍入、MCKP 小规模最优性以及多项硬件边界判断均获得了独立的正面证据。

这些证据与阻断反例可以同时成立。

| 等级 | 数量 | 核心事实 |
|---|---:|---|
| **P0** | **1** | RTL 仲裁背压静默覆盖事务，SAT 得到 72 而应为 136 |
| **P1** | **15** | 黄金模型、无偏舍入、OOD、RCU、CoW、KV 预算、物理缓存、遮罩隔离、Domestic-Accel 解码、优化器恢复、原生接口、复现链、回归口径、JSON 标准及基准实现 |
| 其他一致性问题 | 多项 | 网页计量、文档页数、版本和实验口径等 |

最具决定性的证据包括：

- RTL 在已复位的有限状态展开中确实丢失算术事务。
- 同一优化器输入在 Python 黄金模型中得到 `992`，在 RTL 中得到 `−24`。
- 循环状态并发预算漏计 `16.5 GiB` 后仍输出 `SAFE`。
- RCU 实际出现 `tier=2` 而 `W1_T=None` 的不一致状态。
- S9 所引用的拟合数值实际来自 14 个模型，文档却将其归属于 16 个模型。

这些问题均有具体代码位置、可复核输入和明确的错误结果，不依赖对未来性能、模型理论潜力或硬件可行性的主观判断。

**最终裁决：REJECT。**

该裁决仅针对不可变提交 `649dfacd0d3a07a4962a22e726e76cc763c290ad`。仓库在审稿结束时保持干净，全部 476 个跟踪文件仍与指定提交逐字节一致。