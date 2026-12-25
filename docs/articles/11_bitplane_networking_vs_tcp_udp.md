# 【INT4 统一计算系列 · 第 11 篇】列式 INT4 比特平面如何重塑网络传输？全面硬核对标 TCP 与 UDP

<!-- SERIES_NAV_START -->
> **📚 [INT4 统一计算 26 篇全集总目录](README.md)** · [论文 arXiv:2612.34098](https://arxiv.org/abs/2612.34098) · [开源仓库](../../README.md) · [在线演示](https://z2512690268.github.io/allint4-live-demo/)  
> **快速跳转**：[第1篇](01_columnar_int4_bitplanes.md) · [第2篇](02_universal_functions_on_int4.md) · [第3篇](03_zero_magic_closed_form_ldexp.md) · [第4篇](04_silicon_1350gbs_and_64gpu_196k.md) · [第5篇](05_qkv_int4_vs_fractional_bits.md) · [第6篇](06_continuous_precision_and_attention_order.md) · [第7篇](07_pure_integer_architecture_and_ablation.md) · [第8篇](08_how_ucmc_omega_was_discovered.md) · [第9篇](09_ucmc_omega_properties_and_scaling.md) · [第10篇](10_lossless_compression_limit_and_two_optima.md) · **第11篇(本篇)** · [第12篇](12_hpc_super_fp64_and_fp128.md) · [第13篇](13_vector_database_bitplane_ann.md) · [第14篇](14_3d_graphics_bitplane_3dgs.md) · [第15篇](15_virtual_reality_bitplane_vr.md) · [第16篇](16_cryptography_zerofloat_zkml.md) · [第17篇](17_os_storage_vmm_and_deterministic_audit.md) · [第18篇](18_hardware_rtl_dma_and_precision_types.md) · [第19篇](19_world_models_and_jepa.md) · [第20篇](20_surprise_gating_and_rl_policy.md) · [第21篇](21_why_int4_beats_fp4_int3_int6_and_fft.md) · [第22篇](22_zero_float_optimizer_and_e8m0_underflow.md) · [第23篇](23_intelligence_density_and_shannon_fact_ceiling.md) · [第24篇](24_zero_training_structural_absorption_and_shared_vocab.md) · [第25篇](25_collectives_rmt_rescue_and_mckp_convex_hull.md) · [第26篇](26_honest_negative_results_and_engineering_boundaries.md)  
> ⬅️ 上一篇：[第 10 篇 · 大模型如何无损压缩到理论极限？看懂压缩曲线上的「...](10_lossless_compression_limit_and_two_optima.md) | 📚 [返回 26 篇总目录](README.md) | ➡️ 下一篇：[第 12 篇 · 超算与科学计算：无原生 FP64 的 AI 芯片...](12_hpc_super_fp64_and_fp128.md)
<!-- SERIES_NAV_END -->

---

过去四十年，所有做网络传输的工程师都逃不开一个残酷的二选一：**要么选 TCP，要么选 UDP**。

* **选 TCP**：保证 100% 一字节不差，但只要网络抖一下丢 1 个包，**队头阻塞（Head-of-Line Blocking）+ 至少 1 个 RTT 重传 + 拥塞窗口减半**，整条流瞬间卡死；
* **选 UDP**：绝不卡顿、绝不重传，但只要丢的那个包正好砸在传统 IEEE-754 浮点数的**指数位**上，解出来的数值当场炸成 **`NaN` 或 $`10^{+38}`$**——大模型推理直接崩盘，3D/VR 画面瞬间黑屏撕裂！

很多人曾纳闷：**“传输层本来就是比特级的输入输出，为什么前人做不到‘既像 UDP 一样 0 卡顿、又像 TCP 一样网络好时逐比特无损、丢包时还能优雅降精度绝不炸 `NaN`’？”**

答案其实藏在**数据表示层与传输层的历史割裂**里——今天这篇，我们就把列式 `INT4` 比特平面与 **PET（优先级编码传输）+ Dual-Queue（双队列）** 结合的网络协议，拿来和 **TCP / UDP** 逐项硬核对标！

---

## 一、为什么传统 TCP 和 UDP 都解不开这个死结？

**因为传统网络协议把数据当成一条“人人平等的瞎子字节流（`byte[0..N]`）”！**

在行主序 IEEE-754 格式下，每个浮点数的 `[符号 | 指数 | 尾数]` 混焊在一起切进网络包里：
* 网卡和交换机根本不知道哪个字节是决定生死的**最高位指数**，哪个字节是无关痛痒的**第 7 位小数尾数**；
* 所以 **TCP** 只能当“强迫症保安”：哪怕丢的只是第 7 位微弱小数，也要拦停后面 100 个已经到达的包，死等重传；
* 而 **UDP** 只能当“甩手掌柜”：丢了就丢了，结果一不小心把关键指数位丢没了，整个张量瞬间中毒报废。

---

## 二、我们的解法：“两支车队运同一张张量”——`Bit-Plane PET + Dual-Queue`

一旦数据被旋转 90° 切成**列式平衡 `INT4` 比特平面（`P0, P1, P2`）**，传输层瞬间睁开了眼睛！因为每个字节的“含金量”天然按楼层分得一清二楚：
* **`P0`（主平面 + 共享指数）**：只占 1/3 到 1/4 体积，却承载了 **>94% 的主体信号骨架**（误差严格 $`\le 1/16`$ ）；
* **`P1 / P2`（精修平面）**：承载越来越细的尾数细节，收齐了就能**逐比特 100% 无损还原**，丢了也绝对不会炸 `NaN`！

基于这种天然分层，我们的 **Bit-Plane PET + DualQ 协议**（开源实现见 `allint4/systems/bitplane_pet_comm.py`）把一条拥堵的高速公路改造成 **双车道 + 纠删码保护**：

### 1. `Q0` 严格高优车道（Strict Priority）：`P0` 骨架 + `GF(256)` 柯西 MDS 纠删码
* 共享指数与 `P0` 主平面坐进交换机的 **`Q0` 严格高优队列**；
* 并且用 **`GF(256)` 系统柯西 MDS 纠删码**（多项式 `0x11D`）打上少量前向纠错校验包；
* **效果**：单块 MDS 码条在 35% 擦除下可实现 `0` 比特错误数学精确还原；在连续突发丢包的 400 帧无线链路（**30% 突发丢包**）下，接收端**0 重传、0 RTT 等待**，将黑屏率压低至仅 **`1.25%`（5/400 帧，95% CI `[0.54%, 2.89%]`）**，相对近等冗余的分层等保护方案（Layered EEP，`23.25%`；PET `242` 包 vs Layered/Matched EEP `243` 包）点估计比值低 **`18.6×`**（35% 丢包下为 `3.5%`，20% 丢包下为 `0.0%`）——无队头阻塞，且恢复帧绝无 `NaN`！

### 2. `Q1` 拾荒低优车道（Scavenger Queue）：`P1 / P2` 精修平面，拥塞直接泄洪！
* `P1`、`P2` 精修平面坐进 **`Q1` 拾荒队列**（只在 `Q0` 没包时才占用剩余带宽，绝不抢 `Q0` 一微秒）；
* **网络畅通时**：`Q0 + Q1` 全部顺畅抵达 → 接收端自动合并成 **8-bit / 12-bit 乃至逐比特 100% 无损的精确张量**（拥有 TCP 的精确度！）；
* **网络突发拥塞或丢包时**：交换机直接优先丢弃 `Q1` 的精修包来泄洪——接收端不请求重传，直接拿完好无损的 `P0` 骨架继续推进下一帧/下一层计算！

### 3. 地板钳位因果超时器（`CausalTailFloorTimer`）
光有双队列还不够——如果网络中途突发 ECN 减速或尾部连续丢包，接收端怎么判断“该收手用现有精度开算，还是再等几微秒把 `P1` 收齐”？
* 我们引入了带尾地板保护的 **地板钳位 EWMA 因果计时器**，既防止网络小抖动时过早截断精修层，又确保在恶劣丢包下严格守住实时延迟死线。

---

## 三、一张表彻底看懂：TCP vs UDP vs `Bit-Plane PET (DualQ)`

| 对比维度 | 传统 **TCP** | 传统 **UDP** | **列式 `INT4` Bit-Plane PET (DualQ)** |
|---|---|---|---|
| **比特看待方式** | 瞎子字节流（所有 bit 同等重要） | 瞎子数据包（丢哪个全凭运气） | **精度感知分层**（`Q0` 保 `P0` 骨架，`Q1` 运 `P1/P2` 精修） |
| **丢包处理机制** | 死等重传（`≥ 1 RTT`）+ 队头阻塞 | 直接丢弃，不管后果 | **`Q0` 靠 `GF(256)` 前向免重传还原；`Q1` 拥塞时直接优雅放弃** |
| **丢指数位风险** | 靠重传兜底，但整条流卡死 | **直接炸 `NaN` / $`10^{38}`$ / 黑屏！** | **0 `NaN` 风险**（共享指数受 `Q0 + GF(256)` 严格护航） |
| **30% 突发丢包表现** | 吞吐暴跌、延迟飙升 `10×–20×` | 画面撕裂黑屏 / 模型输出乱码 | **VR 400 帧实测黑屏仅 `1.25%`（5/400 帧，95% CI `[0.54%, 2.89%]`），相对近等冗余分层 EEP（`23.25%`，242 vs 243 包）点估计比值低 `18.6×`**（35% 丢包 `3.5%`；20% 丢包 `0.0%`） |
| **网络畅通时精度** | 100% 逐比特无损 | 丢 1 包就残缺 | **`Q0 + Q1` 收齐即 100% 逐比特无损（`BIT_DIFF = 0`）** |
| **拥塞控制友好度** | 丢包触发剧烈降速 | 容易把网络打死 | **`Q1` 天然充当拥塞泄洪阀**，绝不阻塞 `Q0` 关键路径 |
| **冷启动 / 流式加载** | 必须全量收完才能开始 | 缺头少尾没法起 | **先收 `P0` 线速传输字节缩减 `3.879×`（线性层）/ `3.034×`（全模型），`P1/P2` 后台无损补齐**（注：未融合重建下实测 E2E TTFT 为 `0.943×` netregime / `0.266×` NVLink） |

---

## 四、实测战果与必须讲透的“诚实边界”

### 仓库内置可复现的实测表现
1. **无线高丢包实时空间流（`BitPlane-VR`，`vr_benchmarks.json`）**：在 **30% 突发无线丢包（400 帧）** 下，配合 `GF(256)` PET 封包，黑屏率仅 **`1.25%`（5/400 帧，95% CI `[0.54%, 2.89%]`）**，相对近等冗余分层等保护（Layered EEP，`23.25%`；PET `242` 包 vs Layered/Matched EEP `243` 包）点估计比值直降 **`18.6×`**（在 35% 突发丢包下为 **`3.5%`** vs Layered EEP `40.5%`，20% 丢包下为 `0.0%`）；
2. **拥塞感知渐进式 Checkpoint 流（`bitplane_comm.py`）**：大模型权重按 `P0 → P1 → P2` 渐进流式传输，实现 **线性层 `3.879×` / 全模型 `3.034×` 线速字节缩减**（合并广播实测 `3.881×` netregime / `3.814×` NVLink；传输模型预测 `3.88×`）。**诚实区分 E2E TTFT**：在 `Qwen3-4B` 真机端到端实测（`exp6_v2_qwen_netregime.json` / `_nvlink.json`）中，计入 252 层权重重建（`128 ms`）与推理后的实测 E2E TTFT 为 **`200.56 vs 189.17 ms`（`0.943×`，netregime）** 及 **`156.40 vs 41.56 ms`（`0.266×`，NVLink）**——主机/解包开销在当前未融合实现中仍占主导，不可将线速传输缩减直接等同于实测 E2E TTFT 提速；
3. **100 Gbps ToR 双队列仿真（`bitplane_pet_comm.py`）**：在 512 KiB 交换机缓存、Gilbert-Elliott 突发丢包与非平稳流量激增下，严格验证了 `Q0/Q1` 零比特误差纠删恢复与比 Single-FIFO 压倒性的尾延迟优势。

### 坦诚边界（绝不拿它去瞎替代所有 TCP！）
* **TCP 依然绝对占优的场景**：传输**银行转账报文、代码源码、压缩包、加密密文**，或者运行在**丢包率 $`< 10^{-6}`$ 的超稳有线数据中心内网**——前者的每个比特都同等致命（根本不存在“粗骨架+精修尾数”），后者几乎不丢包（打 `GF(256)` 纠删冗余反而是白白浪费带宽）；
* **`Bit-Plane PET (DualQ)` 最具结构性优势的适用场景**：**本身具有数值连续性、且网络存在突发丢包/拥塞抖动的场景**——包括 **无线 VR/XR 渲染流、3D 高斯泼溅（3DGS）渐进加载、跨地域/弱网边缘大模型协同推理、以及多机大集群拥塞态权重/梯度流式同步**！

---

## 30 秒本地跑通 `GF(256)` 纠删码与 DualQ 仿真

无需 GPU 或专用网卡，在本地笔记本直接运行零依赖仿真即可亲自验证：

```bash
git clone https://github.com/z2512690268/allint4_kit.git
cd allint4_kit
python3 allint4/systems/bitplane_pet_comm.py
```

* **论文（arXiv:2612.34098）**：https://arxiv.org/abs/2612.34098
* **开源仓库**：https://github.com/z2512690268/allint4_kit
* **浏览器在线演示**：https://z2512690268.github.io/allint4-live-demo/

<!-- SERIES_FOOTER_START -->
---

⬅️ 上一篇：[第 10 篇 · 大模型如何无损压缩到理论极限？看懂压缩曲线上的「...](10_lossless_compression_limit_and_two_optima.md) | 📚 [返回 26 篇总目录](README.md) | ➡️ 下一篇：[第 12 篇 · 超算与科学计算：无原生 FP64 的 AI 芯片...](12_hpc_super_fp64_and_fp128.md)
<!-- SERIES_FOOTER_END -->
