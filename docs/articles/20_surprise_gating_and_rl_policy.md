# 【INT4 统一计算系列 · 第 20 篇】惊奇度门控（O(1) 记忆）与大模型强化学习（RL / GRPO / PPO）策略深度剖析

<!-- SERIES_NAV_START -->
> **📚 [INT4 统一计算 26 篇全集总目录](README.md)** · [论文 arXiv:2612.34098](https://arxiv.org/abs/2612.34098) · [开源仓库](../../README.md) · [在线演示](https://z2512690268.github.io/allint4-live-demo/)  
> **快速跳转**：[第1篇](01_columnar_int4_bitplanes.md) · [第2篇](02_universal_functions_on_int4.md) · [第3篇](03_zero_magic_closed_form_ldexp.md) · [第4篇](04_silicon_1350gbs_and_64gpu_196k.md) · [第5篇](05_qkv_int4_vs_fractional_bits.md) · [第6篇](06_continuous_precision_and_attention_order.md) · [第7篇](07_pure_integer_architecture_and_ablation.md) · [第8篇](08_how_ucmc_omega_was_discovered.md) · [第9篇](09_ucmc_omega_properties_and_scaling.md) · [第10篇](10_lossless_compression_limit_and_two_optima.md) · [第11篇](11_bitplane_networking_vs_tcp_udp.md) · [第12篇](12_hpc_super_fp64_and_fp128.md) · [第13篇](13_vector_database_bitplane_ann.md) · [第14篇](14_3d_graphics_bitplane_3dgs.md) · [第15篇](15_virtual_reality_bitplane_vr.md) · [第16篇](16_cryptography_zerofloat_zkml.md) · [第17篇](17_os_storage_vmm_and_deterministic_audit.md) · [第18篇](18_hardware_rtl_dma_and_precision_types.md) · [第19篇](19_world_models_and_jepa.md) · **第20篇(本篇)** · [第21篇](21_why_int4_beats_fp4_int3_int6_and_fft.md) · [第22篇](22_zero_float_optimizer_and_e8m0_underflow.md) · [第23篇](23_intelligence_density_and_shannon_fact_ceiling.md) · [第24篇](24_zero_training_structural_absorption_and_shared_vocab.md) · [第25篇](25_collectives_rmt_rescue_and_mckp_convex_hull.md) · [第26篇](26_honest_negative_results_and_engineering_boundaries.md)  
> ⬅️ 上一篇：[第 19 篇 · 世界模型（World Models）与 JEPA...](19_world_models_and_jepa.md) | 📚 [返回 26 篇总目录](README.md) | ➡️ 下一篇：[第 21 篇 · 为什么底层最优位宽偏偏是 `INT4`，而不是 ...](21_why_int4_beats_fp4_int3_int6_and_fft.md)
<!-- SERIES_NAV_END -->

---

前面 19 篇讲完了列式 INT4 比特平面的数学底座、裸机算子、原生架构和九大应用领域。今天我们把最后两块极其关键、却极少有人从底层数值视角讲透的拼图补齐：

1. **惊奇度门控（Surprise Gating）与无损进位降级**：大模型面对 100 万字超长对话时，怎么像人脑一样“死守关键事实、优雅淡忘废话”，把 KV 显存锁死在恒定几十 MB？
2. **强化学习（RL / PPO / GRPO）策略的底层数值解剖**：为什么 DeepSeek-R1 范式下的长思考 RL 经常在跑了几十步后突然崩溃，而列式 INT4 + `Q32` 确定性 + 零浮点优化器刚好精准打中了 RL 的三大死穴？

---

## 一、惊奇度门控（Surprise Gating）：别再粗暴“删词”，而是按信息量分 4 档优雅降级！

传统长上下文 KV Cache 压缩方法（如 Sliding Window 滑窗、H2O 注意力淘汰）都有一个致命缺陷——**非黑即白的“删/留二选一”**：
* **滑窗（Sliding Window）**：超出最近 4K 词一律直接砍掉 → 开头交代的核心前提瞬间失忆；
* **按最近注意力分淘汰（H2O）**：以为“刚才没被关注到的词以后就没用” → 在写长代码或“大海捞针”时，第 500 个词定义的变量到了第 30,000 个词才第一次被调用，早就被 H2O 误删了！

### 1. 什么是「惊奇度（Surprise）」？（大白话）
信息论里有一个极其符合人脑直觉的指标——**惊奇度（预测残差 / 局部熵突变）**：
* 看到“今天天气真不错，接下来我们继续……”——模型闭着眼都能猜出下一个词，**预测残差几乎为 0（低惊奇度）**，这种客套废话根本不配长期霸占 16-bit 黄金显存；
* 看到“核验密码是 `739284`”或代码里突然抛出一个反直觉的边界条件——模型完全猜不到，**预测残差瞬间飙升（高惊奇度）**，这就是必须死守的关键记忆锚点！

### 2. 逐比特无损进位降级（`Carry-Propagating Multi-Slice Downgrade`）
有了惊奇度评分，配合我们的列式 `INT4` 比特平面（`allint4/systems/kv_carry_evict.py`），系统不再粗暴“删除 Token”，而是让每个 Token 的精度深度在 **`S ∈ {4, 3, 2, 1, 0}`** 之间平滑滑落：
* **高惊奇度关键锚点**：死守满精度多平面（`P0 + P1 + P2`）；
* **中等惊奇度上下文**：通过**带精确进位传播的逐比特降级**（开源仓已穷举验证全部 `57,345` 种初始编码 × 全部 `8` 条单调降级路径 = **`458,760` 次检验 `0` 比特误差**！），`O(1)` 释放尾部低位平面、保留 `P0` 4-bit 骨架——语义轮廓一字不丢；
* **极低惊奇度背景废话**：零拷贝冷归档（Cold Archive），连热显存都不占！

### 3. 真机实测战果（含模型范围与负结果披露）
* 在 **`Qwen3-8B`**（`ucmc_clean_engine_qwen3_8b.json`）与 **`Llama-3.1-8B-Instruct`**（`ucmc_clean_engine_llama3p1_8b.json`）上，`4K / 16K / 32K` NIAH（大海捞针）长程测试均实现 **`3 / 3` 全部精准命中**；
* KV Cache 显存恒定锁死在 **`45.84 MB`（`Qwen3-8B`） / `40.75 MB`（`Llama-3.1-8B`）**——节省倍数随上下文线性放大：**`Qwen3-8B` 在 `4K / 16K / 32K` 分别省 `11.8× / 47.4× / 94.9×`**（`Llama-3.1-8B` 为 `11.2× / 44.9× / 89.8×`），也就是说 **`89.8× – 94.9×` 对应的是 `32K` 长上下文档位**！
* **诚实披露负结果**：同一套固定边界 `UCMC-CleanEngine` 在 **`Qwen2.5-7B-Instruct`（`ucmc_clean_engine_qwen2p5_7b.json`）上 `4K / 16K / 32K` NIAH 全部失败（`0 / 3`）**（尽管 KV 同样压缩到 `17.83 MB`，省 `11.8× / 47.4× / 94.9×`）——说明对强偏置/敏感模型不能盲目套用固定层边界，必须开启 Fisher 引导的 `S2` 保护。

---

## 二、大模型强化学习（RL / PPO / GRPO）策略的三大底层死穴与纯 INT4 破局

今天最前沿的大模型能力跃迁（如长思考推理模型与复杂 Agent），核心引擎已经从纯 SFT 转向了 **大规模在线强化学习（GRPO / PPO）**。

每一轮 RL 迭代都包含四个紧密咬合的环节：
```text
① Rollout（推理引擎采样 8~64 条 32K 长思考轨迹）
   ↓
② Reward（沙箱/代码/数学验证打分）
   ↓
③ Policy Update（Actor + Reference 计算 KL 惩罚、重要性采样比 ρ_t 并更新梯度）
   ↓
④ Weight Refit（把更新后的权重广播回推理引擎，进入下一轮！）
```

一线 RL 团队几乎每天都在被这 4 个环节里的 **3 个致命死穴** 折磨，而我们的列式 INT4 技术栈恰好逐个精准命中：

### 死穴 1：Rollout 采样吃掉 **70% – 85%** 的总训练时间 + 高并发显存墙！
在 GRPO 里，一道题往往要并发采样 `16` 到 `64` 条长达几万 Token 的完整思考链——RL 集群里绝大部分 GPU 时间全耗在 **Rollout 推理生成**上，且长轨迹瞬间撑爆 KV Cache 显存。
* **我们的破局**：全栈 `AllINT4` 高并发服务（权重 4-bit + `Auto-MCKP` 边界层保护 + 裸机 `1.35–1.66 TB/s` 解包核 + 惊奇度/列式弹性 KV 池）直接把单机可承载并发数推高，高并发吞吐实测 **`1.40× – 1.96×`**，直接压缩 RL 总周期里最肥的那 80% 耗时！

### 死穴 2（最隐蔽的杀手）：Rollout 与 Training 之间的「Off-Policy 数值策略漂移」！
这是很多 RL 团队踩过最痛的坑：**为了让 Rollout 跑得快，推理端开了有损量化（如 FP8/W4A8），而训练端 Actor 跑的是 BF16 FSDP2！**
* 结果呢？生成轨迹的策略 $`\pi_{\text{rollout}}`$ 和算梯度的策略 $`\pi_{\text{train}}`$ 存在**底层数值偏差**！
* 单步看 logit 差只有 `0.02`，但连乘过一条 **32,000 Token 的长思考链** 后，重要性采样比（Importance Sampling Ratio） $`\rho_t = \frac{\pi_{\text{train}}(a_t|s_t)}{\pi_{\text{rollout}}(a_t|s_t)}`$ 就会剧烈抖动甚至爆炸，导致 PPO/GRPO 裁切失控、KL 惩罚失真、**Reward 曲线跑着跑着突然断崖崩盘！**
* **我们的三层根治方案**：
  1. **训推同源纯 INT4（Train-Infer Co-Representation）**：训练端（`Arm D` 纯 INT4 前向 + $`H_{128}`$ ）与推理端跑在同一套 INT4 数值表示上，从源头抹平 $`\pi_{\text{train}}`$ 与 $`\pi_{\text{rollout}}`$ 的表示鸿沟；
  2. **`Q32 int64` 逐比特零漂移对齐**：在计算敏感的 Reference KL 散度与重要性比率时，精确 `int64` 累加实现 `B / TP / DP` 四维 **`0.000000e+00` 漂移**，彻底消灭浮点归约顺序不同制造的“虚假 KL 噪声”；
  3. **列式 `P0` 极速权重热同步（Weight Refit）**：每步训练完往推理节点同步权重时，只需广播 **`P0`（4-bit 主平面）**，结合我们的免反量化集合通信（`INT8` EP All-to-All 实测提速 `1.68×`）与无溢出 `E8M0` / `P0` 渐进流（线性层线速流量缩减 `3.879×`），把跨机 Refit 同步线速流量直降近 **4×**（注：端到端热同步收益需配合设备端融合解包核以消除主机/重建开销）！

### 死穴 3：RL 多模型同驻的显存地狱（Actor + Reference + Optimizer + 196K 长轨迹）
RL 训练端比普通 SFT 狠得多——显存里要同时塞下 **Actor 权重 + Reference 参考策略权重 + 优化器状态 + 超长上下文激活**！
* **我们的实机铁证**：
  * **零浮点 `OrthFisherE8M0` 优化器**（状态压 **`3.94×`**，64 卡 125B 完整 `196K` 实测单卡直省 **`10.92 GB`**、全集群净省 **`699 GB`**，直接冲穿 BF16 的 Step 3 OOM 悬崖！）；
  * **Reference 策略天生只做前向（不存梯度、不更新）**，直接全量常驻列式 `P0` INT4（显存再砍 `3.5×`！），彻底解放超长思考链的 Batch Size 与上下文上限！

---

## 三、坦诚边界（绝不混淆“已验真积木”与“待跑全闭环”）

* **已逐项真机/穷举验真的核心模块**：
  * 惊奇度冷归档 + 逐比特进位降级（`458,760` 次检验 `0` 比特误差；`Qwen3-8B` & `Llama-3.1-8B` `4K/16K/32K` NIAH `3/3` 全过、KV 恒定 `40.75–45.84 MB` [`32K` 省 `89.8×–94.9×`]；同时诚实披露 `Qwen2.5-7B-Instruct` 同配置下 NIAH 为 `0/3` 负结果）；
  * 64 卡 125B `196K` 纯 INT4 + 零浮点优化器训练（省 `699 GB` 显存、冲穿 BF16 OOM 悬崖且 LM Loss 步步更低）；
  * 高并发 `AllINT4` 线上推理服务与 `Q32` 四维零漂移引擎。
* **尚待完成的端到端闭环**：**在千亿级模型上跑通几百步完整的“全栈纯 INT4 在线 GRPO 强化学习（Rollout + Ref + Actor + 4-bit Refit）”与全 BF16 RL 的端到端 Reward 曲线严格 A/B 对照**，是把上述四大已验真积木拧成一股绳的下一阶段重点工程里程碑！

---

## 30 秒本地验真 `458,760` 次零误差进位降级

```bash
git clone https://github.com/z2512690268/allint4_kit.git
cd allint4_kit
python3 allint4/systems/kv_carry_evict.py
```

* **论文（arXiv:2612.34098）**：https://arxiv.org/abs/2612.34098
* **全栈开源仓库**：https://github.com/z2512690268/allint4_kit
* **浏览器在线演示**：https://z2512690268.github.io/allint4-live-demo/

<!-- SERIES_FOOTER_START -->
---

⬅️ 上一篇：[第 19 篇 · 世界模型（World Models）与 JEPA...](19_world_models_and_jepa.md) | 📚 [返回 26 篇总目录](README.md) | ➡️ 下一篇：[第 21 篇 · 为什么底层最优位宽偏偏是 `INT4`，而不是 ...](21_why_int4_beats_fp4_int3_int6_and_fft.md)
<!-- SERIES_FOOTER_END -->
