# 高阶几何与智能物理：高中生也能看懂的科普系列

> **本系列的写作原则**：只讲能用高中数学（勾股定理、余弦定理、对数、指数、概率直觉）讲明白的**真实物理图景**；严格区分“**数学上严格证明出来的定理**”与“**实验观测到但需要外部公理的经验规律**”，绝不为了显得宏大而把两件来源不同的事硬掰在一起。

## 统一推荐阅读顺序（按第一性原理因果链，从根到叶）

本仓库有两类科普文档——请按**严密逻辑顺序（5 步完整链）**阅读，而不要按开发历史倒序跳读：

| 逻辑顺序 | 文档 | 层级定位 | 核心回答 |
| :---: | :--- | :--- | :--- |
| **第 1 步** | [`docs/tree/01`：从两条算术公理到三项主方程](../tree/01_L0_to_L1_arithmetic_to_master_law.md) | Layer 0 → Layer 1（一阶微风） | `Q32` 如何清掉浮点漂移？无洞 `INT4` 凭什么在 2 片压倒 `FP4`？弱微扰三项主方程如何用高中代数推出？ |
| **第 2 步** | **[本系列 第 1 篇：从平地到地球仪——强扰动下的几何恒等式](./01_spherical_geometry_and_high_order_perturbation.md)** | Layer 1 的边界 | 强 4-bit 下第一篇真实测到了哪些偏差？球面余弦定理、KL=耗散功、翻转率上限这三条精确恒等式能说明什么、**不能**说明什么？（含审计后的纠正：预归一化残差流、`78.87%` 不是普适临界点、恒等式不等于预测） |
| **第 3 步** | **[本系列 第 2 篇：智能密度反幂律能推出来吗？](./02_intelligence_density_and_honest_boundaries.md)** | 边界划分 | 用原始数据重算 [第 23 篇](../articles/23_intelligence_density_and_shannon_fact_ceiling.md) 的 $N^{-0.893}$：高 $R^2$ 主要来自除以 $N$（得分本身 $R^2=0.52$）。五条压缩路线中哪些测过、哪些只是假说；MoE 外存的修正口径与延迟代价。 |
| **第 4 步** | [`docs/tree/02`：从主方程到四大系统主枝](../tree/02_L1_to_L2_master_law_to_four_branches.md) | Layer 1 → Layer 2 | 同一个数学树干如何自然分叉出“渐进带宽、确定性系统、单一原语合成、翻转边界”四大工程主枝？ |
| **第 5 步** | [`docs/tree/03`：从四大主枝到 10+ 计算机独立学科](../tree/03_L2_to_L3_four_branches_to_cs_fields.md) | Layer 2 → Layer 3 | 大模型推理、网络 RDMA、数据库 ANN、操作系统、编程语言、密码学 ZKML、图形学 3DGS/XR、芯片 RTL 与超算 HPC 如何共享同一根树干？ |

> **与旧版 27 篇专栏（[`docs/articles/`](../articles/README.md)）的关系**：`docs/articles/` 是按研发时间线沉淀的 **27 篇深度工程专题**（如第 23 篇专门讲 `S9` 智能密度反幂律，第 21/27 篇在后期才补齐底层证明）；**首次入门建议按上面 5 步因果链顺序阅读**，再按兴趣查阅 `docs/articles/` 中的对应专题深挖代码与真机细节。

## 配套原始证明论文与复现代码

- **第一篇（原文保留不动，一阶弱微扰主定理）**：[`docs/paper/AllINT4_Three_Term_Law_8Page.pdf`](../paper/AllINT4_Three_Term_Law_8Page.pdf)
- **第二篇（配套论文修订版 2，审计后重写）**：[`docs/paper/AllINT4_All_Order_Spherical_Law_6Page.pdf`](../paper/AllINT4_All_Order_Spherical_Law_6Page.pdf)（第 5 节列出相对修订版 1 的全部勘误）· 审计记录：[`docs/audit/AUDIT_PAPER2_20261225.md`](../audit/AUDIT_PAPER2_20261225.md)
- **零依赖验证代码与 H20 Triton 核**：[`allint4/inference/moe_bitplane_l3.py`](../../allint4/inference/moe_bitplane_l3.py) · [`tests/test_moe_bitplane_l3.py`](../../tests/test_moe_bitplane_l3.py)
