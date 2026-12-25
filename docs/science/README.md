# 高阶几何与智能物理：高中生也能看懂的科普系列

> **本系列的写作原则**：只讲能用高中数学（勾股定理、余弦定理、对数、指数、概率直觉）讲明白的**真实物理图景**；严格区分“**数学上严格证明出来的定理**”与“**实验观测到但需要外部公理的经验规律**”，绝不为了显得宏大而把两件来源不同的事硬掰在一起。

## 统一推荐阅读顺序（按第一性原理因果链，从根到叶）

本仓库有两类科普文档——请按**严密逻辑顺序（5 步完整链）**阅读，而不要按开发历史倒序跳读：

| 逻辑顺序 | 文档 | 层级定位 | 核心回答 |
| :---: | :--- | :--- | :--- |
| **第 1 步** | [`docs/tree/01`：从两条算术公理到三项主方程](../tree/01_L0_to_L1_arithmetic_to_master_law.md) | Layer 0 → Layer 1（一阶微风） | `Q32` 如何清掉浮点漂移？无洞 `INT4` 凭什么在 2 片压倒 `FP4`？弱微扰三项主方程如何用高中代数推出？ |
| **第 2 步** | **[本系列 第 1 篇：从平地到地球仪——高阶扰动的四个物理图景](./01_spherical_geometry_and_high_order_perturbation.md)** | Layer 1 → Layer 1+（全阶狂风） | 第一篇论文省略了哪 4 个边界条件、造成哪 4 类错误？把球面几何、$(1-\gamma)^{-2}$ 放大器、对数失真 $\frac{1}{2}\ln(1+\mathrm{NSR})$、非平衡耗散功 $\kappa_4$（`78.87%` 变号）与 $75\%$ 蒙题天花板放回去后如何精确闭合？ |
| **第 3 步** | **[本系列 第 2 篇：智能密度反幂律能推出来吗？与小核唯一物理通道](./02_intelligence_density_and_honest_boundaries.md)** | 边界划分与智能压缩 | 为什么高阶球面方程**推不出** [第 23 篇](../articles/23_intelligence_density_and_shannon_fact_ceiling.md) 的 $N^{-0.893}$ 经验反幂律？为什么剪枝/折叠会撞墙，而稀疏 MoE 外存 + 列式位平面（$\gamma\equiv 0$）是目前唯一被物理定律放行的无训练小核通道？ |
| **第 4 步** | [`docs/tree/02`：从主方程到四大系统主枝](../tree/02_L1_to_L2_master_law_to_four_branches.md) | Layer 1 → Layer 2 | 同一个数学树干如何自然分叉出“渐进带宽、确定性系统、单一原语合成、翻转边界”四大工程主枝？ |
| **第 5 步** | [`docs/tree/03`：从四大主枝到 10+ 计算机独立学科](../tree/03_L2_to_L3_four_branches_to_cs_fields.md) | Layer 2 → Layer 3 | 大模型推理、网络 RDMA、数据库 ANN、操作系统、编程语言、密码学 ZKML、图形学 3DGS/XR、芯片 RTL 与超算 HPC 如何共享同一根树干？ |

> **与旧版 27 篇专栏（[`docs/articles/`](../articles/README.md)）的关系**：`docs/articles/` 是按研发时间线沉淀的 **27 篇深度工程专题**（如第 23 篇专门讲 `S9` 智能密度反幂律，第 21/27 篇在后期才补齐底层证明）；**首次入门建议按上面 5 步因果链顺序阅读**，再按兴趣查阅 `docs/articles/` 中的对应专题深挖代码与真机细节。

## 配套原始证明论文与复现代码

- **第一篇（原文保留不动，一阶弱微扰主定理）**：[`docs/paper/AllINT4_Three_Term_Law_8Page.pdf`](../paper/AllINT4_Three_Term_Law_8Page.pdf)
- **第二篇（独立新写，指出第一篇 4 个遗漏与错误的全阶精确证明）**：[`docs/paper/AllINT4_All_Order_Spherical_Law_6Page.pdf`](../paper/AllINT4_All_Order_Spherical_Law_6Page.pdf)
- **零依赖验证代码与 H20 Triton 核**：[`allint4/inference/moe_bitplane_l3.py`](../../allint4/inference/moe_bitplane_l3.py) · [`tests/test_moe_bitplane_l3.py`](../../tests/test_moe_bitplane_l3.py)
