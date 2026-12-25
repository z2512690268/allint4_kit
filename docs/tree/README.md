# 第一性原理推导树 · 层级跃迁讲解目录

仓库内每一层自身已经有完整的定理证明、代码与 `216` 份原始实验 JSON。本目录专门补齐**层与层之间的桥梁**——用高中生能直接看懂的直观算术和生活类比，讲清楚“为什么上一层必然推出下一层”，而不是生硬拼凑：

| 跃迁环节 | 讲解文档 | 回答的核心问题 |
| :--- | :--- | :--- |
| **Layer 0 → Layer 1** | [01：从两条算术公理到三项主方程](01_L0_to_L1_arithmetic_to_master_law.md) | 为什么先用 `Q32` 清掉计算漂移？为什么无洞 `INT4` 能拼 8 位而 `FP4` 不行？三项主方程里的每一项是怎么用高中代数（均值不等式 + 考试及格线）推出来的？ |
| **Layer 1 → Layer 1+（延伸）** | [高阶几何与智能物理科普系列（2 篇）](../science/README.md) | 强 4-bit 与剪枝下第一篇省略了哪 4 个边界条件、造成哪 4 类错误？球面勾股定理、$(1-\gamma)^{-2}$ 放大器、非平衡耗散功与经验智能密度反幂律的真实边界是什么？ |
| **Layer 1 → Layer 2** | [02：从三项主方程到四大系统主枝](02_L1_to_L2_master_law_to_four_branches.md) | 同一个三项公式，为什么自然长出“渐进带宽、确定性系统、单一原语合成、翻转边界”四大工程机制，而不是拍脑袋发明四个功能？ |
| **Layer 2 → Layer 3** | [03：从四大系统主枝到计算机各独立学科](03_L2_to_L3_four_branches_to_cs_fields.md) | 为什么大模型推理、网络 RDMA、数据库 ANN、操作系统、编程语言、密码学 ZKML、图形学 3DGS/XR、芯片 RTL 与超算 HPC，底层其实都在复用同一根树干？ |

返回入口：[仓库首页 README](../../README.md) · [第一篇 8 页内核论文 PDF](../paper/AllINT4_Three_Term_Law_8Page.pdf) · [第二篇 6 页全阶证明论文 PDF](../paper/AllINT4_All_Order_Spherical_Law_6Page.pdf) · [216 份原始数据归档](../../data/archive/README.md)

- **English Version**: [Plain-Language Cross-Layer Derivation Guides (EN, 3 Parts)](en/README.md)
