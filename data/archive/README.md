# AllINT4 全栈原始实验数据归档库（216 份脱敏 JSON · 15 大领域随时可查）

> [⬅️ 返回仓库首页](../../README.md) · [📊 全栈统一数据总账（可读版）](../../docs/MASTER_DATA_LEDGER.md) · [🗺️ V2 全栈闭环路线图](../../docs/roadmap/V2_CLOSED_LOOP_ARCHITECTURE.md)

本目录入库归档了 `AllINT4` 全栈 **15 大领域共 `216` 份原始实测 / 综合 / 对抗校验 JSON 数据文件**（全部经自动化隐私脱敏与 `SHA-256` 双向清单校验，零内部绝对路径/IP 泄露），供研究者、工程师与审稿人随时检索核验。

---

## 一、1 秒命令行检索（零依赖 Python 3）

```bash
# 查看 15 大领域文件数与体量总览
python3 data/archive/query_archive.py --summary

# 双向核验 MANIFEST.json 与全库 210 份 JSON（完整性、字节数、SHA-256 及零绝对路径）
python3 data/archive/query_archive.py --verify

# 按领域列出全部原始 JSON 文件（含大小、SHA-256 与顶层字段）
python3 data/archive/query_archive.py --domain 06_production
python3 data/archive/query_archive.py --domain 14_mmlu
python3 data/archive/query_archive.py --domain 15_mmlu

# 全库全文检索任意实测数字、定理名或模型名
python3 data/archive/query_archive.py --search "5.1036"
python3 data/archive/query_archive.py --search "1338.7"
python3 data/archive/query_archive.py --search "0.4086"

# 查看单份原始 JSON 完整内容
python3 data/archive/query_archive.py --show 06_production_serving_and_dom_accel/03_prod_349task_high_concurrency_summary.json
python3 data/archive/query_archive.py --show 15_mmlu_bstar_pareto_and_gsm8k/Llama-3.1-8B-Instruct_pareto_act.json
```

---

## 二、15 大归档分卷索引（完整清单见 [MANIFEST.json](MANIFEST.json)）

| 分卷目录 | 收录内容与核心亮点 |
| :--- | :--- |
| **`01_kv_cache_and_mckp/`** | 因果在线 KV Cache、89.1M 真实注意力行 `Theorem U8-Row`、`Theorem U7-MCKP` 实测（`Qwen3-4B` / `Llama-3.1-8B`） |
| **`02_networking_and_rdma/`** | `BitPlane-PET` 突发丢包、`GF(256)` 柯西 MDS、DualQ、RDMA 与零反量化集合通信实测 |
| **`03_hpc_super_fp64_fp128/`** | 某国产芯片 & H20 `Super-FP64 / FP128` 实测、百万未知数 PDE、`Theorem U3-RMT` Matrix Bernstein 对抗实验 |
| **`04_architecture_rtl_and_simplex/`** | ASAP7 7nm & Nangate 45nm RTL 综合全单形相图、`Theorem 1B` 波峰因子 H20 实测、`BitPlane-DMA` 与 `rtl_ucmc_npu` 零浮点芯片综合数据 |
| **`05_unified_training_and_196k/`** | 统一低比特训练消融 + **64× 某国产芯片 125B 完整 `196K CP=16 GBS=128` 25 步完整曲线 vs BF16 Step 3 OOM 悬崖**（[`64gpu_196k_cp16_25steps_curve.json`](05_unified_training_and_196k/64gpu_196k_cp16_25steps_curve.json)） |
| **`06_production_serving_and_dom_accel/`** | 裸机 512-bit SIMD 大一统核（`1.05–1.66 TB/s` + `CUDAGraph`）+ **8 卡 125B 高并发 `c=32` 349 题基准 6 列总表原始汇总**（[`03_prod_349task_high_concurrency_summary.json`](06_production_serving_and_dom_accel/03_prod_349task_high_concurrency_summary.json)） |
| **`07_vector_db_ann/`** | `BitPlane-ANN` GIST-1M & `Qwen3-4B` C++ SIMD 零误杀向量检索原始数据 |
| **`08_os_storage_vmm_audit/`** | `BitPlane-Store` 4× H20 `O_DIRECT` 冷启、CUDA VMM 弹性回收与 `Q32` 四维零漂移审计数据 |
| **`09_cryptography_zkml_fhe/`** | `ZeroFloat-ZKML` BN254 R1CS / Plonkish / FHE 深度与约束实测数据 |
| **`10_programming_languages_types/`** | `BitPlane-Type` `105,000` 次对抗校验与最小切片合成原始数据 |
| **`11_3d_graphics_3dgs/`** | `BitPlane-3DGS` 210 万高斯图元 H20 实测与 `Crest-Gated RHT-128` 数据 |
| **`12_virtual_reality_xr/`** | `BitPlane-VR` 眼动双目注视点 120 Hz、30% 丢包与 `Q32` 万帧物理零漂移数据 |
| **`13_intelligence_density_and_zero_train/`** | `Theorem S9` 智能密度经验反幂律：全 16 审计模型（`0.8B–358B`，AllINT4 $`\gamma=0.8929, R^2=0.9831`$ / 基线 $`\gamma=0.7852, R^2=0.9449`$ ）与 14 款 H20 子集（`0.8B–35B`，AllINT4 $`\gamma=0.8874, R^2=0.9629`$ / 基线 $`\gamma=0.8932, R^2=0.9301`$ ）+ `Lab J v2`（`1.53M` OOD 比特）+ `Theorem S10` 零训练结构吸收（`Qwen3-8B` `cosine=1.000000`）与 `UCMC-CleanEngine` 实测 JSON |
| **`14_mmlu_14042_intelligence_lossless/`** | 6 模型（`Qwen3.5-0.8B`、`Qwen3-4B-Instruct-2507`、`Qwen3.5-4B`、`Qwen2.5-7B-Instruct`、`Qwen3-8B`、`Llama-3.1-8B-Instruct`）全集 14,042 题 MMLU 配对盲测：BF16 vs 单切片 `T1` vs 双切片 `T2`（含 McNemar 检验、95% Bootstrap CI、翻转率与 $`\overline{\mathrm{KL}}_{\mathrm{ABCD}}`$ ） |
| **`15_mmlu_bstar_pareto_and_gsm8k/`** | 同 6 模型全集 14,042 题 MMLU 7 档连续混合比例 $`\rho \in \{0.0, 0.10, 0.20, 0.35, 0.50, 0.70, 1.00\}`$ 双路线 Pareto 扫描（`act_weighted` + **精确对角 Fisher 注水** `*_fisher_pareto.json`，合计 `1.26M` 次评测，留出集零参数 $`R^2_{\mathrm{e2e}}=0.986\text{--}0.9975`$ 、 $`\rho=0.70`$ 降 KL `4.74×–21.96×`）+ 2 模型（`Qwen2.5-7B-Instruct`、`Qwen3-4B-Instruct-2507`）完整 1,319 题 GSM8K 4 臂配对生成评测 |
