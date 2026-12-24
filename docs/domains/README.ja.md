# 🧭 AllINT4 10 領域スペシャリスト総合インデックス

[简体中文](README.md) | [English](README.en.md) | **日本語** | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md)

[← 日本語 README に戻る](../i18n/README.ja.md) · [全 13 領域の実測結果](../RESULTS.md) · [移植ガイド](../PORTING_GUIDE.md)

**1 つの基盤革新**（列方向 Radix-16 `INT4` ビットプレーン + 閉形式 $`\tau^*(K)`$ + 結合律保証 `Q32 int64` + ゼロ FPU ネイティブアーキテクチャ）が、コンピュータサイエンス **10 大領域**の物理限界を同時に打ち破ります。

| # | 専門領域 | 領域別ガイド（2 分で把握） | コード / RTL 入口 | 実証済みインパクト |
| :-: | :--- | :--- | :--- | :--- |
| **01** | **LLM 推論・純粋整数学習・`UCMC-Ω v2`** | [01_llm_inference_and_training.md](01_llm_inference_and_training.md) | [allint4/core/](../../allint4/core/) | `24` 物理エクスポートで `2.48 TB` 削減（`25` モデル推定）；125B SFT `19/19` ステップ損失改善 `-4.9%` かつ高速化；`UCMC-Ω v2` `309M/1B/7B` 勝利 |
| **02** | **HPC・Super-FP64 / FP128 科学計算** | [02_hpc_super_fp64.md](02_hpc_super_fp64.md) | [allint4/hpc/](../../allint4/hpc/) | 非 FP64 チップで **`1.753` staged / `0.025` E2E TFLOPS FP64（staged 比 H20 ネイティブ `2.95×`）**、`N=512` `0`-ULP、H20==某国产芯片 `SHA-256` 完全一致 |
| **03** | **ベクトルデータベース（`BitPlane-ANN`）** | [03_vector_databases.md](03_vector_databases.md) | [bitplane_ann.py](../../allint4/systems/bitplane_ann.py) | `3,000 万` 厳密検証 `0` 取りこぼし（6/6 反例対策）、FP32 Flat 比 **`7.35×`（R1 8T）/ `5.355×`（R3 8T）/ `3.449×`（R3 1T）**、`O(1)` ゼロコピー降格 |
| **04** | **OS・漸進ストレージ・CUDA VMM 監査** | [04_os_storage_and_determinism.md](04_os_storage_and_determinism.md) | [bitplane_store.py](../../allint4/systems/bitplane_store.py) | `O_DIRECT` コールドスタート **`5.91×–7.36×`**、CUDA VMM **`49.6%–66.3%`** 即時解放、`GPU==CPU` `0` ビットドリフト |
| **05** | **ネットワーク・集合通信・耐欠損ストリーム** | [05_networking_and_collectives.md](05_networking_and_collectives.md) | [bitplane_comm.py](../../allint4/systems/bitplane_comm.py) | ゼロ逆量子化 `INT8` All-to-All **`1.68×`**、漸進チェックポイント転送量削減 **`3.879×`**（E2E TTFT `0.943×` / `0.266×`）、`GF(256)` 35% 欠損 `0` 誤り |
| **06** | **計算機アーキテクチャ・ゼロ FPU チップ RTL** | [06_hardware_rtl_and_asic.md](06_hardware_rtl_and_asic.md) | [rtl_ucmc_npu/](../../hardware/rtl_ucmc_npu/) | 18 Verilog モジュール：ゼロ FPU `UCMC-Ω`（**SFU 100% 撤廃、ASAP7 `7.859× TOPS/mm²`、`4.938× TOPS/W`、309M 実負荷 `2.207×`**）、`DMA` `584.7 MHz`（`1.66%`/`1.71%` SRAM） |
| **07** | **3D グラフィックス（`BitPlane-3DGS`）** | [07_3d_graphics_3dgs.md](07_3d_graphics_3dgs.md) | [bitplane_3dgs.py](../../allint4/systems/bitplane_3dgs.py) | H20 GPU 210 万プリミティブで **`7.47×` 総 VRAM 削減（`66.29 MB`；CUDA alloc `65.73 MB` = `7.53×`）**、`314.6M G/s` 復号、`253 µs` `O(1)` LoD |
| **08** | **バーチャルリアリティ（`BitPlane-VR`）** | [08_virtual_reality_xr.md](08_virtual_reality_xr.md) | [bitplane_vr.py](../../allint4/systems/bitplane_vr.py) | 視線追従ステレオ **`6.48×–6.53×`** 削減、H20 210 万図元復号 `p99=7.15 ms`（シミュレーション `0.00%` 超過；未融合 E2E `141.04 ms`）、30% 欠損黒画面 **`1.25%`**（35% は `3.5%`）、`Q32` 同期 **`69.33×`** 削減 |
| **09** | **暗号・ZKML・準同型暗号（`ZeroFloat-ZKML`）** | [09_cryptography_zkml_fhe.md](09_cryptography_zkml_fhe.md) | [zerofloat_zkml.py](../../allint4/systems/zerofloat_zkml.py) | BN254 R1CS/Plonkish：**`0` ビット近似誤差**、アーカイブ R1CS **`6.00×`**（旧構成 `6.35×`）削減、LUT **`52.2×`**（旧 `37.3×`）縮小 |
| **10** | **プログラミング言語・型検証（`BitPlane-Type`）** | [10_programming_languages_verification.md](10_programming_languages_verification.md) | [precision_type_checker.py](../../allint4/systems/precision_type_checker.py) | 依存ビットプレーン型検査器：**`105,000` 敵対検証 `0` 違反**（`5,788` オーバーフロー検出）、MAC **`1.8×–5.3×`** 削減、B&B 最適一致率 **`100%`（`200/200`）** |
