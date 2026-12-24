# AllINT4 Kit（日本語・第一原理ガイド）

[![8-Page Kernel PDF](https://img.shields.io/badge/Kernel_Paper-8_Pages_PDF-1f6feb)](../paper/AllINT4_Three_Term_Law_8Page.pdf)
[![4-Page Brief EN](https://img.shields.io/badge/Accessible_Brief-4_Pages_EN-0f766e)](../paper/AllINT4_First_Principles_Brief_EN.pdf)
[![4-Page Brief ZH](https://img.shields.io/badge/中文简报-4_Pages_ZH-0f766e)](../paper/AllINT4_First_Principles_Brief_ZH.pdf)
[![HF Dataset](https://img.shields.io/badge/HF_Dataset-216_JSONs-ffd21e)](https://huggingface.co/datasets/GUNK123/allint4-archive)
[![arXiv](https://img.shields.io/badge/arXiv-2612.34098-b31b1b)](https://arxiv.org/abs/2612.34098)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](../../LICENSE)

[简体中文](../../README.md) | [English](README.en.md) | **日本語** | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md)

**2つの純粋な整数算術公理**から、フィットパラメータゼロの**3項第一原理主方程式**を導出し、チップ RTL・LLM 推論・HPC・ネットワーク・ベクトル DB・OS・プログラミング言語・暗号（ZKML/FHE）・3D/XR まで一貫して展開する研究コードと `216` 件の SHA-256 検証済み生データ（[Hugging Face Datasets](https://huggingface.co/datasets/GUNK123/allint4-archive) でも公開）。

![AllINT4 First-Principles Full-Stack Derivation Tree](../assets/AllINT4_First_Principles_Tree_Poster_EN.png)

> **はじめての方へ（3ステップで確認）：**
> 1. 4ページの要点ブリーフ：[英文 4 ページ簡報](../paper/AllINT4_First_Principles_Brief_EN.pdf) · [高校生でも読める3部構成ガイド（英語）](../tree/en/README.md) · [8ページ本論文 PDF](../paper/AllINT4_Three_Term_Law_8Page.pdf)
> 2. 6秒 CPU 検証：`python3 benchmarks/reproduce_three_term_law.py`（`numpy` + `torch` のみ、GPU 不要・外部データ不要）
> 3. 全 `216` 件の生データ：[data/archive/](../../data/archive/README.md) · [Hugging Face Dataset](https://huggingface.co/datasets/GUNK123/allint4-archive)

---

## 1. ひと目でわかる仕組み：なぜ 2 つの公理からすべてが導かれるのか

従来の浮動小数点計算（IEEE-754）は2つの問題を絡めています。① 足し算の結合法則 $`(a \oplus b) \oplus c \neq a \oplus (b \oplus c)`$ が成り立たず、バッチ数や並列度・ハードウェアが変わるだけで出力がランダムにずれる。② 行優先パックのため、メモリ帯域が1つのビット幅に固定されてしまう。

AllINT4 はまず **計算順序ドリフト（Mode 1）** と **表現ビット幅誤差（Mode 2）** を完全に分離します。

- **公理 I（Mode 1 · `Q32` 厳密結合加算）**：ブロック内 `int32` 内積を 2 のべき乗スケール `E8M0`（ $`2^e`$ ）の純シフトだけで統一 `Q32` 固定小数点（`int64`）へ整列し、末尾で1回だけ丸めます。80 層 70B モデルのバッチ／`TP=1,2,4`／CPU-GPU 再実行で **`0` バイトドリフト**、`19/19` RTL・`29/29` Yosys SAT 証明を通過し、計算起因の KL 発散を恒等的にゼロ（ $`\overline{\mathrm{KL}}_{\mathrm{compute}} \equiv 0`$ ）にします。
- **公理 II（Mode 2 · 穴なし16進ビットプレーン + $`H_{128}`$ ）**：128 要素を $`\pm 1`$ のみの Walsh-Hadamard 回転 $`H_{128}`$ で外れ値スパイクを抑え（125B で極差 `125.5×` 圧縮）、上位符号付き `[-8,7]` と下位符号なし `[0,15]` の4ビット列プレーンに分割します。2枚で全 $`16^2=256`$ 整数を**穴なく**表現でき、128 要素＝64 バイト（ちょうど1キャッシュライン）で $O(1)$ ゼロコピー精度切替が可能です。一方 `FP4_E2M1` は `-0` の無駄で 15 値しかなく、鳩の巣原理により $`15^2=225<256`$ で 2 枚合成時に最低 `77` 個の INT8 整数が欠落します。

---

## 2. 主幹：3項第一原理主方程式（フィットパラメータ 0）

「サンプル単位の回答反転率 $`F_{\mathrm{corr}}`$ を $`\epsilon`$ 以下に抑えるために必要な最小平均ビット幅 $`\bar{b}^*(M,\epsilon)`$ はいくつか？」を、量子化分散 $`C_{\mathrm{fmt}} 2^{-2b}`$ ・相加相乗平均による Fisher 注水（KKT）・決定境界密度（合格ライン付近の反転幅 $`\propto \overline{\mathrm{KL}}^{1/2}`$ ）から一意に解くと次式が得られます：

```math
\bar{b}^*(M,\epsilon) = \underbrace{\frac{1}{2}\log_2 C_{\mathrm{fmt}}}_{\text{Term 1：ミクロ符号化効率}} + \underbrace{\frac{1}{2}\log_2\!\big(N\widetilde{\lambda}(M)\big)}_{\text{Term 2：メゾ Fisher 注水}} + \underbrace{\log_2\!\left(\frac{\kappa_{\mathrm{corr}}(M)}{\epsilon}\right)}_{\text{Term 3：マクロ決定境界幾何}}
```

- **Term 1（フォーマット相転移）**：滑らかな 1 スライス（ $S=1$ ）では非一様 `FP4` が `0.8–3.3 dB` 優位（隠さず開示）。しかし 2 スライス（ $S=2$ ）や回転外れ値では `FP4` が $`15^2<256`$ の壁に当たり、穴なし `INT4` が **`10/10` 全勝**（対 `FP4` **`+4.8–12.3 dB`**）。
- **Term 2（Fisher 注水）**：全層一律ではなく感度 $`\lambda_\ell`$ に応じて配分することで、算術平均 $`\bar{\lambda}`$ を幾何平均 $`\widetilde{\lambda}`$ へ圧縮。6 款の公開 LLM × 全 14,042 問 MMLU（H20 厳密対角 Fisher）ではホールドアウト 0 パラメータ予測 $`R^2_{\mathrm{e2e}} = \mathbf{0.9862\text{--}0.9975}`$（4/6 モデル）、 $`\rho=0.70`$ で KL を **`4.74×–21.96×`** 削減し、`Qwen2.5-7B` は **`5.93b`**（ $p=0.566$ ）で有意差なしに到達。
- **Term 3（境界反転則）**：全体の正答率が `0.1%` しか動かなくても、境界付近では `5%–15%` の問題が裏返ります。6 モデル × `674,016` 回 MMLU 評価で **`6/6` が $`\overline{\mathrm{KL}}^{1/2}`$ に一致**（ $`R^2_{\log}=0.9971\text{--}0.9997`$ ）、 $`T_1\to T_2`$ で KL `76.9×` 減に対し反転率 **`8.77× = √76.9×`** 減。

---

## 3. 10 以上の独立したコンピュータ科学分野への展開

| 主枝 | 対応分野 | 主な実測・形式検証結果（`[Silicon]` 実機 / `[Synth]` 7nm 合成 / `[Formal]` 証明） |
| :--- | :--- | :--- |
| **A. 漸進帯域幅**（Mode 2 + Term 2） | LLM 推論・KV Cache・ネットワーク/RDMA・ベクトル検索 ANN・3DGS/VR | `[Silicon]` H20 推論 `1.40×–1.96×`・VRAM 最大 `-62.3%`；KV `89.1M` 行 0 違反；RDMA All-to-All `1.68×`；ANN `3,000万` 回枝刈り 0 誤除外・GIST-1M `5.35×–7.35×`；3DGS 210万点 VRAM `7.47×` 削減・VR 帯域 `6.5×` 削減。 |
| **B. 決定論システム**（Mode 1 `Q32`） | OS/VMM/監査・プログラミング言語（型検査）・暗号 ZKML/FHE | `[Silicon][Formal]` 4×H20 コールド起動 TTFT `5.91×–7.36×`、CUDA VMM `49.6%–66.3%` 回収、CPU==GPU 0 バイト差；型検査 `10.5万` 回 0 違反・`5,788` 件のオーバーフローを静的検出；BN254 ZKML で R1CS 制約 **`6.00×`** 削減・Plonkish テーブル **`52.2×`** 縮小。 |
| **C. 単一プリミティブ多精度**（Eq. 3） | 7nm チップ RTL・スーパーコンピューティング（HPC FP64/FP128） | `[Synth][Silicon]` 7nm `rtl_ucmc_npu` 面積 `-14.24%`・クロック `1.685×`・混合損益分岐 $`\rho^* \ge 97.3\%`$ （門レベル合成、未テープアウト）；FP64 非搭載チップで真 FP64 `1.753 TFLOPS` Staged（ $S=12$ で逐ビット 0 差）・H20 との PDE 計算 `SHA-256` 完全一致。 |
| **D. 知能限界とゼロ浮動学習** | MMLU/GSM8K・ゼロ浮動最適化器（`OrthFisherE8M0`） | `[Silicon]` GSM8K 厳密一致チェーン `T1 0% → T2 34.1% / 27.9%`；64 枚 125B `196K` 学習で **`699 GB`** 節約し 25 ステップ完走（同条件 BF16 は Step 3 で OOM）。 |

---

## 4. 正直な制約・負の結果（境界の明示）

1. **単一スライス `T1` は無損失ではなく、滑らかな $S=1$ では `FP4` が有利**（MMLU `-0.86 ~ -6.72 pp`、GSM8K `-1.74 ~ -1.90 pp`；穴なし `INT4` の構造優位は $S=2$ と回転外れ値）。
2. **McNemar $p>0.05$ は統計的厳密等価（TOST）とは別物**であり、無条件の順序は $`b^*_{\mathrm{acc}} \le b^*_{\mathrm{flip}}`$ のみ。
3. **市販 GPU における制約**：ネイティブ多スライス INT4 Tensor Core がない現行 GPU では 125B 多スライス学習の純スループット加速はなく（メモリ実現性検証）、Hopper `27B c=32` 密推論は `0.81×`。
4. **7nm 単 MAC コスト**：4×INT4 合成 8-bit MAC（`61.53 fJ`）はネイティブ INT8（`60.60 fJ`）より `+0.93 fJ` 高く、システム利益は混合 $`\rho < 97.3\%`$ と帯域・面積共有から得られます。
5. **初期 v1 の撤回**：循環論法を含んでいた旧 v1 の $B=4$ 主張は公式に撤回し、[docs/paper/archive/README.md](../paper/archive/README.md) に訂正記録を残しています。

---

## 5. 6 秒で手元再現

```bash
git clone https://github.com/z2512690268/allint4_kit.git
cd allint4_kit
python3 benchmarks/reproduce_three_term_law.py   # 6 秒 CPU 検証（GPU・外部データ不要）
python3 data/archive/query_archive.py --verify   # 216 件 JSON の SHA-256 検証
```

著者：Keyao Zhang\*、Gemini Neon High\*（\*共同筆頭著者） · [MIT License](../../LICENSE)
