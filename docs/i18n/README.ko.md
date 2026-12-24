# AllINT4 Kit (한국어 · 제1원리 입문 가이드)

[![8-Page Kernel PDF](https://img.shields.io/badge/Kernel_Paper-8_Pages_PDF-1f6feb)](../paper/AllINT4_Three_Term_Law_8Page.pdf)
[![4-Page Brief EN](https://img.shields.io/badge/Accessible_Brief-4_Pages_EN-0f766e)](../paper/AllINT4_First_Principles_Brief_EN.pdf)
[![4-Page Brief ZH](https://img.shields.io/badge/中文简报-4_Pages_ZH-0f766e)](../paper/AllINT4_First_Principles_Brief_ZH.pdf)
[![HF Dataset](https://img.shields.io/badge/HF_Dataset-216_JSONs-ffd21e)](https://huggingface.co/datasets/GUNK123/allint4-archive)
[![arXiv](https://img.shields.io/badge/arXiv-2612.34098-b31b1b)](https://arxiv.org/abs/2612.34098)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](../../LICENSE)

[简体中文](../../README.md) | [English](README.en.md) | [日本語](README.ja.md) | **한국어** | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md)

**두 개의 순수 정수 산술 공리**에서 출발해 피팅 파라미터가 0인 **3항 제1원리 주방정식**을 유도하고, 이를 칩 RTL·LLM 추론·HPC·네트워크·벡터 DB·OS·프로그래밍 언어·암호학(ZKML/FHE)·3D/XR까지 하나의 트리로 확장한 연구 코드와 `216`개 SHA-256 검증 원본 실험 JSON([Hugging Face Datasets](https://huggingface.co/datasets/GUNK123/allint4-archive) 동시 공개).

![AllINT4 First-Principles Full-Stack Derivation Tree](../assets/AllINT4_First_Principles_Tree_Poster_EN.png)

> **빠른 시작 (3단계):**
> 1. 4페이지 요약 브리프: [영문 4페이지 브리프](../paper/AllINT4_First_Principles_Brief_EN.pdf) · [고등학생도 읽는 3부작 해설(영문)](../tree/en/README.md) · [8페이지 핵심 논문 PDF](../paper/AllINT4_Three_Term_Law_8Page.pdf)
> 2. 6초 CPU 단독 검증: `python3 benchmarks/reproduce_three_term_law.py` (`numpy` + `torch`만 필요, GPU·외부 데이터 불필요)
> 3. 원본 데이터 `216`개: [data/archive/](../../data/archive/README.md) · [Hugging Face Dataset](https://huggingface.co/datasets/GUNK123/allint4-archive)

---

## 1. 쉬운 핵심 원리: 두 공리가 어떻게 모든 것을 결정하는가

기존 IEEE-754 부동소수점은 두 문제를 얽어 놓습니다. ① 덧셈 결합법칙 $`(a \oplus b) \oplus c \neq a \oplus (b \oplus c)`$ 이 깨져 배치 크기·병렬도·하드웨어만 바뀌어도 출력이 흔들립니다. ② 행 우선(row-major) 패킹이 메모리 대역폭을 단일 비트폭에 묶어 둡니다.

AllINT4는 **계산 순서 드리프트(Mode 1)**와 **표현 비트폭 오차(Mode 2)**를 완전히 분리합니다:

- **공리 I (Mode 1 · `Q32` 엄밀 결합 누적)**: 블록 내 `int32` 내적을 2의 거듭제곱 스케일 `E8M0`( $`2^e`$ ) 순수 비트 시프트로 공통 `Q32` 고정소수점(`int64`)에 정렬하고 마지막에 단 한 번 반올림합니다. 80층 70B 모델의 배치/`TP=1,2,4`/CPU-GPU 재실행에서 **`0`바이트 드리프트**를 검증하고 `19/19` RTL·`29/29` Yosys SAT 형식 증명을 통과해 $`\overline{\mathrm{KL}}_{\mathrm{compute}} \equiv 0`$ 을 보장합니다.
- **공리 II (Mode 2 · 구멍 없는 16진 비트평면 + $`H_{128}`$ )**: 128개 원소를 $`\pm 1`$ 만 쓰는 Walsh-Hadamard 회전 $`H_{128}`$ 으로 이상치 스파이크를 눌러(125B 48층 극차 `125.5×` 축소) 상위 부호 `[-8,7]` + 하위 무부호 `[0,15]` 4비트 열 평면으로 나눕니다. 2평면으로 전체 $`16^2=256`$ 정수를 **구멍 없이** 덮으며, 128원소 = 64바이트(정확히 1 캐시라인)라 $O(1)$ 제로카피 정밀도 조절이 가능합니다. 반면 `FP4_E2M1`은 `-0` 낭비로 고유값이 15개뿐이어서 비둘기집 원리 $`15^2=225<256`$ 때문에 2슬라이스에서 최소 `77`개 INT8 정수가 영구 누락됩니다.

---

## 2. 줄기: 3항 제1원리 주방정식 (피팅 파라미터 0)

"샘플별 정답 뒤집힘 비율 $`F_{\mathrm{corr}}`$ 을 $`\epsilon`$ 이하로 묶는 데 필요한 최소 평균 비트폭 $`\bar{b}^*(M,\epsilon)`$ 은?"을 양자화 분산 $`C_{\mathrm{fmt}}2^{-2b}`$ · 산술-기하 평균 부등식(Fisher 워터필링) · 결정 경계 밀도(합격선 부근 뒤집힘 $`\propto \overline{\mathrm{KL}}^{1/2}`$ )로 풀면 닫힌 식이 유일하게 도출됩니다:

```math
\bar{b}^*(M,\epsilon) = \underbrace{\frac{1}{2}\log_2 C_{\mathrm{fmt}}}_{\text{Term 1: 미시 포맷 효율}} + \underbrace{\frac{1}{2}\log_2\!\big(N\widetilde{\lambda}(M)\big)}_{\text{Term 2: 중시 Fisher 워터필링}} + \underbrace{\log_2\!\left(\frac{\kappa_{\mathrm{corr}}(M)}{\epsilon}\right)}_{\text{Term 3: 거시 결정 경계 기하}}
```

- **Term 1 (포맷 상전이)**: 매끈한 $S=1$ 분포에서는 비균일 `FP4`가 `0.8–3.3 dB` 앞섭니다(솔직히 공개). 하지만 $S=2$ 나 회전 이상치에서는 `FP4`가 $`15^2<256`$ 벽에 막혀 구멍 없는 `INT4`가 **`10/10` 전승**(`+4.8–12.3 dB`).
- **Term 2 (Fisher 워터필링)**: 민감한 층에 비트를 집중해 산술평균 $`\bar{\lambda}`$ 를 기하평균 $`\widetilde{\lambda}`$ 로 낮춥니다. 6개 공개 LLM × 전체 14,042 MMLU(H20 엄밀 대각 Fisher) 홀드아웃 0-파라미터 예측 $`R^2_{\mathrm{e2e}} = \mathbf{0.9862\text{--}0.9975}`$(4/6 모델), $`\rho=0.70`$ 에서 KL **`4.74×–21.96×`** 절감, `Qwen2.5-7B`는 **`5.93b`**( $p=0.566$ )에서 유의미한 하락 없음 달성.
- **Term 3 (경계 뒤집힘 법칙)**: 전체 정확도가 `0.1%`만 바뀌어도 경계 근처에서는 `5%–15%` 문항의 답이 뒤집힙니다. 6모델 × `674,016`회 MMLU에서 **`6/6` 모두 $`\overline{\mathrm{KL}}^{1/2}`$ 충족**( $`R^2_{\log}=0.9971\text{--}0.9997`$ ), $`T_1\to T_2`$ 시 KL `76.9×` 감소에 맞춰 뒤집힘 **`8.77× = √76.9×`** 감소.

---

## 3. 10개 이상 독립 전산 분야로의 확장

| 주가지 | 전산 분야 | 핵심 검증 증거 (`[Silicon]` 실칩 / `[Synth]` 7nm 합성 / `[Formal]` 증명) |
| :--- | :--- | :--- |
| **A. 점진 대역폭** (Mode 2 + Term 2) | LLM 서빙 · KV Cache · 네트워크/RDMA · 벡터 DB(ANN) · 3DGS/VR | `[Silicon]` H20 서빙 `1.40×–1.96×` · VRAM 최대 `-62.3%`; KV `89.1M` 행 0위반; RDMA All-to-All `1.68×`; ANN `3,000만` 회 가지치기 0오류 · GIST-1M `5.35×–7.35×`; 3DGS 210만 점 VRAM `7.47×` 절감 · VR 대역폭 `6.5×` 절감. |
| **B. 결정론 시스템** (Mode 1 `Q32`) | OS/VMM/감사 · 프로그래밍 언어(타입 검사) · 암호학 ZKML/FHE | `[Silicon][Formal]` 4×H20 콜드스타트 TTFT `5.91×–7.36×`, CUDA VMM `49.6%–66.3%` 회수, CPU==GPU 0바이트 오차; 타입 검사 `10.5만` 회 0위반 · `5,788`건 오버플로 정적 차단; BN254 ZKML R1CS 제약 **`6.00×`** 감소 · Plonkish 테이블 **`52.2×`** 축소. |
| **C. 단일 원시 다정밀도** (Eq. 3) | 7nm 칩 RTL · 슈퍼컴퓨팅(HPC FP64/FP128) | `[Synth][Silicon]` 7nm `rtl_ucmc_npu` 면적 `-14.24%` · 클럭 `1.685×` · 혼합 손익분기 $`\rho^* \ge 97.3\%`$ (게이트 합성, 미테이프아웃); 비-FP64 칩에서 진 FP64 `1.753 TFLOPS` Staged( $S=12$ 비트단위 0오차) · H20과 PDE `SHA-256` 일치. |
| **D. 지능 한계와 제로플로트 학습** | MMLU/GSM8K · 제로플로트 옵티마이저(`OrthFisherE8M0`) | `[Silicon]` GSM8K 완전일치 체인 `T1 0% → T2 34.1% / 27.9%`; 64장 125B `196K` 학습에서 **`699 GB`** 절감하며 25스텝 완주(동일 BF16은 3스텝 OOM). |

---

## 4. 솔직한 한계와 반례

1. **단일 슬라이스 `T1`은 무손실이 아니며, 매끈한 $S=1$ 에서는 `FP4`가 우세합니다** (MMLU `-0.86 ~ -6.72 pp`, GSM8K `-1.74 ~ -1.90 pp`).
2. **McNemar $p>0.05$ 는 엄밀한 통계적 동등성(TOST)을 뜻하지 않으며**, 무조건 성립하는 순서는 $`b^*_{\mathrm{acc}} \le b^*_{\mathrm{flip}}`$ 뿐입니다.
3. **상용 GPU 제약**: 네이티브 다중 슬라이스 INT4 Tensor Core가 없는 현 상용 GPU에서는 125B 학습 순처리량 가속이 없으며(메모리 가능성 검증), Hopper `27B c=32` 밀집 처리량은 `0.81×`입니다.
4. **7nm 단일 MAC 에너지**: 4×INT4 합성 8비트 MAC(`61.53 fJ`)은 네이티브 INT8(`60.60 fJ`)보다 `+0.93 fJ` 높으며, 이득은 혼합 $`\rho<97.3\%`$ 와 대역폭/면적 공유에서 나옵니다.
5. **초기 v1 철회**: 순환 논증이 있던 초기 v1의 $B=4$ 주장은 공식 철회하고 [docs/paper/archive/README.md](../paper/archive/README.md)에 정오표를 영구 보관했습니다.

---

## 5. 6초 로컬 재현

```bash
git clone https://github.com/z2512690268/allint4_kit.git
cd allint4_kit
python3 benchmarks/reproduce_three_term_law.py   # 6초 CPU 검증 (GPU·외부 데이터 불필요)
python3 data/archive/query_archive.py --verify   # 216개 JSON SHA-256 검증
```

저자: Keyao Zhang\*, Gemini Neon High\* (\*공동 제1저자) · [MIT License](../../LICENSE)
