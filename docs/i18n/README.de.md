# AllINT4 Kit (Deutsch · Verständlicher Leitfaden aus ersten Prinzipien)

[![8-Page Kernel PDF](https://img.shields.io/badge/Kernel_Paper-8_Pages_PDF-1f6feb)](../paper/AllINT4_Three_Term_Law_8Page.pdf)
[![4-Page Brief EN](https://img.shields.io/badge/Accessible_Brief-4_Pages_EN-0f766e)](../paper/AllINT4_First_Principles_Brief_EN.pdf)
[![4-Page Brief ZH](https://img.shields.io/badge/中文简报-4_Pages_ZH-0f766e)](../paper/AllINT4_First_Principles_Brief_ZH.pdf)
[![HF Dataset](https://img.shields.io/badge/HF_Dataset-216_JSONs-ffd21e)](https://huggingface.co/datasets/GUNK123/allint4-archive)
[![arXiv](https://img.shields.io/badge/arXiv-2612.34098-b31b1b)](https://arxiv.org/abs/2612.34098)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](../../LICENSE)

[简体中文](../../README.md) | [English](README.en.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | **Deutsch**

Ausgehend von **zwei rein ganzzahligen Rechenaxiomen** leiten wir ein **Drei-Terme-Hauptgesetz ohne freie Anpassungsparameter** her, aus dem ein einziger Baum für 7nm-RTL-Chips, LLM-Inferenz, HPC, Netzwerke, Vektordatenbanken, Betriebssysteme, Programmiersprachen, Kryptographie (ZKML/FHE) und 3D/XR wächst—mit ausführbarem Code und `216` SHA-256-verifizierten Roh-JSONs (auch auf [Hugging Face Datasets](https://huggingface.co/datasets/GUNK123/allint4-archive)).

![AllINT4 First-Principles Full-Stack Derivation Tree](../assets/AllINT4_First_Principles_Tree_Poster_EN.png)

> **Schnelleinstieg in 3 Schritten:**
> 1. 4-Seiten-Kurzüberblick: [4-Seiten-Brief (EN)](../paper/AllINT4_First_Principles_Brief_EN.pdf) · [Leicht verständliche 3-teilige Herleitung (EN)](../tree/en/README.md) · [8-Seiten-Kernpapier](../paper/AllINT4_Three_Term_Law_8Page.pdf)
> 2. 6-Sekunden-CPU-Prüfung: `python3 benchmarks/reproduce_three_term_law.py` (nur `numpy` + `torch`, ohne GPU und externe Daten)
> 3. Vollständiges Archiv (`216` JSONs): [data/archive/](../../data/archive/README.md) · [Hugging Face Dataset](https://huggingface.co/datasets/GUNK123/allint4-archive)

---

## 1. Einfach erklärt: zwei Axiome trennen Rechendrift und Genauigkeit

IEEE-754-Gleitkommazahlen vermischen zwei Grundprobleme: ① Addition ist nicht assoziativ $`(a \oplus b) \oplus c \neq a \oplus (b \oplus c)`$ , sodass Batchgröße, Parallelität oder Hardware die Ergebnisse zufällig verschieben; ② zeilenweises Packen kettet die Speicherbandbreite an eine einzige feste Bitbreite.

AllINT4 trennt zuerst **Reihenfolge-Drift (Modus 1)** von **Darstellungsfehler (Modus 2)**:

- **Axiom I (Modus 1 · Exakte assoziative `Q32`-Akkumulation)**: Exakte `int32`-Skalarprodukte werden über reine Zweierpotenzen `E8M0` ( $`2^e`$ ) per Bitshift auf ein gemeinsames `Q32`-Festkommagitter (`int64`) ausgerichtet und erst ganz am Ende einmal gerundet. 70B-Replay (80 Schichten) über Batches, `TP=1,2,4` und CPU–GPU: **`0` Bytes Drift**, `19/19` RTL- und `29/29` Yosys-SAT-Beweise → $`\overline{\mathrm{KL}}_{\mathrm{compute}} \equiv 0`$ .
- **Axiom II (Modus 2 · Lückenlose Basis-16-Bitebenen + $`H_{128}`$ )**: Blöcke von 128 Werten werden mit der reinen $`\pm 1`$-Walsh-Hadamard-Rotation $`H_{128}`$ geglättet (Ausreißer-Spitzen in 125B um `125.5×` gedrückt) und spaltenweise in 4-Bit-Ebenen zerlegt (oben vorzeichenbehaftet `[-8,7]`, Verfeinerung vorzeichenlos `[0,15]`). Zwei Ebenen decken alle $`16^2=256`$ Ganzzahlen **lückenlos** ab, und 128 Werte belegen genau 64 Bytes (1 Cache-Zeile) für $O(1)$-Präzisionswechsel ohne Kopieren. `FP4_E2M1` hingegen verschwendet `-0` (nur 15 Werte) und lässt nach dem Schubfachprinzip $`15^2=225<256`$ bei 2 Ebenen mindestens `77` INT8-Werte unerreichbar.

---

## 2. Der Stamm: Das Drei-Terme-Hauptgesetz (null freie Parameter)

Aus Quantisierungsvarianz $`C_{\mathrm{fmt}}2^{-2b}`$ , AM–GM-Ungleichung (Fisher-*Water-Filling*) und Entscheidungsgrenzen-Dichte (Antwortwechsel nahe der Grenze skalieren mit $`\overline{\mathrm{KL}}^{1/2}`$ ) folgt exakt die minimale mittlere Bitbreite $`\bar{b}^*(M,\epsilon)`$ für eine Fehlentscheidungs-Wechselrate $`\le \epsilon`$:

```math
\bar{b}^*(M,\epsilon) = \underbrace{\frac{1}{2}\log_2 C_{\mathrm{fmt}}}_{\text{Term 1: Mikro-Format}} + \underbrace{\frac{1}{2}\log_2\!\big(N\widetilde{\lambda}(M)\big)}_{\text{Term 2: Fisher Water-Filling}} + \underbrace{\log_2\!\left(\frac{\kappa_{\mathrm{corr}}(M)}{\epsilon}\right)}_{\text{Term 3: Grenzgeometrie}}
```

- **Term 1 (Format-Phasenübergang)**: Bei glattem $S=1$ liegt `FP4` um `0.8–3.3 dB` vorn (offen dokumentiert). Ab $S=2$ oder bei rotierten Ausreißern gewinnt lückenloses `INT4` **`10/10`** (`+4.8–12.3 dB` vor `FP4`).
- **Term 2 (Fisher Water-Filling)**: Empfindliche Schichten erhalten mehr Bits; das arithmetische Mittel $`\bar{\lambda}`$ sinkt auf das geometrische Mittel $`\widetilde{\lambda}`$. Auf 6 offenen LLMs × 14.042 MMLU-Fragen (exakter Diagonal-Fisher auf H20) erreicht die parameterfreie Vorhersage $`R^2_{\mathrm{e2e}}=\mathbf{0.9862\text{--}0.9975}`$ (4/6 Modelle), senkt KL bei $`\rho=0.70`$ um **`4.74×–21.96×`** (`Qwen2.5-7B` ohne signifikanten Verlust bereits bei **`5.93b`**, $p=0.566$ ).
- **Term 3 (Grenzwechsel-Gesetz)**: `0.1%` Gesamtverlust kann `5%–15%` gekippte Einzelfragen verbergen. Über 6 LLMs × `674.016` MMLU-Auswertungen erfüllen **`6/6` exakt $`\overline{\mathrm{KL}}^{1/2}`$** ( $`R^2_{\log}=0.9971\text{--}0.9997`$ ): von $`T_1`$ auf $`T_2`$ fällt KL um `76.9×` und die Wechselrate um **`8.77× = √76.9×`**.

---

## 3. Über 10 Informatik-Disziplinen aus demselben Stamm

| Hauptast | Disziplinen | Zentrale Nachweise (`[Silicon]` echt / `[Synth]` 7nm-Synthese / `[Formal]` Beweise) |
| :--- | :--- | :--- |
| **A. Progressive Bandbreite** | LLM-Serving · KV-Cache · Netzwerke/RDMA · Vektor-DB (ANN) · 3DGS/VR | `[Silicon]` H20 `1.40×–1.96×`, VRAM bis `-62.3%`; KV `89.1M` Zeilen fehlerfrei; RDMA All-to-All `1.68×`; ANN `30M` Schrankentests ohne Fehlverwurf (`5.35×–7.35×` auf GIST-1M); 3DGS 2,1M Splats `7.47×` weniger VRAM, VR `6.5×` weniger Bandbreite. |
| **B. Deterministische Systeme** | OS/VMM/Audit · Programmiersprachen (Typen) · Kryptographie ZKML/FHE | `[Silicon][Formal]` 4×H20 Kaltstart-TTFT `5.91×–7.36×`, CUDA VMM gibt `49.6%–66.3%` HBM frei, CPU==GPU `0` Bytes Audit-Drift; Typprüfer `105K` Tests (`5.788` Überläufe statisch abgefangen); ZKML BN254 senkt R1CS-Constraints um **`6.00×`** und Plonkish-Tabellen um **`52.2×`**. |
| **C. Ein Primitiv für alle Präzisionen** | 7nm-RTL-Architektur · Hochleistungsrechnen HPC (FP64/FP128) | `[Synth][Silicon]` 7nm `rtl_ucmc_npu` Fläche `-14.24%`, Takt `1.685×`, Energie-Break-Even $`\rho^*\ge 97.3\%`$ (Gattersynthese, kein Tape-out); Beschleuniger ohne FP64 erreicht `1.753 TFLOPS` Staged FP64 (`0` Bitfehler bei $S=12$ ) und `SHA-256`-Identität zu H20 bei PDEs. |
| **D. Grenzen & Zero-Float-Training** | MMLU/GSM8K · Optimierer `OrthFisherE8M0` | `[Silicon]` Exakte GSM8K-Antwortketten `T1 0% → T2 34.1% / 27.9%`; 64-Karten-Training 125B `196K` spart **`699 GB`** über 25 Schritte (BF16 bricht bei Schritt 3 mit OOM ab). |

---

## 4. Ehrliche Grenzen und Negativergebnisse

1. **Einzel-Slice `T1` ist NICHT verlustfrei** (`-0.86 bis -6.72 pp` auf MMLU, `-1.74 bis -1.90 pp` auf GSM8K), und bei glattem $S=1$ liegt `FP4` vorn.
2. **McNemar $p>0.05$ ist keine strenge statistische Äquivalenz (TOST)**; bedingungslos gilt nur $`b^*_{\mathrm{acc}} \le b^*_{\mathrm{flip}}`$ .
3. **Heutige Standard-GPUs**: Ohne native Multi-Slice-INT4-Tensor-Cores gibt es noch keinen Netto-Durchsatzgewinn im 125B-Training (Speicher-Machbarkeit), und Hopper `27B c=32` dicht liegt bei `0.81×`.
4. **7nm-Einzel-MAC-Energie**: 4×INT4 für 8-Bit (`61.53 fJ`) kostet `+0.93 fJ` mehr als natives INT8 (`60.60 fJ`); der Gewinn entsteht durch die Mischung $`\rho<97.3\%`$ sowie Bandbreiten-/Flächenersparnis.
5. **Transparente Korrektur von v1**: Der Zirkelschluss zu $B=4$ in der frühen Version v1 wurde formell zurückgezogen ([docs/paper/archive/README.md](../paper/archive/README.md)).

---

## 5. Reproduktion in 6 Sekunden

```bash
git clone https://github.com/z2512690268/allint4_kit.git
cd allint4_kit
python3 benchmarks/reproduce_three_term_law.py   # 6 s auf CPU (ohne GPU/externe Daten)
python3 data/archive/query_archive.py --verify   # Prüft SHA-256 aller 216 JSONs
```

Autoren: Keyao Zhang\*, Gemini Neon High\* (\*Geteilte Erstautorenschaft) · [MIT License](../../LICENSE)
