# AllINT4 Kit (Español · Guía Accesible de Primeros Principios)

[![8-Page Kernel PDF](https://img.shields.io/badge/Kernel_Paper-8_Pages_PDF-1f6feb)](../paper/AllINT4_Three_Term_Law_8Page.pdf)
[![4-Page Brief EN](https://img.shields.io/badge/Accessible_Brief-4_Pages_EN-0f766e)](../paper/AllINT4_First_Principles_Brief_EN.pdf)
[![4-Page Brief ZH](https://img.shields.io/badge/中文简报-4_Pages_ZH-0f766e)](../paper/AllINT4_First_Principles_Brief_ZH.pdf)
[![HF Dataset](https://img.shields.io/badge/HF_Dataset-216_JSONs-ffd21e)](https://huggingface.co/datasets/GUNK123/allint4-archive)
[![arXiv](https://img.shields.io/badge/arXiv-2612.34098-b31b1b)](https://arxiv.org/abs/2612.34098)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](../../LICENSE)

[简体中文](../../README.md) | [English](README.en.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | **Español** | [Français](README.fr.md) | [Deutsch](README.de.md)

Partiendo de **dos axiomas de aritmética entera pura**, derivamos una **Ley Maestra de Tres Términos sin parámetros ajustados** y construimos un único árbol que crece hacia chips RTL, inferencia de LLMs, supercomputación HPC, redes, bases de datos vectoriales, sistemas operativos, lenguajes de programación, criptografía (ZKML/FHE) y 3D/XR—respaldado por código ejecutable y `216` archivos JSON verificados con SHA-256 (también disponibles en [Hugging Face Datasets](https://huggingface.co/datasets/GUNK123/allint4-archive)).

![AllINT4 First-Principles Full-Stack Derivation Tree](../assets/AllINT4_First_Principles_Tree_Poster_EN.png)

> **Cómo empezar en 3 pasos:**
> 1. Resumen accesible de 4 páginas: [Brief de 4 páginas (EN)](../paper/AllINT4_First_Principles_Brief_EN.pdf) · [Guías paso a paso nivel bachillerato (EN)](../tree/en/README.md) · [Artículo núcleo de 8 páginas](../paper/AllINT4_Three_Term_Law_8Page.pdf)
> 2. Verificación independiente en CPU (6 segundos): `python3 benchmarks/reproduce_three_term_law.py` (solo `numpy` + `torch`, sin GPU ni datasets externos)
> 3. Archivo completo de `216` JSON: [data/archive/](../../data/archive/README.md) · [Hugging Face Dataset](https://huggingface.co/datasets/GUNK123/allint4-archive)

---

## 1. La idea en lenguaje llano: dos axiomas que separan los problemas

El punto flotante IEEE-754 mezcla dos fallos de raíz: ① la suma no es asociativa $`(a \oplus b) \oplus c \neq a \oplus (b \oplus c)`$ , así que cambiar el tamaño de lote, el paralelismo o la GPU altera los resultados al azar; ② el empaquetado por filas ata el ancho de banda de memoria a una sola precisión fija.

AllINT4 separa primero la **deriva de cálculo (Modo 1)** del **error de precisión (Modo 2)**:

- **Axioma I (Modo 1 · Acumulación asociativa exacta `Q32`)**: productos punto exactos en `int32`, alineados solo mediante desplazamientos de potencia de dos `E8M0` ( $`2^e`$ ) sobre una malla fija `Q32` (`int64`) con un único redondeo final. Reproducción en 70B (80 capas) entre lotes, `TP=1,2,4` y CPU–GPU: **`0` bytes de deriva**, con `19/19` RTL y `29/29` pruebas formales Yosys SAT, logrando $`\overline{\mathrm{KL}}_{\mathrm{compute}} \equiv 0`$ .
- **Axioma II (Modo 2 · Planos de bits base-16 sin huecos + $`H_{128}`$ )**: cada bloque de 128 valores pasa por la rotación Walsh-Hadamard $`H_{128}`$ (solo $`\pm 1`$, reduciendo crestas `125.5×` en 125B) y se divide en planos columnares de 4 bits (`[-8,7]` arriba, `[0,15]` en refinamiento). Dos planos cubren los $`16^2=256`$ enteros **sin un solo hueco**, y 128 valores ocupan exactamente 64 bytes (1 línea de caché) para ajustar precisión en $O(1)$ sin copiar memoria. En cambio, `FP4_E2M1` desperdicia `-0` (solo 15 valores únicos), y por el principio del palomar $`15^2=225<256`$ deja al menos `77` enteros INT8 inalcanzables en 2 planos.

---

## 2. El tronco: Ley Maestra de Tres Términos (cero parámetros libres)

Combinando la varianza de cuantización $`C_{\mathrm{fmt}}2^{-2b}`$ , la desigualdad media aritmética–geométrica (asignación Fisher *water-filling*) y la densidad en la frontera de decisión (las respuestas que cambian cerca del umbral crecen como $`\overline{\mathrm{KL}}^{1/2}`$ ), obtenemos el mínimo ancho de bits promedio $`\bar{b}^*(M,\epsilon)`$ para mantener los cambios por ejemplo por debajo de $`\epsilon`$:

```math
\bar{b}^*(M,\epsilon) = \underbrace{\frac{1}{2}\log_2 C_{\mathrm{fmt}}}_{\text{Término 1: Formato micro}} + \underbrace{\frac{1}{2}\log_2\!\big(N\widetilde{\lambda}(M)\big)}_{\text{Término 2: Fisher Water-Filling}} + \underbrace{\log_2\!\left(\frac{\kappa_{\mathrm{corr}}(M)}{\epsilon}\right)}_{\text{Término 3: Geometría de frontera}}
```

- **Término 1 (transición de formato)**: en 1 plano suave ( $S=1$ ), `FP4` gana `0.8–3.3 dB` (divulgado con transparencia). Al subir a $S=2$ o valores atípicos rotados, `INT4` sin huecos gana **`10/10`** (`+4.8–12.3 dB` sobre `FP4`).
- **Término 2 (Fisher Water-Filling)**: dar más bits a las capas sensibles reemplaza la media aritmética $`\bar{\lambda}`$ por la geométrica $`\widetilde{\lambda}`$. En 6 LLMs × 14,042 preguntas MMLU (Fisher diagonal exacto en H20), la predicción sin parámetros alcanza $`R^2_{\mathrm{e2e}}=\mathbf{0.9862\text{--}0.9975}`$ (4/6 modelos), reduciendo KL **`4.74×–21.96×`** en $`\rho=0.70`$ (`Qwen2.5-7B` sin caída significativa ya en **`5.93b`**, $p=0.566$ ).
- **Término 3 (ley de cambios de decisión)**: una caída global de `0.1%` puede ocultar `5%–15%` de respuestas invertidas. En 6 LLMs × `674,016` evaluaciones MMLU, **`6/6` siguen $`\overline{\mathrm{KL}}^{1/2}`$** ( $`R^2_{\log}=0.9971\text{--}0.9997`$ ): de $`T_1`$ a $`T_2`$, la KL cae `76.9×` y los cambios caen exactamente **`8.77× = √76.9×`**.

---

## 3. Cómo brotan más de 10 disciplinas informáticas del mismo tronco

| Rama | Disciplinas | Evidencia clave (`[Silicon]` hardware real / `[Synth]` síntesis 7nm / `[Formal]` pruebas) |
| :--- | :--- | :--- |
| **A. Ancho de banda progresivo** | Inferencia LLM · KV Cache · Redes/RDMA · Búsqueda vectorial ANN · 3DGS/VR | `[Silicon]` H20 `1.40×–1.96×`, VRAM hasta `-62.3%`; KV `89.1M` filas con 0 fallos; RDMA All-to-All `1.68×`; ANN `30M` podas sin falsos descartes (`5.35×–7.35×` en GIST-1M); 3DGS 2.1M gaussianas `7.47×` menos VRAM y VR `6.5×` menos ancho de banda. |
| **B. Sistemas deterministas** | OS/VMM/Auditoría · Lenguajes de programación · Criptografía ZKML/FHE | `[Silicon][Formal]` Arranque en frío 4×H20 `5.91×–7.36×`, CUDA VMM recupera `49.6%–66.3%` HBM, auditoría CPU==GPU `0` bytes; verificador de tipos `105K` pruebas (0 escapes, `5,788` desbordamientos bloqueados); ZKML BN254 reduce restricciones R1CS **`6.00×`** y tablas Plonkish **`52.2×`**. |
| **C. Una sola primitiva multiprecisión** | Arquitectura RTL 7nm · Supercomputación HPC (FP64/FP128) | `[Synth][Silicon]` `rtl_ucmc_npu` 7nm área `-14.24%`, reloj `1.685×`, punto de equilibrio energético $`\rho^*\ge 97.3\%`$ (síntesis, pre-fabricación); acelerador sin FP64 logra `1.753 TFLOPS` Staged FP64 (`0` error bit a bit en $S=12$ ) y `SHA-256` idéntico a H20 en PDEs. |
| **D. Límites y entrenamiento sin flotantes** | MMLU/GSM8K · Optimizador `OrthFisherE8M0` | `[Silicon]` Coincidencia exacta de cadena GSM8K `T1 0% → T2 34.1% / 27.9%`; entrenamiento 125B `196K` en 64 tarjetas ahorra **`699 GB`** y completa 25 pasos (BF16 falla por OOM en el paso 3). |

---

## 4. Límites honestos y resultados negativos

1. **Un solo plano `T1` NO es sin pérdidas** (cae `0.86–6.72 pp` en MMLU y `1.74–1.90 pp` en GSM8K), y en $S=1$ suave `FP4` supera a `INT4`.
2. **McNemar $p>0.05$ no equivale a equivalencia estadística estricta (TOST)**; solo $`b^*_{\mathrm{acc}} \le b^*_{\mathrm{flip}}`$ vale incondicionalmente.
3. **GPUs comerciales actuales**: sin Tensor Cores nativos INT4 multipaso, el entrenamiento 125B no tiene aceleración neta de rendimiento (valida viabilidad de memoria) y Hopper `27B c=32` denso rinde `0.81×`.
4. **Energía por MAC en 7nm**: 4×INT4 para 8-bit (`61.53 fJ`) cuesta `+0.93 fJ` más que INT8 nativo (`60.60 fJ`); la ganancia proviene de la mezcla $`\rho<97.3\%`$ y el ahorro de área/ancho de banda.
5. **Retractación transparente de v1**: la afirmación circular sobre $B=4$ de la versión inicial v1 fue retirada formalmente ([docs/paper/archive/README.md](../paper/archive/README.md)).

---

## 5. Reproducción en 6 segundos

```bash
git clone https://github.com/z2512690268/allint4_kit.git
cd allint4_kit
python3 benchmarks/reproduce_three_term_law.py   # 6 s en CPU (sin GPU ni datos externos)
python3 data/archive/query_archive.py --verify   # Verifica SHA-256 de los 216 JSON
```

Autores: Keyao Zhang\*, Gemini Neon High\* (\*Co-primeros autores) · [MIT License](../../LICENSE)
