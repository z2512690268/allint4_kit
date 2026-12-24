# AllINT4 Kit (Français · Guide Accessible des Premiers Principes)

[![8-Page Kernel PDF](https://img.shields.io/badge/Kernel_Paper-8_Pages_PDF-1f6feb)](../paper/AllINT4_Three_Term_Law_8Page.pdf)
[![4-Page Brief EN](https://img.shields.io/badge/Accessible_Brief-4_Pages_EN-0f766e)](../paper/AllINT4_First_Principles_Brief_EN.pdf)
[![4-Page Brief ZH](https://img.shields.io/badge/中文简报-4_Pages_ZH-0f766e)](../paper/AllINT4_First_Principles_Brief_ZH.pdf)
[![HF Dataset](https://img.shields.io/badge/HF_Dataset-216_JSONs-ffd21e)](https://huggingface.co/datasets/GUNK123/allint4-archive)
[![arXiv](https://img.shields.io/badge/arXiv-2612.34098-b31b1b)](https://arxiv.org/abs/2612.34098)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](../../LICENSE)

[简体中文](../../README.md) | [English](README.en.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | [Español](README.es.md) | **Français** | [Deutsch](README.de.md)

À partir de **deux axiomes d'arithmétique entière pure**, nous démontrons une **Loi Maîtresse à Trois Termes sans paramètre ajusté** qui se déploie naturellement en un seul arbre vers le matériel RTL, l'inférence LLM, le calcul HPC, les réseaux, les bases vectorielles, les OS, les langages, la cryptographie (ZKML/FHE) et la 3D/XR—avec code exécutable et `216` archives JSON vérifiées par SHA-256 (également sur [Hugging Face Datasets](https://huggingface.co/datasets/GUNK123/allint4-archive)).

![AllINT4 First-Principles Full-Stack Derivation Tree](../assets/AllINT4_First_Principles_Tree_Poster_EN.png)

> **Démarrer en 3 étapes :**
> 1. Synthèse accessible en 4 pages : [Brief 4 pages (EN)](../paper/AllINT4_First_Principles_Brief_EN.pdf) · [Guides vulgarisés niveau lycée (EN)](../tree/en/README.md) · [Article noyau 8 pages](../paper/AllINT4_Three_Term_Law_8Page.pdf)
> 2. Vérification CPU en 6 secondes : `python3 benchmarks/reproduce_three_term_law.py` (`numpy` + `torch` uniquement, sans GPU ni jeu de données externe)
> 3. Archive complète (`216` JSON) : [data/archive/](../../data/archive/README.md) · [Hugging Face Dataset](https://huggingface.co/datasets/GUNK123/allint4-archive)

---

## 1. En termes simples : deux axiomes pour démêler le calcul et la précision

La virgule flottante IEEE-754 mélange deux problèmes fondamentaux : ① l'addition n'est pas associative $`(a \oplus b) \oplus c \neq a \oplus (b \oplus c)`$ , si bien que changer la taille de lot, le parallélisme ou le matériel fait dériver les résultats ; ② le stockage par lignes fige la bande passante mémoire sur une seule largeur de bits.

AllINT4 sépare proprement la **dérive de calcul (Mode 1)** de l'**erreur de représentation (Mode 2)** :

- **Axiome I (Mode 1 · Accumulation associative exacte `Q32`)** : produits scalaires `int32` exacts, alignés par simples décalages de puissance de deux `E8M0` ( $`2^e`$ ) sur une grille fixe `Q32` (`int64`), avec un unique arrondi final. Rejeu sur 70B (80 couches) entre lots, `TP=1,2,4` et CPU–GPU : **`0` octet de dérive**, `19/19` RTL et `29/29` preuves formelles Yosys SAT, garantissant $`\overline{\mathrm{KL}}_{\mathrm{compute}} \equiv 0`$ .
- **Axiome II (Mode 2 · Plans de bits base-16 sans trou + $`H_{128}`$ )** : chaque bloc de 128 valeurs subit la rotation Walsh-Hadamard $`H_{128}`$ (uniquement $`\pm 1`$, réduisant les pics `125.5×` sur 125B) puis est découpé en plans colonnaires de 4 bits (`[-8,7]` en tête, `[0,15]` en raffinement). Deux plans couvrent les $`16^2=256`$ entiers **sans aucun trou**, et 128 valeurs tiennent en 64 octets (1 ligne de cache) pour ajuster la précision en $O(1)$ sans copie. À l'inverse, `FP4_E2M1` gaspille `-0` (15 valeurs distinctes) et, par le principe des tiroirs $`15^2=225<256`$ , laisse au moins `77` entiers INT8 inatteignables sur 2 plans.

---

## 2. Le tronc : Loi Maîtresse à Trois Termes (zéro paramètre libre)

En combinant la variance de quantification $`C_{\mathrm{fmt}}2^{-2b}`$ , l'inégalité arithmético-géométrique (*water-filling* de Fisher) et la densité à la frontière de décision (les basculements de réponses croissent en $`\overline{\mathrm{KL}}^{1/2}`$ ), on obtient la largeur moyenne minimale $`\bar{b}^*(M,\epsilon)`$ garantissant un taux de basculement $`\le \epsilon`$ :

```math
\bar{b}^*(M,\epsilon) = \underbrace{\frac{1}{2}\log_2 C_{\mathrm{fmt}}}_{\text{Terme 1 : Format micro}} + \underbrace{\frac{1}{2}\log_2\!\big(N\widetilde{\lambda}(M)\big)}_{\text{Terme 2 : Fisher Water-Filling}} + \underbrace{\log_2\!\left(\frac{\kappa_{\mathrm{corr}}(M)}{\epsilon}\right)}_{\text{Terme 3 : Géométrie de frontière}}
```

- **Terme 1 (transition de format)** : sur 1 plan lisse ( $S=1$ ), `FP4` l'emporte de `0.8–3.3 dB` (déclaré ouvertement). Dès $S=2$ ou sur valeurs aberrantes pivotées, `INT4` sans trou gagne **`10/10`** (`+4.8–12.3 dB` face à `FP4`).
- **Terme 2 (Fisher Water-Filling)** : allouer plus de bits aux couches sensibles remplace la moyenne arithmétique $`\bar{\lambda}`$ par la géométrique $`\widetilde{\lambda}`$. Sur 6 LLMs × 14 042 questions MMLU (Fisher diagonal exact sur H20), la prédiction sans paramètre atteint $`R^2_{\mathrm{e2e}}=\mathbf{0.9862\text{--}0.9975}`$ (4/6 modèles), divisant la KL par **`4.74×–21.96×`** à $`\rho=0.70`$ (`Qwen2.5-7B` sans perte significative dès **`5.93b`**, $p=0.566$ ).
- **Terme 3 (loi de basculement)** : une variation globale de `0.1%` peut masquer `5%–15%` de réponses inversées. Sur 6 LLMs × `674 016` évaluations MMLU, **`6/6` suivent $`\overline{\mathrm{KL}}^{1/2}`$** ( $`R^2_{\log}=0.9971\text{--}0.9997`$ ) : de $`T_1`$ à $`T_2`$, la KL chute de `76.9×` et les basculements de **`8.77× = √76.9×`**.

---

## 3. Plus de 10 disciplines informatiques issues du même tronc

| Branche | Disciplines | Preuves clés (`[Silicon]` réel / `[Synth]` synthèse 7nm / `[Formal]` preuves) |
| :--- | :--- | :--- |
| **A. Bande passante progressive** | Inférence LLM · KV Cache · Réseaux/RDMA · Bases vectorielles ANN · 3DGS/VR | `[Silicon]` H20 `1.40×–1.96×`, VRAM jusqu'à `-62.3%` ; KV `89.1M` lignes sans violation ; RDMA All-to-All `1.68×` ; ANN `30M` filtrages sans faux rejet (`5.35×–7.35×` sur GIST-1M) ; 3DGS 2,1M gaussiennes `7.47×` moins de VRAM, VR `6.5×` moins de bande passante. |
| **B. Systèmes déterministes** | OS/VMM/Audit · Langages (types dépendants) · Cryptographie ZKML/FHE | `[Silicon][Formal]` Démarrage froid 4×H20 `5.91×–7.36×`, CUDA VMM récupère `49.6%–66.3%` HBM, audit CPU==GPU `0` octet ; vérificateur de types `105K` tests (`5 788` débordements bloqués) ; ZKML BN254 divise les contraintes R1CS par **`6.00×`** et les tables Plonkish par **`52.2×`**. |
| **C. Primitive unique multiprécision** | Architecture RTL 7nm · Calcul intensif HPC (FP64/FP128) | `[Synth][Silicon]` `rtl_ucmc_npu` 7nm surface `-14.24%`, horloge `1.685×`, seuil énergétique $`\rho^*\ge 97.3\%`$ (synthèse, pré-fonderie) ; accélérateur sans FP64 atteint `1.753 TFLOPS` Staged FP64 (`0` écart bit à bit en $S=12$ ) et `SHA-256` identique à H20 sur EDP. |
| **D. Limites & entraînement sans flottants** | MMLU/GSM8K · Optimiseur `OrthFisherE8M0` | `[Silicon]` Chaîne exacte GSM8K `T1 0% → T2 34.1% / 27.9%` ; entraînement 125B `196K` sur 64 cartes économise **`699 GB`** sur 25 étapes (BF16 échoue en OOM à l'étape 3). |

---

## 4. Limites honnêtes et résultats négatifs

1. **Un seul plan `T1` n'est PAS sans perte** (`-0.86 à -6.72 pp` sur MMLU, `-1.74 à -1.90 pp` sur GSM8K), et `FP4` gagne sur distributions lisses $S=1$ .
2. **McNemar $p>0.05$ n'équivaut pas à une équivalence statistique stricte (TOST)** ; seul l'ordre $`b^*_{\mathrm{acc}} \le b^*_{\mathrm{flip}}`$ tient sans condition.
3. **GPUs commerciaux actuels** : sans Tensor Cores INT4 multi-plans natifs, pas de gain net de débit en entraînement 125B (validation mémoire), et Hopper `27B c=32` dense tourne à `0.81×`.
4. **Énergie par MAC en 7nm** : 4×INT4 pour 8 bits (`61.53 fJ`) coûte `+0.93 fJ` de plus qu'INT8 natif (`60.60 fJ`) ; le gain provient du mix $`\rho<97.3\%`$ et du partage bande passante/surface.
5. **Rétractation transparente de v1** : l'argument circulaire sur $B=4$ de la première version v1 a été officiellement retiré ([docs/paper/archive/README.md](../paper/archive/README.md)).

---

## 5. Reproduction en 6 secondes

```bash
git clone https://github.com/z2512690268/allint4_kit.git
cd allint4_kit
python3 benchmarks/reproduce_three_term_law.py   # 6 s sur CPU (sans GPU ni données externes)
python3 data/archive/query_archive.py --verify   # Vérifie le SHA-256 des 216 JSON
```

Auteurs : Keyao Zhang\*, Gemini Neon High\* (\*Co-premiers auteurs) · [MIT License](../../LICENSE)
