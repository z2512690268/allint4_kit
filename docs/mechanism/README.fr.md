<div align="center">

# Fondements du Mécanisme Central (À Partir de Chaque Définition)

**Plans de Bits Entiers Radix-16 Colonnaires et Composables · Seuil Fermé Sans Constante Magique $`\tau^*(K)`$ · Accumulation Associative Exacte en `int64`**

[简体中文](README.md) | [English](README.en.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | [Español](README.es.md) | **Français** | [Deutsch](README.de.md)

[← Retour à l'accueil](../i18n/README.fr.md) · [🧭 Guides des 10 Domaines](../domains/README.fr.md) · [📊 Résultats Mesurés](../RESULTS.md)

</div>

---

Ce mécanisme unifie **format de stockage, ordonnancement de précision et calcul numérique**—séparés depuis 40 ans sous IEEE-754—dans un même cadre algébrique purement entier. Nous partons de chaque définition élémentaire pour exposer l'intuition physique, les formules exactes et leur unification sur 13 domaines informatiques.

---

## 1. Plans de Bits Entiers Radix-16 Colonnaires et Composables

### 1.1 Pourquoi la virgule flottante classique est rigide
Les flottants classiques (BF16 / FP32 / FP64) sont **empaquetés par ligne** : chaque scalaire soude `signe + exposant + mantisse`. Impossible de lire une approximation sans transférer les 16/32 bits complets, impossible de baisser la précision sous pression VRAM sans requantifier tout le tenseur, et chaque précision impose des circuits silicium incompatibles.

Nous inversons l'architecture : **extraire un exposant entier partagé par bloc → découper horizontalement en base 16 (4 bits) → stocker verticalement par plan (colonnaire)**.

### 1.2 Trois définitions exactes

- **Définition 1 (Échelle d'Exposant Entier Partagée `E8M0`)**  
  Regrouper $G$ scalaires contigus (typiquement $G = 128$, comme une page de base de données) en un bloc $`x = (x_1, \dots, x_G)`$ d'amplitude maximale $`M = \max_j |x_j|`$, et ne stocker **qu'un seul exposant entier 8 bits** $`e \in \mathbb{Z}`$ :

  ```math
  e = \left\lceil \log_2 \frac{M}{7} \right\rceil, \qquad s = 2^e
  ```
  $`s = 2^e`$ est une puissance exacte de deux (**0 bit de mantisse flottante**), donc la mise à l'échelle est un **simple décalage binaire** sans multiplieur flottant. (Pour une enveloppe plus serrée, `E5M3-Ceil` 8 bits offre une alternative rationnelle dyadique exacte.)

- **Définition 2 (Encodage Bijectif Sans Trous Radix-16)**  
  Projeter chaque valeur normalisée sur un entier signé en complément à deux de $4S$ bits $`Q_j \in [-2^{4S-1},\; 2^{4S-1}-1]`$, puis le scinder en $S$ plans de 4 bits (Radix-16) :
  - **Plan supérieur Plane 0 (4 bits signés)** : $`q_j^{(0)} \in \{-8, -7, \dots, +7\}`$ (les 16 codes utilisés) ;
  - **Plans de raffinement Plane $r$ ( $`r = 1, \dots, S-1`$, 4 bits non signés)** : $`q_j^{(r)} \in \{0, 1, \dots, 15\}`$ (les 16 codes utilisés).

  Reconstruction exacte :

  ```math
  \hat{x}_j^{(S)} = s \cdot \sum_{r=0}^{S-1} q_j^{(r)} \cdot 16^{-r}
  ```

  > **Théorème de Bijection Sans Trous** : Des chiffres symétriques `[-7, +7]` (15 niveaux) sur les plans de raffinement laissent des « trous » irréprésentables. Le couple **complément à deux $[-8, 7]$ sur Plane 0 + non signé $[0, 15]$ sur les raffinements** forme une **bijection exacte 1-à-1** sur les $`16^S`$ points entiers contigus ( $S=1$ : 16 niveaux INT4, $S=2$ : 256 niveaux INT8 exacts, $S=3$ : 4 096 niveaux INT12 exacts), avec **zéro trou**.  
  > En tronquant à l'exécution aux $`k \le S`$ premiers plans (avec biais médian), l'erreur élémentaire vérifie strictement :
  > $$|x_j - \hat{x}_j^{(k)}| \le \frac{s}{2} \cdot 16^{-(k-1)}$$
  > **Chaque plan 4 bits supplémentaire divise l'erreur maximale exactement par 16.**

- **Définition 3 (Disposition Colonnaire et Multiplication Composable)**
  - **Colonnaire** : Les 128 quartets $`q^{(0)}`$ sont regroupés en **64 octets (une ligne de cache)** sur la Page 0, et les 128 $`q^{(1)}`$ sur la Page 1. Redescendre en INT4 est une opération **$O(1)$ zéro-copie** : il suffit de libérer le pointeur de Plane 1.
  - **Composable** : Par bilinéarité,

    ```math
    A \cdot B = (s_A s_B) \sum_{p=0}^{S_A-1} \sum_{q=0}^{S_B-1} 16^{-(p+q)} \Big(\underbrace{A^{(p)} \cdot B^{(q)}}_{\text{Produit entier pur } 4\text{-bit} \times 4\text{-bit}}\Big)
    ```
    Chaque terme utilise la **même primitive minimale `INT4 × INT4`**, et $`16^{-(p+q)}`$ est un simple **décalage de $4(p+q)$ bits**. **Un seul cœur `INT4` compose d'INT4 jusqu'au FP64/FP128 exact bit à bit.**

---

## 2. Seuil Fermé Sans Constante Magique $`\tau^*(K)`$

### 2.1 Intuition Physique : Le Plancher de Bruit d'Activation
Dans $Y = X W$, l'erreur totale est bornée à la fois par le résidu de tranche des poids et par le **plancher de bruit de quantification d'activation** lorsque $X$ s'exécute en `INT8` (127 niveaux). Doubler le calcul pour descendre sous le bruit d'activation est inutile ; passer à $S=2$ n'est rentable que si le résidu d'un plan dépasse ce plancher.

### 2.2 Dérivation Sans Hyperparamètre Manuel
On applique d'abord une **rotation orthogonale Walsh-Hadamard $`H_{128}`$** (additions/soustractions $`\pm 1`$ uniquement ; préserve exactement $`X W = (X H_{128})(H_{128}^\top W)`$ tout en lissant les pics aberrants — réduisant de **`125.5×`** l'écart d'échelles sur 48 couches d'un modèle 125B).

Pour une dimension de réduction $K$ et des activations tournées sous-gaussiennes d'écart-type $`\sigma_X`$ :
1. **Amplitude extrême** : $`\max_{1 \le j \le K} |x_j| \approx \sigma_X \sqrt{2 \ln K}`$
2. **Pas `INT8`** : $`\Delta_X = \frac{\max_j |x_j|}{127} \approx \frac{\sigma_X \sqrt{2 \ln K}}{127}`$
3. **Plancher relatif de bruit** ( $`\sqrt{3}`$ issu de la variance $1/3$ d'une loi uniforme sur $[-1, 1]$ ) :

   ```math
   \tau^*(K) = \frac{\Delta_X / \sqrt{3}}{\sigma_X} = \frac{\sqrt{2 \ln K}}{127 \sqrt{3}}
   ```

Ne dépend que de $K$ et $127$ — **aucune constante magique** ( $`K=640 \Rightarrow 0.01634`$, $`K=2560 \Rightarrow 0.01801`$ ). Si $`r_1 \le \tau^*(K)`$, exécution rapide à $S=1$ ; sinon promotion automatique à $S=2$ pur INT4.

---

## 3. Accumulation Associative Exacte en `int64`

### 3.1 Le Défaut du Flottant : Non-Associativité
L'addition IEEE-754 arrondit à chaque opération, d'où $`(a \oplus b) \oplus c \neq a \oplus (b \oplus c)`$. Changer la taille de lot, le parallélisme tenseur (`TP=1/2/4`) ou le matériel provoque une dérive des sorties même avec **0 bit de différence dans les poids**.

### 3.2 Réductions Verrouillées dans l'Anneau Entier $`\mathbb{Z}_{64}`$
Sans dépassement, l'addition entière est strictement associative et commutative :

```math
(a + b) + c \equiv a + (b + c) \equiv c + (a + b)
```

Spécification en trois étapes (`Q32` et super-accumulateur HPC 106 bits) :
1. **Produit scalaire de bloc sans arrondi** : Chaque bloc de 128 éléments accumule en `INT32` un entier exact $`P_b \in \mathbb{Z}`$ avec **0 arrondi intermédiaire**.
2. **Alignement sur grille binaire commune** : Comme $`s_b = 2^{e_b}`$ est une puissance pure de 2, l'alignement sur `Q32` ( $`2^{-32}`$ ) est un **décalage entier déterministe** donnant $`T_b \in \mathbb{Z}_{64}`$.
3. **Conservation statique anti-dépassement + arrondi final unique** :
   - Toutes les réductions (y compris `NCCL_SUM(int64)` inter-GPU) s'effectuent en **`int64`** signé ( $`\pm 9.22 \times 10^{18}`$ ) ;
   - La condition statique garantit **0% de dépassement** (deux `int64` forment 106 bits en HPC) :

     ```math
     \left\lceil \log_2 \Big( K \cdot q_{\max}^A \cdot q_{\max}^W \Big) \right\rceil + 1 + \Delta e_{\text{shift}} \le 63
     ```
   - **Un seul arrondi final a lieu une fois tout l'arbre de réduction fermé.**

Résultat : **identité `SHA-256` 100% bit à bit (dérive `0.000000e+00`)** entre lots, `TP=1/2/4` et architectures (NVIDIA GPU == 某国产芯片 == x86 CPU), plus FP64/FP128 exacts sur puces sans unités FP64 natives.

---

## 4. Unification des 13 Domaines Informatiques

| Primitive | Problème Fondamental Résolu | Implémentation de Référence | Domaines Couverts |
| :--- | :--- | :--- | :--- |
| **1. Plans Radix-16 Colonnaires** | Atome unifié stockage/calcul ; élasticité $O(1)$ zéro-copie ; un cœur `INT4` pour toute précision | `allint4/core/ucmc_dual_mode_codec.py`<br>`allint4/systems/bitplane_{ann,3dgs,vr,store,comm,dma_sim}.py` | Inférence LLM, BD Vectorielle, 3DGS, VR/XR, Stockage OS, Réseaux, RTL sans FPU |
| **2. Seuil $`\tau^*(K)`$ + $`H_{128}`$** | Routage fermé sans constantes magiques ; compression des pics $`125.5\times`$ | `allint4/core/zero_magic_slicing.py`<br>`allint4/core/ucmc_omega_v2.py` | Entraînement 125B pur INT4, Architecture native `UCMC-Ω v2` (`309M → 64.77B`) |
| **3. Accumulation `int64` Exacte** | Calcul dans l'anneau $`\mathbb{Z}`$ ; zéro dérive flottante ; extension Super-FP64/FP128 | `allint4/core/q32_deterministic.py`<br>`allint4/hpc/allint4_hpc.py`<br>`allint4/systems/{zerofloat_zkml,precision_type_checker}.py` | HPC Super-FP64/FP128, Inférence Déterministe Auditable, ZKML/FHE, Types Dépendants |
