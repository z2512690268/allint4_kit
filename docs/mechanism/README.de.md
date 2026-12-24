<div align="center">

# Kernmechanismus im Detail (Von jeder Grunddefinition aus)

**Spaltenorientierte, komponierbare Radix-16-Ganzzahl-Bitebenen · Geschlossener Null-Magie-Schwellenwert $`\tau^*(K)`$ · Exakte assoziative `int64`-Akkumulation**

[简体中文](README.md) | [English](README.en.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | **Deutsch**

[← Zurück zur Startseite](../i18n/README.de.md) · [🧭 10 Fachbereichs-Leitfäden](../domains/README.de.md) · [📊 Messergebnisse](../RESULTS.md)

</div>

---

Dieser Mechanismus vereint **Speicherformat, Präzisionssteuerung und numerische Berechnung**—die unter IEEE-754 vier Jahrzehnte lang getrennt waren—in einem einzigen reinen Ganzzahl-Algebrasystem. Ausgehend von jeder Grunddefinition erklären wir die physikalische Intuition, die exakte Mathematik und das Zusammenspiel über 13 Informatik-Disziplinen.

---

## 1. Spaltenorientierte, komponierbare Radix-16-Ganzzahl-Bitebenen

### 1.1 Warum klassische Gleitkommazahlen starr sind
Herkömmliche Gleitkommazahlen (BF16 / FP32 / FP64) sind **zeilenorientiert** gepackt: jeder Skalar verschweißt `Vorzeichen + Exponent + Mantisse`. Man kann keine grobe Näherung lesen, ohne alle 16/32 Bit zu laden, keine Präzision bei VRAM-Knappheit ohne vollständige Neuquantisierung senken, und jede Präzision erfordert eigene, inkompatible Rechenwerke.

Wir drehen das Prinzip um: **gemeinsamen Ganzzahl-Exponenten pro Block extrahieren → horizontal in Basis 16 (4 Bit) schneiden → vertikal pro Bitebene (spaltenorientiert) speichern**.

### 1.2 Drei exakte Definitionen

- **Definition 1 (Blockgeteilte reine Ganzzahl-Exponentenskala `E8M0`)**  
  $G$ zusammenhängende Zahlen (typisch $G = 128$, analog zu einer Datenbankseite) bilden einen Block $`x = (x_1, \dots, x_G)`$ mit Spitzenwert $`M = \max_j |x_j|`$. Gespeichert wird nur **ein einziger 8-Bit-Ganzzahl-Exponent** $`e \in \mathbb{Z}`$:

  ```math
  e = \left\lceil \log_2 \frac{M}{7} \right\rceil, \qquad s = 2^e
  ```
  $`s = 2^e`$ ist eine exakte Zweierpotenz (**0 Gleitkomma-Mantissenbits**); Skalierung ist eine **reine Bitverschiebung** ohne FP-Multiplizierer. (Für engere Hüllkurven bietet 8-Bit `E5M3-Ceil` eine exakte dyadisch-rationale Alternative.)

- **Definition 2 (Lückenlose bijektive Radix-16-Bitebenen-Codierung)**  
  Jeder normalisierte Wert wird auf eine vorzeichenbehaftete $4S$-Bit-Zweierkomplement-Ganzzahl $`Q_j \in [-2^{4S-1},\; 2^{4S-1}-1]`$ abgebildet und in $S$ 4-Bit-Ebenen (Radix-16) zerlegt:
  - **Oberste Ebene Plane 0 (vorzeichenbehaftet, 4 Bit)**: $`q_j^{(0)} \in \{-8, -7, \dots, +7\}`$ (alle 16 Codes genutzt);
  - **Verfeinerungsebenen Plane $r$ ( $`r = 1, \dots, S-1`$, vorzeichenlos, 4 Bit)**: $`q_j^{(r)} \in \{0, 1, \dots, 15\}`$ (alle 16 Codes genutzt).

  Exakte Rekonstruktion:

  ```math
  \hat{x}_j^{(S)} = s \cdot \sum_{r=0}^{S-1} q_j^{(r)} \cdot 16^{-r}
  ```

  > **Lückenlos-Bijektionssatz**: Symmetrische Ziffern `[-7, +7]` (15 Stufen) auf Verfeinerungsebenen hinterlassen nicht darstellbare „Codebuch-Lücken“. **Zweierkomplement $[-8, 7]$ auf Plane 0 plus vorzeichenlos $[0, 15]$ auf Verfeinerungsebenen** bildet eine exakte **1-zu-1-Bijektion** auf alle $`16^S`$ lückenlosen Ganzzahl-Gitterpunkte ( $S=1$: 16 Stufen INT4, $S=2$: 256 Stufen exaktes INT8, $S=3$: 4.096 Stufen exaktes INT12), mit **null Lücken**.  
  > Beim Abschneiden zur Laufzeit auf die ersten $`k \le S`$ Ebenen (mit Mittelpunkts-Bias) gilt strikt:
  > $$|x_j - \hat{x}_j^{(k)}| \le \frac{s}{2} \cdot 16^{-(k-1)}$$
  > **Jede zusätzliche 4-Bit-Ebene senkt den Maximalfehler exakt um den Faktor 16.**

- **Definition 3 (Spalten-Seitenlayout & bilineare komponierbare Multiplikation)**
  - **Spaltenorientiert**: Alle 128 Nibbles $`q^{(0)}`$ liegen kompakt in **64 Byte (exakt eine Cache-Zeile)** auf Seite 0, alle 128 $`q^{(1)}`$ auf Seite 1. Herunterskalieren auf INT4 ist eine **$O(1)$-Zero-Copy-Operation**: einfach den Plane-1-Zeiger freigeben.
  - **Komponierbar**: Durch Bilinearität gilt exakt:

    ```math
    A \cdot B = (s_A s_B) \sum_{p=0}^{S_A-1} \sum_{q=0}^{S_B-1} 16^{-(p+q)} \Big(\underbrace{A^{(p)} \cdot B^{(q)}}_{\text{Reines } 4\text{-Bit} \times 4\text{-Bit}\text{-Ganzzahl-Skalarprodukt}}\Big)
    ```
    Jeder Teilterm nutzt dasselbe **minimale `INT4 × INT4`-Rechenwerk**, und $`16^{-(p+q)}`$ ist nur ein **$4(p+q)$-Bit-Shift**. **Ein einziger `INT4`-Kern deckt INT4 bis bitexaktes FP64/FP128 ab.**

---

## 2. Geschlossener Null-Magie-Schwellenwert $`\tau^*(K)`$

### 2.1 Physikalische Intuition: Der Aktivierungs-Rauschboden
Bei $Y = X W$ wird der Gesamtfehler sowohl vom Gewichts-Restfehler als auch vom **Aktivierungs-Quantisierungsrauschen** begrenzt, wenn $X$ in `INT8` (127 Stufen) läuft. Doppelte Rechenleistung aufzuwenden, um den Gewichtsfehler weit unter das Aktivierungsrauschen zu drücken, bringt keinen Nettogewinn; ein Wechsel auf $S=2$ lohnt genau dann, wenn der 1-Ebenen-Restfehler diesen Boden überschreitet.

### 2.2 Herleitung ohne manuelle Hyperparameter
Zuerst wenden wir die deterministische orthogonale **Walsh-Hadamard-Rotation $`H_{128}`$** an (nur $`\pm 1`$-Additionen/Subtraktionen; erhält $`X W = (X H_{128})(H_{128}^\top W)`$ exakt und glättet Ausreißer — senkt die Skalenstreuung über 48 Schichten eines 125B-Modells um **`125.5×`**).

Für Reduktionsdimension $K$ und rotierte sub-gaußsche Aktivierungen mit Standardabweichung $`\sigma_X`$:
1. **Extremwert-Amplitude**: $`\max_{1 \le j \le K} |x_j| \approx \sigma_X \sqrt{2 \ln K}`$
2. **`INT8`-Schrittweite**: $`\Delta_X = \frac{\max_j |x_j|}{127} \approx \frac{\sigma_X \sqrt{2 \ln K}}{127}`$
3. **Relativer Rauschboden** ( $`\sqrt{3}`$ aus der Varianz $1/3$ einer Gleichverteilung auf $[-1, 1]$ ):

   ```math
   \tau^*(K) = \frac{\Delta_X / \sqrt{3}}{\sigma_X} = \frac{\sqrt{2 \ln K}}{127 \sqrt{3}}
   ```

Hängt ausschließlich von $K$ und $127$ ab — **null magische Konstanten** ( $`K=640 \Rightarrow 0.01634`$, $`K=2560 \Rightarrow 0.01801`$ ). Gilt $`r_1 \le \tau^*(K)`$, bleibt der Block bei schnellem $S=1$; sonst erfolgt automatisches Upgrade auf $S=2$ reines INT4.

---

## 3. Exakte assoziative `int64`-Akkumulation

### 3.1 Der Kernfehler von Gleitkomma: Nicht-Assoziativität
IEEE-754-Addition rundet bei jedem Schritt, sodass $`(a \oplus b) \oplus c \neq a \oplus (b \oplus c)`$. Änderungen von Batch-Größe, Tensor-Parallelität (`TP=1/2/4`) oder Hardware-Hersteller verursachen Ausgabedrift selbst bei **0 Bit Unterschied in den Gewichten**.

### 3.2 Reduktionen strikt im Ganzzahlring $`\mathbb{Z}_{64}`$
Ohne Überlauf ist Ganzzahladdition strikt assoziativ und kommutativ:

```math
(a + b) + c \equiv a + (b + c) \equiv c + (a + b)
```

Drei Schritte (`Q32` & 106-Bit-HPC-Superakkumulator):
1. **Rundungsfreies Block-Skalarprodukt**: Jeder 128-Elemente-Block akkumuliert in `INT32` zu einer exakten Ganzzahl $`P_b \in \mathbb{Z}`$ (**0 Zwischenrundungen**).
2. **Gemeinsames binäres Festkommagitter**: Da $`s_b = 2^{e_b}`$ eine reine Zweierpotenz ist, genügt ein **deterministischer Ganzzahl-Shift** auf `Q32` ( $`2^{-32}`$ ) für $`T_b \in \mathbb{Z}_{64}`$.
3. **Statische Überlaufsicherheit + einmalige Schlussrundung**:
   - Alle Reduktionen (inkl. `NCCL_SUM(int64)` über GPUs) laufen exakt in vorzeichenbehaftetem **`int64`** ( $`\pm 9.22 \times 10^{18}`$ );
   - Die statische Bitbreitenbedingung garantiert **0% Überlauf** (zwei `int64` ergeben 106 Bit im HPC):

     ```math
     \left\lceil \log_2 \Big( K \cdot q_{\max}^A \cdot q_{\max}^W \Big) \right\rceil + 1 + \Delta e_{\text{shift}} \le 63
     ```
   - **Genau eine Schlussrundung erfolgt erst nach vollständigem Abschluss des Reduktionsbaums.**

Ergebnis: **100% bitidentisches `SHA-256` (`0.000000e+00` Drift)** über Batch-Größen, `TP=1/2/4` und Hersteller hinweg (NVIDIA GPU == 某国产芯片 == x86 CPU) sowie bitexaktes FP64/FP128 auf Chips ohne native FP64-Einheiten.

---

## 4. Vereinheitlichung über alle 13 Informatik-Disziplinen

| Baustein | Gelöstes Grundproblem | Referenzimplementierung | Unterstützte Disziplinen |
| :--- | :--- | :--- | :--- |
| **1. Spalten-Radix-16-Ebenen** | Einheitliches Speicher-/Rechenatom; $O(1)$ Zero-Copy; ein `INT4`-Kern für alle Präzisionen | `allint4/core/ucmc_dual_mode_codec.py`<br>`allint4/systems/bitplane_{ann,3dgs,vr,store,comm,dma_sim}.py` | LLM-Inferenz, Vektor-DB, 3DGS, VR/XR, OS-Speicher, Netzwerke, Null-FPU-RTL |
| **2. Null-Magie $`\tau^*(K)`$ + $`H_{128}`$** | Geschlossene Präzisionssteuerung ohne Tuning; $`125.5\times`$ Ausreißer-Kompression | `allint4/core/zero_magic_slicing.py`<br>`allint4/core/ucmc_omega_v2.py` | 125B Rein-INT4-Training, Native Ganzzahl-Architektur `UCMC-Ω v2` (`309M → 64.77B`) |
| **3. Exakte `int64`-Akkumulation** | Verbleib im Ganzzahlring $`\mathbb{Z}`$; null FP-Drift; Erweiterung auf Super-FP64/FP128 | `allint4/core/q32_deterministic.py`<br>`allint4/hpc/allint4_hpc.py`<br>`allint4/systems/{zerofloat_zkml,precision_type_checker}.py` | Super-FP64/FP128-HPC, Auditierbare Determinismus-Inferenz, ZKML/FHE, Präzisions-Typsysteme |
