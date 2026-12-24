<div align="center">

# Fundamentos del Mecanismo Central (Desde Cada Definición)

**Planos de Bits Enteros Radix-16 Columnares y Componibles · Umbral Cerrado Sin Constantes Mágicas $`\tau^*(K)`$ · Acumulación Asociativa Exacta en `int64`**

[简体中文](README.md) | [English](README.en.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | **Español** | [Français](README.fr.md) | [Deutsch](README.de.md)

[← Volver al inicio](../i18n/README.es.md) · [🧭 Guías de 10 Dominios](../domains/README.es.md) · [📊 Resultados Medidos](../RESULTS.md)

</div>

---

Este mecanismo unifica **formato de almacenamiento, planificación de precisión y cálculo numérico**—separados durante 40 años bajo IEEE-754—en un único sistema algebraico puramente entero. Partiendo de cada definición elemental, explicamos la intuición, las ecuaciones exactas y cómo las tres piezas impulsan 13 dominios de la computación.

---

## 1. Planos de Bits Enteros Radix-16 Columnares y Componibles

### 1.1 Por qué el punto flotante tradicional es rígido
Los números flotantes tradicionales (BF16 / FP32 / FP64) usan empaquetado **por filas**: cada escalar suelda `signo + exponente + mantisa`. No se puede leer una aproximación sin mover los 16/32 bits completos, ni reducir precisión bajo presión de VRAM sin recuantizar y reescribir todo el tensor, y cada precisión exige circuitos de silicio incompatibles.

Invertimos el diseño: **extraer un exponente entero compartido por bloque → rebanar horizontalmente en base 16 (4 bits) → almacenar verticalmente por plano (columnar)**.

### 1.2 Tres definiciones exactas

- **Definición 1 (Escala de Exponente Entero Compartida `E8M0`)**  
  Agrupamos $G$ escalares contiguos (normalmente $G = 128$, como una página de base de datos) en un bloque $`x = (x_1, \dots, x_G)`$ con magnitud máxima $`M = \max_j |x_j|`$, y guardamos **un único exponente entero de 8 bits** $`e \in \mathbb{Z}`$:

  ```math
  e = \left\lceil \log_2 \frac{M}{7} \right\rceil, \qquad s = 2^e
  ```
  $`s = 2^e`$ es una potencia exacta de dos (**0 bits de mantisa flotante**), por lo que escalar es un **desplazamiento de bits puro** sin multiplicadores de punto flotante. (Para envolventes más ajustadas, `E5M3-Ceil` de 8 bits ofrece una alternativa racional diádica exacta.)

- **Definición 2 (Codificación Biyectiva Sin Huecos Radix-16)**  
  Cada valor normalizado se asigna a un entero en complemento a dos de $4S$ bits $`Q_j \in [-2^{4S-1},\; 2^{4S-1}-1]`$ y se divide en $S$ planos de 4 bits (Radix-16):
  - **Plano superior Plane 0 (4 bits con signo)**: $`q_j^{(0)} \in \{-8, -7, \dots, +7\}`$ (los 16 códigos completos);
  - **Planos de refinamiento Plane $r$ ( $`r = 1, \dots, S-1`$, 4 bits sin signo)**: $`q_j^{(r)} \in \{0, 1, \dots, 15\}`$ (los 16 códigos completos).

  Reconstrucción exacta:

  ```math
  \hat{x}_j^{(S)} = s \cdot \sum_{r=0}^{S-1} q_j^{(r)} \cdot 16^{-r}
  ```

  > **Teorema de Biyección Sin Huecos**: Usar dígitos simétricos `[-7, +7]` (15 niveles) en planos de refinamiento deja «huecos» irrepresentables en la recta real. Combinar **complemento a dos $[-8, 7]$ en Plane 0 y sin signo $[0, 15]$ en refinamiento** establece una **biyección 1 a 1** sobre los $`16^S`$ puntos enteros contiguos ( $S=1$: 16 niveles INT4, $S=2$: 256 niveles INT8 exactos, $S=3$: 4.096 niveles INT12 exactos), con **cero huecos**.  
  > Truncar en ejecución a los primeros $`k \le S`$ planos (con sesgo de punto medio) acota estrictamente el error por elemento:
  > $$|x_j - \hat{x}_j^{(k)}| \le \frac{s}{2} \cdot 16^{-(k-1)}$$
  > **Cada plano adicional de 4 bits reduce el error máximo exactamente $`16\times`$.**

- **Definición 3 (Diseño Columnar en Páginas y Multiplicación Componible)**
  - **Columnar**: Los 128 nibbles $`q^{(0)}`$ se empaquetan juntos en **64 bytes (exactamente una línea de caché)** en la Página 0, y los 128 $`q^{(1)}`$ en la Página 1. Bajar precisión a INT4 es una operación **$O(1)$ sin copias**: basta liberar el puntero de Plane 1.
  - **Componible**: Por distributividad bilineal,

    ```math
    A \cdot B = (s_A s_B) \sum_{p=0}^{S_A-1} \sum_{q=0}^{S_B-1} 16^{-(p+q)} \Big(\underbrace{A^{(p)} \cdot B^{(q)}}_{\text{Producto entero puro } 4\text{-bit} \times 4\text{-bit}}\Big)
    ```
    Cada término usa el **mismo núcleo entero mínimo `INT4 × INT4`**, y $`16^{-(p+q)}`$ es un simple **desplazamiento de $4(p+q)$ bits**. **Una sola primitiva `INT4` compone desde INT4 hasta FP64/FP128 exactos bit a bit.**

---

## 2. Umbral Cerrado Sin Constantes Mágicas $`\tau^*(K)`$

### 2.1 Intuición Física: El Piso de Ruido de Activación
En $Y = X W$, el error total queda limitado tanto por el residuo del peso como por el **piso de ruido de cuantización de activación** cuando $X$ corre en `INT8` (127 niveles). Gastar $`2\times`$ cómputo para bajar el error de pesos por debajo del piso de activación no aporta beneficio; solo conviene promover a $S=2$ cuando el residuo de un plano supera ese piso.

### 2.2 Derivación Sin Hiperparámetros Manuales
Primero aplicamos la **transformación ortogonal Walsh-Hadamard $`H_{128}`$** (solo sumas/restas $`\pm 1`$, preserva exactamente $`X W = (X H_{128})(H_{128}^\top W)`$ y dispersa valores atípicos — reduciendo **`125.5×`** la dispersión de escalas en 48 capas de un modelo 125B).

Para dimensión de reducción $K$ y activaciones rotadas subgaussianas con desviación estándar $`\sigma_X`$:
1. **Amplitud extrema**: $`\max_{1 \le j \le K} |x_j| \approx \sigma_X \sqrt{2 \ln K}`$
2. **Paso `INT8`**: $`\Delta_X = \frac{\max_j |x_j|}{127} \approx \frac{\sigma_X \sqrt{2 \ln K}}{127}`$
3. **Piso relativo de ruido** ( $`\sqrt{3}`$ proviene de la varianza $1/3$ de ruido uniforme en $[-1, 1]$ ):

   ```math
   \tau^*(K) = \frac{\Delta_X / \sqrt{3}}{\sigma_X} = \frac{\sqrt{2 \ln K}}{127 \sqrt{3}}
   ```

Solo depende de $K$ y $127$ —**cero constantes mágicas** ( $`K=640 \Rightarrow 0.01634`$, $`K=2560 \Rightarrow 0.01801`$ ). Si $`r_1 \le \tau^*(K)`$ se queda en $S=1$; si $`r_1 > \tau^*(K)`$ sube automáticamente a $S=2$.

---

## 3. Acumulación Asociativa Exacta en `int64`

### 3.1 El Defecto del Punto Flotante: No Asociatividad
La suma IEEE-754 redondea en cada paso, por lo que $`(a \oplus b) \oplus c \neq a \oplus (b \oplus c)`$. Cambiar el tamaño de lote, el paralelismo tensorial (`TP=1/2/4`) o el fabricante de GPU altera las salidas aunque los pesos sean **idénticos bit a bit**.

### 3.2 Reducciones Cerradas Dentro del Anillo Entero $`\mathbb{Z}_{64}`$
Sin desbordamiento, la suma entera es estrictamente asociativa y conmutativa:

```math
(a + b) + c \equiv a + (b + c) \equiv c + (a + b)
```

Especificación en tres pasos (`Q32` y superacumulador HPC de 106 bits):
1. **Producto punto exacto por bloque**: Cada bloque de 128 elementos acumula en `INT32` a un entero exacto $`P_b \in \mathbb{Z}`$ con **0 redondeos intermedios**.
2. **Alineación a una rejilla binaria común**: Como $`s_b = 2^{e_b}`$ es potencia pura de 2, alinear a `Q32` ( $`2^{-32}`$ ) requiere solo un **desplazamiento entero determinista** hacia $`T_b \in \mathbb{Z}_{64}`$.
3. **Conservación estática sin desbordamiento + redondeo único final**:
   - Todas las reducciones (incluyendo `NCCL_SUM(int64)` entre GPUs) se ejecutan en **`int64`** ( $`\pm 9.22 \times 10^{18}`$ );
   - La conservación de ancho de bits garantiza **0% de desbordamiento** (dos `int64` forman 106 bits en HPC):

     ```math
     \left\lceil \log_2 \Big( K \cdot q_{\max}^A \cdot q_{\max}^W \Big) \right\rceil + 1 + \Delta e_{\text{shift}} \le 63
     ```
   - **Un único redondeo final al cerrar toda la reducción.**

Resultado: **identidad `SHA-256` 100% bit a bit (`0.000000e+00` deriva)** entre lotes, `TP=1/2/4` y plataformas (NVIDIA GPU == 某国产芯片 == x86 CPU), además de FP64/FP128 exactos en chips sin unidades FP64 nativas.

---

## 4. Unificación de los 13 Dominios de la Computación

| Primitiva | Problema Fundamental Resuelto | Código de Referencia | Dominios Impulsados |
| :--- | :--- | :--- | :--- |
| **1. Planos Radix-16 Columnares** | Átomo unificado almacenamiento/cómputo; elasticidad $O(1)$ sin copias; un núcleo `INT4` para toda precisión | `allint4/core/ucmc_dual_mode_codec.py`<br>`allint4/systems/bitplane_{ann,3dgs,vr,store,comm,dma_sim}.py` | Inferencia LLM, BD Vectorial, 3DGS, VR/XR, Almacenamiento OS, Redes, RTL sin FPU |
| **2. Umbral $`\tau^*(K)`$ + $`H_{128}`$** | Planificación cerrada sin constantes mágicas; colapso de atípicos $`125.5\times`$ | `allint4/core/zero_magic_slicing.py`<br>`allint4/core/ucmc_omega_v2.py` | Entrenamiento 125B puro INT4, Arquitectura nativa `UCMC-Ω v2` (`309M → 64.77B`) |
| **3. Acumulación `int64` Exacta** | Permanencia en el anillo $`\mathbb{Z}`$; cero deriva flotante; extensión a Super-FP64/FP128 | `allint4/core/q32_deterministic.py`<br>`allint4/hpc/allint4_hpc.py`<br>`allint4/systems/{zerofloat_zkml,precision_type_checker}.py` | HPC Super-FP64/FP128, Serving Auditable Determinista, ZKML/FHE, Tipos Dependientes de Precisión |
