# Bridge 1 (Layer 0 → Layer 1): Why Two Integer Axioms Inevitably Produce the Three-Term Master Law

> **Reading level**: High-school math (base-16 numbers, pigeonhole principle, AM–GM inequality, and bell curves).  
> **Navigation**: [English Tree Index](README.md) · [Next: Bridge 2 (L1 → L2)](02_L1_to_L2_master_law_to_four_branches.md) · [Full Proofs (8-Page PDF)](../../paper/AllINT4_Three_Term_Law_8Page.pdf)

Many readers look at our Three-Term Master Law and assume it is a hand-fitted formula. In fact, it contains **zero fitted parameters**. It falls out step-by-step from two simple integer rules and three high-school math facts.

---

## Step 1: First Remove the "Moving Ruler" (Axiom I: `Q32` Associativity)

In school math, $(a+b)+c$ always equals $a+(b+c)$. Inside standard IEEE-754 floating-point GPUs, **it does not**—every time you add a very large number and a very small number, the small tail gets rounded away. Change the batch size, split a model across 2 GPUs instead of 1, or run on a different chip, and the addition order changes—so the final output drifts randomly.

Before you can write an exact formula for *"how many bits of precision do we need?"*, you must first stop the ruler itself from shaking.

- **Axiom I (`Q32` fixed-point accumulation)** uses pure power-of-two scales (`E8M0`, i.e. $`2^e`$ ) to shift every block's exact `int32` dot product onto one shared fixed-point grid (`int64`, grid step $`2^{-32}`$ ), sums everything as plain integers, and rounds **only once at the very end**.
- As long as positive and negative partial sums stay within `int64` range (`Theorem 7-Exact`), $`(a+b)+c \equiv a+(b+c)`$ holds **to the exact last bit**—verified at `0`-byte drift across 80-layer 70B models on CPU, GPU, and `TP=1,2,4`.
- **Result**: Order-dependent calculation drift is now **identically zero**. Whatever difference remains between the quantized output and the original output comes 100% from *how many bits* we gave the weights.

---

## Step 2: Inside the Ruler First, Then Why Each Block Needs Its Own Ruler (Term 1: $`C_{\mathrm{fmt}}`$ )

Build the encoding scheme in the natural order—first for **one number**, then for **a whole model**:

1. **Inside One Ruler — Split a Number into Columnar Base-16 Digits (Hole-Free Bijection)**:
   Suppose numbers lie cleanly in `[-8, +8)`. Just like base-10 decimals (ones, tenths, hundredths), split each number into **base-16 (4-bit) digits**:
   - **Slice 0 (coarse hex digit)**: signed `[-8, 7]` (16 states); **Slice $`r \ge 1`$ (refinement hex digits)**: unsigned `[0, 15]` (16 states each, scaling down by $`16\times`$ per slice).
   - Two slices (`Slice 0 × 16 + Slice 1`) cover **every single integer from `-128` to `+127`** ( $`16 \times 16 = 256`$ slots, **zero holes**!).
   - **Columnar storage**: pack 128 numbers' Plane 0 into **64 bytes = 1 exact CPU cache line**, and Plane 1 into a separate 64-byte block. Want 4-bit? Read only Plane 0 (adding `+0.5` ULP removes truncation bias and restores `+20.9 dB`). Want 8-bit? Stream Plane 1 on top—**zero repacking, zero duplicate copies**. Multiplying any $S$-slice numbers is simply elementary-school **multi-digit base-16 multiplication** on one `INT4 × INT4` unit plus $4(p+q)$ shifts.
2. **Why We Need Different Rulers — One Shared `E8M0` Ruler ( $`2^e`$ ) per 128 Numbers**:
   Real weights range from `0.001` in one layer to `100` in another—one fixed ruler cannot measure both. So every **128 numbers share one 8-bit pure power-of-two ruler `E8M0` ( $`s = 2^e`$ )**, costing just `8/128 = 0.0625 bit` per number and shifting cleanly into Axiom I's `Q32` grid with zero float multiplication:

```math
\hat{x}_j^{(S)} \;=\; \underbrace{2^e}_{\text{1 shared ruler / 128 values}} \times \Big(\underbrace{q_j^{(0)}}_{\text{Plane 0: } [-8,7]} \;+\; \underbrace{q_j^{(1)} \cdot 16^{-1}}_{\text{Plane 1: } [0,15]} \;+\; \underbrace{q_j^{(2)} \cdot 16^{-2}}_{\text{Plane 2: } [0,15]} \;+\; \cdots\Big)
```

3. **What If One Outlier Ruins a 128-Number Block? ( $`H_{128}`$ Rotation)**:
   If 127 values are `0.1` and one outlier is `100`, the shared ruler $`2^e`$ inflates $`1000\times`$. Applying a $`\pm 1`$-only Walsh-Hadamard rotation $`H_{128}`$ before picking the ruler preserves dot products exactly while flattening spikes across all 128 slots (`125.5×` crest reduction on 125B).
4. **Why `FP4_E2M1` Hits a Pigeonhole Wall at 2 Slices**:
   - Because `FP4_E2M1` wastes a slot on `-0`, it only has **15 distinct numbers**.
   - At **1 slice ( $S=1$ )** on smooth bell-curve data, `FP4`'s denser spacing near zero genuinely wins by `0.8–3.3 dB` (we never hide this!).
   - Stack **2 slices ( $S=2$ )** and hit the **pigeonhole principle**: $`15 \times 15 = 225 < 256`$ ! With real overlap, 2-slice `FP4` leaves **$`\ge 77`$ INT8 integers permanently unreachable**, costing `FP4` `+4.8 to +12.3 dB` against hole-free `INT4` across all `10/10` test distributions!

The mean-squared rounding error of a $b$-bit quantizer obeys the clean textbook law:

```math
\text{Quantization noise variance} \;\propto\; C_{\mathrm{fmt}} \cdot 2^{-2b}
```

Every extra `1 bit` cuts noise variance by $`4\times`$ (standard deviation by $`2\times`$ ), and $`C_{\mathrm{fmt}}`$ measures how cleanly the format fills its slots. That becomes **Term 1**: $`\frac{1}{2}\log_2 C_{\mathrm{fmt}}`$ .

---

## Step 3: Why Giving Every Layer the Same Bits Wastes Memory (Term 2: AM–GM Water-Filling)

Now enter real LLMs. Suppose a model has $L$ layers, and we want to measure how much quantization changes the model's output probability distribution over choices (like A/B/C/D on MMLU). The standard information-theory distance between the original probability distribution $P$ and the quantized distribution $Q$ is **KL divergence** ( $`\overline{\mathrm{KL}}`$ — `0` means identical distributions; larger means bigger distortion).

Because Axiom I already killed order-dependent drift ( $`\overline{\mathrm{KL}}_{\mathrm{compute}} \equiv 0`$ ), small weight noise $`\delta w_\ell`$ in layer $`\ell`$ increases KL quadratically by its **Fisher sensitivity** $`\lambda_\ell`$:

```math
\overline{\mathrm{KL}} \;\approx\; \sum_{\ell=1}^{L} \lambda_\ell \cdot C_{\mathrm{fmt}} \cdot 2^{-2b_\ell}
```

> **Quick sanity check: why aren't Softmax and RMSNorm written as separate terms in this sum?**
> 1. **Their propagation effect is already inside $`\lambda_\ell`$**: each layer's Fisher sensitivity $`\lambda_\ell`$ is computed by backpropagating through the *entire* model (including every Softmax, RMSNorm, SiLU, and residual connection), so the chain rule automatically folds their Jacobians into $`\lambda_\ell`$ ;
> 2. **Their own storage footprint is tiny (`< 0.01%`)**: Softmax has zero weights and RMSNorm is a 1D vector, so keeping nonlinear ops in high precision (float or high-bit integer LUT) costs essentially zero memory while keeping their own approximation error negligible compared to the weight sum above.

Suppose you have a fixed average bit budget $`\bar{b}`$ across all layers:
- **Naive uniform allocation** ( $`b_\ell = \bar{b}`$ for every layer) gives an error proportional to the **arithmetic mean** $`\bar{\lambda} = \frac{1}{L}\sum \lambda_\ell`$ — dominated by the few super-sensitive layers.
- **High-school AM–GM inequality**: the sum of positive numbers with a fixed product is minimized when **all terms are equal**! Setting $`\lambda_\ell 2^{-2b_\ell} = \text{const}`$ gives sensitive layers more bits and insensitive layers fewer bits (**Fisher water-filling**), replacing the arithmetic mean $`\bar{\lambda}`$ with the strictly smaller **geometric mean** $`\widetilde{\lambda} = (\prod \lambda_\ell)^{1/L}`$ !
- The bit-width saved for free is the exact Jensen gap $`\Delta b_{\mathrm{alloc}} = \frac{1}{2}\log_2(\bar{\lambda}/\widetilde{\lambda})`$ — verified on 6 full LLMs × 14,042 MMLU questions on H20 GPUs (`4.74×–21.96×` lower KL at *fewer* bits!). That gives **Term 2**: $`\frac{1}{2}\log_2(N\widetilde{\lambda}(M))`$ .

---

## Step 4: Why "0.1% Accuracy Drop" Hides 10% Flipped Answers (Term 3: Exam Passing-Line Geometry)

Think of 14,042 students taking an exam where the passing score is `60`. Suppose a small random grading noise of size $`\sigma`$ hits every score:
- **Aggregate pass rate (accuracy)** barely changes! Students at `60.2` who drop to `59.8` are almost cancelled out by students at `59.8` who bump up to `60.2`. The net pass-rate shift is tiny—proportional to $`\sigma^2 \propto \overline{\mathrm{KL}}`$ .
- **Per-student flips (who actually changed pass/fail)** do NOT cancel! Every student standing inside the danger strip $`[60-\sigma, 60+\sigma]`$ risks flipping. The strip's width is proportional to $`\sigma \propto \overline{\mathrm{KL}}^{1/2}`$ , and its crowd density is the **margin density** $`p_\Delta(0^+)`$ right at the boundary!

Putting that together:

```math
F_{\mathrm{corr}} \;=\; \kappa_{\mathrm{corr}}(M) \cdot \overline{\mathrm{KL}}^{1/2}
```

When KL drops by $`76.9\times`$ (going from `T1` to `T2` across 6 LLMs on 14,042 MMLU questions), flipped answers drop by $`\sqrt{76.9} = \mathbf{8.77\times}`$ — exact to two decimal places!

---

## Putting Steps 1–4 Together = The Three-Term Master Law

Demand $`F_{\mathrm{corr}} \le \epsilon`$, substitute $`\overline{\mathrm{KL}} = C_{\mathrm{fmt}} N \widetilde{\lambda}(M) 2^{-2\bar{b}}`$, and take $`\log_2`$ of both sides:

```math
\bar{b}^*(M,\epsilon) = \underbrace{\frac{1}{2}\log_2 C_{\mathrm{fmt}}}_{\text{Term 1: Format}} + \underbrace{\frac{1}{2}\log_2\!\big(N\widetilde{\lambda}(M)\big)}_{\text{Term 2: Fisher Water-Filling}} + \underbrace{\log_2\!\left(\frac{\kappa_{\mathrm{corr}}(M)}{\epsilon}\right)}_{\text{Term 3: Margin Geometry}}
```

No fitted knobs. No magic constants. Just two clean integer axioms + base-16 + AM–GM + boundary density.

**Next**: [Bridge 2 (Layer 1 → Layer 2): How One Three-Term Equation Forces Four Engineering Branches →](02_L1_to_L2_master_law_to_four_branches.md)
