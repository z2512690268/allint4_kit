# 06 · Computer Architecture, HBM3e Memory Controllers & Zero-FPU AI Silicon (`rtl_ucmc_npu/` + `rtl_bitplane_dma/` + `rtl_int4_datapath/`)
### 计算机体系结构、槽式 HBM3e 内存控制器与原生零浮点 AI 芯片 RTL

[← 全领域总索引 (中文)](README.md) · [English Index](README.en.md) · [中文主目录](../../README.md) · [Full Results](../RESULTS.md)

## 1. The Bottleneck in AI Chip Architecture
1. **SFU & Floating-Point Silicon Tax**: Legacy Transformer chips burn `28%–35%` of core area and critical-path delay on floating-point MACs, `FP32` AdamW units, and transcendental Special Function Units (`rsqrt` for RMSNorm, `sin/cos` for RoPE, `exp/silu` for SwiGLU/Softmax).
2. **HBM Bank-Group Conflicts & Non-Uniform Bit-Width Waste**: Strided Array-of-Structures (AoS) mixed-precision layouts shatter HBM3e row-buffer locality and stall systolic arrays when layers/blocks use heterogeneous bit-widths.

## 2. How AllINT4 Changes the Frontier (18 Synthesizable Verilog-2001 Modules)
- **Zero-FPU `UCMC-Ω` NPU Core (`hardware/rtl_ucmc_npu/`, 6 modules)**: Because `UCMC-Ω v2` eliminates `RMSNorm`, `RoPE`, and `SwiGLU` mathematically, the entire accelerator core has **`0` FPUs and `0` SFUs** — built purely from `dot4` iso-16b composable `INT4` systolic PEs (`4` INT4 MACs/cycle/PE), multiplier-free `±1` `H_128` streaming butterflies (`2.254 GHz`), `14.01 µm²` (`14.01138 µm²`) $`\tau^*(K)`$ slice controllers (`3.1145 GHz`), pure-integer conformal mixers, and `E8M0` shift-only optimizer units!
- **Slotted `BitPlane-DMA` Memory Controller (`hardware/rtl_bitplane_dma/`, 8 modules)**: Hardware SoA bit-plane directory (`1.66%` SRAM capacity = `17/1024`, `1.71%` incl. `0.5 KiB` page table) + contiguous burst coalescer + 3-bucket systolic wave scheduler dramatically cutting AoS HBM bank-group stalls and enabling sub-microsecond `0`-byte dynamic precision switching.
- **Composable `INT4` PE & Pipelined `Q32` Arbiter (`hardware/rtl_int4_datapath/`, 4 modules)**: Composes `INT4 / INT8 / Q32` on one homogeneous integer tile with 7-bit shift `ood_flag` overflow detection verified against exact Python `Fraction` arithmetic.

## 3. Verified Dual-PDK Synthesis (ASAP7 7nm + Sky130 130nm, `dual_pdk_synthesis.json`) & Honest Boundaries
- **Zero-FPU `UCMC-Ω` Core vs Apples-to-Apples `BF16+SFU` Baseline (Yosys 0.72 + ABC `topo;buffer;upsize;dnsize;stime`)**:
  - **ASAP7 7nm (`0.70V`)**: **`100.0%` SFU elimination** (`28.73%` of baseline core deleted), **`-14.24%`** core area (`4,716 vs 5,499 µm²`; std cells `68,118 -> 53,408` = **`1.275×`**, comb cells `66,723 -> 49,574` = **`1.346×`**), **`1.685×`** faster clock (`364.3 vs 216.2 MHz`), **`4.664×`** smaller area/MAC, **`3.853×`** smaller optimizer (`4.296×` vs pipe4), **`7.859×` raw TOPS/mm²** (`9.89 vs 1.26`), **`4.938×` raw TOPS/W** (`22.09 vs 4.47`).
  - **Sky130 130nm (`1.80V`)**: **`-20.03%`** core area (`299,455 vs 374,473 µm²`; std cells `67,427 -> 42,252` = **`1.596×`**, comb cells `66,032 -> 38,418` = **`1.719×`**), **`1.834×`** faster clock (`81.6 vs 44.5 MHz`), **`5.002×`** smaller area/MAC, **`9.172×` raw TOPS/mm²**, **`6.067×` raw TOPS/W**.
  - **End-to-End 64×64 Workload PPA** (charging full `4.16–4.24` multi-slice waves + HBM3 energy, ASAP7 7nm): **`2.207×` iso-area throughput** and **`1.212×` total energy reduction** on `309M` train (`1.221×–3.132×` iso-area throughput and `1.164×–2.899×` total energy cut across `309M Train / 1.03B Train / 7B Prefill & Decode / 70B Decode`); **`8/8` gate-level netlists verified with `0` bit mismatches** (including literal `0`-bit causal prefix invariance on synthesized gates!).
- **`BitPlane-DMA` (`bitplane_dma_experiments.json`)**: ASAP7 7nm integrated top-level **`584.7 MHz`**, **`1.66%` (`17/1024`)** SRAM directory (**`1.71%`** incl. `0.5 KiB` chunk page table); cycle-accurate HBM3e simulation (`precision_mix_sweep`, 10 profiles spanning **`1.341×–4.067×`** speedup, 7/10 profiles with non-zero `bp_bg_stalls`): `Qwen2.5_eps0.22` hits **`3.347×`** speedup, **`96.02%`** row hits, **`8`** bank-group stalls (`Heavy_6.22b`: `11` stalls).
- **Honest Boundaries**: All area/frequency/power metrics are **post-synthesis standard-cell reports** (Yosys/ABC/OpenSTA), not post-place-and-route GDSII or taped-out silicon; JEDEC HBM3E `32×32b` PC / `BL8` refinements are actively tracked.

## 4. Run It Now
```bash
python3 -m unittest tests/test_ucmc_silicon.py -v
python3 -m unittest tests/test_bitplane_dma.py -v
python3 hardware/rtl_int4_datapath/testbench_fraction_diff.py
```
- RTL & Sim: [rtl_ucmc_npu/](../../hardware/rtl_ucmc_npu/) · [rtl_bitplane_dma/](../../hardware/rtl_bitplane_dma/) · [rtl_int4_datapath/](../../hardware/rtl_int4_datapath/) · [ucmc_silicon_sim.py](../../allint4/systems/ucmc_silicon_sim.py)
