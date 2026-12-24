# Composable INT4 PE & Pipelined Q32 Scale-Arbiter Verilog RTL

Synthesizable Verilog-2001 reference RTL for a composable INT4 datapath with exact
Group-128 Q32 fixed-point scaling and out-of-domain (`ood_flag`) detection.

## Modules

- `pe_tile_int4_comp_i8.v`: 16-lane composable INT4 processing element supporting native INT4×INT4 and bit-exact multi-slice signed/unsigned INT8/INT12 composition (`w_signed`, `a_signed`, `slice_shift`).
- `pe_tile_int4_defcorr.v`: 16-lane signed-only composable INT4 PE tile using the deferred offset correction identity `x*y = 256ac + 16(ad+bc) + bd + 8(x+y) - 64`.
- `pe_q32_g128_pipe4_23b_arb4_sh7.v`: 4-stage pipelined 1:4 shared Group-128 Q32 scale-arbiter (`II = 1`, signed 23-bit dot-sum input, signed 7-bit shift `sh[6:0]`) with exact `lsh_ovf`, `rsh_inexact`, and `add_ovf` sticky `ood_flag` logic (latched sticky across transactions and cleared by active-low `rst_n`).
- `cluster4_i4c_pipe4_arb4_sh7.v`: Complete connected 4-tile cluster integrating four `pe_tile_int4_comp_i8` tiles, lossless 4-entry per-tile skid FIFOs with 0-cycle global atomic backpressure (`stall_out = |fifo_full`, `push_ok = stall_out ? 4'b0 : grp_done`, guaranteeing zero duplicate/partial accepts under held `grp_done` and draining out of stall in `<= 4` cycles), a fair round-robin arbiter, the 4-stage Q32 scale pipeline, and four 64-bit accumulators with per-tile `ood_sticky` flags (cleared by `out_clr` or `rst_n`).
- `testbench_fraction_diff.py`: Self-contained Python `fractions.Fraction` differential verifier checking all 65,536 deferred-offset pairs, 2,000 composable PE windows, exact `+2^64` / `+2^63` / `-2^63` / `-2^63 - 1` shift-overflow boundaries, and 20,000 randomized differential vectors (0 mismatches).

## Running Verification

```bash
# Run from repository root
python3 hardware/rtl_int4_datapath/testbench_fraction_diff.py
```
