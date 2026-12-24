# BitPlane-DMA: Slotted Bit-Plane Memory Controller & Slice-Plane Scheduler RTL

Synthesizable Verilog-2001 RTL and cycle-accurate JEDEC HBM3E / systolic-array simulation suite for a slotted columnar bit-plane memory controller (`Plane 0/1/2` hole-free two's-complement/unsigned Radix-16 HBM bursts, dense slot-compacted SRAM SoA block directory, end-to-end RCU slab reclamation, and hardware 3-bucket wave scheduling).

## RTL Modules (`rtl/`)

- `bp_tau_threshold_unit.v`: Single-cycle 10-bit non-saturating integer `E5M3` precision-escalation and reclaim comparator implementing deterministic Theorem 1 $`\tau_{\mathrm{det}}^*(K_r,\epsilon)`$ with canonical minimum-scale normalization (`8'h01 -> key 240`), exact Radix-16 (`+64` / `+4` exponent) tier boundaries, exact zero guard (`8'h00 -> Tier 0`), out-of-domain guard, anti-thrash hysteresis, and memory-pressure clamping.
- `bp_soa_dir_ctrl.v`: 64-block L0 register-file SoA directory controller (`exp[]`, `tier[]`, `ptr1[]`, `ptr2[]`) with priority-encoded free-slot slab bitmaps and end-to-end RCU quiescence fence (`inflight_tx_cnt == 0`, `coal_empty`, `hbm_pending_zero`, `wave_inflight_zero`).
- `bp_soa_dir_sram_ctrl.v`: 4,096-block full-capacity 12-bit dense slot-compacted SRAM-macro-backed SoA directory controller interfacing with three single-port 6T SRAM banks (`17.0 KiB` total per `1 MiB` BF16 tile = `1.660%` SRAM capacity, supporting `100%` Tier-2/Tier-3 residency with `ptr_overflow_err` guard), streaming cold-load write-through bypass (`cmd_op=3'b111`, 1 entry/cycle without read-port contention), deadlock-free `3*W` credit-capped admission (`MAX_INFLIGHT=48` slices, `CREDIT_LIMIT=45` covering pure T1/T2/T3 in paired and per-plane modes), out-of-order dynamic escalation tracking (`dirty_dyn_esc`), post-fence admission blocking, and `O(1)` 1-cycle bulk zero-copy plane reclamation (`global_tier_cap` + race-free registered+live RCU drain fence).
- `bp_burst_coalescer.v`: 48-bit physical address (`256 TiB`) zero-adder 64B-to-256B open-row JEDEC JESD238B.01 HBM3E burst coalescer (`32 x 32-bit` pseudo-channels, `BL8` 32B bursts, 1 KiB page/PC) with cross-slice half-interleaved BG rotation (`bits [7:6]`), bijective inverse-XOR PC-local invariance (`cfg_pc_local_en`, `cfg_tile_pc_id`, shifting `slot[15:2]` into `addr[26:13]` with zero aliasing across all 4,096+ slots), and folded XOR row-hash mapping (`hbm_pc_id[4:0]`, `coal_empty`).
- `bp_wave_bucket_sched.v`: Hardware 3-bucket (`Plane 0`, `Plane 1`, `Plane 2`) wave scheduler with paired and per-plane (`in_plane_mode`) dispatch, registered skid watermark (`almost_full`), hole-free Radix-16 sign control (`sa_w_signed=1` for `Plane 0`, `0` for `Plane 1/2`), `sa_midpoint_tier`, and exact Radix-16 `slice_shift` (`0, 4, 8`).
- `bp_aux_reasm_cdc.v`: Synthesizable auxiliary datapath/control module implementing the 128B (`16 x 64b`, matching 32-bit DDR HBM3E PC width) lower-half cross-slice reassembly register file, 2-FF CDC synchronizer chains (HBM3E/compute/controller domains), and 16B FP64 online budget + 8B chunk free-list registers.
- `bp_dma_engine_top.v`: Complete integrated L0 register-file `BitPlane-DMA` top-level controller.
- `bp_dma_engine_sram_top.v`: Complete integrated 4,096-block dense SRAM-backed `BitPlane-DMA` top-level controller with decoupled per-plane pass mode (`cfg_plane_pass_mode`), credit-stall coalescer auto-flush (`coal_auto_flush`), and `status_dirty_dyn_esc` telemetry.
- `bp_aos_baseline_ctrl.v`: Conventional 48-bit HBM3E interleaved AoS DMA controller baseline for apples-to-apples gate-level synthesis comparison.

## Verification & Archived Synthesis Reports

```bash
# 1. Simulator unit tests (zero-dependency pure Python stdlib)
python3 -m unittest tests/test_bitplane_dma.py -v

# 2. Run a standalone cycle-accurate HBM3e + BitPlane-DMA simulation benchmark (library module invoked from repo root)
python3 -c '
import random
from allint4.systems.bitplane_dma_sim import Hbm3eJedecConfig, Hbm3eSubsystemSim, generate_hbm3e_trace, simulate_dynamic_precision_switch
cfg = Hbm3eJedecConfig()
rng = random.Random(2027)
tiers = [3 if rng.random() < 0.0005 else (2 if rng.random() < 0.1561 else 1) for _ in range(32768)]
r_bf16 = Hbm3eSubsystemSim(cfg, xor_bank_hash=True).run_trace_32B(generate_hbm3e_trace(32768, tiers, "aos_bf16_opt_bg"))
r_bp = Hbm3eSubsystemSim(cfg, xor_bank_hash=True).run_trace_32B(generate_hbm3e_trace(32768, tiers, "bitplane_dma"))
sw = simulate_dynamic_precision_switch(ctrl_clk_ghz=0.5847, max_inflight_slices=48)
spd = r_bf16["total_cycles_2p4GHz"] / r_bp["total_cycles_2p4GHz"]
print("HBM3e BitPlane-DMA vs Opt-BG BF16: speedup=%.3fx, row_hit=%.2f%%, bg_stalls=%d, bw=%.2f GB/s" % (spd, r_bp["row_buffer_hit_rate_pct"], r_bp["bg_same_stalls"], r_bp["achieved_bw_GBs"]))
print("Dynamic switch @ 584.7 MHz: typ=%.4f us, wc=%.4f us, bytes_copied=%d" % (sw["bitplane_reclaim_typ_us"], sw["bitplane_reclaim_wc_us"], sw["bitplane_bytes_copied"]))
'

# 3. Inspect archived dual-PDK synthesis (ASAP7 7nm + Sky130 130nm) & gate-level co-verification reports
python3 data/archive/query_archive.py --domain 04_architecture_rtl_and_simplex
```

> **Note:** The raw Yosys 0.72 + ABC dual-PDK synthesis (`584.7 MHz` integrated top-level on ASAP7 7nm, `1.66%` / `1.71%` SRAM directory) and cycle-accurate JEDEC HBM3e simulation sweep (`1.341×–4.067×`, `Qwen2.5_eps0.22`: `3.347×`, `96.02%` row hits, `8` BG stalls) are archived under [`data/archive/04_architecture_rtl_and_simplex/bitplane_dma_experiments.json`](../../data/archive/04_architecture_rtl_and_simplex/bitplane_dma_experiments.json). (Separately, [`rtl_gate_verification.json`](../../data/archive/04_architecture_rtl_and_simplex/rtl_gate_verification.json) records gate-level verification for the `UCMC-Ω` NPU and `BF16` datapath modules, not the DMA controller.)
