# 05 · Networking, Zero-Dequant Collectives & Loss-Resilient Streaming (`BitPlane-Comm` + `BitPlane-PET`)
### 分布式网络、零反量化集合通信与抗丢包渐进流传输

[← 全领域总索引 (中文)](README.md) · [English Index](README.en.md) · [中文主目录](../../README.md) · [Full Results](../RESULTS.md)

## 1. The Bottleneck in Distributed AI Networking
1. **Collective Communication Overhead**: Expert-Parallel (EP) All-to-All and FSDP `ReduceScatter` saturate RDMA/NVLink bandwidth with BF16/FP32 tensors, while naive quantized collectives lose throughput to repeated dequantize-reduce-requantize cycles or overflow on integer sums.
2. **Head-of-Line Blocking & Tail Loss**: Under datacenter congestion or WAN/wireless packet drops, TCP/RoCE stalls entire tensor/checkpoint transfers waiting for one retransmitted tail packet.

## 2. How AllINT4 Changes the Frontier
- **Zero-Dequant Native `INT8` Collectives & Overflow-Free `E8M0` `ReduceScatter` (`bitplane_comm.py`)**: Dispatches per-token `INT8` tensors directly into native integer GEMMs (`INT8×INT8→INT32`) without intermediate BF16 materialization, and reduces gradients via shared-exponent `E8M0` integer shifts (**`1.97×`/`3.88×` wire reduction**, zero overflow).
- **Congestion-Aware Progressive Checkpoint Streaming (`bitplane_comm.py`)**: Streams `Plane 0` first at high priority (`3.879×` linear-layer / `3.034×` full-model wire-byte reduction), then opportunistically scavenges idle bandwidth for `Plane 1/2` to reach **`0`-ULP exact lossless**!
- **Unequal Error Protection via `GF(256)` Bit-Plane PET + DualQ (`bitplane_pet_comm.py`)**: Encodes `Plane 0` with stronger systematic `GF(256)` (`0x11D`) Cauchy MDS FEC than `Plane 1/2`, paired with floor-clamped causal EWMA tail timers and Dual-Queue scheduling — eliminating stall cascades under severe erasure.

## 3. Verified Measurements & Honest Boundaries
- **Real Silicon EP All-to-All**: Native per-token `INT8` dispatch (`dom_per_token_quant_int8`, `0.043 ms`) flips Hook #2 to **`1.68×` faster dispatch** (`2.933 ms vs 4.916 ms`) on real accelerator silicon.
- **Real LLM Checkpoint Streaming (`Qwen3-4B-Instruct-2507`, `exp6_v2_qwen_netregime.json` / `_nvlink.json`)**: **`3.879×`** linear-layer / **`3.034×`** full-model cold-start wire-byte reduction (`3.881×` netregime / `3.814×` NVLink coalesced linear bcast; `0` bit diffs at Tier 3 exact lossless completion at `0.880×–0.932×` raw BF16 wire size). **Honest E2E TTFT boundary**: measured E2E `P0` transfer + 252-layer GPU reconstruct (`128 ms`) + infer TTFT is **`200.56 vs 189.17 ms` (`0.943×`)** on netregime and **`156.40 vs 41.56 ms` (`0.266×`)** on NVLink where host/unpack overhead dominates — `3.88×` is wire/bcast reduction, NOT measured E2E TTFT speedup.
- **Bit-Plane PET Erasure Resilience**: Systematic `GF(256)` Cauchy MDS achieves **`0` bit errors at `35%` packet erasure**.
- **Honest Boundaries**: Tiny payloads (`< 64 KB`) are RDMA latency-bound rather than wire-bandwidth-bound; E2E cold-start TTFT speedup requires fusing P0 unpack directly into inference kernels; `bitplane_pet_comm.py` DualQ/PET is evaluated in a discrete-event simulator (hardware P4/SmartNIC offload is future work).

## 4. Run It Now
```bash
python3 allint4/systems/bitplane_comm.py
python3 allint4/systems/bitplane_pet_comm.py
python3 -m unittest tests/test_bitplane_comm.py -v
```
- Code: [bitplane_comm.py](../../allint4/systems/bitplane_comm.py) · [bitplane_pet_comm.py](../../allint4/systems/bitplane_pet_comm.py) · [test_bitplane_comm.py](../../tests/test_bitplane_comm.py)
