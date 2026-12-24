# 04 · Operating Systems, Progressive Storage & Elastic GPU Memory (`BitPlane-Store` + `Q32-Runtime`)
### 操作系统、渐进模型存储、CUDA VMM 弹性显存与监管级确定性审计

[← 全领域总索引 (中文)](README.md) · [English Index](README.en.md) · [中文主目录](../../README.md) · [Full Results](../RESULTS.md)

## 1. The Bottleneck in AI Systems & Serving OS
1. **Cold-Start Latency**: Serverless / auto-scaling LLM clusters stall `5–30s` waiting for full BF16 weights to load from NVMe/CephFS before serving token 1.
2. **Rigid GPU Memory Allocation**: When a live KV-cache burst hits a serving node, monolithic weights cannot shrink without slow online re-quantization (`+5–35 GiB` temp spike!) or PCIe swap stalls -> instant OOM.
3. **Silent Floating-Point Non-Determinism**: Default GPU inference drifts across batch size, TP/DP rank, and hardware — making financial/medical/legal regulator audit replay impossible.

## 2. How AllINT4 Changes the Frontier
- **`BitPlane-FS` (`4 KiB`-Aligned `O_DIRECT`)**: Splits model checkpoints into independent `Plane 0 / 1 / 2` slabs on disk. Serving starts immediately after loading `Plane 0` (`~1/4` linear I/O), while background DMA streams `Plane 1/2` and performs a lock-free atomic tier upgrade!
- **Zero-Copy CUDA Driver VMM Reclamation (`CudaVmmPlanePool`)**: Maps `Plane 1/2` onto independent `2 MiB`-aligned CUDA VMM physical slabs. Under KV-cache surge, `cuMemUnmap`/`cuMemRelease` returns **49.6%–66.3% of weight HBM directly to the OS/allocator in milliseconds with `0 MiB` temp spike**!
- **Regulator-Auditable `Q32 int64` Runtime (`q32_runtime.py` + `cuda_bitplane_q32.cu`)**: Exact associative `int64` contractions + `NCCL_SUM(ncclInt64)` + SHA-256 Merkle audit receipts guarantee **`0.00e+00` bit drift across `B / TP / DP` and independent CPU-only audit replay (`GPU == CPU`)**.

## 3. Verified Real 4× H20 Silicon Measurements & Honest Boundaries
- **Cold-Start TTFT (8-Thread `O_DIRECT` NVMe)**: **`5.91×–7.36×` faster** than HF BF16 (`0.89–1.37s vs 5.42–9.19s`) and **`2.01×–3.70×` faster** than matched 8-thread `O_DIRECT` BF16 across `Qwen3-4B`, `Llama-3.1-8B`, `Qwen3-8B`; background DMA finishes in `0.10–0.19s` (`4.3 ms` atomic flip), reaching **`PPL 34.098 vs 34.0988`** (identical to 2 decimals, `KL = 0.001181`, Top-1 match `98.05%`).
- **CUDA VMM Elastic HBM Reclamation**: Reclaims **`49.6%` (`T2→T1`) to `66.3%` (`T3→T1`)** physical HBM in **`0.78–16.38 ms`** (`4B–70B-TP2`) — **`65×–74×` faster than online re-quantization**, absorbing a live `+20 GiB` KV surge in **`8.30 ms` with `0` OOM**!
- **4-Axis Determinism (4× H20 + Real NCCL)**: Strict **`0.00e+00` bit drift** across `B=1..64` (where `3/4` BF16 prompts diverged), `TP=1,2,4` (where even `BF16-BatchInv` drifted by `172 KB`), `DP=1,2,4` (`910` `NCCL_SUM(ncclInt64)` calls), evict+reload, and **CPU-only audit replay (`GPU == CPU`)** at only `+2.7%–+10.4%` Q32 tax over Fast `__dp4a`.
- **Carry-Evict Progressive KV (`kv_carry_evict.py`)**: `458,760` carry-evict checks with `0` bit diffs; `$O(1)$` surprise-gated archive passes `4K/16K/32K` NIAH **`3/3` on `Qwen3-8B`** (`45.84 MB` KV: `11.8×/47.4×/94.9×`) and **`3/3` on `Llama-3.1-8B-Instruct`** (`40.75 MB` KV: `11.2×/44.9×/89.8×`), while honestly failing **`0/3` on `Qwen2.5-7B-Instruct`** (`ucmc_clean_engine_qwen2p5_7b.json`).
- **Honest Boundaries**: CUDA VMM requires `2 MiB` physical slab alignment; Q32 audit mode currently uses CUDA `__dp4a` (lowering into Hopper Tensor Core `mma` mainloops is future work for peak large-batch prefill); crash-consistent CoW versioning & cumulative `int64` overflow checks are actively hardened.

## 4. Run It Now
```bash
python3 tests/test_bitplane_and_q32.py       # Runs on CPU or CUDA (verifies GPU==CPU 0-bit match)
python3 allint4/systems/kv_carry_evict.py    # Zero-dependency CPU KV carry-evict self-test
python3 allint4/core/q32_deterministic.py    # Zero-dependency CPU Q32 self-test
```
- Code: [bitplane_store.py](../../allint4/systems/bitplane_store.py) · [q32_runtime.py](../../allint4/systems/q32_runtime.py) · [cuda_bitplane_q32.cu](../../allint4/systems/cuda_bitplane_q32.cu) · [kv_carry_evict.py](../../allint4/systems/kv_carry_evict.py)
