# 07 · Computer Graphics & Progressive 3D Gaussian Splatting (`BitPlane-3DGS`)
### 计算机图形学与渐进式 3D 高斯泼溅（3DGS）

[← 全领域总索引 (中文)](README.md) · [English Index](README.en.md) · [中文主目录](../../README.md) · [Full Results](../RESULTS.md)

## 1. The Bottleneck in 3D Gaussian Splatting (3DGS)
Production 3DGS scenes contain `1M–5M+` Gaussians (`236 B/G` FP32 = `250 MB–1.2 GB` per scene), choking mobile/web streaming and GPU VRAM. Existing compressors (K-means VQ-3DGS, pruning, scalar quantization) require **slow offline clustering**, produce **single-quality monolithic blobs** (no progressive web preview!), or wreck visual quality on heavy-tailed Spherical Harmonics (SH) outliers.

## 2. How AllINT4 Changes the Frontier
- **Crest-Gated `RHT-128` (`1-bit/channel`)**: Morton-sorted `G=128` spatial blocks reveal bimodal attribute kurtosis — heavy-tailed `SH-AC` activates `RHT-128` **`~100%` (`99.91%–100.00%`)** (crushing specular spikes by `11.31×` and defeating Walsh adversaries), while bounded canonicalized quaternions activate only **`0.2%–0.3%`** (skipping inverse FWHT and preventing `+1–2.7 dB` degradation!).
- **2D Progressive Single-Bitstream Codec**: Packs `Plane 0 / Plane 1 / Plane 2` + channel prefix (`Stage-0 Base+Geo8`) into ONE zero-duplication bitstream — plus an optional `Exact16BitPatch` (`0`-ULP `SHA-256` identical FP16 recovery) and **`O(1)` zero-copy view-dependent LoD** VRAM reclamation.

## 3. Verified Measurements (4-Scene ARM/Darwin `65,536–1,048,576` Quality vs Real NVIDIA H20 `2.10M` GPU) & Honest Boundaries
- **4-Scene `512×512` Quality Benchmark (`multiscene_benchmarks.json`, ARM/Darwin, 4 scenes spanning `65,536–1,048,576` Primitives**: `IndoorSpecular` 65,536, `OutdoorGarden` 131,072, `GlossySculpture` 65,536, `UrbanScale1M` 1,048,576):
  - `Stage-0 Base+Geo8` (`25.60×` vs FP32 across all 4 scenes): **`31.25–34.33 dB`** (`31.25 dB` on 1,048,576-primitive `UrbanScale1M`) — beats K-means `VQ-3DGS` (`27.54–30.34 dB`) at `<50%` wire bytes and **`17.3×–47.4×` faster encode**!
  - `Plane 0+Geo8` (`7.11×` vs FP32 / `7.48×` vs PLY, `33.17 B/prim`): **`40.74–41.57 dB`** (`40.74 dB` on `UrbanScale1M`; `SSIM 0.991–0.995`), beating near-equal-byte `Scalar INT4` (`31.67 B/prim`) by **`+20.3 to +24.0 dB`**!
  - `Plane 0+1+2` (`2.60×` vs FP32, 23% smaller than FP16): **`61.01–69.10 dB`**, surpassing FP16 by **`+7.5 to +9.8 dB`** (`+7.52` to `+9.79 dB`).
- **Real NVIDIA H20 GPU Silicon (`h20_gpu_benchmarks.json`, up to `2.10M` Primitives)**:
  - `Plane 0` VRAM at `2.10M` vs `494.93 MB` FP32: total VRAM **`66.29 MB`** (**`7.47×`** cut / `7.85×` vs PLY); actual `torch.cuda.memory_allocated()` **`32.87 MB`** (1.05M) / **`65.73 MB`** (2.10M, **`7.53×`** cut);
  - Throughput at `2.10M` Gaussians: Encode **`16.08 ms` (`130.4M G/s`)**, Decode `Plane 0` **`6.67 ms` (`314.6M G/s`)**;
  - `O(1)` Zero-Copy GPU LoD eviction: **`253 µs`** (**`8.84×` faster** than monolithic GPU re-quantization at 2.10M).
- **Honest Boundaries**: The 4-scene PSNR table (`+20.3 to +24.0 dB`) is measured on ARM/Darwin (4 scenes spanning `65,536–1,048,576` primitives, `33.17 vs 31.67 B/prim`, near-equal bytes) separately from the H20 `2.10M`-primitive VRAM/codec scaling benchmark; the bundled Python rasterizer is a zero-dependency CPU reference for instant laptop reproducibility (custom fused CUDA/WebGPU 4K tile-splat shaders are future work).

## 4. Run It Now
```bash
python3 tests/test_bitplane_3dgs.py   # Zero-dependency stock Python 3.9+, passes in <1s
```
- Code: [bitplane_3dgs.py](../../allint4/systems/bitplane_3dgs.py) · [test_bitplane_3dgs.py](../../tests/test_bitplane_3dgs.py)
