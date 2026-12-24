"""
[AllINT4 Kit] Universal Multi-Format Source Adapter (100% Self-Contained, Zero External Quant Libs).
Unpacks ANY source weight format into clean FP32 tensors before AllINT4 uint8 packing:
  - BF16 / FP16 / FP32 (standard floating-point HF checkpoints)
  - FP8 E4M3 (block-wise 128x128 weight_scale_inv as in DeepSeek-V3 / Qwen3-FP8, or per-channel/per-tensor)
  - NVFP4 (packed uint8 E2M1 4-bit nibbles + block-16 FP8 E4M3 scale + tensor FP32 weight_scale_2, as in MLA-MoE / ModelOpt)
  - MXFP4 (OCP packed uint8 E2M1 4-bit nibbles + block-32 UE8M0 power-of-2 exponent scale)
"""
import glob, json, os
import torch
from safetensors import safe_open

# Exact OCP / IEEE E2M1 4-bit floating-point lookup table (1-bit sign, 2-bit exp bias=1, 1-bit mantissa)
_FP4_E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def decode_fp4_e2m1_nibbles(packed_u8: torch.Tensor) -> torch.Tensor:
    """Unpack uint8 [N, K//2] (2 E2M1 nibbles/byte, low nibble first) -> fp32 [N, K]."""
    lut = _FP4_E2M1_LUT.to(packed_u8.device)
    lo = (packed_u8 & 0x0F).to(torch.long)
    hi = ((packed_u8 >> 4) & 0x0F).to(torch.long)
    out = torch.empty((packed_u8.shape[0], packed_u8.shape[1] * 2), dtype=torch.float32, device=packed_u8.device)
    out[:, 0::2] = lut[lo]
    out[:, 1::2] = lut[hi]
    return out


def decode_ue8m0(scale_u8: torch.Tensor) -> torch.Tensor:
    """Decode OCP MXFP4 UE8M0 power-of-2 exponent scale (uint8, bias=127) -> fp32."""
    exp = scale_u8.to(torch.int32) - 127
    return torch.pow(2.0, exp.float())


def decode_fp8_e4m3(t: torch.Tensor) -> torch.Tensor:
    """Convert float8_e4m3fn (or raw uint8 carrying E4M3fn bits) to fp32 without GPU FP8 requirement."""
    if t.dtype == torch.float8_e4m3fn:
        return t.float()
    if t.dtype == torch.uint8:
        return t.view(torch.float8_e4m3fn).float()
    return t.float()


def unpack_fp8_linear(w: torch.Tensor, scale_inv: torch.Tensor, block_size: tuple[int, int] = (128, 128)) -> torch.Tensor:
    """Dequantize FP8 E4M3 linear weight [N, K] with block-wise, per-channel, or per-tensor scale_inv -> fp32 [N, K]."""
    wf = decode_fp8_e4m3(w)
    sc = scale_inv.float().to(wf.device)
    if sc.numel() == 1:
        return wf * sc.item()
    if sc.ndim == 1:
        if sc.shape[0] == wf.shape[0]:
            return wf * sc[:, None]
        if wf.ndim >= 2 and sc.shape[0] == wf.shape[1]:
            return wf * sc[None, :]
        raise ValueError(f"Unsupported 1D FP8 scale shape {tuple(sc.shape)} for weight shape {tuple(wf.shape)}")
    if sc.ndim == 2 and sc.shape == wf.shape:
        return wf * sc
    if sc.ndim == 2 and sc.shape[0] == wf.shape[0] and sc.shape[1] == 1:
        return wf * sc
    if sc.ndim == 2 and sc.shape[0] == 1 and sc.shape[1] == wf.shape[1]:
        return wf * sc
    # Block-wise 2D tiling (e.g. DeepSeek-V3 / Qwen3-FP8 128x128 blocks)
    bn, bk = block_size
    N, K = wf.shape
    sc_exp = sc.repeat_interleave(bn, dim=0).repeat_interleave(bk, dim=1)[:N, :K]
    return wf * sc_exp


def unpack_nvfp4_linear(packed_u8: torch.Tensor, scale_fp8: torch.Tensor, scale_2: torch.Tensor = None, group_size: int = 16) -> torch.Tensor:
    """Dequantize NVFP4 (uint8 E2M1 [N, K//2] + block-16 FP8 E4M3 scale [N, K//16] + optional fp32 scale_2) -> fp32 [N, K]."""
    wf = decode_fp4_e2m1_nibbles(packed_u8)
    s1 = decode_fp8_e4m3(scale_fp8).to(wf.device)
    s1_exp = s1.repeat_interleave(group_size, dim=-1)[:, :wf.shape[1]]
    out = wf * s1_exp
    if scale_2 is not None:
        out = out * scale_2.float().to(wf.device)
    return out


def unpack_mxfp4_linear(packed_u8: torch.Tensor, scale_ue8m0: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    """Dequantize OCP MXFP4 (uint8 E2M1 [N, K//2] + block-32 UE8M0 uint8 scale [N, K//32]) -> fp32 [N, K]."""
    wf = decode_fp4_e2m1_nibbles(packed_u8)
    sc = decode_ue8m0(scale_ue8m0.to(wf.device))
    sc_exp = sc.repeat_interleave(group_size, dim=-1)[:, :wf.shape[1]]
    return wf * sc_exp


def detect_checkpoint_format(model_dir: str) -> dict:
    """Inspect config.json & safetensors metadata to auto-detect source weight format (ZERO model-name checks)."""
    cfg_p = os.path.join(model_dir, "config.json")
    cfg = json.load(open(cfg_p)) if os.path.exists(cfg_p) else {}
    qcfg = cfg.get("quantization_config", {}) or {}
    qmethod = str(qcfg.get("quant_method", "")).lower()
    block_sz = tuple(qcfg.get("weight_block_size", [128, 128]))

    shards = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    all_keys, sample_dtypes, scale_dtypes = set(), set(), set()
    dtype_samples = 0
    for sp in shards:
        with safe_open(sp, framework="pt", device="cpu") as f:
            keys = list(f.keys())
            all_keys.update(keys)
            if dtype_samples < 200:
                for k in keys:
                    if dtype_samples >= 200:
                        break
                    if k.endswith(".weight"):
                        sample_dtypes.add(str(f.get_slice(k).get_dtype()))
                        dtype_samples += 1
                    elif k.endswith(".weight_scale"):
                        scale_dtypes.add(str(f.get_slice(k).get_dtype()))
                        dtype_samples += 1

    has_scale_inv = any(k.endswith("weight_scale_inv") for k in all_keys)
    has_scale_2 = any(k.endswith("weight_scale_2") for k in all_keys)
    has_weight_scale = any(k.endswith(".weight_scale") for k in all_keys)
    has_blocks_e2m1 = any(k.endswith("_blocks") or k.endswith("_scales") for k in all_keys)
    has_fp8_weights = any("F8" in d or "float8" in d for d in sample_dtypes)
    has_fp8_scales = any("F8" in d or "float8" in d for d in scale_dtypes)
    has_u8_weights = any(d in ("U8", "uint8", "torch.uint8") for d in sample_dtypes)
    has_u8_scales = any(d in ("U8", "uint8", "torch.uint8") for d in scale_dtypes)

    if "nvfp4" in qmethod:
        fmt = "nvfp4"
    elif "mxfp4" in qmethod:
        fmt = "mxfp4"
    elif "fp8" in qmethod:
        fmt = "fp8"
    elif has_scale_2 or (has_weight_scale and has_u8_weights and has_fp8_scales):
        fmt = "nvfp4"
    elif has_blocks_e2m1 or (has_weight_scale and has_u8_weights and has_u8_scales):
        fmt = "mxfp4"
    elif has_scale_inv or has_fp8_weights:
        fmt = "fp8"
    elif has_weight_scale:
        fmt = "mxfp4" if has_u8_weights else "fp8"
    else:
        fmt = "float"
    return {"format": fmt, "quant_method": qmethod, "block_size": block_sz, "n_shards": len(shards)}


def load_dequantized_state_dict(model_dir: str, device: str = "cpu") -> tuple[dict, dict]:
    """
    Universal 16-thread parallel shard loader & dequantizer: reads ANY safetensors checkpoint
    (BF16 / FP16 / FP32 / FP8 / NVFP4 / MXFP4) across parallel I/O + CPU threads and returns
    a clean floating-point state_dict (bfloat16) + detected format metadata.
    Works even on hardware WITHOUT native FP8/NVFP4/MXFP4 tensor cores!
    """
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed

    t0 = time.time()
    info = detect_checkpoint_format(model_dir)
    fmt = info["format"]
    shards = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    block_sz = info["block_size"]

    # Index all tensor keys across all shards (header-only read) so cross-shard scale_2 / scale pairs are NEVER dropped
    all_shard_keys = set()
    for sp in shards:
        with safe_open(sp, framework="pt", device="cpu") as f:
            all_shard_keys.update(f.keys())

    def _pair_and_dequant(raw_d: dict, allow_solo_weight: bool) -> tuple[dict, dict]:
        out_d, rem_d, consumed = {}, {}, set()
        for k in list(raw_d.keys()):
            if k in consumed:
                continue
            if k.endswith(".weight"):
                base = k[:-len(".weight")]
                w = raw_d[k]
                s_inv_key = f"{base}.weight_scale_inv"
                s1_key = f"{base}.weight_scale"
                s2_key = f"{base}.weight_scale_2"
                if s_inv_key in raw_d:
                    out_d[k] = unpack_fp8_linear(w, raw_d[s_inv_key], block_size=block_sz).to(torch.bfloat16)
                    consumed.add(k); consumed.add(s_inv_key)
                elif s1_key in raw_d:
                    if (w.dtype == torch.float8_e4m3fn) or (fmt == "fp8" and s2_key not in all_shard_keys):
                        out_d[k] = unpack_fp8_linear(w, raw_d[s1_key], block_size=block_sz).to(torch.bfloat16)
                        consumed.add(k); consumed.add(s1_key)
                    elif w.dtype == torch.uint8:
                        if (not allow_solo_weight) and (s2_key in all_shard_keys) and (s2_key not in raw_d):
                            # Defer dequantization to cross-shard merge so weight_scale_2 from another shard is applied!
                            continue
                        s1 = raw_d[s1_key]
                        s2 = raw_d.get(s2_key, None)
                        if s2 is not None or s1.dtype == torch.float8_e4m3fn or fmt == "nvfp4" or (s1.ndim >= 1 and s1.shape[-1] == (w.shape[-1] * 2) // 16):
                            out_d[k] = unpack_nvfp4_linear(w, s1, s2, group_size=16).to(torch.bfloat16)
                        else:
                            out_d[k] = unpack_mxfp4_linear(w, s1, group_size=32).to(torch.bfloat16)
                        consumed.add(k); consumed.add(s1_key)
                        if s2 is not None: consumed.add(s2_key)
                    else:
                        out_d[k] = unpack_fp8_linear(w, raw_d[s1_key], block_size=block_sz).to(torch.bfloat16)
                        consumed.add(k); consumed.add(s1_key)
                elif (not allow_solo_weight) and ((s_inv_key in all_shard_keys) or (s1_key in all_shard_keys)):
                    # Defer dequantization to cross-shard merge when scale tensor lives in another shard
                    continue
                elif allow_solo_weight:
                    out_d[k] = decode_fp8_e4m3(w).to(torch.bfloat16) if w.dtype == torch.float8_e4m3fn else w
                    consumed.add(k)
            elif k.endswith("_blocks") and f"{k[:-7]}_scales" in raw_d:
                base = k[:-7]
                out_d[f"{base}.weight"] = unpack_mxfp4_linear(raw_d[k], raw_d[f"{base}_scales"], group_size=32).to(torch.bfloat16)
                consumed.add(k); consumed.add(f"{base}_scales")
        for k, v in raw_d.items():
            if k in consumed:
                continue
            if not allow_solo_weight:
                rem_d[k] = v
            elif not any(k.endswith(sfx) for sfx in ("weight_scale_inv", "weight_scale", "weight_scale_2", "input_scale", "_scales")):
                out_d[k] = v
        return out_d, rem_d

    def _load_one(sp: str):
        loc = {}
        with safe_open(sp, framework="pt", device="cpu") as f:
            for k in f.keys():
                loc[k] = f.get_tensor(k)
        if fmt == "float":
            return loc, {}
        return _pair_and_dequant(loc, allow_solo_weight=False)

    out, leftover = {}, {}
    n_workers = min(16, max(1, len(shards)))
    done_cnt = 0
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_load_one, sp) for sp in shards]
        for fut in as_completed(futs):
            o_loc, r_loc = fut.result()
            out.update(o_loc)
            leftover.update(r_loc)
            done_cnt += 1
            if done_cnt == len(shards) or done_cnt % 8 == 0:
                print(f"[source_adapters] {fmt} parallel shards {done_cnt}/{len(shards)} ({time.time()-t0:.1f}s)", flush=True)

    if leftover:
        o_rem, _ = _pair_and_dequant(leftover, allow_solo_weight=True)
        out.update(o_rem)
    return out, info
