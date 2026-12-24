"""
[AllINT4 Self-Contained Runner] Zero external repo dependencies, zero source BF16/FP8/NVFP4 files needed!
Uses auto-JIT CUDA __dp4a backend (on NVIDIA GPUs) or portable exact fallback (on CPU/other devices).

Usage:
  python3 run.py --ckpt <packed_dir> --prompt "..." [--max-new-tokens 96]
"""
import argparse, json, os, time
import torch, torch.nn as nn, torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

try:
    from .sandbox import AllINT4Sandbox
    from .deltanet_ops import patch_deltanet_pure_int
    from .kv_cache import AllINT4DynamicCache, allint4_sdpa_dispatch, _ACTIVE_KV_VALID_MASK
    from .backend_ops import (
        BACKEND, fwht_128_addsub, split_g128_e5m3, unpack_int4_nibbles, decode_e5m3_u8,
        portable_blk32_e5m3_q2p2_sdpa, patch_rope_vpu,
    )
except ImportError:
    from sandbox import AllINT4Sandbox
    from deltanet_ops import patch_deltanet_pure_int
    from kv_cache import AllINT4DynamicCache, allint4_sdpa_dispatch, _ACTIVE_KV_VALID_MASK
    from backend_ops import (
        BACKEND, fwht_128_addsub, split_g128_e5m3, unpack_int4_nibbles, decode_e5m3_u8,
        portable_blk32_e5m3_q2p2_sdpa, patch_rope_vpu,
    )


class PackedTriPhaseLinear(nn.Module):
    def __init__(self, spec: dict, tensors: dict, nm: str, dev: torch.device):
        super().__init__()
        self.in_features, self.out_features, self.k_pad, self.mode = spec["in_features"], spec["out_features"], spec["k_pad"], spec["mode"]
        self.keep_ratio = float(spec.get("keep_ratio", 1.0))
        self.register_buffer("bias", tensors[f"{nm}.bias"].float().to(dev).contiguous() if f"{nm}.bias" in tensors else None)
        if f"{nm}.perm" in tensors:
            raw_perm = tensors[f"{nm}.perm"]
            if raw_perm.dtype == torch.int16:
                perm_i32 = raw_perm.to(torch.int32)
                if (perm_i32 < 0).any() and (32768 <= self.k_pad <= 65536):
                    # Legacy int16 checkpoint with wide layer: recover unsigned 16-bit indices
                    perm_i32 = perm_i32 & 0xFFFF
            else:
                perm_i32 = raw_perm.to(torch.int32)
            if (perm_i32 < 0).any() or (perm_i32 >= self.k_pad).any():
                raise ValueError(f"{nm}.perm contains out-of-range indices for k_pad={self.k_pad}")
            self.register_buffer("perm", perm_i32.to(dtype=torch.long, device=dev).contiguous())
            self.register_buffer("perm_i32", perm_i32.to(dtype=torch.int32, device=dev).contiguous())
            self.register_buffer("perm_i16", perm_i32.to(dtype=torch.int16, device=dev).contiguous() if self.k_pad <= 32767 else None)
        else:
            self.register_buffer("perm", None)
            self.register_buffer("perm_i32", None)
            self.register_buffer("perm_i16", None)
        if self.mode == "s3":
            self.n_s3, self.n_w2, self.n_a2_cold, self.n_a1 = self.k_pad, 0, 0, 0
            self.register_buffer("s3_W0_T", BACKEND.pack_weight_u4(tensors[f"{nm}.s3_w0"].to(dev)))
            self.register_buffer("s3_W1_T", BACKEND.pack_weight_u4(tensors[f"{nm}.s3_w1"].to(dev)))
            self.register_buffer("s3_W2_T", BACKEND.pack_weight_u4(tensors[f"{nm}.s3_w2"].to(dev)))
            self.register_buffer("s3_sw_T", decode_e5m3_u8(tensors[f"{nm}.s3_sw"].to(dev)).T.contiguous())
        elif self.mode == "s23":
            self.n_s3, self.n_w2, self.n_a2_cold, self.n_a1 = int(spec["n_s3"]), int(spec["n_w2"]), 0, 0
            self.register_buffer("s3_W0_T", BACKEND.pack_weight_u4(tensors[f"{nm}.s23_w0"].to(dev)))
            self.register_buffer("s3_W1_T", BACKEND.pack_weight_u4(tensors[f"{nm}.s23_w1"].to(dev)))
            self.register_buffer("s3_W2_T", BACKEND.pack_weight_u4(tensors[f"{nm}.s23_w2"].to(dev)))
            self.register_buffer("s3_sw_T", decode_e5m3_u8(tensors[f"{nm}.s23_sw"].to(dev)).T.contiguous())
            self.register_buffer("w2_W0_T", BACKEND.pack_weight_u4(tensors[f"{nm}.w2_w0"].to(dev)))
            self.register_buffer("w2_W1_T", BACKEND.pack_weight_u4(tensors[f"{nm}.w2_w1"].to(dev)))
            self.register_buffer("w2_sw_T", decode_e5m3_u8(tensors[f"{nm}.w2_sw"].to(dev)).T.contiguous())
        else:
            self.n_s3, self.n_w2, self.n_a2_cold, self.n_a1 = 0, spec["n_w2"], spec["n_a2_cold"], spec["n_a1"]
            if self.n_w2 > 0:
                self.register_buffer("w2_W0_T", BACKEND.pack_weight_u4(tensors[f"{nm}.w2_w0"].to(dev)))
                self.register_buffer("w2_W1_T", BACKEND.pack_weight_u4(tensors[f"{nm}.w2_w1"].to(dev)))
                self.register_buffer("w2_sw_T", decode_e5m3_u8(tensors[f"{nm}.w2_sw"].to(dev)).T.contiguous())
            if self.n_a2_cold + self.n_a1 > 0:
                qc_u8 = tensors[f"{nm}.cold_w0"].to(dev)  # PHYSICAL uint8 [N, K_cold//2]!
                sc = decode_e5m3_u8(tensors[f"{nm}.cold_sw"].to(dev))
                if self.n_a2_cold > 0:
                    self.register_buffer("ca2_W0_T", BACKEND.pack_weight_u4(qc_u8[:, :self.n_a2_cold // 2]))
                    self.register_buffer("ca2_sw_T", sc[:, :self.n_a2_cold // 128].T.contiguous())
                if self.n_a1 > 0:
                    self.register_buffer("ca1_W0_T", BACKEND.pack_weight_u4(qc_u8[:, self.n_a2_cold // 2:]))
                    self.register_buffer("ca1_sw_T", sc[:, self.n_a2_cold // 128:].T.contiguous())
        # On CPU and Domestic AI Accelerator, pre-cache [N, G] contiguous scale buffers ONCE at load time (zero per-forward .T.contiguous()!)
        _need_ng = (torch.device(dev).type == "cpu") or (BACKEND.dom_accel_lib is not None and torch.device(dev).type == "cuda")
        self.s3_sw_ng = self.s3_sw_T.T.contiguous() if (_need_ng and hasattr(self, "s3_sw_T")) else None
        self.w2_sw_ng = self.w2_sw_T.T.contiguous() if (_need_ng and hasattr(self, "w2_sw_T")) else None
        self.ca2_sw_ng = self.ca2_sw_T.T.contiguous() if (_need_ng and hasattr(self, "ca2_sw_T")) else None
        self.ca1_sw_ng = self.ca1_sw_T.T.contiguous() if (_need_ng and hasattr(self, "ca1_sw_T")) else None
        self.bias_bf16 = self.bias.to(torch.bfloat16).contiguous() if (BACKEND.dom_accel_lib is not None and self.bias is not None) else None
        self.bias_f16 = self.bias.to(torch.float16).contiguous() if (BACKEND.dom_accel_lib is not None and self.bias is not None) else None

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        os_, od = x.shape, x.dtype
        x2d = x.reshape(-1, self.in_features)
        M, N = x2d.shape[0], self.out_features
        return_limbs = getattr(self, "_return_limbs", False)
        return_i64 = getattr(self, "_return_i64", False)
        if self.n_s3 == 0 and self.n_w2 == 0 and self.n_a2_cold == 0 and self.n_a1 == 0:
            if return_limbs:
                return torch.zeros((M, N, 5), dtype=torch.int64, device=x2d.device).view(*os_[:-1], N, 5)
            if return_i64:
                return torch.zeros((M, N), dtype=torch.int64, device=x2d.device).view(*os_[:-1], N)
            out = torch.zeros((M, N), dtype=torch.float32, device=x2d.device)
            if self.bias is not None:
                out.add_(self.bias)
            return (out if getattr(self, "_return_fp32", False) else out.to(od)).view(*os_[:-1], N)
        if self.keep_ratio < 0.9999:
            k_keep = max(1, int(round(self.in_features * self.keep_ratio)))
            if k_keep < self.in_features:
                _, top_idx = torch.topk(x2d.abs(), k_keep, dim=-1, sorted=False)
                x_masked = torch.zeros_like(x2d)
                x_masked.scatter_(1, top_idx, x2d.gather(1, top_idx))
                x2d = x_masked
        if return_limbs and ((not x2d.is_cuda) or (not BACKEND.has_i128_limbs()) or (self.n_s3 != 0)):
            raise RuntimeError("PackedTriPhaseLinear._return_limbs=True requires CUDA Exact-i128 5-limb path (n_s3==0, abi3_i128limbs loaded); refusing float/int64 fallback")
        if return_i64 and ((not x2d.is_cuda) or (BACKEND.i64_exact_lib is None) or (self.n_s3 != 0)):
            raise RuntimeError("PackedTriPhaseLinear._return_i64=True requires CUDA Exact-i64 path (n_s3==0, i64_exact_lib loaded); refusing float fallback")
        use_cpu_simd = (BACKEND.cpu_lib is not None) and (not x2d.is_cuda) and (os.environ.get("ALLINT4_DISABLE_CPU_SIMD", "0") != "1")
        if use_cpu_simd and self.n_s3 == 0:
            # Single-barrier fused Tri-Phase CPU path (pad+perm+FWHT128+E5M3+dual-slice+4-row-tiled GEMM+bias)!
            out = BACKEND.cpu_triphase_linear(
                x2d, self.perm_i32,
                self.w2_W0_T if self.n_w2 > 0 else None,
                self.w2_W1_T if self.n_w2 > 0 else None,
                self.w2_sw_ng if self.w2_sw_ng is not None else (self.w2_sw_T.T.contiguous() if self.n_w2 > 0 else None),
                self.ca2_W0_T if self.n_a2_cold > 0 else None,
                self.ca2_sw_ng if self.ca2_sw_ng is not None else (self.ca2_sw_T.T.contiguous() if self.n_a2_cold > 0 else None),
                self.ca1_W0_T if self.n_a1 > 0 else None,
                self.ca1_sw_ng if self.ca1_sw_ng is not None else (self.ca1_sw_T.T.contiguous() if self.n_a1 > 0 else None),
                self.bias, M, N, self.in_features, self.k_pad,
                self.n_w2, self.n_a2_cold, self.n_a1, 0.85,
            )
            return (out if getattr(self, '_return_fp32', False) else out.to(od)).view(*os_[:-1], N)
        cuda_perm_ok = (self.perm is None) or (self.perm_i16 is not None)
        cuda_prep_ok = (
            (BACKEND.act_prep_lib is not None)
            and x2d.is_cuda
            and cuda_perm_ok
            and (x2d.dtype in (torch.bfloat16, torch.float32))
        )
        use_fused = cuda_prep_ok or use_cpu_simd
        perm_fused = self.perm_i16 if x2d.is_cuda else self.perm_i32
        want_i64 = (os.environ.get("ALLINT4_EXACT_I64", "0") == "1") or return_limbs or return_i64
        if want_i64 and (BACKEND.i64_exact_lib is not None) and x2d.is_cuda and (self.n_s3 == 0):
            use_limbs = return_limbs or ((not return_i64) and BACKEND.has_i128_limbs())
            acc_exact = None
            can_cuda_prep = cuda_prep_ok
            xf_i64 = None
            if not can_cuda_prep:
                xf_i64 = x2d.float()
                pad_to = max(self.k_pad, getattr(self, "_orig_k_pad", self.k_pad))
                if pad_to > xf_i64.shape[1]:
                    xf_i64 = F.pad(xf_i64, (0, pad_to - xf_i64.shape[1]))
                if self.perm is not None:
                    xf_i64 = xf_i64.index_select(1, self.perm)
            if self.n_w2 > 0:
                if can_cuda_prep:
                    x0, x1, _, sx = BACKEND.fused_act_prep(x2d, perm_fused, self.k_pad, 0, self.n_w2, False, 2, 1.0)
                else:
                    x0, x1, _, sx = split_g128_e5m3(xf_i64[:, :self.n_w2], 2, 1.0)
                acc_exact = BACKEND.gemm_g128_i64_exact(
                    x0, x1, sx, self.w2_W0_T, self.w2_W1_T, self.w2_sw_T,
                    M, N, self.n_w2, 1, 1, out_i64=acc_exact, return_limbs=use_limbs,
                )
            if self.n_a2_cold + self.n_a1 > 0:
                xc_i64 = None if can_cuda_prep else fwht_128_addsub(xf_i64[:, self.n_w2:])
                if self.n_a2_cold > 0:
                    if can_cuda_prep:
                        x0, x1, _, sx = BACKEND.fused_act_prep(x2d, perm_fused, self.k_pad, self.n_w2, self.n_a2_cold, True, 2, 1.0)
                    else:
                        x0, x1, _, sx = split_g128_e5m3(xc_i64[:, :self.n_a2_cold], 2, 1.0)
                    acc_exact = BACKEND.gemm_g128_i64_exact(
                        x0, x1, sx, self.ca2_W0_T, None, self.ca2_sw_T,
                        M, N, self.n_a2_cold, 1, 0, out_i64=acc_exact, return_limbs=use_limbs,
                    )
                if self.n_a1 > 0:
                    if can_cuda_prep:
                        x0, _, _, sx = BACKEND.fused_act_prep(x2d, perm_fused, self.k_pad, self.n_w2 + self.n_a2_cold, self.n_a1, True, 1, 0.85)
                    else:
                        x0, _, _, sx = split_g128_e5m3(xc_i64[:, self.n_a2_cold:], 1, 0.85)
                    acc_exact = BACKEND.gemm_g128_i64_exact(
                        x0, None, sx, self.ca1_W0_T, None, self.ca1_sw_T,
                        M, N, self.n_a1, 0, 0, out_i64=acc_exact, return_limbs=use_limbs,
                    )
            if acc_exact is None:
                acc_exact = torch.zeros((M, N, 5) if use_limbs else (M, N), dtype=torch.int64, device=x2d.device)
            if return_limbs:
                return acc_exact.view(*os_[:-1], N, 5)
            if return_i64:
                return acc_exact.view(*os_[:-1], N)
            out = BACKEND.i128_limbs5_to_f32(acc_exact) if use_limbs else BACKEND.i64_q32_to_f32(acc_exact)
            if self.bias is not None: out.add_(self.bias)
            return (out if getattr(self, '_return_fp32', False) else out.to(od)).view(*os_[:-1], N)
        if return_limbs or return_i64:
            raise RuntimeError("PackedTriPhaseLinear exact accumulation requires CUDA Exact-i64/i128 path (n_s3==0, i64_exact_lib loaded); refusing float fallback")
        if use_fused:
            if self.n_s3 > 0:
                x0, x1, x2, sx = BACKEND.fused_act_prep(x2d, perm_fused, self.k_pad, 0, self.n_s3, False, 3, 1.0)
                out = BACKEND.gemm_3slice(x0, x1, x2, sx, self.s3_W0_T, self.s3_W1_T, self.s3_W2_T, self.s3_sw_T, M, N, self.n_s3, sw_ng=self.s3_sw_ng)
                if self.n_w2 > 0:
                    x0b, x1b, _, sxb = BACKEND.fused_act_prep(x2d, perm_fused, self.k_pad, self.n_s3, self.n_w2, False, 2, 1.0)
                    out.add_(BACKEND.gemm_g128(x0b, x1b, sxb, self.w2_W0_T, self.w2_W1_T, self.w2_sw_T, M, N, self.n_w2, 1, 1, sw_ng=self.w2_sw_ng))
                if self.bias is not None: out.add_(self.bias)
                return (out if getattr(self, '_return_fp32', False) else out.to(od)).view(*os_[:-1], N)
            out = None
            if self.n_w2 > 0:
                x0, x1, _, sx = BACKEND.fused_act_prep(x2d, perm_fused, self.k_pad, 0, self.n_w2, False, 2, 1.0)
                out = BACKEND.gemm_g128(x0, x1, sx, self.w2_W0_T, self.w2_W1_T, self.w2_sw_T, M, N, self.n_w2, 1, 1)
            if self.n_a2_cold > 0:
                x0, x1, _, sx = BACKEND.fused_act_prep(x2d, perm_fused, self.k_pad, self.n_w2, self.n_a2_cold, True, 2, 1.0)
                p = BACKEND.gemm_g128(x0, x1, sx, self.ca2_W0_T, None, self.ca2_sw_T, M, N, self.n_a2_cold, 1, 0)
                out = p if out is None else out.add_(p)
            if self.n_a1 > 0:
                res = BACKEND.fused_act_prep(x2d, perm_fused, self.k_pad, self.n_w2 + self.n_a2_cold, self.n_a1, True, 1, 0.85)
                if res is not None:
                    x0, _, _, sx = res
                else:
                    xf = x2d.float()
                    if self.k_pad > self.in_features: xf = F.pad(xf, (0, self.k_pad - self.in_features))
                    if self.perm is not None: xf = xf.index_select(1, self.perm)
                    x0, _, _, sx = split_g128_e5m3(fwht_128_addsub(xf[:, self.n_w2 + self.n_a2_cold:]), 1, 0.85)
                p = BACKEND.gemm_g128(x0, None, sx, self.ca1_W0_T, None, self.ca1_sw_T, M, N, self.n_a1, 0, 0)
                out = p if out is None else out.add_(p)
            if self.bias is not None: out.add_(self.bias)
            return (out if getattr(self, '_return_fp32', False) else out.to(od)).view(*os_[:-1], N)
        if (BACKEND.dom_accel_triton is not None) and (BACKEND.dom_accel_lib is not None) and x2d.is_cuda and (self.n_s3 == 0) and (not getattr(self, "_return_fp32", False)) and (os.environ.get("ALLINT4_DISABLE_DomAccel_FUSED", "0") != "1") and hasattr(BACKEND.dom_accel_lib, "launch_dom_accel_triphase_fused"):
            _b_out = (self.bias_bf16 if od == torch.bfloat16 else self.bias_f16) if self.bias is not None else None
            out = BACKEND.dom_accel_triphase_fused(
                x2d, self.perm,
                getattr(self, "w2_W0_T", None), getattr(self, "w2_W1_T", None), self.w2_sw_ng, self.n_w2,
                getattr(self, "ca2_W0_T", None), self.ca2_sw_ng, self.n_a2_cold,
                getattr(self, "ca1_W0_T", None), self.ca1_sw_ng, self.n_a1,
                _b_out, M, N, od, 0.85,
            )
            return out.view(*os_[:-1], N)
        if (BACKEND.dom_accel_triton is not None) and (BACKEND.dom_accel_lib is not None) and x2d.is_cuda and (self.n_s3 == 0) and (os.environ.get("ALLINT4_DISABLE_DomAccel_TRITON", "0") != "1"):
            out = None
            if self.n_w2 > 0:
                p01, sx01 = BACKEND.dom_accel_triton.triton_dom_accel_perm_pad_pack_2m(x2d, self.perm, 0, self.n_w2, 2, 1.0)
                sw_w2 = self.w2_sw_ng if self.w2_sw_ng is not None else self.w2_sw_T.T.contiguous()
                out = BACKEND.dom_accel_gemm_packed_2m(p01, sx01, self.w2_W0_T, self.w2_W1_T, sw_w2, M, N, self.n_w2, 1, 1)
            if M <= 4:
                if self.n_a2_cold > 0:
                    p01, sx01 = BACKEND.dom_accel_triton.triton_dom_accel_perm_pad_fwht_pack_2m(x2d, self.perm, self.n_w2, self.n_a2_cold, 2, 1.0)
                    sw_c2 = self.ca2_sw_ng if self.ca2_sw_ng is not None else self.ca2_sw_T.T.contiguous()
                    p = BACKEND.dom_accel_gemm_packed_2m(p01, sx01, self.ca2_W0_T, None, sw_c2, M, N, self.n_a2_cold, 1, 0)
                    out = p if out is None else out.add_(p)
                if self.n_a1 > 0:
                    p01, sx01 = BACKEND.dom_accel_triton.triton_dom_accel_perm_pad_fwht_pack_2m(x2d, self.perm, self.n_w2 + self.n_a2_cold, self.n_a1, 1, 0.85)
                    sw_c1 = self.ca1_sw_ng if self.ca1_sw_ng is not None else self.ca1_sw_T.T.contiguous()
                    p = BACKEND.dom_accel_gemm_packed_2m(p01, sx01, self.ca1_W0_T, None, sw_c1, M, N, self.n_a1, 0, 0)
                    out = p if out is None else out.add_(p)
            elif self.n_a2_cold + self.n_a1 > 0:
                xf = x2d.float()
                if self.k_pad > self.in_features: xf = F.pad(xf, (0, self.k_pad - self.in_features))
                if self.perm is not None: xf = xf.index_select(1, self.perm)
                xc = fwht_128_addsub(xf[:, self.n_w2:])
                if self.n_a2_cold > 0:
                    p01, sx01 = BACKEND.dom_accel_triton.triton_dom_accel_pack_2m(xc[:, :self.n_a2_cold], 2, 1.0)
                    sw_c2 = self.ca2_sw_ng if self.ca2_sw_ng is not None else self.ca2_sw_T.T.contiguous()
                    p = BACKEND.dom_accel_gemm_packed_2m(p01, sx01, self.ca2_W0_T, None, sw_c2, M, N, self.n_a2_cold, 1, 0)
                    out = p if out is None else out.add_(p)
                if self.n_a1 > 0:
                    p01, sx01 = BACKEND.dom_accel_triton.triton_dom_accel_pack_2m(xc[:, self.n_a2_cold:], 1, 0.85)
                    sw_c1 = self.ca1_sw_ng if self.ca1_sw_ng is not None else self.ca1_sw_T.T.contiguous()
                    p = BACKEND.dom_accel_gemm_packed_2m(p01, sx01, self.ca1_W0_T, None, sw_c1, M, N, self.n_a1, 0, 0)
                    out = p if out is None else out.add_(p)
            if self.bias is not None: out.add_(self.bias)
            return (out if getattr(self, '_return_fp32', False) else out.to(od)).view(*os_[:-1], N)
        xf = x2d.float()
        pad_to = max(self.k_pad, getattr(self, "_orig_k_pad", self.k_pad))
        if pad_to > xf.shape[1]: xf = F.pad(xf, (0, pad_to - xf.shape[1]))
        if self.perm is not None: xf = xf.index_select(1, self.perm)
        if self.n_s3 > 0:
            x0, x1, x2, sx = split_g128_e5m3(xf[:, :self.n_s3], 3, 1.0)
            out = BACKEND.gemm_3slice(x0, x1, x2, sx, self.s3_W0_T, self.s3_W1_T, self.s3_W2_T, self.s3_sw_T, M, N, self.n_s3, sw_ng=self.s3_sw_ng)
            if self.n_w2 > 0:
                x0b, x1b, _, sxb = split_g128_e5m3(xf[:, self.n_s3:], 2, 1.0)
                out.add_(BACKEND.gemm_g128(x0b, x1b, sxb, self.w2_W0_T, self.w2_W1_T, self.w2_sw_T, M, N, self.n_w2, 1, 1, sw_ng=self.w2_sw_ng))
            if self.bias is not None: out.add_(self.bias)
            return (out if getattr(self, '_return_fp32', False) else out.to(od)).view(*os_[:-1], N)
        out = None
        if self.n_w2 > 0:
            x0, x1, _, sx = split_g128_e5m3(xf[:, :self.n_w2], 2, 1.0)
            out = BACKEND.gemm_g128(x0, x1, sx, self.w2_W0_T, self.w2_W1_T, self.w2_sw_T, M, N, self.n_w2, 1, 1)
        if self.n_a2_cold + self.n_a1 > 0:
            xc = fwht_128_addsub(xf[:, self.n_w2:])
            if self.n_a2_cold > 0:
                x0, x1, _, sx = split_g128_e5m3(xc[:, :self.n_a2_cold], 2, 1.0)
                p = BACKEND.gemm_g128(x0, x1, sx, self.ca2_W0_T, None, self.ca2_sw_T, M, N, self.n_a2_cold, 1, 0)
                out = p if out is None else (out + p)
            if self.n_a1 > 0:
                x0, _, _, sx = split_g128_e5m3(xc[:, self.n_a2_cold:], 1, 0.85)
                p = BACKEND.gemm_g128(x0, None, sx, self.ca1_W0_T, None, self.ca1_sw_T, M, N, self.n_a1, 0, 0)
                out = p if out is None else (out + p)
        if self.bias is not None: out.add_(self.bias)
        return (out if getattr(self, '_return_fp32', False) else out.to(od)).view(*os_[:-1], N)



class Packed3DMoEExperts(nn.Module):
    """100% Pure-INT4 Full-Spectrum [1.0b, 12.0625b] 3D MoE Experts (zero float GEMM, backwards-compatible!)."""
    def __init__(self, spec: dict, tensors: dict, nm: str, dev: torch.device, act_fn):
        super().__init__()
        self.num_experts = int(spec["num_experts"])
        self.in_gu, self.out_gu, self.h_pad = int(spec["in_gu"]), int(spec["out_gu"]), int(spec["h_pad"])
        self.in_dn, self.out_dn, self.i_pad = int(spec["in_dn"]), int(spec["out_dn"]), int(spec["i_pad"])
        self.n_s3_gu = int(spec.get("n_s3_gu", 0))
        self.n_w2_gu = int(spec.get("n_w2_gu", 0))
        self.n_c1_gu = int(spec.get("n_c1_gu", self.h_pad - self.n_s3_gu - self.n_w2_gu))
        self.n_s3_dn = int(spec.get("n_s3_dn", 0))
        self.n_w2_dn = int(spec.get("n_w2_dn", 0))
        self.n_c1_dn = int(spec.get("n_c1_dn", self.i_pad - self.n_s3_dn - self.n_w2_dn))
        self.a_slices = int(spec.get("a_slices", 2))
        self.moe_keep_ratio = float(spec.get("moe_keep_ratio", 1.0))
        self.act_fn = act_fn

        def _load_proj(prefix, n_s3, n_w2, n_c1):
            if n_s3 > 0:
                for k in ("s3_w0", "s3_w1", "s3_w2"):
                    raw = tensors[f"{nm}.{prefix}_{k}"]
                    self.register_buffer(f"{prefix}_{k}", torch.stack([BACKEND.pack_weight_u4(raw[e].to(dev)) for e in range(self.num_experts)], dim=0))
                sw_r = tensors[f"{nm}.{prefix}_s3_sw"]
                self.register_buffer(f"{prefix}_s3_sw", torch.stack([decode_e5m3_u8(sw_r[e].to(dev)).T.contiguous() for e in range(self.num_experts)], dim=0))
            if n_w2 > 0:
                for k in ("w2_w0", "w2_w1"):
                    raw = tensors[f"{nm}.{prefix}_{k}"]
                    self.register_buffer(f"{prefix}_{k}", torch.stack([BACKEND.pack_weight_u4(raw[e].to(dev)) for e in range(self.num_experts)], dim=0))
                sw_r = tensors[f"{nm}.{prefix}_w2_sw"]
                self.register_buffer(f"{prefix}_w2_sw", torch.stack([decode_e5m3_u8(sw_r[e].to(dev)).T.contiguous() for e in range(self.num_experts)], dim=0))
            if n_c1 > 0:
                raw = tensors[f"{nm}.{prefix}_w0"]
                self.register_buffer(f"{prefix}_W0", torch.stack([BACKEND.pack_weight_u4(raw[e].to(dev)) for e in range(self.num_experts)], dim=0))
                sw_r = tensors[f"{nm}.{prefix}_sw"]
                self.register_buffer(f"{prefix}_sw", torch.stack([decode_e5m3_u8(sw_r[e].to(dev)).T.contiguous() for e in range(self.num_experts)], dim=0))

        _load_proj("gu", self.n_s3_gu, self.n_w2_gu, self.n_c1_gu)
        _load_proj("dn", self.n_s3_dn, self.n_w2_dn, self.n_c1_dn)

    def _prep_slice(self, x2d: torch.Tensor, in_f: int, k_pad: int, col_s: int, k_sub: int, do_fwht: bool, n_sl: int):
        res = BACKEND.fused_act_prep(x2d, None, k_pad, col_s, k_sub, do_fwht, n_sl, 1.0)
        if res is not None:
            return res
        xf = x2d.float()
        if k_pad > in_f: xf = F.pad(xf, (0, k_pad - in_f))
        xs = xf[:, col_s:col_s + k_sub]
        if do_fwht: xs = fwht_128_addsub(xs)
        return split_g128_e5m3(xs, n_sl, 1.0)

    def _run_proj(self, x2d: torch.Tensor, e: int, prefix: str, in_f: int, out_f: int, k_pad: int, n_s3: int, n_w2: int, n_c1: int) -> torch.Tensor:
        M = x2d.shape[0]
        out = None
        if n_s3 > 0:
            x0, x1, x2, sx = self._prep_slice(x2d, in_f, k_pad, 0, n_s3, False, 3)
            out = BACKEND.gemm_3slice(x0, x1, x2, sx, getattr(self, f"{prefix}_s3_w0")[e], getattr(self, f"{prefix}_s3_w1")[e], getattr(self, f"{prefix}_s3_w2")[e], getattr(self, f"{prefix}_s3_sw")[e], M, out_f, n_s3)
        if n_w2 > 0:
            sl_a = max(2, min(2, self.a_slices))
            x0, x1, _, sx = self._prep_slice(x2d, in_f, k_pad, n_s3, n_w2, False, sl_a)
            p = BACKEND.gemm_g128(x0, x1 if sl_a >= 2 else None, sx, getattr(self, f"{prefix}_w2_w0")[e], getattr(self, f"{prefix}_w2_w1")[e], getattr(self, f"{prefix}_w2_sw")[e], M, out_f, n_w2, 1 if sl_a >= 2 else 0, 1)
            out = p if out is None else out.add_(p)
        if n_c1 > 0:
            sl_a = 1 if self.a_slices <= 1 else 2
            x0, x1, _, sx = self._prep_slice(x2d, in_f, k_pad, n_s3 + n_w2, n_c1, True, sl_a)
            p = BACKEND.gemm_g128(x0, x1 if sl_a >= 2 else None, sx, getattr(self, f"{prefix}_W0")[e], None, getattr(self, f"{prefix}_sw")[e], M, out_f, n_c1, 1 if sl_a >= 2 else 0, 0)
            out = p if out is None else out.add_(p)
        return out

    def _apply_moe_keep_ratio(self, top_k_index: torch.Tensor, top_k_weights: torch.Tensor):
        # Law 5 {0,4}-bit quantum staircase: activate only top-k_active strongest experts (renorm=False!)
        if self.moe_keep_ratio < 0.9999:
            K_top = top_k_index.shape[-1]
            k_active = max(1, int(round(K_top * self.moe_keep_ratio)))
            if k_active < K_top:
                _, sel = torch.topk(top_k_weights, k_active, dim=-1, sorted=False)
                top_k_index = top_k_index.gather(-1, sel)
                top_k_weights = top_k_weights.gather(-1, sel)
        return top_k_index, top_k_weights

    @torch.no_grad()
    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        top_k_index, top_k_weights = self._apply_moe_keep_ratio(top_k_index, top_k_weights)
        if hidden_states.is_cuda and (BACKEND.moe3d_lib is not None) and (os.environ.get("ALLINT4_DISABLE_MOE3D_FUSED", "0") != "1"):
            M, K_act = int(top_k_index.shape[0]), int(top_k_index.shape[1])
            P = M * K_act
            e_ids = top_k_index.reshape(-1).to(torch.int32).contiguous()

            def _run_grouped(x2d, k_div, prefix, in_f, out_f, k_pad, n_s3, n_w2, n_c1):
                Y = None
                if n_s3 > 0:
                    x0, x1, x2, sx = self._prep_slice(x2d, in_f, k_pad, 0, n_s3, False, 3)
                    w0, w1, w2, sw = getattr(self, f"{prefix}_s3_w0"), getattr(self, f"{prefix}_s3_w1"), getattr(self, f"{prefix}_s3_w2"), getattr(self, f"{prefix}_s3_sw")
                    Y = BACKEND.moe3d_grouped_g128(x0, x1, sx, w0, w1, sw, e_ids, None, P, out_f, n_s3, k_div, 1, 1, 0, 1.0)
                    BACKEND.moe3d_grouped_g128(x0, x1, sx, w2, None, sw, e_ids, Y, P, out_f, n_s3, k_div, 1, 0, 1, 1.0 / 256.0)
                    BACKEND.moe3d_grouped_g128(x2, None, sx, w0, w1, sw, e_ids, Y, P, out_f, n_s3, k_div, 0, 1, 1, 1.0 / 256.0)
                    BACKEND.moe3d_grouped_g128(x2, None, sx, w2, None, sw, e_ids, Y, P, out_f, n_s3, k_div, 0, 0, 1, 1.0 / 65536.0)
                if n_w2 > 0:
                    sl_a = max(2, min(2, self.a_slices))
                    x0, x1, _, sx = self._prep_slice(x2d, in_f, k_pad, n_s3, n_w2, False, sl_a)
                    w0, w1, sw = getattr(self, f"{prefix}_w2_w0"), getattr(self, f"{prefix}_w2_w1"), getattr(self, f"{prefix}_w2_sw")
                    Y = BACKEND.moe3d_grouped_g128(x0, x1 if sl_a >= 2 else None, sx, w0, w1, sw, e_ids, Y, P, out_f, n_w2, k_div, 1 if sl_a >= 2 else 0, 1, 0 if Y is None else 1, 1.0)
                if n_c1 > 0:
                    sl_a = 1 if self.a_slices <= 1 else 2
                    x0, x1, _, sx = self._prep_slice(x2d, in_f, k_pad, n_s3 + n_w2, n_c1, True, sl_a)
                    w0, sw = getattr(self, f"{prefix}_W0"), getattr(self, f"{prefix}_sw")
                    Y = BACKEND.moe3d_grouped_g128(x0, x1 if sl_a >= 2 else None, sx, w0, None, sw, e_ids, Y, P, out_f, n_c1, k_div, 1 if sl_a >= 2 else 0, 0, 0 if Y is None else 1, 1.0)
                return Y

            gu = _run_grouped(hidden_states, K_act, "gu", self.in_gu, self.out_gu, self.h_pad, self.n_s3_gu, self.n_w2_gu, self.n_c1_gu)
            gate, up = gu.chunk(2, dim=-1)
            h = self.act_fn(gate) * up
            dn = _run_grouped(h, 1, "dn", self.in_dn, self.out_dn, self.i_pad, self.n_s3_dn, self.n_w2_dn, self.n_c1_dn)
            _sum = (dn.view(M, K_act, self.out_dn) * top_k_weights.float().unsqueeze(-1)).sum(dim=1)
            return _sum if getattr(self, "_return_fp32", False) else _sum.to(hidden_states.dtype)

        final_hidden_states = torch.zeros_like(hidden_states)
        expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for e_t in expert_hit:
            e = int(e_t[0].item())
            if e >= self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            cur = hidden_states[token_idx]
            gu = self._run_proj(cur, e, "gu", self.in_gu, self.out_gu, self.h_pad, self.n_s3_gu, self.n_w2_gu, self.n_c1_gu)
            gate, up = gu.chunk(2, dim=-1)
            h = self.act_fn(gate) * up
            out = self._run_proj(h, e, "dn", self.in_dn, self.out_dn, self.i_pad, self.n_s3_dn, self.n_w2_dn, self.n_c1_dn)
            out = out * top_k_weights[token_idx, top_k_pos, None].float()
            final_hidden_states.index_add_(0, token_idx, out.to(final_hidden_states.dtype))
        return final_hidden_states


    def forward_ep_owned(self, hidden_states: torch.Tensor, tok_idx: torch.Tensor, local_e_ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """True sparse-owned EP forward: executes ONLY the P_owned (token, local_expert) pairs on this rank and returns FP32 [M, out_dn]."""
        M = hidden_states.shape[0]
        out_f32 = torch.zeros((M, self.out_dn), dtype=torch.float32, device=hidden_states.device)
        P = int(tok_idx.numel())
        if P == 0:
            return out_f32
        if hidden_states.is_cuda and (BACKEND.moe3d_lib is not None) and (os.environ.get("ALLINT4_DISABLE_MOE3D_FUSED", "0") != "1"):
            x_sel = hidden_states.index_select(0, tok_idx)
            e_ids = local_e_ids.to(torch.int32).contiguous()

            def _run_g(x2d, prefix, in_f, out_f, k_pad, n_s3, n_w2, n_c1):
                Y = None
                if n_s3 > 0:
                    x0, x1, x2, sx = self._prep_slice(x2d, in_f, k_pad, 0, n_s3, False, 3)
                    w0, w1, w2, sw = getattr(self, f"{prefix}_s3_w0"), getattr(self, f"{prefix}_s3_w1"), getattr(self, f"{prefix}_s3_w2"), getattr(self, f"{prefix}_s3_sw")
                    Y = BACKEND.moe3d_grouped_g128(x0, x1, sx, w0, w1, sw, e_ids, None, P, out_f, n_s3, 1, 1, 1, 0, 1.0)
                    BACKEND.moe3d_grouped_g128(x0, x1, sx, w2, None, sw, e_ids, Y, P, out_f, n_s3, 1, 1, 0, 1, 1.0 / 256.0)
                    BACKEND.moe3d_grouped_g128(x2, None, sx, w0, w1, sw, e_ids, Y, P, out_f, n_s3, 1, 0, 1, 1, 1.0 / 256.0)
                    BACKEND.moe3d_grouped_g128(x2, None, sx, w2, None, sw, e_ids, Y, P, out_f, n_s3, 1, 0, 0, 1, 1.0 / 65536.0)
                if n_w2 > 0:
                    sl_a = max(2, min(2, self.a_slices))
                    x0, x1, _, sx = self._prep_slice(x2d, in_f, k_pad, n_s3, n_w2, False, sl_a)
                    w0, w1, sw = getattr(self, f"{prefix}_w2_w0"), getattr(self, f"{prefix}_w2_w1"), getattr(self, f"{prefix}_w2_sw")
                    Y = BACKEND.moe3d_grouped_g128(x0, x1 if sl_a >= 2 else None, sx, w0, w1, sw, e_ids, Y, P, out_f, n_w2, 1, 1 if sl_a >= 2 else 0, 1, 0 if Y is None else 1, 1.0)
                if n_c1 > 0:
                    sl_a = 1 if self.a_slices <= 1 else 2
                    x0, x1, _, sx = self._prep_slice(x2d, in_f, k_pad, n_s3 + n_w2, n_c1, True, sl_a)
                    w0, sw = getattr(self, f"{prefix}_W0"), getattr(self, f"{prefix}_sw")
                    Y = BACKEND.moe3d_grouped_g128(x0, x1 if sl_a >= 2 else None, sx, w0, None, sw, e_ids, Y, P, out_f, n_c1, 1, 1 if sl_a >= 2 else 0, 0, 0 if Y is None else 1, 1.0)
                return Y

            gu = _run_g(x_sel, "gu", self.in_gu, self.out_gu, self.h_pad, self.n_s3_gu, self.n_w2_gu, self.n_c1_gu)
            gate, up = gu.chunk(2, dim=-1)
            h = self.act_fn(gate) * up
            dn = _run_g(h, "dn", self.in_dn, self.out_dn, self.i_pad, self.n_s3_dn, self.n_w2_dn, self.n_c1_dn)
            out_f32.index_add_(0, tok_idx, dn * weights.float().unsqueeze(-1))
            return out_f32
        # Fallback loop on owned experts only
        for e in torch.unique(local_e_ids).tolist():
            m_e = (local_e_ids == e)
            t_e = tok_idx[m_e]
            gu = self._run_proj(hidden_states.index_select(0, t_e), int(e), "gu", self.in_gu, self.out_gu, self.h_pad, self.n_s3_gu, self.n_w2_gu, self.n_c1_gu)
            gate, up = gu.chunk(2, dim=-1)
            h = self.act_fn(gate) * up
            dn = self._run_proj(h, int(e), "dn", self.in_dn, self.out_dn, self.i_pad, self.n_s3_dn, self.n_w2_dn, self.n_c1_dn)
            out_f32.index_add_(0, t_e, dn * weights[m_e].float().unsqueeze(-1))
        return out_f32


def _patch_router_pure_int4(mod: nn.Module, spec: dict, tensors: dict, nm: str, dev: torch.device):
    s3_spec = {"mode": "s3", "in_features": spec["in_features"], "out_features": spec["out_features"], "k_pad": spec["k_pad"]}
    mod._allint4_router = PackedTriPhaseLinear(s3_spec, tensors, nm, dev)
    mod._parameters["weight"] = nn.Parameter(torch.empty((0,), device=dev, dtype=torch.bfloat16), requires_grad=False)
    orig_fwd = mod.forward
    def wrapped_fwd(*args, **kwargs):
        orig_lin = F.linear
        def _router_lin(x, w, bias=None):
            if w.numel() == 0:
                y = mod._allint4_router(x)
                return y if bias is None else (y + bias.to(y.dtype))
            return orig_lin(x, w, bias)
        F.linear = _router_lin
        try:
            return orig_fwd(*args, **kwargs)
        finally:
            F.linear = orig_lin
    mod.forward = wrapped_fwd




def patch_qsa_indexer_int4(model: nn.Module) -> int:
    """Route QSAIndexer block-selection matmul through pure hardware INT4 (pure_int_2slice_bmm)."""
    import math as _math, sys as _sys
    try:
        from .backend_ops import pure_int_2slice_bmm
    except ImportError:
        from backend_ops import pure_int_2slice_bmm
    patched = 0
    for mod in model.modules():
        if type(mod).__name__.endswith("QSAIndexer"):
            mod_module = _sys.modules.get(type(mod).__module__)
            apply_rope = getattr(mod_module, "apply_rotary_pos_emb", None)
            if apply_rope is None:
                continue
            def _make_qsa_fwd(m_, rope_fn_):
                def _qsa_fwd(hidden_states, position_embeddings, attention_mask, past_key_values):
                    batch_size, seq_length, _ = hidden_states.shape
                    hidden_shape = (batch_size, seq_length, -1, m_.index_head_dim)
                    full_cos, full_sin = position_embeddings
                    current_cos, current_sin = full_cos[:, -seq_length:, :], full_sin[:, -seq_length:, :]
                    qk = m_.index_qk_proj(hidden_states)
                    q, token_k = torch.split(
                        qk,
                        [m_.index_n_heads * m_.index_head_dim, m_.index_kv_heads * m_.index_head_dim],
                        dim=-1,
                    )
                    q, raw_keys = q.reshape(*hidden_shape), token_k.reshape(*hidden_shape).squeeze(2)
                    q = m_.q_layernorm(q)
                    q = rope_fn_(q, cos=current_cos, sin=current_sin, unsqueeze_dim=2)
                    if past_key_values is not None:
                        raw_keys = past_key_values.update_indexer(raw_keys, m_.layer_idx)
                    visible_token_indices = attention_mask if attention_mask.dtype == torch.bool else attention_mask == 0
                    selected_token_indices = torch.full(
                        (batch_size, seq_length, m_.token_budget + m_.compress_ratio - 1),
                        -1, dtype=torch.int32, device=hidden_states.device,
                    )
                    for batch_idx in range(batch_size):
                        for query_idx in range(seq_length):
                            local_visible_indices = torch.nonzero(
                                visible_token_indices[batch_idx, 0, query_idx], as_tuple=False
                            ).flatten()
                            num_complete_blocks = local_visible_indices.shape[-1] // m_.compress_ratio
                            if num_complete_blocks > 0:
                                block_token_indices = local_visible_indices[: num_complete_blocks * m_.compress_ratio].view(
                                    num_complete_blocks, m_.compress_ratio
                                )
                                key_groups = raw_keys[batch_idx].index_select(0, block_token_indices.flatten())
                                key_groups = key_groups.view(*block_token_indices.shape, m_.index_head_dim)
                                pooled_keys = key_groups.float().mean(dim=1).to(raw_keys.dtype)
                                pooled_keys = m_.k_layernorm(pooled_keys)
                                group_starts = block_token_indices[:, 0]
                                block_key_states = rope_fn_(
                                    pooled_keys.unsqueeze(1),
                                    cos=full_cos[batch_idx].index_select(0, group_starts),
                                    sin=full_sin[batch_idx].index_select(0, group_starts),
                                ).squeeze(1)
                                # Pure hardware INT4 2-slice matmul: [1, H_idx, D] @ [1, D, num_blocks] -> [num_blocks, H_idx]
                                scores = pure_int_2slice_bmm(
                                    q[batch_idx, query_idx].float().unsqueeze(0),
                                    block_key_states.float().transpose(-1, -2).unsqueeze(0),
                                ).squeeze(0).transpose(-1, -2)
                                scores = torch.relu(scores).sum(dim=-1) / _math.sqrt(m_.index_head_dim)
                                selected_block_indices = scores.topk(min(m_.block_topk, num_complete_blocks), dim=0).indices
                                selected_tokens = block_token_indices.index_select(0, selected_block_indices).flatten()
                            else:
                                selected_tokens = torch.tensor([], device=hidden_states.device)
                            tail = local_visible_indices[num_complete_blocks * m_.compress_ratio :]
                            selected_tokens = torch.cat([selected_tokens, tail]).to(torch.int32)
                            selected_token_indices[batch_idx, query_idx, : selected_tokens.numel()] = selected_tokens
                    kv_length = attention_mask.shape[-1]
                    selected_token_mask = torch.zeros(
                        (*selected_token_indices.shape[:-1], kv_length + 1), device=attention_mask.device, dtype=torch.bool
                    )
                    scatter_indices = torch.where(selected_token_indices >= 0, selected_token_indices, kv_length)
                    selected_token_mask = selected_token_mask.scatter(-1, scatter_indices, True)[..., :kv_length].unsqueeze(1)
                    if attention_mask.is_floating_point():
                        min_dtype = torch.finfo(attention_mask.dtype).min
                        selected_token_mask = torch.where(selected_token_mask, attention_mask.new_zeros(()), min_dtype)
                    return selected_token_mask
                return _qsa_fwd
            mod.forward = _make_qsa_fwd(mod, apply_rope)
            patched += 1
    return patched




def patch_glm5_next_pure_int4(model: nn.Module, deltanet_mode: str = "exact") -> int:
    """Route Hybrid-GDN/MoE mHC projections, stream-mixing, DeltaAttention, and DSA Indexer matmuls through pure hardware INT4."""
    if deltanet_mode not in ("exact", "chunk"):
        raise ValueError(f"Unsupported deltanet_mode: {deltanet_mode!r} (expected 'exact' or 'chunk')")
    import sys as _sys
    try:
        from .backend_ops import pure_int_2slice_bmm
        from .deltanet_ops import int4_chunk_kimi_delta_attention, int4_recurrent_kimi_delta_attention
    except ImportError:
        from backend_ops import pure_int_2slice_bmm
        from deltanet_ops import int4_chunk_kimi_delta_attention, int4_recurrent_kimi_delta_attention
    kimi_prefill_fn = int4_recurrent_kimi_delta_attention if deltanet_mode == "exact" else int4_chunk_kimi_delta_attention
    patched = 0
    for _mn, _mo in list(_sys.modules.items()):
        if _mo is not None and hasattr(_mo, "chunk_kimi_delta_attention"):
            _mo.chunk_kimi_delta_attention = kimi_prefill_fn
            if hasattr(_mo, "recurrent_kimi_delta_attention"):
                _mo.recurrent_kimi_delta_attention = int4_recurrent_kimi_delta_attention
            patched += 1
    for mod in model.modules():
        if hasattr(mod, "chunk_kimi_delta_attention"):
            mod.chunk_kimi_delta_attention = kimi_prefill_fn
            patched += 1
        if hasattr(mod, "recurrent_kimi_delta_attention"):
            mod.recurrent_kimi_delta_attention = int4_recurrent_kimi_delta_attention
            patched += 1
    for mod in model.modules():
        cls_nm = type(mod).__name__
        # 1. mHC module (has self.fn, self.base, self.scale, self.hc_mult)
        if hasattr(mod, "fn") and hasattr(mod, "hc_mult") and hasattr(mod, "hc_sinkhorn_iters"):
            def _make_hc(m_):
                def _hc_fwd(hidden_streams):
                    hc = m_.hc_mult
                    flat = m_.input_norm(hidden_streams.flatten(start_dim=2).float())
                    # Pure hardware INT4 2-slice linear: flat [..., D] @ fn.T [D, out]
                    fn_t = m_.fn.float().transpose(0, 1).contiguous()
                    proj = pure_int_2slice_bmm(flat, fn_t.unsqueeze(0) if flat.ndim == 3 else fn_t)
                    pre_w, post_w, comb_w = proj.split([hc, hc, hc * hc], dim=-1)
                    pre_b, post_b, comb_b = m_.base.split([hc, hc, hc * hc])
                    pre_scale, post_scale, comb_scale = m_.scale.unbind(0)
                    pre = torch.sigmoid(pre_w * pre_scale + pre_b) + m_.hc_eps
                    post = 2 * torch.sigmoid(post_w * post_scale + post_b)
                    comb_logits = comb_w.view(*comb_w.shape[:-1], hc, hc) * comb_scale + comb_b.view(hc, hc)
                    comb = torch.softmax(comb_logits, dim=-1) + m_.hc_eps
                    comb = comb / (comb.sum(dim=-2, keepdim=True) + m_.hc_eps)
                    for _ in range(m_.hc_sinkhorn_iters - 1):
                        comb = comb / (comb.sum(dim=-1, keepdim=True) + m_.hc_eps)
                        comb = comb / (comb.sum(dim=-2, keepdim=True) + m_.hc_eps)
                    collapsed = (pre.unsqueeze(-1) * hidden_streams).sum(dim=2).to(hidden_streams.dtype)
                    return post, comb, collapsed
                return _hc_fwd
            mod.forward = _make_hc(mod)
            patched += 1

        # 2. Glm5Next DecoderLayer (comb stream mixing via pure_int_2slice_bmm instead of torch.matmul)
        elif hasattr(mod, "attn_hc") and hasattr(mod, "ffn_hc"):
            def _make_dec(m_):
                def _dec_fwd(hidden_states, attention_mask=None, position_ids=None, past_key_values=None,
                             use_cache=False, position_embeddings=None, prev_topk_indices=None, **kwargs):
                    dtype = hidden_states.dtype
                    residual = hidden_states
                    post, comb, hidden_states = m_.attn_hc(hidden_states)
                    hidden_states = m_.input_layernorm(hidden_states)
                    topk_indices = None
                    if m_.block_type == "linear_attention":
                        hidden_states = m_.self_attn(
                            hidden_states=hidden_states, cache_params=past_key_values,
                            attention_mask=attention_mask, **kwargs,
                        )
                    else:
                        hidden_states, _, topk_indices = m_.self_attn(
                            hidden_states=hidden_states, attention_mask=attention_mask,
                            position_ids=position_ids, past_key_values=past_key_values,
                            use_cache=use_cache, position_embeddings=position_embeddings,
                            prev_topk_indices=prev_topk_indices, **kwargs,
                        )
                    # Pure hardware INT4 stream mixing: comb.T @ residual
                    mixed = pure_int_2slice_bmm(comb.float().transpose(-1, -2), residual.float()).to(dtype)
                    hidden_states = post.to(dtype).unsqueeze(-1) * hidden_states.unsqueeze(-2) + mixed

                    residual = hidden_states
                    post, comb, hidden_states = m_.ffn_hc(hidden_states)
                    hidden_states = m_.post_attention_layernorm(hidden_states)
                    hidden_states = m_.mlp(hidden_states)
                    mixed = pure_int_2slice_bmm(comb.float().transpose(-1, -2), residual.float()).to(dtype)
                    hidden_states = post.to(dtype).unsqueeze(-1) * hidden_states.unsqueeze(-2) + mixed
                    return hidden_states, topk_indices
                return _dec_fwd
            mod.forward = _make_dec(mod)
            patched += 1

        # 3. Glm5Next Indexer (index_kpool_compress_gate + scores + index_scores via pure_int_2slice_bmm)
        elif hasattr(mod, "index_kpool_compress_gate") and hasattr(mod, "get_pooled_states"):
            def _make_idx(m_):
                def _idx_fwd(hidden_states, q_resid, position_embeddings=None, attention_mask=None, past_key_values=None):
                    batch_size, seq_len = hidden_states.shape[:2]
                    hidden_shape = (batch_size, seq_len, -1, m_.head_dim)
                    q = m_.wq_b(q_resid).view(hidden_shape)
                    k = m_.k_norm(m_.wk(hidden_states)).view(hidden_shape).squeeze(2)
                    gt = m_.index_kpool_compress_gate.float().transpose(0, 1).contiguous()
                    gate_scores = pure_int_2slice_bmm(hidden_states.float(), gt.unsqueeze(0)).to(k.dtype)
                    valid_channel = attention_mask.to(k.dtype)[..., None]
                    packed_states = torch.cat([k, gate_scores, valid_channel], dim=-1)
                    kv_len = seq_len
                    current_length = seq_len
                    if past_key_values is not None:
                        cache_layer = past_key_values.layers[m_.layer_idx]
                        packed_states = past_key_values.update_indexer(packed_states, m_.layer_idx)
                        kv_len = cache_layer.keys.shape[-2]
                        current_length = cache_layer.get_seq_length()
                    valid_keys = packed_states[..., -1].bool()
                    visible_tokens = m_.get_visible_tokens(valid_keys=valid_keys, q_length=seq_len, current_length=current_length)
                    pool_keys, pool_indices, pool_valid = m_.get_pooled_states(packed_states=packed_states)
                    pk_t = pool_keys.transpose(-1, -2).float().unsqueeze(1).expand(-1, seq_len, -1, -1)
                    scores = pure_int_2slice_bmm(q.float(), pk_t)
                    scores = F.relu(scores * m_.softmax_scale)
                    w_in = hidden_states.to(m_.weights_proj.weight.dtype) if hasattr(m_.weights_proj, "weight") and m_.weights_proj.weight is not None else hidden_states
                    weights = m_.weights_proj(w_in).float() * (m_.n_heads ** -0.5)
                    index_scores = pure_int_2slice_bmm(weights.unsqueeze(-2), scores).squeeze(-2)
                    pool_end = pool_indices[..., -1].clamp(0, kv_len - 1)
                    pool_visible = visible_tokens.gather(dim=-1, index=pool_end[:, None, :].expand(batch_size, seq_len, -1))
                    valid_candidates = pool_visible & pool_valid[:, None]
                    index_scores = index_scores.masked_fill(~valid_candidates, torch.finfo(index_scores.dtype).min)
                    select_k = min(m_.index_topk // m_.index_kpool, index_scores.shape[-1])
                    selected = index_scores.topk(select_k, dim=-1).indices
                    batch_idx = torch.arange(batch_size, device=hidden_states.device)[:, None, None]
                    selected_valid = valid_candidates.gather(-1, selected)
                    selected_indices = pool_indices[batch_idx, selected]
                    topk_indices = selected_indices.flatten(-2)
                    topk_indices = topk_indices.masked_fill(~selected_valid[..., None].expand_as(selected_indices).flatten(-2), -1)
                    output_width = m_.index_topk
                    if m_.index_kpool_always_select_tail:
                        topk_indices = m_.append_visible_tail(topk_indices, visible_tokens, valid_keys)
                        output_width += m_.index_kpool - 1
                    topk_indices = F.pad(topk_indices, (0, output_width - topk_indices.shape[-1]), value=-1)
                    topk_indices = topk_indices[..., :output_width]
                    topk_indices = topk_indices.masked_fill(~attention_mask[..., None], -1)
                    return topk_indices.to(torch.int32)
                return _idx_fwd
            mod.forward = _make_idx(mod)
            patched += 1
    return patched


def load_packed_model(ckpt_dir: str, dev: torch.device, deltanet_mode: str = "exact", *, trust_remote_code: bool = False):
    t0 = time.time()
    _dev0 = dev[0] if isinstance(dev, (list, tuple)) else dev
    manifest = json.load(open(os.path.join(ckpt_dir, "allint4_manifest.json")))
    tensors = load_file(os.path.join(ckpt_dir, "model_allint4.safetensors"))
    orig_cfg = AutoConfig.from_pretrained(ckpt_dir, trust_remote_code=trust_remote_code)
    if hasattr(orig_cfg, "quantization_config"):
        orig_cfg.quantization_config = None
    tcfg = orig_cfg.get_text_config() if hasattr(orig_cfg, "get_text_config") else getattr(orig_cfg, "text_config", orig_cfg)
    if hasattr(tcfg, "quantization_config"):
        tcfg.quantization_config = None
    orig_cfg._attn_implementation = "sdpa"
    tcfg._attn_implementation = "sdpa"
    all_keys = list(manifest.get("layer_specs", {}).keys())
    has_vlm_prefix = any(k.startswith("model.language_model.") or k.startswith("language_model.") or k.startswith("model.visual.") for k in all_keys)
    with torch.device("meta"):
        if has_vlm_prefix:
            try:
                model = AutoModelForImageTextToText.from_config(orig_cfg, trust_remote_code=trust_remote_code)
                cfg = orig_cfg
            except ValueError:
                model = AutoModelForCausalLM.from_config(orig_cfg, trust_remote_code=trust_remote_code)
                cfg = orig_cfg
        else:
            cfg = tcfg if ((not hasattr(orig_cfg, "vocab_size")) and hasattr(tcfg, "vocab_size")) else orig_cfg
            try:
                model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=trust_remote_code)
            except ValueError:
                model = AutoModelForImageTextToText.from_config(orig_cfg, trust_remote_code=trust_remote_code)
                cfg = orig_cfg
    model.eval()
    _cpu_ngram_parents = set()
    for k, v in tensors.items():
        if k.startswith("__emb_q8__."):
            pname = k[len("__emb_q8__."):]
            p_nm, _, attr = pname.rpartition(".")
            try:
                target_mod = model.get_submodule(p_nm) if p_nm else model
            except AttributeError as exc:
                raise ValueError(f"Target embedding module {p_nm!r} not found for {pname}") from exc
            if not hasattr(target_mod, attr):
                raise ValueError(f"Target embedding attribute {pname} not found on model")
            target_param = getattr(target_mod, attr)
            if not isinstance(target_param, torch.Tensor):
                raise ValueError(f"Target embedding attribute {pname} is not a Tensor/Parameter")
            if v.dtype != torch.int8:
                raise ValueError(
                    f"Unsupported embedding q8 dtype {v.dtype} for {k}; expected torch.int8"
                )
            if v.ndim != 2:
                raise ValueError(
                    f"Unsupported embedding q8 rank {v.ndim} for {k}; expected 2D [vocab_size, hidden_size]"
                )
            expected_shape = tuple(target_param.shape)
            if tuple(v.shape) != expected_shape:
                raise ValueError(
                    f"Embedding q8 shape mismatch for {pname}: got {tuple(v.shape)}, expected {expected_shape}"
                )
            t_dev = torch.device("cpu") if "ngram_embedding" in pname else _dev0
            sc_key = f"__emb_sc__.{pname}"
            if sc_key not in tensors:
                raise ValueError(f"Missing embedding scale tensor {sc_key} for {k}")
            sc_raw = tensors[sc_key]
            if sc_raw.dtype not in (torch.float32, torch.float16, torch.bfloat16):
                raise ValueError(f"Unsupported embedding scale dtype {sc_raw.dtype} for {sc_key}")
            sc = sc_raw.to(t_dev).float()
            if sc.ndim != 1 or sc.shape[0] != v.shape[0]:
                raise ValueError(
                    f"Embedding scale shape mismatch for {pname}: q8={tuple(v.shape)}, sc={tuple(sc.shape)}"
                )
            if not torch.isfinite(sc).all() or (sc < 0.0).any():
                raise ValueError(f"Invalid non-finite or negative embedding scale in {sc_key}")
            v_dev = v.to(t_dev)
            row_has_q = (v_dev != 0).any(dim=-1)
            if (row_has_q & (sc <= 0.0)).any():
                raise ValueError(
                    f"Embedding scale underflowed to zero for non-zero quantized row(s) in {sc_key}"
                )
            w = (v_dev.float() * sc.unsqueeze(-1)).to(torch.bfloat16)
            if not torch.isfinite(w).all():
                raise ValueError(f"Non-finite reconstructed embedding weights for {pname}")
            if (row_has_q & (w.abs().amax(dim=-1) == 0)).any():
                raise ValueError(
                    f"Reconstructed embedding weights underflowed to all-zero for non-zero row(s) in {pname}"
                )
            setattr(target_mod, attr, nn.Parameter(w, requires_grad=False))
            if "ngram_embedding" in pname:
                _cpu_ngram_parents.add(p_nm.rpartition(".")[0] if ".shard_" in p_nm else p_nm)
        elif k.startswith("__raw__."):
            pname = k[len("__raw__."):]
            p_nm, _, attr = pname.rpartition(".")
            setattr(model.get_submodule(p_nm) if p_nm else model, attr, nn.Parameter(v.to(_dev0), requires_grad=False))
        elif k.startswith("__buf__."):
            bname = k[len("__buf__."):]
            p_nm, _, attr = bname.rpartition(".")
            (model.get_submodule(p_nm) if p_nm else model).register_buffer(attr, v.to(_dev0))
    for nm, mod in model.named_modules():
        if "rotary_emb" in nm and hasattr(mod, "inv_freq"):
            mcfg = getattr(mod, "config", tcfg)
            inv_f, attn_sc = None, None
            if hasattr(mod, "rope_init_fn") and callable(mod.rope_init_fn):
                try:
                    res_r = mod.rope_init_fn(mcfg, device=torch.device("cpu"))
                    inv_f, attn_sc = res_r[0].to(_dev0), res_r[1]
                except Exception:
                    inv_f = None
            if inv_f is None:
                try:
                    fresh = type(mod)(config=mcfg, device=torch.device("cpu"))
                    inv_f = fresh.inv_freq.to(_dev0)
                    attn_sc = getattr(fresh, "attention_scaling", None)
                except Exception:
                    dim = getattr(tcfg, "head_dim", None) or (tcfg.hidden_size // tcfg.num_attention_heads)
                    r_dim = int(dim * getattr(tcfg, "partial_rotary_factor", 1.0))
                    base = getattr(tcfg, "rope_theta", None) or (tcfg.rope_parameters.get("rope_theta", 10000.0) if isinstance(getattr(tcfg, "rope_parameters", None), dict) else 10000.0)
                    inv_f = 1.0 / (float(base) ** (torch.arange(0, r_dim, 2, dtype=torch.float32, device=_dev0) / r_dim))
            mod.register_buffer("inv_freq", inv_f, persistent=False)
            if hasattr(mod, "original_inv_freq"):
                mod.original_inv_freq = inv_f
            if attn_sc is not None and hasattr(mod, "attention_scaling"):
                mod.attention_scaling = attn_sc
    # Support multi-device pipeline sharding when dev is a list/tuple of torch.device!
    devs = list(dev) if isinstance(dev, (list, tuple)) else [dev]
    def _dev_for(key: str) -> torch.device:
        if len(devs) == 1:
            return devs[0]
        import re
        m_l = re.search(r"layers\.(\d+)\.", key)
        if m_l is not None:
            li = int(m_l.group(1))
            n_l = getattr(tcfg, "num_hidden_layers", 64)
            return devs[min(len(devs) - 1, (li * len(devs)) // max(1, n_l))]
        if "embed_tokens" in key:
            return devs[0]
        if "lm_head" in key or key.endswith("norm.weight") or key.endswith(".norm"):
            return devs[-1]
        return devs[0]

    for _np in _cpu_ngram_parents:
        _nm_mod = model.get_submodule(_np)
        def _ng_pre(_m, args_, kwargs_):
            _orig = [None]
            def _to_cpu(o):
                if isinstance(o, torch.Tensor):
                    if _orig[0] is None and o.device.type != "cpu": _orig[0] = o.device
                    return o.cpu()
                if isinstance(o, tuple): return tuple(_to_cpu(x) for x in o)
                if isinstance(o, dict): return {kk: _to_cpu(vv) for kk, vv in o.items()}
                return o
            na, nk = _to_cpu(args_), _to_cpu(kwargs_)
            _m._allint4_ret_dev = _orig[0] or _dev0
            return na, nk
        def _ng_post(_m, args_, out_):
            rd = getattr(_m, "_allint4_ret_dev", _dev0)
            if isinstance(out_, torch.Tensor): return out_.to(rd, non_blocking=True)
            if isinstance(out_, tuple): return tuple(x.to(rd, non_blocking=True) if isinstance(x, torch.Tensor) else x for x in out_)
            return out_
        _nm_mod.register_forward_pre_hook(_ng_pre, with_kwargs=True)
        _nm_mod.register_forward_hook(_ng_post)

    for nm, spec in manifest["layer_specs"].items():
        d_loc = _dev_for(nm)
        p_nm, _, c_nm = nm.rpartition(".")
        parent = model.get_submodule(p_nm) if p_nm else model
        if spec.get("mode") == "s3_router":
            _patch_router_pure_int4(getattr(parent, c_nm), spec, tensors, nm, d_loc)
        elif spec.get("mode") == "moe3d":
            old_m = getattr(parent, c_nm)
            act_fn = getattr(old_m, "act_fn", F.silu)
            setattr(parent, c_nm, Packed3DMoEExperts(spec, tensors, nm, d_loc, act_fn))
        else:
            setattr(parent, c_nm, PackedTriPhaseLinear(spec, tensors, nm, d_loc))

    if len(devs) > 1:
        # Move non-linear params/buffers to their assigned pipeline stage device & attach zero-collective cross-device pre-hooks!
        for k, v in tensors.items():
            if k.startswith("__raw__."):
                pname = k[len("__raw__."):]
                p_nm, _, attr = pname.rpartition(".")
                setattr(model.get_submodule(p_nm) if p_nm else model, attr, nn.Parameter(v.to(_dev_for(pname)), requires_grad=False))
            elif k.startswith("__buf__."):
                bname = k[len("__buf__."):]
                p_nm, _, attr = bname.rpartition(".")
                (model.get_submodule(p_nm) if p_nm else model).register_buffer(attr, v.to(_dev_for(bname)))
        def _mv(obj, d_):
            if isinstance(obj, torch.Tensor): return obj.to(d_)
            if isinstance(obj, tuple): return tuple(_mv(x, d_) for x in obj)
            if isinstance(obj, list): return [_mv(x, d_) for x in obj]
            return obj
        layers_mod = getattr(getattr(model, "model", model), "language_model", getattr(model, "model", model))
        if hasattr(layers_mod, "layers"):
            for li, lyr in enumerate(layers_mod.layers):
                d_l = _dev_for(f"layers.{li}.")
                def _mk_pre(target_d):
                    def _pre(_m, args, kwargs):
                        return _mv(args, target_d), {k_: _mv(v_, target_d) for k_, v_ in kwargs.items()}
                    return _pre
                lyr.register_forward_pre_hook(_mk_pre(d_l), with_kwargs=True)
        if hasattr(layers_mod, "norm"):
            layers_mod.norm.register_forward_pre_hook(lambda _m, a, kw: (_mv(a, devs[-1]), {k_: _mv(v_, devs[-1]) for k_, v_ in kw.items()}), with_kwargs=True)
        if hasattr(model, "lm_head"):
            model.lm_head.register_forward_pre_hook(lambda _m, a, kw: (_mv(a, devs[-1]), {k_: _mv(v_, devs[-1]) for k_, v_ in kw.items()}), with_kwargs=True)
    # Load any extra persistent buffers (e.g., e_score_correction_bias) and materialize remaining meta buffers on target device
    _eb_path = os.path.join(ckpt_dir, "extra_buffers.safetensors")
    _eb_tensors = load_file(_eb_path) if os.path.exists(_eb_path) else {}
    for _mn, _mod in model.named_modules():
        _mdev = None
        for _p in _mod.parameters(recurse=False):
            if not _p.is_meta: _mdev = _p.device; break
        if _mdev is None:
            for _b in _mod.buffers(recurse=False):
                if not _b.is_meta: _mdev = _b.device; break
        if _mdev is None and hasattr(_mod, "_allint4_router"):
            for _b in _mod._allint4_router.buffers():
                if not _b.is_meta: _mdev = _b.device; break
        if _mdev is None:
            _mdev = devs[0]
        for _bn, _buf in list(_mod._buffers.items()):
            if _buf is not None and _buf.is_meta:
                _fk = f"{_mn}.{_bn}" if _mn else _bn
                if _fk in _eb_tensors:
                    _mod._buffers[_bn] = _eb_tensors[_fk].to(_mdev)
                elif _fk in tensors:
                    _mod._buffers[_bn] = tensors[_fk].to(_mdev)
                else:
                    _mod._buffers[_bn] = torch.zeros(_buf.shape, dtype=_buf.dtype, device=_mdev)
    patch_rope_vpu(model)
    patch_qsa_indexer_int4(model)
    patch_glm5_next_pure_int4(model, deltanet_mode=deltanet_mode)
    if manifest.get('has_deltanet', False):
        patch_deltanet_pure_int(model, mode=deltanet_mode)
    rd = int(manifest["auto_rope_dims"])
    # R8-P1-13: Preserve exact PyTorch SDPA keyword API `(query, key, value, ...)` and isolate
    # AllINT4 dispatch strictly to THIS packed model's own attention execution so nested native
    # HF models called inside hooks/callbacks on `model` or `model.model` stay 100% native!
    import contextvars as _cv
    import inspect as _inspect
    if not hasattr(F, "_allint4_orig_sdpa"):
        F._allint4_orig_sdpa = F.scaled_dot_product_attention
        F._allint4_active_rd = _cv.ContextVar("_allint4_active_rd", default=None)
        try:
            _orig_sdpa_params = _inspect.signature(F._allint4_orig_sdpa).parameters
            _orig_sdpa_has_gqa = "enable_gqa" in _orig_sdpa_params
        except (TypeError, ValueError):
            _orig_sdpa_has_gqa = True

        def _allint4_model_scoped_sdpa(
            query,
            key,
            value,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=False,
            scale=None,
            enable_gqa=False,
            *args,
            **kwargs,
        ):
            active_rd = F._allint4_active_rd.get()
            if active_rd is not None:
                return allint4_sdpa_dispatch(
                    query, key, value, rope_dims=active_rd, attn_mask=attn_mask,
                    dropout_p=dropout_p, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa,
                )
            if (hasattr(key, "layer") and hasattr(key.layer, "unpack_chunk")) or (hasattr(value, "layer") and hasattr(value.layer, "unpack_chunk")):
                return allint4_sdpa_dispatch(
                    query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                    is_causal=is_causal, scale=scale, enable_gqa=enable_gqa,
                )
            if _orig_sdpa_has_gqa or enable_gqa:
                return F._allint4_orig_sdpa(
                    query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                    is_causal=is_causal, scale=scale, enable_gqa=enable_gqa, *args, **kwargs,
                )
            return F._allint4_orig_sdpa(
                query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                is_causal=is_causal, scale=scale, *args, **kwargs,
            )

        F.scaled_dot_product_attention = _allint4_model_scoped_sdpa

    # Prefer Transformers' per-model `ALL_ATTENTION_FUNCTIONS` + `ALL_MASK_ATTENTION_FUNCTIONS`
    # dispatch when available: sets `active_rd` ONLY around `sdpa_attention_forward` (ZERO
    # contamination of any user hook!) while preserving full 2D/4D/sliding-window mask creation!
    _bound_via_attn_registry = False
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        try:
            from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
        except ImportError:
            ALL_MASK_ATTENTION_FUNCTIONS = None
        _base_sdpa_fn = ALL_ATTENTION_FUNCTIONS.get("sdpa")
        _base_sdpa_mask_fn = (
            ALL_MASK_ATTENTION_FUNCTIONS.get("sdpa")
            if ALL_MASK_ATTENTION_FUNCTIONS is not None
            else None
        )
        _mask_registry_ok = (ALL_MASK_ATTENTION_FUNCTIONS is None) or (_base_sdpa_mask_fn is not None)
        _cfg_obj = getattr(model, "config", None)
        _cur_impl = getattr(_cfg_obj, "_attn_implementation", None) if _cfg_obj is not None else None
        _impl_key = f"allint4_sdpa_rd{rd}"
        if (
            _base_sdpa_fn is not None
            and _mask_registry_ok
            and _cfg_obj is not None
            and _cur_impl in (None, "sdpa", _impl_key)
        ):
            _attn_global = getattr(ALL_ATTENTION_FUNCTIONS, "_global_mapping", None)
            if (_impl_key not in ALL_ATTENTION_FUNCTIONS) or (
                _attn_global is not None and _impl_key not in _attn_global
            ):
                def _make_scoped_attn_fn(bound_rd: int, base_fn):
                    def _scoped_sdpa_attn_fn(*a, **kw):
                        tok = F._allint4_active_rd.set(bound_rd)
                        try:
                            return base_fn(*a, **kw)
                        finally:
                            F._allint4_active_rd.reset(tok)
                    return _scoped_sdpa_attn_fn
                _scoped_fn = _make_scoped_attn_fn(rd, _base_sdpa_fn)
                if hasattr(ALL_ATTENTION_FUNCTIONS, "register"):
                    ALL_ATTENTION_FUNCTIONS.register(_impl_key, _scoped_fn)
                else:
                    ALL_ATTENTION_FUNCTIONS[_impl_key] = _scoped_fn
            if ALL_MASK_ATTENTION_FUNCTIONS is not None:
                _mask_global = getattr(ALL_MASK_ATTENTION_FUNCTIONS, "_global_mapping", None)
                if (_impl_key not in ALL_MASK_ATTENTION_FUNCTIONS) or (
                    _mask_global is not None and _impl_key not in _mask_global
                ):
                    if hasattr(ALL_MASK_ATTENTION_FUNCTIONS, "register"):
                        ALL_MASK_ATTENTION_FUNCTIONS.register(_impl_key, _base_sdpa_mask_fn)
                    else:
                        ALL_MASK_ATTENTION_FUNCTIONS[_impl_key] = _base_sdpa_mask_fn
            _cfg_obj._attn_implementation = _impl_key
            _tcfg_obj = (
                _cfg_obj.get_text_config()
                if hasattr(_cfg_obj, "get_text_config")
                else getattr(_cfg_obj, "text_config", None)
            )
            if _tcfg_obj is not None and getattr(_tcfg_obj, "_attn_implementation", None) in (None, "sdpa"):
                _tcfg_obj._attn_implementation = _impl_key
            for _sub in model.modules():
                _scfg = getattr(_sub, "config", None)
                if _scfg is not None and getattr(_scfg, "_attn_implementation", None) in (None, "sdpa"):
                    _scfg._attn_implementation = _impl_key
            _bound_via_attn_registry = True
    except Exception:
        _bound_via_attn_registry = False

    if not _bound_via_attn_registry:
        # Fallback for custom/legacy models without ALL_ATTENTION_FUNCTIONS:
        # bind ONLY on leaf attention submodules (NEVER on `model` or `model.model`),
        # so pre-hooks on `model` / `model.model` / decoder layers run with `active_rd=None`.
        def _bind_rd_forward(mod, mod_rd: int):
            orig_fwd = mod.forward

            def _scoped_forward(*args, **kwargs):
                tok = F._allint4_active_rd.set(mod_rd)
                try:
                    return orig_fwd(*args, **kwargs)
                finally:
                    F._allint4_active_rd.reset(tok)

            mod.forward = _scoped_forward

        _attn_bound = 0
        for _mname, _mmod in model.named_modules():
            if not _mname:
                continue
            _leaf = _mname.rsplit(".", 1)[-1].lower()
            _is_attn_leaf = (
                _leaf in ("self_attn", "attn", "attention")
                or (hasattr(_mmod, "q_proj") and hasattr(_mmod, "k_proj") and hasattr(_mmod, "v_proj"))
                or hasattr(_mmod, "qkv_proj")
            )
            if _is_attn_leaf:
                _bind_rd_forward(_mmod, rd)
                _attn_bound += 1
        if _attn_bound == 0:
            _bind_rd_forward(model, rd)
    # R10-P1-10: Propagate active user attention_mask to AllINT4KVLayer.update() so masked padding
    # tokens are excluded from Blk32 min/max sealing (0.0 masked-token leakage across sealed blocks),
    # without ever touching F._allint4_active_rd!
    def _wrap_kv_mask_forward(mod):
        orig_fwd = mod.forward

        def _kv_mask_fwd(*args, **kwargs):
            am = kwargs.get("attention_mask", None)
            if am is None and len(args) > 1 and isinstance(args[1], torch.Tensor):
                am = args[1]
            if isinstance(am, torch.Tensor) and _ACTIVE_KV_VALID_MASK.get() is None:
                tok = _ACTIVE_KV_VALID_MASK.set(am)
                try:
                    return orig_fwd(*args, **kwargs)
                finally:
                    _ACTIVE_KV_VALID_MASK.reset(tok)
            return orig_fwd(*args, **kwargs)

        mod.forward = _kv_mask_fwd

    _wrap_kv_mask_forward(model)
    if hasattr(model, "model") and isinstance(model.model, nn.Module) and model.model is not model:
        _wrap_kv_mask_forward(model.model)
    model._allint4_rope_dims = rd
    model._allint4_has_deltanet = manifest.get('has_deltanet', False)
    return model, manifest, round(time.time() - t0, 2)


def make_allint4_cache(model):
    """Create a physical uint8 AllINT4DynamicCache matching the model's auto-detected d_RoPE."""
    return AllINT4DynamicCache(rope_dims=getattr(model, '_allint4_rope_dims', 16))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prompt", default="Explain why memory bandwidth dominates LLM decoding in 2 sentences.")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--device-map", choices=["single", "auto"], default="single", help="single GPU/CPU or auto balanced layer-sharding across all visible GPUs/XPUs")
    ap.add_argument("--devices", default="", help="Optional comma-separated devices e.g. cuda:0,cuda:1 (overrides --device-map)")
    ap.add_argument("--sandbox", action="store_true")
    ap.add_argument("--deltanet-mode", choices=["exact", "chunk"], default="exact")
    ap.add_argument("--trust-remote-code", action="store_true",
                    help="Allow execution of custom Hugging Face code. Only for reviewed models.")
    args = ap.parse_args()
    if args.devices.strip():
        dev = [torch.device(d.strip()) for d in args.devices.split(",") if d.strip()]
    elif args.device_map == "auto" and torch.cuda.is_available() and torch.cuda.device_count() > 1:
        dev = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
    else:
        dev = torch.device("cuda:0" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu")
    _dev0 = dev[0] if isinstance(dev, (list, tuple)) else dev
    tok = AutoTokenizer.from_pretrained(args.ckpt, trust_remote_code=args.trust_remote_code)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model, manifest, load_s = load_packed_model(args.ckpt, dev, deltanet_mode=args.deltanet_mode,
                                               trust_remote_code=args.trust_remote_code)
    inp = tok(args.prompt, return_tensors="pt").to(_dev0)
    BACKEND.reset_audit()
    sb = AllINT4Sandbox(strict=True) if args.sandbox else None
    with torch.no_grad():
        if sb is not None:
            with sb:
                out = model.generate(**inp, max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        else:
            out = model.generate(**inp, max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
    b_info = f"banned={sb.banned_aten_float_gemm_calls}/{sb.banned_aten_sdpa_calls}" if sb else "sandbox=off"
    print(f"[allint4_kit/run] {manifest['source_model']} | dev={dev} | load={load_s}s | int_mm={BACKEND.int_mm_calls} | d_RoPE={manifest['auto_rope_dims']} | {b_info}")
    print("Output:", tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True))

if __name__ == "__main__":
    main()
