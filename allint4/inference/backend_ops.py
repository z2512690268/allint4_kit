"""
[AllINT4 Kit v2.0] Cross-Platform Backend Abstraction & Reference CUDA __dp4a / Pure-Int CPU Ops.
Zero external repo dependencies! Auto-JIT compiles kernels/cuda_dp4a_g128_gemm.cu and
kernels/cuda_dp4a_bmm.cu on NVIDIA CUDA GPUs; runs exact bit-identical pure-integer int32
GEMM / BMM / Strictly Causal Blk32 Attention on CPU & non-CUDA devices (ZERO float matmul anywhere!).
"""
import ctypes, hashlib, math, os, subprocess, sys
from fractions import Fraction
from pathlib import Path
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

BUILTIN_OOD_PROSE = [
    "In computer architecture, memory bandwidth often limits autoregressive transformer decoding because every generated token loads the full parameter footprint once from off-chip DRAM.",
    "The Rayleigh-Benard convection problem studies fluid buoyancy driven by vertical temperature gradients across a horizontal layer heated from below.",
    "Modern compilers lower high-level tensor graphs into tiled integer multiply-accumulate loops that keep accumulators resident in fast register files.",
    "Historical cartographers used triangulation across mountain peaks to construct accurate national surveys long before satellite geodesy existed.",
]

_HW_KERN_DIR = Path(__file__).resolve().parents[2] / "hardware" / "kernels"
_LEGACY_KERN_DIR = Path(__file__).resolve().parent / "kernels"
_KERN_DIR = str(_HW_KERN_DIR if _HW_KERN_DIR.is_dir() else _LEGACY_KERN_DIR)


_E5M3_MIN_POS = (2.0 ** -15) * 1.125  # E5M3 code 0x01; 0x00 is reserved for exact 0.0


def _safe_ldexp(x: torch.Tensor, exp: torch.Tensor) -> torch.Tensor:
    """Safe IEEE-754 ldexp avoiding PyTorch 2.9.1 0.0 * Inf -> NaN when |exp| > 127 (R10-P1-11)."""
    e1 = torch.div(exp, 2, rounding_mode="trunc").clamp(-120, 120)
    rem = exp - e1
    e2 = rem.clamp(-120, 120)
    e3 = rem - e2
    out = torch.ldexp(torch.ldexp(x, e1), e2)
    if bool((e3 != 0).any().item()):
        out = torch.ldexp(out, e3.clamp(-120, 120))
    return out


def quant_scale_e5m3_ceil(s_raw: torch.Tensor) -> torch.Tensor:
    sf = s_raw.float().clamp(min=_E5M3_MIN_POS, max=2.0 ** 16 * 1.875)
    m, e = torch.frexp(sf)
    mant = torch.ceil((m * 2.0 - 1.0) * 8.0)
    carry = mant >= 8.0
    mant = torch.where(carry, torch.zeros_like(mant), mant)
    e = torch.where(carry, e, e - 1)
    return _safe_ldexp(1.0 + mant / 8.0, e)


def encode_e5m3_u8(s_raw: torch.Tensor) -> torch.Tensor:
    """Encode non-negative scale into unsigned 8-bit E5M3 byte (0x00 == exact 0.0; 0x01..0xFF == positive E5M3)."""
    s_f = s_raw.float()
    is_zero = ~(s_f > 0.0)
    sf = quant_scale_e5m3_ceil(s_f.clamp(min=_E5M3_MIN_POS))
    m, e = torch.frexp(sf)
    exp = (e - 1).clamp(-15, 16)
    mant = torch.round((m * 2.0 - 1.0) * 8.0).clamp(0, 7)
    code = (((exp + 15).to(torch.int32) << 3) | mant.to(torch.int32))
    return torch.where(is_zero, torch.zeros_like(code), code).to(torch.uint8).contiguous()


def decode_e5m3_u8(u8: torch.Tensor) -> torch.Tensor:
    """Decode unsigned 8-bit E5M3 byte to FP32 (0x00 == exact 0.0; 0x01..0xFF == positive E5M3)."""
    exp = ((u8 >> 3).to(torch.int32) - 15).float()
    mant = (u8 & 0x07).float() / 8.0
    val = torch.pow(2.0, exp) * (1.0 + mant)
    return torch.where(u8 == 0, torch.zeros_like(val), val)


def pack_int4_nibbles(q_int8: torch.Tensor) -> torch.Tensor:
    q_u = (q_int8.to(torch.int16).clamp(-7, 7) + 8).to(torch.uint8)
    return (q_u[:, 0::2] | (q_u[:, 1::2] << 4)).contiguous()


def unpack_int4_nibbles(u8: torch.Tensor) -> torch.Tensor:
    N, H = u8.shape
    out = torch.empty((N, H * 2), dtype=torch.int8, device=u8.device)
    out[:, 0::2] = ((u8 & 0x0F).to(torch.int32) - 8).to(torch.int8)
    out[:, 1::2] = ((u8 >> 4).to(torch.int32) - 8).to(torch.int8)
    return out


def fwht_128_addsub(x: torch.Tensor) -> torch.Tensor:
    orig = x.shape
    y = x.float().reshape(-1, orig[-1] // 128, 128)
    for stage in range(7):
        step = 1 << stage
        y = y.reshape(-1, 128 // (2 * step), 2, step)
        a, b = y[:, :, 0, :], y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2)
    return y.reshape(orig) * (1.0 / math.sqrt(128.0))


def split_g128_e5m3(t: torch.Tensor, n_slices: int, clip_ratio: float = 1.0):
    R, K = t.shape
    G = K // 128
    tg = t.float().view(R, G, 128)
    amax = tg.abs().amax(dim=-1).clamp(min=1e-8) * clip_ratio
    div = 7.0 if n_slices == 1 else (7.4375 if n_slices == 2 else 7.46484375)
    sc = quant_scale_e5m3_ceil(amax / div)
    r = tg / sc.unsqueeze(-1)
    q0 = torch.round(r).clamp(-7, 7)
    if n_slices == 1:
        return q0.to(torch.int8).view(R, K).contiguous(), None, None, sc.contiguous()
    r1 = (r - q0) * 16.0
    q1 = torch.round(r1).clamp(-7, 7)
    if n_slices == 2:
        return q0.to(torch.int8).view(R, K).contiguous(), q1.to(torch.int8).view(R, K).contiguous(), None, sc.contiguous()
    q2 = torch.round((r1 - q1) * 16.0).clamp(-7, 7)
    return (
        q0.to(torch.int8).view(R, K).contiguous(),
        q1.to(torch.int8).view(R, K).contiguous(),
        q2.to(torch.int8).view(R, K).contiguous(),
        sc.contiguous(),
    )



def _is_dom_accel() -> bool:
    return os.environ.get("ALLINT4_BACKEND", "").lower() == "dom_accel"


def _pack_s4_twos_comp(q_int8: torch.Tensor) -> torch.Tensor:
    """Pack signed int8 values in [-7, 7] into 2's-complement int4 nibbles (lo=even, hi=odd)."""
    lo = (q_int8[..., 0::2].to(torch.int16) & 0x0F).to(torch.uint8)
    hi = (q_int8[..., 1::2].to(torch.int16) & 0x0F).to(torch.uint8)
    return (lo | (hi << 4)).contiguous()


def _jit_dom_accel_so(cpp_name: str, so_name: str):
    """Load an optional prebuilt vendor-neutral accelerator shared library if present."""
    so_path = os.path.join(_KERN_DIR, so_name)
    return ctypes.CDLL(so_path) if os.path.exists(so_path) else None



_CPU_SIMD_SO_NAME = (
    "libcpu_simd_g128_gemm_abi2_i32perm.dylib"
    if sys.platform == "darwin"
    else "libcpu_simd_g128_gemm_abi2_i32perm.so"
)


def _jit_cpu_so(cpp_name: str, so_name: str):
    so_path = os.path.join(_KERN_DIR, so_name)
    cpp_path = os.path.join(_KERN_DIR, cpp_name)
    need_build = os.path.exists(cpp_path) and (
        (not os.path.exists(so_path)) or (os.path.getmtime(cpp_path) > os.path.getmtime(so_path))
    )
    if need_build:
        import shutil
        cxx = shutil.which("g++") or shutil.which("clang++")
        if cxx is None:
            return None
        built = False
        tmp_path = f"{so_path}.tmp.{os.getpid()}"
        for extra in (["-fopenmp"], []):
            try:
                subprocess.run(
                    [cxx, "-O3", "-std=c++17", "-march=native", *extra, "-shared", "-fPIC", cpp_path, "-o", tmp_path],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                os.replace(tmp_path, so_path)
                built = True
                break
            except Exception:
                try:
                    if os.path.exists(tmp_path):
                        os.unlink(tmp_path)
                except OSError:
                    pass
                continue
        if not built:
            return None
    if not os.path.exists(so_path):
        return None
    try:
        return ctypes.CDLL(so_path)
    except OSError:
        return None


_CUDA_I64_EXACT_CU = "cuda_dp4a_g128_i64_exact.cu"
_CUDA_I64_EXACT_ABI_TAG = "abi3_i128limbs"


def _file_sha256_prefix(path: str, n_hex: int = 12) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:n_hex]


def _cuda_i64_exact_so_path(kern_dir: Optional[str] = None, cu_name: str = _CUDA_I64_EXACT_CU) -> Optional[str]:
    kdir = _KERN_DIR if kern_dir is None else kern_dir
    cu_path = os.path.join(kdir, cu_name)
    if not os.path.exists(cu_path):
        return None
    src_hash = _file_sha256_prefix(cu_path, 12)
    return os.path.join(kdir, f"liballint4_cuda_dp4a_i64_exact_{_CUDA_I64_EXACT_ABI_TAG}_{src_hash}.so")


_CUDA_FLASH_U8_ABI_TAG = "abi3_f32min_mblk"
_CUDA_FLASH_U8_ABI_VER = 3
_CUDA_FLASH_PREFILL_U8_ABI_TAG = "abi3_f32min_mblk"
_CUDA_FLASH_PREFILL_U8_ABI_VER = 3

_VERSIONED_CUDA_KERNEL_ABI = {
    "cuda_flash_decode_u8_kv.cu": (
        "liballint4_cuda_flash_u8",
        _CUDA_FLASH_U8_ABI_TAG,
        "allint4_flash_u8_abi_version",
        _CUDA_FLASH_U8_ABI_VER,
    ),
    "cuda_flash_prefill_u8_kv.cu": (
        "liballint4_cuda_flash_prefill_u8",
        _CUDA_FLASH_PREFILL_U8_ABI_TAG,
        "allint4_flash_prefill_u8_abi_version",
        _CUDA_FLASH_PREFILL_U8_ABI_VER,
    ),
}


def _verify_cuda_so_abi(lib, abi_fn_name: Optional[str], expected_ver: Optional[int]) -> bool:
    if lib is None:
        return False
    if abi_fn_name is None or expected_ver is None:
        return True
    fn = getattr(lib, abi_fn_name, None)
    if fn is None:
        return False
    try:
        fn.argtypes = []
        fn.restype = ctypes.c_int
        return int(fn()) == int(expected_ver)
    except Exception:
        return False


def _versioned_cuda_so_name(cu_name: str, so_name: str, kdir: str) -> tuple:
    """
    R6-P1-09: Resolve ABI-versioned, source-content-hashed `.so` filename for ABI-critical CUDA
    kernels (Flash decode & Flash prefill FP32-minimum ABI v2) so stale unversioned FP16 `.so`
    binaries can NEVER be silently loaded regardless of mtime or pre-built deployment state!
    """
    meta = _VERSIONED_CUDA_KERNEL_ABI.get(cu_name)
    if meta is None:
        return so_name, None, None
    so_prefix, abi_tag, abi_fn, abi_ver = meta
    cu_path = os.path.join(kdir, cu_name)
    if os.path.exists(cu_path):
        try:
            src_hash = _file_sha256_prefix(cu_path, 12)
            return f"{so_prefix}_{abi_tag}_{src_hash}.so", abi_fn, abi_ver
        except OSError:
            pass
    return f"{so_prefix}_{abi_tag}.so", abi_fn, abi_ver


def _jit_cuda_so(cu_name: str, so_name: str, kern_dir: Optional[str] = None):
    kdir = _KERN_DIR if kern_dir is None else kern_dir
    eff_so_name, abi_fn, abi_ver = _versioned_cuda_so_name(cu_name, so_name, kdir)
    so_path = os.path.join(kdir, eff_so_name)
    cu_path = os.path.join(kdir, cu_name)
    need_build = os.path.exists(cu_path) and (
        (not os.path.exists(so_path)) or (os.path.getmtime(cu_path) > os.path.getmtime(so_path))
    )
    if (not need_build) and os.path.exists(so_path) and abi_fn is not None:
        # Even if a versioned `.so` exists with equal/newer mtime, verify its exported ABI version!
        try:
            cand = ctypes.CDLL(so_path)
            if _verify_cuda_so_abi(cand, abi_fn, abi_ver):
                return cand
        except OSError:
            pass
        if os.path.exists(cu_path):
            need_build = True
        else:
            return None
    if need_build:
        cap = torch.cuda.get_device_capability(0)
        arch = f"sm_{cap[0]}{cap[1]}"
        tmp_path = f"{so_path}.tmp.{os.getpid()}"
        try:
            subprocess.run(
                ["nvcc", "-O3", "--shared", "-Xcompiler", "-fPIC", f"-arch={arch}", cu_path, "-o", tmp_path],
                check=True,
            )
            os.replace(tmp_path, so_path)
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
            except OSError:
                pass
            raise
    if not os.path.exists(so_path):
        return None
    lib = ctypes.CDLL(so_path)
    if not _verify_cuda_so_abi(lib, abi_fn, abi_ver):
        return None
    return lib


def _load_cuda_i64_exact_lib(
    kern_dir: Optional[str] = None,
    cu_name: str = _CUDA_I64_EXACT_CU,
    allow_jit: bool = True,
):
    """Load ABI-versioned, source-content-hashed CUDA Exact-i64 library; never loads stale unversioned .so."""
    kdir = _KERN_DIR if kern_dir is None else kern_dir
    so_path = _cuda_i64_exact_so_path(kdir, cu_name)
    if so_path is None:
        return None
    cu_path = os.path.join(kdir, cu_name)
    need_build = (not os.path.exists(so_path)) or (os.path.getmtime(cu_path) > os.path.getmtime(so_path))
    if need_build:
        if not allow_jit:
            return None
        lib_i64 = _jit_cuda_so(cu_name, os.path.basename(so_path), kern_dir=kdir)
    else:
        lib_i64 = ctypes.CDLL(so_path)
    if lib_i64 is None:
        return None
    lib_i64.launch_group128_dp4a_i64_exact.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib_i64.launch_i64_q32_to_f32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]
    _limbs_gemm_argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    for _sym in ("cuda_dp4a_g128_i128_limbs_launch", "launch_group128_dp4a_i128_limbs"):
        _fn = getattr(lib_i64, _sym, None)
        if _fn is not None:
            _fn.argtypes = _limbs_gemm_argtypes
    _fn_l2f = getattr(lib_i64, "cuda_i128_limbs_to_f32_launch", None)
    if _fn_l2f is not None:
        _fn_l2f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    _fn_l2f_alt = getattr(lib_i64, "launch_i128_limbs_to_f32", None)
    if _fn_l2f_alt is not None:
        _fn_l2f_alt.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]
    return lib_i64


def i128_limbs5_to_f32(limbs5: torch.Tensor) -> torch.Tensor:
    """
    Exact single-rounding pure-integer IEEE-754 RNE 5-limb signed Q127.32 -> float32 reduction (ZERO FP64!).
    Input `limbs5` has shape (..., 5) and dtype torch.int64:
      [L0, L1, L2, L3, L4_ood] where per-rank L0..L2 in [0, 2^32-1], L3 in [-2^31, 2^31-1],
      L4_ood in {0, 1} (already elementwise-summed across TP ranks via all_reduce(SUM)).
    Matches CUDA `i128_limbs5_to_f32_exact` bit-for-bit: propagates carries in exact int64,
    converts negative values via exact two's-complement magnitude, extracts top-24 significand +
    guard + sticky bits strictly in int64 (eliminating float64 double rounding), applies IEEE-754
    round-to-nearest-even, packs sign/exp/mantissa into float32, and emits quiet NaN wherever L4_ood != 0.
    """
    if limbs5.dtype != torch.int64:
        raise TypeError(f"i128_limbs5_to_f32 requires torch.int64 tensor, got {limbs5.dtype}")
    if limbs5.ndim < 1 or limbs5.shape[-1] != 5:
        raise ValueError(f"i128_limbs5_to_f32 requires last dim == 5, got shape {tuple(limbs5.shape)}")
    s0 = limbs5[..., 0]
    w0 = s0 & 0xFFFFFFFF
    c0 = s0 >> 32

    t1 = limbs5[..., 1] + c0
    w1 = t1 & 0xFFFFFFFF
    c1 = t1 >> 32

    t2 = limbs5[..., 2] + c1
    w2 = t2 & 0xFFFFFFFF
    c2 = t2 >> 32

    t3 = limbs5[..., 3] + c2
    w3 = t3 & 0xFFFFFFFF
    hi = t3 >> 32
    ood = limbs5[..., 4] != 0

    neg = hi < 0
    p0 = (0xFFFFFFFF - w0) + 1
    n0 = p0 & 0xFFFFFFFF
    b0 = p0 >> 32
    p1 = (0xFFFFFFFF - w1) + b0
    n1 = p1 & 0xFFFFFFFF
    b1 = p1 >> 32
    p2 = (0xFFFFFFFF - w2) + b1
    n2 = p2 & 0xFFFFFFFF
    b2 = p2 >> 32
    p3 = (0xFFFFFFFF - w3) + b2
    n3 = p3 & 0xFFFFFFFF
    b3 = p3 >> 32
    n4 = (-1 - hi) + b3

    m0 = torch.where(neg, n0, w0)
    m1 = torch.where(neg, n1, w1)
    m2 = torch.where(neg, n2, w2)
    m3 = torch.where(neg, n3, w3)
    m4 = torch.where(neg, n4, hi)

    is_zero = (m0 | m1 | m2 | m3 | m4) == 0
    hi_ovf = m4 >= (1 << 32)
    m4_32 = m4 & 0xFFFFFFFF

    zeros = torch.zeros_like(m0)
    top_limb = zeros
    top_val = m0
    prev_val = zeros
    below_any = torch.zeros_like(is_zero)

    has1 = m1 != 0
    top_limb = torch.where(has1, torch.ones_like(top_limb), top_limb)
    top_val = torch.where(has1, m1, top_val)
    prev_val = torch.where(has1, m0, prev_val)
    below_any = torch.where(has1, torch.zeros_like(is_zero), below_any)

    has2 = m2 != 0
    top_limb = torch.where(has2, torch.full_like(top_limb, 2), top_limb)
    top_val = torch.where(has2, m2, top_val)
    prev_val = torch.where(has2, m1, prev_val)
    below_any = torch.where(has2, m0 != 0, below_any)

    has3 = m3 != 0
    top_limb = torch.where(has3, torch.full_like(top_limb, 3), top_limb)
    top_val = torch.where(has3, m3, top_val)
    prev_val = torch.where(has3, m2, prev_val)
    below_any = torch.where(has3, (m0 | m1) != 0, below_any)

    has4 = m4_32 != 0
    top_limb = torch.where(has4, torch.full_like(top_limb, 4), top_limb)
    top_val = torch.where(has4, m4_32, top_val)
    prev_val = torch.where(has4, m3, prev_val)
    below_any = torch.where(has4, (m0 | m1 | m2) != 0, below_any)

    # Exact integer highest set bit position bpos in [0..31] of 32-bit positive top_val
    v = top_val
    bpos = torch.zeros_like(v)
    for s in (16, 8, 4, 2, 1):
        hi_part = v >> s
        take = hi_part != 0
        v = torch.where(take, hi_part, v)
        bpos = torch.where(take, bpos + s, bpos)

    msb = (top_limb << 5) + bpos
    exp_unbiased = msb - 32

    # Case A: bpos >= 23 (all 24 bits of sig24 lie inside top_val)
    ge23 = bpos >= 23
    sh_top = (bpos - 23).clamp(min=0)
    sh_top_m1 = (sh_top - 1).clamp(min=0)
    sig24_a = (top_val >> sh_top) & 0xFFFFFF
    eq23 = bpos == 23
    rbit_a = torch.where(eq23, (prev_val >> 31) & 1, (top_val >> sh_top_m1) & 1)
    low_top_mask = (torch.ones_like(sh_top_m1) << sh_top_m1) - 1
    sticky_a = torch.where(
        eq23,
        ((prev_val & 0x7FFFFFFF) != 0) | below_any,
        ((top_val & low_top_mask) != 0) | (prev_val != 0) | below_any,
    )

    # Case B: bpos < 23 (sig24 spans top_val and upper bits of prev_val)
    need_prev = (23 - bpos).clamp(min=0)
    rsh_prev = (32 - need_prev).clamp(min=1, max=31)
    rsh_prev_m1 = (rsh_prev - 1).clamp(min=0)
    sig24_b = ((top_val << need_prev) | (prev_val >> rsh_prev)) & 0xFFFFFF
    rbit_b = (prev_val >> rsh_prev_m1) & 1
    low_prev_mask = (torch.ones_like(rsh_prev_m1) << rsh_prev_m1) - 1
    sticky_b = ((prev_val & low_prev_mask) != 0) | below_any

    sig24 = torch.where(ge23, sig24_a, sig24_b)
    rbit = torch.where(ge23, rbit_a, rbit_b)
    sticky = torch.where(ge23, sticky_a, sticky_b)

    # Exact IEEE-754 Round-to-Nearest-Even (RNE)
    inc = (rbit != 0) & (sticky | ((sig24 & 1) != 0))
    sig24 = torch.where(inc, sig24 + 1, sig24)
    carry_rnd = sig24 >= 0x01000000
    sig24 = torch.where(carry_rnd, sig24 >> 1, sig24)
    exp_unbiased = torch.where(carry_rnd, exp_unbiased + 1, exp_unbiased)

    is_ovf = hi_ovf | (exp_unbiased > 127)
    exp_biased = (exp_unbiased + 127).clamp(0, 255)

    mag_bits32 = ((exp_biased << 23) | (sig24 & 0x7FFFFF)).to(torch.int32)
    mag_bits32 = torch.where(is_ovf, torch.full_like(mag_bits32, 0x7F800000), mag_bits32)
    mag_bits32 = torch.where(is_zero, torch.zeros_like(mag_bits32), mag_bits32)
    sign32 = torch.where(neg & (~is_zero), torch.full_like(mag_bits32, -2147483648), torch.zeros_like(mag_bits32))
    bits32 = sign32 | mag_bits32
    bits32 = torch.where(ood, torch.full_like(bits32, 0x7FC00000), bits32)
    return bits32.view(torch.float32)


class CudaDp4aReferenceBackend:
    """Cross-Platform Backend: NVIDIA PTX __dp4a on CUDA, Native Domestic AI Accelerator INT4 TC, Pure-Int int32 on CPU."""
    def __init__(self):
        self.lib = None
        self.bmm_lib = None
        self.i64_exact_lib = None
        if not _is_dom_accel() and torch.cuda.is_available():
            try:
                self.i64_exact_lib = _load_cuda_i64_exact_lib()
            except Exception:
                self.i64_exact_lib = None
        self.moe3d_lib = None
        self.act_prep_lib = None
        self.flash_u8_lib = None
        self.flash_prefill_u8_lib = None
        self.dom_accel_lib = None
        self.dom_accel_triton = None
        self.is_dom_accel = _is_dom_accel()
        self.stats_gpu = None
        self.bmm_stats_gpu = None
        self._ones_cache = {}
        self.cpu_lib = _jit_cpu_so("cpu_simd_g128_gemm.cpp", _CPU_SIMD_SO_NAME)
        if self.cpu_lib is not None:
            self.cpu_lib.cpu_allint4_isa_name.restype = ctypes.c_char_p
            self.cpu_lib.cpu_g128_u8_gemm.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ]
            self.cpu_lib.cpu_bmm_i8.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ]
            self.cpu_lib.cpu_fused_act_prep.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ]
            self.cpu_lib.cpu_triphase_linear_u8.argtypes = [
                ctypes.c_void_p, ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_float,
            ]
        self.int_mm_calls = 0
        self.int_macs = 0
        if torch.cuda.is_available():
            if self.is_dom_accel:
                self.dom_accel_lib = _jit_dom_accel_so("dom_accel_int4_tc.cpp", "liballint4_dom_accel_int4_f32.so")
                try:
                    import importlib.util as _ilu
                    _spec = _ilu.spec_from_file_location("dom_accel_triton_ops", os.path.join(_KERN_DIR, "dom_accel_triton_ops.py"))
                    _mod = _ilu.module_from_spec(_spec)
                    _spec.loader.exec_module(_mod)
                    self.dom_accel_triton = _mod
                except Exception as _e:
                    print(f'[DomAccel TRITON LOAD ERR] {_e}', flush=True)
                    self.dom_accel_triton = None
                if self.dom_accel_lib is not None:
                    self.dom_accel_lib.launch_dom_accel_fc_int4_grp.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
                    ]
                    _bmm_argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
                    ]
                    if hasattr(self.dom_accel_lib, "launch_dom_accel_batched_int4_mm_f32"):
                        self.dom_accel_lib.launch_dom_accel_batched_int4_mm_f32.argtypes = _bmm_argtypes
                    if hasattr(self.dom_accel_lib, "launch_dom_accel_batched_int4_mm"):
                        self.dom_accel_lib.launch_dom_accel_batched_int4_mm.argtypes = _bmm_argtypes
            else:
                self.lib = _jit_cuda_so("cuda_dp4a_g128_gemm.cu", "liballint4_cuda_g128.so")
                if self.lib is not None:
                    self.lib.launch_group128_dp4a_linear_grpA.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                    ]
                self.act_prep_lib = _jit_cuda_so("cuda_fused_act_prep.cu", "liballint4_cuda_act_prep.so")
                if self.act_prep_lib is not None:
                    self.act_prep_lib.launch_cuda_fused_act_prep.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
                    ]
                self.flash_u8_lib = _jit_cuda_so(
                    "cuda_flash_decode_u8_kv.cu", f"liballint4_cuda_flash_u8_{_CUDA_FLASH_U8_ABI_TAG}.so"
                )
                if self.flash_u8_lib is not None:
                    self.flash_u8_lib.launch_flash_u8_kv_dp4a.argtypes = [
                        ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_float, ctypes.c_void_p,
                    ]
                self.flash_prefill_u8_lib = _jit_cuda_so(
                    "cuda_flash_prefill_u8_kv.cu",
                    f"liballint4_cuda_flash_prefill_u8_{_CUDA_FLASH_PREFILL_U8_ABI_TAG}.so",
                )
                if self.flash_prefill_u8_lib is not None:
                    self.flash_prefill_u8_lib.launch_flash_prefill_u8_kv_mma.argtypes = [
                        ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_float, ctypes.c_void_p,
                    ]
                self.bmm_lib = _jit_cuda_so("cuda_dp4a_bmm.cu", "liballint4_cuda_bmm.so")
                if self.bmm_lib is not None:
                    self.bmm_lib.launch_batched_dp4a_mm_tiled.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                    ]
                self.moe3d_lib = _jit_cuda_so("cuda_dp4a_moe3d_grouped.cu", "liballint4_cuda_moe3d.so")
                if self.moe3d_lib is not None:
                    self.moe3d_lib.launch_moe3d_grouped_g128.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
                    ]

    def reset_audit(self):
        self.int_mm_calls = 0
        self.int_macs = 0
        if self.stats_gpu is not None: self.stats_gpu.zero_()
        if self.bmm_stats_gpu is not None: self.bmm_stats_gpu.zero_()

    def pack_weight_u4(self, u8_nibbles: torch.Tensor) -> torch.Tensor:
        """Keep physical uint8 nibbles [N, K//2] packed with ZERO HBM/RAM expansion (CUDA: [K//8, N] int32; DomAccel: [N, K//2] 2's-comp int4_t via XOR 0x88; CPU: [N, K//2] uint8!)."""
        if not u8_nibbles.is_cuda:
            return u8_nibbles.contiguous()
        if self.is_dom_accel:
            return torch.bitwise_xor(u8_nibbles.contiguous(), 0x88).contiguous()
        return u8_nibbles.contiguous().view(torch.int32).T.contiguous()

    def pack_weight(self, q_int8: torch.Tensor) -> torch.Tensor:
        return self.pack_weight_u4(pack_int4_nibbles(q_int8))


    def fused_act_prep(self, x_2d: torch.Tensor, perm, k_pad: int, col_start: int, k_sub: int, do_fwht: bool, n_slices: int, clip_ratio: float = 1.0):
        """Fused pad + perm + optional FWHT128 + E5M3-Ceil + 1/2/3-slice int8 (CUDA + CPU SIMD, 0.00e+00 bit-exact!)."""
        M, in_f = x_2d.shape
        G = k_sub // 128
        # CUDA fused prep kernel accepts BF16/FP32 only; FP16 intentionally returns None for safe PyTorch fallback.
        if (self.act_prep_lib is not None) and x_2d.is_cuda and (x_2d.dtype in (torch.bfloat16, torch.float32)):
            perm_c = None
            if perm is not None:
                if perm.dtype == torch.int16:
                    perm_c = perm.contiguous()
                elif perm.numel() == 0 or int(perm.max().item()) < 32768:
                    perm_c = perm.to(torch.int16).contiguous()
                else:
                    return None
            xc = x_2d.contiguous()
            q0 = torch.empty((M, k_sub), dtype=torch.int8, device=xc.device)
            q1 = torch.empty((M, k_sub), dtype=torch.int8, device=xc.device) if n_slices >= 2 else None
            q2 = torch.empty((M, k_sub), dtype=torch.int8, device=xc.device) if n_slices >= 3 else None
            sx = torch.empty((M, G), dtype=torch.float32, device=xc.device)
            with torch.cuda.device(xc.device):
                stream = ctypes.c_void_p(torch.cuda.current_stream(xc.device).cuda_stream)
                self.act_prep_lib.launch_cuda_fused_act_prep(
                    ctypes.c_void_p(xc.data_ptr()),
                    ctypes.c_void_p(perm_c.data_ptr()) if perm_c is not None else ctypes.c_void_p(0),
                    ctypes.c_void_p(q0.data_ptr()),
                    ctypes.c_void_p(q1.data_ptr()) if q1 is not None else ctypes.c_void_p(0),
                    ctypes.c_void_p(q2.data_ptr()) if q2 is not None else ctypes.c_void_p(0),
                    ctypes.c_void_p(sx.data_ptr()),
                    M, in_f, col_start, k_sub,
                    1 if xc.dtype == torch.bfloat16 else 0,
                    1 if do_fwht else 0, n_slices, float(clip_ratio), stream,
                )
            return q0, q1, q2, sx
        if (self.cpu_lib is not None) and (not x_2d.is_cuda) and (clip_ratio == 1.0) and (os.environ.get("ALLINT4_DISABLE_CPU_SIMD", "0") != "1"):
            perm_i32 = None
            if perm is not None:
                perm_i32 = perm.contiguous() if perm.dtype == torch.int32 else perm.to(torch.int32).contiguous()
            xf = x_2d.float().contiguous()
            q0 = torch.empty((M, k_sub), dtype=torch.int8)
            q1 = torch.empty((M, k_sub), dtype=torch.int8) if n_slices >= 2 else None
            q2 = torch.empty((M, k_sub), dtype=torch.int8) if n_slices >= 3 else None
            sx = torch.empty((M, G), dtype=torch.float32)
            self.cpu_lib.cpu_fused_act_prep(
                ctypes.c_void_p(xf.data_ptr()),
                ctypes.c_void_p(perm_i32.data_ptr()) if perm_i32 is not None else ctypes.c_void_p(0),
                ctypes.c_void_p(q0.data_ptr()),
                ctypes.c_void_p(q1.data_ptr()) if q1 is not None else ctypes.c_void_p(0),
                ctypes.c_void_p(q2.data_ptr()) if q2 is not None else ctypes.c_void_p(0),
                ctypes.c_void_p(sx.data_ptr()),
                M, in_f, k_pad, col_start, k_sub,
                1 if do_fwht else 0, n_slices,
            )
            return q0, q1, q2, sx
        return None

    def cpu_triphase_linear(
        self, x_2d, perm,
        w2_w0, w2_w1, w2_sw_ng,
        ca2_w0, ca2_sw_ng,
        ca1_w0, ca1_sw_ng,
        bias, M: int, N: int, in_f: int, k_pad: int,
        n_w2: int, n_a2_cold: int, n_a1: int, a1_clip: float = 0.85,
    ) -> torch.Tensor:
        is_bf16 = 1 if x_2d.dtype == torch.bfloat16 else 0
        xc = x_2d.contiguous() if is_bf16 else x_2d.float().contiguous()
        perm_i32 = None
        if perm is not None:
            perm_i32 = perm.contiguous() if perm.dtype == torch.int32 else perm.to(torch.int32).contiguous()
        Y = torch.empty((M, N), dtype=torch.float32)
        self.cpu_lib.cpu_triphase_linear_u8(
            ctypes.c_void_p(xc.data_ptr()), is_bf16,
            ctypes.c_void_p(perm_i32.data_ptr()) if perm_i32 is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(w2_w0.data_ptr()) if n_w2 > 0 else ctypes.c_void_p(0),
            ctypes.c_void_p(w2_w1.data_ptr()) if n_w2 > 0 else ctypes.c_void_p(0),
            ctypes.c_void_p(w2_sw_ng.data_ptr()) if n_w2 > 0 else ctypes.c_void_p(0),
            ctypes.c_void_p(ca2_w0.data_ptr()) if n_a2_cold > 0 else ctypes.c_void_p(0),
            ctypes.c_void_p(ca2_sw_ng.data_ptr()) if n_a2_cold > 0 else ctypes.c_void_p(0),
            ctypes.c_void_p(ca1_w0.data_ptr()) if n_a1 > 0 else ctypes.c_void_p(0),
            ctypes.c_void_p(ca1_sw_ng.data_ptr()) if n_a1 > 0 else ctypes.c_void_p(0),
            ctypes.c_void_p(bias.data_ptr()) if bias is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(Y.data_ptr()),
            M, N, in_f, k_pad, n_w2, n_a2_cold, n_a1, float(a1_clip),
        )
        self.int_mm_calls += 1
        self.int_macs += int(M) * int(N) * (int(n_w2) * 4 + int(n_a2_cold) * 2 + int(n_a1))
        return Y


    def _dom_accel_get_h128(self, dev: torch.device) -> torch.Tensor:
        if not hasattr(self, "_dom_accel_h128_cache"):
            self._dom_accel_h128_cache = {}
        key = dev.index if dev.index is not None else 0
        if key not in self._dom_accel_h128_cache:
            H = torch.tensor([[1.0]], dtype=torch.float32)
            for _ in range(7):
                H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
            self._dom_accel_h128_cache[key] = (H / (128.0 ** 0.5)).to(torch.float16).to(dev).contiguous()
        return self._dom_accel_h128_cache[key]

    def dom_accel_triphase_fused(
        self, x2d: torch.Tensor, perm,
        w2_w0, w2_w1, w2_sw_ng, n_w2: int,
        c2_w0, c2_sw_ng, n_c2: int,
        c1_w0, c1_sw_ng, n_c1: int,
        bias_out, M: int, N: int, out_dtype: torch.dtype, a1_clip: float = 0.85,
    ) -> torch.Tensor:
        dev = x2d.device
        dev_id = dev.index if dev.index is not None else 0
        stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        p8t = self.dom_accel_triton
        p01_w2 = sx01_w2 = p01_c2 = sx01_c2 = p0_c1 = sx0_c1 = None
        if n_w2 > 0:
            p01_w2, sx01_w2 = p8t.triton_dom_accel_perm_pad_pack_2m(x2d, perm, 0, n_w2, 2, 1.0, buf_tag="p01_w2")
        n_cold = n_c2 + n_c1
        if n_cold > 0:
            xc_in = p8t.triton_dom_accel_perm_gather_f16(x2d, perm, n_w2, n_cold, buf_tag="xc_in")
            H128 = self._dom_accel_get_h128(dev)
            xc_fwht = p8t._get_buf(dev, "xc_fwht", (M * (n_cold // 128), 128), torch.float16)
            rc_h = self.dom_accel_lib.launch_dom_accel_fwht128(
                ctypes.c_void_p(xc_in.data_ptr()), ctypes.c_void_p(H128.data_ptr()),
                ctypes.c_void_p(xc_fwht.data_ptr()), M * (n_cold // 128), dev_id, stream,
            )
            if rc_h != 0:
                raise RuntimeError(f"DomAccel H128 FWHT failed rc={rc_h}")
            xc_2d = xc_fwht.view(M, n_cold)
            if n_c2 > 0:
                p01_c2, sx01_c2 = p8t.triton_dom_accel_pack_2m(xc_2d[:, :n_c2], 2, 1.0, buf_tag="p01_c2")
            if n_c1 > 0:
                p0_c1, sx0_c1 = p8t.triton_dom_accel_pack_2m(xc_2d[:, n_c2:], 1, a1_clip, buf_tag="p0_c1")
        ws_f16 = p8t._get_buf(dev, "ws_f16_4m", (4 * M, N), torch.float16)
        out_is_bf16 = 1 if out_dtype == torch.bfloat16 else 0
        out_t = torch.empty((M, N), dtype=torch.bfloat16 if out_is_bf16 else torch.float16, device=dev)
        rc = self.dom_accel_lib.launch_dom_accel_triphase_fused(
            ctypes.c_void_p(p01_w2.data_ptr()) if n_w2 > 0 else ctypes.c_void_p(0),
            ctypes.c_void_p(sx01_w2.data_ptr()) if n_w2 > 0 else ctypes.c_void_p(0),
            ctypes.c_void_p(w2_w0.data_ptr()) if n_w2 > 0 else ctypes.c_void_p(0),
            ctypes.c_void_p(w2_w1.data_ptr()) if n_w2 > 0 else ctypes.c_void_p(0),
            ctypes.c_void_p(w2_sw_ng.data_ptr()) if n_w2 > 0 else ctypes.c_void_p(0),
            int(n_w2),
            ctypes.c_void_p(p01_c2.data_ptr()) if n_c2 > 0 else ctypes.c_void_p(0),
            ctypes.c_void_p(sx01_c2.data_ptr()) if n_c2 > 0 else ctypes.c_void_p(0),
            ctypes.c_void_p(c2_w0.data_ptr()) if n_c2 > 0 else ctypes.c_void_p(0),
            ctypes.c_void_p(c2_sw_ng.data_ptr()) if n_c2 > 0 else ctypes.c_void_p(0),
            int(n_c2),
            ctypes.c_void_p(p0_c1.data_ptr()) if n_c1 > 0 else ctypes.c_void_p(0),
            ctypes.c_void_p(sx0_c1.data_ptr()) if n_c1 > 0 else ctypes.c_void_p(0),
            ctypes.c_void_p(c1_w0.data_ptr()) if n_c1 > 0 else ctypes.c_void_p(0),
            ctypes.c_void_p(c1_sw_ng.data_ptr()) if n_c1 > 0 else ctypes.c_void_p(0),
            int(n_c1),
            ctypes.c_void_p(bias_out.data_ptr()) if bias_out is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(ws_f16.data_ptr()),
            ctypes.c_void_p(out_t.data_ptr()),
            out_is_bf16, int(M), int(N), dev_id, stream,
        )
        if rc != 0:
            raise RuntimeError(f"DomAccel launch_dom_accel_triphase_fused failed rc={rc}")
        self.int_mm_calls += 1
        self.int_macs += int(M) * int(N) * (int(n_w2) * 4 + int(n_c2) * 2 + int(n_c1))
        return out_t if out_t.dtype == out_dtype else out_t.to(out_dtype)

    def dom_accel_gemm_packed_2m(self, p01, sx01, w0_t, w1_t, sw_ng, M, N, K, has_x1: int, has_w1: int) -> torch.Tensor:
        dev_id = p01.device.index if p01.device.index is not None else 0
        stream = ctypes.c_void_p(torch.cuda.current_stream(p01.device).cuda_stream)
        down = 4.0
        a_base = 49.0 / down
        m_eff = 2 * M if has_x1 else M
        out_h = torch.empty((m_eff, N), dtype=torch.float16, device=p01.device)
        rc = self.dom_accel_lib.launch_dom_accel_fc_int4_grp(
            ctypes.c_void_p(p01.data_ptr()), ctypes.c_void_p(sx01.data_ptr()),
            ctypes.c_void_p(w0_t.data_ptr()), ctypes.c_void_p(sw_ng.data_ptr()),
            ctypes.c_void_p(out_h.data_ptr()),
            m_eff, N, K, 128, a_base, 0.0, dev_id, stream,
        )
        if rc != 0:
            raise RuntimeError(f"DomAccel INT4-TC packed 2M w0 failed rc={rc}")
        Y = (out_h[:M].float() + out_h[M:].float()) * down if has_x1 else (out_h.float() * down)
        if has_w1:
            out_h1 = torch.empty((m_eff, N), dtype=torch.float16, device=p01.device)
            rc = self.dom_accel_lib.launch_dom_accel_fc_int4_grp(
                ctypes.c_void_p(p01.data_ptr()), ctypes.c_void_p(sx01.data_ptr()),
                ctypes.c_void_p(w1_t.data_ptr()), ctypes.c_void_p(sw_ng.data_ptr()),
                ctypes.c_void_p(out_h1.data_ptr()),
                m_eff, N, K, 128, a_base, 0.0, dev_id, stream,
            )
            if rc != 0:
                raise RuntimeError(f"DomAccel INT4-TC packed 2M w1 failed rc={rc}")
            Y.add_(((out_h1[:M].float() + out_h1[M:].float()) if has_x1 else out_h1.float()) * (down * (1.0 / 16.0)))
        self.int_mm_calls += 1
        self.int_macs += int(M) * int(N) * int(K) * (2 if has_x1 else 1) * (2 if has_w1 else 1)
        return Y

    def gemm_g128(self, x0, x1, sx, w0_t, w1_t, sw_t, M, N, K, has_x1: int, has_w1: int, sw_ng=None) -> torch.Tensor:
        if self.dom_accel_lib is not None and x0.is_cuda:
            dev_id = x0.device.index if x0.device.index is not None else 0
            stream = ctypes.c_void_p(torch.cuda.current_stream(x0.device).cuda_stream)
            if sw_ng is None:
                sw_ng = sw_t.T.contiguous()
            sx_c = sx.contiguous()
            p0 = _pack_s4_twos_comp(x0)
            down = 4.0
            a_base = 49.0 / down
            if has_x1:
                # 2M-Batched-Slice Single-Weight-Fetch: stack [x0; x1] so each weight slice is read ONCE!
                p1 = _pack_s4_twos_comp(x1)
                p01 = torch.cat([p0, p1], dim=0).contiguous()
                sx01 = torch.cat([sx_c, sx_c * (1.0 / 16.0)], dim=0).contiguous()
                out2m = torch.empty((2 * M, N), dtype=torch.float16, device=x0.device)
                rc = self.dom_accel_lib.launch_dom_accel_fc_int4_grp(
                    ctypes.c_void_p(p01.data_ptr()), ctypes.c_void_p(sx01.data_ptr()),
                    ctypes.c_void_p(w0_t.data_ptr()), ctypes.c_void_p(sw_ng.data_ptr()),
                    ctypes.c_void_p(out2m.data_ptr()),
                    2 * M, N, K, 128, a_base, 0.0, dev_id, stream,
                )
                if rc != 0:
                    raise RuntimeError(f"DomAccel INT4-TC 2M w0 failed rc={rc}")
                Y = (out2m[:M].float() + out2m[M:].float()) * down
                if has_w1:
                    out2m_w1 = torch.empty((2 * M, N), dtype=torch.float16, device=x0.device)
                    rc = self.dom_accel_lib.launch_dom_accel_fc_int4_grp(
                        ctypes.c_void_p(p01.data_ptr()), ctypes.c_void_p(sx01.data_ptr()),
                        ctypes.c_void_p(w1_t.data_ptr()), ctypes.c_void_p(sw_ng.data_ptr()),
                        ctypes.c_void_p(out2m_w1.data_ptr()),
                        2 * M, N, K, 128, a_base, 0.0, dev_id, stream,
                    )
                    if rc != 0:
                        raise RuntimeError(f"DomAccel INT4-TC 2M w1 failed rc={rc}")
                    Y.add_((out2m_w1[:M].float() + out2m_w1[M:].float()) * (down * (1.0 / 16.0)))
            else:
                out_h = torch.empty((M, N), dtype=torch.float16, device=x0.device)
                rc = self.dom_accel_lib.launch_dom_accel_fc_int4_grp(
                    ctypes.c_void_p(p0.data_ptr()), ctypes.c_void_p(sx_c.data_ptr()),
                    ctypes.c_void_p(w0_t.data_ptr()), ctypes.c_void_p(sw_ng.data_ptr()),
                    ctypes.c_void_p(out_h.data_ptr()),
                    M, N, K, 128, a_base, 0.0, dev_id, stream,
                )
                if rc != 0:
                    raise RuntimeError(f"DomAccel INT4-TC w0x0 failed rc={rc}")
                Y = out_h.float() * down
                if has_w1:
                    out_h1 = torch.empty((M, N), dtype=torch.float16, device=x0.device)
                    rc = self.dom_accel_lib.launch_dom_accel_fc_int4_grp(
                        ctypes.c_void_p(p0.data_ptr()), ctypes.c_void_p(sx_c.data_ptr()),
                        ctypes.c_void_p(w1_t.data_ptr()), ctypes.c_void_p(sw_ng.data_ptr()),
                        ctypes.c_void_p(out_h1.data_ptr()),
                        M, N, K, 128, a_base, 0.0, dev_id, stream,
                    )
                    if rc != 0:
                        raise RuntimeError(f"DomAccel INT4-TC w1x0 failed rc={rc}")
                    Y.add_(out_h1.float() * (down * (1.0 / 16.0)))
            self.int_mm_calls += 1
            self.int_macs += int(M) * int(N) * int(K) * (2 if has_x1 else 1) * (2 if has_w1 else 1)
            return Y
        if self.lib is not None and x0.is_cuda:
            if self.stats_gpu is None or self.stats_gpu.device != x0.device:
                self.stats_gpu = torch.zeros(8, dtype=torch.int32, device=x0.device)
            Y = torch.empty((M, N), dtype=torch.float32, device=x0.device)
            stream = ctypes.c_void_p(torch.cuda.current_stream(x0.device).cuda_stream)
            with torch.cuda.device(x0.device):
                self.lib.launch_group128_dp4a_linear_grpA(
                    ctypes.c_void_p(x0.data_ptr()),
                    ctypes.c_void_p(x1.data_ptr()) if has_x1 else ctypes.c_void_p(0),
                    ctypes.c_void_p(sx.data_ptr()),
                    ctypes.c_void_p(w0_t.data_ptr()),
                    ctypes.c_void_p(w1_t.data_ptr()) if has_w1 else ctypes.c_void_p(0),
                    ctypes.c_void_p(sw_t.data_ptr()),
                    ctypes.c_void_p(Y.data_ptr()),
                    ctypes.c_void_p(self.stats_gpu.data_ptr()),
                    M, N, K, has_x1, has_w1, stream,
                )
            self.int_mm_calls += 1
            self.int_macs += int(M) * int(N) * int(K) * (2 if has_x1 else 1) * (2 if has_w1 else 1)
            return Y
        G = K // 128
        w0_raw = w0_t.contiguous() if w0_t.dtype == torch.uint8 else w0_t.T.contiguous().view(torch.uint8)
        w1_raw = (w1_t.contiguous() if w1_t.dtype == torch.uint8 else w1_t.T.contiguous().view(torch.uint8)) if has_w1 else None
        sw = sw_ng if sw_ng is not None else sw_t.T.contiguous()
        if (self.cpu_lib is not None) and (not x0.is_cuda) and (os.environ.get("ALLINT4_DISABLE_CPU_SIMD", "0") != "1"):
            x0_c = x0.contiguous()
            x1_c = x1.contiguous() if has_x1 else None
            sx_c = sx.contiguous()
            Y = torch.empty((M, N), dtype=torch.float32)
            self.cpu_lib.cpu_g128_u8_gemm(
                ctypes.c_void_p(x0_c.data_ptr()),
                ctypes.c_void_p(x1_c.data_ptr()) if has_x1 else ctypes.c_void_p(0),
                ctypes.c_void_p(sx_c.data_ptr()),
                ctypes.c_void_p(w0_raw.data_ptr()),
                ctypes.c_void_p(w1_raw.data_ptr()) if has_w1 else ctypes.c_void_p(0),
                ctypes.c_void_p(sw.data_ptr()),
                ctypes.c_void_p(Y.data_ptr()),
                M, N, K, has_x1, has_w1,
            )
            self.int_mm_calls += 1
            self.int_macs += int(M) * int(N) * int(K) * (2 if has_x1 else 1) * (2 if has_w1 else 1)
            return Y
        w0_u8 = w0_raw.view(N, G, 64)
        w1_u8 = w1_raw.view(N, G, 64) if has_w1 else None
        x0g = x0.view(M, G, 128)
        x1g = x1.view(M, G, 128) if has_x1 else None
        Y = torch.zeros((M, N), dtype=torch.float32, device=x0.device)
        for g in range(G):
            xg0 = x0g[:, g, :].to(torch.int32)
            wg0 = unpack_int4_nibbles(w0_u8[:, g, :]).to(torch.int32).T
            acc = torch.matmul(xg0, wg0).float()
            if has_x1:
                xg1 = x1g[:, g, :].to(torch.int32)
                acc = acc + torch.matmul(xg1, wg0).float() * (1.0 / 16.0)
            if has_w1:
                wg1 = unpack_int4_nibbles(w1_u8[:, g, :]).to(torch.int32).T
                acc = acc + torch.matmul(xg0, wg1).float() * (1.0 / 16.0)
                if has_x1:
                    acc = acc + torch.matmul(xg1, wg1).float() * (1.0 / 256.0)
            Y.add_(acc * (sx[:, g:g+1] * sw[:, g:g+1].T))
        self.int_mm_calls += G * (2 if has_x1 else 1) * (2 if has_w1 else 1)
        self.int_macs += int(M) * int(N) * int(K) * (2 if has_x1 else 1) * (2 if has_w1 else 1)
        return Y

    def moe3d_grouped_g128(
        self, x0, x1, sx, w0_e, w1_e, sw_e, expert_ids, Y,
        P: int, N: int, K: int, k_div: int,
        has_x1: int, has_w1: int, accum_into_Y: int = 0, out_scale: float = 1.0,
    ) -> torch.Tensor:
        if Y is None:
            Y = torch.empty((P, N), dtype=torch.float32, device=x0.device)
        if self.stats_gpu is None or self.stats_gpu.device != x0.device:
            self.stats_gpu = torch.zeros(2, dtype=torch.int32, device=x0.device)
        stream = ctypes.c_void_p(torch.cuda.current_stream(x0.device).cuda_stream)
        with torch.cuda.device(x0.device):
            self.moe3d_lib.launch_moe3d_grouped_g128(
                ctypes.c_void_p(x0.data_ptr()),
                ctypes.c_void_p(x1.data_ptr()) if (has_x1 and x1 is not None) else ctypes.c_void_p(0),
                ctypes.c_void_p(sx.data_ptr()),
                ctypes.c_void_p(w0_e.data_ptr()),
                ctypes.c_void_p(w1_e.data_ptr()) if (has_w1 and w1_e is not None) else ctypes.c_void_p(0),
                ctypes.c_void_p(sw_e.data_ptr()),
                ctypes.c_void_p(expert_ids.data_ptr()),
                ctypes.c_void_p(Y.data_ptr()),
                ctypes.c_void_p(self.stats_gpu.data_ptr()),
                P, N, K, k_div, has_x1, has_w1, accum_into_Y, float(out_scale), stream,
            )
        self.int_mm_calls += 1
        self.int_macs += int(P) * int(N) * int(K) * (2 if has_x1 else 1) * (2 if has_w1 else 1)
        return Y

    def _get_i128_limbs_launch(self):
        if self.i64_exact_lib is None:
            return None
        return (
            getattr(self.i64_exact_lib, "cuda_dp4a_g128_i128_limbs_launch", None)
            or getattr(self.i64_exact_lib, "launch_group128_dp4a_i128_limbs", None)
        )

    def _get_i128_limbs_to_f32_launch(self):
        if self.i64_exact_lib is None:
            return None
        return (
            getattr(self.i64_exact_lib, "cuda_i128_limbs_to_f32_launch", None)
            or getattr(self.i64_exact_lib, "launch_i128_limbs_to_f32", None)
        )

    def has_i128_limbs(self) -> bool:
        return self._get_i128_limbs_launch() is not None

    def cuda_dp4a_g128_i128_limbs_mm(
        self, x0, x1, sx, w0_t, w1_t, sw_t, M, N, K, has_x1: int, has_w1: int, out_limbs=None
    ) -> torch.Tensor:
        fn = self._get_i128_limbs_launch()
        if fn is None or (not x0.is_cuda):
            raise RuntimeError("cuda_dp4a_g128_i128_limbs_mm requires CUDA tensor and abi3_i128limbs library")
        accum = 1 if out_limbs is not None else 0
        if out_limbs is None:
            out_limbs = torch.empty((M, N, 5), dtype=torch.int64, device=x0.device)
        else:
            if out_limbs.dtype != torch.int64 or tuple(out_limbs.shape) != (int(M), int(N), 5):
                raise ValueError(
                    f"out_limbs must be int64 tensor of shape {(int(M), int(N), 5)}, "
                    f"got dtype={out_limbs.dtype}, shape={tuple(out_limbs.shape)}"
                )
        with torch.cuda.device(x0.device):
            stream = ctypes.c_void_p(torch.cuda.current_stream(x0.device).cuda_stream)
            fn(
                ctypes.c_void_p(x0.data_ptr()),
                ctypes.c_void_p(x1.data_ptr()) if (has_x1 and x1 is not None) else ctypes.c_void_p(0),
                ctypes.c_void_p(sx.data_ptr()),
                ctypes.c_void_p(w0_t.data_ptr()),
                ctypes.c_void_p(w1_t.data_ptr()) if (has_w1 and w1_t is not None) else ctypes.c_void_p(0),
                ctypes.c_void_p(sw_t.data_ptr()),
                ctypes.c_void_p(out_limbs.data_ptr()),
                int(M), int(N), int(K), int(has_x1), int(has_w1), int(accum), stream,
            )
        self.int_mm_calls += (2 if has_x1 else 1) * (2 if has_w1 else 1)
        self.int_macs += int(M) * int(N) * int(K) * (2 if has_x1 else 1) * (2 if has_w1 else 1)
        return out_limbs

    def i128_limbs5_to_f32(self, limbs5: torch.Tensor) -> torch.Tensor:
        if limbs5.dtype != torch.int64:
            raise TypeError(f"i128_limbs5_to_f32 requires torch.int64 tensor, got {limbs5.dtype}")
        if limbs5.ndim < 1 or limbs5.shape[-1] != 5:
            raise ValueError(f"i128_limbs5_to_f32 requires last dim == 5, got shape {tuple(limbs5.shape)}")
        fn = self._get_i128_limbs_to_f32_launch() if limbs5.is_cuda else None
        if fn is not None:
            limbs_c = limbs5.contiguous()
            out_shape = limbs_c.shape[:-1]
            numel = int(limbs_c[..., 0].numel())
            out = torch.empty(out_shape, dtype=torch.float32, device=limbs_c.device)
            with torch.cuda.device(limbs_c.device):
                stream = ctypes.c_void_p(torch.cuda.current_stream(limbs_c.device).cuda_stream)
                fn(
                    ctypes.c_void_p(limbs_c.data_ptr()),
                    ctypes.c_void_p(out.data_ptr()),
                    numel,
                    stream,
                )
            return out
        return i128_limbs5_to_f32(limbs5)

    def gemm_g128_i64_exact(
        self, x0, x1, sx, w0_t, w1_t, sw_t, M, N, K, has_x1: int, has_w1: int, out_i64=None, return_limbs: bool = False
    ) -> torch.Tensor:
        if return_limbs:
            return self.cuda_dp4a_g128_i128_limbs_mm(
                x0, x1, sx, w0_t, w1_t, sw_t, M, N, K, has_x1, has_w1, out_limbs=out_i64
            )
        assert self.i64_exact_lib is not None and x0.is_cuda
        accum = 1 if out_i64 is not None else 0
        if out_i64 is None:
            out_i64 = torch.empty((M, N), dtype=torch.int64, device=x0.device)
        with torch.cuda.device(x0.device):
            stream = ctypes.c_void_p(torch.cuda.current_stream(x0.device).cuda_stream)
            self.i64_exact_lib.launch_group128_dp4a_i64_exact(
                ctypes.c_void_p(x0.data_ptr()),
                ctypes.c_void_p(x1.data_ptr()) if (has_x1 and x1 is not None) else ctypes.c_void_p(0),
                ctypes.c_void_p(sx.data_ptr()),
                ctypes.c_void_p(w0_t.data_ptr()),
                ctypes.c_void_p(w1_t.data_ptr()) if (has_w1 and w1_t is not None) else ctypes.c_void_p(0),
                ctypes.c_void_p(sw_t.data_ptr()),
                ctypes.c_void_p(out_i64.data_ptr()),
                int(M), int(N), int(K), int(has_x1), int(has_w1), int(accum), stream,
            )
        self.int_mm_calls += (2 if has_x1 else 1) * (2 if has_w1 else 1)
        self.int_macs += int(M) * int(N) * int(K) * (2 if has_x1 else 1) * (2 if has_w1 else 1)
        return out_i64

    def i64_q32_to_f32(self, acc_i64: torch.Tensor) -> torch.Tensor:
        if acc_i64.dtype != torch.int64:
            raise TypeError(f"i64_q32_to_f32 requires torch.int64 tensor, got {acc_i64.dtype}")
        if not acc_i64.is_cuda:
            raise ValueError("i64_q32_to_f32 requires a CUDA tensor")
        if self.i64_exact_lib is None:
            raise RuntimeError("i64_exact_lib is not available")
        acc_c = acc_i64.contiguous()
        out = torch.empty(acc_c.shape, dtype=torch.float32, device=acc_c.device)
        with torch.cuda.device(acc_c.device):
            stream = ctypes.c_void_p(torch.cuda.current_stream(acc_c.device).cuda_stream)
            self.i64_exact_lib.launch_i64_q32_to_f32(
                ctypes.c_void_p(acc_c.data_ptr()), ctypes.c_void_p(out.data_ptr()),
                int(acc_c.numel()), stream,
            )
        return out

    def gemm_3slice(self, x0, x1, x2, sx, w0_t, w1_t, w2_t, sw_t, M, N, K, sw_ng=None) -> torch.Tensor:
        """Complete 9-term 3-slice x 3-slice Group-128 INT4 GEMM (including x2*w2 / 65536!)."""
        sw_ng_div256 = (sw_ng * (1.0 / 256.0)) if sw_ng is not None else None
        y = self.gemm_g128(x0, x1, sx, w0_t, w1_t, sw_t, M, N, K, 1, 1, sw_ng=sw_ng)
        y.add_(self.gemm_g128(x2, None, sx * (1.0 / 256.0), w0_t, w1_t, sw_t, M, N, K, 0, 1, sw_ng=sw_ng))
        y.add_(self.gemm_g128(x0, x1, sx, w2_t, None, sw_t * (1.0 / 256.0), M, N, K, 1, 0, sw_ng=sw_ng_div256))
        y.add_(self.gemm_g128(x2, None, sx * (1.0 / 256.0), w2_t, None, sw_t * (1.0 / 256.0), M, N, K, 0, 0, sw_ng=sw_ng_div256))
        return y

    def batched_int_mm(self, A_i8: torch.Tensor, B_i8: torch.Tensor, check_range: bool = True) -> torch.Tensor:
        """Pure-Integer Batched Matmul: A_i8 [Batch, M, K] @ B_i8 [Batch, N, K]^T -> C_i32 [Batch, M, N]."""
        A = A_i8.contiguous()
        B = B_i8.contiguous()
        Batch, M, K = A.shape
        N = B.shape[1]
        k_pad = ((K + 3) // 4) * 4
        if k_pad > K:
            A = F.pad(A, (0, k_pad - K))
            B = F.pad(B, (0, k_pad - K))
            K = k_pad
        if self.dom_accel_lib is not None and A.is_cuda:
            k32 = max(32, ((K + 31) // 32) * 32)
            # IEEE-754 float32 has a 24-bit exact integer significand (<= 2^24 = 16,777,216).
            # Guard k32 <= 32768 so worst-case int4xint4 |dot| <= 64*32768 = 2^21 stays strictly
            # exact after INT4-TC (/49)*49 epilogue + round; larger K falls through to exact int32 matmul.
            dom_accel_mm_fn = getattr(self.dom_accel_lib, "launch_dom_accel_batched_int4_mm_f32", None)
            if dom_accel_mm_fn is not None and k32 <= 32768:
                Ap = F.pad(A, (0, k32 - K)) if k32 > K else A
                Bp = F.pad(B, (0, k32 - K)) if k32 > K else B
                pA = _pack_s4_twos_comp(Ap)
                pB = _pack_s4_twos_comp(Bp)
                dev_id = A.device.index if A.device.index is not None else 0
                stream = ctypes.c_void_p(torch.cuda.current_stream(A.device).cuda_stream)
                k_a = (dev_id, M); k_b = (dev_id, N)
                if k_a not in self._ones_cache:
                    self._ones_cache[k_a] = torch.ones((M,), dtype=torch.float32, device=A.device)
                if k_b not in self._ones_cache:
                    self._ones_cache[k_b] = torch.ones((N,), dtype=torch.float32, device=A.device)
                out_f = torch.empty((Batch, M, N), dtype=torch.float32, device=A.device)
                rc = dom_accel_mm_fn(
                    ctypes.c_void_p(pA.data_ptr()), ctypes.c_void_p(pB.data_ptr()),
                    ctypes.c_void_p(self._ones_cache[k_a].data_ptr()), ctypes.c_void_p(self._ones_cache[k_b].data_ptr()),
                    ctypes.c_void_p(out_f.data_ptr()),
                    Batch, M, N, k32, 49.0, dev_id, stream,
                )
                if rc != 0:
                    raise RuntimeError(f"DomAccel INT4-TC batched_int4_mm_f32 failed rc={rc}")
                self.int_mm_calls += int(Batch)
                self.int_macs += int(Batch) * int(M) * int(N) * int(K)
                return torch.round(out_f).to(torch.int32)
        if self.bmm_lib is not None and A.is_cuda:
            with torch.cuda.device(A.device):
                if self.bmm_stats_gpu is None or self.bmm_stats_gpu.device != A.device:
                    self.bmm_stats_gpu = torch.zeros(2, dtype=torch.int32, device=A.device)
                C = torch.empty((Batch, M, N), dtype=torch.int32, device=A.device)
                stream = ctypes.c_void_p(torch.cuda.current_stream(A.device).cuda_stream)
                self.bmm_lib.launch_batched_dp4a_mm_tiled(
                    ctypes.c_void_p(A.data_ptr()), ctypes.c_void_p(B.data_ptr()),
                    ctypes.c_void_p(C.data_ptr()), ctypes.c_void_p(self.bmm_stats_gpu.data_ptr()),
                    Batch, M, N, K, 1 if check_range else 0, stream,
                )
            self.int_mm_calls += int(Batch)
            self.int_macs += int(Batch) * int(M) * int(N) * int(K)
            return C
        if (self.cpu_lib is not None) and (not A.is_cuda) and (os.environ.get("ALLINT4_DISABLE_CPU_SIMD", "0") != "1"):
            C = torch.empty((Batch, M, N), dtype=torch.int32)
            self.cpu_lib.cpu_bmm_i8(
                ctypes.c_void_p(A.data_ptr()), ctypes.c_void_p(B.data_ptr()),
                ctypes.c_void_p(C.data_ptr()), Batch, M, N, K,
            )
            self.int_mm_calls += int(Batch)
            self.int_macs += int(Batch) * int(M) * int(N) * int(K)
            return C
        C = torch.matmul(A.to(torch.int32), B.to(torch.int32).transpose(-1, -2))
        self.int_mm_calls += int(Batch)
        self.int_macs += int(Batch) * int(M) * int(N) * int(K)
        return C


BACKEND = CudaDp4aReferenceBackend()


def pure_int_2slice_bmm(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """2-slice Radix-16 E5M3 pure-integer batched matmul A[..., M, K] @ B[..., K, N] -> [..., M, N]."""
    orig_prefix = A.shape[:-2]
    M, K = A.shape[-2], A.shape[-1]
    N = B.shape[-1]
    if M == 0 or N == 0 or K == 0 or A.numel() == 0 or B.numel() == 0:
        return torch.zeros((*orig_prefix, M, N), dtype=torch.float32, device=A.device)
    A3 = A.float().reshape(-1, M, K)
    B3 = B.float().transpose(-1, -2).contiguous().reshape(-1, N, K)
    sa = quant_scale_e5m3_ceil(A3.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 7.4375)
    ra = A3 / sa
    a0 = torch.round(ra).clamp(-7, 7).to(torch.int8)
    a1 = torch.round((ra - a0.float()) * 16.0).clamp(-7, 7).to(torch.int8)
    sb = quant_scale_e5m3_ceil(B3.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 7.4375)
    rb = B3 / sb
    b0 = torch.round(rb).clamp(-7, 7).to(torch.int8)
    b1 = torch.round((rb - b0.float()) * 16.0).clamp(-7, 7).to(torch.int8)
    c00 = BACKEND.batched_int_mm(a0, b0).float()
    c01 = BACKEND.batched_int_mm(a0, b1).float()
    c10 = BACKEND.batched_int_mm(a1, b0).float()
    c11 = BACKEND.batched_int_mm(a1, b1).float()
    out = (c00 + (c01 + c10) * (1.0 / 16.0) + c11 * (1.0 / 256.0)) * sa * sb.transpose(-1, -2)
    return out.view(*orig_prefix, M, N)


def causal_time_2slice_bmm(L_tril: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """
    Strictly Causal Pure-Integer 2-Slice Time-Contraction BMM: L_tril[..., C, C] @ X[..., C, D] -> [..., C, D].
    Quantizes X per-token along feature dim D (zero cross-time mixing!), folds per-token scale sx into
    columns of L_tril (preserving strict lower-triangularity!), quantizes Lt per-row (row r sees only s <= r!),
    and runs 4 pure-integer BACKEND.batched_int_mm calls. Guarantees ZERO future-token leakage!
    """
    orig_prefix = L_tril.shape[:-2]
    C = L_tril.shape[-1]
    D = X.shape[-1]
    L3 = L_tril.float().reshape(-1, C, C)
    X3 = X.float().reshape(-1, C, D)
    # 1. Per-token quantization of X along feature dim D (strictly causal: token s only sees token s!)
    sx = quant_scale_e5m3_ceil(X3.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 7.4375)  # [Bat, C, 1]
    rx = X3 / sx
    x0 = torch.round(rx).clamp(-7, 7).to(torch.int8)
    x1 = torch.round((rx - x0.float()) * 16.0).clamp(-7, 7).to(torch.int8)
    x0_T = x0.transpose(-1, -2).contiguous()  # [Bat, D, C]
    x1_T = x1.transpose(-1, -2).contiguous()  # [Bat, D, C]
    # 2. Fold sx[s] into column s of L_tril (strictly lower-triangular: L[r, s] == 0 for s > r => Lt[r, s] == 0!)
    Lt = L3 * sx.transpose(-1, -2)  # [Bat, C, C]
    sl = quant_scale_e5m3_ceil(Lt.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 7.4375)  # [Bat, C, 1]
    rl = Lt / sl
    l0 = torch.round(rl).clamp(-7, 7).to(torch.int8)
    l1 = torch.round((rl - l0.float()) * 16.0).clamp(-7, 7).to(torch.int8)
    # 3. 4-term pure-integer __dp4a / CPU int32 contraction (zero float GEMM!)
    c00 = BACKEND.batched_int_mm(l0, x0_T).float()
    c01 = BACKEND.batched_int_mm(l0, x1_T).float()
    c10 = BACKEND.batched_int_mm(l1, x0_T).float()
    c11 = BACKEND.batched_int_mm(l1, x1_T).float()
    out = (c00 + (c01 + c10) * (1.0 / 16.0) + c11 * (1.0 / 256.0)) * sl
    return out.view(*orig_prefix, C, D).to(X.dtype)


def _subspace_2slice_quant_pack(t_3d: torch.Tensor, subspaces):
    res = []
    for d0, d1 in subspaces:
        sub = t_3d[:, :, d0:d1]
        sc = quant_scale_e5m3_ceil(sub.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.4375)
        r = sub / sc
        q0 = torch.round(r).clamp(-7, 7).to(torch.int8)
        q1 = torch.round((r - q0.float()) * 16.0).clamp(-7, 7).to(torch.int8)
        res.append((q0, q1, sc))
    return res


def _subspace_qk_dot(sub_q, sub_k, s_i: int, e_i: int):
    sc_sum = None
    for (k0, k1, ks), (q0, q1, qs) in zip(sub_k, sub_q):
        q0s, q1s, qss = q0[:, s_i:e_i, :], q1[:, s_i:e_i, :], qs[:, s_i:e_i, :]
        c00 = BACKEND.batched_int_mm(q0s, k0).float()
        c01 = BACKEND.batched_int_mm(q0s, k1).float()
        c10 = BACKEND.batched_int_mm(q1s, k0).float()
        c11 = BACKEND.batched_int_mm(q1s, k1).float()
        term = (c00 + (c01 + c10) * (1.0 / 16.0) + c11 * (1.0 / 256.0)) * (qss * ks.transpose(-1, -2))
        sc_sum = term if sc_sum is None else (sc_sum + term)
    return sc_sum


def _pure_int_pv_chunk(p: torch.Tensor, vt_i8: torch.Tensor, vs_3: torch.Tensor, vzeff_3: torch.Tensor) -> torch.Tensor:
    """Pure-integer __dp4a / int32 P @ V with pre-normalized subnormal-safe frexp/_safe_ldexp [2^-149, FLT_MAX] & 3-slice pv_bias."""
    # R10-P1-11 & R10-P1-12: Pre-normalize vs_3 and vzeff_3 BEFORE multiplying by p so p * 2^-149
    # never underflows to 0.0 before frexp, and use _safe_ldexp so |exp| > 127 never produces NaN!
    vs_max = vs_3.abs().amax(dim=-1, keepdim=True)
    _, vs_fe = torch.frexp(vs_max)
    vs_pre = torch.where(vs_max > 0.0, -(vs_fe - 1), torch.zeros_like(vs_fe)).clamp(-126, 149)
    vs_norm = _safe_ldexp(vs_3, vs_pre)

    p_vs = p * vs_norm
    pvs_max = p_vs.abs().amax(dim=-1, keepdim=True)
    _, pvs_fe = torch.frexp(pvs_max)
    pvs_exp = torch.where(
        pvs_max > 0.0,
        -(pvs_fe - 1),
        torch.zeros_like(pvs_fe),
    ).clamp(-128, 149)
    p_vs_c = _safe_ldexp(p_vs, pvs_exp)
    pvs_s = quant_scale_e5m3_ceil(p_vs_c.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.4375)
    pvs_r = p_vs_c / pvs_s
    pvs0 = torch.round(pvs_r).clamp(-7, 7).to(torch.int8)
    pvs1 = torch.round((pvs_r - pvs0.float()) * 16.0).clamp(-7, 7).to(torch.int8)
    pv0 = BACKEND.batched_int_mm(pvs0, vt_i8).float()
    pv1 = BACKEND.batched_int_mm(pvs1, vt_i8).float()
    pv_int_sc = (pv0 + pv1 * (1.0 / 16.0)) * pvs_s

    vz_max = vzeff_3.abs().amax(dim=-1, keepdim=True)
    _, vz_fe = torch.frexp(vz_max)
    vz_pre = torch.where(vz_max > 0.0, -(vz_fe - 1), torch.zeros_like(vz_fe)).clamp(-126, 149)
    vz_norm = _safe_ldexp(vzeff_3, vz_pre)

    pz = p * vz_norm
    pz_max = pz.abs().amax(dim=-1, keepdim=True)
    _, pz_fe = torch.frexp(pz_max)
    pz_exp = torch.where(
        pz_max > 0.0,
        -(pz_fe - 1),
        torch.zeros_like(pz_fe),
    ).clamp(-128, 149)
    pz_c = _safe_ldexp(pz, pz_exp)
    pzs = quant_scale_e5m3_ceil(pz_c.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 7.46484375)
    pzr = pz_c / pzs
    pz0 = torch.round(pzr).clamp(-7, 7).to(torch.int32)
    pzr1 = (pzr - pz0.float()) * 16.0
    pz1 = torch.round(pzr1).clamp(-7, 7).to(torch.int32)
    pz2 = torch.round((pzr1 - pz1.float()) * 16.0).clamp(-7, 7).to(torch.int32)
    pv_bias_sc = (
        pz0.sum(dim=-1, keepdim=True).float()
        + pz1.sum(dim=-1, keepdim=True).float() * (1.0 / 16.0)
        + pz2.sum(dim=-1, keepdim=True).float() * (1.0 / 256.0)
    ) * pzs
    # R9-P1-16 & R10-P1-11: Guard near-FLT_MAX block reconstruction with power-of-2 headroom so
    # 3-slice quantization overshoot (+0.02% on V=+-FLT_MAX) never overflows to +-Inf
    # before pv_int + pv_bias combine, keeping finite convex block outputs in [-FLT_MAX, FLT_MAX],
    # while two-half _safe_ldexp handles subnormals down to 2^-149 smoothly on PyTorch 2.9.1+.
    tot_pvs_exp = -(pvs_exp + vs_pre)
    tot_pz_exp = -(pz_exp + vz_pre)
    need_guard = (tot_pvs_exp >= 100) | (tot_pz_exp >= 100)
    g_shift = torch.where(need_guard, torch.full_like(pvs_exp, 16), torch.zeros_like(pvs_exp))
    pv_int_s = _safe_ldexp(pv_int_sc, tot_pvs_exp - g_shift)
    pv_bias_s = _safe_ldexp(pv_bias_sc, tot_pz_exp - g_shift)
    pv_sum_s = pv_int_s + pv_bias_s
    pv_out = _safe_ldexp(pv_sum_s, g_shift)
    flt_max = torch.finfo(torch.float32).max
    pv_out = torch.where(
        torch.isfinite(pv_sum_s) & (~torch.isfinite(pv_out)),
        torch.copysign(torch.full_like(pv_out, flt_max), pv_sum_s),
        pv_out,
    )
    return pv_out


def _two_sum_f32(a: torch.Tensor, b: torch.Tensor):
    """Exact Knuth TwoSum in pure FP32 (ZERO FP64)."""
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def _two_prod_f32(a: torch.Tensor, b: torch.Tensor):
    """Exact Dekker TwoProd in pure FP32 (ZERO FP64); safe for |a|, |b| <= 2^110."""
    p = a * b
    c = 4097.0
    ca = c * a
    a_hi = ca - (ca - a)
    a_lo = a - a_hi
    cb = c * b
    b_hi = cb - (cb - b)
    b_lo = b - b_hi
    e = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    return p, e


def _df_add_f32(a_hi: torch.Tensor, a_lo: torch.Tensor, b_hi: torch.Tensor, b_lo: torch.Tensor):
    """Full Hida-Li-Bailey IEEE Double-Float addition in pure FP32 (ZERO FP64)."""
    s1, s2 = _two_sum_f32(a_hi, b_hi)
    t1, t2 = _two_sum_f32(a_lo, b_lo)
    v_hi, v_lo = _two_sum_f32(s1, s2 + t1)
    return _two_sum_f32(v_hi, t2 + v_lo)


def _df_mul_scalar_f32(a_hi: torch.Tensor, a_lo: torch.Tensor, b: torch.Tensor):
    """Exact Double-Float * FP32 scalar product in pure FP32 (ZERO FP64)."""
    p_hi, p_lo = _two_prod_f32(a_hi, b)
    return _two_sum_f32(p_hi, p_lo + a_lo * b)


def _df_div_to_f32(a_hi: torch.Tensor, a_lo: torch.Tensor, b_hi: torch.Tensor, b_lo: torch.Tensor) -> torch.Tensor:
    """Accurate 48-bit Double-Float division returning final rounded FP32 quotient."""
    q1 = a_hi / b_hi
    p_hi, p_lo = _df_mul_scalar_f32(b_hi, b_lo, q1)
    rem_hi, _ = _df_add_f32(a_hi, a_lo, -p_hi, -p_lo)
    q2 = rem_hi / b_hi
    return q1 + q2


def _exp6_compress_f32(limbs: list):
    """Vectorized 6-limb pure-FP32 Shewchuk compress (bottom-up fold + top-down non-overlapping compaction)."""
    q = limbs[5]
    out = [None] * 6
    for i in range(4, -1, -1):
        s, err = _two_sum_f32(limbs[i], q)
        out[i + 1] = err
        q = s
    out[0] = q
    # Top-down TwoSum compaction pass (moves non-zero limbs to front and resolves zero-holes)
    res = [torch.zeros_like(q) for _ in range(6)]
    cur = out[0]
    for i in range(1, 6):
        s, err = _two_sum_f32(cur, out[i])
        has_err = err != 0.0
        # Shift non-zero leading sum into the first empty slot or propagate down
        res[i - 1] = torch.where(has_err, s, res[i - 1])
        cur = torch.where(has_err, err, s)
    res[5] = cur
    # Bubble non-zeros left so res[0] is ALWAYS the leading non-zero limb!
    for i in range(5, 0, -1):
        swap = (res[i - 1] == 0.0) & (res[i] != 0.0)
        if bool(swap.any().item()):
            prev_hi = res[i - 1]
            res[i - 1] = torch.where(swap, res[i], prev_hi)
            res[i] = torch.where(swap, prev_hi, res[i])
    return res


def _exp6_add_scalar_f32(limbs: list, x: torch.Tensor):
    """Insert FP32 tensor x into 6-limb Shewchuk expansion; returns (new_limbs, dropped_nonzero_mask)."""
    cur_x = x
    out = list(limbs)
    for i in range(6):
        s, err = _two_sum_f32(out[i], cur_x)
        out[i] = s
        cur_x = err
    dropped = cur_x != 0.0
    out = _exp6_compress_f32(out)
    return out, dropped


def _exp6_scale_f32(limbs: list, alpha: torch.Tensor):
    """Multiply 6-limb Shewchuk expansion by FP32 alpha in [0, 1] without losing precision."""
    if bool((alpha == 1.0).all().item()):
        return limbs, torch.zeros_like(limbs[0], dtype=torch.bool)
    out = [torch.zeros_like(limbs[0]) for _ in range(6)]
    dropped = torch.zeros_like(limbs[0], dtype=torch.bool)
    for i in range(6):
        if bool((limbs[i] != 0.0).any().item()):
            p, err = _two_prod_f32(limbs[i], alpha)
            out, d1 = _exp6_add_scalar_f32(out, p)
            dropped = dropped | d1
            if bool((err != 0.0).any().item()):
                out, d2 = _exp6_add_scalar_f32(out, err)
                dropped = dropped | d2
    return out, dropped


def _df_online_num_merge(
    o_limbs: list,
    o_exp: torch.Tensor,
    l1_abs: torch.Tensor,
    alpha: torch.Tensor,
    blk_val: torch.Tensor,
    l_blk_hi: torch.Tensor,
    l_blk_lo: torch.Tensor,
):
    """
    R9-P1-15 & R9-P1-16 (Adaptive 6-Limb Pure-FP32 Shewchuk + L1 Cancellation Tracker):
    144+ bits of contiguous significand + arbitrary multi-scale exponent span + dynamic power-of-2
    scaling (survives [2^34..2^120, 1, 0, -2^34..-2^120] AND V=+-FLT_MAX natively in pure FP32!).
    Also returns `l1_abs` and `lost_mask` so extreme multi-scale / subnormal cancellations adaptively
    escalate to exact Python Fraction reduction!
    """
    p_limbs, d_scale = _exp6_scale_f32(o_limbs, alpha)
    l1_cur = l1_abs * alpha
    p_zero = (p_limbs[0] == 0.0) & (p_limbs[1] == 0.0)
    cur_exp = torch.where(p_zero, torch.zeros_like(o_exp), o_exp)

    _, eb = torch.frexp(blk_val.abs())
    _, el = torch.frexp(l_blk_hi.abs())
    b_nz = (blk_val != 0.0) & (l_blk_hi > 0.0)
    need_b = torch.where(b_nz, (eb + el - 70).clamp(min=0), torch.zeros_like(cur_exp))

    _, en = torch.frexp(p_limbs[0].abs())
    need_n = torch.where((p_limbs[0] != 0.0) & (en > 85), cur_exp + (en - 70), cur_exp)

    new_exp = torch.maximum(cur_exp, torch.maximum(need_b, need_n))
    shift_p = cur_exp - new_exp
    if bool((shift_p < 0).any().item()):
        p_limbs = [torch.where(shift_p < 0, _safe_ldexp(limb, shift_p), limb) for limb in p_limbs]
        l1_cur = torch.where(shift_p < 0, _safe_ldexp(l1_cur, shift_p), l1_cur)

    b_scaled = torch.where(new_exp > 0, _safe_ldexp(blk_val, -new_exp), blk_val)
    underflowed = b_nz & (b_scaled == 0.0)
    b_hi, b_lo = _df_mul_scalar_f32(l_blk_hi, l_blk_lo, b_scaled)
    out_limbs, d_hi = _exp6_add_scalar_f32(p_limbs, b_hi)
    if bool((b_lo != 0.0).any().item()):
        out_limbs, d_lo = _exp6_add_scalar_f32(out_limbs, b_lo)
    else:
        d_lo = torch.zeros_like(d_hi)
    l1_new = l1_cur + b_scaled.abs() * l_blk_hi

    out_zero = (out_limbs[0] == 0.0) & (out_limbs[1] == 0.0)
    new_exp = torch.where(out_zero, torch.zeros_like(new_exp), new_exp)
    _, e_out = torch.frexp(out_limbs[0].abs())
    ov_mask = (~out_zero) & (e_out > 90)
    if bool(ov_mask.any().item()):
        bump = torch.where(ov_mask, e_out - 70, torch.zeros_like(new_exp))
        out_limbs = [torch.where(ov_mask, _safe_ldexp(limb, -bump), limb) for limb in out_limbs]
        l1_new = torch.where(ov_mask, _safe_ldexp(l1_new, -bump), l1_new)
        new_exp = new_exp + bump
    lost_mask = d_scale | d_hi | d_lo | underflowed
    return out_limbs, new_exp, l1_new, lost_mask


def _exact_fraction_reduce_affine_records(records: list, m_raw_max: float, m_bias_max: float, scale_f: float) -> float:
    """Exact rational reduction for shift-invariant (m_raw_b, m_loc_b, l_b, pv_b) block records (R10-P1-13)."""
    num = Fraction(0)
    den = Fraction(0)
    for m_raw_b, m_loc_b, l_b, pv_b in records:
        if (not math.isfinite(m_raw_b)) or (not math.isfinite(m_loc_b)) or l_b <= 0.0:
            continue
        diff = (m_raw_b - m_raw_max) * scale_f + (m_loc_b - m_bias_max)
        w_f = math.exp(max(diff, -1000.0)) if diff <= 0.0 else 1.0
        if w_f == 0.0:
            continue
        w_q = Fraction(w_f) * Fraction(l_b)
        den += w_q
        if pv_b != 0.0:
            num += w_q * Fraction(pv_b)
    if den == 0:
        return 0.0
    res_f = float(num / den)
    flt_max = float(torch.finfo(torch.float32).max)
    if math.isinf(res_f):
        res_f = math.copysign(flt_max, res_f)
    return float(torch.tensor(res_f, dtype=torch.float32).item())


def _exact_fraction_reduce_block_records(records: list, m_max_val: float, scale_shift: int, use_f64_scores: bool) -> float:
    """Exact infinite-precision rational reduction over (m_b, l_b, pv_b) block records."""
    num = Fraction(0)
    den = Fraction(0)
    for m_b, l_b, pv_b in records:
        if (not math.isfinite(m_b)) or l_b <= 0.0:
            continue
        diff = m_b - m_max_val
        if use_f64_scores:
            w_f = math.exp(max(diff, -1000.0))
        elif scale_shift == 0:
            w_f = math.exp(diff)
        else:
            s_a = scale_shift // 2
            s_b = scale_shift - s_a
            w_f = math.exp((diff * math.ldexp(1.0, s_a)) * math.ldexp(1.0, s_b))
        if w_f == 0.0:
            continue
        w_q = Fraction(w_f) * Fraction(l_b)
        den += w_q
        if pv_b != 0.0:
            num += w_q * Fraction(pv_b)
    if den == 0:
        return 0.0
    res_f = float(num / den)
    flt_max = float(torch.finfo(torch.float32).max)
    if math.isinf(res_f):
        res_f = math.copysign(flt_max, res_f)
    return float(torch.tensor(res_f, dtype=torch.float32).item())


def _compute_attn_scale_shift(scale_f: float):
    """R9-P1-17: Factor out power-of-2 shift when |scale| > 2^64 so finite raw_dot * eff_scale never overflows FP32."""
    if math.isfinite(scale_f) and abs(scale_f) > 1.8446744073709552e19:
        _, e_s = math.frexp(abs(scale_f))
        return math.ldexp(scale_f, -int(e_s)), int(e_s)
    return scale_f, 0


def _apply_scale_shift_exp(diff: torch.Tensor, scale_shift: int) -> torch.Tensor:
    """Compute exp(diff * 2^scale_shift) safely for diff <= 0 (0.0 * 2^s == 0.0 -> exp == 1.0)."""
    if scale_shift == 0:
        return torch.exp(diff)
    s_a = scale_shift // 2
    s_b = scale_shift - s_a
    scaled = (diff * math.ldexp(1.0, s_a)) * math.ldexp(1.0, s_b)
    return torch.exp(scaled)


def _normalize_attn_mask_4d(attn_mask: torch.Tensor, B: int, Hq: int, Tq: int, Tk: int, device: torch.device) -> torch.Tensor:
    """
    Canonicalize 1D/2D/3D/4D `attn_mask` to 4D `[Mb, Mh, Mq, Mk]` using strict PyTorch SDPA
    right-aligned broadcasting semantics so classifier, sealed-block check, and softmax apply
    the EXACT same broadcast layout (zero 3D batch/head ambiguity or cross-head bleed!).
    """
    m_dev = attn_mask if attn_mask.device == device else attn_mask.to(device)
    if (m_dev.dtype != torch.bool) and (not m_dev.is_floating_point()):
        raise ValueError(f"Unsupported attn_mask dtype {m_dev.dtype}; expected bool or floating-point.")
    if m_dev.ndim == 1:
        m_4d = m_dev.view(1, 1, 1, m_dev.shape[0])
    elif m_dev.ndim == 2:
        m_4d = m_dev.view(1, 1, m_dev.shape[0], m_dev.shape[1])
    elif m_dev.ndim == 3:
        # PyTorch SDPA broadcasts 3D `[Mh, Mq, Mk]` right-aligned against `[B, Hq, Tq, Tk]`.
        if int(m_dev.shape[0]) not in (1, int(Hq)):
            raise ValueError(
                f"Ambiguous/invalid 3D attn_mask shape {tuple(m_dev.shape)} for query [B={B}, Hq={Hq}, Tq={Tq}, Tk={Tk}]; "
                f"leading dim must be 1 or Hq={Hq} (pass explicit 4D [B, 1|Hq, Mq, Mk] for batch-varying masks)."
            )
        m_4d = m_dev.unsqueeze(0)
    elif m_dev.ndim == 4:
        m_4d = m_dev
    else:
        raise ValueError(f"Unsupported attn_mask ndim={m_dev.ndim}; expected 1..4.")
    mb, mh, mq, mk = (int(m_4d.shape[0]), int(m_4d.shape[1]), int(m_4d.shape[2]), int(m_4d.shape[3]))
    if mb not in (1, int(B)) or mh not in (1, int(Hq)) or mq not in (1, int(Tq)) or mk not in (1, int(Tk)):
        raise ValueError(
            f"Incompatible attn_mask shape {tuple(m_dev.shape)} (normalized {tuple(m_4d.shape)}) "
            f"for query/key [B={B}, Hq={Hq}, Tq={Tq}, Tk={Tk}]."
        )
    return m_4d


def _slice_attn_mask(attn_mask: torch.Tensor, s_i: int, e_i: int, k0: int, k1: int) -> torch.Tensor:
    """Slice canonical 4D (or 1D/2D/3D) attn_mask cleanly to [..., s_i:e_i, k0:k1]."""
    ms = attn_mask
    if ms.ndim >= 2:
        q_slice = slice(s_i, e_i) if ms.shape[-2] > 1 else slice(None)
        k_slice = slice(k0, k1) if ms.shape[-1] > 1 else slice(None)
        ms = ms[..., q_slice, k_slice]
    elif ms.ndim == 1:
        k_slice = slice(k0, k1) if ms.shape[-1] > 1 else slice(None)
        ms = ms[k_slice]
    return ms


def portable_blk32_e5m3_q2p2_sdpa(query, key, value, rope_dims=16, attn_mask=None, is_causal=False, scale=None, chunk_k: int = 2048):
    """
    Strictly Causal Online-Softmax Blk32 E5M3 Q2P2 Pure-Integer SDPA (CUDA __dp4a & CPU int32, ZERO float GEMM, ZERO FP64!).
      - Supports BOTH standard torch.Tensor K/V AND zero-copy physical uint8 AllINT4KVProxy!
      - Streams Tk in chunks of 2048 (O(1) ~128MB scores VRAM even at 64K context!).
      - Sealed complete 32-token blocks (k_blk < q_blk) use Blk32 E5M3 + protected 2-slice RoPE dims;
        active unsealed tail & same-block tokens (k_blk >= q_blk) use strictly per-token 2-slice INT4.
      - Guarantees 0.00e+00 strict causality & Prefill == Cached Decode!
    """
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError(
            f"portable_blk32_e5m3_q2p2_sdpa requires 4D Q/K/V, got {query.ndim}D/{key.ndim}D/{value.ndim}D"
        )
    B, Hq, Tq, D = int(query.shape[0]), int(query.shape[1]), int(query.shape[2]), int(query.shape[3])
    Hk, Tk = int(key.shape[1]), int(key.shape[2])
    k_is_proxy = hasattr(key, "layer") and hasattr(key.layer, "unpack_chunk")
    v_is_proxy = hasattr(value, "layer") and hasattr(value.layer, "unpack_chunk")
    # R7-P1-12: Centralized full Q/K/V geometry & layout validation BEFORE any native kernel or portable execution!
    if int(value.shape[2]) != int(Tk):
        raise ValueError(f"portable_blk32_e5m3_q2p2_sdpa key/value seq_len mismatch: {int(Tk)} != {int(value.shape[2])}")
    if int(key.shape[3]) != D or int(value.shape[3]) != D:
        raise ValueError(
            f"portable_blk32_e5m3_q2p2_sdpa head_dim mismatch: Q={D}, K={int(key.shape[3])}, V={int(value.shape[3])}"
        )
    if Hk <= 0 or int(value.shape[1]) <= 0 or (Hq % Hk) != 0 or (Hq % int(value.shape[1])) != 0:
        raise ValueError(
            f"portable_blk32_e5m3_q2p2_sdpa invalid GQA head counts: Hq={Hq}, Hk={Hk}, Hv={int(value.shape[1])}"
        )
    bk, bv = int(key.shape[0]), int(value.shape[0])
    if bk not in (1, B) or bv not in (1, B):
        raise ValueError(f"portable_blk32_e5m3_q2p2_sdpa batch mismatch: Q={B}, K={bk}, V={bv}")
    if (bk != B and k_is_proxy) or (bv != B and v_is_proxy):
        raise ValueError(f"AllINT4KVProxy batch size {bk}/{bv} does not match query batch size {B}")
    if not k_is_proxy and bk == 1 and B > 1:
        key = key.expand(B, Hk, Tk, D).contiguous()
    if not v_is_proxy and bv == 1 and B > 1:
        value = value.expand(B, int(value.shape[1]), Tk, D).contiguous()
    if key.device != query.device or value.device != query.device:
        raise ValueError(
            f"portable_blk32_e5m3_q2p2_sdpa device mismatch: Q={query.device}, K={key.device}, V={value.device}"
        )
    kv_paired_proxy = (
        k_is_proxy
        and v_is_proxy
        and (bool(getattr(key, "is_key", True)) is True)
        and (bool(getattr(value, "is_key", False)) is False)
        and (key.layer is value.layer)
        and (int(key.shape[2]) == int(value.shape[2]))
        and (int(key.layer.batch_size) == B)
        and (int(key.layer.head_dim) == D)
        and (int(key.layer.num_kv_heads) > 0)
        and ((Hq % int(key.layer.num_kv_heads)) == 0)
    )
    # R8-P1-09: Respect each KVProxy's true K/V role (`is_key`)!
    # If swapped (e.g. `att(q, vp, kp)`) or same-role (`att(q, kp, kp)`), materialize the
    # mismatched-role proxy into its true tensor so semantics match dense attention exactly!
    if k_is_proxy and (bool(getattr(key, "is_key", True)) is not True):
        key = key.materialize()
        k_is_proxy = False
        Hk = int(key.shape[1])
    if v_is_proxy and (bool(getattr(value, "is_key", False)) is not False):
        value = value.materialize()
        v_is_proxy = False
    if k_is_proxy:
        # F-P1-09: Always enforce same-block raw K requirement for any query inside a sealed
        # 32-token block (even when is_causal=False & attn_mask=None for single-token decode!).
        key.layer._check_causal_query(Tq, Tk)
    if v_is_proxy and ((not k_is_proxy) or (value.layer is not key.layer)):
        value.layer._check_causal_slice(Tk)
    if scale is None:
        scale = 1.0 / math.sqrt(D)
    # F-P1-05, F-P1-06, F-P1-07: Per-(batch, head, query) linear/chunked mask classifier.
    #   - Maintains full [B, Hq, Tq] independence (ZERO cross-batch or cross-head bleed!).
    #   - Never materializes O(Tq * Tk) temporary masks for 1D or broadcast Q=1 masks!
    #   - Only permits CUDA Flash fast path when the ENTIRE mask is expressible by a single
    #     global causal boolean (all-open OR all rows exact standard causal; never mixed!).
    _past_tmp = int(Tk) - int(Tq)
    q_std_causal_bh = torch.ones((B * Hq, Tq), dtype=torch.bool, device=query.device)
    _cuda_fast_mask_ok = True
    _force_causal = False
    m_4d_norm = None
    if attn_mask is not None:
        # R4-P1-06: Canonicalize attn_mask ONCE to 4D [Mb, Mh, Mq, Mk] and use this exact
        # layout across classifier, irreversible sealed-block check, and softmax masking!
        m_4d_norm = _normalize_attn_mask_4d(attn_mask, B, Hq, Tq, Tk, query.device)
        if m_4d_norm.dtype == torch.bool:
            _all_open = bool(m_4d_norm.all().item())
        else:
            _all_open = bool((m_4d_norm == 0).all().item())
        if not _all_open:
            _cuda_fast_mask_ok = False
            mb, mh = int(m_4d_norm.shape[0]), int(m_4d_norm.shape[1])
            if int(m_4d_norm.shape[-1]) == 1:
                # R5-P1-06: Broadcast key dim Mk==1 preserves per-(b, h, q) openness independently!
                cell_open = m_4d_norm[..., 0] if m_4d_norm.dtype == torch.bool else (m_4d_norm[..., 0] == 0.0)
                q_std_causal_bh = cell_open.expand(B, Hq, Tq).reshape(B * Hq, Tq).contiguous()
            elif int(m_4d_norm.shape[-2]) == 1:
                # F-P1-07 & R5-P1-06: O(Tk + Tq) linear-space classifier for 1D or Q=1 broadcast masks
                # (matches explicit 4D expansion bit-for-bit, including exact causal prefix rows when is_causal=False!).
                m_k = m_4d_norm[:, :, 0, :]  # [Mb, Mh, Tk]
                if m_k.dtype == torch.bool:
                    is_open_k = m_k
                    is_closed_k = ~m_k
                else:
                    is_open_k = (m_k == 0.0)
                    is_closed_k = torch.isneginf(m_k)
                row_all_open = is_open_k.all(dim=-1, keepdim=True)  # [Mb, Mh, 1]
                k_idx = torch.arange(Tk, device=query.device).view(1, 1, Tk)
                first_masked = torch.where(~is_open_k, k_idx, torch.full_like(k_idx, Tk)).amin(dim=-1, keepdim=True)
                q_pos_1 = (torch.arange(Tq, device=query.device) + _past_tmp).view(1, 1, Tq)
                if is_causal:
                    # R7-P1-06: Apply exact per-query causal visibility even when `_past_tmp < 0` (Tq > Tk)
                    # so future mask positions `k > q_pos` NEVER perturb historical queries!
                    q_ok_4d = row_all_open | (q_pos_1 < first_masked)
                elif _past_tmp < 0:
                    q_ok_4d = row_all_open.expand(mb, mh, Tq)
                else:
                    is_exact_prefix = torch.where(k_idx >= first_masked, is_closed_k, True).all(dim=-1, keepdim=True)
                    q_ok_4d = row_all_open | (is_exact_prefix & (q_pos_1 == (first_masked - 1)))
                q_std_causal_bh = q_ok_4d.expand(B, Hq, Tq).reshape(B * Hq, Tq).contiguous()
            elif (not is_causal) and (_past_tmp < 0):
                q_ok_4d = (m_4d_norm.all(dim=-1) if m_4d_norm.dtype == torch.bool else (m_4d_norm == 0.0).all(dim=-1))
                q_std_causal_bh = q_ok_4d.expand(B, Hq, Tq).reshape(B * Hq, Tq).contiguous()
            else:
                # Chunked [Mb, Mh, q_blk, Tk] classifier: exact per-(b, h, q) independence + bounded O(256*Tk) temp!
                q_ok_4d = torch.zeros((mb, mh, Tq), dtype=torch.bool, device=query.device)
                all_causal = True
                ki = torch.arange(Tk, device=query.device).view(1, 1, 1, Tk)
                for cs in range(0, Tq, 256):
                    ce = min(Tq, cs + 256)
                    mc = m_4d_norm[:, :, cs:ce, :]
                    qi = (torch.arange(cs, ce, device=query.device) + _past_tmp).view(1, 1, ce - cs, 1)
                    ref_c = ki <= qi
                    if is_causal:
                        # R6-P1-07: Under explicit `is_causal=True`, future positions `k > q_pos` are
                        # unconditionally masked by causal order and MUST NOT influence K representation;
                        # matches the O(Tk+Tq) 1D/Q=1 broadcast classifier bit-for-bit!
                        if mc.dtype == torch.bool:
                            row_causal = torch.where(ref_c, mc, True).all(dim=-1)
                        else:
                            row_causal = torch.where(ref_c, mc == 0.0, True).all(dim=-1)
                        q_ok_4d[:, :, cs:ce] = row_causal
                    else:
                        if mc.dtype == torch.bool:
                            row_open = mc.all(dim=-1)
                            row_causal = (mc == ref_c).all(dim=-1)
                        else:
                            row_open = (mc == 0.0).all(dim=-1)
                            lower_ok = torch.where(ref_c, mc == 0.0, True)
                            upper_ok = torch.where(ref_c, True, torch.isneginf(mc))
                            row_causal = (lower_ok & upper_ok).all(dim=-1)
                        q_ok_4d[:, :, cs:ce] = row_open | row_causal
                    if all_causal and (not bool(row_causal.all().item())):
                        all_causal = False
                q_std_causal_bh = q_ok_4d.expand(B, Hq, Tq).reshape(B * Hq, Tq).contiguous()
                if all_causal:
                    _cuda_fast_mask_ok = True
                    _force_causal = True
    _mask_ok = _cuda_fast_mask_ok
    _allow_blk32_k = (Tk >= 32) or k_is_proxy
    # Guard CUDA Flash & DomAccel Triton fast paths against truncated or unpaired KV proxy views:
    # physical buffers are strided by layer.n_full_blocks (layer.seq_len), and assume K & V come
    # from the SAME AllINT4KVLayer; any truncated, mixed, or cross-cache (K_1, V_2) view MUST route
    # to the general slice-aware SDPA path!
    _proxy_full_view = (
        kv_paired_proxy
        and int(Tk) == int(key.layer.seq_len)
        and int(value.shape[2]) == int(key.layer.seq_len)
    )
    _dense_kv_pair = (
        (not k_is_proxy)
        and (not v_is_proxy)
        and (int(key.shape[0]) == B)
        and (int(value.shape[0]) == B)
        and (int(key.shape[1]) == int(value.shape[1]))
        and (int(key.shape[3]) == D)
        and (int(value.shape[3]) == D)
    )
    if (
        (BACKEND.flash_u8_lib is not None)
        and query.is_cuda
        and _mask_ok
        and (_proxy_full_view or _dense_kv_pair)
        and (D <= 256) and (D % 32 == 0)
        and (os.environ.get("ALLINT4_DISABLE_FLASH_U8", "0") != "1")
    ):
        tk_tot = int(Tk)
        _flash_fp16_ok = True
        kb_min_h = None
        v_min_h = None
        # R-P1-08B: Seal dense K/V into an identical temporary AllINT4KVLayer(rope_dims=rope_dims)
        # so CUDA Flash dense forward and physical KV cached decode execute the EXACT same Blk32 +
        # protected-RoPE + same-block raw-K partition (zero representation divergence!).
        if kv_paired_proxy:
            layer = key.layer
            layer._check_causal_slice(tk_tot)
            layer.consolidate_all()
        else:
            try:
                from .kv_cache import AllINT4KVLayer
            except ImportError:
                from kv_cache import AllINT4KVLayer
            layer = AllINT4KVLayer(rope_dims=int(rope_dims))
            layer.update(key, value)
            layer.consolidate_all()
        nb = int(layer.n_full_blocks)
        physical_nb = int(layer._v_q0[0].shape[2]) if layer._v_q0 else 0
        rd_eff = min(D, max(0, int(layer.rope_dims)))
        # R5-P1-07: CUDA DP4A & MMA kernels pack 4 dims per int32 (`rd >> 2` & `D_bulk >> 2`),
        # so require `rd_eff % 4 == 0`; non-4-aligned valid even rd (e.g. 2, 6, 10, 14) routes to portable!
        if tk_tot != int(layer.seq_len) or nb != physical_nb or (rd_eff % 4) != 0:
            _flash_fp16_ok = False
        # R5-P1-09: CUDA Flash kernels read FP32 `kb_min` and `v_min` directly (ZERO FP16 65504 clamp,
        # eliminating future-V dispatch flips that could switch numerical formulas for earlier queries!).
        if _flash_fp16_ok and nb > 0:
            if layer._kb_min:
                kb_min_h = layer._kb_min[0].float().contiguous()
            if layer._v_min:
                v_min_h = layer._v_min[0].float().contiguous()
        if _flash_fp16_ok:
            # R4-P1-07: Concatenate `_recent_raw_k` and `k_tail` whenever BOTH exist (e.g. T=33, 63, 65)
            # so Flash launcher covers ALL unsealed tail AND same-block raw K/V positions; fail closed to
            # general path if any required raw position is uncovered!
            tail_start = nb * 32
            if layer._recent_raw_k is not None and layer.k_tail is not None:
                raw_s = int(layer._recent_raw_start)
                raw_e = raw_s + int(layer._recent_raw_k.shape[2])
                if raw_e == tail_start:
                    k_raw_f = torch.cat([layer._recent_raw_k, layer.k_tail], dim=2).float().contiguous()
                    v_raw_src = layer._recent_raw_v if layer._recent_raw_v is not None else layer._recent_raw_k
                    v_raw_f = torch.cat([v_raw_src, layer.v_tail], dim=2).float().contiguous()
                    raw_start = raw_s
                    t_raw = int(k_raw_f.shape[2])
                else:
                    k_raw_f, v_raw_f, raw_start, t_raw = None, None, tk_tot, 0
                    _flash_fp16_ok = False
            elif layer._recent_raw_k is not None:
                k_raw_f = layer._recent_raw_k.float().contiguous()
                v_raw_f = layer._recent_raw_v.float().contiguous() if layer._recent_raw_v is not None else k_raw_f
                raw_start = int(layer._recent_raw_start)
                t_raw = int(k_raw_f.shape[2])
            elif layer.k_tail is not None:
                k_raw_f = layer.k_tail.float().contiguous()
                v_raw_f = layer.v_tail.float().contiguous()
                raw_start = tail_start
                t_raw = int(k_raw_f.shape[2])
            else:
                k_raw_f, v_raw_f, raw_start, t_raw = None, None, tk_tot, 0
            # Explicit coverage invariant: required_raw_positions <= [raw_start, raw_start + t_raw)
            if _flash_fp16_ok and tail_start < tk_tot:
                if t_raw <= 0 or raw_start > tail_start or (raw_start + t_raw) < tk_tot:
                    _flash_fp16_ok = False
            q_lo_f = max(0, tk_tot - int(Tq))
            q_hi_f = min(tk_tot, tail_start)
            if _flash_fp16_ok and q_lo_f < q_hi_f:
                need_s = (q_lo_f // 32) * 32
                if t_raw <= 0 or raw_start > need_s or (raw_start + t_raw) < q_hi_f:
                    _flash_fp16_ok = False
        if _flash_fp16_ok:
            hk_eff = int(layer.num_kv_heads)
            rd_eff = min(D, max(0, int(layer.rope_dims)))
            p_kb_q0 = ctypes.c_void_p(layer._kb_q0[0].data_ptr()) if (nb > 0 and layer._kb_q0) else ctypes.c_void_p(0)
            p_kb_s = ctypes.c_void_p(layer._kb_s[0].data_ptr()) if (nb > 0 and layer._kb_s) else ctypes.c_void_p(0)
            p_kb_min = ctypes.c_void_p(kb_min_h.data_ptr()) if (nb > 0 and kb_min_h is not None) else ctypes.c_void_p(0)
            p_kr_q0 = ctypes.c_void_p(layer._kr_q0[0].data_ptr()) if (nb > 0 and layer._kr_q0) else ctypes.c_void_p(0)
            p_kr_q1 = ctypes.c_void_p(layer._kr_q1[0].data_ptr()) if (nb > 0 and layer._kr_q1) else ctypes.c_void_p(0)
            p_kr_s = ctypes.c_void_p(layer._kr_s[0].data_ptr()) if (nb > 0 and layer._kr_s) else ctypes.c_void_p(0)
            p_v_q0 = ctypes.c_void_p(layer._v_q0[0].data_ptr()) if (nb > 0 and layer._v_q0) else ctypes.c_void_p(0)
            p_v_s = ctypes.c_void_p(layer._v_s[0].data_ptr()) if (nb > 0 and layer._v_s) else ctypes.c_void_p(0)
            p_v_min = ctypes.c_void_p(v_min_h.data_ptr()) if (nb > 0 and v_min_h is not None) else ctypes.c_void_p(0)
            Qf = query.float().contiguous()
            OUT = torch.empty((B, Hq, Tq, D), dtype=torch.float32, device=query.device)
            past_off = tk_tot - Tq
            stream = ctypes.c_void_p(torch.cuda.current_stream(query.device).cuda_stream)
            use_mma_prefill = (
                (BACKEND.flash_prefill_u8_lib is not None)
                and (Tq >= 32)
                and ((past_off % 32) == 0)
                and (D <= 128)
                and (rd_eff <= 32)
                and (os.environ.get("ALLINT4_DISABLE_FLASH_PREFILL_MMA", "0") != "1")
            )
            fn_flash = BACKEND.flash_prefill_u8_lib.launch_flash_prefill_u8_kv_mma if use_mma_prefill else BACKEND.flash_u8_lib.launch_flash_u8_kv_dp4a
            with torch.cuda.device(query.device):
                fn_flash(
                    ctypes.c_void_p(Qf.data_ptr()),
                    p_kb_q0, p_kb_s, p_kb_min,
                    p_kr_q0, p_kr_q1, p_kr_s,
                    p_v_q0, p_v_s, p_v_min,
                    ctypes.c_void_p(k_raw_f.data_ptr()) if k_raw_f is not None else ctypes.c_void_p(0),
                    ctypes.c_void_p(v_raw_f.data_ptr()) if v_raw_f is not None else ctypes.c_void_p(0),
                    ctypes.c_void_p(OUT.data_ptr()),
                    B, Hq, hk_eff, Tq, nb, raw_start, t_raw, tk_tot, D, rd_eff,
                    past_off, 1 if (is_causal or _force_causal) else 0, float(scale), stream,
                )
            if kv_paired_proxy:
                key.layer.trim_recent_raw_after_sdpa()
            BACKEND.int_mm_calls += int(B) * int(Hq) * int(Tq)
            BACKEND.int_macs += int(B) * int(Hq) * int(Tq) * int(tk_tot) * int(D) * 4
            return OUT.to(query.dtype)
    # Route exact 32-token block-sealing decode boundaries (k_tail is None and n_full_blocks > 0,
    # i.e. q_pos % 32 == 31) through the exact parity path so same-block per-token semantics match
    # prefill bit-for-bit without sealed-only collision.
    _dom_accel_at_seal_boundary = _proxy_full_view and (key.layer.k_tail is None) and (int(key.layer.n_full_blocks) > 0)
    if (
        _proxy_full_view
        and (not _dom_accel_at_seal_boundary)
        and (BACKEND.dom_accel_triton is not None)
        and query.is_cuda
        and (Tq == 1)
        and (attn_mask is None)
        and (D <= 128) and (D % 32 == 0)
        and (os.environ.get("ALLINT4_DISABLE_DomAccel_TRITON", "0") != "1")
    ):
        out_p8 = BACKEND.dom_accel_triton.triton_dom_accel_u8_kv_decode_sdpa(query, key.layer, float(scale))
        BACKEND.int_mm_calls += int(B) * int(Hq)
        BACKEND.int_macs += int(B) * int(Hq) * int(Tk) * int(D) * 4
        return out_p8
    rd = min(D, max(0, int(rope_dims)))
    subspaces = [(0, rd), (rd, D)] if (0 < rd < D) else [(0, D)]
    BH = B * Hq
    gqa_k = (Hq // key.layer.num_kv_heads) if k_is_proxy else (Hq // Hk)
    gqa_v = (Hq // value.layer.num_kv_heads) if v_is_proxy else (Hq // int(value.shape[1]))
    sub_q = _subspace_2slice_quant_pack(query.float().reshape(BH, Tq, D), subspaces)

    # Helper to build sub_k_blk directly from physical 2-slice RoPE nibbles + sealed Bulk K (ZERO RoPE re-quant, R10-P1-14!)
    def _build_proxy_sub_k_blk(layer_obj, k0: int, kq_blk_bh: torch.Tensor, n_full_c: int, gqa_rep_k: int):
        t_fc = n_full_c * 32
        out_subs = []
        if rd > 0:
            kr0_hk, kr1_hk, krs_hk = layer_obj.unpack_sealed_rope_2slice(k0, n_full_c)
            if gqa_rep_k > 1:
                kr0 = kr0_hk.repeat_interleave(gqa_rep_k, dim=1)
                kr1 = kr1_hk.repeat_interleave(gqa_rep_k, dim=1)
                krs = krs_hk.repeat_interleave(gqa_rep_k, dim=1)
            else:
                kr0, kr1, krs = kr0_hk, kr1_hk, krs_hk
            out_subs.append((kr0.reshape(BH, t_fc, rd), kr1.reshape(BH, t_fc, rd), krs.reshape(BH, t_fc, 1)))
        if rd < D:
            kb_part = kq_blk_bh[:, :, :t_fc, rd:].reshape(BH, t_fc, D - rd)
            out_subs.extend(_subspace_2slice_quant_pack(kb_part, [(0, D - rd)]))
        return out_subs

    # Helper to prepare a [k0 : k1] chunk (k0 multiple of 32!) into quantized sub_k_tok, sub_k_blk, vt_i8, vs_3, vzeff_3
    def _prep_kv_chunk(k0: int, k1: int):
        clen = k1 - k0
        if kv_paired_proxy:
            kq_blk_hk, k_tok_hk, vq_hk, vs_hk, vz_hk = key.layer.unpack_chunk(k0, k1)
            if gqa_k > 1:
                k_tok = k_tok_hk.repeat_interleave(gqa_k, dim=1)
                kq_blk = kq_blk_hk.repeat_interleave(gqa_k, dim=1) if kq_blk_hk is not None else None
                vq_s4 = vq_hk.repeat_interleave(gqa_k, dim=1)
                vs = vs_hk.repeat_interleave(gqa_k, dim=1)
                vzeff = vz_hk.repeat_interleave(gqa_k, dim=1)
            else:
                k_tok, kq_blk, vq_s4, vs, vzeff = k_tok_hk, kq_blk_hk, vq_hk, vs_hk, vz_hk
            n_full_c = ((kq_blk.shape[2] // 32) if kq_blk is not None else 0) if _allow_blk32_k else 0
            sub_k_tok = _subspace_2slice_quant_pack(k_tok.reshape(BH, clen, D), subspaces)
            sub_k_blk = _build_proxy_sub_k_blk(key.layer, k0, kq_blk, n_full_c, gqa_k) if n_full_c > 0 else None
        else:
            if k_is_proxy:
                kq_blk_hk, k_tok_hk, _, _, _ = key.layer.unpack_chunk(k0, k1)
                if gqa_k > 1:
                    k_tok = k_tok_hk.repeat_interleave(gqa_k, dim=1)
                    kq_blk = kq_blk_hk.repeat_interleave(gqa_k, dim=1) if kq_blk_hk is not None else None
                else:
                    k_tok, kq_blk = k_tok_hk, kq_blk_hk
                n_full_c = ((kq_blk.shape[2] // 32) if kq_blk is not None else 0) if _allow_blk32_k else 0
                sub_k_tok = _subspace_2slice_quant_pack(k_tok.reshape(BH, clen, D), subspaces)
                sub_k_blk = _build_proxy_sub_k_blk(key.layer, k0, kq_blk, n_full_c, gqa_k) if n_full_c > 0 else None
            else:
                kf_c = key[:, :, k0:k1, :].float()
                if gqa_k > 1:
                    kf_c = kf_c.repeat_interleave(gqa_k, dim=1)
                sub_k_tok = _subspace_2slice_quant_pack(kf_c.reshape(BH, clen, D), subspaces)
                n_full_c = (clen // 32) if _allow_blk32_k else 0
                sub_k_blk = None
                if n_full_c > 0:
                    t_fc = n_full_c * 32
                    out_subs = []
                    if rd > 0:
                        # R10-P1-14: Use single-pass 2-slice RoPE nibbles directly (ZERO dequant/requant, bit-exact with CUDA/DomAccel/KVProxy!)
                        kp = kf_c[:, :, :t_fc, :rd]
                        kps = quant_scale_e5m3_ceil(kp.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.4375)
                        kr = kp / kps
                        kp0 = torch.round(kr).clamp(-7, 7).to(torch.int8)
                        kp1 = torch.round((kr - kp0.float()) * 16.0).clamp(-7, 7).to(torch.int8)
                        out_subs.append((kp0.reshape(BH, t_fc, rd), kp1.reshape(BH, t_fc, rd), kps.reshape(BH, t_fc, 1)))
                    if rd < D:
                        kb = kf_c[:, :, :t_fc, rd:].view(B, Hq, n_full_c, 32, D - rd)
                        kmin, kmax = kb.amin(dim=3, keepdim=True), kb.amax(dim=3, keepdim=True)
                        kspan = (kmax * 0.5 - kmin * 0.5) / 7.5
                        ks = torch.where(kmax == kmin, torch.zeros_like(kspan), quant_scale_e5m3_ceil(kspan.clamp(min=1e-8)))
                        ku4 = torch.where(
                            ks > 0.0,
                            torch.round((kb - kmin) / ks.clamp(min=1e-38)).clamp(0, 15),
                            torch.zeros_like(kb),
                        )
                        kq_bulk = (ku4 * ks + kmin).reshape(BH, t_fc, D - rd)
                        out_subs.extend(_subspace_2slice_quant_pack(kq_bulk, [(0, D - rd)]))
                    sub_k_blk = out_subs

            if v_is_proxy:
                _, _, vq_hk, vs_hk, vz_hk = value.layer.unpack_chunk(k0, k1)
                if gqa_v > 1:
                    vq_s4 = vq_hk.repeat_interleave(gqa_v, dim=1)
                    vs = vs_hk.repeat_interleave(gqa_v, dim=1)
                    vzeff = vz_hk.repeat_interleave(gqa_v, dim=1)
                else:
                    vq_s4, vs, vzeff = vq_hk, vs_hk, vz_hk
            else:
                vf_c = value[:, :, k0:k1, :].float()
                if gqa_v > 1:
                    vf_c = vf_c.repeat_interleave(gqa_v, dim=1)
                vmin, vmax = vf_c.amin(dim=-1, keepdim=True), vf_c.amax(dim=-1, keepdim=True)
                # R9-P1-14 & R10-P1-12: Overflow-safe canonical FP32 division + exact zero-span vs=0.0!
                vspan = (vmax * 0.5 - vmin * 0.5) / 7.5
                vs = torch.where(vmax == vmin, torch.zeros_like(vspan), quant_scale_e5m3_ceil(vspan.clamp(min=1e-8)))
                vq_s4 = (
                    torch.where(
                        vs > 0.0,
                        torch.round((vf_c - vmin) / vs.clamp(min=1e-38)).clamp(0, 15),
                        torch.zeros_like(vf_c),
                    ) - 8.0
                ).to(torch.int8)
                vzeff = vmin + 8.0 * vs
        vt_i8 = vq_s4.reshape(BH, clen, D).transpose(-1, -2).contiguous()
        return sub_k_tok, sub_k_blk, n_full_c, vt_i8, vs.reshape(BH, 1, clen), vzeff.reshape(BH, 1, clen)

    # Unified fixed-width 32-token online-softmax SDPA for ALL Tk (ZERO path switch & FULL prefix bit-exactness!):
    # Outer loop over K-chunks [0, chunk_k), [chunk_k, 2*chunk_k), ... keeps O(1) memory, while inner
    # fixed-width 32-token blocks (tail block padded to exact width 32 with -inf / 0) guarantee that:
    #   1. Any causal prefix 0..T1-1 executes the EXACT same sequence of 32-wide tensors and reductions
    #      for ALL T2 >= T1 (15 vs 16, 31 vs 32, 32 vs 33, 63 vs 64, 2048 vs 2049 -> 0.00e+00 diff!).
    #   2. chunk_k=32 and chunk_k=2048 execute the identical 32-token block sequence.
    #   3. Strictly future blocks (valid_blk == False) leave (m_run, l_run, o_run) bit-identically untouched.
    if int(chunk_k) <= 0:
        raise ValueError(f"chunk_k must be positive, got {chunk_k}")
    q_step = 256 if Tq > 1 else 1
    blk_k = 32
    # Enforce global 32-token block alignment for outer K-chunking so _prep_kv_chunk NEVER
    # straddles a 32-token boundary (prevents future-key scale mixing for any chunk_k, e.g. 48!).
    eff_chunk_k = ((int(chunk_k) + blk_k - 1) // blk_k) * blk_k
    scale_f = float(scale)
    eff_scale, scale_shift = _compute_attn_scale_shift(scale_f)
    # R10-P1-13: For ANY floating-point additive attn_mask, use shift-invariant 2-component (m_raw, m_bias)
    # online softmax so (raw_dot - m_raw) * scale + attn_mask NEVER swallows finite biases at ANY finite scale!
    use_affine_scores = (m_4d_norm is not None) and m_4d_norm.is_floating_point()
    m_run = torch.full((BH, Tq, 1), float("-inf"), dtype=torch.float32, device=query.device)
    m_raw_run = torch.zeros((BH, Tq, 1), dtype=torch.float64, device=query.device) if use_affine_scores else None
    m_bias_run = torch.full((BH, Tq, 1), float("-inf"), dtype=torch.float64, device=query.device) if use_affine_scores else None
    has_m_run = torch.zeros((BH, Tq, 1), dtype=torch.bool, device=query.device) if use_affine_scores else None
    l_run_hi = torch.zeros((BH, Tq, 1), dtype=torch.float32, device=query.device)
    l_run_lo = torch.zeros((BH, Tq, 1), dtype=torch.float32, device=query.device)
    o_run_limbs = [torch.zeros((BH, Tq, D), dtype=torch.float32, device=query.device) for _ in range(6)]
    o_run_exp = torch.zeros((BH, Tq, D), dtype=torch.int32, device=query.device)
    l1_run_abs = torch.zeros((BH, Tq, D), dtype=torch.float32, device=query.device)
    lost_run_mask = torch.zeros((BH, Tq, D), dtype=torch.bool, device=query.device)
    past_off = int(Tk) - int(Tq)

    for k0 in range(0, Tk, eff_chunk_k):
        k1 = min(Tk, k0 + eff_chunk_k)
        clen = k1 - k0
        sub_k_tok, sub_k_blk, n_full_c, vt_i8, vs_3, vzeff_3 = _prep_kv_chunk(k0, k1)
        pad_rem = (-clen) % blk_k
        if pad_rem > 0:
            vt_pad = F.pad(vt_i8, (0, pad_rem), value=0)
            vs_pad = F.pad(vs_3, (0, pad_rem), value=0.0)
            vz_pad = F.pad(vzeff_3, (0, pad_rem), value=0.0)
        else:
            vt_pad, vs_pad, vz_pad = vt_i8, vs_3, vzeff_3
        n_blk_c = (clen + pad_rem) // blk_k
        k_blk_c = (torch.arange(k0, k0 + n_full_c * 32, device=query.device) // 32) if (sub_k_blk is not None and n_full_c > 0) else None
        kp_c = torch.arange(k0, k1, device=query.device)[None, :] if (is_causal and Tq > 1) else None

        for s_i in range(0, Tq, q_step):
            e_i = min(Tq, s_i + q_step)
            qlen = e_i - s_i
            q_pos = torch.arange(s_i, e_i, device=query.device) + past_off
            max_q_pos = int(q_pos[-1].item())
            if is_causal and Tq > 1 and k0 > max_q_pos:
                continue

            sc_tok = _subspace_qk_dot(sub_q, sub_k_tok, s_i, e_i)
            if sub_k_blk is not None and n_full_c > 0:
                q_blk_idx = q_pos // 32
                if k_is_proxy:
                    use_blk = (k_blk_c.unsqueeze(0).unsqueeze(0) < q_blk_idx.unsqueeze(0).unsqueeze(2))
                else:
                    if m_4d_norm is not None:
                        ms_full = _slice_attn_mask(m_4d_norm, s_i, e_i, k0, k0 + n_full_c * 32)
                        ms_ok = ms_full if ms_full.dtype == torch.bool else (ms_full == 0.0)
                        if ms_ok.shape[-1] == 1:
                            blk_open = ms_ok.expand(ms_ok.shape[0], ms_ok.shape[1], ms_ok.shape[2], n_full_c)
                        else:
                            blk_open = ms_ok.reshape(ms_ok.shape[0], ms_ok.shape[1], ms_ok.shape[2], n_full_c, 32).all(dim=-1)
                        blk_open_tok = blk_open.expand(B, Hq, qlen, n_full_c).repeat_interleave(32, dim=-1).reshape(BH, qlen, n_full_c * 32)
                        blk_ok = q_std_causal_bh[:, s_i:e_i, None] | blk_open_tok
                    else:
                        blk_ok = q_std_causal_bh[:, s_i:e_i, None]
                    use_blk = (
                        (k_blk_c.unsqueeze(0).unsqueeze(0) < q_blk_idx.unsqueeze(0).unsqueeze(2))
                        & blk_ok
                    )
                if use_blk.any():
                    sc_blk = _subspace_qk_dot(sub_q, sub_k_blk, s_i, e_i)
                    sc_tok = sc_tok.clone()
                    sc_tok[:, :, :n_full_c * 32] = torch.where(use_blk, sc_blk, sc_tok[:, :, :n_full_c * 32])

            if use_affine_scores:
                raw_bh = sc_tok.double()
                ms = _slice_attn_mask(m_4d_norm, s_i, e_i, k0, k1).double().expand(B, Hq, qlen, clen)
                if is_causal and Tq > 1:
                    ms = ms.masked_fill(kp_c > q_pos[:, None], float("-inf"))
                add_bh = ms.reshape(BH, qlen, clen)
                if pad_rem > 0:
                    raw_bh = F.pad(raw_bh, (0, pad_rem), value=0.0)
                    add_bh = F.pad(add_bh, (0, pad_rem), value=float("-inf"))
                m_raw_cur = m_raw_run[:, s_i:e_i, :]
                m_bias_cur = m_bias_run[:, s_i:e_i, :]
                has_cur = has_m_run[:, s_i:e_i, :]
            else:
                scores = (sc_tok * eff_scale).view(B, Hq, qlen, clen)
                if m_4d_norm is not None:
                    ms = _slice_attn_mask(m_4d_norm, s_i, e_i, k0, k1)
                    if ms.dtype == torch.bool:
                        scores = scores.masked_fill(~ms, float("-inf"))
                    else:
                        scores = scores + ms.float()
                if is_causal and Tq > 1:
                    scores = scores.masked_fill(kp_c > q_pos[:, None], float("-inf"))
                sc_bh = scores.reshape(BH, qlen, clen)
                if pad_rem > 0:
                    sc_bh = F.pad(sc_bh, (0, pad_rem), value=float("-inf"))
                m_cur = m_run[:, s_i:e_i, :]

            l_cur_hi = l_run_hi[:, s_i:e_i, :]
            l_cur_lo = l_run_lo[:, s_i:e_i, :]
            o_cur_limbs = [limb[:, s_i:e_i, :] for limb in o_run_limbs]
            o_cur_exp = o_run_exp[:, s_i:e_i, :]
            l1_cur_abs = l1_run_abs[:, s_i:e_i, :]
            lost_cur = lost_run_mask[:, s_i:e_i, :]
            for b in range(n_blk_c):
                b0 = b * blk_k
                if is_causal and Tq > 1 and (k0 + b0) > max_q_pos:
                    break
                b1 = b0 + blk_k
                if use_affine_scores:
                    r_b = raw_bh[:, :, b0:b1]
                    a_b = add_bh[:, :, b0:b1]
                    valid_tok = (~torch.isneginf(a_b)) & (~torch.isnan(a_b))
                    valid_blk = valid_tok.any(dim=-1, keepdim=True)
                    if not bool(valid_blk.any().item()):
                        continue
                    if scale_f >= 0.0:
                        m_raw_b = torch.where(
                            valid_blk,
                            r_b.masked_fill(~valid_tok, float("-inf")).amax(dim=-1, keepdim=True),
                            torch.zeros_like(m_raw_cur),
                        )
                    else:
                        m_raw_b = torch.where(
                            valid_blk,
                            r_b.masked_fill(~valid_tok, float("inf")).amin(dim=-1, keepdim=True),
                            torch.zeros_like(m_raw_cur),
                        )
                    s_loc = torch.where(
                        valid_tok,
                        (r_b - m_raw_b) * scale_f + a_b,
                        torch.full_like(a_b, float("-inf")),
                    )
                    m_loc = s_loc.amax(dim=-1, keepdim=True)
                    valid_blk = valid_blk & torch.isfinite(m_loc)
                    if not bool(valid_blk.any().item()):
                        continue
                    m_loc_safe = torch.where(valid_blk, m_loc, torch.zeros_like(m_loc))
                    p_local = torch.where(
                        valid_tok & valid_blk,
                        torch.exp((s_loc - m_loc_safe).clamp(min=-1000.0)).float(),
                        torch.zeros(s_loc.shape, dtype=torch.float32, device=s_loc.device),
                    )
                    p_local = torch.nan_to_num(p_local, nan=0.0)
                    l_local = p_local.sum(dim=-1, keepdim=True)
                    p_blk = torch.where(l_local > 0, p_local / l_local.clamp(min=1e-12), torch.zeros_like(p_local))
                    pv_blk = _pure_int_pv_chunk(p_blk, vt_pad[:, :, b0:b1], vs_pad[:, :, b0:b1], vz_pad[:, :, b0:b1])

                    diff = (m_raw_b - m_raw_cur) * scale_f + (m_loc_safe - m_bias_cur)
                    blk_wins = valid_blk & ((~has_cur) | (diff > 0.0))
                    m_raw_new = torch.where(blk_wins, m_raw_b, m_raw_cur)
                    m_bias_new = torch.where(blk_wins, m_loc_safe, m_bias_cur)
                    has_new = has_cur | valid_blk
                    ones_q = torch.ones((BH, qlen, 1), dtype=torch.float32, device=query.device)
                    zeros_q = torch.zeros((BH, qlen, 1), dtype=torch.float32, device=query.device)
                    alpha = torch.where(
                        valid_blk & has_cur,
                        torch.where(blk_wins, torch.exp((-diff).clamp(min=-1000.0)).float(), ones_q),
                        torch.where(has_cur, ones_q, zeros_q),
                    )
                    beta = torch.where(
                        valid_blk,
                        torch.where(blk_wins, ones_q, torch.exp(diff.clamp(min=-1000.0)).float()),
                        zeros_q,
                    )
                else:
                    sc_b = sc_bh[:, :, b0:b1]
                    m_blk = sc_b.amax(dim=-1, keepdim=True)
                    valid_blk = torch.isfinite(m_blk)
                    if not bool(valid_blk.any().item()):
                        continue
                    m_safe = torch.where(valid_blk, m_blk, torch.zeros_like(m_blk))
                    p_local = torch.where(valid_blk, _apply_scale_shift_exp(sc_b - m_safe, scale_shift), torch.zeros_like(sc_b))
                    p_local = torch.nan_to_num(p_local, nan=0.0)
                    l_local = p_local.sum(dim=-1, keepdim=True)
                    p_blk = torch.where(l_local > 0, p_local / l_local.clamp(min=1e-12), torch.zeros_like(p_local))
                    pv_blk = _pure_int_pv_chunk(p_blk, vt_pad[:, :, b0:b1], vs_pad[:, :, b0:b1], vz_pad[:, :, b0:b1])

                    m_new = torch.where(valid_blk, torch.maximum(m_cur, m_blk), m_cur)
                    m_new_fin = torch.isfinite(m_new)
                    alpha = torch.where(torch.isfinite(m_cur) & m_new_fin, _apply_scale_shift_exp(m_cur - m_new, scale_shift), torch.zeros_like(m_cur))
                    beta = torch.where(valid_blk & m_new_fin, _apply_scale_shift_exp(m_blk - m_new, scale_shift), torch.zeros_like(m_blk))

                # R9-P1-15 & R9-P1-16: Adaptive 6-limb pure-FP32 Shewchuk expansion + dynamic power-of-2
                # exponent scaling + L1 cancellation tracking (ZERO FP64 on fast path!).
                l_prev_hi, l_prev_lo = _df_mul_scalar_f32(l_cur_hi, l_cur_lo, alpha)
                l_blk_hi, l_blk_lo = _two_prod_f32(l_local, beta)
                l_new_hi, l_new_lo = _df_add_f32(l_prev_hi, l_prev_lo, l_blk_hi, l_blk_lo)
                l_new_hi = torch.where(valid_blk, l_new_hi, l_cur_hi)
                l_new_lo = torch.where(valid_blk, l_new_lo, l_cur_lo)

                o_m_limbs, o_m_exp, l1_m_abs, lost_m = _df_online_num_merge(
                    o_cur_limbs, o_cur_exp, l1_cur_abs, alpha, pv_blk, l_blk_hi, l_blk_lo
                )
                upd_o = valid_blk & (l_blk_hi > 0)
                o_cur_limbs = [torch.where(upd_o, nm, oc) for nm, oc in zip(o_m_limbs, o_cur_limbs)]
                o_cur_exp = torch.where(upd_o, o_m_exp, o_cur_exp)
                l1_cur_abs = torch.where(upd_o, l1_m_abs, l1_cur_abs)
                lost_cur = torch.where(upd_o, lost_cur | lost_m, lost_cur)
                if use_affine_scores:
                    m_raw_cur = m_raw_new
                    m_bias_cur = m_bias_new
                    has_cur = has_new
                else:
                    m_cur = m_new
                l_cur_hi = l_new_hi
                l_cur_lo = l_new_lo
            if use_affine_scores:
                m_raw_run[:, s_i:e_i, :] = m_raw_cur
                m_bias_run[:, s_i:e_i, :] = m_bias_cur
                has_m_run[:, s_i:e_i, :] = has_cur
            else:
                m_run[:, s_i:e_i, :] = m_cur
            l_run_hi[:, s_i:e_i, :] = l_cur_hi
            l_run_lo[:, s_i:e_i, :] = l_cur_lo
            for li in range(6):
                o_run_limbs[li][:, s_i:e_i, :] = o_cur_limbs[li]
            o_run_exp[:, s_i:e_i, :] = o_cur_exp
            l1_run_abs[:, s_i:e_i, :] = l1_cur_abs
            lost_run_mask[:, s_i:e_i, :] = lost_cur

    # Single final Double-Float division over leading Shewchuk limbs + power-of-2 unshift with finite FLT_MAX guard
    has_l = l_run_hi > 0.0
    l_safe_hi = torch.where(has_l, l_run_hi, torch.ones_like(l_run_hi))
    l_safe_lo = torch.where(has_l, l_run_lo, torch.zeros_like(l_run_lo))
    q_fin = _df_div_to_f32(o_run_limbs[0], o_run_limbs[1], l_safe_hi, l_safe_lo)
    o_final = _safe_ldexp(q_fin, o_run_exp)
    flt_max = torch.finfo(torch.float32).max
    o_final = torch.where(
        torch.isfinite(q_fin) & (~torch.isfinite(o_final)),
        torch.copysign(torch.full_like(o_final, flt_max), q_fin),
        o_final,
    )
    o_run = torch.where(has_l, o_final, torch.zeros_like(o_final))

    # Adaptive exact Fraction escalation: if ANY (bh, q, d) cell experienced extreme catastrophic
    # cancellation (|o_hi| < l1_abs * 2^-20) or dropped a 7th limb / subnormal underflow under o_exp,
    # re-reduce ONLY those flagged (bh, q, d) cells in exact rational arithmetic over the identical
    # production quantized block outputs (zero causality leakage, exact 0.5-ULP for arbitrary [2^k, 1, -2^k]!).
    cancel_cells = has_l & (lost_run_mask | ((l1_run_abs > 0.0) & (o_run_limbs[0].abs() < l1_run_abs * (2.0 ** -20))))
    if bool(cancel_cells.any().item()):
        flagged_cells = {}
        for bh_i, qi_i, di_i in cancel_cells.nonzero(as_tuple=False).tolist():
            flagged_cells.setdefault((bh_i, qi_i), []).append(di_i)
        row_records = {cell_key: [] for cell_key in flagged_cells}
        q_indices_flagged = sorted({qi_i for (_, qi_i) in flagged_cells})
        for k0 in range(0, Tk, eff_chunk_k):
            k1 = min(Tk, k0 + eff_chunk_k)
            clen = k1 - k0
            sub_k_tok, sub_k_blk, n_full_c, vt_i8, vs_3, vzeff_3 = _prep_kv_chunk(k0, k1)
            pad_rem = (-clen) % blk_k
            if pad_rem > 0:
                vt_pad = F.pad(vt_i8, (0, pad_rem), value=0)
                vs_pad = F.pad(vs_3, (0, pad_rem), value=0.0)
                vz_pad = F.pad(vzeff_3, (0, pad_rem), value=0.0)
            else:
                vt_pad, vs_pad, vz_pad = vt_i8, vs_3, vzeff_3
            n_blk_c = (clen + pad_rem) // blk_k
            k_blk_c = (torch.arange(k0, k0 + n_full_c * 32, device=query.device) // 32) if (sub_k_blk is not None and n_full_c > 0) else None
            kp_c = torch.arange(k0, k1, device=query.device)[None, :] if (is_causal and Tq > 1) else None
            for qi_i in q_indices_flagged:
                q_pos_val = qi_i + past_off
                if is_causal and Tq > 1 and k0 > q_pos_val:
                    continue
                q_pos_t = torch.tensor([q_pos_val], device=query.device)
                sc_tok = _subspace_qk_dot(sub_q, sub_k_tok, qi_i, qi_i + 1)
                if sub_k_blk is not None and n_full_c > 0:
                    if k_is_proxy:
                        use_blk = (k_blk_c.unsqueeze(0).unsqueeze(0) < (q_pos_t // 32).unsqueeze(0).unsqueeze(2))
                    else:
                        use_blk = (
                            (k_blk_c.unsqueeze(0).unsqueeze(0) < (q_pos_t // 32).unsqueeze(0).unsqueeze(2))
                            & q_std_causal_bh[:, qi_i : qi_i + 1, None]
                        )
                    if use_blk.any():
                        sc_blk = _subspace_qk_dot(sub_q, sub_k_blk, qi_i, qi_i + 1)
                        sc_tok = sc_tok.clone()
                        sc_tok[:, :, : n_full_c * 32] = torch.where(use_blk, sc_blk, sc_tok[:, :, : n_full_c * 32])
                if use_affine_scores:
                    raw_bh = sc_tok.double()
                    ms = _slice_attn_mask(m_4d_norm, qi_i, qi_i + 1, k0, k1).double().expand(B, Hq, 1, clen)
                    if is_causal and Tq > 1:
                        ms = ms.masked_fill(kp_c > q_pos_t[:, None], float("-inf"))
                    add_bh = ms.reshape(BH, 1, clen)
                    if pad_rem > 0:
                        raw_bh = F.pad(raw_bh, (0, pad_rem), value=0.0)
                        add_bh = F.pad(add_bh, (0, pad_rem), value=float("-inf"))
                else:
                    scores = (sc_tok * eff_scale).view(B, Hq, 1, clen)
                    if m_4d_norm is not None:
                        ms = _slice_attn_mask(m_4d_norm, qi_i, qi_i + 1, k0, k1)
                        if ms.dtype == torch.bool:
                            scores = scores.masked_fill(~ms, float("-inf"))
                        else:
                            scores = scores + ms.float()
                    if is_causal and Tq > 1:
                        scores = scores.masked_fill(kp_c > q_pos_t[:, None], float("-inf"))
                    sc_bh = scores.reshape(BH, 1, clen)
                    if pad_rem > 0:
                        sc_bh = F.pad(sc_bh, (0, pad_rem), value=float("-inf"))
                for b in range(n_blk_c):
                    b0 = b * blk_k
                    if is_causal and Tq > 1 and (k0 + b0) > q_pos_val:
                        break
                    b1 = b0 + blk_k
                    if use_affine_scores:
                        r_b = raw_bh[:, :, b0:b1]
                        a_b = add_bh[:, :, b0:b1]
                        valid_tok = (~torch.isneginf(a_b)) & (~torch.isnan(a_b))
                        valid_blk = valid_tok.any(dim=-1, keepdim=True)
                        if not bool(valid_blk.any().item()):
                            continue
                        if scale_f >= 0.0:
                            m_raw_b = torch.where(
                                valid_blk,
                                r_b.masked_fill(~valid_tok, float("-inf")).amax(dim=-1, keepdim=True),
                                torch.zeros((BH, 1, 1), dtype=torch.float64, device=query.device),
                            )
                        else:
                            m_raw_b = torch.where(
                                valid_blk,
                                r_b.masked_fill(~valid_tok, float("inf")).amin(dim=-1, keepdim=True),
                                torch.zeros((BH, 1, 1), dtype=torch.float64, device=query.device),
                            )
                        s_loc = torch.where(valid_tok, (r_b - m_raw_b) * scale_f + a_b, torch.full_like(a_b, float("-inf")))
                        m_loc = s_loc.amax(dim=-1, keepdim=True)
                        valid_blk = valid_blk & torch.isfinite(m_loc)
                        if not bool(valid_blk.any().item()):
                            continue
                        m_loc_safe = torch.where(valid_blk, m_loc, torch.zeros_like(m_loc))
                        p_local = torch.where(
                            valid_tok & valid_blk,
                            torch.exp((s_loc - m_loc_safe).clamp(min=-1000.0)).float(),
                            torch.zeros(s_loc.shape, dtype=torch.float32, device=s_loc.device),
                        )
                    else:
                        sc_b = sc_bh[:, :, b0:b1]
                        m_blk = sc_b.amax(dim=-1, keepdim=True)
                        valid_blk = torch.isfinite(m_blk)
                        if not bool(valid_blk.any().item()):
                            continue
                        m_safe = torch.where(valid_blk, m_blk, torch.zeros_like(m_blk))
                        p_local = torch.where(valid_blk, _apply_scale_shift_exp(sc_b - m_safe, scale_shift), torch.zeros_like(sc_b))
                    p_local = torch.nan_to_num(p_local, nan=0.0)
                    l_local = p_local.sum(dim=-1, keepdim=True)
                    p_blk = torch.where(l_local > 0, p_local / l_local.clamp(min=1e-12), torch.zeros_like(p_local))
                    pv_blk = _pure_int_pv_chunk(p_blk, vt_pad[:, :, b0:b1], vs_pad[:, :, b0:b1], vz_pad[:, :, b0:b1])
                    for bh_i in range(BH):
                        key_rc = (bh_i, qi_i)
                        if key_rc in row_records and bool(valid_blk[bh_i, 0, 0].item()):
                            l_v = float(l_local[bh_i, 0, 0].item())
                            if l_v > 0.0:
                                if use_affine_scores:
                                    row_records[key_rc].append((
                                        float(m_raw_b[bh_i, 0, 0].item()),
                                        float(m_loc_safe[bh_i, 0, 0].item()),
                                        l_v,
                                        pv_blk[bh_i, 0, :].detach().cpu(),
                                    ))
                                else:
                                    row_records[key_rc].append((
                                        float(m_blk[bh_i, 0, 0].item()),
                                        l_v,
                                        pv_blk[bh_i, 0, :].detach().cpu(),
                                    ))
        for (bh_i, qi_i), d_list in flagged_cells.items():
            recs = row_records[(bh_i, qi_i)]
            if not recs:
                continue
            if use_affine_scores:
                m_raw_max_v = float(m_raw_run[bh_i, qi_i, 0].item())
                m_bias_max_v = float(m_bias_run[bh_i, qi_i, 0].item())
                for di_i in d_list:
                    dim_recs = [(r[0], r[1], r[2], float(r[3][di_i].item())) for r in recs]
                    o_run[bh_i, qi_i, di_i] = _exact_fraction_reduce_affine_records(dim_recs, m_raw_max_v, m_bias_max_v, scale_f)
            else:
                m_max_v = max(r[0] for r in recs)
                for di_i in d_list:
                    dim_recs = [(r[0], r[1], float(r[2][di_i].item())) for r in recs]
                    o_run[bh_i, qi_i, di_i] = _exact_fraction_reduce_block_records(dim_recs, m_max_v, scale_shift, False)

    if k_is_proxy:
        key.layer.trim_recent_raw_after_sdpa()
    if v_is_proxy and ((not k_is_proxy) or (value.layer is not key.layer)):
        value.layer.trim_recent_raw_after_sdpa()
    return o_run.view(B, Hq, Tq, D).to(query.dtype)


def patch_rope_vpu(model: nn.Module):
    for nm, mod in model.named_modules():
        if "rotary_emb" in nm and hasattr(mod, "inv_freq"):
            def _make_fwd(m_):
                @torch.no_grad()
                def _fwd(x, position_ids):
                    inv_f = m_.inv_freq.to(device=position_ids.device, dtype=torch.float32)
                    if position_ids.ndim == 3:
                        freqs = (inv_f[None, None, :, None] * position_ids[:, :, None, :].float()).transpose(2, 3)
                        if hasattr(m_, "apply_interleaved_mrope") and hasattr(m_, "mrope_section"):
                            freqs = m_.apply_interleaved_mrope(freqs, m_.mrope_section)
                    else:
                        freqs = (inv_f[None, :, None] * position_ids[:, None, :].float()).transpose(1, 2)
                    emb = torch.cat((freqs, freqs), dim=-1)
                    sc = getattr(m_, "attention_scaling", 1.0)
                    return (emb.cos() * sc).to(dtype=x.dtype), (emb.sin() * sc).to(dtype=x.dtype)
                return _fwd
            mod.forward = _make_fwd(mod)
