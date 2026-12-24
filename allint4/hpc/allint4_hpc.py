#!/usr/bin/env python3
"""
AllINT4-HPC: Reproducible High-Precision FP64 and DD106 Scientific Computing on
Commodity AI INT4/INT8 Accelerators.

Portable, reusable scientific computing library that enables deterministic IEEE-754
binary64 (FP64) and 106-bit double-double (DD106) linear algebra and scientific
solvers on commodity AI accelerators---including NPUs whose native ``float64`` path
silently downcasts to ``float32``---using native ``int8 x int8 -> int32`` matrix
engines, pure-``int64`` bitwise IEEE-754 slice encoding, and overflow-free on-device
``int64`` anti-diagonal super-limb folding.

Core capabilities:
  1. Runtime hardware capability probe & anti-silent-downcast guard (``probe_hardware``),
     testing scalar ULPs, GEMM fidelity, native ``torch._int_mm``, and on-device
     ``int64`` bitwise shift support.
  2. Pure-``int64`` IEEE-754 bitwise balanced radix-``2^b`` encoder (``b in {4, 6, 7}``)
     requiring zero device ``float64`` arithmetic, handling zero rows, subnormals,
     and extreme exponent spreads cleanly on both CPU and GPU/XPU.
  3. Overflow-free on-device ``int32 -> int64`` anti-diagonal super-limb folding
     (Theorem 1, enforcing ``w <= 61``) with lossless 38-bit + 26-bit ``int64 -> DD106``
     conversion, plus rigorous per-entry error bounds and optional midpoint-guarded
     certified binary64 rounding (``certified_exact=True``) with exact rational fallback.
  4. Full 54-bit (3 x 18-bit limbs) associative ``exact_int64_dot`` inner product
     preserving all 53 significant bits of IEEE-754 binary64.
  5. Composable scientific solvers:
       - Power-of-2 Ruiz equilibration & guard-sliced FP64/DD106 iterative refinement
         (``ruiz_equilibrate_pow2``, ``solve_linear_ir``).
       - 2D variable-coefficient Poisson PCG (expanded, flux-difference, and DD106
         modes) and implicit Crank-Nicolson heat diffusion
         (``solve_poisson_2d_pcg``, ``solve_heat_2d_crank_nicolson``).
       - Dense symmetric block-subspace eigensolver (``eigsh_subspace``).
       - Bit-reproducible symplectic N-body integrator (``nbody_symplectic_integrate``).

Supports PyTorch (CUDA/XPU/CPU), NumPy (CPU vectorized), and zero-dependency Python.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore

_CPP_EXT_CACHE: Optional[Any] = None
_CPP_EXT_TRIED: bool = False


def get_cpp_ext(auto_build: bool = True) -> Optional[Any]:
    """
    Load (and optionally compile on-demand) the standalone C++17 + OpenMP
    acceleration extension ``allint4_hpc_ext.cpp`` if available next to this module.
    """
    global _CPP_EXT_CACHE, _CPP_EXT_TRIED
    if _CPP_EXT_TRIED:
        return _CPP_EXT_CACHE
    _CPP_EXT_TRIED = True
    if os.environ.get("ALLINT4_DISABLE_CPP_EXT", "0") == "1":
        return None
    here = Path(__file__).resolve().parent
    ext_suffix = ".dylib" if sys.platform == "darwin" else ".so"
    lib_path = here / f"liballint4_hpc_ext{ext_suffix}"
    src_path = here / "allint4_hpc_ext.cpp"

    if auto_build and src_path.exists():
        need_build = (not lib_path.exists()) or (src_path.stat().st_mtime > lib_path.stat().st_mtime)
        if need_build:
            cmds = (
                [
                    ["clang++", "-O3", "-std=c++17", "-ffp-contract=off", "-shared", "-fPIC", str(src_path), "-o", str(lib_path)],
                ]
                if sys.platform == "darwin"
                else [
                    ["g++", "-O3", "-std=c++17", "-fopenmp", "-ffp-contract=off", "-shared", "-fPIC", str(src_path), "-o", str(lib_path)],
                    ["g++", "-O3", "-std=c++17", "-ffp-contract=off", "-shared", "-fPIC", str(src_path), "-o", str(lib_path)],
                ]
            )
            for cmd in cmds:
                try:
                    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
                    if res.returncode == 0 and lib_path.exists():
                        break
                except Exception:
                    continue

    if not lib_path.exists():
        return None

    try:
        lib = ctypes.CDLL(str(lib_path))
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        c_f64_p = ctypes.POINTER(ctypes.c_double)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)

        lib.allint4_finalize_dd106_omp.argtypes = [
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int32,
            ctypes.POINTER(c_i64_p), c_i32_p, ctypes.c_int32,
            c_i32_p, c_i32_p, c_f64_p, c_f64_p, c_f64_p, c_u8_p,
        ]
        lib.allint4_finalize_dd106_omp.restype = None

        lib.allint4_ziv_certify_omp.argtypes = [
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            c_i32_p, c_i32_p, c_u8_p, c_u8_p,
            c_f64_p, c_f64_p, c_f64_p, c_u8_p,
            c_f64_p, c_f64_p, c_f64_p, ctypes.c_int32,
        ]
        lib.allint4_ziv_certify_omp.restype = ctypes.c_int64

        lib.allint4_exact_superacc_dot.argtypes = [c_f64_p, c_f64_p, ctypes.c_int64]
        lib.allint4_exact_superacc_dot.restype = ctypes.c_double

        if hasattr(lib, "allint4_exact_superacc_dot_checked"):
            lib.allint4_exact_superacc_dot_checked.argtypes = [
                c_f64_p, ctypes.c_int64, c_f64_p, ctypes.c_int64, c_i32_p,
            ]
            lib.allint4_exact_superacc_dot_checked.restype = ctypes.c_double

        lib.allint4_finalize_int32_diags_omp.argtypes = [
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int32,
            ctypes.POINTER(c_i32_p), ctypes.c_int32,
            c_i32_p, c_i32_p, c_f64_p,
        ]
        lib.allint4_finalize_int32_diags_omp.restype = None

        lib.allint4_omp_max_threads.argtypes = []
        lib.allint4_omp_max_threads.restype = ctypes.c_int32

        _CPP_EXT_CACHE = lib
    except Exception:
        _CPP_EXT_CACHE = None
    return _CPP_EXT_CACHE


# ---------------------------------------------------------------------------
# Hardware Capability Probe & Anti-Silent-Downcast Guard
# ---------------------------------------------------------------------------

@dataclass
class HardwareProfile:
    """Runtime arithmetic and integer-GEMM capability profile of a target device."""

    device_str: str
    device_type: str
    device_name: str
    has_torch: bool
    has_numpy: bool
    native_fp64_is_real: bool
    silent_fp32_downcast: bool
    int_mm_backend: str
    supports_torch_int_mm: bool
    supports_dev_i64_bitops: bool
    fp64_probe_eps2_m40: float
    fp64_probe_eps2_m52: float
    fp64_gemm_probe_rel_err: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def probe_hardware(device: Optional[Any] = None) -> HardwareProfile:
    """
    Probe target device for real IEEE-754 binary64 support (scalar + GEMM),
    native ``torch._int_mm`` (``int8 x int8 -> int32``), and on-device ``int64``
    bitwise shift operations for zero-FP64 accelerator-side encoding.
    """
    has_torch = torch is not None
    has_numpy = np is not None

    if not has_torch or (isinstance(device, str) and device in ("numpy", "python")):
        backend = "numpy_int64" if (has_numpy and device != "python") else "python_int"
        return HardwareProfile(
            device_str=str(device or "cpu"),
            device_type="cpu",
            device_name="CPU (NumPy)" if backend == "numpy_int64" else "CPU (Python)",
            has_torch=has_torch,
            has_numpy=has_numpy,
            native_fp64_is_real=True,
            silent_fp32_downcast=False,
            int_mm_backend=backend,
            supports_torch_int_mm=False,
            supports_dev_i64_bitops=False,
            fp64_probe_eps2_m40=2.0 ** -40,
            fp64_probe_eps2_m52=2.0 ** -52,
            fp64_gemm_probe_rel_err=0.0,
        )

    if device is None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, torch.device):
        dev = device
    else:
        dev = torch.device(str(device))

    if dev.type == "cuda":
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        dev_name = torch.cuda.get_device_name(idx)
    else:
        dev_name = "CPU (PyTorch)"

    # 1. Anti-silent-downcast scalar + GEMM IEEE-754 binary64 probes
    one = torch.tensor([1.0], device=dev, dtype=torch.float64)
    e40 = torch.tensor([2.0 ** -40], device=dev, dtype=torch.float64)
    e52 = torch.tensor([2.0 ** -52], device=dev, dtype=torch.float64)
    d40 = float(((one + e40) - one).cpu().item())
    d52 = float(((one + e52) - one).cpu().item())

    # Small GEMM fidelity check: (1 + 2^-35) * (1 + 2^-35) vs 1
    ga = torch.full((16, 16), 1.0 + 2.0 ** -35, device=dev, dtype=torch.float64)
    gb = torch.full((16, 16), 1.0, device=dev, dtype=torch.float64)
    gc = float(torch.matmul(ga, gb)[0, 0].cpu().item())
    expected_gc = 16.0 * (1.0 + 2.0 ** -35)
    gemm_rel_err = abs(gc - expected_gc) / abs(expected_gc)

    native_fp64_is_real = (d40 == 2.0 ** -40) and (d52 == 2.0 ** -52) and (gemm_rel_err < 1e-14)
    silent_downcast = not native_fp64_is_real

    # 2. Exact integer GEMM backend probe
    supports_int_mm = False
    backend = "numpy_int64" if has_numpy else "python_int"

    if dev.type == "cuda":
        try:
            a = torch.full((32, 32), 7, device=dev, dtype=torch.int8)
            b = torch.full((32, 32), -8, device=dev, dtype=torch.int8)
            c = torch._int_mm(a, b)
            if c.dtype == torch.int32 and int(c[0, 0].cpu().item()) == 32 * 7 * (-8):
                supports_int_mm = True
                backend = "torch_int_mm_row"
        except Exception:
            pass

        if not supports_int_mm:
            try:
                a = torch.full((32, 32), 7, device=dev, dtype=torch.int8)
                b = torch.full((32, 32), -8, device=dev, dtype=torch.int8).t()
                c = torch._int_mm(a, b)
                if c.dtype == torch.int32 and int(c[0, 0].cpu().item()) == 32 * 7 * (-8):
                    supports_int_mm = True
                    backend = "torch_int_mm_colb"
            except Exception:
                pass

        if not supports_int_mm:
            backend = "fp32_exact_carrier" if silent_downcast else "fp64_exact_carrier"
    else:
        backend = "torch_cpu_int64"

    # 3. On-device int64 bitwise shift/mask probe (for zero-FP64 device-side encoding)
    supports_i64_bitops = False
    if dev.type == "cuda":
        try:
            t_val = torch.tensor([[0x3FF0000000000001, -0x3FF0000000000000]], device=dev, dtype=torch.int64)
            t_sh = torch.tensor([[52, 4]], device=dev, dtype=torch.int64)
            r1 = torch.bitwise_right_shift(t_val & 0x7FFFFFFFFFFFFFFF, t_sh)
            r2 = torch.bitwise_left_shift(torch.tensor([[3, 5]], device=dev, dtype=torch.int64), torch.tensor([[2, 3]], device=dev, dtype=torch.int64))
            if int(r1[0, 0].cpu().item()) == 0x3FF and int(r2[0, 1].cpu().item()) == 40:
                supports_i64_bitops = True
        except Exception:
            supports_i64_bitops = False

    return HardwareProfile(
        device_str=str(dev),
        device_type=dev.type,
        device_name=dev_name,
        has_torch=True,
        has_numpy=has_numpy,
        native_fp64_is_real=native_fp64_is_real,
        silent_fp32_downcast=silent_downcast,
        int_mm_backend=backend,
        supports_torch_int_mm=supports_int_mm,
        supports_dev_i64_bitops=supports_i64_bitops,
        fp64_probe_eps2_m40=d40,
        fp64_probe_eps2_m52=d52,
        fp64_gemm_probe_rel_err=gemm_rel_err,
    )


# ---------------------------------------------------------------------------
# Error-Free Transformations & 106-bit Double-Double Arithmetic (DD106)
# ---------------------------------------------------------------------------

def _two_sum_scalar(a: float, b: float) -> Tuple[float, float]:
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def _two_prod_scalar(a: float, b: float) -> Tuple[float, float]:
    p = a * b
    c = 134217729.0  # 2^27 + 1 (Veltkamp split for binary64)
    ca = c * a
    a_hi = ca - (ca - a)
    a_lo = a - a_hi
    cb = c * b
    b_hi = cb - (cb - b)
    b_lo = b - b_hi
    e = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    return p, e


def two_sum_np(a: "np.ndarray", b: "np.ndarray") -> Tuple["np.ndarray", "np.ndarray"]:
    """Vectorized Knuth TwoSum in IEEE-754 float64."""
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def two_prod_np(a: "np.ndarray", b: "np.ndarray") -> Tuple["np.ndarray", "np.ndarray"]:
    """Vectorized Veltkamp-Dekker TwoProd in IEEE-754 float64."""
    p = a * b
    c = 134217729.0
    ca = c * a
    a_hi = ca - (ca - a)
    a_lo = a - a_hi
    cb = c * b
    b_hi = cb - (cb - b)
    b_lo = b - b_hi
    e = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    return p, e


@dataclass
class DoubleDouble:
    """
    106-bit double-double (DD106) array pair ``(hi, lo)`` in IEEE-754 binary64.

    Maintains canonical non-overlapping invariant ``hi = fl(hi + lo)`` with
    ``|lo| <= 0.5 ulp(hi)``. Note: DD106 provides 106-bit significand precision
    with binary64 exponent range (distinct from IEEE binary128's 113-bit significand).
    """

    hi: Any
    lo: Any

    @classmethod
    def from_array(cls, x: Any) -> "DoubleDouble":
        arr = _to_np_f64(x)
        return cls(hi=arr.copy(), lo=np.zeros_like(arr, dtype=np.float64))

    @classmethod
    def from_int64(cls, x_i64: Any) -> "DoubleDouble":
        """
        Losslessly convert any signed 64-bit integer array into exact DD106.

        Splits each signed int64 into a 38-bit high part and 26-bit low part, both
        individually exact in IEEE-754 binary64 (<= 53 bits), and applies Knuth
        TwoSum so the exact real sum ``hi + lo`` equals ``x_i64`` without rounding.
        """
        arr = np.asarray(x_i64, dtype=np.int64)
        hi_int = (arr >> np.int64(26)) << np.int64(26)
        lo_int = arr - hi_int
        s, e = two_sum_np(hi_int.astype(np.float64), lo_int.astype(np.float64))
        return cls(hi=s, lo=e)

    def to_float64(self) -> "np.ndarray":
        return self.hi + self.lo

    def scale_pow2(self, exp_int: Any) -> "DoubleDouble":
        """Exact exponent scaling by ``2**exp_int`` (within normal binary64 exponent range)."""
        e = np.asarray(exp_int, dtype=np.int32)
        return DoubleDouble(hi=np.ldexp(self.hi, e), lo=np.ldexp(self.lo, e))

    def __add__(self, other: "DoubleDouble") -> "DoubleDouble":
        s_hi, s_lo = two_sum_np(self.hi, other.hi)
        t_hi, t_lo = two_sum_np(self.lo, other.lo)
        s_lo = s_lo + t_hi
        r_hi, r_lo = two_sum_np(s_hi, s_lo)
        r_lo = r_lo + t_lo
        f_hi, f_lo = two_sum_np(r_hi, r_lo)
        return DoubleDouble(hi=f_hi, lo=f_lo)

    def __sub__(self, other: "DoubleDouble") -> "DoubleDouble":
        return self + DoubleDouble(hi=-other.hi, lo=-other.lo)

    def __mul__(self, other: "DoubleDouble") -> "DoubleDouble":
        p_hi, p_lo = two_prod_np(self.hi, other.hi)
        p_lo = p_lo + (self.hi * other.lo + self.lo * other.hi)
        r_hi, r_lo = two_sum_np(p_hi, p_lo)
        return DoubleDouble(hi=r_hi, lo=r_lo)


def _to_np_f64(x: Any) -> "np.ndarray":
    if np is None:
        raise RuntimeError("NumPy is required for vectorized operations.")
    if torch is not None and isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(np.float64, copy=False)
    return np.asarray(x, dtype=np.float64)


def ieee754_bit_mismatches(a: Any, b: Any) -> int:
    """Count exact IEEE-754 binary64 bit-pattern mismatches between arrays ``a`` and ``b``."""
    a64 = np.ascontiguousarray(_to_np_f64(a), dtype=np.float64)
    b64 = np.ascontiguousarray(_to_np_f64(b), dtype=np.float64)
    if a64.shape != b64.shape:
        raise ValueError(f"Shape mismatch: {a64.shape} vs {b64.shape}")
    a_clean = np.where(a64 == 0.0, 0.0, a64)
    b_clean = np.where(b64 == 0.0, 0.0, b64)
    return int(np.count_nonzero(a_clean.view(np.uint64) != b_clean.view(np.uint64)))


def max_ulp_distance(a: Any, b: Any) -> int:
    """Maximum exact unsigned ULP distance between two IEEE-754 float64 arrays."""
    a64 = np.ascontiguousarray(_to_np_f64(a), dtype=np.float64)
    b64 = np.ascontiguousarray(_to_np_f64(b), dtype=np.float64)
    if a64.shape != b64.shape:
        raise ValueError(f"Shape mismatch: {a64.shape} vs {b64.shape}")
    if a64.size == 0:
        return 0

    def _to_ordered_uint64(arr: "np.ndarray") -> "np.ndarray":
        u = np.where(arr == 0.0, 0.0, arr).view(np.uint64)
        sign_bit = np.uint64(1 << 63)
        mag_mask = np.uint64(0x7FFFFFFFFFFFFFFF)
        neg = (u & sign_bit) != 0
        return np.where(neg, sign_bit - (u & mag_mask), u | sign_bit)

    oa = _to_ordered_uint64(a64)
    ob = _to_ordered_uint64(b64)
    return int(np.max(np.maximum(oa, ob) - np.minimum(oa, ob)))


# ---------------------------------------------------------------------------
# Overflow-Free Bounds & Pure-int64 IEEE-754 Bitwise Balanced Encoders
# ---------------------------------------------------------------------------

def count_slice_products(n_slices: int, rule: str = "lt") -> int:
    """Number of integer slice-GEMM calls for a given slice depth and truncation rule."""
    if rule == "lt":
        return n_slices * (n_slices + 1) // 2
    if rule == "le":
        return n_slices * (n_slices + 1) // 2 + max(0, n_slices - 1)
    if rule == "full":
        return n_slices * n_slices
    raise ValueError(f"Unknown truncation rule: {rule}")


def slice_pairs_for_diagonal(diag_k: int, n_slices: int, rule: str = "lt") -> List[Tuple[int, int]]:
    """Return all valid ``(i, j)`` slice pairs with ``i + j == diag_k``."""
    if rule == "lt" and diag_k >= n_slices:
        return []
    if rule == "le" and diag_k > n_slices:
        return []
    if rule not in ("lt", "le", "full"):
        raise ValueError(f"Unknown truncation rule: {rule}")
    i_lo = max(0, diag_k - (n_slices - 1))
    i_hi = min(n_slices - 1, diag_k)
    return [(i, diag_k - i) for i in range(i_lo, i_hi + 1)]


def max_safe_k_int32(bits: int) -> int:
    """Maximum inner dimension ``K`` before a signed ``int32`` dot product could overflow."""
    max_digit = 1 << (bits - 1)
    return (2 ** 31 - 1) // (max_digit * max_digit)


def max_diags_per_int64_limb(K: int, n_slices: int, bits: int) -> int:
    """
    Maximum number of consecutive anti-diagonals that fold losslessly into a single
    signed ``int64`` super-limb via ``L = L * 2^bits + D_k`` (Theorem 1 Part 2).

    Computes ``w = ceil(log2(M_diag + 1))`` via exact integer ``bit_length()``
    (avoiding binary64 rounding error near ``2^61``) and enforces the sufficient
    conservative domain condition ``w <= 61``, raising ``OverflowError`` otherwise.
    """
    max_digit = 1 << (bits - 1)
    max_diag = max(1, int(n_slices) * max(1, int(K)) * max_digit * max_digit)
    w = int(max_diag).bit_length()  # Exact mathematical identity: ceil(log2(M + 1)) == M.bit_length() for M >= 1
    if w > 61:
        raise OverflowError(
            f"Single anti-diagonal bound M_diag={max_diag} (w={w} > 61) violates int64 folding safety; chunk K."
        )
    return 1 + (61 - w) // bits


def _headroom_params(bits: int) -> Tuple[int, int]:
    """
    Exact integer mantissa thresholds for Eq. (1) without floating-point log2:
      - b=4 (h_4=2, safe=6 = 1.5*2^2): threshold 3<<51, base_sub=2
      - b=6 (h_6=4, safe=28 = 1.75*2^4): threshold 7<<50, base_sub=4
      - b=7 (h_7=4, safe=60 = 1.875*2^5): threshold 15<<49, base_sub=5
    """
    if bits == 4:
        return (3 << 51), 2
    if bits == 6:
        return (7 << 50), 4
    if bits == 7:
        return (15 << 49), 5
    raise ValueError(f"bits must be one of (4, 6, 7); got {bits}")


def encode_ieee754_i64_np(
    X: Any,
    n_slices: int,
    bits: int = 4,
) -> Tuple[List["np.ndarray"], "np.ndarray", "np.ndarray", "np.ndarray"]:
    """
    Exact pure-``int64`` IEEE-754 bitwise balanced radix-``2^bits`` encoder (CPU NumPy).

    Requires zero floating-point division or ``log2``. Handles all-zero rows,
    subnormals, and extreme exponent spreads (e.g., ``(2^1023, 2^-1022)``) cleanly.

    Returns ``(slices_int8, row_scale_f64, row_exp_i32, row_exact_mask_bool)``, where
    ``row_exact_mask_bool[i]`` is True iff every entry in row ``i`` suffered ZERO
    quantization error at depth ``n_slices``.
    """
    X64 = np.ascontiguousarray(_to_np_f64(X), dtype=np.float64)
    if X64.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {X64.shape}")
    M, K = X64.shape
    raw = X64.view(np.uint64)
    sign = (raw >> np.uint64(63)) != 0
    abs_bits = raw & np.uint64(0x7FFFFFFFFFFFFFFF)
    is_zero = abs_bits == 0
    raw_exp = ((abs_bits >> np.uint64(52)) & np.uint64(0x7FF)).astype(np.int64)
    frac = (abs_bits & np.uint64(0xFFFFFFFFFFFFF)).astype(np.int64)
    is_sub = (raw_exp == 0) & (~is_zero)
    exp = np.where(is_zero, np.int64(-10000), np.where(is_sub, np.int64(-1022), raw_exp - 1023))
    mant = np.where(is_zero, np.int64(0), np.where(is_sub, frac, frac | (np.int64(1) << 52)))

    # Integer row-maximum exponent (zero log2, exact on zero rows and subnormals)
    max_abs = np.max(abs_bits, axis=1, keepdims=True)
    row_zero = max_abs == 0
    max_raw_exp = ((max_abs >> np.uint64(52)) & np.uint64(0x7FF)).astype(np.int64)
    max_frac = (max_abs & np.uint64(0xFFFFFFFFFFFFF)).astype(np.int64)
    max_is_sub = (max_raw_exp == 0) & (~row_zero)
    max_exp = np.where(row_zero, np.int64(0), np.where(max_is_sub, np.int64(-1022), max_raw_exp - 1023))
    max_mant = np.where(max_is_sub, max_frac, max_frac | (np.int64(1) << 52))

    thr, base_sub = _headroom_params(bits)
    row_exp = np.where(
        row_zero,
        np.int64(0),
        np.where(max_mant <= np.int64(thr), max_exp - base_sub, max_exp - (base_sub - 1)),
    )

    shift0 = row_exp - exp + 52
    radix = 1 << bits
    half_r = radix >> 1
    mask_r = radix - 1

    u_digits: List["np.ndarray"] = []
    for s in range(n_slices):
        rsh = shift0 - bits * s
        in_pos = (rsh >= 0) & (rsh < 63)
        in_neg = (rsh < 0) & (rsh > -bits)
        d_pos = (mant >> np.where(in_pos, rsh, 0)) & mask_r
        d_neg = (mant << np.where(in_neg, -rsh, 0)) & mask_r
        u_digits.append(np.where(in_pos, d_pos, np.where(in_neg, d_neg, 0)))

    # Exact round-to-nearest-even at truncation boundary below slice n_slices - 1
    rsh_last = shift0 - bits * (n_slices - 1)
    # Check whether any nonzero bits of mant are discarded below slice n_slices - 1
    in_trunc_range = (rsh_last >= 1) & (rsh_last < 63)
    trunc_mask = (np.int64(1) << np.where(in_trunc_range, np.minimum(rsh_last, 62), 0)) - 1
    elem_has_trunc = (~is_zero) & (
        (rsh_last >= 63) | (in_trunc_range & ((mant & trunc_mask) != 0))
    )
    row_exact = ~np.any(elem_has_trunc, axis=1)

    has_round = (rsh_last >= 1) & (rsh_last <= 53)
    rbit = np.where(has_round, (mant >> np.where(has_round, rsh_last - 1, 0)) & 1, 0)
    low_mask = (np.int64(1) << np.where(has_round, rsh_last - 1, 0)) - 1
    sticky = np.where(has_round & (rsh_last >= 2), ((mant & low_mask) != 0).astype(np.int64), 0)
    round_up = (rbit == 1) & ((sticky == 1) | ((u_digits[-1] & 1) == 1))
    u_digits[-1] = u_digits[-1] + round_up.astype(np.int64)

    slices: List["np.ndarray"] = [np.empty((M, K), dtype=np.int8) for _ in range(n_slices)]
    carry = np.zeros((M, K), dtype=np.int64)
    for s in range(n_slices - 1, -1, -1):
        val = np.where(sign, -u_digits[s], u_digits[s]) + carry
        d = ((val + half_r) & mask_r) - half_r
        slices[s] = d.astype(np.int8)
        carry = (val - d) >> bits

    row_exp_i32 = row_exp.astype(np.int32)
    row_scale = np.ldexp(np.ones((M, 1), dtype=np.float64), row_exp_i32)
    return slices, row_scale, row_exp_i32, row_exact


def encode_ieee754_i64_torch(
    X_bits_dev: "torch.Tensor",
    n_slices: int,
    bits: int = 4,
) -> Tuple[List["torch.Tensor"], "np.ndarray", "np.ndarray", "np.ndarray"]:
    """
    On-device zero-FP64 pure-``torch.int64`` IEEE-754 bitwise balanced encoder.

    Takes raw IEEE-754 binary64 bits stored as ``torch.int64`` on CUDA/XPU (so the
    device NEVER touches ``torch.float64``!) and produces device-resident ``int8``
    slices bit-identical to ``encode_ieee754_i64_np``.
    """
    assert torch is not None
    dev = X_bits_dev.device
    M, K = X_bits_dev.shape
    mask63 = 0x7FFFFFFFFFFFFFFF
    mask52 = 0xFFFFFFFFFFFFF
    bit52 = 1 << 52

    sign = X_bits_dev < 0
    abs_bits = torch.bitwise_and(X_bits_dev, mask63)
    is_zero = abs_bits == 0
    raw_exp = torch.bitwise_and(torch.bitwise_right_shift(abs_bits, 52), 0x7FF)
    frac = torch.bitwise_and(abs_bits, mask52)
    is_sub = (raw_exp == 0) & (~is_zero)
    exp = torch.where(is_zero, torch.full_like(raw_exp, -10000), torch.where(is_sub, torch.full_like(raw_exp, -1022), raw_exp - 1023))
    mant = torch.where(is_zero, torch.zeros_like(frac), torch.where(is_sub, frac, torch.bitwise_or(frac, bit52)))

    # Non-negative abs_bits orders IEEE-754 magnitudes identically in signed int64!
    max_abs = abs_bits.amax(dim=1, keepdim=True)
    row_zero = max_abs == 0
    max_raw_exp = torch.bitwise_and(torch.bitwise_right_shift(max_abs, 52), 0x7FF)
    max_frac = torch.bitwise_and(max_abs, mask52)
    max_is_sub = (max_raw_exp == 0) & (~row_zero)
    max_exp = torch.where(row_zero, torch.zeros_like(max_raw_exp), torch.where(max_is_sub, torch.full_like(max_raw_exp, -1022), max_raw_exp - 1023))
    max_mant = torch.where(max_is_sub, max_frac, torch.bitwise_or(max_frac, bit52))

    thr, base_sub = _headroom_params(bits)
    row_exp = torch.where(
        row_zero,
        torch.zeros_like(max_exp),
        torch.where(max_mant <= thr, max_exp - base_sub, max_exp - (base_sub - 1)),
    )

    shift0 = row_exp - exp + 52
    radix = 1 << bits
    half_r = radix >> 1
    mask_r = radix - 1
    zero_t = torch.zeros_like(shift0)

    u_digits: List["torch.Tensor"] = []
    for s in range(n_slices):
        rsh = shift0 - bits * s
        in_pos = (rsh >= 0) & (rsh < 63)
        in_neg = (rsh < 0) & (rsh > -bits)
        d_pos = torch.bitwise_and(torch.bitwise_right_shift(mant, torch.where(in_pos, rsh, zero_t)), mask_r)
        d_neg = torch.bitwise_and(torch.bitwise_left_shift(mant, torch.where(in_neg, -rsh, zero_t)), mask_r)
        u_digits.append(torch.where(in_pos, d_pos, torch.where(in_neg, d_neg, zero_t)))

    rsh_last = shift0 - bits * (n_slices - 1)
    in_trunc_range = (rsh_last >= 1) & (rsh_last < 63)
    trunc_sh = torch.where(in_trunc_range, torch.clamp(rsh_last, max=62), zero_t)
    trunc_mask = torch.bitwise_left_shift(torch.ones_like(trunc_sh), trunc_sh) - 1
    elem_has_trunc = (~is_zero) & (
        (rsh_last >= 63) | (in_trunc_range & (torch.bitwise_and(mant, trunc_mask) != 0))
    )
    row_exact = (~elem_has_trunc.any(dim=1)).cpu().numpy()

    has_round = (rsh_last >= 1) & (rsh_last <= 53)
    rsh_m1 = torch.where(has_round, rsh_last - 1, zero_t)
    rbit = torch.where(has_round, torch.bitwise_and(torch.bitwise_right_shift(mant, rsh_m1), 1), zero_t)
    low_mask = torch.bitwise_left_shift(torch.ones_like(rsh_m1), rsh_m1) - 1
    sticky = torch.where(has_round & (rsh_last >= 2), (torch.bitwise_and(mant, low_mask) != 0).to(torch.int64), zero_t)
    round_up = (rbit == 1) & ((sticky == 1) | (torch.bitwise_and(u_digits[-1], 1) == 1))
    u_digits[-1] = u_digits[-1] + round_up.to(torch.int64)

    slices: List["torch.Tensor"] = [None] * n_slices  # type: ignore
    carry = torch.zeros((M, K), device=dev, dtype=torch.int64)
    for s in range(n_slices - 1, -1, -1):
        val = torch.where(sign, -u_digits[s], u_digits[s]) + carry
        d = torch.bitwise_and(val + half_r, mask_r) - half_r
        slices[s] = d.to(torch.int8)
        carry = torch.bitwise_right_shift(val - d, bits)

    row_exp_i32 = row_exp.cpu().numpy().astype(np.int32)
    row_scale = np.ldexp(np.ones((M, 1), dtype=np.float64), row_exp_i32)
    return slices, row_scale, row_exp_i32, row_exact


def encode_positional_slices_np(
    X: Union[Any, DoubleDouble],
    n_slices: int,
    bits: int = 4,
    scale_mode: str = "pow2",
) -> Tuple[List["np.ndarray"], "np.ndarray", Optional["np.ndarray"]]:
    """
    Balanced base-``2^bits`` positional encoder supporting both FP64 and 106-bit DD106 inputs.

    For standard FP64 inputs with ``scale_mode="pow2"``, delegates directly to the exact
    pure-``int64`` IEEE-754 bitwise encoder (zero floating-point division/underflow).
    For ``DoubleDouble`` inputs or ``scale_mode="tight"``, uses exact multi-stage
    ``DoubleDouble`` carry propagation.
    """
    if bits not in (4, 6, 7):
        raise ValueError(f"bits must be one of (4, 6, 7); got {bits}")

    if not isinstance(X, DoubleDouble) and scale_mode == "pow2":
        slices, row_scale, row_exp, _ = encode_ieee754_i64_np(X, n_slices=n_slices, bits=bits)
        return slices, row_scale, row_exp

    if isinstance(X, DoubleDouble):
        X_hi = np.asarray(X.hi, dtype=np.float64)
        X_lo = np.asarray(X.lo, dtype=np.float64)
    else:
        X_hi = _to_np_f64(X)
        X_lo = np.zeros_like(X_hi, dtype=np.float64)

    if X_hi.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {X_hi.shape}")

    M, K = X_hi.shape
    radix = 1 << bits
    half_r = radix >> 1
    mask_r = radix - 1
    h_b = 2 if bits == 4 else (4 if bits == 6 else 4)
    safe_headroom = float(half_r - h_b)

    amax = np.max(np.abs(X_hi), axis=1, keepdims=True)
    zero_mask = amax == 0.0
    amax_safe = np.maximum(amax, 1e-300)

    if scale_mode == "pow2":
        row_exp = np.ceil(np.log2(amax_safe / safe_headroom)).astype(np.int32)
        row_exp = np.where(zero_mask, np.int32(0), row_exp)
        row_scale = np.ldexp(np.ones((M, 1), dtype=np.float64), row_exp)
        Y_hi = np.ldexp(X_hi, -row_exp)
        Y_lo = np.ldexp(X_lo, -row_exp)
    elif scale_mode == "tight":
        row_exp = None
        row_scale = np.where(zero_mask, 1.0, amax_safe / float(half_r - 1))
        q1 = X_hi / row_scale
        p_hi, p_lo = two_prod_np(q1, row_scale)
        rem = (X_hi - p_hi) + (X_lo - p_lo)
        q2 = rem / row_scale
        Y_hi, Y_lo = two_sum_np(q1, q2)
    else:
        raise ValueError(f"Unknown scale_mode: {scale_mode}")

    stage_s = max(1, 40 // bits)
    stage_bounds: List[Tuple[int, int]] = []
    s0 = 0
    while s0 < n_slices:
        s1 = min(n_slices, s0 + stage_s)
        stage_bounds.append((s0, s1))
        s0 = s1

    stage_ints: List["np.ndarray"] = []
    rem_hi = Y_hi
    rem_lo = Y_lo
    for s_start, s_end in stage_bounds:
        shift_exp = bits * (s_end - 1)
        scaled_hi = np.ldexp(rem_hi, shift_exp)
        scaled_lo = np.ldexp(rem_lo, shift_exp)
        m_int = np.rint(scaled_hi + scaled_lo).astype(np.int64)
        stage_ints.append(m_int)
        contrib = np.ldexp(m_int.astype(np.float64), -shift_exp)
        t_hi, t_lo = two_sum_np(rem_hi, -contrib)
        rem_hi, rem_lo = two_sum_np(t_hi, t_lo + rem_lo)

    slices: List["np.ndarray"] = [np.empty((M, K), dtype=np.int8) for _ in range(n_slices)]
    carry = np.zeros((M, K), dtype=np.int64)
    for (s_start, s_end), m_int in zip(reversed(stage_bounds), reversed(stage_ints)):
        rem_q = m_int + carry
        for s in range(s_end - 1, s_start - 1, -1):
            d = ((rem_q + half_r) & mask_r) - half_r
            slices[s] = d.astype(np.int8)
            rem_q = (rem_q - d) >> bits
        carry = rem_q

    return slices, row_scale, row_exp


def decode_positional_slices_np(
    slices: Sequence["np.ndarray"],
    row_scale: "np.ndarray",
    bits: int = 4,
    row_exp: Optional["np.ndarray"] = None,
    precision: str = "fp64",
) -> Union["np.ndarray", DoubleDouble]:
    """Reconstruct FP64 or 106-bit DD106 matrix from positional slices."""
    n_slices = len(slices)
    M, K = slices[0].shape
    acc = DoubleDouble(
        hi=np.zeros((M, K), dtype=np.float64),
        lo=np.zeros((M, K), dtype=np.float64),
    )
    for s in range(n_slices - 1, -1, -1):
        term_hi = np.ldexp(slices[s].astype(np.float64), -bits * s)
        acc = acc + DoubleDouble(hi=term_hi, lo=np.zeros_like(term_hi))

    if row_exp is not None:
        out = acc.scale_pow2(row_exp)
    else:
        sc = DoubleDouble(hi=np.broadcast_to(row_scale, (M, K)), lo=np.zeros((M, K), dtype=np.float64))
        out = acc * sc
    return out if precision in ("dd106", "fp128") else out.to_float64()


_DD_SAFE_MIN = math.ldexp(1.0, -969)  # 2^-969: prevents DD low-component subnormal underflow
_DD_SAFE_MAX = math.ldexp(1.0, 960)   # 2^960: prevents DD intermediate overflow


def _up_add_np(a: "np.ndarray", b: "np.ndarray") -> "np.ndarray":
    s = a + b
    return np.where(np.isfinite(s), np.nextafter(s, np.inf), np.inf)


def _up_mul_np(a: "np.ndarray", b: "np.ndarray") -> "np.ndarray":
    p = a * b
    return np.where(np.isfinite(p), np.nextafter(p, np.inf), np.inf)


def _is_safe_dd_np(x: "np.ndarray") -> "np.ndarray":
    ax = np.abs(x)
    return np.isfinite(x) & ((x == 0.0) | ((ax >= _DD_SAFE_MIN) & (ax <= _DD_SAFE_MAX)))


def reconstruct_limbs_to_dd_with_bounds(
    limbs: Sequence[Tuple["np.ndarray", int]],
    bits: int,
    scale_a: "np.ndarray",
    scale_b: "np.ndarray",
    exp_a: Optional["np.ndarray"] = None,
    exp_b: Optional["np.ndarray"] = None,
    use_cpp_ext: bool = True,
) -> Tuple[DoubleDouble, "np.ndarray", "np.ndarray", str]:
    """
    Convert folded exact ``int64`` super-limbs into 106-bit DD106 strictly in
    MSB-to-LSB order using Joldes-Muller-Popescu Algorithm 6 (``AccurateDWPlusDW``),
    simultaneously tracking per-entry scaled magnitude sum ``m_abs`` and strict
    normal-range safety flag ``safe_range`` (Theorem 2).

    Returns ``(out_dd, m_abs, safe_range_bool, finalizer_path)``.
    """
    if len(limbs) == 0:
        raise ValueError("limbs must be non-empty.")
    first_shape = np.asarray(limbs[0][0]).shape
    if len(first_shape) != 2:
        raise ValueError(f"Expected 2D limb arrays, got shape {first_shape}")
    M, N = first_shape
    for idx_l, (l_arr, _) in enumerate(limbs):
        if np.asarray(l_arr).shape != (M, N):
            raise ValueError(f"Limb {idx_l} shape {np.asarray(l_arr).shape} != {(M, N)}")
    if bits <= 0:
        raise ValueError(f"bits must be positive; got {bits}")
    if exp_a is not None and np.asarray(exp_a).size != M:
        raise ValueError(f"exp_a size {np.asarray(exp_a).size} != M={M}")
    if exp_b is not None and np.asarray(exp_b).size != N:
        raise ValueError(f"exp_b size {np.asarray(exp_b).size} != N={N}")
    lib = get_cpp_ext() if (use_cpp_ext and exp_a is not None and exp_b is not None) else None
    if lib is not None:
        num_limbs = len(limbs)
        limb_arrs = [np.ascontiguousarray(l, dtype=np.int64) for l, _ in limbs]
        ptr_arr = (ctypes.POINTER(ctypes.c_int64) * num_limbs)(
            *[a.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)) for a in limb_arrs]
        )
        lsb_arr = np.ascontiguousarray([k for _, k in limbs], dtype=np.int32)
        ea_i32 = np.ascontiguousarray(exp_a.reshape(-1), dtype=np.int32)
        eb_i32 = np.ascontiguousarray(exp_b.reshape(-1), dtype=np.int32)
        out_hi = np.empty((M, N), dtype=np.float64)
        out_lo = np.empty((M, N), dtype=np.float64)
        out_m_abs = np.empty((M, N), dtype=np.float64)
        out_safe = np.empty((M, N), dtype=np.uint8)
        lib.allint4_finalize_dd106_omp(
            M, N, num_limbs, ptr_arr,
            lsb_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(bits),
            ea_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            eb_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_hi.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_lo.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_m_abs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_safe.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        return DoubleDouble(hi=out_hi, lo=out_lo), out_m_abs, (out_safe != 0), "host_cpp_omp_dd106"

    acc = DoubleDouble(
        hi=np.zeros((M, N), dtype=np.float64),
        lo=np.zeros((M, N), dtype=np.float64),
    )
    m_abs = np.zeros((M, N), dtype=np.float64)
    safe = np.ones((M, N), dtype=bool)
    exp_mat = (exp_a.reshape(M, 1).astype(np.int32) + exp_b.reshape(1, N).astype(np.int32)) if (exp_a is not None and exp_b is not None) else None

    # Strictly MSB-to-LSB order (k = 0 .. num_limbs - 1)
    for limb, lsb_k in limbs:
        dd_raw = DoubleDouble.from_int64(limb)
        if exp_mat is not None:
            tot_exp = exp_mat - np.int32(bits * lsb_k)
            dd_limb = dd_raw.scale_pow2(tot_exp)
            nz = limb != 0
            safe &= (~nz) | ((tot_exp >= -969) & (tot_exp <= 900) & _is_safe_dd_np(dd_limb.hi) & _is_safe_dd_np(dd_limb.lo))
        else:
            dd_limb = dd_raw.scale_pow2(-bits * lsb_k)
            nz = limb != 0
            safe &= (~nz) | (_is_safe_dd_np(dd_limb.hi) & _is_safe_dd_np(dd_limb.lo))
        m_abs = _up_add_np(m_abs, np.abs(dd_limb.hi) + np.abs(dd_limb.lo))
        acc = acc + dd_limb
        safe &= _is_safe_dd_np(acc.hi) & _is_safe_dd_np(acc.lo)

    if exp_mat is not None:
        return acc, m_abs, safe, "host_numpy_dd106"

    sc_hi, sc_lo = two_prod_np(scale_a.reshape(M, 1), scale_b.reshape(1, N))
    out = acc * DoubleDouble(hi=sc_hi, lo=sc_lo)
    sc_abs = np.abs(sc_hi) + np.abs(sc_lo)
    return out, _up_mul_np(m_abs, sc_abs), (safe & _is_safe_dd_np(out.hi) & _is_safe_dd_np(out.lo)), "host_numpy_dd106"


def reconstruct_limbs_to_dd(
    limbs: Sequence[Tuple["np.ndarray", int]],
    bits: int,
    scale_a: "np.ndarray",
    scale_b: "np.ndarray",
    exp_a: Optional["np.ndarray"] = None,
    exp_b: Optional["np.ndarray"] = None,
) -> DoubleDouble:
    """Convert folded exact ``int64`` super-limbs into 106-bit ``DoubleDouble`` (DD106)."""
    dd, _, _, _ = reconstruct_limbs_to_dd_with_bounds(
        limbs, bits=bits, scale_a=scale_a, scale_b=scale_b, exp_a=exp_a, exp_b=exp_b
    )
    return dd


def reconstruct_limbs_to_dd_torch(
    limbs_dev: Sequence[Tuple["torch.Tensor", int]],
    bits: int,
    exp_a: "np.ndarray",
    exp_b: "np.ndarray",
    return_bounds: bool = False,
) -> Any:
    """
    On-device ``torch.float64`` MSB-to-LSB DD106 finalizer (used ONLY when
    ``native_fp64_is_real=True``). Scales each limb directly by ``e_ab - b*lsb_k``
    and optionally tracks per-entry ``m_abs`` and normal-range ``safe_range``.
    """
    assert torch is not None
    dev = limbs_dev[0][0].device
    M, N = limbs_dev[0][0].shape
    s_hi = torch.zeros((M, N), device=dev, dtype=torch.float64)
    s_lo = torch.zeros((M, N), device=dev, dtype=torch.float64)
    ea_t = torch.from_numpy(exp_a.reshape(M, 1).astype(np.int32)).to(device=dev)
    eb_t = torch.from_numpy(exp_b.reshape(1, N).astype(np.int32)).to(device=dev)
    sc_exp = ea_t + eb_t

    m_abs = torch.zeros((M, N), device=dev, dtype=torch.float64) if return_bounds else None
    safe = torch.ones((M, N), device=dev, dtype=torch.bool) if return_bounds else None

    def _ts(a: "torch.Tensor", b: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor"]:
        s = a + b
        v = s - a
        e = (a - (s - v)) + (b - v)
        return s, e

    def _safe_t(x: "torch.Tensor") -> "torch.Tensor":
        ax = torch.abs(x)
        return torch.isfinite(x) & ((x == 0.0) | ((ax >= _DD_SAFE_MIN) & (ax <= _DD_SAFE_MAX)))

    # Strictly MSB-to-LSB order (k = 0 .. num_limbs - 1)
    for limb, lsb_k in limbs_dev:
        hi_i = torch.bitwise_left_shift(torch.bitwise_right_shift(limb, 26), 26)
        lo_i = limb - hi_i
        l_hi, l_lo = _ts(hi_i.to(torch.float64), lo_i.to(torch.float64))
        tot_exp = sc_exp - int(bits * lsb_k)
        l_hi = torch.ldexp(l_hi, tot_exp)
        l_lo = torch.ldexp(l_lo, tot_exp)
        if return_bounds:
            assert m_abs is not None and safe is not None
            nz = limb != 0
            safe = safe & ((~nz) | ((tot_exp >= -969) & (tot_exp <= 900) & _safe_t(l_hi) & _safe_t(l_lo)))
            m_abs = m_abs + (torch.abs(l_hi) + torch.abs(l_lo))
        a_hi, a_lo = _ts(s_hi, l_hi)
        t_hi, t_lo = _ts(s_lo, l_lo)
        r_hi, r_lo = _ts(a_hi, a_lo + t_hi)
        s_hi, s_lo = _ts(r_hi, r_lo + t_lo)
        if return_bounds:
            assert safe is not None
            safe = safe & _safe_t(s_hi) & _safe_t(s_lo)

    if return_bounds:
        assert m_abs is not None and safe is not None
        # Add 1+4*m*u64 outward factor for device m_abs accumulation
        m_abs = m_abs * (1.0 + 4.0 * float(len(limbs_dev) + 1) * (2.0 ** -53))
        return s_hi, s_lo, m_abs, safe
    return s_hi, s_lo


def fold_diagonals_int64_to_dd(
    diags_i64: Sequence["np.ndarray"],
    bits: int,
    K: int,
    n_slices: int,
    scale_a: "np.ndarray",
    scale_b: "np.ndarray",
    exp_a: Optional["np.ndarray"] = None,
    exp_b: Optional["np.ndarray"] = None,
) -> DoubleDouble:
    """Fold anti-diagonals into ``int64`` super-limbs on host and convert to DD106."""
    max_k = len(diags_i64) - 1
    group_len = max_diags_per_int64_limb(K=K, n_slices=n_slices, bits=bits)
    limbs: List[Tuple["np.ndarray", int]] = []
    k0 = 0
    while k0 <= max_k:
        k1 = min(max_k, k0 + group_len - 1)
        limb = np.asarray(diags_i64[k0], dtype=np.int64).copy()
        for k in range(k0 + 1, k1 + 1):
            limb = (limb << np.int64(bits)) + np.asarray(diags_i64[k], dtype=np.int64)
        limbs.append((limb, k1))
        k0 = k1 + 1
    return reconstruct_limbs_to_dd(limbs, bits=bits, scale_a=scale_a, scale_b=scale_b, exp_a=exp_a, exp_b=exp_b)


def rigorous_error_radius_matrix(
    K: int,
    n_slices: int,
    bits: int,
    rule: str,
    exp_a: "np.ndarray",
    exp_b: "np.ndarray",
    row_exact_a: "np.ndarray",
    row_exact_b: "np.ndarray",
    m_abs: "np.ndarray",
    num_limbs: int,
    safe_range: Optional["np.ndarray"] = None,
) -> "np.ndarray":
    """
    Compute per-entry outward-safe rigorous upper bound
    ``Delta[i, j] >= |C_hat[i, j] - (A B^T)[i, j]|`` covering input quantization,
    triangular convolution tail, and cancellation-proof MSB-to-LSB DD106 limb
    reconstruction via ``8 * max(1, m_limbs - 1) * u_64^2 * M_abs`` (Theorem 2).

    Every elementary bound operation uses explicit outward rounding via
    ``nextafter(..., +inf)`` (eliminating ad-hoc constant multipliers), and any
    entry outside the DD106 normal-range guard (``~safe_range`` or extreme exponent)
    receives ``+inf`` so Theorem 3 routes it to exact fallback on original inputs.
    """
    M = exp_a.shape[0]
    N = exp_b.shape[0]
    H = float(1 << (bits - 1))
    e_mat = exp_a.reshape(M, 1).astype(np.int32) + exp_b.reshape(1, N).astype(np.int32)
    exp_ok = (e_mat >= -960) & (e_mat <= 960)
    scale_mat = np.ldexp(np.ones((M, N), dtype=np.float64), np.clip(e_mat, -960, 960))

    # 1. Outward-safe triangular tail bound (0 for rule="full") with explicit raw
    # exponent underflow check BEFORE any ldexp/nextafter (prevents nextafter(0.0, +inf)
    # from lifting an underflowed 2^(-bits*n_slices) to a fake tiny bound!).
    tail_active = rule != "full"
    if rule == "full":
        tail_neg_exp = 0
    elif rule == "lt":
        tail_neg_exp = int(bits) * int(n_slices)
    elif rule == "le":
        tail_neg_exp = int(bits) * int(n_slices + 1)
    else:
        raise ValueError(f"Unknown rule: {rule}")

    def _up_f64(val: float) -> float:
        return math.nextafter(val, math.inf) if math.isfinite(val) else math.inf

    tail_raw_underflow = tail_active and (tail_neg_exp >= 1075)
    tail_factor = 0.0
    if tail_active and not tail_raw_underflow:
        tail_pow = math.ldexp(1.0, -tail_neg_exp)
        if tail_pow == 0.0:
            tail_raw_underflow = True
        else:
            count_f = float(max(1, n_slices - 1 if rule == "lt" else n_slices - 2))
            p1 = _up_f64(float(K) * (H * H))
            p2 = _up_f64(count_f * tail_pow)
            num = 0.0 if (p1 == 0.0 or p2 == 0.0) else _up_f64(p1 * p2)
            denom_lo = math.nextafter(1.0 - math.ldexp(1.0, -bits), -math.inf)
            tail_factor = 0.0 if num == 0.0 else _up_f64(num / denom_lo)

    # 2. Outward-safe input quantization bound (strictly 0 when both rows are exact).
    # If any input row was truncated (or triangular tail is active) and its IEEE-754
    # binary64 error bound underflows (e.g. bits*(n_slices-1)+1 >= 1075), mark the cell
    # invalid so Theorem 3 forces exact Kulisch fallback.
    eps_q_raw_underflow = (int(bits) * int(n_slices - 1) + 1) >= 1075
    eps_q = 0.0 if eps_q_raw_underflow else math.ldexp(0.5, -int(bits) * int(n_slices - 1))  # exact power of 2
    eps_q_underflow = eps_q_raw_underflow or (eps_q == 0.0)
    trunc_a = ~row_exact_a.reshape(M, 1)
    trunc_b = ~row_exact_b.reshape(1, N)
    any_trunc = trunc_a | trunc_b
    q_a = np.where(trunc_a, eps_q, 0.0)
    q_b = np.where(trunc_b, eps_q, 0.0)
    q_sum = _up_add_np(q_a, q_b)
    q_prod = np.where((q_a > 0.0) & (q_b > 0.0), _up_mul_np(q_a, q_b), 0.0)
    enc_inner = _up_mul_np(np.full((M, N), float(K)), _up_add_np(_up_mul_np(np.full((M, N), H), q_sum), q_prod))
    enc_bound = np.where(any_trunc, _up_mul_np(scale_mat, enc_inner), 0.0)
    tail_bound = _up_mul_np(scale_mat, np.full((M, N), tail_factor)) if tail_factor > 0.0 else np.zeros((M, N), dtype=np.float64)

    # 3. Cancellation-proof MSB-to-LSB DD106 reconstruction bound (Theorem 2 Eq. 8)
    u64_sq = math.ldexp(1.0, -106)
    dd_coeff = math.nextafter(8.0 * float(max(1, num_limbs - 1)) * u64_sq, math.inf)
    dd_bound = _up_mul_np(np.full((M, N), dd_coeff), m_abs)

    bound_underflow = (any_trunc & (eps_q_underflow | (enc_bound == 0.0))) | (
        tail_active & (tail_raw_underflow | (tail_factor == 0.0) | (tail_bound == 0.0))
    )
    total = _up_add_np(_up_add_np(enc_bound, tail_bound), dd_bound)
    valid = (exp_ok if safe_range is None else (exp_ok & safe_range)) & (~bound_underflow)
    return np.where(valid, total, np.inf)


def _validate_dot_inputs(x: Any, y: Any, fn_name: str) -> Tuple["np.ndarray", "np.ndarray"]:
    """Strictly validate matching >=1D shapes before dot-product dispatch (C++ or NumPy/Python)."""
    xa = _to_np_f64(x)
    ya = _to_np_f64(y)
    if xa.ndim == 0 or ya.ndim == 0:
        raise ValueError(f"{fn_name}: inputs must be at least 1D, got shapes {xa.shape} and {ya.shape}")
    if xa.shape != ya.shape:
        raise ValueError(f"{fn_name}: shape mismatch {xa.shape} vs {ya.shape}")
    xf = np.ascontiguousarray(xa.reshape(-1), dtype=np.float64)
    yf = np.ascontiguousarray(ya.reshape(-1), dtype=np.float64)
    if xf.size != yf.size:
        raise ValueError(f"{fn_name}: length mismatch {xf.size} vs {yf.size}")
    return xf, yf


def _exact_superacc_dot_py(a_row: "np.ndarray", b_row: "np.ndarray") -> float:
    """
    Pure-Python exact Kulisch/Neal arbitrary-precision integer superaccumulator
    dot product on original binary64 inputs, rounded once to IEEE-754 binary64.
    """
    a_arr, b_arr = _validate_dot_inputs(a_row, b_row, "_exact_superacc_dot_py")
    total_scaled = 0
    # Offset by 2148 so every finite product (-1)^s * (m_a * m_b) * 2^(e_a + e_b)
    # becomes an exact integer multiple of 2^-2148 (handles normal + subnormal!).
    for x, y in zip(a_arr.tolist(), b_arr.tolist()):
        if x == 0.0 or y == 0.0:
            continue
        if not (math.isfinite(x) and math.isfinite(y)):
            return float("nan")
        mx, ex = math.frexp(x)
        my, ey = math.frexp(y)
        # x = int(ldexp(mx, 53)) * 2^(ex - 53) exactly for all finite binary64
        ix = int(math.ldexp(mx, 53))
        iy = int(math.ldexp(my, 53))
        shift = (ex - 53) + (ey - 53) + 2148
        if shift >= 0:
            total_scaled += (ix * iy) << shift
        else:
            # Cannot happen for binary64 since min(ex-53) = -1074 => min sum = -2148
            total_scaled += (ix * iy) >> (-shift)
    if total_scaled == 0:
        return 0.0
    try:
        return float(Fraction(total_scaled, 1 << 2148))
    except OverflowError:
        return math.inf if total_scaled > 0 else -math.inf


def _exact_rational_dot(a_row: "np.ndarray", b_row: "np.ndarray") -> float:
    """Exact inner product rounded once to IEEE-754 binary64 (uses C++ Kulisch superaccumulator if available)."""
    a64, b64 = _validate_dot_inputs(a_row, b_row, "_exact_rational_dot")
    if a64.size == 0:
        return 0.0
    lib = get_cpp_ext()
    if lib is not None and np is not None:
        if hasattr(lib, "allint4_exact_superacc_dot_checked"):
            err = ctypes.c_int32(0)
            val = float(
                lib.allint4_exact_superacc_dot_checked(
                    a64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    int(a64.size),
                    b64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    int(b64.size),
                    ctypes.byref(err),
                )
            )
            if err.value != 0:
                raise ValueError(f"allint4_exact_superacc_dot_checked rejected inputs (err={err.value})")
            return val
        return float(
            lib.allint4_exact_superacc_dot(
                a64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                b64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                int(a64.size),
            )
        )
    return _exact_superacc_dot_py(a64, b64)


class AllInt4Engine:
    """
    Portable High-Precision FP64 / DD106 Matrix Engine on Commodity INT4/INT8 Hardware.

    Features:
      - Zero-FP64 pure-``torch.int64`` on-device IEEE-754 bitwise encoding (when supported)
      - Native ``torch._int_mm`` (``int8 x int8 -> int32``) with automatic K-chunking/padding
      - Overflow-free on-device ``int64`` anti-diagonal super-limb folding (Theorem 1)
      - Optional on-device DD106 finalizer on genuine-FP64 GPUs
      - Optional midpoint-guarded certified binary64 rounding (``certified_exact=True``)
    """

    def __init__(self, device: Optional[Any] = None, force_backend: Optional[str] = None):
        self.profile = probe_hardware(device)
        if force_backend is not None:
            self.profile.int_mm_backend = force_backend
        self.device = (
            torch.device(self.profile.device_str)
            if (torch is not None and self.profile.device_str not in ("numpy", "python"))
            else None
        )

    def _int_mm_exact_i64(self, a_i8: Any, b_i8_t: Any, bits: int = 4) -> Any:
        backend = self.profile.int_mm_backend

        if backend == "numpy_int64":
            return np.asarray(a_i8, dtype=np.int64) @ np.asarray(b_i8_t, dtype=np.int64)

        if backend == "python_int":
            a_list = a_i8.tolist() if hasattr(a_i8, "tolist") else a_i8
            b_list = b_i8_t.tolist() if hasattr(b_i8_t, "tolist") else b_i8_t
            M, K = len(a_list), len(a_list[0])
            N = len(b_list[0])
            out = [[0] * N for _ in range(M)]
            for i in range(M):
                ai = a_list[i]
                oi = out[i]
                for k in range(K):
                    aik = int(ai[k])
                    if aik:
                        bk = b_list[k]
                        for j in range(N):
                            oi[j] += aik * int(bk[j])
            return np.asarray(out, dtype=np.int64) if np is not None else out

        assert torch is not None
        M, K = a_i8.shape
        _, N = b_i8_t.shape

        if backend in ("torch_int_mm_row", "torch_int_mm_colb"):
            k_max = max_safe_k_int32(bits)
            k_chunk = max(8, (k_max // 8) * 8)

            m_pad = max(32, M) - M if M <= 16 else 0
            n_pad = (8 - (N % 8)) % 8
            k_pad = (8 - (K % 8)) % 8

            a_work = a_i8
            b_work = b_i8_t
            if m_pad > 0 or k_pad > 0:
                a_work = torch.nn.functional.pad(a_work, (0, k_pad, 0, m_pad))
            if k_pad > 0 or n_pad > 0:
                b_work = torch.nn.functional.pad(b_work, (0, n_pad, 0, k_pad))

            M_p, K_p = a_work.shape
            _, N_p = b_work.shape

            def _call_int_mm(x: "torch.Tensor", y: "torch.Tensor") -> "torch.Tensor":
                if backend == "torch_int_mm_colb" and y.stride(0) != 1:
                    y = y.t().contiguous().t()
                elif backend == "torch_int_mm_row" and not y.is_contiguous():
                    y = y.contiguous()
                return torch._int_mm(x.contiguous(), y).to(torch.int64)

            if K_p <= k_chunk:
                res = _call_int_mm(a_work, b_work)
            else:
                res = torch.zeros((M_p, N_p), device=a_work.device, dtype=torch.int64)
                for k0 in range(0, K_p, k_chunk):
                    k1 = min(K_p, k0 + k_chunk)
                    res.add_(_call_int_mm(a_work[:, k0:k1], b_work[k0:k1, :]))

            if m_pad > 0 or n_pad > 0:
                res = res[:M, :N]
            return res

        if backend == "fp32_exact_carrier":
            max_prod = (1 << (bits - 1)) ** 2
            safe_k = max(256, min(K, (1 << 23) // max_prod))
            a_f32 = a_i8.to(torch.float32)
            b_f32 = b_i8_t.to(torch.float32)
            if K <= safe_k:
                return torch.matmul(a_f32, b_f32).round().to(torch.int64)
            acc = torch.zeros((M, N), device=a_i8.device, dtype=torch.int64)
            for k0 in range(0, K, safe_k):
                k1 = min(K, k0 + safe_k)
                acc.add_(torch.matmul(a_f32[:, k0:k1], b_f32[k0:k1, :]).round().to(torch.int64))
            return acc

        if backend == "fp64_exact_carrier":
            return torch.matmul(a_i8.to(torch.float64), b_i8_t.to(torch.float64)).round().to(torch.int64)

        return torch.matmul(a_i8.to(torch.int64), b_i8_t.to(torch.int64))

    def _execute_sliced_int64_limbs(
        self,
        sa_dev: Sequence[Any],
        sb_dev: Sequence[Any],
        M: int,
        N: int,
        K: int,
        n_slices: int,
        bits: int,
        rule: str,
        use_torch: bool,
        keep_on_device: bool = False,
    ) -> Tuple[List[Tuple[Any, int]], float, float]:
        """
        Execute all triangular/full slice products and fold anti-diagonals into
        compact ``int64`` super-limbs on-device.

        Returns ``(limbs, compute_s, d2h_s)`` separating compute/fold from D2H copy.
        """
        max_k = (n_slices - 1) if rule == "lt" else (n_slices if rule == "le" else 2 * n_slices - 2)
        group_len = max_diags_per_int64_limb(K=K, n_slices=n_slices, bits=bits)
        limbs_out: List[Tuple[Any, int]] = []
        compute_s = 0.0
        d2h_s = 0.0

        k0 = 0
        while k0 <= max_k:
            k1 = min(max_k, k0 + group_len - 1)
            if use_torch:
                if self.device is not None and self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                tc0 = time.perf_counter()
                limb_dev = torch.zeros((M, N), device=self.device, dtype=torch.int64)
                radix_i64 = 1 << bits
                for d in range(k0, k1 + 1):
                    if d > k0:
                        limb_dev.mul_(radix_i64)
                    for i_s, j_s in slice_pairs_for_diagonal(d, n_slices, rule=rule):
                        limb_dev.add_(self._int_mm_exact_i64(sa_dev[i_s], sb_dev[j_s], bits=bits))
                if self.device is not None and self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                tc1 = time.perf_counter()
                compute_s += (tc1 - tc0)

                if keep_on_device:
                    limbs_out.append((limb_dev, k1))
                else:
                    td0 = time.perf_counter()
                    limbs_out.append((limb_dev.cpu().numpy(), k1))
                    td1 = time.perf_counter()
                    d2h_s += (td1 - td0)
            else:
                tc0 = time.perf_counter()
                limb_np = np.zeros((M, N), dtype=np.int64)
                for d in range(k0, k1 + 1):
                    if d > k0:
                        limb_np = limb_np << np.int64(bits)
                    for i_s, j_s in slice_pairs_for_diagonal(d, n_slices, rule=rule):
                        limb_np += self._int_mm_exact_i64(sa_dev[i_s], sb_dev[j_s], bits=bits)
                tc1 = time.perf_counter()
                compute_s += (tc1 - tc0)
                limbs_out.append((limb_np, k1))
            k0 = k1 + 1

        return limbs_out, compute_s, d2h_s

    def matmul(
        self,
        A: Union[Any, DoubleDouble],
        B: Union[Any, DoubleDouble],
        n_slices: int = 16,
        bits: int = 4,
        rule: str = "lt",
        scale_mode: str = "pow2",
        precision: str = "fp64",
        transpose_b: bool = True,
        use_device_encoder: bool = True,
        certified_exact: bool = False,
        return_stats: bool = False,
    ) -> Any:
        """
        Compute ``A @ B^T`` (or ``A @ B``) via exact integer slice GEMMs and on-device
        ``int64`` anti-diagonal shift-add.

        Args:
            precision: ``"fp64"`` (IEEE-754 binary64) or ``"dd106"`` (106-bit double-double;
                alias ``"fp128"`` accepted for backward compatibility).
            use_device_encoder: When True and device supports ``int64`` bitwise ops,
                runs pure-``int64`` IEEE-754 slice extraction on-device (zero device FP64!).
            certified_exact: When True (``precision="fp64"``), evaluates Theorem 2's
                rigorous per-entry error bound ``Delta[i, j]``, tests distance from binary64
                rounding midpoints, and resolves any ambiguous entries via exact rational
                arithmetic so the returned FP64 matrix is 100% certified correctly rounded.
        """
        t_start = time.perf_counter()
        if precision not in ("fp64", "dd106", "fp128"):
            raise ValueError(f"Unsupported precision={precision!r}; expected 'fp64', 'dd106', or 'fp128'")
        want_dd = precision in ("dd106", "fp128")
        if certified_exact and want_dd:
            raise ValueError(
                f"certified_exact=True is only supported for precision='fp64' (got precision={precision!r}); "
                "set certified_exact=False for dd106/fp128."
            )
        if isinstance(A, DoubleDouble):
            a_hi_sh, a_lo_sh = np.asarray(A.hi).shape, np.asarray(A.lo).shape
            if len(a_hi_sh) != 2 or a_hi_sh != a_lo_sh:
                raise ValueError(f"Expected 2D DoubleDouble A with matching hi/lo shapes, got {a_hi_sh} / {a_lo_sh}")
        if isinstance(B, DoubleDouble):
            b_hi_sh, b_lo_sh = np.asarray(B.hi).shape, np.asarray(B.lo).shape
            if len(b_hi_sh) != 2 or b_hi_sh != b_lo_sh:
                raise ValueError(f"Expected 2D DoubleDouble B with matching hi/lo shapes, got {b_hi_sh} / {b_lo_sh}")
        if not transpose_b:
            if isinstance(B, DoubleDouble):
                B_t: Any = DoubleDouble(hi=B.hi.T, lo=B.lo.T)
            else:
                B_arr = _to_np_f64(B)
                if B_arr.ndim != 2:
                    raise ValueError(f"Expected 2D matrix B, got shape {B_arr.shape}")
                B_t = np.ascontiguousarray(B_arr.T)
        else:
            B_t = B

        a_shape = np.asarray(A.hi).shape if isinstance(A, DoubleDouble) else _to_np_f64(A).shape
        bt_shape = np.asarray(B_t.hi).shape if isinstance(B_t, DoubleDouble) else _to_np_f64(B_t).shape
        if len(a_shape) != 2:
            raise ValueError(f"Expected 2D matrix A, got shape {a_shape}")
        if len(bt_shape) != 2:
            raise ValueError(f"Expected 2D matrix B, got shape {bt_shape}")
        if a_shape[1] != bt_shape[1]:
            raise ValueError(
                f"Inner dimension mismatch in matmul: A has shape {a_shape}, "
                f"B_t has shape {bt_shape} (transpose_b={transpose_b})"
            )

        use_torch = (
            torch is not None
            and self.device is not None
            and self.profile.int_mm_backend not in ("numpy_int64", "python_int")
        )
        can_dev_enc = (
            use_torch
            and use_device_encoder
            and self.profile.supports_dev_i64_bitops
            and scale_mode == "pow2"
            and (not isinstance(A, DoubleDouble))
            and (not isinstance(B_t, DoubleDouble))
        )

        t_enc0 = time.perf_counter()
        A_f64_host: Optional["np.ndarray"] = None
        B_f64_host: Optional["np.ndarray"] = None

        if can_dev_enc:
            A_f64_host = np.ascontiguousarray(_to_np_f64(A), dtype=np.float64)
            B_f64_host = np.ascontiguousarray(_to_np_f64(B_t), dtype=np.float64)
            A_bits = torch.from_numpy(A_f64_host.view(np.int64)).to(device=self.device, dtype=torch.int64)
            B_bits = torch.from_numpy(B_f64_host.view(np.int64)).to(device=self.device, dtype=torch.int64)
            sa_dev, sca, ea, row_ex_a = encode_ieee754_i64_torch(A_bits, n_slices=n_slices, bits=bits)
            sb_raw, scb, eb, row_ex_b = encode_ieee754_i64_torch(B_bits, n_slices=n_slices, bits=bits)
            if self.profile.int_mm_backend == "torch_int_mm_colb":
                sb_dev: Any = [s.t() for s in sb_raw]
            else:
                sb_dev = [s.t().contiguous() for s in sb_raw]
            if self.device is not None and self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            M, K = A_f64_host.shape
            N = B_f64_host.shape[0]
            enc_path = "device_int64_bitwise"
        else:
            if not isinstance(A, DoubleDouble) and scale_mode == "pow2":
                A_f64_host = np.ascontiguousarray(_to_np_f64(A), dtype=np.float64)
                sa_np, sca, ea, row_ex_a = encode_ieee754_i64_np(A_f64_host, n_slices=n_slices, bits=bits)
            else:
                sa_np, sca, ea = encode_positional_slices_np(A, n_slices=n_slices, bits=bits, scale_mode=scale_mode)
                row_ex_a = np.zeros(sa_np[0].shape[0], dtype=bool)
            if not isinstance(B_t, DoubleDouble) and scale_mode == "pow2":
                B_f64_host = np.ascontiguousarray(_to_np_f64(B_t), dtype=np.float64)
                sb_np, scb, eb, row_ex_b = encode_ieee754_i64_np(B_f64_host, n_slices=n_slices, bits=bits)
            else:
                sb_np, scb, eb = encode_positional_slices_np(B_t, n_slices=n_slices, bits=bits, scale_mode=scale_mode)
                row_ex_b = np.zeros(sb_np[0].shape[0], dtype=bool)
            M, K = sa_np[0].shape
            N = sb_np[0].shape[0]
            if use_torch:
                sa_dev = [torch.from_numpy(s).to(device=self.device, dtype=torch.int8) for s in sa_np]
                if self.profile.int_mm_backend == "torch_int_mm_colb":
                    sb_dev = [torch.from_numpy(s).to(device=self.device, dtype=torch.int8).t() for s in sb_np]
                else:
                    sb_dev = [
                        torch.from_numpy(np.ascontiguousarray(s.T)).to(device=self.device, dtype=torch.int8)
                        for s in sb_np
                    ]
            else:
                sa_dev = sa_np
                sb_dev = [np.ascontiguousarray(s.T) for s in sb_np]
            enc_path = "host_int64_bitwise" if scale_mode == "pow2" else "host_dd_multistage"
        t_enc1 = time.perf_counter()

        # On genuine-FP64 GPUs with pow2 scaling, we can finalize DD106 directly on-device!
        use_dev_finalize = (
            use_torch
            and can_dev_enc
            and self.profile.native_fp64_is_real
            and ea is not None
            and eb is not None
        )

        limbs_out, compute_s, d2h_s = self._execute_sliced_int64_limbs(
            sa_dev, sb_dev, M=M, N=N, K=K, n_slices=n_slices, bits=bits, rule=rule,
            use_torch=use_torch, keep_on_device=use_dev_finalize,
        )

        t_fin0 = time.perf_counter()
        m_abs_host: Optional["np.ndarray"] = None
        safe_host: Optional["np.ndarray"] = None
        if use_dev_finalize:
            if certified_exact and not want_dd:
                hi_dev, lo_dev, m_abs_dev, safe_dev = reconstruct_limbs_to_dd_torch(
                    limbs_out, bits=bits, exp_a=ea, exp_b=eb, return_bounds=True
                )
                if self.device is not None and self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                out_dd = DoubleDouble(hi=hi_dev.cpu().numpy(), lo=lo_dev.cpu().numpy())
                m_abs_host = m_abs_dev.cpu().numpy()
                safe_host = safe_dev.cpu().numpy()
                res_f64 = out_dd.to_float64()
            else:
                hi_dev, lo_dev = reconstruct_limbs_to_dd_torch(
                    limbs_out, bits=bits, exp_a=ea, exp_b=eb, return_bounds=False
                )
                if self.device is not None and self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                if want_dd:
                    out_dd = DoubleDouble(hi=hi_dev.cpu().numpy(), lo=lo_dev.cpu().numpy())
                    res_f64 = out_dd.to_float64()
                else:
                    res_f64 = (hi_dev + lo_dev).cpu().numpy()
                    out_dd = None  # type: ignore
            fin_path = "device_fp64_dd106"
        else:
            out_dd, m_abs_host, safe_host, fin_path = reconstruct_limbs_to_dd_with_bounds(
                limbs_out, bits=bits, scale_a=sca, scale_b=scb, exp_a=ea, exp_b=eb
            )
            res_f64 = out_dd.to_float64()
        t_fin1 = time.perf_counter()

        # Theorem 3: Outward-Safe Ziv Interval Certification + Universal Exact Superaccumulator
        # Fallback on ORIGINAL unquantized binary64 inputs
        ambiguous_count = 0
        guard_s = 0.0
        fallback_s = 0.0
        if certified_exact and not want_dd:
            if ea is None or eb is None or A_f64_host is None or B_f64_host is None or m_abs_host is None or safe_host is None:
                raise ValueError("certified_exact requires FP64 inputs with scale_mode='pow2'.")
            lib = get_cpp_ext()
            if lib is not None:
                t_g0 = time.perf_counter()
                rule_id = 0 if rule == "lt" else (1 if rule == "le" else 2)
                ea_i32 = np.ascontiguousarray(ea.reshape(-1), dtype=np.int32)
                eb_i32 = np.ascontiguousarray(eb.reshape(-1), dtype=np.int32)
                rea_u8 = np.ascontiguousarray(row_ex_a.reshape(-1), dtype=np.uint8)
                reb_u8 = np.ascontiguousarray(row_ex_b.reshape(-1), dtype=np.uint8)
                ch_c = np.ascontiguousarray(out_dd.hi, dtype=np.float64)
                cl_c = np.ascontiguousarray(out_dd.lo, dtype=np.float64)
                ma_c = np.ascontiguousarray(m_abs_host, dtype=np.float64)
                sf_u8 = np.ascontiguousarray(safe_host, dtype=np.uint8)
                A_c = np.ascontiguousarray(A_f64_host, dtype=np.float64)
                B_c = np.ascontiguousarray(B_f64_host, dtype=np.float64)
                out_cert = np.empty((M, N), dtype=np.float64)
                # Step A: Measure guard-only time vs guard+fallback cleanly when requested
                ambiguous_count = int(
                    lib.allint4_ziv_certify_omp(
                        M, N, K, int(n_slices), int(bits), rule_id, len(limbs_out),
                        ea_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        eb_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        rea_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        reb_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        ch_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        cl_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        ma_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        sf_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        A_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        B_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        out_cert.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        1,
                    )
                )
                if ambiguous_count < 0:
                    raise ValueError(f"allint4_ziv_certify_omp rejected invalid dimensions/arguments (rc={ambiguous_count})")
                res_f64 = out_cert
                fallback_s = time.perf_counter() - t_g0
                guard_s = fallback_s
            else:
                t_g0 = time.perf_counter()
                delta = rigorous_error_radius_matrix(
                    K=K, n_slices=n_slices, bits=bits, rule=rule,
                    exp_a=ea, exp_b=eb, row_exact_a=row_ex_a, row_exact_b=row_ex_b,
                    m_abs=m_abs_host, num_limbs=len(limbs_out), safe_range=safe_host,
                )
                lo_err = np.nextafter(out_dd.lo - delta, -np.inf)
                hi_err = np.nextafter(out_dd.lo + delta, np.inf)
                y_lo = out_dd.hi + lo_err
                y_hi = out_dd.hi + hi_err
                amb_mask = (y_lo != y_hi) | (~np.isfinite(y_lo)) | (~np.isfinite(y_hi)) | (y_lo == 0.0) | (~safe_host)
                amb_idx = np.argwhere(amb_mask)
                ambiguous_count = int(amb_idx.shape[0])
                t_g1 = time.perf_counter()
                guard_s = t_g1 - t_g0
                if ambiguous_count > 0:
                    res_f64 = np.where(amb_mask, res_f64, y_lo).copy()
                    for idx_i, idx_j in amb_idx:
                        res_f64[idx_i, idx_j] = _exact_rational_dot(A_f64_host[idx_i], B_f64_host[idx_j])
                else:
                    res_f64 = y_lo
                fallback_s = time.perf_counter() - t_g1

        t_end = time.perf_counter()
        result: Any = out_dd if want_dd else res_f64

        if return_stats:
            n_prods = count_slice_products(n_slices, rule=rule)
            flops = 2.0 * float(M) * float(N) * float(K)
            staged_s = max(compute_s + d2h_s, 1e-12)
            e2e_s = max(t_end - t_start, 1e-12)
            lib_loaded = get_cpp_ext()
            stats = {
                "M": M,
                "N": N,
                "K": K,
                "n_slices": n_slices,
                "bits": bits,
                "rule": rule,
                "scale_mode": scale_mode,
                "precision": "dd106" if want_dd else "fp64",
                "backend": self.profile.int_mm_backend,
                "encoder_path": enc_path,
                "finalizer_path": fin_path,
                "omp_threads": int(lib_loaded.allint4_omp_max_threads()) if lib_loaded is not None else 1,
                "n_slice_gemms": n_prods,
                "num_int64_limbs": len(limbs_out),
                "diags_per_int64_limb": max_diags_per_int64_limb(K, n_slices, bits),
                "encode_ms": (t_enc1 - t_enc0) * 1000.0,
                "compute_fold_ms": compute_s * 1000.0,
                "d2h_ms": d2h_s * 1000.0,
                "finalize_ms": (t_fin1 - t_fin0) * 1000.0,
                "guard_ms": guard_s * 1000.0,
                "fallback_ms": fallback_s * 1000.0,
                "staged_ms": staged_s * 1000.0,
                "e2e_ms": e2e_s * 1000.0,
                "staged_tflops": flops / (staged_s * 1e12),
                "e2e_tflops": flops / (e2e_s * 1e12),
                "certified_exact": certified_exact,
                "ambiguous_fallback_count": ambiguous_count,
            }
            return result, stats
        return result

    def matvec(
        self,
        A: Union[Any, DoubleDouble],
        x: Union[Any, DoubleDouble],
        n_slices: int = 16,
        bits: int = 4,
        rule: str = "lt",
        scale_mode: str = "pow2",
        precision: str = "fp64",
    ) -> Any:
        """Exact matrix-vector product ``A @ x`` via ``AllInt4Engine.matmul``."""
        if isinstance(x, DoubleDouble):
            x_hi = np.asarray(x.hi)
            x_lo = np.asarray(x.lo)
            if x_hi.ndim != 1 or x_lo.ndim != 1 or x_hi.shape != x_lo.shape:
                raise ValueError(f"Expected 1D DoubleDouble vector x, got shapes {x_hi.shape} / {x_lo.shape}")
            x2d: Any = DoubleDouble(hi=x_hi.reshape(1, -1), lo=x_lo.reshape(1, -1))
        else:
            x1d = _to_np_f64(x)
            if x1d.ndim != 1:
                raise ValueError(f"Expected 1D vector x, got shape {x1d.shape}")
            x2d = x1d.reshape(1, -1)
        y2d = self.matmul(
            A, x2d, n_slices=n_slices, bits=bits, rule=rule, scale_mode=scale_mode, precision=precision, transpose_b=True
        )
        if isinstance(y2d, DoubleDouble):
            return DoubleDouble(hi=y2d.hi.reshape(-1), lo=y2d.lo.reshape(-1))
        return y2d.reshape(-1)


# ---------------------------------------------------------------------------
# Exact Kulisch/Neal Superaccumulator Dot & Shared-Scale Reproducible Fixed Dot
# ---------------------------------------------------------------------------

def exact_int64_dot(x: Any, y: Any) -> float:
    """
    Order-invariant, **genuinely exact** IEEE-754 binary64 inner product ``<x, y>``
    via a 68-word (4352-bit) Kulisch/Neal per-element exponent-aligned integer
    superaccumulator rounded once to IEEE-754 binary64.

    Preserves exact contributions across the ENTIRE finite binary64 exponent range
    (e.g., ``(1, 2^-60, -1) . (1, 1, 1) == 2^-60`` with 0 ULP error) and is 100%
    permutation-invariant across platforms.
    """
    xf, yf = _validate_dot_inputs(x, y, "exact_int64_dot")
    if xf.size == 0:
        return 0.0
    return _exact_rational_dot(xf, yf)


def repro_fixed_dot(x: Any, y: Any) -> float:
    """
    Fast associative, order-invariant **quantized** reproducible inner product via
    shared-scale three 18-bit integer limbs (54-bit resolution relative to
    ``max(|x|) * max(|y|)``).

    Exact whenever all terms lie within 53 bits of the vector maximum (quantization
    error bound ``<= n * 2^(e_x^max + e_y^max - 53)``); use ``exact_int64_dot`` for
    unbounded cancellation across wide exponent spreads.
    """
    xf, yf = _validate_dot_inputs(x, y, "repro_fixed_dot")
    if xf.size == 0:
        return 0.0
    if not (np.all(np.isfinite(xf)) and np.all(np.isfinite(yf))):
        return float("nan")
    mx = float(np.max(np.abs(xf)))
    my = float(np.max(np.abs(yf)))
    if mx == 0.0 or my == 0.0:
        return 0.0

    # Exact power-of-2 normalization so max(|xn|), max(|yn|) in [0.5, 1.0]
    _, ex = math.frexp(mx)
    _, ey = math.frexp(my)
    xn = np.ldexp(xf, -ex)
    yn = np.ldexp(yf, -ey)

    # Split each operand into three 18-bit signed integers (54-bit resolution = 2^-54 < 0.5*2^-53)
    s18 = float(1 << 18)
    x0 = np.trunc(xn * s18).astype(np.int64)
    rx1 = xn * s18 - x0.astype(np.float64)
    x1 = np.trunc(rx1 * s18).astype(np.int64)
    rx2 = rx1 * s18 - x1.astype(np.float64)
    x2 = np.rint(rx2 * s18).astype(np.int64)

    y0 = np.trunc(yn * s18).astype(np.int64)
    ry1 = yn * s18 - y0.astype(np.float64)
    y1 = np.trunc(ry1 * s18).astype(np.int64)
    ry2 = ry1 * s18 - y1.astype(np.float64)
    y2 = np.rint(ry2 * s18).astype(np.int64)

    # 5 anti-diagonals d = 0..4 of 3x3 limb product, chunked by 65536 (max chunk <= 3*2^52 < 2^54)
    chunk = 65536
    n = xf.size
    d0 = d1 = d2 = d3 = d4 = 0
    for i0 in range(0, n, chunk):
        i1 = min(n, i0 + chunk)
        a0, a1, a2 = x0[i0:i1], x1[i0:i1], x2[i0:i1]
        b0, b1, b2 = y0[i0:i1], y1[i0:i1], y2[i0:i1]
        d0 += int(np.sum(a0 * b0, dtype=np.int64))
        d1 += int(np.sum(a0 * b1 + a1 * b0, dtype=np.int64))
        d2 += int(np.sum(a0 * b2 + a1 * b1 + a2 * b0, dtype=np.int64))
        d3 += int(np.sum(a1 * b2 + a2 * b1, dtype=np.int64))
        d4 += int(np.sum(a2 * b2, dtype=np.int64))

    total_int = (d0 << 72) + (d1 << 54) + (d2 << 36) + (d3 << 18) + d4
    # Exact conversion of arbitrary-precision integer * 2^(ex + ey - 108) to binary64
    return float(Fraction(total_int, 1) * (Fraction(1 << (ex + ey - 108), 1) if (ex + ey - 108) >= 0 else Fraction(1, 1 << (108 - ex - ey))))


# ---------------------------------------------------------------------------
# Workload 1: Power-of-2 Ruiz Equilibration & Guard-Sliced INT4-IR Solver
# ---------------------------------------------------------------------------

def ruiz_equilibrate_pow2(
    A: Any,
    max_sweeps: int = 10,
    tol: float = 1e-2,
) -> Tuple["np.ndarray", "np.ndarray", "np.ndarray", "np.ndarray", "np.ndarray"]:
    """
    Power-of-2 Ruiz diagonal equilibration with zero mantissa rounding error
    (within normal IEEE-754 binary64 exponent range).
    """
    A_eq = _to_np_f64(A).copy()
    m, n = A_eq.shape
    er = np.zeros(m, dtype=np.int32)
    ec = np.zeros(n, dtype=np.int32)

    for _ in range(max_sweeps):
        r_inf = np.max(np.abs(A_eq), axis=1)
        c_inf = np.max(np.abs(A_eq), axis=0)
        mr, er_f = np.frexp(r_inf)
        mc, ec_f = np.frexp(c_inf)
        log2_r = np.where(r_inf > 0.0, np.log2(np.where(r_inf > 0.0, mr, 1.0)) + er_f.astype(np.float64), 0.0)
        log2_c = np.where(c_inf > 0.0, np.log2(np.where(c_inf > 0.0, mc, 1.0)) + ec_f.astype(np.float64), 0.0)
        de_r = np.where(r_inf > 0.0, np.rint(0.5 * log2_r).astype(np.int32), np.int32(0))
        de_c = np.where(c_inf > 0.0, np.rint(0.5 * log2_c).astype(np.int32), np.int32(0))
        if not (np.any(de_r != 0) or np.any(de_c != 0)):
            break
        A_eq = np.ldexp(A_eq, -de_r.reshape(m, 1))
        A_eq = np.ldexp(A_eq, -de_c.reshape(1, n))
        er += de_r
        ec += de_c
        r_chk = np.max(np.abs(A_eq), axis=1)
        c_chk = np.max(np.abs(A_eq), axis=0)
        if max(float(np.max(np.abs(r_chk - 1.0))), float(np.max(np.abs(c_chk - 1.0)))) < tol:
            break

    dr = np.ldexp(np.ones(m, dtype=np.float64), er)
    dc = np.ldexp(np.ones(n, dtype=np.float64), ec)
    return A_eq, dr, dc, er, ec


def adaptive_inner_slices(kappa_est: float, bits: int = 4, min_slices: int = 2, max_slices: int = 12) -> int:
    """Carson-Higham guard-sliced inner precision law: ``S_in = ceil(log2(2*kappa) / bits)``."""
    s_star = int(math.ceil(math.log2(max(2.0, 2.0 * float(kappa_est))) / float(bits)))
    return max(min_slices, min(max_slices, s_star))


def _quantize_matrix_for_inner_factor(A: "np.ndarray", n_slices: int, bits: int = 4) -> "np.ndarray":
    slices, sc, exp_r = encode_positional_slices_np(A, n_slices=n_slices, bits=bits, scale_mode="pow2")
    return decode_positional_slices_np(slices, sc, bits=bits, row_exp=exp_r, precision="fp64")


def _lu_factor_solve_backend(
    A_inner: "np.ndarray",
    use_fp32_factor: bool = True,
    device: Optional[Any] = None,
    silent_fp32_downcast: bool = False,
) -> Tuple[Any, Any, str]:
    """Factorize ``A_inner`` using FP32 LU on GPU/NPU/CPU or FP64 LU on real-FP64 host/GPU."""
    use_dev = (
        torch is not None
        and device is not None
        and device.type == "cuda"
        and (use_fp32_factor or not silent_fp32_downcast)
    )
    if use_dev:
        dt = torch.float32 if use_fp32_factor else torch.float64
        try:
            A_t = torch.from_numpy(A_inner.astype(np.float32 if use_fp32_factor else np.float64)).to(device=device, dtype=dt)
            lu, piv = torch.linalg.lu_factor(A_t)
            torch.cuda.synchronize(device)

            def _solve(rhs_np: "np.ndarray") -> "np.ndarray":
                r_t = torch.from_numpy(rhs_np.astype(np.float32 if use_fp32_factor else np.float64)).to(device=device, dtype=dt).unsqueeze(1)
                x_t = torch.linalg.lu_solve(lu, piv, r_t).squeeze(1)
                return x_t.cpu().numpy().astype(np.float64)

            return (lu, piv), _solve, f"torch_cuda_{'fp32' if use_fp32_factor else 'fp64'}_lu"
        except Exception:
            pass

    if torch is not None:
        dt = torch.float32 if use_fp32_factor else torch.float64
        A_t = torch.from_numpy(A_inner.astype(np.float32 if use_fp32_factor else np.float64)).to(dtype=dt)
        lu, piv = torch.linalg.lu_factor(A_t)

        def _solve_cpu(rhs_np: "np.ndarray") -> "np.ndarray":
            r_t = torch.from_numpy(rhs_np.astype(np.float32 if use_fp32_factor else np.float64)).to(dtype=dt).unsqueeze(1)
            return torch.linalg.lu_solve(lu, piv, r_t).squeeze(1).numpy().astype(np.float64)

        return (lu, piv), _solve_cpu, f"torch_cpu_{'fp32' if use_fp32_factor else 'fp64'}_lu"

    A_fac = A_inner.astype(np.float32 if use_fp32_factor else np.float64)

    def _solve_np(rhs_np: "np.ndarray") -> "np.ndarray":
        return np.linalg.solve(A_fac, rhs_np.astype(A_fac.dtype)).astype(np.float64)

    return A_fac, _solve_np, f"numpy_{'fp32' if use_fp32_factor else 'fp64'}_solve"


def _safe_backward_rel_err_inf(r_max: float, norm_A_inf: float, x_max: float, norm_b_inf: float) -> float:
    """Scale-invariant ``r_max / (norm_A_inf * x_max + norm_b_inf)`` with zero overflow/underflow bias."""
    if not (math.isfinite(r_max) and math.isfinite(norm_A_inf) and math.isfinite(x_max) and math.isfinite(norm_b_inf)):
        return float("inf")
    if r_max == 0.0:
        return 0.0
    has_ax = (norm_A_inf > 0.0) and (x_max > 0.0)
    has_b = norm_b_inf > 0.0
    if not has_ax and not has_b:
        return float("inf")
    if has_ax:
        ma, ea = math.frexp(norm_A_inf)
        mx, ex = math.frexp(x_max)
        m_ax, e_ax = math.frexp(ma * mx)
        e_ax += ea + ex
    else:
        m_ax, e_ax = 0.0, 0
    if has_b:
        mb, eb = math.frexp(norm_b_inf)
    else:
        mb, eb = 0.0, 0
    if has_ax and has_b:
        e_den = max(e_ax, eb)
        m_den = math.ldexp(m_ax, e_ax - e_den) + math.ldexp(mb, eb - e_den)
    elif has_ax:
        e_den, m_den = e_ax, m_ax
    else:
        e_den, m_den = eb, mb
    mr, er = math.frexp(r_max)
    q = mr / m_den
    shift = er - e_den
    if shift > 1024:
        return float("inf")
    if shift < -1075:
        return 0.0
    try:
        return math.ldexp(q, shift)
    except OverflowError:
        return float("inf")


def _exact_backward_rel_residual_fraction(
    A64: "np.ndarray",
    x_val: Union["np.ndarray", DoubleDouble],
    b64: "np.ndarray",
) -> float:
    """Exact rational backward relative residual ``||b - A x||_inf / (||A||_inf ||x||_inf + ||b||_inf)``."""
    n = A64.shape[0]
    if not (np.all(np.isfinite(A64)) and np.all(np.isfinite(b64))):
        return float("inf")
    if isinstance(x_val, DoubleDouble):
        if not (np.all(np.isfinite(x_val.hi)) and np.all(np.isfinite(x_val.lo))):
            return float("inf")
        x_frac = [Fraction(float(h)) + Fraction(float(l)) for h, l in zip(x_val.hi.tolist(), x_val.lo.tolist())]
    else:
        if not np.all(np.isfinite(x_val)):
            return float("inf")
        x_frac = [Fraction(float(v)) for v in x_val.tolist()]

    A_list = A64.tolist()
    b_list = b64.tolist()
    max_r = Fraction(0)
    norm_A = Fraction(0)
    for i in range(n):
        row = A_list[i]
        row_sum_abs = Fraction(0)
        dot_i = Fraction(0)
        for j in range(n):
            af = Fraction(float(row[j]))
            row_sum_abs += abs(af)
            if af != 0 and x_frac[j] != 0:
                dot_i += af * x_frac[j]
        if row_sum_abs > norm_A:
            norm_A = row_sum_abs
        ri = abs(Fraction(float(b_list[i])) - dot_i)
        if ri > max_r:
            max_r = ri
    norm_x = max((abs(v) for v in x_frac), default=Fraction(0))
    norm_b = max((abs(Fraction(float(v))) for v in b_list), default=Fraction(0))
    denom = norm_A * norm_x + norm_b
    if denom == 0:
        return 0.0 if max_r == 0 else float("inf")
    try:
        return float(max_r / denom)
    except OverflowError:
        return float("inf")


def _independent_backward_rel_residual(
    A64: "np.ndarray",
    x_val: Union["np.ndarray", DoubleDouble],
    b64: "np.ndarray",
) -> float:
    """
    Independent scale-invariant backward relative residual on original unscaled ``(A, x, b)``.
    Uses exact ``Fraction`` for ``n <= 64`` and exponent-scaled Kulisch/DD106 for ``n > 64``.
    """
    n = A64.shape[0]
    if n <= 64:
        return _exact_backward_rel_residual_fraction(A64, x_val, b64)
    if not (np.all(np.isfinite(A64)) and np.all(np.isfinite(b64))):
        return float("inf")
    is_dd = isinstance(x_val, DoubleDouble)
    if is_dd:
        if not (np.all(np.isfinite(x_val.hi)) and np.all(np.isfinite(x_val.lo))):
            return float("inf")
        x_hi = x_val.hi
        x_lo = x_val.lo
    else:
        if not np.all(np.isfinite(x_val)):
            return float("inf")
        x_hi = x_val
        x_lo = None

    a_max = float(np.max(np.abs(A64)))
    x_max = float(np.max(np.abs(x_hi)))
    b_max = float(np.max(np.abs(b64)))
    _, eA = math.frexp(a_max) if a_max > 0.0 else (0.0, 0)
    _, eX = math.frexp(x_max) if x_max > 0.0 else (0.0, 0)
    _, eB = math.frexp(b_max) if b_max > 0.0 else (0.0, 0)

    has_ax = (a_max > 0.0) and (x_max > 0.0)
    has_b = b_max > 0.0
    if not has_ax and not has_b:
        return 0.0

    e_ref = max(eA + eX, eB) if (has_ax and has_b) else (eA + eX if has_ax else eB)
    A_s = np.ldexp(A64, -eA) if a_max > 0.0 else np.zeros_like(A64)
    norm_A_s = float(np.max(np.sum(np.abs(A_s), axis=1)))
    x_s_hi = np.ldexp(x_hi, -eX) if x_max > 0.0 else np.zeros_like(x_hi)
    norm_x_s = float(np.max(np.abs(x_s_hi)))
    b_s = np.ldexp(b64, -eB) if b_max > 0.0 else np.zeros_like(b64)
    norm_b_s = float(np.max(np.abs(b_s)))

    denom_s = (
        (norm_A_s * norm_x_s * math.ldexp(1.0, (eA + eX) - e_ref) if has_ax else 0.0)
        + (norm_b_s * math.ldexp(1.0, eB - e_ref) if has_b else 0.0)
    )
    if denom_s == 0.0 or not math.isfinite(denom_s):
        return float("inf")

    # Scale each residual row by 2^(-e_ref) so Kulisch/DD106 stays well within normal range
    ax_shift = (eA + eX) - e_ref
    b_shift = eB - e_ref
    x_eff_hi = np.ldexp(x_s_hi, max(ax_shift, -1075)) if (has_ax and ax_shift >= -1075) else np.zeros_like(x_s_hi)
    b_eff = np.ldexp(b_s, max(b_shift, -1075)) if (has_b and b_shift >= -1075) else np.zeros_like(b_s)

    max_r_s = 0.0
    if is_dd and x_lo is not None and has_ax and ax_shift >= -1075:
        # Exact single-Kulisch residual b - A*x_hi - A*x_lo (eliminates DD shared-scale truncation at any n)
        x_eff_lo = np.ldexp(np.ldexp(x_lo, -eX), ax_shift)
        x_aug = np.empty(2 * n + 1, dtype=np.float64)
        x_aug[0] = 1.0
        x_aug[1 : n + 1] = -x_eff_hi
        x_aug[n + 1 :] = -x_eff_lo
        a_aug = np.empty(2 * n + 1, dtype=np.float64)
        for i in range(n):
            a_aug[0] = b_eff[i]
            a_aug[1 : n + 1] = A_s[i]
            a_aug[n + 1 :] = A_s[i]
            ri = abs(_exact_rational_dot(a_aug, x_aug))
            if ri > max_r_s:
                max_r_s = ri
    else:
        x_aug = np.empty(n + 1, dtype=np.float64)
        x_aug[0] = 1.0
        x_aug[1:] = -x_eff_hi
        a_aug = np.empty(n + 1, dtype=np.float64)
        for i in range(n):
            a_aug[0] = b_eff[i]
            a_aug[1:] = A_s[i]
            ri = abs(_exact_rational_dot(a_aug, x_aug))
            if ri > max_r_s:
                max_r_s = ri
    return max_r_s / denom_s


def solve_linear_ir(
    A: Any,
    b: Any,
    engine: Optional[AllInt4Engine] = None,
    equilibrate: bool = True,
    s_in: Optional[int] = None,
    s_out: int = 16,
    bits: int = 4,
    residual_precision: str = "fp64",
    use_fp32_inner_lu: bool = True,
    max_iters: int = 30,
    tol: float = 1e-15,
    kappa_est: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Solve ``A x = b`` via Power-of-2 Ruiz Equilibration + Guard-Sliced ``INT4-IR``.

    Note: FP32 inner LU requires ``kappa(A_eq) * u_32 < 1`` (approx. ``kappa <= 1e6``).
    For severely ill-conditioned balanced systems (e.g., ``kappa in [1e8, 1e12]``),
    set ``use_fp32_inner_lu=False`` (or automatic kappa guard) to factorize in higher
    guard precision while refining residuals with exact ``AllInt4Engine`` DD106 products.
    """
    t0 = time.perf_counter()
    want_dd = residual_precision in ("dd106", "fp128")
    eng = engine or AllInt4Engine()
    A64 = _to_np_f64(A)
    b64 = _to_np_f64(b).reshape(-1)
    n = A64.shape[0]

    if not (np.all(np.isfinite(A64)) and np.all(np.isfinite(b64))):
        return {
            "x": np.full(n, np.nan, dtype=np.float64),
            "x_dd": None,
            "converged": False,
            "iterations": 0,
            "s_in": int(s_in) if s_in is not None else 0,
            "s_out": s_out,
            "bits": bits,
            "residual_precision": "dd106" if want_dd else "fp64",
            "equilibrated": equilibrate,
            "final_eq_rel_residual": float("nan"),
            "final_orig_fp64_rel_residual": float("nan"),
            "residual_history": [],
            "lu_backend": "non_finite_input",
            "int_mm_backend": eng.profile.int_mm_backend,
            "factor_ms": 0.0,
            "encode_ms": 0.0,
            "total_ms": (time.perf_counter() - t0) * 1000.0,
        }

    if equilibrate:
        A_eq, dr, dc, er, ec = ruiz_equilibrate_pow2(A64)
    else:
        A_eq = A64.copy()
        er = np.zeros(n, dtype=np.int32)
        ec = np.zeros(n, dtype=np.int32)

    # Reversible global power-of-2 scaling so A_work and b_work stay near O(1)
    # (prevents overflow near 2^1023 and FP32/subnormal underflow near 2^-1050!).
    a_max = float(np.max(np.abs(A_eq)))
    if a_max > 0.0 and math.isfinite(a_max):
        _, a_exp = math.frexp(a_max)
        a_shift = int(a_exp) - 1
    else:
        a_shift = 0
    A_work = np.ldexp(A_eq, -a_shift) if a_shift != 0 else A_eq

    mb, eb = np.frexp(b64)
    nz_b = b64 != 0.0
    if np.any(nz_b):
        e_beq_i64 = eb.astype(np.int64) - er.astype(np.int64)
        b_shift = int(np.max(e_beq_i64[nz_b])) - 1
        b_rel_exp = np.where(nz_b, e_beq_i64 - b_shift, 0)
        b_work = np.where(
            nz_b & (b_rel_exp >= -1075),
            np.ldexp(mb, np.clip(b_rel_exp, -1075, 1024).astype(np.int32)),
            0.0,
        )
    else:
        b_shift = 0
        b_work = np.zeros(n, dtype=np.float64)

    if s_in is None:
        k_est = float(kappa_est) if kappa_est is not None else (float(np.linalg.cond(A_work)) if n <= 256 else 1e4)
        s_in_eff = adaptive_inner_slices(k_est, bits=bits)
    else:
        s_in_eff = int(s_in)

    if s_in_eff * bits < 24:
        A_inner = _quantize_matrix_for_inner_factor(A_work, n_slices=s_in_eff, bits=bits)
    else:
        A_inner = A_work

    t_fac0 = time.perf_counter()
    try:
        _, solve_inner, lu_backend = _lu_factor_solve_backend(
            A_inner,
            use_fp32_factor=use_fp32_inner_lu,
            device=eng.device,
            silent_fp32_downcast=eng.profile.silent_fp32_downcast,
        )
    except Exception:
        t_fac1 = time.perf_counter()
        return {
            "x": np.full(n, np.nan, dtype=np.float64),
            "x_dd": None,
            "converged": False,
            "iterations": 0,
            "s_in": s_in_eff,
            "s_out": s_out,
            "bits": bits,
            "residual_precision": "dd106" if want_dd else "fp64",
            "equilibrated": equilibrate,
            "final_eq_rel_residual": float("nan"),
            "final_orig_fp64_rel_residual": float("nan"),
            "residual_history": [],
            "lu_backend": "singular_inner_factor",
            "int_mm_backend": eng.profile.int_mm_backend,
            "factor_ms": (t_fac1 - t_fac0) * 1000.0,
            "encode_ms": 0.0,
            "total_ms": (t_fac1 - t0) * 1000.0,
        }
    t_fac1 = time.perf_counter()

    # Pre-encode A_work once (using on-device int64 encoder when supported!)
    t_enc0 = time.perf_counter()
    rule_out = "full" if want_dd else "lt"
    use_torch = (
        torch is not None
        and eng.device is not None
        and eng.profile.int_mm_backend not in ("numpy_int64", "python_int")
    )
    if use_torch and eng.profile.supports_dev_i64_bitops:
        A_bits = torch.from_numpy(np.ascontiguousarray(A_work, dtype=np.float64).view(np.int64)).to(device=eng.device, dtype=torch.int64)
        sa_dev, sca, ea, _ = encode_ieee754_i64_torch(A_bits, n_slices=s_out, bits=bits)
    else:
        sa_np, sca, ea = encode_positional_slices_np(A_work, n_slices=s_out, bits=bits, scale_mode="pow2")
        sa_dev = [torch.from_numpy(s).to(device=eng.device, dtype=torch.int8) for s in sa_np] if use_torch else sa_np
    t_enc1 = time.perf_counter()

    def _exact_matvec_preencoded(x_vec: Union["np.ndarray", DoubleDouble]) -> DoubleDouble:
        if isinstance(x_vec, DoubleDouble):
            x2d: Any = DoubleDouble(hi=x_vec.hi.reshape(1, n), lo=x_vec.lo.reshape(1, n))
        else:
            x2d = x_vec.reshape(1, n)
        sx_np, scx, ex = encode_positional_slices_np(x2d, n_slices=s_out, bits=bits, scale_mode="pow2")
        if use_torch:
            sx_dev: Any = [
                torch.from_numpy(np.ascontiguousarray(s.T)).to(device=eng.device, dtype=torch.int8)
                for s in sx_np
            ]
        else:
            sx_dev = [np.ascontiguousarray(s.T) for s in sx_np]
        limbs_host, _, _ = eng._execute_sliced_int64_limbs(
            sa_dev, sx_dev, M=n, N=1, K=n, n_slices=s_out, bits=bits, rule=rule_out, use_torch=use_torch
        )
        dd2d = reconstruct_limbs_to_dd(limbs_host, bits=bits, scale_a=sca, scale_b=scx, exp_a=ea, exp_b=ex)
        return DoubleDouble(hi=dd2d.hi.reshape(n), lo=dd2d.lo.reshape(n))

    try:
        y0 = solve_inner(b_work)
    except Exception:
        y0 = np.full(n, np.nan, dtype=np.float64)
    if not np.all(np.isfinite(y0)):
        return {
            "x": y0,
            "x_dd": None,
            "converged": False,
            "iterations": 0,
            "s_in": s_in_eff,
            "s_out": s_out,
            "bits": bits,
            "residual_precision": "dd106" if want_dd else "fp64",
            "equilibrated": equilibrate,
            "final_eq_rel_residual": float("nan"),
            "final_orig_fp64_rel_residual": float("nan"),
            "residual_history": [],
            "lu_backend": lu_backend,
            "int_mm_backend": eng.profile.int_mm_backend,
            "factor_ms": (t_fac1 - t_fac0) * 1000.0,
            "encode_ms": (t_enc1 - t_enc0) * 1000.0,
            "total_ms": (time.perf_counter() - t0) * 1000.0,
        }

    y_dd = DoubleDouble.from_array(y0)
    b_work_dd = DoubleDouble.from_array(b_work)

    norm_A_inf = float(np.max(np.sum(np.abs(A_work), axis=1)))
    norm_b_inf = float(np.max(np.abs(b_work)))

    history: List[float] = []
    converged = False
    iters_done = 0

    for it in range(max_iters):
        iters_done = it + 1
        Ay_dd = _exact_matvec_preencoded(y_dd if want_dd else y_dd.to_float64())
        r_dd = b_work_dd - Ay_dd
        r_f64 = r_dd.to_float64()
        y_f64 = y_dd.to_float64()
        if not (np.all(np.isfinite(r_f64)) and np.all(np.isfinite(y_f64))):
            break

        r_max = float(np.max(np.abs(r_f64)))
        y_max = float(np.max(np.abs(y_f64)))
        rel_res = _safe_backward_rel_err_inf(r_max, norm_A_inf, y_max, norm_b_inf)
        history.append(rel_res)
        if rel_res <= tol:
            converged = True
            break

        if r_max == 0.0:
            converged = True
            break
        _, r_exp_raw = math.frexp(r_max)
        r_exp = int(r_exp_raw) - 1
        r_scaled = np.ldexp(r_f64, -r_exp)
        dy_scaled = solve_inner(r_scaled)
        if not np.all(np.isfinite(dy_scaled)):
            break
        dy_f64 = np.ldexp(dy_scaled, r_exp)
        if not np.all(np.isfinite(dy_f64)):
            break

        if want_dd:
            y_dd = y_dd + DoubleDouble.from_array(dy_f64)
        else:
            y_dd = DoubleDouble.from_array(y_f64 + dy_f64)

    total_x_exp = np.int64(b_shift - a_shift) - ec.astype(np.int64)
    x_exp_clipped = np.clip(total_x_exp, -1080, 1080).astype(np.int32)
    x_dd = y_dd.scale_pow2(x_exp_clipped)
    x_f64 = x_dd.to_float64()

    # Independent exact/high-precision verification on ORIGINAL unscaled (A, x, b)
    orig_res_f64 = _independent_backward_rel_residual(A64, x_f64, b64)
    orig_res_cert = _independent_backward_rel_residual(A64, x_dd, b64) if want_dd else orig_res_f64
    x_finite = bool(np.all(np.isfinite(x_f64))) and (
        (not want_dd) or (bool(np.all(np.isfinite(x_dd.hi))) and bool(np.all(np.isfinite(x_dd.lo))))
    )
    converged = bool(converged and x_finite and math.isfinite(orig_res_cert) and orig_res_cert <= tol)

    t_end = time.perf_counter()
    return {
        "x": x_f64,
        "x_dd": x_dd if want_dd else None,
        "converged": converged,
        "iterations": iters_done,
        "s_in": s_in_eff,
        "s_out": s_out,
        "bits": bits,
        "residual_precision": "dd106" if want_dd else "fp64",
        "equilibrated": equilibrate,
        "final_eq_rel_residual": history[-1] if history else 0.0,
        "final_orig_fp64_rel_residual": orig_res_f64,
        "residual_history": history,
        "lu_backend": lu_backend,
        "int_mm_backend": eng.profile.int_mm_backend,
        "factor_ms": (t_fac1 - t_fac0) * 1000.0,
        "encode_ms": (t_enc1 - t_enc0) * 1000.0,
        "total_ms": (t_end - t0) * 1000.0,
    }


# ---------------------------------------------------------------------------
# Workload 2: 2D Variable-Coefficient Poisson & Crank-Nicolson Heat PDEs
# ---------------------------------------------------------------------------

def _apply_2d_variable_poisson_stencil_np(
    u: "np.ndarray",
    kx: "np.ndarray",
    ky: "np.ndarray",
    diag_shift: float = 0.0,
    stencil_form: str = "expanded",
) -> "np.ndarray":
    """
    Symmetric positive-definite 5-point finite-volume stencil on interior grid ``[Ny, Nx]``.

    Supports:
      - ``"expanded"``: standard matrix-form ``(d_ij) u_ij - sum_nb k_f u_nb``
      - ``"flux"``: flux-difference form ``diag_shift*u + sum_f k_f (u_ij - u_nb)``,
        which reduces cancellation when ``u`` is nearly constant across high-``kappa`` faces.
    """
    if stencil_form == "flux":
        out = diag_shift * u if diag_shift != 0.0 else np.zeros_like(u)
        # Boundary faces (Dirichlet u_bnd = 0)
        out[:, 0] = out[:, 0] + kx[:, 0] * u[:, 0]
        out[:, -1] = out[:, -1] + kx[:, -1] * u[:, -1]
        out[0, :] = out[0, :] + ky[0, :] * u[0, :]
        out[-1, :] = out[-1, :] + ky[-1, :] * u[-1, :]
        # Interior x-faces
        fx = kx[:, 1:-1] * (u[:, 1:] - u[:, :-1])
        out[:, 1:] = out[:, 1:] + fx
        out[:, :-1] = out[:, :-1] - fx
        # Interior y-faces
        fy = ky[1:-1, :] * (u[1:, :] - u[:-1, :])
        out[1:, :] = out[1:, :] + fy
        out[:-1, :] = out[:-1, :] - fy
        return out

    out = (diag_shift + kx[:, :-1] + kx[:, 1:] + ky[:-1, :] + ky[1:, :]) * u
    out[:, 1:] -= kx[:, 1:-1] * u[:, :-1]
    out[:, :-1] -= kx[:, 1:-1] * u[:, 1:]
    out[1:, :] -= ky[1:-1, :] * u[:-1, :]
    out[:-1, :] -= ky[1:-1, :] * u[1:, :]
    return out


def _apply_2d_variable_poisson_stencil_dd(
    u: DoubleDouble,
    kx: "np.ndarray",
    ky: "np.ndarray",
    diag_shift: float = 0.0,
) -> DoubleDouble:
    """106-bit DoubleDouble (DD106) 5-point finite-volume stencil."""
    diag_c = DoubleDouble.from_array(diag_shift + kx[:, :-1] + kx[:, 1:] + ky[:-1, :] + ky[1:, :])
    out = diag_c * u
    kx_in = DoubleDouble.from_array(kx[:, 1:-1])
    ky_in = DoubleDouble.from_array(ky[1:-1, :])

    def _sub_slice(dst: DoubleDouble, r_sl: slice, c_sl: slice, term: DoubleDouble) -> None:
        sub = DoubleDouble(dst.hi[r_sl, c_sl], dst.lo[r_sl, c_sl]) - term
        dst.hi[r_sl, c_sl] = sub.hi
        dst.lo[r_sl, c_sl] = sub.lo

    u_l = DoubleDouble(u.hi[:, :-1], u.lo[:, :-1])
    u_r = DoubleDouble(u.hi[:, 1:], u.lo[:, 1:])
    u_u = DoubleDouble(u.hi[:-1, :], u.lo[:-1, :])
    u_d = DoubleDouble(u.hi[1:, :], u.lo[1:, :])
    _sub_slice(out, slice(None), slice(1, None), kx_in * u_l)
    _sub_slice(out, slice(None), slice(None, -1), kx_in * u_r)
    _sub_slice(out, slice(1, None), slice(None), ky_in * u_u)
    _sub_slice(out, slice(None, -1), slice(None), ky_in * u_d)
    return out


def _dot_dd(a: DoubleDouble, b: DoubleDouble) -> Tuple[float, float]:
    """106-bit DD106 inner product using 54-bit exact integer hi*hi + cross terms."""
    xf = a.hi.reshape(-1)
    yf = b.hi.reshape(-1)
    mx = float(np.max(np.abs(xf)))
    my = float(np.max(np.abs(yf)))
    if mx == 0.0 or my == 0.0:
        return 0.0, 0.0
    _, ex = math.frexp(mx)
    _, ey = math.frexp(my)
    xn = np.ldexp(xf, -ex)
    yn = np.ldexp(yf, -ey)
    s18 = float(1 << 18)
    x0 = np.trunc(xn * s18).astype(np.int64)
    rx1 = xn * s18 - x0.astype(np.float64)
    x1 = np.trunc(rx1 * s18).astype(np.int64)
    x2 = np.rint((rx1 * s18 - x1.astype(np.float64)) * s18).astype(np.int64)
    y0 = np.trunc(yn * s18).astype(np.int64)
    ry1 = yn * s18 - y0.astype(np.float64)
    y1 = np.trunc(ry1 * s18).astype(np.int64)
    y2 = np.rint((ry1 * s18 - y1.astype(np.float64)) * s18).astype(np.int64)
    chunk = 65536
    d0 = d1 = d2 = d3 = d4 = 0
    for i0 in range(0, xf.size, chunk):
        i1 = min(xf.size, i0 + chunk)
        a0, a1, a2 = x0[i0:i1], x1[i0:i1], x2[i0:i1]
        b0, b1, b2 = y0[i0:i1], y1[i0:i1], y2[i0:i1]
        d0 += int(np.sum(a0 * b0, dtype=np.int64))
        d1 += int(np.sum(a0 * b1 + a1 * b0, dtype=np.int64))
        d2 += int(np.sum(a0 * b2 + a1 * b1 + a2 * b0, dtype=np.int64))
        d3 += int(np.sum(a1 * b2 + a2 * b1, dtype=np.int64))
        d4 += int(np.sum(a2 * b2, dtype=np.int64))
    total_int = (d0 << 72) + (d1 << 54) + (d2 << 36) + (d3 << 18) + d4
    shift_e = ex + ey - 108
    exact_frac = Fraction(total_int, 1) * (Fraction(1 << shift_e, 1) if shift_e >= 0 else Fraction(1, 1 << (-shift_e)))
    hi_part = float(exact_frac)
    lo_part = float(exact_frac - Fraction(hi_part))
    cross = float(np.sum(a.hi * b.lo + a.lo * b.hi))
    return _two_sum_scalar(hi_part, lo_part + cross)


def _dd_scalar_div(a: Tuple[float, float], b: Tuple[float, float]) -> Tuple[float, float]:
    q1 = a[0] / b[0]
    p_hi, p_lo = _two_prod_scalar(q1, b[0])
    s_hi, s_lo = _two_sum_scalar(a[0], -p_hi)
    rem = s_hi + (s_lo + a[1] - p_lo - q1 * b[1])
    q2 = rem / b[0]
    return _two_sum_scalar(q1, q2)


def solve_poisson_2d_pcg(
    rhs: Any,
    kappa_field: Optional[Any] = None,
    diag_shift: float = 0.0,
    tol: float = 1e-13,
    max_iters: int = 2000,
    use_pow2_equilibration: bool = True,
    exact_dot: bool = True,
    precision: str = "fp64",
    stencil_form: str = "expanded",
    simulate_fp32_downcast: bool = False,
) -> Dict[str, Any]:
    """
    Solve ``(diag_shift * I - div(kappa grad)) u = rhs`` using Symmetric Power-of-2
    Diagonal Equilibration and deterministic 54-bit ``int64`` dot products.

    Supports ``stencil_form="expanded"`` or ``"flux"`` (flux-difference control) and
    ``precision="fp64"`` or ``"dd106"`` (106-bit double-double).
    """
    t0 = time.perf_counter()
    want_dd = precision in ("dd106", "fp128")
    b = _to_np_f64(rhs)
    ny, nx = b.shape
    kf = np.ones((ny, nx), dtype=np.float64) if kappa_field is None else _to_np_f64(kappa_field)

    kx = np.empty((ny, nx + 1), dtype=np.float64)
    kx[:, 0] = kf[:, 0]
    kx[:, -1] = kf[:, -1]
    kx[:, 1:-1] = 2.0 * kf[:, :-1] * kf[:, 1:] / (kf[:, :-1] + kf[:, 1:])

    ky = np.empty((ny + 1, nx), dtype=np.float64)
    ky[0, :] = kf[0, :]
    ky[-1, :] = kf[-1, :]
    ky[1:-1, :] = 2.0 * kf[:-1, :] * kf[1:, :] / (kf[:-1, :] + kf[1:, :])

    diag = diag_shift + kx[:, :-1] + kx[:, 1:] + ky[:-1, :] + ky[1:, :]
    norm_A_inf = float(np.max(2.0 * diag - diag_shift))
    norm_b_f64 = float(np.linalg.norm(b)) + 1e-300

    # Independent DD106 residual evaluator so all methods are scored on an identical high-prec yardstick
    def _eval_independent_dd_res(u_in: Union["np.ndarray", DoubleDouble]) -> Tuple[float, float]:
        u_dd = u_in if isinstance(u_in, DoubleDouble) else DoubleDouble.from_array(u_in)
        tr_dd = DoubleDouble.from_array(b) - _apply_2d_variable_poisson_stencil_dd(u_dd, kx, ky, diag_shift)
        tr_nrm = math.sqrt(max(_dot_dd(tr_dd, tr_dd)[0], 0.0))
        u_nrm = float(np.linalg.norm(u_dd.to_float64()))
        return tr_nrm / norm_b_f64, tr_nrm / (norm_A_inf * u_nrm + norm_b_f64)

    if simulate_fp32_downcast:
        b_w = b.astype(np.float32)
        kx_w = kx.astype(np.float32)
        ky_w = ky.astype(np.float32)
        inv_d = (1.0 / diag).astype(np.float32)
        u = np.zeros_like(b_w, dtype=np.float32)
        r = b_w.copy()
        norm_b = float(np.sqrt(np.sum(b_w * b_w, dtype=np.float32))) + 1e-30
        z = r * inv_d if use_pow2_equilibration else r.copy()
        p = z.copy()
        rz_old = float(np.sum(r * z, dtype=np.float32))
        rel_res = 1.0
        iters = 0
        for it in range(max_iters):
            iters = it + 1
            Ap = _apply_2d_variable_poisson_stencil_np(p, kx_w, ky_w, np.float32(diag_shift), stencil_form=stencil_form).astype(np.float32)
            pAp = float(np.sum(p * Ap, dtype=np.float32))
            if pAp <= 0.0:
                break
            alpha = np.float32(rz_old / pAp)
            u = u + alpha * p
            r = r - alpha * Ap
            rel_res = float(np.sqrt(max(float(np.sum(r * r, dtype=np.float32)), 0.0))) / norm_b
            if rel_res <= tol:
                break
            z = r * inv_d if use_pow2_equilibration else r.copy()
            rz_new = float(np.sum(r * z, dtype=np.float32))
            beta = np.float32(rz_new / max(rz_old, 1e-30))
            p = z + beta * p
            rz_old = rz_new
        u_out = u.astype(np.float64)
        true_rel, bwd_err = _eval_independent_dd_res(u_out)
        return {
            "u": u_out,
            "converged": true_rel <= tol,
            "iterations": iters,
            "reported_rel_residual": rel_res,
            "true_dd_rel_residual": true_rel,
            "true_fp64_rel_residual": true_rel,
            "backward_error": bwd_err,
            "stencil_form": stencil_form,
            "unknowns": ny * nx,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    e_half = np.rint(0.5 * np.log2(np.maximum(diag, 1e-300))).astype(np.int32) if use_pow2_equilibration else np.zeros((ny, nx), dtype=np.int32)

    if want_dd:
        b_dd = DoubleDouble.from_array(b)
        b_eq = b_dd.scale_pow2(-e_half)
        u_eq = DoubleDouble.from_array(np.zeros((ny, nx), dtype=np.float64))
        r_dd = DoubleDouble(b_eq.hi.copy(), b_eq.lo.copy())
        p_dd = DoubleDouble(b_eq.hi.copy(), b_eq.lo.copy())
        rr_old = _dot_dd(r_dd, r_dd)
        norm_b_eq = math.sqrt(max(rr_old[0], 1e-300))
        rel_res = 1.0
        iters = 0
        for it in range(max_iters):
            iters = it + 1
            Ap_dd = _apply_2d_variable_poisson_stencil_dd(p_dd.scale_pow2(-e_half), kx, ky, diag_shift).scale_pow2(-e_half)
            pAp = _dot_dd(p_dd, Ap_dd)
            if pAp[0] <= 0.0:
                break
            alpha = _dd_scalar_div(rr_old, pAp)
            a_dd = DoubleDouble(np.full((ny, nx), alpha[0]), np.full((ny, nx), alpha[1]))
            u_eq = u_eq + (a_dd * p_dd)
            r_dd = r_dd - (a_dd * Ap_dd)
            rr_new = _dot_dd(r_dd, r_dd)
            rel_res = math.sqrt(max(rr_new[0], 0.0)) / norm_b_eq
            if rel_res <= tol * 0.25:
                u_cur = u_eq.scale_pow2(-e_half)
                true_rel, bwd_err = _eval_independent_dd_res(u_cur)
                if true_rel <= tol:
                    return {
                        "u": u_cur.to_float64(),
                        "u_dd": u_cur,
                        "converged": True,
                        "iterations": iters,
                        "reported_rel_residual": rel_res,
                        "true_dd_rel_residual": true_rel,
                        "true_fp64_rel_residual": true_rel,
                        "backward_error": bwd_err,
                        "precision": "dd106",
                        "stencil_form": "dd106_expanded",
                        "unknowns": ny * nx,
                        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                    }
            beta = _dd_scalar_div(rr_new, rr_old)
            b_sc = DoubleDouble(np.full((ny, nx), beta[0]), np.full((ny, nx), beta[1]))
            p_dd = r_dd + (b_sc * p_dd)
            rr_old = rr_new

        u_cur = u_eq.scale_pow2(-e_half)
        true_rel, bwd_err = _eval_independent_dd_res(u_cur)
        return {
            "u": u_cur.to_float64(),
            "u_dd": u_cur,
            "converged": true_rel <= tol,
            "iterations": iters,
            "reported_rel_residual": rel_res,
            "true_dd_rel_residual": true_rel,
            "true_fp64_rel_residual": true_rel,
            "backward_error": bwd_err,
            "precision": "dd106",
            "stencil_form": "dd106_expanded",
            "unknowns": ny * nx,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    def _apply_eq(v_eq: "np.ndarray") -> "np.ndarray":
        v_orig = np.ldexp(v_eq, -e_half)
        Av = _apply_2d_variable_poisson_stencil_np(v_orig, kx, ky, diag_shift, stencil_form=stencil_form)
        return np.ldexp(Av, -e_half)

    def _dot(a_arr: "np.ndarray", b_arr: "np.ndarray") -> float:
        return exact_int64_dot(a_arr, b_arr) if exact_dot else float(np.sum(a_arr * b_arr))

    b_eq = np.ldexp(b, -e_half)
    norm_b_eq = math.sqrt(max(_dot(b_eq, b_eq), 1e-300))

    u_eq = np.zeros((ny, nx), dtype=np.float64)
    r = b_eq.copy()
    p = r.copy()
    rr_old = _dot(r, r)
    rel_res = 1.0
    iters = 0
    refreshes = 0

    for it in range(max_iters):
        iters = it + 1
        Ap = _apply_eq(p)
        pAp = _dot(p, Ap)
        if pAp <= 0.0:
            break
        alpha = rr_old / pAp
        u_eq = u_eq + alpha * p
        r = r - alpha * Ap
        rr_new = _dot(r, r)
        rel_res = math.sqrt(max(rr_new, 0.0)) / norm_b_eq

        if rel_res <= tol:
            u_cur = np.ldexp(u_eq, -e_half)
            true_rel, bwd_err = _eval_independent_dd_res(u_cur)
            if true_rel <= tol or bwd_err <= 1e-14:
                return {
                    "u": u_cur,
                    "converged": (true_rel <= tol) or (bwd_err <= 1e-14),
                    "iterations": iters,
                    "residual_refreshes": refreshes,
                    "reported_rel_residual": rel_res,
                    "true_dd_rel_residual": true_rel,
                    "true_fp64_rel_residual": true_rel,
                    "backward_error": bwd_err,
                    "precision": "fp64",
                    "stencil_form": stencil_form,
                    "unknowns": ny * nx,
                    "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                }
            true_r_orig = b - _apply_2d_variable_poisson_stencil_np(u_cur, kx, ky, diag_shift, stencil_form=stencil_form)
            r = np.ldexp(true_r_orig, -e_half)
            p = r.copy()
            rr_old = _dot(r, r)
            refreshes += 1
            continue

        beta = rr_new / max(rr_old, 1e-300)
        p = r + beta * p
        rr_old = rr_new

    u_out = np.ldexp(u_eq, -e_half)
    true_rel, bwd_err = _eval_independent_dd_res(u_out)
    return {
        "u": u_out,
        "converged": (true_rel <= tol) or (bwd_err <= 1e-14),
        "iterations": iters,
        "residual_refreshes": refreshes,
        "reported_rel_residual": rel_res,
        "true_dd_rel_residual": true_rel,
        "true_fp64_rel_residual": true_rel,
        "backward_error": bwd_err,
        "precision": "fp64",
        "stencil_form": stencil_form,
        "unknowns": ny * nx,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


def solve_heat_2d_crank_nicolson(
    u0: Any,
    kappa_field: Optional[Any] = None,
    dt: float = 0.01,
    n_steps: int = 10,
    tol: float = 1e-13,
    exact_dot: bool = True,
    simulate_fp32_downcast: bool = False,
) -> Dict[str, Any]:
    """Implicit 2nd-order Crank-Nicolson 2D thermal diffusion integrator."""
    t0 = time.perf_counter()
    u = _to_np_f64(u0).copy()
    ny, nx = u.shape
    kf = np.ones((ny, nx), dtype=np.float64) if kappa_field is None else _to_np_f64(kappa_field)
    scaled_kf = (0.5 * dt) * kf

    kx = np.empty((ny, nx + 1), dtype=np.float64)
    kx[:, 0] = scaled_kf[:, 0]
    kx[:, -1] = scaled_kf[:, -1]
    kx[:, 1:-1] = 2.0 * scaled_kf[:, :-1] * scaled_kf[:, 1:] / (scaled_kf[:, :-1] + scaled_kf[:, 1:])
    ky = np.empty((ny + 1, nx), dtype=np.float64)
    ky[0, :] = scaled_kf[0, :]
    ky[-1, :] = scaled_kf[-1, :]
    ky[1:-1, :] = 2.0 * scaled_kf[:-1, :] * scaled_kf[1:, :] / (scaled_kf[:-1, :] + scaled_kf[1:, :])

    total_pcg_iters = 0
    max_step_res = 0.0
    energy_trace: List[float] = [0.5 * exact_int64_dot(u, u)]

    for _ in range(n_steps):
        Lu = _apply_2d_variable_poisson_stencil_np(u, kx, ky, diag_shift=0.0)
        rhs = u - Lu
        res = solve_poisson_2d_pcg(
            rhs=rhs,
            kappa_field=scaled_kf,
            diag_shift=1.0,
            tol=tol,
            max_iters=1000,
            use_pow2_equilibration=True,
            exact_dot=exact_dot,
            simulate_fp32_downcast=simulate_fp32_downcast,
        )
        u = res["u"]
        total_pcg_iters += int(res["iterations"])
        max_step_res = max(max_step_res, float(res["true_dd_rel_residual"]))
        energy_trace.append(0.5 * exact_int64_dot(u, u))

    return {
        "u_final": u,
        "n_steps": n_steps,
        "total_pcg_iters": total_pcg_iters,
        "max_step_fp64_residual": max_step_res,
        "energy_trace": energy_trace,
        "energy_monotone_nonincreasing": all(
            energy_trace[i + 1] <= energy_trace[i] + 1e-14 for i in range(len(energy_trace) - 1)
        ),
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


# ---------------------------------------------------------------------------
# Workload 3: Dense Scientific Symmetric Eigensolver (Block Subspace Iteration)
# ---------------------------------------------------------------------------

def _exact_mgs_orthonormalize(V: "np.ndarray") -> "np.ndarray":
    """Two-pass Modified Gram-Schmidt with 54-bit exact ``int64`` dot products."""
    Q = V.copy()
    k = Q.shape[1]
    for j in range(k):
        for _ in range(2):
            for i in range(j):
                hij = exact_int64_dot(Q[:, i], Q[:, j])
                Q[:, j] -= hij * Q[:, i]
        nrm = math.sqrt(max(exact_int64_dot(Q[:, j], Q[:, j]), 1e-300))
        Q[:, j] /= nrm
    return Q


def eigsh_subspace(
    A: Any,
    k: int = 4,
    p_oversample: int = 4,
    engine: Optional[AllInt4Engine] = None,
    n_slices: int = 16,
    bits: int = 4,
    max_iters: int = 80,
    tol: float = 1e-13,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Compute the ``k`` largest-magnitude eigenpairs of symmetric ``A [N, N]`` via
    Block Subspace Iteration + Rayleigh-Ritz powered by ``AllInt4Engine``.
    """
    t0 = time.perf_counter()
    eng = engine or AllInt4Engine()
    A64 = _to_np_f64(A)
    n = A64.shape[0]
    m = min(n, k + p_oversample)
    norm_A = float(np.linalg.norm(A64))

    rng = np.random.default_rng(seed)
    Q = _exact_mgs_orthonormalize(rng.standard_normal((n, m), dtype=np.float64))

    use_torch = (
        torch is not None
        and eng.device is not None
        and eng.profile.int_mm_backend not in ("numpy_int64", "python_int")
    )
    if use_torch and eng.profile.supports_dev_i64_bitops:
        A_bits = torch.from_numpy(np.ascontiguousarray(A64, dtype=np.float64).view(np.int64)).to(device=eng.device, dtype=torch.int64)
        sa_dev, sca, ea, _ = encode_ieee754_i64_torch(A_bits, n_slices=n_slices, bits=bits)
    else:
        sa_np, sca, ea = encode_positional_slices_np(A64, n_slices=n_slices, bits=bits, scale_mode="pow2")
        sa_dev = [torch.from_numpy(s).to(device=eng.device, dtype=torch.int8) for s in sa_np] if use_torch else sa_np

    def _exact_block_matmul(X_blk: "np.ndarray") -> "np.ndarray":
        sx_np, scx, ex = encode_positional_slices_np(
            np.ascontiguousarray(X_blk.T), n_slices=n_slices, bits=bits, scale_mode="pow2"
        )
        if use_torch:
            if eng.profile.int_mm_backend == "torch_int_mm_colb":
                sx_dev: Any = [torch.from_numpy(s).to(device=eng.device, dtype=torch.int8).t() for s in sx_np]
            else:
                sx_dev = [
                    torch.from_numpy(np.ascontiguousarray(s.T)).to(device=eng.device, dtype=torch.int8)
                    for s in sx_np
                ]
        else:
            sx_dev = [np.ascontiguousarray(s.T) for s in sx_np]
        limbs_host, _, _ = eng._execute_sliced_int64_limbs(
            sa_dev, sx_dev, M=n, N=m, K=n, n_slices=n_slices, bits=bits, rule="lt", use_torch=use_torch
        )
        return reconstruct_limbs_to_dd(
            limbs_host, bits=bits, scale_a=sca, scale_b=scx, exp_a=ea, exp_b=ex
        ).to_float64()

    eigvals = np.zeros(k, dtype=np.float64)
    eigvecs = Q[:, :k].copy()
    rel_res = 1.0
    iters_done = 0
    converged = False

    for it in range(max_iters):
        iters_done = it + 1
        Y = _exact_block_matmul(Q)
        H = np.zeros((m, m), dtype=np.float64)
        for i in range(m):
            for j in range(i, m):
                val = exact_int64_dot(Q[:, i], Y[:, j])
                H[i, j] = val
                H[j, i] = val
        w, U = np.linalg.eigh(H)
        order = np.argsort(np.abs(w))[::-1]
        w = w[order]
        U = U[:, order]

        V_ritz = Q @ U[:, :k]
        AV_ritz = Y @ U[:, :k]
        res_mat = AV_ritz - V_ritz * w[:k].reshape(1, k)
        rel_res = float(np.linalg.norm(res_mat) / max(norm_A, 1e-300))

        eigvals = w[:k]
        eigvecs = V_ritz
        if rel_res <= tol:
            converged = True
            break
        Q = _exact_mgs_orthonormalize(Y)

    # Canonicalize eigenvector signs (largest-magnitude entry positive) for deterministic hashing
    for j in range(k):
        idx_max = int(np.argmax(np.abs(eigvecs[:, j])))
        if eigvecs[idx_max, j] < 0.0:
            eigvecs[:, j] = -eigvecs[:, j]

    ortho_err = float(np.linalg.norm(eigvecs.T @ eigvecs - np.eye(k)))
    return {
        "eigenvalues": eigvals,
        "eigenvectors": eigvecs,
        "converged": converged,
        "iterations": iters_done,
        "rel_residual": rel_res,
        "orthogonality_error": ortho_err,
        "backend": eng.profile.int_mm_backend,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


# ---------------------------------------------------------------------------
# Workload 4: Bit-Reproducible Chaotic Symplectic N-Body Integration
# ---------------------------------------------------------------------------

def _nbody_accel_exact_int64(
    pos: "np.ndarray",
    mass: "np.ndarray",
    softening: float = 1e-2,
    G: float = 1.0,
) -> Tuple["np.ndarray", float]:
    """
    Pairwise gravitational accelerations and potential energy using deterministic
    3 x 18-bit (54-bit) ``int64`` fixed-point super-accumulation.
    """
    N = pos.shape[0]
    dx = pos[None, :, 0] - pos[:, None, 0]
    dy = pos[None, :, 1] - pos[:, None, 1]
    dz = pos[None, :, 2] - pos[:, None, 2]
    r2 = dx * dx + dy * dy + dz * dz + softening * softening
    inv_r = 1.0 / np.sqrt(r2)
    inv_r3 = inv_r * inv_r * inv_r
    np.fill_diagonal(inv_r, 0.0)
    np.fill_diagonal(inv_r3, 0.0)

    w_force = (G * mass[None, :]) * inv_r3
    fx = w_force * dx
    fy = w_force * dy
    fz = w_force * dz

    acc = np.zeros((N, 3), dtype=np.float64)
    s18 = float(1 << 18)
    for dim, f_mat in enumerate((fx, fy, fz)):
        fmax = float(np.max(np.abs(f_mat)))
        if fmax == 0.0:
            continue
        _, ef = math.frexp(fmax)
        fn = np.ldexp(f_mat, -ef)
        f0 = np.trunc(fn * s18).astype(np.int64)
        rf1 = fn * s18 - f0.astype(np.float64)
        f1 = np.trunc(rf1 * s18).astype(np.int64)
        f2 = np.rint((rf1 * s18 - f1.astype(np.float64)) * s18).astype(np.int64)
        sum0 = np.sum(f0, axis=1, dtype=np.int64)
        sum1 = np.sum(f1, axis=1, dtype=np.int64)
        sum2 = np.sum(f2, axis=1, dtype=np.int64)
        dd_tot = (
            DoubleDouble.from_int64(sum0).scale_pow2(ef - 18)
            + DoubleDouble.from_int64(sum1).scale_pow2(ef - 36)
            + DoubleDouble.from_int64(sum2).scale_pow2(ef - 54)
        )
        acc[:, dim] = dd_tot.to_float64()

    pot_mat = -0.5 * G * (mass[:, None] * mass[None, :]) * inv_r
    pmax = float(np.max(np.abs(pot_mat)))
    if pmax == 0.0:
        pot_e = 0.0
    else:
        _, ep = math.frexp(pmax)
        pn = np.ldexp(pot_mat, -ep).reshape(-1)
        p0 = np.trunc(pn * s18).astype(np.int64)
        rp1 = pn * s18 - p0.astype(np.float64)
        p1 = np.trunc(rp1 * s18).astype(np.int64)
        p2 = np.rint((rp1 * s18 - p1.astype(np.float64)) * s18).astype(np.int64)
        t0 = int(np.sum(p0, dtype=np.int64))
        t1 = int(np.sum(p1, dtype=np.int64))
        t2 = int(np.sum(p2, dtype=np.int64))
        tot = (t0 << 36) + (t1 << 18) + t2
        se = ep - 54
        pot_e = float(Fraction(tot, 1) * (Fraction(1 << se, 1) if se >= 0 else Fraction(1, 1 << (-se))))
    return acc, pot_e


def nbody_symplectic_integrate(
    pos0: Any,
    vel0: Any,
    mass: Any,
    dt: float = 1e-3,
    n_steps: int = 100,
    softening: float = 1e-2,
    G: float = 1.0,
    integrator: str = "yoshida4",
) -> Dict[str, Any]:
    """Bit-reproducible symplectic gravitational N-body integrator (Verlet / Yoshida-4)."""
    t0 = time.perf_counter()
    pos = _to_np_f64(pos0).copy()
    vel = _to_np_f64(vel0).copy()
    m = _to_np_f64(mass).reshape(-1)

    def _total_energy(p_arr: "np.ndarray", v_arr: "np.ndarray", pot_e: float) -> float:
        kin = 0.5 * exact_int64_dot(m, np.sum(v_arr * v_arr, axis=1))
        return kin + pot_e

    def _lin_momentum(v_arr: "np.ndarray") -> "np.ndarray":
        return np.array([exact_int64_dot(m, v_arr[:, d]) for d in range(3)], dtype=np.float64)

    acc, pot0 = _nbody_accel_exact_int64(pos, m, softening=softening, G=G)
    E0 = _total_energy(pos, vel, pot0)
    P0 = _lin_momentum(vel)
    max_rel_dE = 0.0
    max_dP = 0.0

    if integrator == "verlet":
        for _ in range(n_steps):
            vel = vel + (0.5 * dt) * acc
            pos = pos + dt * vel
            acc, pot = _nbody_accel_exact_int64(pos, m, softening=softening, G=G)
            vel = vel + (0.5 * dt) * acc
            E_now = _total_energy(pos, vel, pot)
            max_rel_dE = max(max_rel_dE, abs(E_now - E0) / max(abs(E0), 1e-30))
            max_dP = max(max_dP, float(np.linalg.norm(_lin_momentum(vel) - P0)))
    elif integrator == "yoshida4":
        cbrt2 = 2.0 ** (1.0 / 3.0)
        w1 = 1.0 / (2.0 - cbrt2)
        w0 = -cbrt2 * w1
        c_coeffs = (0.5 * w1, 0.5 * (w0 + w1), 0.5 * (w0 + w1), 0.5 * w1)
        d_coeffs = (w1, w0, w1)
        for _ in range(n_steps):
            pos = pos + (c_coeffs[0] * dt) * vel
            acc, _ = _nbody_accel_exact_int64(pos, m, softening=softening, G=G)
            vel = vel + (d_coeffs[0] * dt) * acc
            pos = pos + (c_coeffs[1] * dt) * vel
            acc, _ = _nbody_accel_exact_int64(pos, m, softening=softening, G=G)
            vel = vel + (d_coeffs[1] * dt) * acc
            pos = pos + (c_coeffs[2] * dt) * vel
            acc, _ = _nbody_accel_exact_int64(pos, m, softening=softening, G=G)
            vel = vel + (d_coeffs[2] * dt) * acc
            pos = pos + (c_coeffs[3] * dt) * vel
            acc, pot = _nbody_accel_exact_int64(pos, m, softening=softening, G=G)
            E_now = _total_energy(pos, vel, pot)
            max_rel_dE = max(max_rel_dE, abs(E_now - E0) / max(abs(E0), 1e-30))
            max_dP = max(max_dP, float(np.linalg.norm(_lin_momentum(vel) - P0)))
    else:
        raise ValueError(f"Unknown integrator: {integrator}")

    pos_clean = np.ascontiguousarray(np.where(pos == 0.0, 0.0, pos), dtype="<f8")
    vel_clean = np.ascontiguousarray(np.where(vel == 0.0, 0.0, vel), dtype="<f8")
    state_sha256 = hashlib.sha256(pos_clean.tobytes() + vel_clean.tobytes()).hexdigest()

    return {
        "pos": pos,
        "vel": vel,
        "E0": E0,
        "max_rel_energy_drift": max_rel_dE,
        "max_momentum_drift": max_dP,
        "integrator": integrator,
        "n_bodies": int(pos.shape[0]),
        "n_steps": n_steps,
        "state_sha256": state_sha256,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


# ---------------------------------------------------------------------------
# Pure-Python Zero-Dependency Fallback & Built-in Self-Test
# ---------------------------------------------------------------------------

def _pure_python_self_test() -> Dict[str, Any]:
    """Minimal zero-dependency verification using exact rational Fraction reference."""
    import random
    rng = random.Random(2026)
    n = 8
    A = [[rng.gauss(0.0, 1.0) / math.sqrt(n) for _ in range(n)] for _ in range(n)]
    B = [[rng.gauss(0.0, 1.0) / math.sqrt(n) for _ in range(n)] for _ in range(n)]

    def _enc_py(mat: List[List[float]], s_cnt: int = 18) -> Tuple[List[List[List[int]]], List[int]]:
        m_r, k_c = len(mat), len(mat[0])
        exps: List[int] = []
        slices = [[[0] * k_c for _ in range(m_r)] for _ in range(s_cnt)]
        for i in range(m_r):
            amax = max(abs(v) for v in mat[i])
            ei = 0 if amax == 0.0 else int(math.ceil(math.log2(amax / 6.0)))
            exps.append(ei)
            for j in range(k_c):
                val_norm = math.ldexp(mat[i][j], -ei)
                q = int(round(math.ldexp(val_norm, 4 * (s_cnt - 1))))
                for s in range(s_cnt - 1, -1, -1):
                    d = ((q + 8) & 15) - 8
                    slices[s][i][j] = d
                    q = (q - d) >> 4
        return slices, exps

    sa, ea = _enc_py(A, 18)
    sb, eb = _enc_py(B, 18)
    mismatches = 0
    for i in range(n):
        for j in range(n):
            acc_int = 0
            for d in range(18):
                acc_int <<= 4
                for a_s, b_s in slice_pairs_for_diagonal(d, 18, rule="lt"):
                    for k in range(n):
                        acc_int += sa[a_s][i][k] * sb[b_s][j][k]
            approx = math.ldexp(float(acc_int), ea[i] + eb[j] - 4 * 17)
            exact = float(sum(Fraction(A[i][k]) * Fraction(B[j][k]) for k in range(n)))
            if approx != exact:
                mismatches += 1
    return {
        "status": "PASS" if mismatches == 0 else "FAIL",
        "mode": "pure_python_fallback",
        "gemm_i4_bit_mismatches_8x8": mismatches,
    }


def self_test() -> Dict[str, Any]:
    """Run deterministic self-verification across all core capabilities + adversarial tests."""
    if np is None:
        return _pure_python_self_test()

    eng = AllInt4Engine(device="numpy")
    rng = np.random.default_rng(2026)

    # 1. Exact rational-verified GEMM + certified midpoint fallback (adversarial counterexample!)
    A = rng.standard_normal((32, 32), dtype=np.float64) / math.sqrt(32)
    B = rng.standard_normal((32, 32), dtype=np.float64) / math.sqrt(32)
    C_rat = np.zeros((8, 8), dtype=np.float64)
    for i in range(8):
        for j in range(8):
            C_rat[i, j] = _exact_rational_dot(A[i], B[j])

    C_fp64 = eng.matmul(A, B, n_slices=18, bits=4, rule="lt", scale_mode="pow2", precision="fp64")
    C_i8_cert, st_cert = eng.matmul(A, B, n_slices=12, bits=7, rule="lt", scale_mode="pow2", precision="fp64", certified_exact=True, return_stats=True)
    C_dd106 = eng.matmul(A, B, n_slices=16, bits=7, rule="full", scale_mode="pow2", precision="dd106")

    bit_diffs_i4 = ieee754_bit_mismatches(C_fp64[:8, :8], C_rat)
    bit_diffs_i8_cert = ieee754_bit_mismatches(C_i8_cert[:8, :8], C_rat)

    # Adversarial midpoint counterexample (M=N=16, K=512, b=7, S=12, x=1+2^-42, y=1+2^-11+2^-42)
    A_adv = np.full((16, 512), 1.0 + 2.0 ** -42, dtype=np.float64)
    B_adv = np.full((16, 512), 1.0 + 2.0 ** -11 + 2.0 ** -42, dtype=np.float64)
    C_adv_uncert = eng.matmul(A_adv, B_adv, n_slices=12, bits=7, rule="lt", certified_exact=False)
    C_adv_cert, st_adv = eng.matmul(A_adv, B_adv, n_slices=12, bits=7, rule="lt", certified_exact=True, return_stats=True)
    exact_adv = float(Fraction(512) * (1 + Fraction(1, 2 ** 42)) * (1 + Fraction(1, 2 ** 11) + Fraction(1, 2 ** 42)))
    adv_uncert_diffs = ieee754_bit_mismatches(C_adv_uncert, np.full((16, 16), exact_adv))
    adv_cert_diffs = ieee754_bit_mismatches(C_adv_cert, np.full((16, 16), exact_adv))

    dd106_max_err = 0.0
    for i in range(8):
        for j in range(8):
            ex_f = sum(Fraction(float(A[i, k])) * Fraction(float(B[j, k])) for k in range(32))
            ap_f = Fraction(float(C_dd106.hi[i, j])) + Fraction(float(C_dd106.lo[i, j]))
            dd106_max_err = max(dd106_max_err, abs(float(ex_f - ap_f)))

    # 2. 53-bit significand exact_int64_dot check (1.0 vs 1.0 + 2^-52)
    d_one = exact_int64_dot(np.array([1.0]), np.array([1.0]))
    d_ulp = exact_int64_dot(np.array([1.0]), np.array([1.0 + 2.0 ** -52]))
    dot_53bit_ok = (d_one == 1.0) and (d_ulp == 1.0 + 2.0 ** -52)

    # 3. Ruiz + Guard-Sliced IR
    n = 32
    Q1, _ = np.linalg.qr(rng.standard_normal((n, n)))
    Q2, _ = np.linalg.qr(rng.standard_normal((n, n)))
    sv = np.geomspace(1.0, 1e-6, n)
    A_ill = (Q1 * sv) @ Q2.T
    er_true = rng.integers(-20, 21, size=n).astype(np.int32)
    ec_true = rng.integers(-20, 21, size=n).astype(np.int32)
    A_scaled = np.ldexp(np.ldexp(A_ill, er_true[:, None]), ec_true[None, :])
    y_true = rng.standard_normal(n)
    x_true = np.ldexp(y_true, -ec_true)
    b_vec = np.ldexp(A_ill @ y_true, er_true)
    ir_res = solve_linear_ir(A_scaled, b_vec, engine=eng, equilibrate=True, s_out=16, bits=4, tol=1e-14)
    ir_fwd_err = float(np.linalg.norm((ir_res["x"] - x_true) * np.ldexp(1.0, ec_true)) / np.linalg.norm(y_true))

    # 4. 2D Heterogeneous Poisson (DD106 + Flux control) + Heat
    ny, nx = 24, 24
    kf = np.ones((ny, nx), dtype=np.float64)
    kf[6:18, 6:18] = 1e6
    rhs_pde = rng.standard_normal((ny, nx))
    pde_res = solve_poisson_2d_pcg(rhs_pde, kappa_field=kf, tol=1e-14, max_iters=600, precision="dd106")
    heat_res = solve_heat_2d_crank_nicolson(rng.standard_normal((16, 16)), dt=0.05, n_steps=5, tol=1e-13)

    # 5. Dense Symmetric Eigensolver
    M_sym = rng.standard_normal((32, 32))
    M_sym = 0.5 * (M_sym + M_sym.T)
    eig_res = eigsh_subspace(M_sym, k=4, p_oversample=4, engine=eng, n_slices=16, bits=4, max_iters=120, tol=1e-13)

    # 6. Symplectic N-body Yoshida-4 bit-reproducibility
    pos0 = rng.standard_normal((16, 3))
    vel0 = 0.1 * rng.standard_normal((16, 3))
    mass = rng.uniform(0.5, 2.0, size=16)
    nb1 = nbody_symplectic_integrate(pos0, vel0, mass, dt=1e-3, n_steps=20, integrator="yoshida4")
    perm = rng.permutation(16)
    inv_perm = np.argsort(perm)
    nb2 = nbody_symplectic_integrate(pos0[perm], vel0[perm], mass[perm], dt=1e-3, n_steps=20, integrator="yoshida4")
    nb_perm_bit_diffs = ieee754_bit_mismatches(nb1["pos"], nb2["pos"][inv_perm])

    ok = (
        bit_diffs_i4 == 0
        and bit_diffs_i8_cert == 0
        and adv_uncert_diffs == 256
        and adv_cert_diffs == 0
        and dd106_max_err < 1e-29
        and dot_53bit_ok
        and ir_res["converged"]
        and ir_res["final_orig_fp64_rel_residual"] < 1e-14
        and ir_fwd_err < 1e-8
        and pde_res["converged"]
        and pde_res["true_dd_rel_residual"] <= 1e-14
        and heat_res["energy_monotone_nonincreasing"]
        and eig_res["converged"]
        and eig_res["rel_residual"] < 1e-12
        and eig_res["orthogonality_error"] < 1e-14
        and nb_perm_bit_diffs == 0
        and nb1["max_rel_energy_drift"] < 1e-8
    )

    return {
        "status": "PASS" if ok else "FAIL",
        "gemm_i4_bit_mismatches_8x8": bit_diffs_i4,
        "gemm_i8_cert_bit_mismatches_8x8": bit_diffs_i8_cert,
        "adversarial_midpoint_uncert_diffs": adv_uncert_diffs,
        "adversarial_midpoint_cert_diffs": adv_cert_diffs,
        "adversarial_midpoint_fallbacks": st_adv["ambiguous_fallback_count"],
        "gemm_dd106_max_abs_err": dd106_max_err,
        "dot_53bit_exact": dot_53bit_ok,
        "ir_converged": ir_res["converged"],
        "ir_orig_rel_res": ir_res["final_orig_fp64_rel_residual"],
        "ir_scaled_fwd_err": ir_fwd_err,
        "pde_dd106_rel_res": pde_res["true_dd_rel_residual"],
        "heat_monotone": heat_res["energy_monotone_nonincreasing"],
        "eig_rel_res": eig_res["rel_residual"],
        "eig_ortho_err": eig_res["orthogonality_error"],
        "nbody_perm_bit_diffs": nb_perm_bit_diffs,
        "nbody_max_rel_energy_drift": nb1["max_rel_energy_drift"],
    }


if __name__ == "__main__":
    import json
    print(json.dumps(self_test(), indent=2))
