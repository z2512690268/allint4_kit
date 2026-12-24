"""[AllINT4 Kit] Built-in Zero-Dependency PyTorch TorchDispatchMode ATen Hard Isolation Sandbox."""
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

_NATIVE_F_SDPA = F.scaled_dot_product_attention


def _add_all_overloads(op_set: set, pkt_set: set, op_name: str):
    pkt = getattr(torch.ops.aten, op_name, None)
    if pkt is None:
        return
    pkt_set.add(pkt)
    try:
        ovs = list(pkt.overloads())
    except Exception:
        ovs = ["default", "out"]
    for ov in ovs:
        op = getattr(pkt, ov, None)
        if op is not None:
            op_set.add(op)


_BANNED_FLOAT_GEMMS = set()
_BANNED_FLOAT_GEMM_PACKETS = set()
for _gemm_name in (
    "mm",
    "bmm",
    "addmm",
    "addmm_",
    "baddbmm",
    "baddbmm_",
    "addbmm",
    "addbmm_",
    "_addmm_activation",
    "_scaled_mm",
    "_grouped_mm",
    "_scaled_grouped_mm",
    "_sparse_addmm",
    "_sparse_mm",
    "_sparse_mm_reduce_impl",
    "_sparse_sparse_matmul",
    "sparse_sampled_addmm",
    "smm",
    "hspmm",
    "sspaddmm",
    "_cslt_sparse_mm",
    "_cslt_sparse_mm_search",
    "_sparse_semi_structured_addmm",
    "_sparse_semi_structured_linear",
    "_sparse_semi_structured_mm",
    "_weight_int4pack_mm",
    "_weight_int4pack_mm_for_cpu",
    "_weight_int4pack_mm_with_scales_and_zeros",
    "_weight_int8pack_mm",
    "_dyn_quant_matmul_4bit",
    "matmul",
    "linalg_matmul",
    "chain_matmul",
    "linear",
    "mv",
    "addmv",
    "addmv_",
    "addr",
    "addr_",
    "dot",
    "vdot",
):
    _add_all_overloads(_BANNED_FLOAT_GEMMS, _BANNED_FLOAT_GEMM_PACKETS, _gemm_name)

_BANNED_SDPAS = set()
_BANNED_SDPA_PACKETS = set()
for _op_name in (
    "_scaled_dot_product_flash_attention",
    "_scaled_dot_product_flash_attention_for_cpu",
    "_scaled_dot_product_efficient_attention",
    "_scaled_dot_product_cudnn_attention",
    "_scaled_dot_product_attention_math_for_mps",
    "_scaled_dot_product_fused_attention_overrideable",
    "_flash_attention_forward",
    "_efficient_attention_forward",
    "scaled_dot_product_attention",
):
    _add_all_overloads(_BANNED_SDPAS, _BANNED_SDPA_PACKETS, _op_name)
for _op_name in dir(torch.ops.aten):
    if ("scaled_dot_product" in _op_name or "flash_attention" in _op_name) and (not _op_name.endswith("_backward")):
        _add_all_overloads(_BANNED_SDPAS, _BANNED_SDPA_PACKETS, _op_name)


def _iter_tensors(obj):
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, (tuple, list)):
        for x in obj:
            yield from _iter_tensors(x)
    elif isinstance(obj, dict):
        for x in obj.values():
            yield from _iter_tensors(x)


_BANNED_FLOAT_NONLINEARS = set()
_BANNED_FLOAT_NONLINEAR_PACKETS = set()
for _op_name in (
    "softmax",
    "_softmax",
    "_safe_softmax",
    "log_softmax",
    "_log_softmax",
    "exp",
    "exp2",
    "sqrt",
    "rsqrt",
    "silu",
    "sigmoid",
    "gelu",
    "tanh",
    "native_layer_norm",
    "layer_norm",
    "rms_norm",
    "_fused_rms_norm",
):
    _add_all_overloads(_BANNED_FLOAT_NONLINEARS, _BANNED_FLOAT_NONLINEAR_PACKETS, _op_name)


class AllINT4Sandbox(TorchDispatchMode):
    """Hard-blocks any floating-point GEMM or native float SDPA (and optionally ALL float nonlinear ops)."""
    def __init__(self, strict: bool = True, block_float_nonlinear: bool = False):
        super().__init__()
        self.strict = strict
        self.block_float_nonlinear = block_float_nonlinear
        self.banned_aten_float_gemm_calls = 0
        self.banned_aten_sdpa_calls = 0
        self.banned_aten_float_nonlinear_calls = 0
        self.int_gemm_calls = 0
        self._orig_f_sdpa = None
        self._hooked_f_sdpa = False

    def __enter__(self):
        super().__enter__()
        if F.scaled_dot_product_attention is _NATIVE_F_SDPA:
            self._orig_f_sdpa = F.scaled_dot_product_attention
            self._hooked_f_sdpa = True
            sb = self

            def _guarded_sdpa(*args, **kwargs):
                sb.banned_aten_sdpa_calls += 1
                if sb.strict:
                    raise RuntimeError("[AllINT4Sandbox] BLOCKED float SDPA: torch.nn.functional.scaled_dot_product_attention")
                return sb._orig_f_sdpa(*args, **kwargs)

            F.scaled_dot_product_attention = _guarded_sdpa
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._hooked_f_sdpa:
            F.scaled_dot_product_attention = self._orig_f_sdpa
            self._hooked_f_sdpa = False
            self._orig_f_sdpa = None
        return super().__exit__(exc_type, exc_val, exc_tb)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        pkt = getattr(func, "overloadpacket", None)
        if func in _BANNED_SDPAS or pkt in _BANNED_SDPA_PACKETS:
            self.banned_aten_sdpa_calls += 1
            if self.strict:
                raise RuntimeError(f"[AllINT4Sandbox] BLOCKED float SDPA: {func}")
        elif func in _BANNED_FLOAT_GEMMS or pkt in _BANNED_FLOAT_GEMM_PACKETS:
            # Allow pure-integer int32/int16 matmul (CPU pure-int backend); block ANY float/complex GEMM (including .out and in-place _ overloads)!
            tensors = list(_iter_tensors(args)) + list(_iter_tensors(kwargs))
            if any(t.is_floating_point() or t.is_complex() for t in tensors):
                self.banned_aten_float_gemm_calls += 1
                if self.strict:
                    raise RuntimeError(f"[AllINT4Sandbox] BLOCKED float GEMM: {func} dtypes={[t.dtype for t in tensors]}")
            else:
                self.int_gemm_calls += 1
        elif self.block_float_nonlinear and (func in _BANNED_FLOAT_NONLINEARS or pkt in _BANNED_FLOAT_NONLINEAR_PACKETS):
            tensors = list(_iter_tensors(args)) + list(_iter_tensors(kwargs))
            if any(t.is_floating_point() or t.is_complex() for t in tensors):
                self.banned_aten_float_nonlinear_calls += 1
                if self.strict:
                    raise RuntimeError(f"[AllINT4Sandbox] BLOCKED float nonlinear op: {func} dtypes={[t.dtype for t in tensors]}")
        return func(*args, **kwargs)
