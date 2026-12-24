"""
[AllINT4 Kit v3.0] True Physical uint8 Blk32 E5M3 KV Cache (~3.3-3.5x Real Runtime HBM Reduction!).
  - Sealed complete 32-token blocks live in HBM as physical 4-bit uint8 nibbles + uint8 E5M3 scales
    (+ 4-bit second slice on protected RoPE dims [0:rope_dims]).
  - Only the active unsealed tail (<32 tokens) stays in bfloat16; the instant tail reaches >=32 tokens,
    complete 32-token blocks are sealed into physical uint8 and the bfloat16 buffer is freed immediately.
  - Zero-copy AllINT4KVProxy plugs seamlessly into Transformers 4.57 & 5.x sdpa_attention_forward
    (supports repeat_kv & causal slicing without ever materializing full-sequence BF16 KV!).
  - ZERO FP64, ZERO external paths.
"""
import contextvars as _cv
from typing import Optional
import torch

_ACTIVE_KV_VALID_MASK = _cv.ContextVar("_allint4_active_kv_valid_mask", default=None)

try:
    from transformers.cache_utils import Cache, CacheLayerMixin
except Exception:
    Cache = object
    CacheLayerMixin = object

try:
    from .backend_ops import (
        quant_scale_e5m3_ceil, encode_e5m3_u8, decode_e5m3_u8,
        pack_int4_nibbles, unpack_int4_nibbles,
    )
except ImportError:
    from backend_ops import (
        quant_scale_e5m3_ceil, encode_e5m3_u8, decode_e5m3_u8,
        pack_int4_nibbles, unpack_int4_nibbles,
    )


def _pack_u4_nibbles(u4: torch.Tensor) -> torch.Tensor:
    """Pack unsigned uint8 in [0..15] [..., D] -> physical uint8 [..., D//2] (2 nibbles/byte)."""
    u = u4.to(torch.uint8)
    return (u[..., 0::2] | (u[..., 1::2] << 4)).contiguous()


def _unpack_u4_nibbles(pk: torch.Tensor) -> torch.Tensor:
    """Unpack physical uint8 [..., D//2] -> unsigned uint8 [..., D] in [0..15]."""
    p32 = pk.to(torch.int32)
    lo = (p32 & 0x0F).to(torch.uint8)
    hi = (p32 >> 4).to(torch.uint8)
    return torch.stack([lo, hi], dim=-1).reshape(*pk.shape[:-1], pk.shape[-1] * 2).contiguous()


def _pack_s4_nibbles(s4: torch.Tensor) -> torch.Tensor:
    """Pack signed int8 in [-7..+7] [..., D] -> physical uint8 [..., D//2] (offset-8)."""
    u = (s4.to(torch.int32).clamp(-7, 7) + 8).to(torch.uint8)
    return (u[..., 0::2] | (u[..., 1::2] << 4)).contiguous()


def _unpack_s4_nibbles(pk: torch.Tensor) -> torch.Tensor:
    """Unpack physical uint8 [..., D//2] -> signed int8 [..., D] in [-7..+7]."""
    p32 = pk.to(torch.int32)
    lo = ((p32 & 0x0F) - 8).to(torch.int8)
    hi = ((p32 >> 4) - 8).to(torch.int8)
    return torch.stack([lo, hi], dim=-1).reshape(*pk.shape[:-1], pk.shape[-1] * 2).contiguous()


def compute_minmax_u4_e5m3_scale(vmin: torch.Tensor, vmax: torch.Tensor) -> torch.Tensor:
    """Canonical overflow-safe E5M3 scale for asymmetric 4-bit [0..15] quantization.

    Computes `(vmax * 0.5 - vmin * 0.5) / 7.5` in IEEE-754 FP32:
      - Exact zero (`0.0`, E5M3 code `0x00`) whenever `vmax == vmin` (zero span, incl. V=0 and V=+-2^-149).
      - Overflow-safe across full FP32 range (no `vmax - vmin` Inf overflow on extreme spans).
      - Exact IEEE-754 division by exact binary float `7.5 = 15/2` (avoids the +1 ULP upward
        bias of `* (2.0 / 15.0)` that bumped exact `24.375 / 15.0 = 1.625` to `1.75`).
      - Bit-identical to `(vmax - vmin) / 15.0` for all non-overflowing normal FP32 inputs.
    """
    vmin_f = vmin.float()
    vmax_f = vmax.float()
    zero_span = vmax_f == vmin_f
    span = (vmax_f * 0.5 - vmin_f * 0.5) / 7.5
    sc = quant_scale_e5m3_ceil(span.clamp(min=1e-8))
    return torch.where(zero_span, torch.zeros_like(sc), sc)


def _validate_rope_dims(rope_dims: int, head_dim: Optional[int] = None) -> int:
    """Validate rope_dims immediately (non-negative even int, compatible with head_dim if known)."""
    if isinstance(rope_dims, bool) or not isinstance(rope_dims, int):
        raise ValueError(f"AllINT4KVLayer requires integer rope_dims, got {rope_dims!r}")
    if rope_dims < 0 or (rope_dims % 2) != 0:
        raise ValueError(f"AllINT4KVLayer requires non-negative even rope_dims, got {rope_dims}")
    if head_dim is not None:
        if isinstance(head_dim, bool) or not isinstance(head_dim, int) or head_dim <= 0 or (head_dim % 2) != 0:
            raise ValueError(f"AllINT4KVLayer requires positive even head_dim, got {head_dim}")
        rd_eff = min(head_dim, rope_dims)
        if (rd_eff % 2) != 0 or ((head_dim - rd_eff) % 2) != 0:
            raise ValueError(
                f"AllINT4KVLayer requires even effective rope_dims compatible with head_dim={head_dim}, got {rd_eff}"
            )
        return rd_eff
    return rope_dims


def compute_kv_sealed_block_bytes(head_dim: int, rope_dims: int) -> int:
    """
    Exact physical bytes per complete 32-token sealed KV block per (batch, kv_head):
      - Bulk K (d_bulk = D - rd): 16*d_bulk (_kb_q0) + 1*d_bulk (_kb_s) + 4*d_bulk (_kb_min FP32)
      - Protected RoPE K (rd = min(D, max(0, rope_dims))): 32*rd (_kr_q0+_kr_q1) + 32 (_kr_s)
      - Value V (D): 16*D (_v_q0) + 32 (_v_s) + 128 (_v_min FP32)
    """
    d = int(head_dim)
    rd = _validate_rope_dims(int(rope_dims) if not isinstance(rope_dims, bool) else rope_dims, head_dim=d)
    d_bulk = d - rd
    k_bulk = 21 * d_bulk if d_bulk > 0 else 0
    k_rope = (32 * rd + 32) if rd > 0 else 0
    v_blk = 16 * d + 160
    return int(k_bulk + k_rope + v_blk)


def compute_kv_sealed_bits_per_scalar(head_dim: int, rope_dims: int) -> float:
    """Exact physical bits/scalar for a complete sealed 32-token KV block (excluding unsealed tail/raw)."""
    return float(compute_kv_sealed_block_bytes(head_dim, rope_dims) * 8) / float(2 * 32 * int(head_dim))


_PACK_GQA_HOOK_INSTALLED = False


def _install_pack_gqa_tag_hook() -> None:
    """
    R5-P1-12: Tag ONLY tensors genuinely folded by Transformers 5.27+ `sdpa_attention.pack_gqa()`
    so `allint4_sdpa_dispatch` NEVER misidentifies plain multi-query attention (`Tq > 1`) as
    folded single-token GQA decode!
    """
    global _PACK_GQA_HOOK_INSTALLED
    if _PACK_GQA_HOOK_INSTALLED:
        return
    try:
        from transformers.integrations import sdpa_attention as _sa
    except Exception:
        return
    orig_pack = getattr(_sa, "pack_gqa", None)
    if orig_pack is None or getattr(orig_pack, "_allint4_tagged", False):
        _PACK_GQA_HOOK_INSTALLED = True
        return

    def _tagged_pack_gqa(tensor, num_key_value_groups, *args, **kwargs):
        out = orig_pack(tensor, num_key_value_groups, *args, **kwargs)
        if (
            isinstance(tensor, torch.Tensor)
            and isinstance(out, torch.Tensor)
            and tensor.ndim == 4
            and out.ndim == 4
            and int(num_key_value_groups) > 1
            and int(tensor.shape[2]) == 1
            and int(out.shape[2]) == int(num_key_value_groups)
        ):
            out._allint4_packed_gqa_rep = int(num_key_value_groups)
        return out

    _tagged_pack_gqa._allint4_tagged = True
    _sa.pack_gqa = _tagged_pack_gqa
    _PACK_GQA_HOOK_INSTALLED = True


_install_pack_gqa_tag_hook()


def allint4_sdpa_dispatch(
    query: torch.Tensor,
    key,
    value,
    rope_dims: int = 16,
    attn_mask=None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale=None,
    enable_gqa: bool = False,
):
    """
    Unified SDPA dispatcher shared by `AllINT4KVProxy.__torch_function__` and `run.load_packed_model()`:
      - Explicitly rejects non-zero `dropout_p` (R4-P1-11 / N3-02).
      - Unpacks ONLY tensors tagged by Transformers 5.27+ `pack_gqa()` single-token decode folding
        `[B, Hk, gqa_rep, D]` so plain multi-query calls (`Tq > 1`) are NEVER misclassified as GQA (R5-P1-12)!
    """
    if float(dropout_p) != 0.0:
        raise ValueError(f"AllINT4 inference SDPA does not support non-zero dropout_p={dropout_p}")
    try:
        from .backend_ops import portable_blk32_e5m3_q2p2_sdpa
    except ImportError:
        from backend_ops import portable_blk32_e5m3_q2p2_sdpa
    rd = (
        key.layer.rope_dims
        if isinstance(key, AllINT4KVProxy)
        else (value.layer.rope_dims if isinstance(value, AllINT4KVProxy) else int(rope_dims))
    )
    unpacked_gqa = False
    packed_rep = getattr(query, "_allint4_packed_gqa_rep", None)
    if packed_rep is not None:
        # R6-P1-11 & R7-P1-08: Trusted `pack_gqa()` tag ALWAYS represents logical Tq=1 decode
        # on BOTH physical `AllINT4KVProxy` (regardless of `_last_update_len`!) AND dense K/V;
        # reject incompatible shapes/flags explicitly instead of silently misinterpreting heads as time!
        if bool(is_causal):
            raise ValueError("Tagged pack_gqa single-token decode query cannot be invoked with is_causal=True")
        if (
            query.ndim != 4
            or int(packed_rep) <= 1
            or int(query.shape[2]) != int(packed_rep)
            or int(query.shape[1]) != int(key.shape[1])
        ):
            raise ValueError(
                f"Incompatible tagged pack_gqa query shape {tuple(query.shape)} "
                f"(tag rep={packed_rep}, key heads={int(key.shape[1])})"
            )
        if True:
            orig_b, orig_hk, gqa_rep, orig_d = (
                int(query.shape[0]),
                int(query.shape[1]),
                int(query.shape[2]),
                int(query.shape[3]),
            )
            if attn_mask is not None:
                if not isinstance(attn_mask, torch.Tensor):
                    raise ValueError(f"Unsupported attn_mask type for tagged pack_gqa query: {type(attn_mask).__name__}")
                nd = attn_mask.ndim
                mk = int(attn_mask.shape[-1])
                if nd == 1:
                    pass  # [Mk] broadcasts identically to [B, Hk*gqa_rep, 1, Mk]
                elif nd == 2:
                    mq = int(attn_mask.shape[0])
                    if mq == 1:
                        pass
                    elif mq == gqa_rep:
                        attn_mask = (
                            attn_mask.view(1, 1, gqa_rep, mk)
                            .expand(1, orig_hk, gqa_rep, mk)
                            .reshape(1, orig_hk * gqa_rep, 1, mk)
                        )
                    else:
                        raise ValueError(f"Incompatible 2D attn_mask shape {tuple(attn_mask.shape)} for tagged pack_gqa rep={gqa_rep}")
                elif nd == 3:
                    mh, mq = int(attn_mask.shape[0]), int(attn_mask.shape[1])
                    if mh not in (1, orig_hk) or mq not in (1, gqa_rep):
                        raise ValueError(f"Incompatible 3D attn_mask shape {tuple(attn_mask.shape)} for tagged pack_gqa Hk={orig_hk}, rep={gqa_rep}")
                    if mh != 1 or mq != 1:
                        attn_mask = (
                            attn_mask.view(1, mh, mq, mk)
                            .expand(1, orig_hk, gqa_rep, mk)
                            .reshape(1, orig_hk * gqa_rep, 1, mk)
                        )
                elif nd == 4:
                    mb, mh, mq = int(attn_mask.shape[0]), int(attn_mask.shape[1]), int(attn_mask.shape[2])
                    if mb not in (1, orig_b) or mh not in (1, orig_hk) or mq not in (1, gqa_rep):
                        raise ValueError(
                            f"Incompatible 4D attn_mask shape {tuple(attn_mask.shape)} for tagged pack_gqa B={orig_b}, Hk={orig_hk}, rep={gqa_rep}"
                        )
                    if mh != 1 or mq != 1:
                        attn_mask = (
                            attn_mask.expand(mb, orig_hk, gqa_rep, mk)
                            .reshape(mb, orig_hk * gqa_rep, 1, mk)
                        )
                else:
                    raise ValueError(f"Unsupported attn_mask ndim={nd} for tagged pack_gqa query")
            query = query.reshape(orig_b, orig_hk * gqa_rep, 1, orig_d)
            unpacked_gqa = True
    out = portable_blk32_e5m3_q2p2_sdpa(
        query, key, value, rope_dims=rd, attn_mask=attn_mask, is_causal=bool(is_causal), scale=scale
    )
    if unpacked_gqa:
        out = out.reshape(orig_b, orig_hk, gqa_rep, orig_d)
    return out


class AllINT4KVProxy:
    """Zero-copy KV handle returned by AllINT4DynamicCache.update(); avoids materializing full BF16 KV!"""
    def __init__(self, layer: "AllINT4KVLayer", is_key: bool, gqa_rep: int = 1, seq_limit: Optional[int] = None):
        self.layer = layer
        self.is_key = is_key
        self.gqa_rep = gqa_rep
        self.seq_limit = seq_limit

    @property
    def shape(self):
        tk = self.layer.seq_len if self.seq_limit is None else min(self.layer.seq_len, self.seq_limit)
        return torch.Size((self.layer.batch_size, self.layer.num_kv_heads * self.gqa_rep, tk, self.layer.head_dim))

    @property
    def ndim(self) -> int:
        return 4

    @property
    def dtype(self) -> torch.dtype:
        return self.layer.dtype

    @property
    def device(self) -> torch.device:
        return self.layer.device

    @property
    def is_cuda(self) -> bool:
        return self.layer.device.type == "cuda"

    def size(self, dim: Optional[int] = None):
        return self.shape if dim is None else self.shape[dim]

    def __getitem__(self, idx):
        # R7-P1-09: Validate ALL indexed dimensions; NEVER silently return `self` on head/batch/dim slicing!
        def _is_full_slice(s, dim_len: int) -> bool:
            if not isinstance(s, slice):
                return False
            start, stop, step = s.indices(dim_len)
            return start == 0 and stop == dim_len and step == 1

        if not isinstance(idx, tuple):
            idx = (idx,)
        # Support repeat_kv: x[:, :, None, :, :] -> returns proxy marker for expand/reshape
        if (
            len(idx) == 5
            and idx[2] is None
            and _is_full_slice(idx[0], self.shape[0])
            and _is_full_slice(idx[1], self.shape[1])
            and isinstance(idx[3], slice)
            and idx[3].start in (None, 0)
            and idx[3].step in (None, 1)
            and _is_full_slice(idx[4], self.shape[3])
        ):
            if idx[3].stop is not None:
                stop = idx[3].stop
                if stop < 0:
                    stop = max(0, self.shape[2] + stop)
                eff_stop = min(self.shape[2], stop)
                if self.is_key:
                    self.layer._check_causal_slice(eff_stop)
                return _ProxyUnsqueezed(AllINT4KVProxy(self.layer, self.is_key, self.gqa_rep, seq_limit=eff_stop))
            return _ProxyUnsqueezed(self)
        if any(x is None for x in idx):
            raise NotImplementedError(f"AllINT4KVProxy does not support unsqueeze indexing {idx!r}")
        # Expand Ellipsis if present
        if Ellipsis in idx:
            if idx.count(Ellipsis) > 1:
                raise IndexError("an index can only have a single ellipsis ('...')")
            e_pos = idx.index(Ellipsis)
            n_missing = 4 - (len(idx) - 1)
            if n_missing < 0:
                raise IndexError("too many indices for AllINT4KVProxy")
            idx = idx[:e_pos] + (slice(None),) * n_missing + idx[e_pos + 1 :]
        if len(idx) > 4:
            raise IndexError("too many indices for AllINT4KVProxy")
        if len(idx) < 4:
            idx = idx + (slice(None),) * (4 - len(idx))
        b_i, h_i, s_i, d_i = idx
        if not (
            _is_full_slice(b_i, self.shape[0])
            and _is_full_slice(h_i, self.shape[1])
            and _is_full_slice(d_i, self.shape[3])
        ):
            raise NotImplementedError(
                f"AllINT4KVProxy only supports full batch/head/dim views (got {idx!r} on shape {tuple(self.shape)})"
            )
        if not isinstance(s_i, slice):
            raise NotImplementedError("AllINT4KVProxy only supports prefix slicing [:stop] on seq dim")
        if s_i.start not in (None, 0) or s_i.step not in (None, 1):
            raise NotImplementedError("AllINT4KVProxy only supports prefix slicing [:stop] on seq dim")
        # R8-P1-08: Explicit `:stop` MUST pin `seq_limit` even when `stop == self.shape[2]`,
        # so the returned view never silently grows after subsequent cache appends!
        if s_i.stop is None:
            return self
        stop = s_i.stop
        if stop < 0:
            stop = max(0, self.shape[2] + stop)
        eff_stop = min(self.shape[2], stop)
        if self.is_key:
            self.layer._check_causal_slice(eff_stop)
        return AllINT4KVProxy(self.layer, self.is_key, self.gqa_rep, seq_limit=eff_stop)

    def materialize(self) -> torch.Tensor:
        """Materialize ONLY this proxy's true role (`K` if `is_key` else `V`) with exact `seq_limit` and `gqa_rep` (R8-P1-09)."""
        tk = int(self.shape[2])
        if tk == 0:
            return torch.empty(self.shape, dtype=self.dtype, device=self.device)
        if self.is_key:
            _, k_tok, _, _, _ = self.layer.unpack_chunk(0, tk)
            out = k_tok.to(self.dtype)
        else:
            t_sealed = min(tk, int(self.layer.n_full_blocks) * 32)
            parts = []
            if t_sealed > 0:
                _, _, vq_s4, vs, vzeff = self.layer.unpack_chunk(0, t_sealed)
                parts.append((vq_s4.float() * vs + vzeff).to(self.dtype))
            if tk > t_sealed:
                parts.append(self.layer.v_tail[:, :, : tk - t_sealed, :].to(self.dtype))
            out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=2)
        if self.gqa_rep > 1:
            out = out.repeat_interleave(self.gqa_rep, dim=1)
        return out.contiguous()

    def contiguous(self):
        return self

    def repeat_interleave(self, repeats, dim: Optional[int] = None, *, output_size: Optional[int] = None):
        if dim is None:
            if output_size is None:
                return torch.repeat_interleave(self.materialize(), repeats, dim=None)
            return torch.repeat_interleave(self.materialize(), repeats, dim=None, output_size=output_size)
        dim_i = int(dim)
        if -4 <= dim_i < 4:
            norm_dim = dim_i + 4 if dim_i < 0 else dim_i
            if (
                norm_dim == 1
                and isinstance(repeats, int)
                and not isinstance(repeats, bool)
                and repeats >= 1
                and (output_size is None or int(output_size) == int(self.shape[1]) * repeats)
            ):
                return AllINT4KVProxy(self.layer, self.is_key, self.gqa_rep * int(repeats), self.seq_limit)
        if output_size is None:
            return torch.repeat_interleave(self.materialize(), repeats, dim=dim_i)
        return torch.repeat_interleave(self.materialize(), repeats, dim=dim_i, output_size=output_size)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kw = {} if kwargs is None else dict(kwargs)
        if func is torch.nn.functional.scaled_dot_product_attention:
            q = args[0] if len(args) > 0 else kw.get("query")
            k = args[1] if len(args) > 1 else kw.get("key")
            v = args[2] if len(args) > 2 else kw.get("value")
            attn_mask = args[3] if len(args) > 3 else kw.get("attn_mask", None)
            dropout_p = args[4] if len(args) > 4 else kw.get("dropout_p", 0.0)
            is_causal = args[5] if len(args) > 5 else kw.get("is_causal", False)
            scale = args[6] if len(args) > 6 else kw.get("scale", None)
            enable_gqa = args[7] if len(args) > 7 else kw.get("enable_gqa", False)
            return allint4_sdpa_dispatch(
                q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa
            )
        if func is torch.repeat_interleave:
            inp = args[0] if len(args) > 0 else kw.get("input")
            if isinstance(inp, AllINT4KVProxy):
                has_rep = (len(args) > 1) or ("repeats" in kw)
                if not has_rep:
                    return torch.repeat_interleave(inp.materialize())
                rep = args[1] if len(args) > 1 else kw.get("repeats")
                dim = args[2] if len(args) > 2 else kw.get("dim", None)
                output_size = kw.get("output_size", None)
                return inp.repeat_interleave(rep, dim=dim, output_size=output_size)
        return NotImplemented


class _ProxyUnsqueezed:
    """Immutable 5D unsqueezed GQA view over an `AllINT4KVProxy` (never mutates self on expand!)."""
    def __init__(self, proxy: AllINT4KVProxy, n_rep: int = 1):
        self.proxy = proxy
        self._n_rep = int(n_rep)

    @property
    def shape(self):
        b, h, s, d = (int(self.proxy.shape[0]), int(self.proxy.shape[1]), int(self.proxy.shape[2]), int(self.proxy.shape[3]))
        return torch.Size((b, h, self._n_rep, s, d))

    @property
    def ndim(self) -> int:
        return 5

    @property
    def dtype(self) -> torch.dtype:
        return self.proxy.dtype

    @property
    def device(self) -> torch.device:
        return self.proxy.device

    def size(self, dim: Optional[int] = None):
        return self.shape if dim is None else self.shape[dim]

    def contiguous(self):
        return self

    def materialize(self) -> torch.Tensor:
        b, h, s, d = (int(self.proxy.shape[0]), int(self.proxy.shape[1]), int(self.proxy.shape[2]), int(self.proxy.shape[3]))
        return self.proxy.materialize().unsqueeze(2).expand(b, h, self._n_rep, s, d).contiguous()

    def expand(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = shape[0]
        if len(shape) != 5:
            raise ValueError(f"AllINT4KVProxy unsqueezed expand expects 5D shape, got {tuple(shape)}")
        b, h, s, d = (int(self.proxy.shape[0]), int(self.proxy.shape[1]), int(self.proxy.shape[2]), int(self.proxy.shape[3]))
        cur_r = int(self._n_rep)
        eb, eh, er, es, ed = (int(v) for v in shape)
        if eb == -1:
            eb = b
        if eh == -1:
            eh = h
        if er == -1:
            er = cur_r
        if es == -1:
            es = s
        if ed == -1:
            ed = d
        if (eb, eh, es, ed) != (b, h, s, d) or er <= 0 or (cur_r != 1 and er != cur_r):
            raise ValueError(
                f"AllINT4KVProxy unsqueezed expand incompatible: requested {tuple(shape)} on {(b, h, cur_r, s, d)}"
            )
        return _ProxyUnsqueezed(self.proxy, n_rep=er)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = shape[0]
        if len(shape) != 4:
            raise ValueError(f"AllINT4KVProxy unsqueezed reshape expects 4D shape, got {tuple(shape)}")
        b, h, s, d = (int(self.proxy.shape[0]), int(self.proxy.shape[1]), int(self.proxy.shape[2]), int(self.proxy.shape[3]))
        total = b * h * self._n_rep * s * d
        dims = [int(v) for v in shape]
        neg_idx = [i for i, v in enumerate(dims) if v == -1]
        if len(neg_idx) > 1 or any(v < -1 for v in dims):
            raise ValueError(f"Invalid reshape target {tuple(shape)}")
        if len(neg_idx) == 1:
            known = 1
            for i, v in enumerate(dims):
                if i != neg_idx[0]:
                    known *= v
            if known <= 0 or (total % known) != 0:
                raise ValueError(f"Invalid reshape target {tuple(shape)} for numel={total}")
            dims[neg_idx[0]] = total // known
        prod = dims[0] * dims[1] * dims[2] * dims[3]
        expected = (b, h * self._n_rep, s, d)
        if prod != total or tuple(dims) != expected:
            raise ValueError(
                f"AllINT4KVProxy unsqueezed reshape only preserves GQA head-merge shape {expected}, got {tuple(dims)}"
            )
        return AllINT4KVProxy(self.proxy.layer, self.proxy.is_key, self.proxy.gqa_rep * self._n_rep, self.proxy.seq_limit)


class AllINT4KVLayer(CacheLayerMixin):
    """Per-layer physical uint8 Blk32 E5M3 KV store (4.563b / 5.313b) + tiny <32-tok bfloat16 tail."""
    is_sliding = False

    def __init__(self, rope_dims: int = 16):
        self.rope_dims = _validate_rope_dims(rope_dims)
        self.batch_size = 0
        self.num_kv_heads = 0
        self.head_dim = 0
        self.dtype = torch.bfloat16
        self.device = torch.device("cpu")
        self.seq_len = 0
        self.n_full_blocks = 0
        self._last_update_len = 0

        # Sealed physical uint8 block lists (concatenated lazily or grown by block chunks)
        self._kb_q0 = []     # [B, Hk, nb, 32, (D-rd)//2] uint8
        self._kr_q0 = []     # [B, Hk, nb, 32, rd//2] uint8
        self._kr_q1 = []     # [B, Hk, nb, 32, rd//2] uint8
        self._kb_s = []      # [B, Hk, nb, 1, D-rd] uint8 E5M3
        self._kb_min = []    # [B, Hk, nb, 1, D-rd] float32
        self._kr_s = []      # [B, Hk, nb, 32, 1] uint8 E5M3
        self._v_q0 = []      # [B, Hk, nb, 32, D//2] uint8
        self._v_s = []       # [B, Hk, nb, 32, 1] uint8 E5M3
        self._v_min = []     # [B, Hk, nb, 32, 1] float32

        # Unsealed active tail (<32 tokens in bfloat16)
        self.k_tail: Optional[torch.Tensor] = None
        self.v_tail: Optional[torch.Tensor] = None
        # Optional per-token validity mask for active tail [B, t_tail] bool (None when all valid)
        self._valid_tail: Optional[torch.Tensor] = None

        # Non-persistent reference to raw newly-appended K for exact same-block prefill parity (cleared right after SDPA)
        self._recent_raw_k: Optional[torch.Tensor] = None
        self._recent_raw_v: Optional[torch.Tensor] = None
        self._recent_raw_start: int = 0
        self.is_initialized = False

    def _prepare_sealed_blocks(
        self,
        k_raw: torch.Tensor,
        v_raw: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ):
        """Compute sealed physical uint8 block tensors into local variables with ZERO state mutation."""
        if tuple(k_raw.shape) != tuple(v_raw.shape):
            raise ValueError(f"_seal_blocks shape mismatch: K={tuple(k_raw.shape)} vs V={tuple(v_raw.shape)}")
        B, Hk, T, D = (int(k_raw.shape[0]), int(k_raw.shape[1]), int(k_raw.shape[2]), int(k_raw.shape[3]))
        rd = _validate_rope_dims(self.rope_dims, head_dim=D)
        nb = T // 32
        kf = k_raw.float().reshape(B, Hk, nb, 32, D)
        new_kb_q0 = new_kb_s = new_kb_min = None
        if rd < D:
            kb = kf[..., rd:]
            if valid_mask is not None:
                vm = valid_mask.to(device=kb.device, dtype=torch.bool).view(B, 1, nb, 32, 1)
                has_any = vm.any(dim=3, keepdim=True)
                zeros_stat = torch.zeros((B, Hk, nb, 1, D - rd), dtype=kb.dtype, device=kb.device)
                kmin = torch.where(has_any, kb.masked_fill(~vm, float("inf")).amin(dim=3, keepdim=True), zeros_stat)
                kmax = torch.where(has_any, kb.masked_fill(~vm, float("-inf")).amax(dim=3, keepdim=True), zeros_stat)
            else:
                vm = None
                kmin, kmax = kb.amin(dim=3, keepdim=True), kb.amax(dim=3, keepdim=True)
            ks_f = compute_minmax_u4_e5m3_scale(kmin, kmax)
            ks_u8 = encode_e5m3_u8(ks_f)
            ks_dec = decode_e5m3_u8(ks_u8)
            kmin_f = kmin.float().contiguous()
            ku4 = torch.where(
                ks_dec > 0.0,
                torch.round((kb - kmin_f) / ks_dec.clamp(min=1e-38)).clamp(0, 15),
                torch.zeros_like(kb),
            )
            if vm is not None:
                ku4 = torch.where(vm, ku4, torch.zeros_like(ku4))
            new_kb_q0 = _pack_u4_nibbles(ku4)
            new_kb_s = ks_u8
            new_kb_min = kmin_f
        new_kr_q0 = new_kr_q1 = new_kr_s = None
        if rd > 0:
            kp = kf[..., :rd]
            kps_f = quant_scale_e5m3_ceil(kp.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.4375)
            kps_u8 = encode_e5m3_u8(kps_f)
            kps_dec = decode_e5m3_u8(kps_u8)
            kr = kp / kps_dec
            kp0 = torch.round(kr).clamp(-7, 7)
            kp1 = torch.round((kr - kp0) * 16.0).clamp(-7, 7)
            new_kr_q0 = _pack_s4_nibbles(kp0)
            new_kr_q1 = _pack_s4_nibbles(kp1)
            new_kr_s = kps_u8

        vf = v_raw.float().reshape(B, Hk, nb, 32, D)
        vmin, vmax = vf.amin(dim=-1, keepdim=True), vf.amax(dim=-1, keepdim=True)
        vs_f = compute_minmax_u4_e5m3_scale(vmin, vmax)
        vs_u8 = encode_e5m3_u8(vs_f)
        vs_dec = decode_e5m3_u8(vs_u8)
        vmin_f = vmin.float().contiguous()
        vu4 = torch.where(
            vs_dec > 0.0,
            torch.round((vf - vmin_f) / vs_dec.clamp(min=1e-38)).clamp(0, 15),
            torch.zeros_like(vf),
        )
        new_v_q0 = _pack_u4_nibbles(vu4)
        new_v_s = vs_u8
        new_v_min = vmin_f
        return (
            nb,
            new_kb_q0, new_kb_s, new_kb_min,
            new_kr_q0, new_kr_q1, new_kr_s,
            new_v_q0, new_v_s, new_v_min,
        )

    @staticmethod
    def _prepare_consolidated_lists(kb_q0, kb_s, kb_min, kr_q0, kr_q1, kr_s, v_q0, v_s, v_min):
        """Concatenate all sealed block lists into temporary single-element lists BEFORE mutating state."""
        c_kb_q0 = [torch.cat(kb_q0, dim=2)] if kb_q0 else []
        c_kb_s = [torch.cat(kb_s, dim=2)] if kb_q0 else []
        c_kb_min = [torch.cat(kb_min, dim=2)] if kb_q0 else []
        c_kr_q0 = [torch.cat(kr_q0, dim=2)] if kr_q0 else []
        c_kr_q1 = [torch.cat(kr_q1, dim=2)] if kr_q0 else []
        c_kr_s = [torch.cat(kr_s, dim=2)] if kr_q0 else []
        c_v_q0 = [torch.cat(v_q0, dim=2)]
        c_v_s = [torch.cat(v_s, dim=2)]
        c_v_min = [torch.cat(v_min, dim=2)]
        return c_kb_q0, c_kb_s, c_kb_min, c_kr_q0, c_kr_q1, c_kr_s, c_v_q0, c_v_s, c_v_min

    def _seal_blocks(self, k_raw: torch.Tensor, v_raw: torch.Tensor):
        """Seal [B, Hk, nb*32, D] atomically into physical uint8 nibbles + E5M3 scales (R8-P1-10)."""
        (
            nb,
            new_kb_q0, new_kb_s, new_kb_min,
            new_kr_q0, new_kr_q1, new_kr_s,
            new_v_q0, new_v_s, new_v_min,
        ) = self._prepare_sealed_blocks(k_raw, v_raw)
        # Atomic commit: ALL K & V block tensors succeeded; append together!
        if new_kb_q0 is not None:
            self._kb_q0.append(new_kb_q0)
            self._kb_s.append(new_kb_s)
            self._kb_min.append(new_kb_min)
        if new_kr_q0 is not None:
            self._kr_q0.append(new_kr_q0)
            self._kr_q1.append(new_kr_q1)
            self._kr_s.append(new_kr_s)
        self._v_q0.append(new_v_q0)
        self._v_s.append(new_v_s)
        self._v_min.append(new_v_min)
        self.n_full_blocks += nb

    def consolidate_all(self):
        if len(self._v_q0) > 1:
            (
                c_kb_q0, c_kb_s, c_kb_min,
                c_kr_q0, c_kr_q1, c_kr_s,
                c_v_q0, c_v_s, c_v_min,
            ) = self._prepare_consolidated_lists(
                self._kb_q0, self._kb_s, self._kb_min,
                self._kr_q0, self._kr_q1, self._kr_s,
                self._v_q0, self._v_s, self._v_min,
            )
            self._kb_q0, self._kb_s, self._kb_min = c_kb_q0, c_kb_s, c_kb_min
            self._kr_q0, self._kr_q1, self._kr_s = c_kr_q0, c_kr_q1, c_kr_s
            self._v_q0, self._v_s, self._v_min = c_v_q0, c_v_s, c_v_min

    def _consolidate_if_needed(self):
        if len(self._v_q0) > 16:
            self.consolidate_all()

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, cache_kwargs=None, **kwargs):
        # R8-P1-10 & R9-P1-08: Strict pre-mutation validation of K/V geometry, rope_dims, device, and dtype!
        if (not isinstance(key_states, torch.Tensor)) or (not isinstance(value_states, torch.Tensor)):
            raise ValueError("AllINT4KVLayer.update requires torch.Tensor key_states and value_states")
        if key_states.ndim != 4 or value_states.ndim != 4:
            raise ValueError(
                f"AllINT4KVLayer.update requires 4D K/V tensors, got {key_states.ndim}D and {value_states.ndim}D"
            )
        B, Hk, T_new, D = (int(key_states.shape[0]), int(key_states.shape[1]), int(key_states.shape[2]), int(key_states.shape[3]))
        if tuple(value_states.shape) != (B, Hk, T_new, D):
            raise ValueError(
                f"AllINT4KVLayer.update K/V shape mismatch: K={tuple(key_states.shape)} vs V={tuple(value_states.shape)}"
            )
        if key_states.device != value_states.device or key_states.dtype != value_states.dtype:
            raise ValueError(
                f"AllINT4KVLayer.update K/V device/dtype mismatch: "
                f"K=({key_states.device}, {key_states.dtype}) vs V=({value_states.device}, {value_states.dtype})"
            )
        if B <= 0 or Hk <= 0 or D < 2 or (D % 2) != 0:
            raise ValueError(f"AllINT4KVLayer.update invalid KV geometry: {(B, Hk, T_new, D)}")
        _validate_rope_dims(self.rope_dims, head_dim=D)
        if self.is_initialized:
            if (B, Hk, D) != (self.batch_size, self.num_kv_heads, self.head_dim):
                raise ValueError(
                    f"AllINT4KVLayer.update geometry mismatch with initialized cache: "
                    f"got (B={B}, Hk={Hk}, D={D}), expected (B={self.batch_size}, Hk={self.num_kv_heads}, D={self.head_dim})"
                )
            if key_states.device != self.device or key_states.dtype != self.dtype:
                raise ValueError(
                    f"AllINT4KVLayer.update device/dtype mismatch with initialized cache: "
                    f"got ({key_states.device}, {key_states.dtype}), expected ({self.device}, {self.dtype})"
                )

        prev_len = self.seq_len
        prev_tail_len = 0 if self.k_tail is None else self.k_tail.shape[2]
        # Extract optional per-token padding validity mask [B, T_new] bool (None when all valid)
        step_valid = None
        raw_m = (cache_kwargs.get("valid_token_mask", None) if isinstance(cache_kwargs, dict) else None)
        if raw_m is None:
            raw_m = _ACTIVE_KV_VALID_MASK.get()
        if isinstance(raw_m, torch.Tensor) and T_new > 0:
            if raw_m.ndim == 2 and int(raw_m.shape[0]) in (1, B) and int(raw_m.shape[1]) >= T_new:
                sv = (raw_m[:, -T_new:] != 0).to(device=key_states.device, dtype=torch.bool)
                if sv.shape[0] == 1 and B > 1:
                    sv = sv.expand(B, T_new).contiguous()
                if not bool(sv.all().item()):
                    step_valid = sv
            elif raw_m.ndim == 4 and int(raw_m.shape[0]) in (1, B) and int(raw_m.shape[-1]) >= T_new:
                mt = raw_m[..., -T_new:]
                sv = mt.any(dim=(1, 2)) if mt.dtype == torch.bool else (mt > -1e30).any(dim=(1, 2))
                sv = sv.to(device=key_states.device, dtype=torch.bool)
                if sv.shape[0] == 1 and B > 1:
                    sv = sv.expand(B, T_new).contiguous()
                if not bool(sv.all().item()):
                    step_valid = sv

        if self._valid_tail is not None or step_valid is not None:
            vt_prev = (
                self._valid_tail
                if self._valid_tail is not None
                else torch.ones((B, prev_tail_len), dtype=torch.bool, device=key_states.device)
            )
            vt_new = (
                step_valid
                if step_valid is not None
                else torch.ones((B, T_new), dtype=torch.bool, device=key_states.device)
            )
            valid_cat = vt_new if prev_tail_len == 0 else torch.cat([vt_prev, vt_new], dim=1)
        else:
            valid_cat = None

        k_cat = key_states if self.k_tail is None else torch.cat([self.k_tail, key_states], dim=2)
        v_cat = value_states if self.v_tail is None else torch.cat([self.v_tail, value_states], dim=2)
        total_tail = k_cat.shape[2]
        n_seal = total_tail // 32
        if n_seal > 0:
            t_seal = n_seal * 32
            if T_new > 1:
                new_recent_k = k_cat[:, :, :t_seal, :].clone(memory_format=torch.contiguous_format)
                new_recent_v = v_cat[:, :, :t_seal, :].clone(memory_format=torch.contiguous_format)
                new_recent_start = prev_len - prev_tail_len
            else:
                new_recent_k = k_cat[:, :, t_seal - 32 : t_seal, :].clone(memory_format=torch.contiguous_format)
                new_recent_v = v_cat[:, :, t_seal - 32 : t_seal, :].clone(memory_format=torch.contiguous_format)
                new_recent_start = (prev_len - prev_tail_len) + (t_seal - 32)
            rem = total_tail - t_seal
            new_k_tail = k_cat[:, :, t_seal:, :].clone(memory_format=torch.contiguous_format) if rem > 0 else None
            new_v_tail = v_cat[:, :, t_seal:, :].clone(memory_format=torch.contiguous_format) if rem > 0 else None
            seal_valid = None
            new_valid_tail = None
            if valid_cat is not None:
                sv_seal = valid_cat[:, :t_seal]
                if not bool(sv_seal.all().item()):
                    seal_valid = sv_seal
                if rem > 0:
                    sv_rem = valid_cat[:, t_seal:]
                    if not bool(sv_rem.all().item()):
                        new_valid_tail = sv_rem.clone(memory_format=torch.contiguous_format)
            # R9-P1-08: Perform ALL block sealing AND consolidation allocations into temporaries
            # BEFORE mutating ANY `self.*` state so OOM leaves the layer 100% unchanged!
            (
                nb,
                new_kb_q0, new_kb_s, new_kb_min,
                new_kr_q0, new_kr_q1, new_kr_s,
                new_v_q0, new_v_s, new_v_min,
            ) = self._prepare_sealed_blocks(k_cat[:, :, :t_seal, :], v_cat[:, :, :t_seal, :], valid_mask=seal_valid)
            cand_kb_q0 = (self._kb_q0 + [new_kb_q0]) if new_kb_q0 is not None else list(self._kb_q0)
            cand_kb_s = (self._kb_s + [new_kb_s]) if new_kb_s is not None else list(self._kb_s)
            cand_kb_min = (self._kb_min + [new_kb_min]) if new_kb_min is not None else list(self._kb_min)
            cand_kr_q0 = (self._kr_q0 + [new_kr_q0]) if new_kr_q0 is not None else list(self._kr_q0)
            cand_kr_q1 = (self._kr_q1 + [new_kr_q1]) if new_kr_q1 is not None else list(self._kr_q1)
            cand_kr_s = (self._kr_s + [new_kr_s]) if new_kr_s is not None else list(self._kr_s)
            cand_v_q0 = self._v_q0 + [new_v_q0]
            cand_v_s = self._v_s + [new_v_s]
            cand_v_min = self._v_min + [new_v_min]
            if len(cand_v_q0) > 16:
                (
                    cand_kb_q0, cand_kb_s, cand_kb_min,
                    cand_kr_q0, cand_kr_q1, cand_kr_s,
                    cand_v_q0, cand_v_s, cand_v_min,
                ) = self._prepare_consolidated_lists(
                    cand_kb_q0, cand_kb_s, cand_kb_min,
                    cand_kr_q0, cand_kr_q1, cand_kr_s,
                    cand_v_q0, cand_v_s, cand_v_min,
                )
            # Atomic commit: ZERO allocations below this point!
            self._kb_q0, self._kb_s, self._kb_min = cand_kb_q0, cand_kb_s, cand_kb_min
            self._kr_q0, self._kr_q1, self._kr_s = cand_kr_q0, cand_kr_q1, cand_kr_s
            self._v_q0, self._v_s, self._v_min = cand_v_q0, cand_v_s, cand_v_min
            self.n_full_blocks += nb
            self._recent_raw_k = new_recent_k
            self._recent_raw_v = new_recent_v
            self._recent_raw_start = new_recent_start
            self.k_tail = new_k_tail
            self.v_tail = new_v_tail
            self._valid_tail = new_valid_tail
        else:
            new_k_tail = k_cat.clone(memory_format=torch.contiguous_format)
            new_v_tail = v_cat.clone(memory_format=torch.contiguous_format)
            new_valid_tail = valid_cat.clone(memory_format=torch.contiguous_format) if valid_cat is not None else None
            self._recent_raw_k = None
            self._recent_raw_v = None
            self.k_tail = new_k_tail
            self.v_tail = new_v_tail
            self._valid_tail = new_valid_tail

        if not self.is_initialized:
            self.batch_size, self.num_kv_heads, self.head_dim = B, Hk, D
            self.dtype, self.device = key_states.dtype, key_states.device
            self.is_initialized = True
        self.seq_len = prev_len + T_new
        self._last_update_len = int(T_new)
        return AllINT4KVProxy(self, is_key=True), AllINT4KVProxy(self, is_key=False)

    def _slice_blocks(self, lst, b0: int, b1: int) -> torch.Tensor:
        if len(lst) == 1:
            return lst[0][:, :, b0:b1]
        parts = []
        pos = 0
        for t in lst:
            nb = t.shape[2]
            lo, hi = max(0, b0 - pos), min(nb, b1 - pos)
            if hi > lo:
                parts.append(t[:, :, lo:hi])
            pos += nb
            if pos >= b1:
                break
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=2)

    def _check_causal_slice(self, end: int):
        """Reject unaligned prefix slicing inside an already-sealed 32-token block after clear_recent_raw()."""
        t_sealed_total = self.n_full_blocks * 32
        s_end = min(int(end), t_sealed_total)
        if s_end > 0 and (s_end % 32) != 0:
            blk_start = (s_end // 32) * 32
            has_raw = (
                self._recent_raw_k is not None
                and self._recent_raw_start <= blk_start
                and (self._recent_raw_start + self._recent_raw_k.shape[2]) >= s_end
            )
            if not has_raw:
                raise ValueError(
                    "Cannot causally slice inside a sealed 32-token block after clear_recent_raw(); "
                    f"requested end={s_end} inside sealed={t_sealed_total}. Keep recent raw or slice on 32-token block boundaries."
                )

    def _check_causal_query(self, q_len: int, kv_len: int):
        """Ensure every causal query position q_pos inside a sealed 32-token block (with future keys in that block)
        still has unquantized raw K covering [blk_start, q_pos + 1).
        """
        t_sealed_total = self.n_full_blocks * 32
        tk = min(int(kv_len), self.seq_len)
        self._check_causal_slice(tk)
        tq = int(q_len)
        if tq <= 0 or t_sealed_total <= 0:
            return
        q_start = tk - tq
        q_end = tk
        lo = max(0, q_start)
        hi = min(q_end, t_sealed_total)
        if lo >= hi:
            return
        # Every query position q_pos inside a sealed 32-token block (including block-final q_pos % 32 == 31)
        # requires unquantized raw K covering [blk_start, q_pos + 1) so same-block per-token K semantics
        # match prefill bit-for-bit without sealed-block collision or future-key leakage.
        need_start = (lo // 32) * 32
        need_end = hi
        has_raw = (
            self._recent_raw_k is not None
            and self._recent_raw_start <= need_start
            and (self._recent_raw_start + self._recent_raw_k.shape[2]) >= need_end
        )
        if not has_raw:
            raise ValueError(
                "Cannot answer query inside a sealed 32-token block without recent raw K "
                f"(required for exact same-block parity & causality): q_pos=[{q_start}..{q_end - 1}], "
                f"sealed=[0..{t_sealed_total - 1}], required raw K [{need_start}..{need_end - 1}]."
            )

    def unpack_chunk(self, k0: int, k1: int):
        """
        Unpack ONLY the [k0 : k1] token chunk (k0 multiple of 32!) directly from physical uint8 buffers!
        Returns:
          kq_blk: [B, Hk, n_sealed_in_chunk, D] float32 (or None if no sealed tokens in chunk)
          k_tok_raw: [B, Hk, k1-k0, D] float32 (exact raw K for unsealed tail & recent prefill tokens; sealed approx for older)
          vq_s4: [B, Hk, k1-k0, D] int8 in [-8..+7]
          vs: [B, Hk, k1-k0, 1] float32
          vzeff: [B, Hk, k1-k0, 1] float32
        """
        assert k0 % 32 == 0
        self._check_causal_slice(k1)
        B, Hk, D = self.batch_size, self.num_kv_heads, self.head_dim
        rd = min(D, max(0, self.rope_dims))
        t_sealed_total = self.n_full_blocks * 32
        s_end = min(k1, t_sealed_total)
        kq_blk = None
        vq_parts, vs_parts, vz_parts = [], [], []

        if s_end > k0:
            b0 = k0 // 32
            b1 = (s_end + 31) // 32
            nb = b1 - b0
            n_sealed_tok = s_end - k0
            kq_blk = torch.empty((B, Hk, nb, 32, D), dtype=torch.float32, device=self.device)
            if rd < D:
                ku4 = _unpack_u4_nibbles(self._slice_blocks(self._kb_q0, b0, b1)).float()
                ks = decode_e5m3_u8(self._slice_blocks(self._kb_s, b0, b1))
                kmin = self._slice_blocks(self._kb_min, b0, b1).float()
                kq_blk[..., rd:] = ku4 * ks + kmin
            if rd > 0:
                kr0 = _unpack_s4_nibbles(self._slice_blocks(self._kr_q0, b0, b1)).float()
                kr1 = _unpack_s4_nibbles(self._slice_blocks(self._kr_q1, b0, b1)).float()
                krs = decode_e5m3_u8(self._slice_blocks(self._kr_s, b0, b1))
                kq_blk[..., :rd] = (kr0 + kr1 * (1.0 / 16.0)) * krs
            kq_blk = kq_blk.view(B, Hk, nb * 32, D)[:, :, :n_sealed_tok, :]

            vu4 = _unpack_u4_nibbles(self._slice_blocks(self._v_q0, b0, b1))
            vs_b = decode_e5m3_u8(self._slice_blocks(self._v_s, b0, b1))
            vmin_b = self._slice_blocks(self._v_min, b0, b1).float()
            vq_parts.append((vu4.to(torch.int32) - 8).to(torch.int8).view(B, Hk, nb * 32, D)[:, :, :n_sealed_tok, :])
            vs_parts.append(vs_b.view(B, Hk, nb * 32, 1)[:, :, :n_sealed_tok, :])
            vz_parts.append((vmin_b + 8.0 * vs_b).view(B, Hk, nb * 32, 1)[:, :, :n_sealed_tok, :])

        # Tail tokens in [max(k0, t_sealed_total) : k1]
        k_tail_part = None
        if k1 > t_sealed_total:
            t_lo = max(0, k0 - t_sealed_total)
            t_hi = k1 - t_sealed_total
            k_tail_part = self.k_tail[:, :, t_lo:t_hi, :].float()
            vf = self.v_tail[:, :, t_lo:t_hi, :].float()
            vmin, vmax = vf.amin(dim=-1, keepdim=True), vf.amax(dim=-1, keepdim=True)
            vs_t = compute_minmax_u4_e5m3_scale(vmin, vmax)
            vq_t = (
                torch.where(
                    vs_t > 0.0,
                    torch.round((vf - vmin) / vs_t.clamp(min=1e-38)).clamp(0, 15),
                    torch.zeros_like(vf),
                ) - 8.0
            ).to(torch.int8)
            vq_parts.append(vq_t)
            vs_parts.append(vs_t)
            vz_parts.append(vmin + 8.0 * vs_t)

        # Build k_tok for same-block / unsealed tokens (uses exact raw K for any token in recent prefill or tail!)
        if kq_blk is not None and k_tail_part is not None:
            k_tok = torch.cat([kq_blk, k_tail_part], dim=2)
        elif kq_blk is not None:
            k_tok = kq_blk.clone() if self._recent_raw_k is not None else kq_blk
        else:
            k_tok = k_tail_part

        if self._recent_raw_k is not None:
            r0 = self._recent_raw_start
            r1 = r0 + self._recent_raw_k.shape[2]
            ov0, ov1 = max(k0, r0), min(k1, r1)
            if ov1 > ov0:
                k_tok[:, :, ov0 - k0 : ov1 - k0, :] = self._recent_raw_k[:, :, ov0 - r0 : ov1 - r0, :].float()

        vq_s4 = vq_parts[0] if len(vq_parts) == 1 else torch.cat(vq_parts, dim=2)
        vs = vs_parts[0] if len(vs_parts) == 1 else torch.cat(vs_parts, dim=2)
        vzeff = vz_parts[0] if len(vz_parts) == 1 else torch.cat(vz_parts, dim=2)
        return kq_blk, k_tok, vq_s4, vs, vzeff

    def unpack_sealed_rope_2slice(self, k0: int, n_full_blocks_in_chunk: int):
        """Return physical 2-slice RoPE nibbles (kr0_i8, kr1_i8, krs_f32) directly with ZERO dequant/requant (R10-P1-14)."""
        assert k0 % 32 == 0
        B, Hk, D = self.batch_size, self.num_kv_heads, self.head_dim
        rd = min(D, max(0, self.rope_dims))
        if rd <= 0 or n_full_blocks_in_chunk <= 0:
            return None
        b0 = k0 // 32
        b1 = b0 + n_full_blocks_in_chunk
        kr0 = _unpack_s4_nibbles(self._slice_blocks(self._kr_q0, b0, b1)).reshape(B, Hk, n_full_blocks_in_chunk * 32, rd).contiguous()
        kr1 = _unpack_s4_nibbles(self._slice_blocks(self._kr_q1, b0, b1)).reshape(B, Hk, n_full_blocks_in_chunk * 32, rd).contiguous()
        krs = decode_e5m3_u8(self._slice_blocks(self._kr_s, b0, b1)).reshape(B, Hk, n_full_blocks_in_chunk * 32, 1).contiguous()
        return kr0, kr1, krs

    def clear_recent_raw(self):
        self._recent_raw_k = None
        self._recent_raw_v = None

    def trim_recent_raw_after_sdpa(self):
        """
        Release multi-block prefill raw K/V immediately after SDPA while keeping single-token
        decode reads at exact 32-token block boundaries (k_tail is None) 100% idempotent with
        at most one 32-token compact block retained (0 bytes retained when k_tail is non-empty).
        """
        if self._recent_raw_k is None:
            return
        if self.k_tail is not None or self.n_full_blocks == 0:
            self._recent_raw_k = None
            self._recent_raw_v = None
            return
        blk_start = (self.n_full_blocks - 1) * 32
        r0 = int(self._recent_raw_start)
        r1 = r0 + int(self._recent_raw_k.shape[2])
        if r0 <= blk_start and r1 >= blk_start + 32:
            if int(self._recent_raw_k.shape[2]) > 32 or r0 != blk_start:
                off = blk_start - r0
                self._recent_raw_k = self._recent_raw_k[:, :, off : off + 32, :].clone(memory_format=torch.contiguous_format)
                if self._recent_raw_v is not None:
                    self._recent_raw_v = self._recent_raw_v[:, :, off : off + 32, :].clone(memory_format=torch.contiguous_format)
                self._recent_raw_start = blk_start
        else:
            self._recent_raw_k = None
            self._recent_raw_v = None

    def get_seq_length(self) -> int:
        return self.seq_len

    def get_max_cache_shape(self) -> int:
        return -1

    def get_max_length(self) -> Optional[int]:
        return None

    def lazy_initialization(self, key_states: torch.Tensor):
        B, Hk, _, D = (int(key_states.shape[0]), int(key_states.shape[1]), int(key_states.shape[2]), int(key_states.shape[3]))
        _validate_rope_dims(self.rope_dims, head_dim=D)
        self.batch_size, self.num_kv_heads, self.head_dim = B, Hk, D
        self.dtype, self.device = key_states.dtype, key_states.device
        self.is_initialized = True

    def reset(self):
        self.__init__(rope_dims=self.rope_dims)

    def batch_select_indices(self, indices: torch.Tensor):
        """Reorder/select batch entries across ALL physical uint8 blocks, tails, and raw snapshots (R8-P1-12)."""
        if not isinstance(indices, torch.Tensor):
            indices = torch.as_tensor(indices, dtype=torch.long)
        if indices.ndim != 1 or indices.dtype not in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8):
            raise ValueError(f"batch_select_indices expects 1D integer tensor, got shape={tuple(indices.shape)} dtype={indices.dtype}")
        if not self.is_initialized:
            return
        idx_long = indices.to(device=self.device, dtype=torch.long)
        idx_py = idx_long.detach().cpu().tolist()
        for v in idx_py:
            if v < 0 or v >= self.batch_size:
                raise IndexError(f"batch_select_indices index {v} out of bounds for batch_size={self.batch_size}")
        new_kb_q0 = [t.index_select(0, idx_long).contiguous() for t in self._kb_q0]
        new_kr_q0 = [t.index_select(0, idx_long).contiguous() for t in self._kr_q0]
        new_kr_q1 = [t.index_select(0, idx_long).contiguous() for t in self._kr_q1]
        new_kb_s = [t.index_select(0, idx_long).contiguous() for t in self._kb_s]
        new_kb_min = [t.index_select(0, idx_long).contiguous() for t in self._kb_min]
        new_kr_s = [t.index_select(0, idx_long).contiguous() for t in self._kr_s]
        new_v_q0 = [t.index_select(0, idx_long).contiguous() for t in self._v_q0]
        new_v_s = [t.index_select(0, idx_long).contiguous() for t in self._v_s]
        new_v_min = [t.index_select(0, idx_long).contiguous() for t in self._v_min]
        new_k_tail = self.k_tail.index_select(0, idx_long).contiguous() if self.k_tail is not None else None
        new_v_tail = self.v_tail.index_select(0, idx_long).contiguous() if self.v_tail is not None else None
        new_valid_tail = self._valid_tail.index_select(0, idx_long).contiguous() if self._valid_tail is not None else None
        new_recent_k = self._recent_raw_k.index_select(0, idx_long).contiguous() if self._recent_raw_k is not None else None
        new_recent_v = self._recent_raw_v.index_select(0, idx_long).contiguous() if self._recent_raw_v is not None else None
        # Atomic commit
        self._kb_q0, self._kb_s, self._kb_min = new_kb_q0, new_kb_s, new_kb_min
        self._kr_q0, self._kr_q1, self._kr_s = new_kr_q0, new_kr_q1, new_kr_s
        self._v_q0, self._v_s, self._v_min = new_v_q0, new_v_s, new_v_min
        self.k_tail, self.v_tail = new_k_tail, new_v_tail
        self._valid_tail = new_valid_tail
        self._recent_raw_k, self._recent_raw_v = new_recent_k, new_recent_v
        self.batch_size = int(idx_long.numel())

    def reorder_cache(self, beam_idx: torch.LongTensor):
        self.batch_select_indices(beam_idx)

    def batch_repeat_interleave(self, repeats: int):
        rep = int(repeats)
        if rep <= 0:
            raise ValueError(f"batch_repeat_interleave requires repeats >= 1, got {repeats}")
        if not self.is_initialized:
            return
        idx = torch.arange(self.batch_size, device=self.device, dtype=torch.long).repeat_interleave(rep)
        self.batch_select_indices(idx)

    def crop(self, max_length: int):
        raise NotImplementedError("AllINT4KVLayer does not support crop() on sealed uint8 KV blocks")

    def offload(self):
        raise NotImplementedError("AllINT4KVLayer does not support offload()")

    def prefetch(self):
        raise NotImplementedError("AllINT4KVLayer does not support prefetch()")

    def get_mask_sizes(self, cache_position: torch.Tensor) -> tuple[int, int]:
        q_len = cache_position.shape[0] if isinstance(cache_position, torch.Tensor) else int(cache_position)
        return self.seq_len + q_len, 0

    def memory_bytes(self) -> int:
        tot = 0
        for lst in (self._kb_q0, self._kr_q0, self._kr_q1, self._kb_s, self._kb_min, self._kr_s, self._v_q0, self._v_s, self._v_min):
            for t in lst:
                tot += t.numel() * t.element_size()
        for t in (self.k_tail, self.v_tail, self._recent_raw_k, self._recent_raw_v):
            if t is not None:
                tot += t.numel() * t.element_size()
        return tot

    def physical_storage_bytes(self) -> int:
        """Deduplicated physical backing storage bytes held by ALL resident tensors in this layer (incl. any retained raw K/V)."""
        seen = set()
        tot = 0
        tensors = []
        for lst in (self._kb_q0, self._kr_q0, self._kr_q1, self._kb_s, self._kb_min, self._kr_s, self._v_q0, self._v_s, self._v_min):
            tensors.extend(lst)
        for t in (self.k_tail, self.v_tail, self._recent_raw_k, self._recent_raw_v):
            if t is not None:
                tensors.append(t)
        for t in tensors:
            st = t.untyped_storage()
            key = (st.device, st.data_ptr())
            if key not in seen:
                seen.add(key)
                tot += int(st.nbytes())
        return tot


class AllINT4DynamicCache(Cache):
    """Drop-in HuggingFace Cache storing all sealed 32-token blocks as physical uint8 INT4 nibbles (~3.4x KV HBM savings!)."""
    def __init__(self, rope_dims: int = 16):
        self.rope_dims = _validate_rope_dims(rope_dims)
        self.layers: list[AllINT4KVLayer] = []
        self.layer_class_to_replicate = None
        self.offloading = False
        self.only_non_sliding = False

    def _ensure_layer(self, layer_idx: int) -> AllINT4KVLayer:
        while len(self.layers) <= layer_idx:
            self.layers.append(AllINT4KVLayer(rope_dims=self.rope_dims))
        return self.layers[layer_idx]

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, cache_kwargs=None, **kwargs):
        # R10-P1-06: Transactional layer creation & cross-layer batch_size validation BEFORE any self.layers mutation!
        if isinstance(layer_idx, bool) or not isinstance(layer_idx, int) or layer_idx < 0:
            raise ValueError(f"AllINT4DynamicCache.update requires non-negative int layer_idx, got {layer_idx!r}")
        if isinstance(key_states, torch.Tensor) and key_states.ndim == 4:
            for existing in self.layers:
                if existing.is_initialized:
                    if int(key_states.shape[0]) != int(existing.batch_size):
                        raise ValueError(
                            f"AllINT4DynamicCache.update batch_size mismatch across layers: "
                            f"got B={int(key_states.shape[0])}, expected B={int(existing.batch_size)}"
                        )
                    break
        if layer_idx < len(self.layers):
            return self.layers[layer_idx].update(key_states, value_states, cache_kwargs=cache_kwargs, **kwargs)
        n_new = layer_idx - len(self.layers) + 1
        new_layers = [AllINT4KVLayer(rope_dims=self.rope_dims) for _ in range(n_new)]
        res = new_layers[-1].update(key_states, value_states, cache_kwargs=cache_kwargs, **kwargs)
        self.layers.extend(new_layers)
        return res

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx >= len(self.layers):
            return 0
        return self.layers[layer_idx].get_seq_length()

    def get_max_cache_shape(self, layer_idx: int = 0) -> int:
        return -1

    def get_mask_sizes(self, cache_position: torch.Tensor, layer_idx: int) -> tuple[int, int]:
        q_len = cache_position.shape[0] if isinstance(cache_position, torch.Tensor) else int(cache_position)
        if layer_idx >= len(self.layers):
            return q_len, 0
        return self.layers[layer_idx].get_seq_length() + q_len, 0

    @property
    def is_initialized(self) -> bool:
        return len(self.layers) > 0 and self.layers[0].is_initialized

    @property
    def is_compileable(self) -> bool:
        return False

    @property
    def is_sliding(self):
        return [False] * len(self.layers)

    def __len__(self) -> int:
        return len(self.layers)

    def total_kv_bytes(self) -> int:
        return sum(l.memory_bytes() for l in self.layers)

    def clear_recent_raw(self):
        for l in self.layers:
            l.clear_recent_raw()

    def reset(self):
        """Reset all layers and release storage identically to a fresh cache (R8-P1-12)."""
        for l in self.layers:
            l.reset()
        self.layers = []

    def reorder_cache(self, beam_idx: torch.LongTensor):
        for l in self.layers:
            l.batch_select_indices(beam_idx)

    def batch_select_indices(self, indices: torch.Tensor):
        for l in self.layers:
            l.batch_select_indices(indices)

    def batch_repeat_interleave(self, repeats: int):
        for l in self.layers:
            l.batch_repeat_interleave(repeats)

    def crop(self, max_length: int):
        raise NotImplementedError("AllINT4DynamicCache does not support crop() on sealed uint8 KV blocks")

    def batch_split(self, full_batch_size: int, split_size: int, num_splits: int = 0):
        raise NotImplementedError("AllINT4DynamicCache does not support batch_split()")

    @classmethod
    def from_batch_splits(cls, splits, num_hidden_layers: int = 0):
        raise NotImplementedError("AllINT4DynamicCache does not support from_batch_splits()")

    def offload(self):
        raise NotImplementedError("AllINT4DynamicCache does not support offload()")

    def prefetch(self, layer_idx: int, only_non_sliding: bool = True):
        raise NotImplementedError("AllINT4DynamicCache does not support prefetch()")
