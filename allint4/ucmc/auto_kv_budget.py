#!/usr/bin/env python3
"""
Deterministic Zero-OOM Auto-KV-Budget Solver (Pillar #3 of Zero-Tuning AllINT4 Stack).

Eliminates manual `--max-total-tokens` guessing and prevents 128K long-context
transient OOMs by computing an exact byte-level HBM memory ledger per GPU rank:

    weights (incl. Auto-MCKP skip_layers overhead)
  + mamba/GDN recurrent state cache (mamba_slots * mamba_state_bytes_per_slot)
  + SWA bounded replay buffer (if applicable)
  + req_to_token_pool page table (4B * max_running_reqs * max_ctx_len + contiguous copy + split-K workspace)
  + chunked-prefill activation workspace
  + CUDA/XPU decode graph pool
  + allocator fragmentation & 128K FlashMLA/split-K reserve (default 4.0 GiB)
  + KV cache pool (safe_max_total_tokens * kv_bytes_per_token_per_rank)
  <= safety_ceiling_ratio * hbm_gib   (default 0.96 * hbm_gib)

Outputs page-aligned `safe_max_total_tokens`, full JSON memory ledger, and
`check_requested_kv_tokens(...)` OOM risk predictor.
"""
import argparse
import json
import math
import os
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Sequence, Tuple


GIB = float(1024 ** 3)
MIB = float(1024 ** 2)


@dataclass(frozen=True)
class ModelKVSpec:
    model_name: str
    kv_type: str                           # "mla" | "gqa" | "hybrid_gdn"
    num_layers: int
    num_full_kv_layers: int                # Layers holding full KV cache (<= num_layers for hybrid/SWA)
    hidden_size: int
    num_kv_heads: int = 8                  # Used for gqa / hybrid_gdn
    head_dim: int = 128                    # Used for gqa / hybrid_gdn
    kv_lora_rank: int = 512                # Used for mla
    qk_rope_head_dim: int = 64             # Used for mla
    mamba_slots: int = 0                   # Mamba/GDN recurrent cache slots per DP rank
    mamba_state_bytes_per_slot: int = 0    # Exact bytes per Mamba/GDN slot per TP rank
    swa_bytes_per_req: int = 0             # Sliding-window fixed reservation per running req (e.g. MLA-MoE 52.8 MiB)
    kv_scale_overhead_ratio: float = 0.06  # Metadata/scale/alignment overhead for INT8/FP8 KV
    extra_splitk_workspace_gib: float = 1.5  # 128K FlashMLA / split-K transient workspace peak
    sliding_window: int = 0                # Optional SWA window length for cross-context re-accounting
    swa_bytes_per_token_per_rank: float = 0.0  # Optional per-token SWA bytes across all SWA layers


# Verified production architecture presets for our 3 flagship models
FLAGSHIP_KV_SPECS: Dict[str, ModelKVSpec] = {
    "mla_moe_600b": ModelKVSpec(
        model_name="MLA-MoE-600B",
        kv_type="mla",
        num_layers=61,
        num_full_kv_layers=4,  # 4 full-context MLA layers (~2.2-2.4 KB/tok INT8); remaining SWA layers budgeted in swa_bytes_per_req
        hidden_size=5120,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        swa_bytes_per_req=int(52.8 * MIB),
        kv_scale_overhead_ratio=0.04,
        extra_splitk_workspace_gib=1.8,
    ),
    "hybrid_gdn_328b": ModelKVSpec(
        model_name="Hybrid-GDN-MoE-328B",
        kv_type="hybrid_gdn",
        num_layers=46,
        num_full_kv_layers=12,
        hidden_size=5120,
        num_kv_heads=8,
        head_dim=128,
        mamba_slots=160,
        mamba_state_bytes_per_slot=int(48.0 * MIB),
        kv_scale_overhead_ratio=0.06,
        extra_splitk_workspace_gib=1.2,
    ),
    "hybrid_gdn_360b": ModelKVSpec(
        model_name="Hybrid-GDN-MoE-360B",
        kv_type="hybrid_gdn",
        num_layers=48,
        num_full_kv_layers=12,
        hidden_size=5120,
        num_kv_heads=8,
        head_dim=256,
        mamba_slots=384,
        mamba_state_bytes_per_slot=int(26.0 * MIB),
        kv_scale_overhead_ratio=0.06,
        extra_splitk_workspace_gib=1.2,
    ),
}


def _require_finite_float(
    name: str,
    val: Any,
    *,
    min_val: Optional[float] = None,
    strict_min: bool = False,
    max_val: Optional[float] = None,
) -> float:
    if isinstance(val, bool):
        raise ValueError(f"Invalid {name} (boolean not allowed): {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Invalid {name} (must be finite): {val!r}")
    if min_val is not None:
        if strict_min and not (f > min_val):
            raise ValueError(f"Invalid {name} (must be > {min_val}): {val!r}")
        if (not strict_min) and (f < min_val):
            raise ValueError(f"Invalid {name} (must be >= {min_val}): {val!r}")
    if max_val is not None and f > max_val:
        raise ValueError(f"Invalid {name} (must be <= {max_val}): {val!r}")
    return f


def _require_int(name: str, val: Any, *, min_val: int = 0) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Invalid {name} (must be integer >= {min_val}): {val!r}")
    if val < min_val:
        raise ValueError(f"Invalid {name} (must be >= {min_val}): {val!r}")
    return int(val)


def compute_kv_bytes_per_token_per_rank(spec: ModelKVSpec, tp: int, kv_dtype_bytes: float) -> float:
    """Exact per-token KV cache footprint (bytes) on each TP rank."""
    tp_i = _require_int("tp", tp, min_val=1)
    kv_dt = _require_finite_float("kv_dtype_bytes", kv_dtype_bytes, min_val=0.0, strict_min=True)
    n_full = _require_int("spec.num_full_kv_layers", int(spec.num_full_kv_layers), min_val=0)
    overhead = _require_finite_float("spec.kv_scale_overhead_ratio", spec.kv_scale_overhead_ratio, min_val=0.0)
    scale_mult = 1.0 + overhead
    if spec.kv_type == "mla":
        latent = _require_int("spec.kv_lora_rank", int(spec.kv_lora_rank), min_val=0) + _require_int(
            "spec.qk_rope_head_dim", int(spec.qk_rope_head_dim), min_val=0
        )
        if n_full > 0 and latent <= 0:
            raise ValueError(f"Invalid MLA latent width {latent} for num_full_kv_layers={n_full}")
        raw = float(n_full) * float(latent) * kv_dt
        return raw * scale_mult
    if spec.kv_type in ("gqa", "hybrid_gdn"):
        n_kv_h = _require_int("spec.num_kv_heads", int(spec.num_kv_heads), min_val=0)
        hd = _require_int("spec.head_dim", int(spec.head_dim), min_val=0)
        if n_full > 0 and (n_kv_h <= 0 or hd <= 0):
            raise ValueError(f"Invalid GQA/GDN KV geometry (num_kv_heads={n_kv_h}, head_dim={hd})")
        kv_heads_per_rank = max(1, math.ceil(n_kv_h / tp_i)) if n_kv_h > 0 else 0
        raw = 2.0 * float(n_full) * float(kv_heads_per_rank) * float(hd) * kv_dt
        return raw * scale_mult
    raise ValueError(f"Unsupported kv_type: {spec.kv_type}")


def _resolve_swa_bytes_per_req(
    swa_bytes_per_req: float,
    sliding_window: int,
    swa_bytes_per_token_per_rank: float,
    eff_ctx: int,
) -> float:
    """Unified SWA per-request byte resolver shared across budget solver and all checkers."""
    base = max(0.0, float(swa_bytes_per_req or 0.0))
    sw_len = int(sliding_window or 0)
    swa_per_tok = float(swa_bytes_per_token_per_rank or 0.0)
    if sw_len > 0 and swa_per_tok > 0.0:
        eff_window = min(sw_len, eff_ctx) if eff_ctx > 0 else sw_len
        return max(base, float(math.ceil(float(eff_window) * swa_per_tok)))
    return base


def compute_deterministic_kv_budget(
    hbm_gib: float,
    tp: int,
    model_spec: ModelKVSpec,
    weight_bytes_per_rank: float,
    max_ctx_len: int = 131072,
    max_running_reqs: int = 160,
    chunked_prefill_size: int = 4096,
    kv_dtype_bytes: float = 1.0,
    cuda_graph_gib: float = 2.5,
    frag_reserve_gib: float = 4.0,
    safety_ceiling_ratio: float = 0.96,
    page_size: int = 64,
    skip_layers_count: int = 0,
    per_skip_layer_overhead_bytes: float = 0.0,
    kv_bytes_per_token_override: Optional[float] = None,
    cap_max_total_tokens: Optional[int] = None,
    emit_banner: bool = False,
) -> Dict[str, Any]:
    """
    Deterministically solves the exact maximum page-aligned KV cache token budget
    guaranteeing total peak HBM <= safety_ceiling_ratio * hbm_gib (0 OOM risk).
    """
    # R6-P1-01: Unified domain validation across solver, CLI, and independent checker
    hbm_gib = _require_finite_float("hbm_gib", hbm_gib, min_val=0.0, strict_min=True)
    tp = _require_int("tp", tp, min_val=1)
    weight_bytes_per_rank = _require_finite_float("weight_bytes_per_rank", weight_bytes_per_rank, min_val=0.0)
    max_ctx_len = _require_int("max_ctx_len", max_ctx_len, min_val=0)
    max_running_reqs = _require_int("max_running_reqs", max_running_reqs, min_val=0)
    chunked_prefill_size = _require_int("chunked_prefill_size", chunked_prefill_size, min_val=0)
    cuda_graph_gib = _require_finite_float("cuda_graph_gib", cuda_graph_gib, min_val=0.0)
    frag_reserve_gib = _require_finite_float("frag_reserve_gib", frag_reserve_gib, min_val=0.0)
    safety_ceiling_ratio = _require_finite_float(
        "safety_ceiling_ratio", safety_ceiling_ratio, min_val=0.0, strict_min=True, max_val=1.0
    )
    ps = _require_int("page_size", page_size, min_val=1)
    skip_layers_count = _require_int("skip_layers_count", skip_layers_count, min_val=0)
    per_skip_layer_overhead_bytes = _require_finite_float(
        "per_skip_layer_overhead_bytes", per_skip_layer_overhead_bytes, min_val=0.0
    )
    if cap_max_total_tokens is not None:
        cap_max_total_tokens = _require_int("cap_max_total_tokens", cap_max_total_tokens, min_val=0)
    _require_int("model_spec.hidden_size", int(model_spec.hidden_size), min_val=0)
    _require_int("model_spec.mamba_slots", int(model_spec.mamba_slots), min_val=0)
    _require_finite_float("model_spec.mamba_state_bytes_per_slot", model_spec.mamba_state_bytes_per_slot, min_val=0.0)
    _require_finite_float("model_spec.swa_bytes_per_req", model_spec.swa_bytes_per_req, min_val=0.0)
    _require_int("model_spec.sliding_window", int(model_spec.sliding_window), min_val=0)
    _require_finite_float("model_spec.swa_bytes_per_token_per_rank", model_spec.swa_bytes_per_token_per_rank, min_val=0.0)
    _require_finite_float("model_spec.extra_splitk_workspace_gib", model_spec.extra_splitk_workspace_gib, min_val=0.0)

    hbm_bytes = float(hbm_gib) * GIB
    ceiling_bytes = hbm_bytes * float(safety_ceiling_ratio)
    eff_limit_bytes = min(ceiling_bytes, hbm_bytes)

    # 1. Model weights (including Auto-MCKP protected skip_layers overhead)
    eff_weight_bytes = float(weight_bytes_per_rank) + max(0, int(skip_layers_count)) * max(0.0, float(per_skip_layer_overhead_bytes))

    # 2. Mamba / GDN recurrent state cache
    # Reserve at least max(model_spec.mamba_slots, max_running_reqs) slots whenever
    # the model allocates per-slot recurrent state, so concurrency <= max_running_reqs
    # never undercounts active recurrent state slots or creates a cliff at max_running_reqs + 1.
    if model_spec.mamba_state_bytes_per_slot > 0:
        eff_mamba_slots = max(int(model_spec.mamba_slots), max(0, int(max_running_reqs)))
        mamba_bytes = float(eff_mamba_slots) * float(model_spec.mamba_state_bytes_per_slot)
    else:
        eff_mamba_slots = 0
        mamba_bytes = 0.0

    # 3. Sliding-window (SWA) bounded replay buffer (e.g. MLA-MoE-600B 52.8 MiB/req or window * bytes/tok)
    eff_swa_per_req = _resolve_swa_bytes_per_req(
        model_spec.swa_bytes_per_req,
        model_spec.sliding_window,
        model_spec.swa_bytes_per_token_per_rank,
        max_ctx_len,
    )
    swa_bytes = float(max(0, int(max_running_reqs))) * eff_swa_per_req

    # 4. req_to_token_pool page table + transient .contiguous() copy + 128K split-K workspace
    #    Raw table: 4B * max_running_reqs * max_ctx_len; doubled for contiguous staging peak during 128K prefill
    raw_page_table_bytes = 4.0 * float(max_running_reqs) * float(max_ctx_len)
    page_table_and_splitk_bytes = 2.0 * raw_page_table_bytes + float(model_spec.extra_splitk_workspace_gib) * GIB

    # 5. Chunked prefill transient activations (QKV + MLP intermediate + logits staging)
    prefill_ws_bytes = float(chunked_prefill_size) * float(model_spec.hidden_size) * 2.0 * 48.0  # ~48 BF16 buffers

    # 6. CUDA/XPU decode graphs + allocator fragmentation / 128K FlashMLA peak reserve
    graph_bytes = float(cuda_graph_gib) * GIB
    frag_bytes = float(frag_reserve_gib) * GIB

    fixed_non_kv_bytes = (
        eff_weight_bytes
        + mamba_bytes
        + swa_bytes
        + page_table_and_splitk_bytes
        + prefill_ws_bytes
        + graph_bytes
        + frag_bytes
    )

    max_mem_fraction_static = 0.90
    static_cap_bytes = max_mem_fraction_static * hbm_bytes
    static_non_kv_bytes = eff_weight_bytes + mamba_bytes + swa_bytes + 1.0 * GIB
    available_kv_by_ceiling = max(0.0, eff_limit_bytes - fixed_non_kv_bytes)
    available_kv_by_static = max(0.0, static_cap_bytes - static_non_kv_bytes)
    available_kv_bytes = min(available_kv_by_ceiling, available_kv_by_static)
    if kv_bytes_per_token_override is not None:
        kv_b_per_tok = _require_finite_float(
            "kv_bytes_per_token_override", kv_bytes_per_token_override, min_val=0.0, strict_min=True
        )
    else:
        kv_b_per_tok = compute_kv_bytes_per_token_per_rank(model_spec, tp=tp, kv_dtype_bytes=kv_dtype_bytes)
    if (not math.isfinite(kv_b_per_tok)) or kv_b_per_tok <= 0.0:
        raise ValueError(f"Effective kv_bytes_per_token_per_rank must be finite and > 0 (got {kv_b_per_tok!r})")

    raw_tokens = int(math.floor(available_kv_bytes / kv_b_per_tok))
    safe_tokens = (raw_tokens // ps) * ps
    if cap_max_total_tokens is not None and cap_max_total_tokens > 0:
        safe_tokens = min(safe_tokens, (int(cap_max_total_tokens) // ps) * ps)

    kv_pool_bytes = float(safe_tokens) * kv_b_per_tok
    total_projected_bytes = fixed_non_kv_bytes + kv_pool_bytes
    static_reserved_bytes = static_non_kv_bytes + kv_pool_bytes
    while safe_tokens >= ps and (total_projected_bytes > eff_limit_bytes or static_reserved_bytes > static_cap_bytes):
        safe_tokens -= ps
        kv_pool_bytes = float(safe_tokens) * kv_b_per_tok
        total_projected_bytes = fixed_non_kv_bytes + kv_pool_bytes
        static_reserved_bytes = static_non_kv_bytes + kv_pool_bytes
    # Coupled SGLang static HBM reservation (weights + recurrent/SWA + KV pool + 1 GiB runtime pad).
    # Round UP to 4 decimal places (capped at max_mem_fraction_static) so `safe_mem_fraction_static * hbm_bytes`
    # always covers `static_reserved_bytes` whenever `static_cap_feasible` is True.
    static_cap_feasible = bool(static_reserved_bytes <= static_cap_bytes)
    raw_frac = math.ceil((static_reserved_bytes / max(hbm_bytes, 1.0)) * 10000.0) / 10000.0
    safe_mem_fraction_static = round(min(max_mem_fraction_static, max(0.50, raw_frac)), 4)

    ledger = {
        "model_name": model_spec.model_name,
        "kv_type": model_spec.kv_type,
        "tp": int(tp),
        "hbm_gib": round(hbm_gib, 3),
        "safety_ceiling_ratio": float(safety_ceiling_ratio),
        "safety_ceiling_gib": round(ceiling_bytes / GIB, 3),
        "page_size": ps,
        "max_ctx_len": int(max_ctx_len),
        "max_running_reqs": int(max_running_reqs),
        "effective_mamba_slots": int(eff_mamba_slots),
        "chunked_prefill_size": int(chunked_prefill_size),
        "kv_bytes_per_token_per_rank": round(kv_b_per_tok, 2),
        "safe_max_total_tokens": int(safe_tokens),
        "safe_mem_fraction_static": safe_mem_fraction_static,
        "static_cap_feasible": static_cap_feasible,
        "feasible_zero_oom": bool(total_projected_bytes <= eff_limit_bytes and static_cap_feasible and safe_tokens >= max_ctx_len),
        "memory_ledger_bytes": {
            "hbm_bytes": hbm_bytes,
            "safety_ceiling_bytes": ceiling_bytes,
            "static_cap_bytes": static_cap_bytes,
            "static_pad_bytes": 1.0 * GIB,
            "weights_bytes": eff_weight_bytes,
            "fixed_non_kv_bytes": fixed_non_kv_bytes,
            "mamba_bytes": mamba_bytes,
            "swa_bytes": swa_bytes,
            "raw_page_table_bytes": raw_page_table_bytes,
            "page_table_and_splitk_bytes": page_table_and_splitk_bytes,
            "prefill_chunk_workspace_bytes": prefill_ws_bytes,
            "cuda_xpu_graphs_bytes": graph_bytes,
            "frag_and_128k_reserve_bytes": frag_bytes,
            "kv_bytes_per_token_per_rank": kv_b_per_tok,
            "kv_pool_bytes": kv_pool_bytes,
            "projected_static_bytes": static_reserved_bytes,
            "projected_peak_bytes": total_projected_bytes,
        },
        "memory_ledger_gib": {
            "weights_incl_skip_layers": round(eff_weight_bytes / GIB, 3),
            "mamba_gdn_state_cache": round(mamba_bytes / GIB, 3),
            "swa_bounded_buffer": round(swa_bytes / GIB, 3),
            "page_table_raw": round(raw_page_table_bytes / GIB, 3),
            "page_table_and_splitk_peak": round(page_table_and_splitk_bytes / GIB, 3),
            "prefill_chunk_workspace": round(prefill_ws_bytes / GIB, 3),
            "cuda_xpu_graphs": round(graph_bytes / GIB, 3),
            "frag_and_128k_reserve": round(frag_bytes / GIB, 3),
            "fixed_non_kv_total": round(fixed_non_kv_bytes / GIB, 3),
            "kv_pool_allocated": round(kv_pool_bytes / GIB, 3),
            "projected_peak_total": round(total_projected_bytes / GIB, 3),
            "headroom_to_physical_hbm": round((hbm_bytes - total_projected_bytes) / GIB, 3),
        },
        "spec": asdict(model_spec),
    }

    if emit_banner:
        ml = ledger["memory_ledger_gib"]
        print(
            f"[AllINT4 Auto-KV-Budget] model={model_spec.model_name} hbm={hbm_gib:.1f}GiB "
            f"ceiling={ledger['safety_ceiling_gib']:.2f}GiB weights={ml['weights_incl_skip_layers']:.2f}GiB "
            f"fixed_ws={ml['fixed_non_kv_total'] - ml['weights_incl_skip_layers']:.2f}GiB "
            f"-> safe_max_total_tokens={safe_tokens} (kv={ml['kv_pool_allocated']:.2f}GiB, 0 OOM risk)",
            flush=True,
        )
    return ledger


def _reaccount_non_kv_components(
    ledger: Dict[str, Any],
    base_fixed_bytes: float,
    workload_reqs: Optional[int],
    workload_max_ctx: Optional[int],
) -> Tuple[float, float, float]:
    """
    Re-account concurrency- and context-length-dependent non-KV overheads
    (SWA bounded replay buffer, Mamba/GDN recurrent state slots, and req_to_token_pool
    page table + contiguous staging copy) whenever a queried workload exceeds the
    baseline ledger's `(max_running_reqs, max_ctx_len)` reservation.
    Returns `(eff_fixed_bytes, eff_mamba_bytes, eff_swa_bytes)`.
    """
    mb = ledger.get("memory_ledger_bytes") or {}
    spec = ledger.get("spec") or {}
    base_reqs = max(0, int(ledger.get("max_running_reqs", 0)))
    base_ctx = max(0, int(ledger.get("max_ctx_len", 0)))
    raw_swa_per_req = float(spec.get("swa_bytes_per_req", 0) or 0)
    sw_len = int(spec.get("sliding_window", 0) or 0)
    swa_per_tok = float(spec.get("swa_bytes_per_token_per_rank", 0.0) or 0.0)
    base_swa_per_req = _resolve_swa_bytes_per_req(raw_swa_per_req, sw_len, swa_per_tok, base_ctx)
    recorded_swa_bytes = float(mb.get("swa_bytes", float(base_reqs) * base_swa_per_req))
    base_swa_bytes = max(recorded_swa_bytes, float(base_reqs) * base_swa_per_req)
    base_mamba_slots = max(0, int(spec.get("mamba_slots", 0) or 0))
    mamba_per_slot = float(spec.get("mamba_state_bytes_per_slot", 0) or 0)
    eff_base_mamba_slots = max(base_mamba_slots, base_reqs) if mamba_per_slot > 0.0 else base_mamba_slots
    recorded_mamba_bytes = float(mb.get("mamba_bytes", float(base_mamba_slots) * mamba_per_slot))
    base_mamba_bytes = max(recorded_mamba_bytes, float(eff_base_mamba_slots) * mamba_per_slot) if mamba_per_slot > 0.0 else recorded_mamba_bytes
    swa_delta_base = base_swa_bytes - recorded_swa_bytes
    mamba_delta_base = base_mamba_bytes - recorded_mamba_bytes
    if workload_reqs is None and workload_max_ctx is None:
        return base_fixed_bytes + swa_delta_base + mamba_delta_base, base_mamba_bytes, base_swa_bytes

    eff_reqs = max(base_reqs, max(0, int(workload_reqs))) if workload_reqs is not None else base_reqs
    eff_ctx = max(base_ctx, max(0, int(workload_max_ctx))) if workload_max_ctx is not None else base_ctx

    # 1. SWA bounded buffer per running request
    eff_swa_per_req = _resolve_swa_bytes_per_req(raw_swa_per_req, sw_len, swa_per_tok, eff_ctx)
    eff_swa_bytes = max(base_swa_bytes, float(eff_reqs) * eff_swa_per_req)

    # 2. Mamba / GDN / linear recurrent state slots
    if mamba_per_slot > 0.0:
        eff_mamba_slots = max(eff_base_mamba_slots, eff_reqs)
        eff_mamba_bytes = max(base_mamba_bytes, float(eff_mamba_slots) * mamba_per_slot)
    else:
        eff_mamba_bytes = base_mamba_bytes

    # 3. req_to_token_pool page table + contiguous staging copy (2 * 4B * reqs * ctx)
    # R8-P1-01: Always derive baseline raw page table from `(base_reqs, base_ctx)` rather than
    # trusting a potentially inflated/tampered `raw_page_table_bytes` field to mask workload growth.
    base_raw_pt = 4.0 * float(base_reqs) * float(base_ctx)
    eff_raw_pt = max(base_raw_pt, 4.0 * float(eff_reqs) * float(eff_ctx))

    eff_fixed_bytes = (
        base_fixed_bytes
        + (eff_swa_bytes - recorded_swa_bytes)
        + (eff_mamba_bytes - recorded_mamba_bytes)
        + 2.0 * (eff_raw_pt - base_raw_pt)
    )
    return eff_fixed_bytes, eff_mamba_bytes, eff_swa_bytes


def _reaccount_fixed_non_kv_bytes(
    ledger: Dict[str, Any],
    base_fixed_bytes: float,
    workload_reqs: Optional[int],
    workload_max_ctx: Optional[int],
) -> float:
    return _reaccount_non_kv_components(ledger, base_fixed_bytes, workload_reqs, workload_max_ctx)[0]


def check_requested_kv_tokens(
    ledger: Dict[str, Any],
    requested_tokens: int = 0,
    num_requests: Optional[int] = None,
    request_lengths: Optional[Sequence[int]] = None,
    _workload_reqs_override: Optional[int] = None,
    _workload_max_ctx_override: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Deterministically verifies whether a candidate `--max-total-tokens` (or explicit
    per-request length distribution) is SAFE or OOM_RISK using exact whole-page bytes:
      - When `request_lengths` is provided: validates each length >= 0, computes exact
        per-request page-aligned slots `sum(ceil(L / P) * P for L in request_lengths if L > 0)`,
        and sets total logical tokens to `sum(request_lengths)`.
      - Else when `num_requests > 1`: uses the mathematically tight worst-case page-allocation
        upper bound over ALL possible length distributions summing to `T = requested_tokens`
        across `B = num_requests` requests:
            active = min(B, T)
            worst_case_pages = active + (T - active) // page_size   (0 if T == 0)
            allocated_tokens = worst_case_pages * page_size
        and worst-case single-request context length `max_ctx = T` for page-table/SWA
        re-accounting, so neither variable-length fragmentation nor skewed single-request
        context length (e.g. `[T-(B-1), 1, ..., 1]` or `[T, 0, ..., 0]`) can be undercounted.
      - Else (pool-level capacity check ONLY, `num_requests is None` and `request_lengths is None`):
        computes `ceil(T / page_size) * page_size` strictly assuming every active request satisfies
        `len <= ledger["max_ctx_len"]` and concurrency `<= ledger["max_running_reqs"]`. Do NOT treat
        this pool-capacity `SAFE` as a single-request workload verdict when `T > max_ctx_len`; pass
        `num_requests=1` or `request_lengths=[T]` to check a single-request workload of length `T`.
    Concurrency-dependent SWA, recurrent-state, and page-table fixed overheads are
    automatically re-accounted whenever the queried workload exceeds the ledger's
    baseline `(max_running_reqs, max_ctx_len)` reservation.
    """
    mb = ledger.get("memory_ledger_bytes")
    if mb is not None:
        kv_b = _require_finite_float("kv_bytes_per_token_per_rank", mb["kv_bytes_per_token_per_rank"], min_val=0.0, strict_min=True)
        base_fixed_bytes = _require_finite_float("fixed_non_kv_bytes", mb["fixed_non_kv_bytes"], min_val=0.0)
        ceiling_bytes = _require_finite_float("safety_ceiling_bytes", mb["safety_ceiling_bytes"], min_val=0.0, strict_min=True)
        # R7-P1-01 & R8-P1-01: Validate physical HBM, ratio, static cap, and ALL derivable component consistency!
        if "hbm_bytes" in mb:
            hbm_bytes = _require_finite_float("hbm_bytes", mb["hbm_bytes"], min_val=0.0, strict_min=True)
        elif "hbm_gib" in ledger:
            hbm_bytes = _require_finite_float("hbm_gib", ledger["hbm_gib"], min_val=0.0, strict_min=True) * GIB
        else:
            raise ValueError("Ledger memory_ledger_bytes is missing physical HBM capacity (hbm_bytes / hbm_gib)")
        if "hbm_gib" in ledger:
            top_hbm = _require_finite_float("hbm_gib", ledger["hbm_gib"], min_val=0.0, strict_min=True) * GIB
            if abs(hbm_bytes - top_hbm) > 0.002 * GIB:
                raise ValueError(f"Ledger hbm_bytes ({hbm_bytes / GIB:.3f} GiB) contradicts hbm_gib ({top_hbm / GIB:.3f} GiB)")
        if ceiling_bytes > hbm_bytes:
            raise ValueError(
                f"Ledger safety_ceiling_bytes ({ceiling_bytes / GIB:.3f} GiB) exceeds physical hbm_bytes ({hbm_bytes / GIB:.3f} GiB)"
            )
        if "safety_ceiling_ratio" in ledger:
            ratio = _require_finite_float("safety_ceiling_ratio", ledger["safety_ceiling_ratio"], min_val=0.0, strict_min=True, max_val=1.0)
            exp_ceiling = hbm_bytes * ratio
            if abs(ceiling_bytes - exp_ceiling) > max(1.0, 1e-6 * hbm_bytes):
                raise ValueError(
                    f"Ledger safety_ceiling_bytes ({ceiling_bytes / GIB:.3f} GiB) contradicts "
                    f"safety_ceiling_ratio * hbm_bytes ({exp_ceiling / GIB:.3f} GiB)"
                )
        if "safety_ceiling_gib" in ledger:
            top_ceil = _require_finite_float("safety_ceiling_gib", ledger["safety_ceiling_gib"], min_val=0.0, strict_min=True) * GIB
            if abs(ceiling_bytes - top_ceil) > 0.002 * GIB:
                raise ValueError(
                    f"Ledger safety_ceiling_bytes ({ceiling_bytes / GIB:.3f} GiB) contradicts safety_ceiling_gib ({top_ceil / GIB:.3f} GiB)"
                )
        if "static_cap_bytes" in mb:
            sc_b = _require_finite_float("static_cap_bytes", mb["static_cap_bytes"], min_val=0.0, strict_min=True)
            if sc_b > hbm_bytes:
                raise ValueError(f"Ledger static_cap_bytes ({sc_b / GIB:.3f} GiB) exceeds physical hbm_bytes")
            exp_static_cap = 0.90 * hbm_bytes
            if abs(sc_b - exp_static_cap) > max(1.0, 1e-6 * hbm_bytes):
                raise ValueError(
                    f"Ledger static_cap_bytes ({sc_b / GIB:.3f} GiB) contradicts 0.90 * hbm_bytes ({exp_static_cap / GIB:.3f} GiB)"
                )
        if "static_pad_bytes" in mb:
            sp_b = _require_finite_float("static_pad_bytes", mb["static_pad_bytes"], min_val=0.0)
            if abs(sp_b - 1.0 * GIB) > max(1.0, 1e-6 * GIB):
                raise ValueError(f"Ledger static_pad_bytes ({sp_b / GIB:.3f} GiB) contradicts expected 1.000 GiB pad")
        if "kv_bytes_per_token_per_rank" in ledger:
            top_kv_b = _require_finite_float("kv_bytes_per_token_per_rank", ledger["kv_bytes_per_token_per_rank"], min_val=0.0, strict_min=True)
            if abs(kv_b - top_kv_b) > 0.02:
                raise ValueError(f"Ledger kv_bytes_per_token_per_rank ({kv_b}) contradicts top-level ({top_kv_b})")
        base_reqs_v = _require_int("max_running_reqs", ledger.get("max_running_reqs", 0), min_val=0)
        base_ctx_v = _require_int("max_ctx_len", ledger.get("max_ctx_len", 0), min_val=0)
        exp_raw_pt = 4.0 * float(base_reqs_v) * float(base_ctx_v)
        if "raw_page_table_bytes" in mb:
            rec_raw_pt = _require_finite_float("raw_page_table_bytes", mb["raw_page_table_bytes"], min_val=0.0)
            if abs(rec_raw_pt - exp_raw_pt) > max(1.0, 1e-6 * exp_raw_pt):
                raise ValueError(
                    f"Ledger raw_page_table_bytes ({rec_raw_pt:.0f}) contradicts "
                    f"4 * max_running_reqs * max_ctx_len ({exp_raw_pt:.0f})"
                )
        spec_v = ledger.get("spec") or {}
        raw_swa_v = _require_finite_float("spec.swa_bytes_per_req", spec_v.get("swa_bytes_per_req", 0.0) or 0.0, min_val=0.0)
        sw_len_v = _require_int("spec.sliding_window", int(spec_v.get("sliding_window", 0) or 0), min_val=0)
        swa_ptok_v = _require_finite_float("spec.swa_bytes_per_token_per_rank", spec_v.get("swa_bytes_per_token_per_rank", 0.0) or 0.0, min_val=0.0)
        exp_swa_v = float(base_reqs_v) * _resolve_swa_bytes_per_req(raw_swa_v, sw_len_v, swa_ptok_v, base_ctx_v)
        if "swa_bytes" in mb and spec_v:
            rec_swa_v = _require_finite_float("swa_bytes", mb["swa_bytes"], min_val=0.0)
            if abs(rec_swa_v - exp_swa_v) > max(1.0, 1e-6 * exp_swa_v):
                raise ValueError(f"Ledger swa_bytes ({rec_swa_v:.0f}) contradicts spec-derived SWA bytes ({exp_swa_v:.0f})")
        mamba_slots_v = _require_int("spec.mamba_slots", int(spec_v.get("mamba_slots", 0) or 0), min_val=0)
        mamba_pslot_v = _require_finite_float("spec.mamba_state_bytes_per_slot", spec_v.get("mamba_state_bytes_per_slot", 0.0) or 0.0, min_val=0.0)
        exp_mamba_v = float(max(mamba_slots_v, base_reqs_v)) * mamba_pslot_v if mamba_pslot_v > 0.0 else 0.0
        legacy_mamba_v = float(mamba_slots_v) * mamba_pslot_v if mamba_pslot_v > 0.0 else 0.0
        is_complete_modern_mb = ("static_cap_bytes" in mb) and ("weights_bytes" in mb)
        ml_gib_v = ledger.get("memory_ledger_gib") or {}
        # R10-P1-01: On modern ledgers, distinguish MISSING vs EXPLICIT ZERO by requiring ALL
        # mandatory byte & GiB breakdown/derived keys emitted by compute_deterministic_kv_budget().
        if is_complete_modern_mb:
            missing_mb = [
                k for k in (
                    "hbm_bytes",
                    "safety_ceiling_bytes",
                    "static_cap_bytes",
                    "static_pad_bytes",
                    "weights_bytes",
                    "fixed_non_kv_bytes",
                    "mamba_bytes",
                    "swa_bytes",
                    "raw_page_table_bytes",
                    "page_table_and_splitk_bytes",
                    "prefill_chunk_workspace_bytes",
                    "cuda_xpu_graphs_bytes",
                    "frag_and_128k_reserve_bytes",
                    "kv_bytes_per_token_per_rank",
                    "kv_pool_bytes",
                    "projected_static_bytes",
                    "projected_peak_bytes",
                )
                if k not in mb
            ]
            if missing_mb:
                raise ValueError(
                    f"Modern ledger memory_ledger_bytes is missing mandatory fixed_non_kv_bytes / derived key(s): {missing_mb}"
                )
            missing_gib = [
                k for k in (
                    "weights_incl_skip_layers",
                    "mamba_gdn_state_cache",
                    "swa_bounded_buffer",
                    "page_table_raw",
                    "page_table_and_splitk_peak",
                    "prefill_chunk_workspace",
                    "cuda_xpu_graphs",
                    "frag_and_128k_reserve",
                    "fixed_non_kv_total",
                    "kv_pool_allocated",
                    "projected_peak_total",
                    "headroom_to_physical_hbm",
                )
                if k not in ml_gib_v
            ]
            if missing_gib:
                raise ValueError(
                    f"Modern ledger memory_ledger_gib is missing mandatory fixed_non_kv_bytes / derived key(s): {missing_gib}"
                )
        if "mamba_bytes" in mb and spec_v:
            rec_mamba_v = _require_finite_float("mamba_bytes", mb["mamba_bytes"], min_val=0.0)
            mamba_matches_modern = abs(rec_mamba_v - exp_mamba_v) <= max(1.0, 1e-6 * exp_mamba_v)
            mamba_matches_legacy = (not is_complete_modern_mb) and (abs(rec_mamba_v - legacy_mamba_v) <= max(1.0, 1e-6 * legacy_mamba_v))
            if not (mamba_matches_modern or mamba_matches_legacy):
                raise ValueError(f"Ledger mamba_bytes ({rec_mamba_v:.0f}) contradicts spec-derived mamba_bytes ({exp_mamba_v:.0f})")
        w_bytes_v = _require_finite_float("weights_bytes", mb["weights_bytes"], min_val=0.0) if "weights_bytes" in mb else 0.0
        extra_splitk_v = _require_finite_float("spec.extra_splitk_workspace_gib", spec_v.get("extra_splitk_workspace_gib", 0.0) or 0.0, min_val=0.0) * GIB if spec_v else 0.0
        exp_pt_splitk_v = 2.0 * exp_raw_pt + extra_splitk_v
        if "page_table_and_splitk_bytes" in mb:
            rec_pt_sk = _require_finite_float("page_table_and_splitk_bytes", mb["page_table_and_splitk_bytes"], min_val=0.0)
            if abs(rec_pt_sk - exp_pt_splitk_v) > max(1.0, 1e-6 * exp_pt_splitk_v):
                raise ValueError(
                    f"Ledger page_table_and_splitk_bytes ({rec_pt_sk / GIB:.3f} GiB) contradicts "
                    f"2 * raw_page_table + extra_splitk_workspace ({exp_pt_splitk_v / GIB:.3f} GiB)"
                )
        prefill_ws_v = 0.0
        has_prefill_derivation = bool(spec_v and ("chunked_prefill_size" in ledger) and ("hidden_size" in spec_v))
        if has_prefill_derivation:
            cp_v = _require_int("chunked_prefill_size", ledger["chunked_prefill_size"], min_val=0)
            hs_v = _require_int("spec.hidden_size", int(spec_v["hidden_size"]), min_val=0)
            prefill_ws_v = float(cp_v) * float(hs_v) * 2.0 * 48.0
        if "prefill_chunk_workspace_bytes" in mb:
            rec_pf = _require_finite_float("prefill_chunk_workspace_bytes", mb["prefill_chunk_workspace_bytes"], min_val=0.0)
            if has_prefill_derivation:
                if abs(rec_pf - prefill_ws_v) > max(1.0, 1e-6 * prefill_ws_v):
                    raise ValueError(
                        f"Ledger prefill_chunk_workspace_bytes ({rec_pf / GIB:.3f} GiB) contradicts "
                        f"chunked_prefill_size * hidden_size * 96 ({prefill_ws_v / GIB:.3f} GiB)"
                    )
            else:
                prefill_ws_v = rec_pf
        # R9-P1-01 & R10-P1-01: Account for cuda_xpu_graphs and frag_and_128k_reserve (both exact byte and GiB breakdowns)
        # and verify complete component sum & derived-field consistency on modern ledgers!
        graph_or_frag_from_gib = False
        has_legacy_breakdown = (not is_complete_modern_mb) and ("weights_incl_skip_layers" in ml_gib_v)
        if "cuda_xpu_graphs_bytes" in mb:
            graph_v = _require_finite_float("cuda_xpu_graphs_bytes", mb["cuda_xpu_graphs_bytes"], min_val=0.0)
            if "cuda_xpu_graphs" in ml_gib_v:
                gib_g = _require_finite_float("cuda_xpu_graphs", ml_gib_v["cuda_xpu_graphs"], min_val=0.0) * GIB
                if abs(graph_v - gib_g) > 0.002 * GIB:
                    raise ValueError(
                        f"Ledger cuda_xpu_graphs_bytes ({graph_v / GIB:.3f} GiB) contradicts "
                        f"cuda_xpu_graphs ({gib_g / GIB:.3f} GiB)"
                    )
        elif "cuda_xpu_graphs" in ml_gib_v:
            graph_v = _require_finite_float("cuda_xpu_graphs", ml_gib_v["cuda_xpu_graphs"], min_val=0.0) * GIB
            graph_or_frag_from_gib = True
        elif has_legacy_breakdown:
            raise ValueError("Ledger with component breakdowns is missing mandatory cuda_xpu_graphs / cuda_xpu_graphs_bytes key")
        else:
            graph_v = 0.0
        if "frag_and_128k_reserve_bytes" in mb:
            frag_v = _require_finite_float("frag_and_128k_reserve_bytes", mb["frag_and_128k_reserve_bytes"], min_val=0.0)
            if "frag_and_128k_reserve" in ml_gib_v:
                gib_f = _require_finite_float("frag_and_128k_reserve", ml_gib_v["frag_and_128k_reserve"], min_val=0.0) * GIB
                if abs(frag_v - gib_f) > 0.002 * GIB:
                    raise ValueError(
                        f"Ledger frag_and_128k_reserve_bytes ({frag_v / GIB:.3f} GiB) contradicts "
                        f"frag_and_128k_reserve ({gib_f / GIB:.3f} GiB)"
                    )
        elif "frag_and_128k_reserve" in ml_gib_v:
            frag_v = _require_finite_float("frag_and_128k_reserve", ml_gib_v["frag_and_128k_reserve"], min_val=0.0) * GIB
            graph_or_frag_from_gib = True
        elif has_legacy_breakdown:
            raise ValueError("Ledger with component breakdowns is missing mandatory frag_and_128k_reserve / frag_and_128k_reserve_bytes key")
        else:
            frag_v = 0.0
        mamba_floor_v = exp_mamba_v if is_complete_modern_mb else min(exp_mamba_v, legacy_mamba_v)
        min_fixed_v = w_bytes_v + mamba_floor_v + exp_swa_v + exp_pt_splitk_v + prefill_ws_v + graph_v + frag_v
        fixed_tol_v = max(1.0, 1e-6 * min_fixed_v) + (0.002 * GIB if graph_or_frag_from_gib else 0.0)
        if base_fixed_bytes + fixed_tol_v < min_fixed_v:
            raise ValueError(
                f"Ledger fixed_non_kv_bytes ({base_fixed_bytes / GIB:.3f} GiB) is smaller than the sum of mandatory "
                f"non-KV components ({min_fixed_v / GIB:.3f} GiB)"
            )
        if is_complete_modern_mb:
            if abs(base_fixed_bytes - min_fixed_v) > fixed_tol_v:
                raise ValueError(
                    f"Ledger fixed_non_kv_bytes ({base_fixed_bytes / GIB:.3f} GiB) contradicts sum of "
                    f"non-KV component breakdowns ({min_fixed_v / GIB:.3f} GiB)"
                )
            if "fixed_non_kv_total" in ml_gib_v:
                gib_fixed = _require_finite_float("fixed_non_kv_total", ml_gib_v["fixed_non_kv_total"], min_val=0.0) * GIB
                if abs(base_fixed_bytes - gib_fixed) > 0.002 * GIB:
                    raise ValueError(
                        f"Ledger fixed_non_kv_bytes ({base_fixed_bytes / GIB:.3f} GiB) contradicts fixed_non_kv_total ({gib_fixed / GIB:.3f} GiB)"
                    )
            for gib_key, exp_b in (
                ("mamba_gdn_state_cache", exp_mamba_v),
                ("swa_bounded_buffer", exp_swa_v),
                ("page_table_raw", exp_raw_pt),
                ("page_table_and_splitk_peak", exp_pt_splitk_v),
                ("cuda_xpu_graphs", graph_v),
                ("frag_and_128k_reserve", frag_v),
            ):
                if gib_key in ml_gib_v:
                    gib_val = _require_finite_float(gib_key, ml_gib_v[gib_key], min_val=0.0) * GIB
                    if abs(gib_val - exp_b) > 0.002 * GIB:
                        raise ValueError(
                            f"Ledger memory_ledger_gib.{gib_key} ({gib_val / GIB:.3f} GiB) contradicts "
                            f"expected component bytes ({exp_b / GIB:.3f} GiB)"
                        )
            if has_prefill_derivation and "prefill_chunk_workspace" in ml_gib_v:
                gib_pf = _require_finite_float("prefill_chunk_workspace", ml_gib_v["prefill_chunk_workspace"], min_val=0.0) * GIB
                if abs(gib_pf - prefill_ws_v) > 0.002 * GIB:
                    raise ValueError(
                        f"Ledger memory_ledger_gib.prefill_chunk_workspace ({gib_pf / GIB:.3f} GiB) contradicts "
                        f"expected prefill workspace ({prefill_ws_v / GIB:.3f} GiB)"
                    )
            # R10-P1-01: Cross-validate all derived ledger fields so mutating fixed_non_kv_bytes
            # without consistent derived totals/budgets is ALWAYS rejected!
            rec_kv_pool = _require_finite_float("kv_pool_bytes", mb["kv_pool_bytes"], min_val=0.0)
            rec_proj_static = _require_finite_float("projected_static_bytes", mb["projected_static_bytes"], min_val=0.0)
            rec_proj_peak = _require_finite_float("projected_peak_bytes", mb["projected_peak_bytes"], min_val=0.0)
            exp_proj_peak = base_fixed_bytes + rec_kv_pool
            if abs(rec_proj_peak - exp_proj_peak) > max(1.0, 1e-6 * max(rec_proj_peak, exp_proj_peak)):
                raise ValueError(
                    f"Ledger projected_peak_bytes ({rec_proj_peak / GIB:.3f} GiB) contradicts "
                    f"fixed_non_kv_bytes + kv_pool_bytes ({exp_proj_peak / GIB:.3f} GiB)"
                )
            exp_proj_static = w_bytes_v + exp_mamba_v + exp_swa_v + rec_kv_pool + sp_b
            if abs(rec_proj_static - exp_proj_static) > max(1.0, 1e-6 * max(rec_proj_static, exp_proj_static)):
                raise ValueError(
                    f"Ledger projected_static_bytes ({rec_proj_static / GIB:.3f} GiB) contradicts "
                    f"static_non_kv_bytes + kv_pool_bytes ({exp_proj_static / GIB:.3f} GiB)"
                )
            if "safe_max_total_tokens" in ledger:
                ps_v = _require_int("page_size", ledger.get("page_size", 64), min_val=1)
                rec_safe_toks = _require_int("safe_max_total_tokens", ledger["safe_max_total_tokens"], min_val=0)
                if rec_safe_toks % ps_v != 0:
                    raise ValueError(f"Ledger safe_max_total_tokens ({rec_safe_toks}) is not a multiple of page_size ({ps_v})")
                exp_kv_pool = float(rec_safe_toks) * kv_b
                if abs(rec_kv_pool - exp_kv_pool) > max(1.0, 1e-6 * max(rec_kv_pool, exp_kv_pool)):
                    raise ValueError(
                        f"Ledger kv_pool_bytes ({rec_kv_pool / GIB:.3f} GiB) contradicts "
                        f"safe_max_total_tokens * kv_bytes_per_token_per_rank ({exp_kv_pool / GIB:.3f} GiB)"
                    )
                eff_lim_v = min(ceiling_bytes, hbm_bytes)
                static_non_kv_v = w_bytes_v + exp_mamba_v + exp_swa_v + sp_b
                avail_kv_v = min(max(0.0, eff_lim_v - base_fixed_bytes), max(0.0, sc_b - static_non_kv_v))
                max_safe_toks = (int(math.floor(avail_kv_v / kv_b)) // ps_v) * ps_v
                while max_safe_toks >= ps_v and (
                    base_fixed_bytes + float(max_safe_toks) * kv_b > eff_lim_v
                    or static_non_kv_v + float(max_safe_toks) * kv_b > sc_b
                ):
                    max_safe_toks -= ps_v
                if rec_safe_toks > max_safe_toks:
                    raise ValueError(
                        f"Ledger safe_max_total_tokens ({rec_safe_toks}) exceeds available KV budget ({max_safe_toks}) "
                        f"derived from fixed_non_kv_bytes and static_cap_bytes"
                    )
                exp_static_feas = bool(rec_proj_static <= sc_b)
                if "static_cap_feasible" in ledger and abs(rec_proj_static - sc_b) > max(1.0, 1e-6 * sc_b):
                    if bool(ledger["static_cap_feasible"]) != exp_static_feas:
                        raise ValueError("Ledger static_cap_feasible contradicts projected_static_bytes <= static_cap_bytes")
                if (
                    "feasible_zero_oom" in ledger
                    and abs(rec_proj_peak - eff_lim_v) > max(1.0, 1e-6 * eff_lim_v)
                    and abs(rec_proj_static - sc_b) > max(1.0, 1e-6 * sc_b)
                ):
                    exp_feas = bool(rec_proj_peak <= eff_lim_v and exp_static_feas and rec_safe_toks >= base_ctx_v)
                    if bool(ledger["feasible_zero_oom"]) and (not exp_feas):
                        raise ValueError(
                            "Ledger feasible_zero_oom contradicts projected_peak_bytes / static_cap_feasible / safe_max_total_tokens"
                        )
            for gib_key, exp_b in (
                ("kv_pool_allocated", rec_kv_pool),
                ("projected_peak_total", rec_proj_peak),
                ("headroom_to_physical_hbm", hbm_bytes - rec_proj_peak),
            ):
                gib_val = _require_finite_float(gib_key, ml_gib_v[gib_key]) * GIB
                if abs(gib_val - exp_b) > 0.002 * GIB:
                    raise ValueError(
                        f"Ledger memory_ledger_gib.{gib_key} ({gib_val / GIB:.3f} GiB) contradicts "
                        f"derived byte value ({exp_b / GIB:.3f} GiB)"
                    )
        if "weights_bytes" in mb and "weights_incl_skip_layers" in ml_gib_v:
            gib_w = _require_finite_float("weights_incl_skip_layers", ml_gib_v["weights_incl_skip_layers"], min_val=0.0) * GIB
            if abs(w_bytes_v - gib_w) > 0.002 * GIB:
                raise ValueError(
                    f"Ledger weights_bytes ({w_bytes_v / GIB:.3f} GiB) contradicts weights_incl_skip_layers ({gib_w / GIB:.3f} GiB)"
                )
    else:
        kv_b = _require_finite_float("kv_bytes_per_token_per_rank", ledger["kv_bytes_per_token_per_rank"], min_val=0.0, strict_min=True)
        ml_gib_leg = ledger.get("memory_ledger_gib") or {}
        base_fixed_bytes = _require_finite_float("fixed_non_kv_total", float(ml_gib_leg["fixed_non_kv_total"]) * GIB, min_val=0.0)
        comp_sum_gib = 0.0
        if "weights_incl_skip_layers" in ml_gib_leg:
            for req_leg_key in ("cuda_xpu_graphs", "frag_and_128k_reserve"):
                if req_leg_key not in ml_gib_leg:
                    raise ValueError(
                        f"Legacy ledger memory_ledger_gib with component breakdowns is missing mandatory {req_leg_key} key"
                    )
        for comp_key in (
            "weights_incl_skip_layers",
            "mamba_gdn_state_cache",
            "swa_bounded_buffer",
            "page_table_and_splitk_peak",
            "prefill_chunk_workspace",
            "cuda_xpu_graphs",
            "frag_and_128k_reserve",
        ):
            if comp_key in ml_gib_leg:
                comp_sum_gib += _require_finite_float(comp_key, ml_gib_leg[comp_key], min_val=0.0)
        if comp_sum_gib > 0.0 and (base_fixed_bytes + 0.005 * GIB < comp_sum_gib * GIB):
            raise ValueError(
                f"Legacy ledger fixed_non_kv_total ({base_fixed_bytes / GIB:.3f} GiB) is smaller than the sum of "
                f"its component breakdowns ({comp_sum_gib:.3f} GiB)"
            )
        ceiling_bytes = _require_finite_float("safety_ceiling_gib", float(ledger["safety_ceiling_gib"]) * GIB, min_val=0.0, strict_min=True)
        hbm_bytes = _require_finite_float("hbm_gib", ledger.get("hbm_gib", 0.0), min_val=0.0, strict_min=True) * GIB
        if ceiling_bytes > hbm_bytes + 0.002 * GIB:
            raise ValueError(
                f"Legacy ledger safety_ceiling_gib ({ceiling_bytes / GIB:.3f}) exceeds physical hbm_gib ({hbm_bytes / GIB:.3f})"
            )
        if "safety_ceiling_ratio" in ledger:
            ratio = _require_finite_float("safety_ceiling_ratio", ledger["safety_ceiling_ratio"], min_val=0.0, strict_min=True, max_val=1.0)
            exp_ceiling = hbm_bytes * ratio
            if abs(ceiling_bytes - exp_ceiling) > 0.003 * GIB:
                raise ValueError(
                    f"Legacy ledger safety_ceiling_gib ({ceiling_bytes / GIB:.3f}) contradicts "
                    f"safety_ceiling_ratio * hbm_gib ({exp_ceiling / GIB:.3f})"
                )
    ps = _require_int("page_size", ledger.get("page_size", 64), min_val=1)
    workload_reqs: Optional[int] = _workload_reqs_override
    workload_max_ctx: Optional[int] = _workload_max_ctx_override
    if request_lengths is not None:
        lengths = []
        for raw_len in request_lengths:
            lengths.append(_require_int("request_length", raw_len, min_val=0))
        logical_tokens = sum(lengths)
        allocated_tokens = sum(((L + ps - 1) // ps) * ps for L in lengths if L > 0)
        eff_num_requests: Optional[int] = len(lengths)
        alloc_mode = "exact_request_lengths"
        if workload_reqs is None:
            workload_reqs = len(lengths)
        if workload_max_ctx is None:
            workload_max_ctx = max(lengths) if lengths else 0
    else:
        if num_requests is not None:
            _require_int("num_requests", num_requests, min_val=0)
        logical_tokens = _require_int("requested_tokens", requested_tokens, min_val=0)
        req_int = logical_tokens
        if num_requests is not None and int(num_requests) == 0 and req_int > 0:
            raise ValueError(f"Contradictory workload: num_requests=0 with positive requested_tokens={req_int}")
        if req_int == 0:
            allocated_tokens = 0
            eff_num_requests = int(num_requests) if (num_requests is not None and int(num_requests) > 0) else None
            alloc_mode = "worst_case_num_requests" if eff_num_requests is not None else "pool_aligned"
        elif num_requests is not None and int(num_requests) > 1:
            reqs = int(num_requests)
            active = min(reqs, req_int)
            worst_case_pages = active + (req_int - active) // ps
            allocated_tokens = worst_case_pages * ps
            eff_num_requests = reqs
            alloc_mode = "worst_case_num_requests"
        else:
            # Paged KV allocators reserve whole pages (ceil(req_tokens / page_size) * page_size)
            allocated_tokens = ((req_int + ps - 1) // ps) * ps
            eff_num_requests = int(num_requests) if (num_requests is not None and int(num_requests) > 0) else None
            alloc_mode = "single_request_workload" if eff_num_requests == 1 else "pool_capacity_within_max_ctx"
        if num_requests is not None:
            reqs_i = int(num_requests)
            if workload_reqs is None:
                workload_reqs = reqs_i
            if workload_max_ctx is None and reqs_i > 0 and req_int > 0:
                # True worst-case single-request context length over all distributions
                # summing to `req_int` across `reqs_i` requests (covers both [T-(B-1), 1, ...]
                # and [T, 0, ...]).
                workload_max_ctx = req_int
    fixed_bytes, eff_mamba_bytes, eff_swa_bytes = _reaccount_non_kv_components(
        ledger,
        base_fixed_bytes,
        workload_reqs=workload_reqs,
        workload_max_ctx=workload_max_ctx,
    )
    req_kv_bytes = float(allocated_tokens) * kv_b
    proj_bytes = fixed_bytes + req_kv_bytes
    eff_limit_bytes = min(ceiling_bytes, hbm_bytes) if hbm_bytes > 0.0 else ceiling_bytes
    peak_overflow_bytes = proj_bytes - eff_limit_bytes
    # R5-P1-02: For GiB-only legacy ledgers lacking exact `memory_ledger_bytes`, account for
    # 3-decimal GiB rounding on fixed_non_kv_total and ceiling/HBM (+/-0.0005 GiB each) plus
    # 2-decimal rounding on kv_bytes_per_token_per_rank (+/-0.005 B/tok); NEVER return SAFE
    # inside the rounding uncertainty band!
    peak_unverified = False
    if mb is None:
        peak_round_err = 0.0005 * GIB + 0.0005 * GIB + float(allocated_tokens) * 0.005
        if peak_overflow_bytes <= 0.0 and (peak_overflow_bytes + peak_round_err) > 0.0:
            peak_unverified = True
    # Jointly enforce coupled static HBM reservation cap (weights + mamba + swa + kv_pool + 1 GiB pad <= static_cap_bytes)
    # matching compute_deterministic_kv_budget() identically!
    # R4-P1-01 & R5-P1-02: Reconstruct legacy static cap conservatively and include rounding uncertainty
    # on weights_incl_skip_layers (+/-0.0005 GiB), hbm_gib (+/-0.0005 GiB), and kv_b (+/-0.005 B/tok).
    static_unverified = False
    ml_gib = ledger.get("memory_ledger_gib") or {}
    if mb is not None and "static_cap_bytes" in mb and "weights_bytes" in mb:
        static_cap_bytes = float(mb["static_cap_bytes"])
        weights_bytes = float(mb["weights_bytes"])
        static_pad_bytes = float(mb.get("static_pad_bytes", 1.0 * GIB))
        proj_static_bytes = weights_bytes + eff_mamba_bytes + eff_swa_bytes + req_kv_bytes + static_pad_bytes
        static_overflow_bytes = proj_static_bytes - static_cap_bytes
    elif hbm_bytes > 0.0 and "weights_incl_skip_layers" in ml_gib:
        static_cap_bytes = 0.90 * hbm_bytes
        weights_est_bytes = float(ml_gib["weights_incl_skip_layers"]) * GIB
        static_pad_bytes = 1.0 * GIB
        proj_static_bytes = weights_est_bytes + eff_mamba_bytes + eff_swa_bytes + req_kv_bytes + static_pad_bytes
        static_overflow_bytes = proj_static_bytes - static_cap_bytes
        # Worst-case rounding band of legacy fields
        static_round_err = 0.0005 * GIB + (0.0 if (mb is not None and "hbm_bytes" in mb) else 0.90 * 0.0005 * GIB) + (0.0 if (mb is not None and "kv_bytes_per_token_per_rank" in mb) else float(allocated_tokens) * 0.005)
        if static_overflow_bytes <= 0.0 and (static_overflow_bytes + static_round_err) > 0.0:
            static_unverified = True
    else:
        static_cap_bytes = 0.90 * hbm_bytes if hbm_bytes > 0.0 else ceiling_bytes
        proj_static_bytes = 0.0
        static_overflow_bytes = 0.0
        static_unverified = True
    overflow_bytes = max(peak_overflow_bytes, static_overflow_bytes)
    proj_gib = proj_bytes / GIB
    ceiling_gib = ceiling_bytes / GIB
    overflow_gib = overflow_bytes / GIB
    base_ctx_l = max(0, int(ledger.get("max_ctx_len", 0)))
    base_reqs_l = max(0, int(ledger.get("max_running_reqs", 0)))
    is_workload = (
        request_lengths is not None
        or num_requests is not None
        or _workload_reqs_override is not None
        or _workload_max_ctx_override is not None
    )
    if overflow_bytes > 0.0:
        verdict = "OOM_RISK"
    elif static_unverified or peak_unverified:
        verdict = "UNVERIFIED_LEGACY_LEDGER"
    else:
        verdict = "SAFE"
    out = {
        "requested_tokens": int(logical_tokens),
        "allocated_tokens_page_aligned": int(allocated_tokens),
        "page_size": ps,
        "allocation_mode": alloc_mode,
        "scope": "workload_requests" if is_workload else "pool_capacity_within_ledger_max_ctx",
        "projected_peak_bytes": proj_bytes,
        "safety_ceiling_bytes": ceiling_bytes,
        "projected_static_bytes": proj_static_bytes,
        "static_cap_bytes": static_cap_bytes,
        "static_overflow_bytes": max(0.0, static_overflow_bytes),
        "peak_overflow_bytes": max(0.0, peak_overflow_bytes),
        "overflow_bytes": max(0.0, overflow_bytes),
        "projected_peak_gib": round(proj_gib, 3),
        "projected_static_gib": round(proj_static_bytes / GIB, 3),
        "static_cap_gib": round(static_cap_bytes / GIB, 3),
        "safety_ceiling_gib": round(ceiling_gib, 3),
        "overflow_gib": round(max(0.0, overflow_gib), 3),
        "verdict": verdict,
    }
    if not is_workload:
        out["assumed_max_ctx_len"] = base_ctx_l
        out["assumed_max_running_reqs"] = base_reqs_l
        out["single_request_within_max_ctx"] = bool(logical_tokens <= base_ctx_l)
    if eff_num_requests is not None:
        out["num_requests"] = eff_num_requests
    return out


def check_concurrent_kv_workload(
    ledger: Dict[str, Any],
    max_ctx_len: int,
    max_running_reqs: int,
) -> Dict[str, Any]:
    """
    Deterministically verifies full-concurrency paged KV capacity for `max_running_reqs`
    independent sequences of equal length `max_ctx_len`, where each sequence reserves whole pages:
        per_req_aligned_tokens = ceil(max_ctx_len / page_size) * page_size
        total_aligned_slots    = max_running_reqs * per_req_aligned_tokens
    """
    ps = _require_int("page_size", ledger.get("page_size", 64), min_val=1)
    ctx = _require_int("max_ctx_len", max_ctx_len, min_val=0)
    reqs = _require_int("max_running_reqs", max_running_reqs, min_val=0)
    per_req_aligned = ((ctx + ps - 1) // ps) * ps if ctx > 0 else 0
    total_tokens = ctx * reqs
    total_aligned = reqs * per_req_aligned
    res = check_requested_kv_tokens(
        ledger,
        total_aligned,
        _workload_reqs_override=reqs,
        _workload_max_ctx_override=ctx,
    )
    res["requested_tokens"] = total_tokens
    res["allocation_mode"] = "equal_length_concurrent"
    if reqs > 0:
        res["num_requests"] = reqs
    res["max_ctx_len"] = ctx
    res["max_running_reqs"] = reqs
    res["per_req_tokens_page_aligned"] = per_req_aligned
    return res


def resolve_auto_kv_budget(
    preset_or_spec: Any,
    env_override_keys: Sequence[str] = ("AUTO_KV_MAX_TOTAL_TOKENS", "ALLINT4_MAX_TOTAL_TOKENS"),
    **budget_kwargs: Any,
) -> Dict[str, Any]:
    """
    Runtime resolver for SGLang launchers:
      1. Explicit operator env override if set (still attaches deterministic OOM-risk check!).
      2. Otherwise returns `safe_max_total_tokens` computed by `compute_deterministic_kv_budget`.
    """
    spec = FLAGSHIP_KV_SPECS[preset_or_spec] if isinstance(preset_or_spec, str) else preset_or_spec
    ledger = compute_deterministic_kv_budget(model_spec=spec, **budget_kwargs)
    auto_budget_feasible = bool(ledger["feasible_zero_oom"])

    for key in env_override_keys:
        val = os.environ.get(key, "").strip()
        if val:
            req = int(val)
            chk = check_requested_kv_tokens(ledger, req)
            eff_safe = bool(chk["verdict"] == "SAFE")
            return {
                "max_total_tokens": req,
                "source": f"env_override:{key}",
                "safety_check": chk,
                "auto_budget_feasible": auto_budget_feasible,
                "effective_request_safe": eff_safe,
                "ledger": ledger,
            }
    safe_toks = int(ledger["safe_max_total_tokens"])
    chk = check_requested_kv_tokens(ledger, safe_toks)
    eff_safe = bool(chk["verdict"] == "SAFE")
    return {
        "max_total_tokens": safe_toks,
        "source": "deterministic_auto_kv_budget",
        "safety_check": chk,
        "auto_budget_feasible": auto_budget_feasible,
        "effective_request_safe": eff_safe,
        "ledger": ledger,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Deterministic Zero-OOM Auto-KV-Budget Solver CLI")
    ap.add_argument("--preset", choices=sorted(FLAGSHIP_KV_SPECS.keys()), required=True)
    ap.add_argument("--hbm-gib", type=float, default=96.0)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--weight-gib", type=float, required=True)
    ap.add_argument("--max-ctx-len", type=int, default=131072)
    ap.add_argument("--max-running-reqs", type=int, default=160)
    ap.add_argument("--chunked-prefill-size", type=int, default=4096)
    ap.add_argument("--kv-dtype-bytes", type=float, default=1.0)
    ap.add_argument("--skip-layers-count", type=int, default=0)
    ap.add_argument("--per-skip-layer-gib", type=float, default=0.15)
    ap.add_argument("--cap-tokens", type=int, default=0)
    ap.add_argument("--check-tokens", type=int, default=0)
    args = ap.parse_args()

    if args.check_tokens < 0:
        raise ValueError(f"Invalid --check-tokens (must be >= 0): {args.check_tokens}")
    if args.cap_tokens < 0:
        raise ValueError(f"Invalid --cap-tokens (must be >= 0): {args.cap_tokens}")
    res = resolve_auto_kv_budget(
        preset_or_spec=args.preset,
        hbm_gib=args.hbm_gib,
        tp=args.tp,
        weight_bytes_per_rank=args.weight_gib * GIB,
        max_ctx_len=args.max_ctx_len,
        max_running_reqs=args.max_running_reqs,
        chunked_prefill_size=args.chunked_prefill_size,
        kv_dtype_bytes=args.kv_dtype_bytes,
        skip_layers_count=args.skip_layers_count,
        per_skip_layer_overhead_bytes=args.per_skip_layer_gib * GIB,
        cap_max_total_tokens=(args.cap_tokens or None),
        emit_banner=True,
    )
    if args.check_tokens > 0:
        res["requested_check"] = check_requested_kv_tokens(res["ledger"], args.check_tokens)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
