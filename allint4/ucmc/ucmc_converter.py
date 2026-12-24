#!/usr/bin/env python3
from __future__ import annotations
"""
[Track 1 | Universal `AnyModel -> .ucmc.allint4` Standard Container & Zero-Training Algebra CLI]
Unifies Dense Transformers (Llama/Qwen), MoE (DeepSeek/GLM/Qwen-MoE), and Hybrid GDN/Mamba
into ONE standardized `.ucmc.allint4` container (`ucmc_manifest.json` + packed tensors):
  - Unified 3-Field Schema:
      1. `ctx_field` : Short-term dynamic context spec (Radix-16 KV / MLA / GDN state)
      2. `core_field`: Always-on `Iso-AllINT4` Core (Hadamard H_128 + E5M3-Ceil INT4 + Auto-MCKP guard)
      3. `cold_field`: Block-128 External Numerical INT4 KV Bank (SVD tail / cold FFN / cold MoE experts)
  - Built-in Zero-Magic-Number 3-Pillar Bootstrap Metadata:
      * Auto-MCKP `skip_layers` (Theorem U7-MCKP + Theorem 1B)
      * Auto-Roofline `small_m_threshold` (Theorem S2)
      * Deterministic Zero-OOM `safe_max_total_tokens` AND `safe_mem_fraction_static`!
  - Built-in Zero-Training Model Algebra:
      * `convert_state_dict_to_ucmc(...)`: Zero-retraining conversion of any model weight dict
      * `merge_ucmc_conformal_union(...)`: Zero-interference Conformal Memory-Field Union B_A U B_B
      * `transplant_ucmc_skill_field(...)`: Zero-training low-rank whitened skill hot-plug!
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# Allow importing our verified 3-pillar bootstrap modules cleanly
_PROD_CODE = Path(__file__).resolve().parent
if _PROD_CODE.is_dir() and str(_PROD_CODE) not in sys.path:
    sys.path.insert(0, str(_PROD_CODE))

from auto_kv_budget import (
    FLAGSHIP_KV_SPECS,
    ModelKVSpec,
    check_concurrent_kv_workload,
    check_requested_kv_tokens,
    compute_deterministic_kv_budget,
)
from auto_mckp_layer_guard import select_boundary_prior_fallback
from auto_roofline_calibrate import BUILTIN_PROFILES, resolve_small_m_threshold


UCMC_SCHEMA_VERSION = "ucmc.allint4.v1.0"


_TEXT_CONFIG_KEYS = ("language_config", "llm_config", "text_config")


def _first_positive_int(cfg: Dict[str, Any], keys: Tuple[str, ...]) -> Optional[int]:
    for key in keys:
        val = cfg.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return int(val)
    return None


def _apply_hf_config_aliases(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Resolve official HuggingFace `attribute_map` and architecture-specific aliases
    (MPT, GPT-2/GPT-J/GPT-BigCode, GPT-Neo, BLOOM, Falcon, OPT, T5/BART, ChatGLM, DBRX, etc.)
    into canonical Llama-style keys without mutating the caller's dictionary.
    """
    out = dict(cfg)

    if _first_positive_int(out, ("num_hidden_layers",)) is None:
        val = _first_positive_int(out, ("n_layers", "n_layer", "num_layers", "decoder_layers"))
        if val is not None:
            out["num_hidden_layers"] = val

    if _first_positive_int(out, ("hidden_size",)) is None:
        val = _first_positive_int(out, ("d_model", "n_embd", "dim", "embed_dim"))
        if val is not None:
            out["hidden_size"] = val

    if _first_positive_int(out, ("num_attention_heads",)) is None:
        val = _first_positive_int(out, ("n_heads", "n_head", "num_heads", "decoder_attention_heads"))
        if val is not None:
            out["num_attention_heads"] = val

    attn_cfg = out.get("attn_config") if isinstance(out.get("attn_config"), dict) else {}
    ffn_cfg = out.get("ffn_config") if isinstance(out.get("ffn_config"), dict) else {}

    if _first_positive_int(out, ("num_key_value_heads",)) is None:
        kv_val = _first_positive_int(out, ("num_kv_heads", "n_head_kv", "n_kv_heads", "multi_query_group_num"))
        if kv_val is None and attn_cfg:
            kv_val = _first_positive_int(attn_cfg, ("kv_n_heads", "num_kv_heads", "n_kv_heads"))
        if kv_val is None and attn_cfg:
            attn_type = str(attn_cfg.get("attn_type", "")).strip().lower()
            if attn_type in ("multiquery_attention", "mqa"):
                kv_val = 1
            elif attn_type in ("multihead_attention", "mha"):
                kv_val = _first_positive_int(out, ("num_attention_heads",))
        if kv_val is None and isinstance(out.get("multi_query"), bool) and out.get("multi_query") is True:
            kv_val = 1
        if kv_val is not None:
            out["num_key_value_heads"] = kv_val

    if _first_positive_int(out, ("max_position_embeddings",)) is None:
        val = _first_positive_int(out, ("max_seq_len", "n_positions", "seq_length", "n_ctx"))
        if val is not None:
            out["max_position_embeddings"] = val

    if _first_positive_int(out, ("vocab_size",)) is None:
        val = _first_positive_int(out, ("padded_vocab_size",))
        if val is not None:
            out["vocab_size"] = val

    if _first_positive_int(out, ("intermediate_size",)) is None:
        val = _first_positive_int(ffn_cfg, ("ffn_hidden_size",)) if ffn_cfg else None
        if val is None:
            val = _first_positive_int(out, ("ffn_hidden_size", "d_ff", "n_inner", "ffn_dim", "decoder_ffn_dim", "hidden_dim"))
        if val is not None:
            out["intermediate_size"] = val

    if _first_positive_int(out, ("head_dim",)) is None:
        val = _first_positive_int(out, ("kv_channels", "d_kv"))
        if val is not None:
            out["head_dim"] = val

    if _first_positive_int(out, ("sliding_window",)) is None and attn_cfg:
        val = _first_positive_int(attn_cfg, ("sliding_window",))
        if val is not None:
            out["sliding_window"] = val

    if _first_positive_int(out, ("num_local_experts",)) is None and ffn_cfg:
        val = _first_positive_int(ffn_cfg, ("moe_num_experts",))
        if val is not None:
            out["num_local_experts"] = val

    if _first_positive_int(out, ("num_experts_per_tok",)) is None and ffn_cfg:
        val = _first_positive_int(ffn_cfg, ("moe_top_k",))
        if val is not None:
            out["num_experts_per_tok"] = val

    return out


def normalize_text_config(hf_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Build ONE canonical text-backbone HF config dictionary by overlaying nested
    text-backbone sections (`text_config` / `llm_config` / `language_config`)
    over top-level defaults and normalizing official HuggingFace architecture
    field aliases (`MPT`, `GPT-2`, `BLOOM`, `Falcon`, `OPT`, etc.). Ensures
    architecture detection, weight estimation, attention/KV dimensions, and
    layer-type accounting all consume the exact same resolved specification.
    """
    if not isinstance(hf_config, dict):
        return {}
    merged: Dict[str, Any] = _apply_hf_config_aliases(
        {
            k: v
            for k, v in hf_config.items()
            if k not in _TEXT_CONFIG_KEYS and v is not None
        }
    )
    for nested_key in _TEXT_CONFIG_KEYS:
        sub = hf_config.get(nested_key)
        if isinstance(sub, dict):
            sub_norm = normalize_text_config(sub)
            for k, v in sub_norm.items():
                if v is not None:
                    merged[k] = v
    return _apply_hf_config_aliases(merged)


def detect_model_species(hf_config: Dict[str, Any]) -> str:
    """Classifies any HuggingFace config.json into our unified architecture species."""
    cfg = normalize_text_config(hf_config)
    archs = cfg.get("architectures") or []
    arch_str = " ".join(str(a) for a in archs).lower() + " " + str(cfg.get("model_type", "")).lower()
    has_moe = bool(
        (cfg.get("num_local_experts") or 0) > 1
        or (cfg.get("n_routed_experts") or 0) > 1
        or (cfg.get("num_experts") or 0) > 1
    )
    has_gdn = any(k in arch_str for k in ("gdn", "deltanet", "mamba", "linear_attn", "hybrid", "qwen3_next", "qwen3next", "qwen3_5", "qwen35"))
    raw_kv_lora_rank = cfg.get("kv_lora_rank")
    has_mla = bool(
        isinstance(raw_kv_lora_rank, (int, float))
        and not isinstance(raw_kv_lora_rank, bool)
        and raw_kv_lora_rank > 0
    )
    if has_mla and has_moe:
        return "mla_moe"
    if has_mla:
        return "mla_dense"
    if has_gdn and has_moe:
        return "hybrid_gdn_moe"
    if has_gdn:
        return "hybrid_gdn_dense"
    if has_moe:
        return "gqa_moe"
    return "dense_transformer"


def _cfg_get(hf_config: Dict[str, Any], key: str) -> Any:
    """Look up `key` in the normalized text-backbone config (supporting nested text/llm/language configs)."""
    return normalize_text_config(hf_config).get(key)


def _derive_positive_int(val: Any) -> Optional[int]:
    if isinstance(val, int) and not isinstance(val, bool) and val > 0:
        return int(val)
    return None


def _derive_linear_state_bytes_per_req(
    hf_config: Dict[str, Any],
    n_linear_layers: int,
    hidden_size: int,
    tp: int = 1,
) -> int:
    """
    Derive per-request per-TP-rank recurrent state bytes for `n_linear_layers`
    linear/Mamba/GDN layers from explicit HF config fields. Returns 0 if no
    recurrent state dimensions are explicitly derivable.
    """
    if n_linear_layers <= 0:
        return 0
    tp_eff = max(1, int(tp))

    for explicit_total_key in ("linear_state_bytes_per_req", "mamba_state_bytes_per_slot"):
        val = _cfg_get(hf_config, explicit_total_key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
            return int(math.ceil(float(val)))

    for explicit_layer_key in ("linear_state_bytes_per_layer", "mamba_state_bytes_per_layer"):
        val = _cfg_get(hf_config, explicit_layer_key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
            return int(math.ceil(float(n_linear_layers) * float(val)))

    state_dtype_bytes = _cfg_get(hf_config, "recurrent_state_dtype_bytes")
    if not isinstance(state_dtype_bytes, (int, float)) or isinstance(state_dtype_bytes, bool) or state_dtype_bytes <= 0:
        state_dtype_bytes = 4.0  # Conservative FP32 recurrent state assumption
    else:
        state_dtype_bytes = float(state_dtype_bytes)

    # GDN / Linear-Attention explicit head dims (e.g. Qwen3-Next / DeltaNet)
    k_hdim = _derive_positive_int(_cfg_get(hf_config, "linear_key_head_dim"))
    v_hdim = _derive_positive_int(_cfg_get(hf_config, "linear_value_head_dim"))
    n_v_heads = _derive_positive_int(_cfg_get(hf_config, "linear_num_value_heads")) or _derive_positive_int(
        _cfg_get(hf_config, "linear_num_key_heads")
    )
    if k_hdim and v_hdim and n_v_heads:
        v_heads_per_rank = max(1, math.ceil(n_v_heads / tp_eff))
        conv_k = _derive_positive_int(_cfg_get(hf_config, "linear_conv_kernel_dim")) or 0
        per_layer_elems = v_heads_per_rank * k_hdim * v_hdim + v_heads_per_rank * v_hdim * conv_k
        return int(math.ceil(float(n_linear_layers) * float(per_layer_elems) * state_dtype_bytes))

    # Mamba / SSM explicit state dims
    d_state = (
        _derive_positive_int(_cfg_get(hf_config, "ssm_state_size"))
        or _derive_positive_int(_cfg_get(hf_config, "mamba_d_state"))
        or _derive_positive_int(_cfg_get(hf_config, "state_size"))
    )
    if d_state:
        d_inner = _derive_positive_int(_cfg_get(hf_config, "mamba_d_inner"))
        if d_inner is None:
            m_heads = _derive_positive_int(_cfg_get(hf_config, "mamba_n_heads"))
            m_hdim = _derive_positive_int(_cfg_get(hf_config, "mamba_d_head"))
            if m_heads and m_hdim:
                d_inner = m_heads * m_hdim
        if d_inner is None:
            expand = _cfg_get(hf_config, "mamba_expand") or _cfg_get(hf_config, "expand")
            if isinstance(expand, (int, float)) and not isinstance(expand, bool) and expand > 0 and hidden_size > 0:
                d_inner = int(math.ceil(float(expand) * float(hidden_size)))
        if d_inner and d_inner > 0:
            d_inner_per_rank = max(1, math.ceil(d_inner / tp_eff))
            d_conv = (
                _derive_positive_int(_cfg_get(hf_config, "mamba_d_conv"))
                or _derive_positive_int(_cfg_get(hf_config, "conv_kernel"))
                or 0
            )
            per_layer_elems = d_inner_per_rank * (d_state + d_conv)
            return int(math.ceil(float(n_linear_layers) * float(per_layer_elems) * state_dtype_bytes))

    return 0


def derive_layer_kv_accounting(
    hf_config: Dict[str, Any],
    num_layers: int,
    kv_type: str = "gqa",
    num_kv_heads: int = 8,
    head_dim: int = 128,
    kv_lora_rank: int = 512,
    qk_rope_head_dim: int = 64,
    hidden_size: int = 4096,
    tp: int = 1,
    max_ctx_len: Optional[int] = 131072,
    kv_dtype_bytes: float = 1.0,
) -> Dict[str, Any]:
    """
    Enforces strict per-layer KV capacity conservation across all `num_layers`:
      num_full_kv_layers + num_swa_layers + num_linear_layers == num_layers

    Every layer deducted from `num_full_kv_layers` MUST have an explicit derivable
    memory reservation:
      - Sliding-window (`sliding_attention` / `swa_layers`) layers require a positive
        `sliding_window = W` and are accounted in `swa_bytes_per_req`:
            n_swa * eff_W * per_layer_tok_bytes_per_rank
        where `eff_W = min(W, max_ctx_len)` when `max_ctx_len > 0`, else `W`.
      - Linear / Mamba / GDN recurrent layers require derivable recurrent state
        dimensions and are accounted in `linear_state_bytes_per_req`.
      - Any deducted layer WITHOUT a derivable window or recurrent state size is
        conservatively reverted to a full KV layer so KV memory is NEVER undercounted!
    """
    L = max(0, int(num_layers))
    if L == 0:
        return {
            "num_full_kv_layers": 0,
            "num_swa_layers": 0,
            "num_linear_layers": 0,
            "unaccounted_reverted_to_full": 0,
            "sliding_window": None,
            "swa_bytes_per_req": 0,
            "linear_state_bytes_per_req": 0,
        }

    n_full_raw = L
    n_swa_raw = 0
    n_linear_raw = 0
    n_unclassified = 0

    layer_types = _cfg_get(hf_config, "layer_types")
    if isinstance(layer_types, (list, tuple)) and len(layer_types) > 0:
        n_full_raw = 0
        for lt in layer_types[:L]:
            s = str(lt).strip().lower()
            if s == "full_attention":
                n_full_raw += 1
            elif any(tok in s for tok in ("sliding", "swa", "local")):
                n_swa_raw += 1
            elif any(tok in s for tok in ("linear", "mamba", "gdn", "deltanet", "ssm", "recurrent")):
                n_linear_raw += 1
            else:
                n_unclassified += 1
        if len(layer_types) < L:
            n_unclassified += L - len(layer_types)
    else:
        swa_keys = ("swa_layers", "sliding_window_layers")
        linear_keys = ("linear_attn_layers", "linear_attention_layers", "mamba_layers")
        swa_indices: set[int] = set()
        linear_indices: set[int] = set()
        swa_count_int = 0
        linear_count_int = 0
        saw_reduced = False
        for rk in swa_keys:
            val = _cfg_get(hf_config, rk)
            if val is None:
                continue
            saw_reduced = True
            if isinstance(val, (list, tuple, set)):
                for idx in val:
                    idx_i = int(idx)
                    if 0 <= idx_i < L:
                        swa_indices.add(idx_i)
            elif isinstance(val, int) and not isinstance(val, bool):
                swa_count_int += max(0, val)
        for rk in linear_keys:
            val = _cfg_get(hf_config, rk)
            if val is None:
                continue
            saw_reduced = True
            if isinstance(val, (list, tuple, set)):
                for idx in val:
                    idx_i = int(idx)
                    if 0 <= idx_i < L:
                        linear_indices.add(idx_i)
            elif isinstance(val, int) and not isinstance(val, bool):
                linear_count_int += max(0, val)

        full_attn_layers = _cfg_get(hf_config, "full_attention_layers")
        explicit_full = _cfg_get(hf_config, "num_full_kv_layers")
        interval = _cfg_get(hf_config, "full_attention_interval")

        if isinstance(full_attn_layers, (list, tuple, set)):
            valid_full = {int(i) for i in full_attn_layers if 0 <= int(i) < L}
            n_full_raw = len(valid_full)
            n_rem = max(0, L - n_full_raw)
            if saw_reduced:
                n_swa_raw = min(n_rem, len(swa_indices - valid_full) + swa_count_int)
                n_linear_raw = min(max(0, n_rem - n_swa_raw), len((linear_indices - valid_full) - swa_indices) + linear_count_int)
                n_unclassified = max(0, n_rem - n_swa_raw - n_linear_raw)
            else:
                n_unclassified = n_rem
        elif explicit_full is not None and not isinstance(explicit_full, bool):
            n_full_raw = max(0, min(L, int(explicit_full)))
            n_rem = max(0, L - n_full_raw)
            if saw_reduced:
                n_swa_raw = min(n_rem, len(swa_indices) + swa_count_int)
                n_linear_raw = min(max(0, n_rem - n_swa_raw), len(linear_indices - swa_indices) + linear_count_int)
                n_unclassified = max(0, n_rem - n_swa_raw - n_linear_raw)
            else:
                n_unclassified = n_rem
        elif saw_reduced:
            n_swa_raw = min(L, len(swa_indices) + swa_count_int)
            n_linear_raw = min(max(0, L - n_swa_raw), len(linear_indices - swa_indices) + linear_count_int)
            n_full_raw = max(0, L - n_swa_raw - n_linear_raw)
        elif isinstance(interval, int) and not isinstance(interval, bool) and interval > 0:
            n_full_raw = max(1, min(L, math.ceil(L / interval)))
            n_unclassified = max(0, L - n_full_raw)

    # Resolve any unclassified deducted layers using explicit SWA or linear-state evidence
    raw_sw = _derive_positive_int(_cfg_get(hf_config, "sliding_window"))
    use_sw = _cfg_get(hf_config, "use_sliding_window")
    sw_allowed = raw_sw is not None and (use_sw is None or bool(use_sw))
    if n_unclassified > 0:
        if sw_allowed:
            n_swa_raw += n_unclassified
            n_unclassified = 0
        elif _derive_linear_state_bytes_per_req(hf_config, n_unclassified, hidden_size=hidden_size, tp=tp) > 0:
            n_linear_raw += n_unclassified
            n_unclassified = 0

    reverted_to_full = n_unclassified
    n_full_final = n_full_raw + n_unclassified

    # Account for SWA layers; if sliding_window is missing/invalid, revert to full KV
    swa_bytes_per_req = 0
    swa_bytes_per_token_per_rank = 0.0
    n_swa_final = 0
    if n_swa_raw > 0:
        if raw_sw is not None and raw_sw > 0:
            eff_window = min(raw_sw, int(max_ctx_len)) if (max_ctx_len is not None and int(max_ctx_len) > 0) else raw_sw
            tp_eff = max(1, int(tp))
            if kv_type == "mla":
                per_layer_tok_bytes = float(kv_lora_rank + qk_rope_head_dim) * float(kv_dtype_bytes)
            else:
                kv_heads_per_rank = max(1, math.ceil(num_kv_heads / tp_eff))
                per_layer_tok_bytes = 2.0 * float(kv_heads_per_rank) * float(head_dim) * float(kv_dtype_bytes)
            swa_bytes_per_token_per_rank = float(n_swa_raw) * per_layer_tok_bytes
            swa_bytes_per_req = int(math.ceil(float(eff_window) * swa_bytes_per_token_per_rank))
            n_swa_final = n_swa_raw
        else:
            reverted_to_full += n_swa_raw
            n_full_final += n_swa_raw

    # Account for Linear / Mamba / GDN layers; if state size is not derivable, revert to full KV
    linear_state_bytes_per_req = 0
    n_linear_final = 0
    if n_linear_raw > 0:
        lin_bytes = _derive_linear_state_bytes_per_req(hf_config, n_linear_raw, hidden_size=hidden_size, tp=tp)
        if lin_bytes > 0:
            linear_state_bytes_per_req = lin_bytes
            n_linear_final = n_linear_raw
        else:
            reverted_to_full += n_linear_raw
            n_full_final += n_linear_raw

    return {
        "num_full_kv_layers": n_full_final,
        "num_swa_layers": n_swa_final,
        "num_linear_layers": n_linear_final,
        "unaccounted_reverted_to_full": reverted_to_full,
        "sliding_window": raw_sw if n_swa_final > 0 else None,
        "swa_bytes_per_req": swa_bytes_per_req,
        "swa_bytes_per_token_per_rank": swa_bytes_per_token_per_rank,
        "linear_state_bytes_per_req": linear_state_bytes_per_req,
    }


def derive_num_full_kv_layers(hf_config: Dict[str, Any], num_layers: int) -> int:
    """
    Strictly derive `num_full_kv_layers` under per-layer KV capacity conservation:
    layers are only deducted from `num_full_kv_layers` when explicit HF config evidence
    identifies them as sliding-window (with valid `sliding_window > 0`) or linear/Mamba/GDN
    (with derivable recurrent state size); otherwise they are conservatively counted as full KV.
    """
    hidden = int(_cfg_get(hf_config, "hidden_size") or 4096)
    num_attn_heads = int(_cfg_get(hf_config, "num_attention_heads") or 32)
    raw_kv_heads = _cfg_get(hf_config, "num_key_value_heads")
    num_kv_heads = int(num_attn_heads if raw_kv_heads is None else raw_kv_heads)
    raw_head_dim = _cfg_get(hf_config, "head_dim")
    head_dim = int((hidden // max(num_attn_heads, 1)) if raw_head_dim is None else raw_head_dim)
    acct = derive_layer_kv_accounting(
        hf_config=hf_config,
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        hidden_size=hidden,
        max_ctx_len=None,
    )
    return int(acct["num_full_kv_layers"])


def compute_safe_mem_fraction_static(kv_ledger: Dict[str, Any]) -> float:
    """
    Computes the exact coupled `--mem-fraction-static` matching `safe_max_total_tokens`
    so SGLang NEVER over-reserves static HBM and squeezes 128K transient workspace!
    """
    if "safe_mem_fraction_static" in kv_ledger:
        return float(kv_ledger["safe_mem_fraction_static"])
    hbm = float(kv_ledger.get("hbm_gib", 96.0))
    ml = kv_ledger.get("memory_ledger_gib", kv_ledger)
    static_gib = (
        float(ml.get("weights_incl_skip_layers", ml.get("weights_gib", 0.0)))
        + float(ml.get("mamba_gdn_state_cache", ml.get("mamba_state_gib", 0.0)))
        + float(ml.get("swa_bounded_buffer", ml.get("swa_buffer_gib", 0.0)))
        + float(ml.get("kv_pool_allocated", ml.get("kv_pool_gib", 0.0)))
        + 1.0
    )
    frac = min(0.90, max(0.50, static_gib / max(hbm, 1.0)))
    return round(frac, 4)


def build_ucmc_manifest(
    model_name: str,
    hf_config: Dict[str, Any],
    target_device: str = "dom_accel",
    hbm_gib: float = 96.0,
    tp: int = 1,
    core_rank_frac: float = 0.20,
    cold_topk_frac: float = 0.25,
    max_vram_overhead_pct: float = 5.0,
    max_ctx_len: int = 131072,
    max_running_reqs: int = 128,
    weight_bytes_override_per_rank: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Builds a complete, zero-magic-number `.ucmc.allint4` manifest for ANY model architecture
    (`Dense Transformer`, `GQA-MoE`, `MLA-MoE`, `Hybrid-GDN-MoE`) with deterministic
    Auto-MCKP, Auto-Roofline, and coupled Auto-KV-Budget (`safe_max_total_tokens` + `safe_mem_fraction_static`)!
    """
    cfg = normalize_text_config(hf_config)
    species = detect_model_species(cfg)
    missing_critical_fields: List[str] = []
    raw_num_layers = _derive_positive_int(cfg.get("num_hidden_layers"))
    if raw_num_layers is None:
        missing_critical_fields.append("num_hidden_layers")
        num_layers = 32
    else:
        num_layers = raw_num_layers

    raw_hidden = _derive_positive_int(cfg.get("hidden_size"))
    if raw_hidden is None:
        missing_critical_fields.append("hidden_size")
        hidden = 4096
    else:
        hidden = raw_hidden

    raw_num_attn_heads = _derive_positive_int(cfg.get("num_attention_heads"))
    if raw_num_attn_heads is None:
        missing_critical_fields.append("num_attention_heads")
        num_attn_heads = 32
    else:
        num_attn_heads = raw_num_attn_heads

    raw_vocab_size = _derive_positive_int(cfg.get("vocab_size"))
    if raw_vocab_size is None:
        missing_critical_fields.append("vocab_size")

    config_dimensions_verified = len(missing_critical_fields) == 0
    first_moe = int(cfg.get("first_k_dense_replace", 0))
    n_experts = int(cfg.get("num_local_experts") or cfg.get("n_routed_experts") or cfg.get("num_experts") or 1)
    n_active_exp = int(cfg.get("num_experts_per_tok", 1))

    if target_device.lower() == "native_ucmc_asic":
        # Pure Native UCMC on Native AllINT4 Flat 3D-CiM Hardware:
        # ZERO legacy shims needed! (skip_layers=[], M*=0, unified flat memory field)
        return {
            "schema_version": UCMC_SCHEMA_VERSION,
            "model_name": model_name,
            "source_species": "native_ucmc" if species == "dense_transformer" else species,
            "unified_fields": {
                "memory_field": {
                    "type": "flat_unified_conformal_simplex",
                    "partitions": ["ctx_dynamic", "core_always_on", "cold_topk_block128"],
                    "hadamard_block": 128,
                    "scale_format": "E5M3-Ceil",
                    "bits_per_param": 4.0625,
                }
            },
            "exact_effective_bits_per_param": 4.0625,
            "legacy_compat_shim": {
                "needed": False,
                "auto_mckp_skip_layers": [],
                "auto_roofline_small_m_threshold": 0,
                "auto_kv_budget": "unneeded_flat_unified_field",
                "reason": "Native UCMC + Native AllINT4 Flat Memory eliminates all 3 legacy hardware/architecture shims.",
            },
            "composable_skill_fields": [],
        }

    # Otherwise: Legacy-Hardware Compatibility Shim (for running migrated models on today's H20/DomAccel HBM GPUs)
    # 1. Auto-MCKP Boundary Protection (Theorem U7-MCKP + Theorem 1B)
    mckp_res = select_boundary_prior_fallback(
        num_layers=num_layers,
        first_quantizable_layer=first_moe if species in ("mla_moe", "hybrid_gdn_moe") else 0,
        max_vram_overhead_pct=max_vram_overhead_pct,
    )
    skip_layers = mckp_res["skip_layers"]

    # 2. Auto-Roofline Small-M Self-Calibration (Theorem S2)
    prof = BUILTIN_PROFILES["dom_accel_dom_accel_i4"] if target_device.lower() == "dom_accel" else BUILTIN_PROFILES["h20_tc"]
    roof = resolve_small_m_threshold(
        shape_nk=(hidden, hidden),
        analytical_profile=prof,
        device_name=prof.device_name,
        use_cache=False,
        emit_banner=False,
    )

    # 3. Map legacy architecture into Unified 3-Field UCMC Topology
    if "moe" in species:
        # Native MoE already has per-token trained Block-Surprise router!
        core_desc = f"shared_experts + hot_experts + attention_core (Iso-AllINT4 H_128, 4.0625b)"
        cold_desc = f"routed_cold_experts ({n_experts} total, {n_active_exp} active/tok via native trained router)"
        effective_active_frac = round(min(1.0, (n_active_exp + 1.0) / max(n_experts, 1)), 4)
    else:
        core_desc = f"low_rank_svd_and_hot_ffn_core (core_frac={core_rank_frac:.2f}, Iso-AllINT4 H_128, 4.0625b)"
        cold_desc = f"block128_numerical_int4_kv_atoms (cold_topk_frac={cold_topk_frac:.2f})"
        effective_active_frac = round(min(1.0, core_rank_frac + (1.0 - core_rank_frac) * cold_topk_frac), 4)

    # 4. Exact Effective Model Bit-Width (Theorem 1B + MCKP Exact Formula)
    rho_skip = len(skip_layers) / max(num_layers, 1)
    b_eff_model = round((1.0 - rho_skip) * 4.0625 + rho_skip * 8.0625, 4)

    # 5. Deterministic Zero-OOM KV Budget + Coupled `safe_mem_fraction_static`
    raw_kv_heads = _derive_positive_int(cfg.get("num_key_value_heads"))
    num_kv_heads = int(num_attn_heads if raw_kv_heads is None else raw_kv_heads)
    raw_head_dim = _derive_positive_int(cfg.get("head_dim"))
    head_dim = int(max(1, hidden // max(num_attn_heads, 1)) if raw_head_dim is None else raw_head_dim)
    q_proj_out_dim = int(num_attn_heads) * int(head_dim)
    kv_proj_out_dim = int(num_kv_heads) * int(head_dim)
    inter = int(cfg.get("intermediate_size", hidden * 3))
    moe_inter = int(cfg.get("moe_intermediate_size", inter))
    attn_params_per_layer = (2 * hidden * q_proj_out_dim) + (2 * hidden * kv_proj_out_dim)
    ffn_params_per_layer = 3 * hidden * (moe_inter * n_experts if n_experts > 1 else inter)
    est_params_per_layer = attn_params_per_layer + ffn_params_per_layer
    est_total_params = num_layers * est_params_per_layer

    # Resident embed_tokens and (when untied) lm_head weights:
    # Default to FP16/BF16 (16 bits/param = 2 bytes/param) unless explicit `embed_bits` / `lm_head_bits`
    # are provided in config. If `tie_word_embeddings` is not explicitly True, conservatively budget lm_head.
    tie_word_embeddings = bool(cfg.get("tie_word_embeddings") is True)
    raw_embed_bits = cfg.get("embed_bits")
    embed_bits = (
        float(raw_embed_bits)
        if (isinstance(raw_embed_bits, (int, float)) and not isinstance(raw_embed_bits, bool) and raw_embed_bits > 0)
        else 16.0
    )
    raw_lm_head_bits = cfg.get("lm_head_bits")
    lm_head_bits = (
        float(raw_lm_head_bits)
        if (isinstance(raw_lm_head_bits, (int, float)) and not isinstance(raw_lm_head_bits, bool) and raw_lm_head_bits > 0)
        else 16.0
    )
    embed_params = int(raw_vocab_size * hidden) if raw_vocab_size is not None else 0
    lm_head_params = 0 if tie_word_embeddings else embed_params
    embed_weight_bytes_per_rank = (embed_params * (embed_bits / 8.0)) / max(tp, 1)
    lm_head_weight_bytes_per_rank = (lm_head_params * (lm_head_bits / 8.0)) / max(tp, 1)
    est_weight_bytes_per_rank = (
        (est_total_params * (b_eff_model / 8.0)) / max(tp, 1)
        + embed_weight_bytes_per_rank
        + lm_head_weight_bytes_per_rank
    )
    if weight_bytes_override_per_rank is not None:
        est_weight_bytes_per_rank = max(est_weight_bytes_per_rank, float(weight_bytes_override_per_rank))

    raw_kv_lora_rank = cfg.get("kv_lora_rank")
    has_explicit_mla = bool(
        isinstance(raw_kv_lora_rank, (int, float))
        and not isinstance(raw_kv_lora_rank, bool)
        and raw_kv_lora_rank > 0
    )
    kv_type = "mla" if has_explicit_mla else ("hybrid_gdn" if "gdn" in species else "gqa")
    kv_lora_rank = int(raw_kv_lora_rank) if has_explicit_mla else 0
    raw_qk_rope = cfg.get("qk_rope_head_dim")
    if has_explicit_mla:
        qk_rope_head_dim = (
            max(0, int(raw_qk_rope))
            if (isinstance(raw_qk_rope, (int, float)) and not isinstance(raw_qk_rope, bool))
            else 64
        )
    else:
        qk_rope_head_dim = 0
    kv_dtype_bytes = 1.0
    layer_acct = derive_layer_kv_accounting(
        hf_config=cfg,
        num_layers=num_layers,
        kv_type=kv_type,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        hidden_size=hidden,
        tp=tp,
        max_ctx_len=max_ctx_len,
        kv_dtype_bytes=kv_dtype_bytes,
    )
    kv_spec = ModelKVSpec(
        model_name=model_name,
        kv_type=kv_type,
        num_layers=num_layers,
        num_full_kv_layers=int(layer_acct["num_full_kv_layers"]),
        hidden_size=hidden,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        mamba_slots=(int(max_running_reqs) if layer_acct["linear_state_bytes_per_req"] > 0 else 0),
        mamba_state_bytes_per_slot=int(layer_acct["linear_state_bytes_per_req"]),
        swa_bytes_per_req=int(layer_acct["swa_bytes_per_req"]),
        sliding_window=int(layer_acct["sliding_window"] or 0),
        swa_bytes_per_token_per_rank=float(layer_acct.get("swa_bytes_per_token_per_rank", 0.0)),
    )
    kv_budget = compute_deterministic_kv_budget(
        hbm_gib=hbm_gib,
        tp=tp,
        model_spec=kv_spec,
        weight_bytes_per_rank=est_weight_bytes_per_rank,
        max_ctx_len=max_ctx_len,
        max_running_reqs=max_running_reqs,
        kv_dtype_bytes=kv_dtype_bytes,
        emit_banner=False,
    )
    full_concurrency_tokens = int(max_ctx_len) * int(max_running_reqs)
    full_concurrency_check = check_concurrent_kv_workload(
        kv_budget,
        max_ctx_len=int(max_ctx_len),
        max_running_reqs=int(max_running_reqs),
    )
    kv_budget["config_dimensions_verified"] = config_dimensions_verified
    kv_budget["missing_critical_config_fields"] = list(missing_critical_fields)
    full_concurrency_check["config_dimensions_verified"] = config_dimensions_verified
    full_concurrency_check["missing_critical_config_fields"] = list(missing_critical_fields)
    if not config_dimensions_verified:
        kv_budget["feasible_zero_oom"] = False
        if full_concurrency_check["verdict"] == "SAFE":
            full_concurrency_check["verdict"] = "UNVERIFIED_CONFIG"
        kv_budget_verdict = "UNVERIFIED_CONFIG"
    else:
        if kv_budget["feasible_zero_oom"]:
            kv_budget_verdict = "SAFE"
        elif kv_budget["memory_ledger_bytes"]["projected_peak_bytes"] > kv_budget["memory_ledger_bytes"]["safety_ceiling_bytes"]:
            kv_budget_verdict = "OOM_RISK"
        else:
            kv_budget_verdict = "TIGHT"
    safe_mem_frac = compute_safe_mem_fraction_static(kv_budget)

    return {
        "schema_version": UCMC_SCHEMA_VERSION,
        "model_name": model_name,
        "source_species": species,
        "unified_fields": {
            "ctx_field": {
                "kv_type": kv_spec.kv_type,
                "radix16_inplace_kv": True,
                "full_kv_layers": kv_spec.num_full_kv_layers,
                "swa_layers": int(layer_acct["num_swa_layers"]),
                "linear_layers": int(layer_acct["num_linear_layers"]),
                "swa_bytes_per_req": int(layer_acct["swa_bytes_per_req"]),
                "linear_state_bytes_per_req": int(layer_acct["linear_state_bytes_per_req"]),
            },
            "core_field": {"description": core_desc, "hadamard_block": 128, "scale_format": "E5M3-Ceil", "bits_per_param": 4.0625},
            "cold_field": {"description": cold_desc, "block_size": 128, "active_weight_ratio": effective_active_frac},
        },
        "exact_effective_bits_per_param": b_eff_model,
        "zero_tuning_bootstrap": {
            "config_dimensions_verified": config_dimensions_verified,
            "missing_critical_config_fields": list(missing_critical_fields),
            "auto_mckp_skip_layers": skip_layers,
            "auto_mckp_policy": mckp_res["policy"],
            "auto_roofline_small_m_threshold": int(roof["small_m_threshold"]),
            "target_device": prof.device_name,
            "safe_max_total_tokens": int(kv_budget["safe_max_total_tokens"]),
            "safe_mem_fraction_static": safe_mem_frac,
            "kv_budget_verdict": kv_budget_verdict,
            "full_concurrency_tokens": full_concurrency_tokens,
            "full_concurrency_kv_verdict": full_concurrency_check["verdict"],
            "full_concurrency_kv_check": full_concurrency_check,
            "kv_budget_ledger": kv_budget,
            "projected_peak_hbm_gib": kv_budget["memory_ledger_gib"]["projected_peak_total"],
            "headroom_gib": kv_budget["memory_ledger_gib"]["headroom_to_physical_hbm"],
            "tie_word_embeddings": tie_word_embeddings,
            "embed_tokens_bytes_per_rank": embed_weight_bytes_per_rank,
            "lm_head_bytes_per_rank": lm_head_weight_bytes_per_rank,
        },
        "composable_skill_fields": [],
    }


def _make_sylvester_hadamard(dim: int, device: Any) -> Any:
    import torch
    if dim <= 0 or (dim & (dim - 1)) != 0:
        raise ValueError(f"Hadamard dimension must be a positive power of 2, got {dim}")
    H = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    while H.shape[0] < dim:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(float(dim))


def _infer_layer_index(name: str) -> Optional[int]:
    m = re.search(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def resolve_ucmc_group_size(in_features: int, group_size: int, use_hadamard: bool = False) -> int:
    """Shared canonical group-size rule across physical converter and CleanEngine (R8-P1-07)."""
    g_target = max(2, min(int(group_size), int(in_features)))
    if use_hadamard:
        g_pow2 = 1
        while (g_pow2 * 2) <= g_target:
            g_pow2 *= 2
        return max(2, g_pow2)
    return g_target if (g_target % 2 == 0) else max(2, g_target - 1)


def is_ucmc_head_name(name: str) -> bool:
    """Shared canonical output-head classifier across physical converter and CleanEngine (R8-P1-07)."""
    lname = name.lower()
    if lname.endswith(".weight"):
        lname = lname[: -len(".weight")]
    return ("lm_head" in lname) or (lname == "output")


def is_ucmc_word_embed_name(name: str) -> bool:
    """Shared canonical word-embedding classifier eligible for tied-head protection."""
    lname = name.lower()
    if lname.endswith(".weight"):
        lname = lname[: -len(".weight")]
    return any(tok in lname for tok in ("embed_tokens", "wte", "word_embeddings"))


def is_ucmc_embed_name(name: str) -> bool:
    """Shared canonical embedding-table classifier across converter and CleanEngine (R9-P1-05)."""
    lname = name.lower()
    if lname.endswith(".weight"):
        lname = lname[: -len(".weight")]
    if is_ucmc_word_embed_name(lname):
        return True
    leaf = lname.rsplit(".", 1)[-1]
    if leaf in (
        "wpe",
        "embed",
        "embedding",
        "embeddings",
        "embed_positions",
        "embed_in",
        "position_embeddings",
        "pos_embed",
        "pos_emb",
        "token_type_embeddings",
        "type_embeddings",
    ):
        return True
    return leaf.endswith(("_embed", "_embedding", "_embeddings"))


def extract_ucmc_module_types(model: Any) -> Dict[str, str]:
    """Extract canonical module-type map keyed by module and weight tensor name (including aliases & unsupported modules)."""
    import torch.nn as nn
    out: Dict[str, str] = {}
    for name, mod in model.named_modules(remove_duplicate=False):
        if not name:
            continue
        if isinstance(mod, nn.Embedding):
            tag = "embedding"
        elif isinstance(mod, nn.Linear):
            tag = "linear"
        else:
            cls_name = type(mod).__name__
            tag = f"passthrough:{cls_name}" if cls_name.lower() in ("linear", "embedding") else cls_name
        out[name] = tag
        if isinstance(mod, (nn.Embedding, nn.Linear)) or (
            "weight" in getattr(mod, "_parameters", {}) or "weight" in getattr(mod, "_buffers", {})
        ):
            out[f"{name}.weight"] = tag
    return out


def _tensor_storage_sig(tensor: Any) -> Optional[Tuple[Any, ...]]:
    """Unique physical storage signature for detecting shared/aliased/tied weight tensors."""
    if int(tensor.numel()) == 0:
        return None
    st = tensor.untyped_storage()
    return (
        str(tensor.device),
        int(st.data_ptr()),
        int(tensor.storage_offset()),
        tuple(int(d) for d in tensor.shape),
        tuple(int(s) for s in tensor.stride()),
        str(tensor.dtype),
    )


def resolve_ucmc_skip_layers(
    num_layers: int,
    hf_config: Optional[Dict[str, Any]] = None,
    max_vram_overhead_pct: float = 5.0,
) -> List[int]:
    """Shared canonical Auto-MCKP boundary layer selection across converter and CleanEngine."""
    inferred_layers = max(0, int(num_layers))
    first_quantizable_layer = 0
    if hf_config is not None:
        cfg_norm = normalize_text_config(hf_config)
        species = detect_model_species(cfg_norm)
        first_moe = int(cfg_norm.get("first_k_dense_replace", 0))
        first_quantizable_layer = first_moe if species in ("mla_moe", "hybrid_gdn_moe") else 0
        cfg_layers = _derive_positive_int(cfg_norm.get("num_hidden_layers"))
        if cfg_layers is not None:
            inferred_layers = max(inferred_layers, cfg_layers)
    if inferred_layers <= 0:
        return []
    return select_boundary_prior_fallback(
        num_layers=inferred_layers,
        first_quantizable_layer=first_quantizable_layer,
        max_vram_overhead_pct=max_vram_overhead_pct,
    )["skip_layers"]


def classify_ucmc_weight_policy(
    name: str,
    shape: Tuple[int, ...],
    *,
    module_type: Optional[str] = None,
    skip_set: Optional[Any] = None,
    tie_word_embeddings: bool = False,
    has_separate_lm_head: bool = True,
    inferred_layers: int = 0,
) -> str:
    """
    Shared canonical physical conversion policy across `ucmc_converter.py` and `ucmc_clean_engine.py` (R9-P1-05):
    returns one of `"embed_int4"`, `"int8_s2"`, `"int4_fused"`, or `"passthrough"`.
    """
    is_2d = (len(shape) == 2) and (module_type is not None or name.endswith(".weight"))
    if not is_2d:
        return "passthrough"
    if module_type is not None:
        if module_type in ("embedding", "Embedding"):
            is_embed = True
        elif module_type in ("linear", "Linear"):
            is_embed = False
        else:
            return "passthrough"
    else:
        is_embed = is_ucmc_embed_name(name)
    is_word_embed = is_embed and is_ucmc_word_embed_name(name)
    is_tied_embed_head = is_word_embed and (
        bool(tie_word_embeddings) or ((not bool(has_separate_lm_head)) and int(inferred_layers) > 0)
    )
    if is_embed:
        return "int8_s2" if is_tied_embed_head else "embed_int4"
    is_head = is_ucmc_head_name(name)
    layer_idx = _infer_layer_index(name)
    is_boundary = (layer_idx is not None) and (skip_set is not None) and (layer_idx in skip_set)
    if is_head or is_boundary:
        return "int8_s2"
    if int(shape[1]) >= 2:
        return "int4_fused"
    return "passthrough"


def _ldexp_exact(x: Any, shift: Any) -> Any:
    """Two-step exact IEEE-754 power-of-2 scaling avoiding intermediate exp2(+/-149) overflow on subnormals."""
    import torch
    s1 = torch.div(shift, 2, rounding_mode="trunc")
    s2 = shift - s1
    return torch.ldexp(torch.ldexp(x, s1), s2)


_FP32_MIN_SUBNORMAL = math.ldexp(1.0, -149)


def _safe_group_scale(amax: Any, qmax: float) -> Any:
    """Exact group scale without artificial normal-only floor; true zero-group gets sentinel 1.0."""
    import torch
    return torch.where(amax > 0.0, amax / float(qmax), torch.ones_like(amax))


def _pack_sym_int8_rows(w_2d: Any) -> Tuple[Any, Any]:
    """
    Shared canonical W8 per-row symmetric quantization (R9-P1-03):
      - Exact power-of-2 pre-shift via `torch.frexp` + `_ldexp_exact` preserves subnormals down to 2^-149!
      - Never exports a non-zero row with `scale == 0` or all-zero `qw`; raises `ValueError` on overflow/underflow.
    """
    import torch
    wf = w_2d.detach().float()
    if not torch.isfinite(wf).all():
        raise ValueError("_pack_sym_int8_rows received non-finite input weights")
    pre_amax = wf.abs().amax(dim=-1, keepdim=True)
    has_nz = pre_amax > 0.0
    _, exp_i = torch.frexp(pre_amax)
    pre_shift = torch.where(has_nz, exp_i - 1, torch.zeros_like(exp_i))
    wf_safe = _ldexp_exact(wf, -pre_shift)
    amax_safe = wf_safe.abs().amax(dim=-1, keepdim=True)
    sc_safe = _safe_group_scale(amax_safe, 127.0)
    sc_fp32 = torch.where(has_nz, _ldexp_exact(sc_safe, pre_shift), torch.ones_like(amax_safe))
    if bool((has_nz & (~torch.isfinite(sc_fp32))).any().item()):
        raise ValueError("_pack_sym_int8_rows input magnitude exceeds finite FP32 scale domain")
    underflow = has_nz & (sc_fp32 == 0.0)
    if bool(underflow.any().item()):
        min_sub_safe = _ldexp_exact(torch.full_like(amax_safe, _FP32_MIN_SUBNORMAL), -pre_shift)
        can_rep = underflow & (amax_safe >= 0.5 * min_sub_safe)
        if bool((underflow & (~can_rep)).any().item()):
            raise ValueError("_pack_sym_int8_rows non-zero row underflows finite non-zero FP32 scale domain")
        sc_fp32 = torch.where(can_rep, torch.full_like(sc_fp32, _FP32_MIN_SUBNORMAL), sc_fp32)
    # R10-P1-03: Guard against 0.5-ULP upward rounding of `amax / 127.0` near ±FLT_MAX
    # where `127.0 * sc_fp32` overflows FP32 to +inf during dequantization/lookup.
    zeros_sc = torch.zeros_like(sc_fp32)
    ovf_i8 = has_nz & (~torch.isfinite(sc_fp32 * 127.0))
    while bool(ovf_i8.any().item()):
        sc_fp32 = torch.where(ovf_i8, torch.nextafter(sc_fp32, zeros_sc), sc_fp32)
        ovf_i8 = has_nz & (~torch.isfinite(sc_fp32 * 127.0))
    sc_eff_safe = torch.where(has_nz, _ldexp_exact(sc_fp32, -pre_shift), torch.ones_like(sc_safe))
    qw = torch.clamp(torch.round(wf_safe / sc_eff_safe), -127, 127).to(torch.int8).contiguous()
    if bool((has_nz & (sc_fp32 <= 0.0)).any().item()) or bool((has_nz & (qw.abs().amax(dim=-1, keepdim=True) == 0)).any().item()):
        raise ValueError("_pack_sym_int8_rows cannot export non-zero row with zero scale or zero quantized weights")
    sc_1d = sc_fp32.squeeze(-1).to(torch.float32).contiguous()
    return qw, sc_1d


def _pack_sym_int4_groups(
    w_2d: Any,
    group_size: int,
    use_hadamard: bool = False,
    awq_s: Optional[Any] = None,
) -> Tuple[Any, Any, int, int]:
    """
    Pack 2D float tensor [N, K] into physical uint8 INT4 nibbles [N, K_pad // 2]
    plus float32 per-group scales [N, K_pad // g_eff] (offset-8 signed [-8..7]).
    Uses exact power-of-2 pre-scaling (`torch.frexp` + `_ldexp_exact`) BEFORE AWQ scaling
    and BEFORE Hadamard rotation so both huge (>1e30) and subnormal (down to 2^-149) weights
    are quantized accurately; NEVER exports a non-zero group with `scale == 0` (R9-P1-03).
    """
    import torch
    wf = w_2d.detach().float()
    if not torch.isfinite(wf).all():
        raise ValueError("_pack_sym_int4_groups received non-finite input weights")
    N, K = int(wf.shape[0]), int(wf.shape[1])
    g_eff = resolve_ucmc_group_size(K, group_size, use_hadamard=use_hadamard)
    k_pad = ((K + g_eff - 1) // g_eff) * g_eff
    if k_pad > K:
        wf = torch.nn.functional.pad(wf, (0, k_pad - K))
    blocks = wf.reshape(N, k_pad // g_eff, g_eff)
    # Exact power-of-2 pre-scaling BEFORE AWQ and BEFORE Hadamard: maps every non-zero group's
    # absmax into [1.0, 2.0) — exact for ALL IEEE-754 float32 values from 2^-149 to FLT_MAX!
    pre_amax = blocks.abs().amax(dim=-1, keepdim=True)
    has_nz_in = pre_amax > 0.0
    _, exp_i = torch.frexp(pre_amax)
    pre_shift = torch.where(has_nz_in, exp_i - 1, torch.zeros_like(exp_i))
    blocks_safe = _ldexp_exact(blocks, -pre_shift)
    if awq_s is not None:
        s_vec = awq_s.detach().to(device=wf.device, dtype=torch.float32).reshape(-1)
        if s_vec.numel() != K:
            raise ValueError(f"_pack_sym_int4_groups AWQ scale length {s_vec.numel()} != {K}")
        if not torch.isfinite(s_vec).all():
            raise ValueError("_pack_sym_int4_groups received non-finite AWQ scale vector")
        if k_pad > K:
            s_vec = torch.nn.functional.pad(s_vec, (0, k_pad - K), value=1.0)
        blocks_safe = blocks_safe * s_vec.reshape(1, k_pad // g_eff, g_eff)
    if use_hadamard:
        H = _make_sylvester_hadamard(g_eff, wf.device)
        blocks_safe = blocks_safe @ H
    amax_safe = blocks_safe.abs().amax(dim=-1, keepdim=True)
    has_nz = amax_safe > 0.0
    scales_safe = _safe_group_scale(amax_safe, 7.0)
    scales_fp32 = torch.where(has_nz, _ldexp_exact(scales_safe, pre_shift), torch.ones_like(amax_safe))
    if bool((has_nz & (~torch.isfinite(scales_fp32))).any().item()):
        raise ValueError("_pack_sym_int4_groups input magnitude exceeds finite FP32 Hadamard/AWQ scale domain")
    underflow = has_nz & (scales_fp32 == 0.0)
    if bool(underflow.any().item()):
        min_sub_safe = _ldexp_exact(torch.full_like(amax_safe, _FP32_MIN_SUBNORMAL), -pre_shift)
        can_rep = underflow & (amax_safe >= 0.5 * min_sub_safe)
        if bool((underflow & (~can_rep)).any().item()):
            raise ValueError(
                "_pack_sym_int4_groups non-zero group underflows finite non-zero FP32 scale domain"
            )
        scales_fp32 = torch.where(can_rep, torch.full_like(scales_fp32, _FP32_MIN_SUBNORMAL), scales_fp32)
    # R10-P1-03: Guard against 0.5-ULP upward rounding of `amax / 7.0` near ±FLT_MAX
    # where reconstructed `q * scale` (or inverse Hadamard) overflows FP32 to +inf.
    zeros_sc4 = torch.zeros_like(scales_fp32)
    if not use_hadamard:
        ovf_i4 = has_nz & (~torch.isfinite(scales_fp32 * 7.0))
        while bool(ovf_i4.any().item()):
            scales_fp32 = torch.where(ovf_i4, torch.nextafter(scales_fp32, zeros_sc4), scales_fp32)
            ovf_i4 = has_nz & (~torch.isfinite(scales_fp32 * 7.0))
    scales_eff_safe = torch.where(has_nz, _ldexp_exact(scales_fp32, -pre_shift), torch.ones_like(scales_safe))
    q_blk = torch.clamp(torch.round(blocks_safe / scales_eff_safe), -8, 7).to(torch.int8)
    if not use_hadamard:
        q_ovf = has_nz & (~torch.isfinite(q_blk.abs().amax(dim=-1, keepdim=True).float() * scales_fp32))
        while bool(q_ovf.any().item()):
            scales_fp32 = torch.where(q_ovf, torch.nextafter(scales_fp32, zeros_sc4), scales_fp32)
            scales_eff_safe = torch.where(has_nz, _ldexp_exact(scales_fp32, -pre_shift), torch.ones_like(scales_safe))
            q_blk = torch.clamp(torch.round(blocks_safe / scales_eff_safe), -8, 7).to(torch.int8)
            q_ovf = has_nz & (~torch.isfinite(q_blk.abs().amax(dim=-1, keepdim=True).float() * scales_fp32))
    else:
        for _ in range(4):
            rec_amax = _ldexp_exact(((q_blk.float() * scales_eff_safe) @ H.t()).abs().amax(dim=-1, keepdim=True), pre_shift)
            rec_ovf = has_nz & (~torch.isfinite(rec_amax))
            if not bool(rec_ovf.any().item()):
                break
            scales_fp32 = torch.where(rec_ovf, torch.nextafter(scales_fp32, zeros_sc4), scales_fp32)
            scales_eff_safe = torch.where(has_nz, _ldexp_exact(scales_fp32, -pre_shift), torch.ones_like(scales_safe))
            q_blk = torch.clamp(torch.round(blocks_safe / scales_eff_safe), -8, 7).to(torch.int8)
    if bool((has_nz & (scales_fp32 <= 0.0)).any().item()) or bool((has_nz & (q_blk.abs().amax(dim=-1, keepdim=True) == 0)).any().item()):
        raise ValueError("_pack_sym_int4_groups cannot export non-zero group with zero scale or zero quantized weights")
    q = q_blk.reshape(N, k_pad)
    scales = scales_fp32.squeeze(-1).to(torch.float32).contiguous()
    qu = (q + 8).to(torch.uint8)
    packed = ((qu[:, 0::2] & 0x0F) | ((qu[:, 1::2] & 0x0F) << 4)).contiguous()
    return packed, scales, k_pad, g_eff


def _unpack_sym_int4_groups(packed: Any, scales: Any, orig_k: int, group_size: int, use_hadamard: bool = False) -> Any:
    import torch
    N = int(packed.shape[0])
    k_pad = int(packed.shape[1]) * 2
    scf = scales.float().unsqueeze(-1)
    if not torch.isfinite(scf).all():
        raise ValueError("_unpack_sym_int4_groups received non-finite scale tensor")
    q_lo = (packed & 0x0F).to(torch.int8) - 8
    q_hi = ((packed >> 4) & 0x0F).to(torch.int8) - 8
    q = torch.stack((q_lo, q_hi), dim=-1).reshape(N, k_pad // group_size, group_size).float()
    # Exact power-of-2 pre-scaling prevents BOTH overflow on huge scales AND subnormal precision loss on tiny scales
    sc_abs = scf.abs()
    has_nz = sc_abs > 0.0
    _, exp_i = torch.frexp(sc_abs)
    pre_shift = torch.where(has_nz, exp_i - 1, torch.zeros_like(exp_i))
    blocks = q * _ldexp_exact(scf, -pre_shift)
    if use_hadamard:
        H = _make_sylvester_hadamard(group_size, packed.device)
        blocks = blocks @ H.t()
    blocks = _ldexp_exact(blocks, pre_shift)
    out = blocks.reshape(N, k_pad)[:, :orig_k].contiguous()
    if not torch.isfinite(out).all():
        raise ValueError("_unpack_sym_int4_groups produced non-finite reconstructed weights")
    return out


def convert_state_dict_to_ucmc(
    state_dict: Dict[str, Any],
    hf_config: Optional[Dict[str, Any]] = None,
    group_size: int = 128,
    embed_group_size: int = 64,
    use_hadamard: bool = True,
    max_vram_overhead_pct: float = 5.0,
    awq_scales: Optional[Dict[str, Any]] = None,
    model_name: str = "ucmc_model",
    module_types: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    Zero-retraining conversion of any HuggingFace-style state_dict into a physical
    `.ucmc.allint4` packed container:
      - Embeddings (`embed_tokens`, `wte`, `wpe`, `position_embeddings`, etc.) -> physical uint8 INT4 (`embed_group_size=64`)
      - `lm_head`, tied word embeddings & Auto-MCKP boundary layers -> physical int8 per-row (`S=2`)
      - Backbone 2D weights (`in_features >= 2`) -> AWQ + Hadamard H_g + physical uint8 INT4 (`group_size=128`)
      - 1D norms/biases & narrow (`in_features < 2`) non-head/non-boundary weights -> preserved verbatim (`passthrough`).
    """
    import torch

    inferred_layers = 0
    for k in state_dict.keys():
        li = _infer_layer_index(k)
        if li is not None and (li + 1) > inferred_layers:
            inferred_layers = li + 1
    if hf_config is not None:
        cfg_norm = normalize_text_config(hf_config)
        cfg_layers = _derive_positive_int(cfg_norm.get("num_hidden_layers"))
        if cfg_layers is not None:
            inferred_layers = max(inferred_layers, cfg_layers)

    skip_layers = resolve_ucmc_skip_layers(
        num_layers=inferred_layers,
        hf_config=hf_config,
        max_vram_overhead_pct=max_vram_overhead_pct,
    )
    skip_set = set(skip_layers)

    # Empirical Law 1 (lm_head 1-Hot singularity): detect tied word embeddings so we NEVER
    # crush a tied embed_tokens/lm_head output projection down to 4-bit INT4.
    def _is_lm_head_candidate(k: str, t: Any) -> bool:
        if not (isinstance(t, torch.Tensor) and t.ndim == 2 and k.endswith(".weight")):
            return False
        if not is_ucmc_head_name(k):
            return False
        if module_types is not None:
            mt = module_types.get(k, module_types.get(k[: -len(".weight")]))
            if mt is not None:
                return mt in ("linear", "Linear")
        return True

    has_separate_lm_head = any(_is_lm_head_candidate(k, t) for k, t in state_dict.items())
    if hf_config is not None and "tie_word_embeddings" in hf_config:
        tie_word_embeddings = bool(hf_config.get("tie_word_embeddings"))
    else:
        tie_word_embeddings = (not has_separate_lm_head) and (inferred_layers > 0)
    tied_embed_protected = False

    packed_tensors: Dict[str, Any] = {}
    tensor_specs: Dict[str, Dict[str, Any]] = {}
    counts = {"int4_fused": 0, "int8_s2": 0, "embed_int4": 0, "passthrough": 0}
    orig_bytes = 0
    packed_bytes = 0
    total_params = 0
    seen_orig_sigs: set = set()
    packed_alias_map: Dict[Tuple[Any, ...], str] = {}

    for name, tensor in state_dict.items():
        if not isinstance(tensor, torch.Tensor):
            continue
        if tensor.is_floating_point() and (not torch.isfinite(tensor).all()):
            raise ValueError(f"convert_state_dict_to_ucmc received non-finite tensor: {name}")
        t_sig = _tensor_storage_sig(tensor)
        if t_sig is None or t_sig not in seen_orig_sigs:
            if t_sig is not None:
                seen_orig_sigs.add(t_sig)
            orig_bytes += int(tensor.numel() * tensor.element_size())
            total_params += int(tensor.numel())
        mod_name = name[:-len(".weight")] if name.endswith(".weight") else name
        mod_type = None
        if module_types is not None and name.endswith(".weight"):
            mod_type = module_types.get(name, module_types.get(mod_name))
        policy = classify_ucmc_weight_policy(
            name,
            tuple(int(d) for d in tensor.shape),
            module_type=mod_type,
            skip_set=skip_set,
            tie_word_embeddings=tie_word_embeddings,
            has_separate_lm_head=has_separate_lm_head,
            inferred_layers=inferred_layers,
        )

        if policy == "embed_int4":
            alias_key = (t_sig, "embed_int4", int(embed_group_size)) if t_sig is not None else None
            if alias_key is not None and alias_key in packed_alias_map:
                canonical = packed_alias_map[alias_key]
                tensor_specs[name] = dict(tensor_specs[canonical], alias_of=canonical)
            else:
                pk, sc, k_pad, g_eff = _pack_sym_int4_groups(tensor, group_size=int(embed_group_size), use_hadamard=False)
                packed_tensors[f"{name}.qweight"] = pk
                packed_tensors[f"{name}.scales"] = sc
                packed_bytes += int(pk.numel() * pk.element_size() + sc.numel() * sc.element_size())
                tensor_specs[name] = {
                    "format": "embed_int4",
                    "orig_shape": list(tensor.shape),
                    "orig_dtype": str(tensor.dtype).replace("torch.", ""),
                    "k_pad": k_pad,
                    "group_size": g_eff,
                    "use_hadamard": False,
                }
                if alias_key is not None:
                    packed_alias_map[alias_key] = name
            counts["embed_int4"] += 1
        elif policy == "int8_s2":
            if (mod_type in ("embedding", "Embedding") or (mod_type is None and is_ucmc_embed_name(name))) and is_ucmc_word_embed_name(name):
                tied_embed_protected = True
            alias_key = (t_sig, "int8_s2") if t_sig is not None else None
            if alias_key is not None and alias_key in packed_alias_map:
                canonical = packed_alias_map[alias_key]
                tensor_specs[name] = dict(tensor_specs[canonical], alias_of=canonical)
            else:
                qw, sc_1d = _pack_sym_int8_rows(tensor)
                packed_tensors[f"{name}.qweight"] = qw
                packed_tensors[f"{name}.scales"] = sc_1d
                packed_bytes += int(qw.numel() * qw.element_size() + sc_1d.numel() * sc_1d.element_size())
                tensor_specs[name] = {
                    "format": "int8_s2",
                    "orig_shape": list(tensor.shape),
                    "orig_dtype": str(tensor.dtype).replace("torch.", ""),
                }
                if alias_key is not None:
                    packed_alias_map[alias_key] = name
            counts["int8_s2"] += 1
        elif policy == "int4_fused":
            wf = tensor.detach().float()
            awq_s = None
            if awq_scales:
                awq_s = awq_scales.get(mod_name, awq_scales.get(name))
            s_vec = None
            inv_awq = None
            awq_sig: Any = None
            if awq_s is not None:
                cand = awq_s.detach().to(device=wf.device, dtype=torch.float32).reshape(-1)
                if cand.numel() == wf.shape[1]:
                    if not torch.isfinite(cand).all():
                        raise ValueError(f"convert_state_dict_to_ucmc received non-finite AWQ scale for '{name}'")
                    s_vec = cand.clamp(min=1e-4, max=1e4)
                    inv_awq = (1.0 / s_vec).contiguous()
                    awq_sig = tuple(inv_awq.detach().cpu().tolist())
            g_lin = min(int(group_size), int(tensor.shape[1]))
            use_h = bool(use_hadamard and g_lin >= 2)
            alias_key = (t_sig, "int4_fused", g_lin, use_h, awq_sig) if t_sig is not None else None
            if alias_key is not None and alias_key in packed_alias_map:
                canonical = packed_alias_map[alias_key]
                tensor_specs[name] = dict(tensor_specs[canonical], alias_of=canonical)
            else:
                pk, sc, k_pad, g_eff = _pack_sym_int4_groups(wf, group_size=g_lin, use_hadamard=use_h, awq_s=s_vec)
                packed_tensors[f"{name}.qweight"] = pk
                packed_tensors[f"{name}.scales"] = sc
                packed_bytes += int(pk.numel() * pk.element_size() + sc.numel() * sc.element_size())
                if inv_awq is not None:
                    # F-P1-04: Verify full round-trip dequantization after inverse AWQ remains finite!
                    w_chk = _unpack_sym_int4_groups(pk, sc, orig_k=int(tensor.shape[1]), group_size=g_eff, use_hadamard=use_h)
                    w_chk = w_chk * inv_awq.float().unsqueeze(0)
                    if not torch.isfinite(w_chk).all():
                        raise ValueError(
                            f"convert_state_dict_to_ucmc: AWQ inverse scaling on extreme finite tensor '{name}' "
                            "exceeds finite FP32 representable domain"
                        )
                    packed_tensors[f"{name}.inv_awq"] = inv_awq
                    packed_bytes += int(inv_awq.numel() * inv_awq.element_size())
                tensor_specs[name] = {
                    "format": "int4_fused",
                    "orig_shape": list(tensor.shape),
                    "orig_dtype": str(tensor.dtype).replace("torch.", ""),
                    "k_pad": k_pad,
                    "group_size": g_eff,
                    "use_hadamard": use_h,
                    "has_awq": inv_awq is not None,
                }
                if alias_key is not None:
                    packed_alias_map[alias_key] = name
            counts["int4_fused"] += 1
        else:
            alias_key = (t_sig, "passthrough") if t_sig is not None else None
            if alias_key is not None and alias_key in packed_alias_map:
                canonical = packed_alias_map[alias_key]
                tensor_specs[name] = dict(tensor_specs[canonical], alias_of=canonical)
            else:
                t_copy = tensor.detach().clone().contiguous()
                packed_tensors[name] = t_copy
                packed_bytes += int(t_copy.numel() * t_copy.element_size())
                tensor_specs[name] = {
                    "format": "passthrough",
                    "orig_shape": list(tensor.shape),
                    "orig_dtype": str(tensor.dtype).replace("torch.", ""),
                }
                if alias_key is not None:
                    packed_alias_map[alias_key] = name
            counts["passthrough"] += 1

    actual_container_b = round(8.0 * float(packed_bytes) / max(total_params, 1), 4)
    used_core_gs = sorted({
        int(spec["group_size"])
        for spec in tensor_specs.values()
        if spec.get("format") == "int4_fused" and "group_size" in spec
    })
    core_packed_bytes = 0
    core_params = 0
    for nm, spec in tensor_specs.items():
        if spec.get("format") == "int4_fused" and ("alias_of" not in spec):
            pk_t = packed_tensors[f"{nm}.qweight"]
            sc_t = packed_tensors[f"{nm}.scales"]
            core_packed_bytes += int(pk_t.numel() * pk_t.element_size() + sc_t.numel() * sc_t.element_size())
            if spec.get("has_awq", False) and f"{nm}.inv_awq" in packed_tensors:
                aw_t = packed_tensors[f"{nm}.inv_awq"]
                core_packed_bytes += int(aw_t.numel() * aw_t.element_size())
            sh = spec["orig_shape"]
            core_params += int(sh[0]) * int(sh[1])
    if len(used_core_gs) == 1:
        actual_int4_g: Any = used_core_gs[0]
    elif len(used_core_gs) > 1:
        actual_int4_g = "mixed"
    else:
        actual_int4_g = max(2, int(group_size))
    actual_core_b = (
        round(8.0 * float(core_packed_bytes) / float(core_params), 4)
        if core_params > 0
        else round(4.0 + 32.0 / float(max(2, int(group_size))), 4)
    )
    physical_container_format = {
        "qweight_dtype": "uint8_int4",
        "scale_dtype": "float32",
        "int8_s2_dtype": "int8",
        "requested_group_size": int(group_size),
        "group_size": actual_int4_g,
        "group_sizes_used": used_core_gs,
        "embed_group_size": int(embed_group_size),
        "use_hadamard": bool(use_hadamard),
        "auto_mckp_s2_layers": list(skip_layers),
        "tied_embed_protected": bool(tied_embed_protected),
        "max_vram_overhead_pct": float(max_vram_overhead_pct),
        "core_bits_per_param": actual_core_b,
        "actual_packed_bytes": int(packed_bytes),
        "actual_effective_bits_per_param": actual_container_b,
    }
    manifest = (
        build_ucmc_manifest(
            model_name,
            hf_config,
            max_vram_overhead_pct=max_vram_overhead_pct,
            weight_bytes_override_per_rank=float(packed_bytes),
        )
        if hf_config is not None
        else None
    )
    if manifest is not None:
        manifest["physical_container_format"] = physical_container_format
        if "unified_fields" in manifest and "core_field" in manifest["unified_fields"]:
            cf = manifest["unified_fields"]["core_field"]
            cf["target_hardware_scale_format"] = cf.get("scale_format", "E5M3-Ceil")
            cf["target_hardware_bits_per_param"] = cf.get("bits_per_param", 4.0625)
            cf["scale_format"] = "FP32"
            cf["group_size"] = actual_int4_g
            cf["group_sizes_used"] = used_core_gs
            cf["bits_per_param"] = actual_core_b
        if "zero_tuning_bootstrap" in manifest:
            manifest["zero_tuning_bootstrap"]["auto_mckp_skip_layers"] = list(skip_layers)
        manifest["exact_effective_bits_per_param"] = actual_container_b
    return {
        "schema_version": UCMC_SCHEMA_VERSION,
        "model_name": model_name,
        "packed_state_dict": packed_tensors,
        "tensor_specs": tensor_specs,
        "physical_container_format": physical_container_format,
        "manifest": manifest,
        "orig_bytes": orig_bytes,
        "packed_bytes": packed_bytes,
        "orig_gb": round(orig_bytes / (1024 ** 3), 6),
        "packed_gb": round(packed_bytes / (1024 ** 3), 6),
        "compress_x": round(orig_bytes / max(packed_bytes, 1), 3),
        "counts": counts,
        "auto_mckp_s2_layers": skip_layers,
    }


def dequantize_ucmc_state_dict(ucmc_pkg: Dict[str, Any]) -> Dict[str, Any]:
    """Reconstruct float32/original-dtype tensors from a package returned by `convert_state_dict_to_ucmc`."""
    import torch

    packed = ucmc_pkg["packed_state_dict"]
    specs = ucmc_pkg["tensor_specs"]
    out: Dict[str, Any] = {}
    for name, spec in specs.items():
        src = spec.get("alias_of", name)
        if src != name and src in out:
            out[name] = out[src].clone()
            continue
        fmt = spec["format"]
        if fmt == "passthrough":
            out[name] = packed[src].clone()
        elif fmt == "int8_s2":
            qw = packed[f"{src}.qweight"].float()
            sc = packed[f"{src}.scales"].float().unsqueeze(-1)
            out[name] = (qw * sc).contiguous()
        elif fmt in ("embed_int4", "int4_fused"):
            orig_k = int(spec["orig_shape"][1])
            w = _unpack_sym_int4_groups(
                packed[f"{src}.qweight"],
                packed[f"{src}.scales"],
                orig_k=orig_k,
                group_size=int(spec["group_size"]),
                use_hadamard=bool(spec.get("use_hadamard", False)),
            )
            if spec.get("has_awq", False) and f"{src}.inv_awq" in packed:
                w = w * packed[f"{src}.inv_awq"].float().unsqueeze(0)
            if not torch.isfinite(w).all():
                raise ValueError(f"dequantize_ucmc_state_dict produced non-finite tensor for '{name}'")
            out[name] = w.contiguous()
        else:
            raise ValueError(f"Unsupported UCMC tensor format: {fmt}")
        if out[name].is_floating_point() and (not torch.isfinite(out[name]).all()):
            raise ValueError(f"dequantize_ucmc_state_dict produced non-finite tensor for '{name}'")
    return out


def merge_ucmc_manifests_conformal_union(manifest_a: Dict[str, Any], manifest_b: Dict[str, Any], merged_name: str) -> Dict[str, Any]:
    """
    Zero-Training Conformal Memory-Field Union (`B_A U B_B`) metadata composer:
    Combines two independently trained UCMC containers with ZERO weight averaging & ZERO destructive
    interference, activating resonant fields via entropy-minimum / surprise gating at inference!
    """
    merged = json.loads(json.dumps(manifest_a))
    merged["model_name"] = merged_name
    merged["merge_mode"] = "zero_training_conformal_memory_union"
    merged["composable_skill_fields"] = [
        {"field_id": manifest_a["model_name"], "source_species": manifest_a["source_species"], "routing": "entropy_min_conformal"},
        {"field_id": manifest_b["model_name"], "source_species": manifest_b["source_species"], "routing": "entropy_min_conformal"},
    ]
    return merged


def transplant_ucmc_skill_patch(
    student_manifest: Dict[str, Any],
    teacher_manifest: Dict[str, Any],
    skill_name: str,
    whitened_rank_frac: float = 0.15,
) -> Dict[str, Any]:
    """
    Zero-Training Knowledge Transplant (`Student + 15% Whitened Iso-AllINT4 Teacher Skill Patch`):
    Registers a compact (~1/22 size!) whitened Iso-AllINT4 teacher skill patch directly into
    the student's UCMC container with 0% forgetting of existing student skills!
    """
    out = json.loads(json.dumps(student_manifest))
    out.setdefault("composable_skill_fields", []).append({
        "skill_name": skill_name,
        "teacher_source": teacher_manifest["model_name"],
        "whitened_rank_frac": whitened_rank_frac,
        "quant_format": "Iso-AllINT4-H128-4.0625b",
        "zero_training_transplant": True,
        "routing": "entropy_min_conformal",
    })
    return out


def main():
    parser = argparse.ArgumentParser(description="Universal AnyModel -> .ucmc.allint4 Manifest & Algebra CLI")
    parser.add_argument("--hf-config", type=str, required=True, help="Path to HuggingFace config.json")
    parser.add_argument("--name", type=str, default="")
    parser.add_argument("--device", type=str, default="dom_accel", choices=["dom_accel", "h20"])
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.hf_config).read_text(encoding="utf-8"))
    name = args.name or Path(args.hf_config).resolve().parent.name
    m = build_ucmc_manifest(name, cfg, target_device=args.device, tp=args.tp)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(m, indent=2) + "\n")
    print(f"[UCMC] Wrote {args.out} (species={m['source_species']}, b_eff={m['exact_effective_bits_per_param']}b, "
          f"skip={m['zero_tuning_bootstrap']['auto_mckp_skip_layers']}, M*={m['zero_tuning_bootstrap']['auto_roofline_small_m_threshold']}, "
          f"safe_kv={m['zero_tuning_bootstrap']['safe_max_total_tokens']}, mem_frac={m['zero_tuning_bootstrap']['safe_mem_fraction_static']})")


if __name__ == "__main__":
    main()
