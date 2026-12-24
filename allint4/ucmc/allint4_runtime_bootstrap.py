#!/usr/bin/env python3
"""
Unified SGLang / AllINT4 Runtime Bootstrap Hook (Auto-MCKP + Auto-Roofline).

Drop-in integration layer for SGLang serving hooks (`mla_moe_hook`, `hybrid_gdn_328b`,
`hybrid_w4a8_hook`) and offline converters:
  1. Automatically resolves `skip_layers` from checkpoint `quantize_config.json`
     (or Theorem 1B/U7-MCKP boundary prior fallback) with ZERO manual env vars.
  2. Automatically calibrates `SMALL_M_THRESHOLD` (`M*`) via Theorem S2 Roofline
     warmup benchmark/cache with ZERO hardcoded `0`.
  3. Populates the active runtime configuration object AND exports normalized
     environment variables so downstream SGLang / XPU/CUDA C++ kernels honor both
     decisions seamlessly.
"""
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

_UCMC_DIR = Path(__file__).resolve().parent
if str(_UCMC_DIR) not in sys.path:
    sys.path.insert(0, str(_UCMC_DIR))

from auto_kv_budget import FLAGSHIP_KV_SPECS, ModelKVSpec, resolve_auto_kv_budget
from auto_mckp_layer_guard import resolve_skip_layers_for_loader
from auto_roofline_calibrate import AnalyticalHardwareProfile, resolve_small_m_threshold


# Tracks env vars exported by bootstrap itself (key -> value last exported), stored on
# `sys` so importing via BOTH `allint4.ucmc.allint4_runtime_bootstrap` AND
# `allint4_runtime_bootstrap` shares ONE canonical `_MANAGED_ENV` dictionary.
def _get_managed_env() -> Dict[str, str]:
    managed = getattr(sys, "_allint4_managed_env", None)
    if not isinstance(managed, dict):
        managed = {}
        setattr(sys, "_allint4_managed_env", managed)
    return managed


_MANAGED_ENV: Dict[str, str] = _get_managed_env()


def _infer_num_layers(
    model_path: Optional[str],
    num_layers: Optional[int],
    mckp_res: Dict[str, Any],
    kv_budget_preset: Optional[Any],
) -> Optional[int]:
    if num_layers is not None:
        return int(num_layers)
    if model_path:
        cfg_fp = Path(model_path) / "config.json"
        if cfg_fp.exists():
            try:
                mcfg = json.loads(cfg_fp.read_text(encoding="utf-8"))
                n_cfg = (
                    (mcfg.get("text_config") or {}).get("num_hidden_layers")
                    or (mcfg.get("llm_config") or {}).get("num_hidden_layers")
                    or (mcfg.get("language_config") or {}).get("num_hidden_layers")
                    or mcfg.get("num_hidden_layers")
                )
                if n_cfg is not None:
                    return int(n_cfg)
            except Exception:
                pass
    audit = mckp_res.get("audit")
    if isinstance(audit, dict) and audit.get("num_layers_total") is not None:
        return int(audit["num_layers_total"])
    if (
        kv_budget_preset is not None
        and hasattr(kv_budget_preset, "num_layers")
        and isinstance(getattr(kv_budget_preset, "num_layers", None), int)
        and not isinstance(getattr(kv_budget_preset, "num_layers", None), bool)
    ):
        return int(kv_budget_preset.num_layers)
    if isinstance(kv_budget_preset, str) and kv_budget_preset in FLAGSHIP_KV_SPECS:
        return int(FLAGSHIP_KV_SPECS[kv_budget_preset].num_layers)
    return None


def _validate_skip_layers(raw_skip_layers: List[int], resolved_num_layers: Optional[int]) -> Tuple[List[int], List[int]]:
    """
    Range-validate final `skip_layers` against `[0, num_layers - 1]` (or `>= 0` when
    `num_layers` is unknown), dropping out-of-range layer IDs cleanly.
    """
    valid: List[int] = []
    dropped: List[int] = []
    for x in sorted(set(int(v) for v in raw_skip_layers)):
        if x < 0 or (resolved_num_layers is not None and x >= resolved_num_layers):
            dropped.append(x)
        else:
            valid.append(x)
    return valid, dropped


def initialize_allint4_runtime(
    model_path: Optional[str],
    representative_shape_nk: Tuple[int, int] = (5120, 5120),
    num_layers: Optional[int] = None,
    first_quantizable_layer: int = 0,
    max_vram_overhead_pct: float = 5.0,
    w4a4_runner: Optional[Callable[[int, int, int], float]] = None,
    w4a8_runner: Optional[Callable[[int, int, int], float]] = None,
    analytical_profile: Optional[AnalyticalHardwareProfile] = None,
    device_name: Optional[str] = None,
    cache_path: Optional[Path] = None,
    use_cache: bool = True,
    kv_budget_preset: Optional[Any] = None,
    kv_budget_kwargs: Optional[Dict[str, Any]] = None,
    export_to_env: bool = True,
    emit_banner: bool = True,
) -> Dict[str, Any]:
    """
    One-call startup initializer invoked at SGLang model load / warmup.
    Resolves all 3 Zero-Tuning pillars:
      1. Auto-MCKP `skip_layers` (Theorem U7-MCKP + 1B)
      2. Auto-Roofline `small_m_threshold` (Theorem S2)
      3. Deterministic Zero-OOM `AUTO_KV_MAX_TOTAL_TOKENS` (Byte-Level Memory Ledger)
    """
    # Temporarily clear any env vars that were set by a previous bootstrap call
    # and have NOT been modified by the user.
    managed_env = _get_managed_env()
    stashed_managed: Dict[str, str] = {}
    for key in list(managed_env.keys()):
        expected = managed_env[key]
        if os.environ.get(key) == expected:
            stashed_managed[key] = os.environ.pop(key)
        else:
            managed_env.pop(key, None)

    try:
        mckp = resolve_skip_layers_for_loader(
            model_path=model_path,
            num_layers=num_layers,
            first_quantizable_layer=first_quantizable_layer,
            max_vram_overhead_pct=max_vram_overhead_pct,
        )
        roof = resolve_small_m_threshold(
            shape_nk=representative_shape_nk,
            w4a4_runner=w4a4_runner,
            w4a8_runner=w4a8_runner,
            analytical_profile=analytical_profile,
            device_name=device_name,
            cache_path=cache_path,
            use_cache=use_cache,
            emit_banner=emit_banner,
        )

        resolved_num_layers = _infer_num_layers(model_path, num_layers, mckp, kv_budget_preset)
        skip_layers, dropped_skip_layers = _validate_skip_layers(list(mckp["skip_layers"]), resolved_num_layers)
        m_star = int(roof["small_m_threshold"])

        kv_res: Optional[Dict[str, Any]] = None
        if kv_budget_preset is not None:
            kw = dict(kv_budget_kwargs or {})
            kw.setdefault("skip_layers_count", len(skip_layers))
            kw.setdefault("emit_banner", emit_banner)
            kv_res = resolve_auto_kv_budget(kv_budget_preset, **kw)
    except Exception:
        for key, val in stashed_managed.items():
            os.environ[key] = val
        raise

    if export_to_env:
        for key in stashed_managed:
            managed_env.pop(key, None)
        skip_csv = ",".join(str(x) for x in skip_layers)
        # Always synchronize BOTH skip-layer env vars to the canonical validated skip list
        # so downstream MoE/dense kernels NEVER observe conflicting or out-of-range indices.
        for key in ("ALLINT4_SKIP_LAYERS", "ALLINT4_MOE_SKIP_LAYERS"):
            was_user_set = bool(os.environ.get(key))
            if skip_csv:
                os.environ[key] = skip_csv
                if not was_user_set:
                    managed_env[key] = skip_csv
            elif was_user_set:
                os.environ[key] = "none"
        for key in ("ALLINT4_SMALL_M_THRESHOLD", "ALLINT4_SMALL_M_THRESHOLD_ALT"):
            was_user_set = bool(os.environ.get(key))
            os.environ[key] = str(m_star)
            if not was_user_set:
                managed_env[key] = str(m_star)
        if kv_res is not None and not os.environ.get("AUTO_KV_MAX_TOTAL_TOKENS"):
            kv_val = str(kv_res["max_total_tokens"])
            os.environ["AUTO_KV_MAX_TOTAL_TOKENS"] = kv_val
            managed_env["AUTO_KV_MAX_TOTAL_TOKENS"] = kv_val
    else:
        for key, val in stashed_managed.items():
            os.environ[key] = val

    if emit_banner:
        print(
            f"[AllINT4 Auto-MCKP] model={model_path or 'unspecified'} -> "
            f"skip_layers={skip_layers} (source={mckp['source']})",
            flush=True,
        )
        if dropped_skip_layers:
            print(
                f"[AllINT4 Auto-MCKP WARN] dropped out-of-range skip_layers={dropped_skip_layers} "
                f"(valid range: [0, {resolved_num_layers - 1 if resolved_num_layers is not None else 'inf'}])",
                flush=True,
            )

    out: Dict[str, Any] = {
        "skip_layers": skip_layers,
        "skip_layers_source": mckp["source"],
        "skip_layers_audit": mckp.get("audit"),
        "invalid_skip_layers_dropped": dropped_skip_layers,
        "small_m_threshold": m_star,
        "small_m_source": roof["source"],
        "roofline_audit": roof,
    }
    if kv_res is not None:
        safety_check = kv_res["safety_check"]
        auto_budget_feasible = bool(kv_res.get("auto_budget_feasible", kv_res["ledger"]["feasible_zero_oom"]))
        effective_request_safe = bool(kv_res.get("effective_request_safe", safety_check["verdict"] == "SAFE"))
        ledger_out = dict(kv_res["ledger"])
        ledger_out["auto_budget_feasible"] = auto_budget_feasible
        ledger_out["effective_request_safe"] = effective_request_safe
        ledger_out["safety_check"] = safety_check
        # Never report feasible_zero_oom=True when an explicit user override triggers OOM_RISK!
        ledger_out["feasible_zero_oom"] = bool(auto_budget_feasible and effective_request_safe)

        out["auto_kv_max_total_tokens"] = kv_res["max_total_tokens"]
        out["auto_kv_source"] = kv_res["source"]
        out["safety_check"] = safety_check
        out["auto_kv_safety_check"] = safety_check
        out["auto_budget_feasible"] = auto_budget_feasible
        out["effective_request_safe"] = effective_request_safe
        out["auto_kv_ledger"] = ledger_out
    return out
