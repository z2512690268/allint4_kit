"""
[AllINT4 Self-Contained Converter] Converts BF16 / FP16 / FP32 / FP8 / NVFP4 / MXFP4 HF Checkpoints
into unified physical uint8 (4-bit nibble + 1-byte E5M3 scale) AllINT4 packages.
Zero external repo dependencies!

Usage:
  python3 convert.py --model <hf_dir> --out <packed_dir> --b-w 4.50 --b-a 8.0625 --b-kv auto
"""
import argparse, glob, json, os, shutil, time
import torch, torch.nn as nn, torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

try:
    from .source_adapters import detect_checkpoint_format, load_dequantized_state_dict
    from .backend_ops import BUILTIN_OOD_PROSE, fwht_128_addsub, split_g128_e5m3, pack_int4_nibbles, encode_e5m3_u8
    from .kv_cache import compute_kv_sealed_block_bytes, compute_kv_sealed_bits_per_scalar
except ImportError:
    from source_adapters import detect_checkpoint_format, load_dequantized_state_dict
    from backend_ops import BUILTIN_OOD_PROSE, fwht_128_addsub, split_g128_e5m3, pack_int4_nibbles, encode_e5m3_u8
    from kv_cache import compute_kv_sealed_block_bytes, compute_kv_sealed_bits_per_scalar


def _infer_model_head_dim(cfg) -> int:
    hd = getattr(cfg, "head_dim", None)
    if hd is None and hasattr(cfg, "text_config"):
        hd = getattr(cfg.text_config, "head_dim", None)
    if hd is not None and int(hd) > 0:
        return int(hd)
    hs = getattr(cfg, "hidden_size", None) or (getattr(cfg.text_config, "hidden_size", None) if hasattr(cfg, "text_config") else None)
    nh = getattr(cfg, "num_attention_heads", None) or (getattr(cfg.text_config, "num_attention_heads", None) if hasattr(cfg, "text_config") else None)
    if hs and nh:
        return int(hs) // int(nh)
    return 128


def auto_detect_rope_dims_physics(model: nn.Module, bias_thresh: float = 1.0) -> tuple[int, float]:
    max_kb = 0.0
    for nm, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and nm.endswith("k_proj") and (mod.bias is not None):
            v = float(mod.bias.detach().float().abs().max().item())
            if v > max_kb:
                max_kb = v
    return (64 if max_kb > bias_thresh else 16), round(max_kb, 4)


def dir_size_bytes(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            fp = os.path.join(root, fn)
            if os.path.isfile(fp) and not os.path.islink(fp):
                total += os.path.getsize(fp)
    return total



def _apply_hf5_weight_conversions(sd: dict, model: torch.nn.Module) -> dict:
    """Apply HF 5.x WeightRenaming + 2D->3D MoE expert stacking + q/k/v conv1d concat so FP8/NVFP4/MXFP4 checkpoints never drop weights!"""
    import re as _re
    # 1. Exact renamings (Glm5Next / LayerNorm)
    renames = [
        ("self_attn.f_a_proj.", "self_attn.forget_gate.f_a_proj."),
        ("self_attn.f_b_proj.", "self_attn.forget_gate.f_b_proj."),
        ("self_attn.dt_bias", "self_attn.forget_gate.dt_bias"),
        ("self_attn.A_log", "self_attn.forget_gate.A_log"),
        (".hc_attn_fn", ".attn_hc.fn"),
        (".hc_attn_base", ".attn_hc.base"),
        (".hc_attn_scale", ".attn_hc.scale"),
        (".hc_ffn_fn", ".ffn_hc.fn"),
        (".hc_ffn_base", ".ffn_hc.base"),
        (".hc_ffn_scale", ".ffn_hc.scale"),
        ("LayerNorm.gamma", "LayerNorm.weight"),
        ("LayerNorm.beta", "LayerNorm.bias"),
    ]
    new_sd = {}
    for k, v in list(sd.items()):
        nk = k
        for a, b in renames:
            if a in nk:
                nk = nk.replace(a, b)
        new_sd[nk] = v
    sd.clear()

    # 2. Concat q_conv1d + k_conv1d + v_conv1d -> conv1d (when model expects conv1d.weight)
    expected_params = set(dict(model.named_parameters()).keys()) | set(dict(model.named_buffers()).keys())
    for k in list(new_sd.keys()):
        if k.endswith(".self_attn.q_conv1d.weight"):
            pref = k[:-len("q_conv1d.weight")]
            tgt = pref + "conv1d.weight"
            kk = pref + "k_conv1d.weight"
            vk = pref + "v_conv1d.weight"
            if tgt in expected_params and kk in new_sd and vk in new_sd:
                new_sd[tgt] = torch.cat([new_sd.pop(k), new_sd.pop(kk), new_sd.pop(vk)], dim=0).contiguous()

    # 3. Stack 2D mlp.experts.{e}.{gate_proj,up_proj,down_proj}.weight -> 3D mlp.experts.{gate_up_proj,down_proj}
    exp_re = _re.compile(r"^(.*mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")
    groups = {}
    for k in list(new_sd.keys()):
        m = exp_re.match(k)
        if m:
            pref, eid, kind = m.group(1), int(m.group(2)), m.group(3)
            if (f"{pref}.gate_up_proj" in expected_params) or (f"{pref}.down_proj" in expected_params):
                groups.setdefault(pref, {}).setdefault(kind, {})[eid] = k
    for pref, kinds in groups.items():
        if "gate_proj" in kinds and "up_proj" in kinds and f"{pref}.gate_up_proj" in expected_params:
            E = max(kinds["gate_proj"].keys()) + 1
            gu = torch.stack([
                torch.cat([new_sd.pop(kinds["gate_proj"][e]), new_sd.pop(kinds["up_proj"][e])], dim=0)
                for e in range(E)
            ], dim=0).contiguous()
            new_sd[f"{pref}.gate_up_proj"] = gu
        if "down_proj" in kinds and f"{pref}.down_proj" in expected_params:
            E = max(kinds["down_proj"].keys()) + 1
            dn = torch.stack([new_sd.pop(kinds["down_proj"][e]) for e in range(E)], dim=0).contiguous()
            new_sd[f"{pref}.down_proj"] = dn
    print(f"[convert] Applied HF5 weight conversions: stacked {len(groups)} 3D MoE expert layers!", flush=True)
    return new_sd


@torch.no_grad()
def load_any_format_model(model_dir: str, dev: torch.device, *, trust_remote_code: bool = False):
    """Loads BF16/FP16/FP32 directly, OR auto-unpacks FP8/NVFP4/MXFP4 shards via source_adapters.py!
    Automatically stages >65GB (or >28GB compressed) checkpoints in host RAM and streams weights layer-by-layer to GPU for zero-OOM packing."""
    fmt_info = detect_checkpoint_format(model_dir)
    src_gb = dir_size_bytes(model_dir) / (1024 ** 3)
    gpu_gb = (torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)) if dev.type == "cuda" else 0.0
    use_cpu_stage = (dev.type != "cuda") or (fmt_info["format"] == "float" and src_gb > max(20.0, gpu_gb * 0.68)) or (fmt_info["format"] != "float" and src_gb > max(12.0, gpu_gb * 0.30))
    load_dev = torch.device("cpu") if use_cpu_stage else dev
    if fmt_info["format"] == "float":
        load_kw = dict(dtype=torch.bfloat16, trust_remote_code=trust_remote_code, attn_implementation="sdpa")
        try:
            import accelerate  # noqa: F401
            load_kw["device_map"] = str(load_dev)
            model = AutoModelForCausalLM.from_pretrained(model_dir, **load_kw).eval()
        except ImportError:
            model = AutoModelForCausalLM.from_pretrained(model_dir, **load_kw).to(load_dev).eval()
        return model, fmt_info, load_dev
    # Non-float source (FP8 / NVFP4 / MXFP4): strip quantization_config, instantiate clean skeleton, load dequantized state_dict!
    cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=trust_remote_code)
    if hasattr(cfg, "quantization_config"):
        cfg.quantization_config = None
    cfg._attn_implementation = "sdpa"
    sd, fmt_info = load_dequantized_state_dict(model_dir, device="cpu")
    with torch.device("meta"):
        try:
            model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=trust_remote_code)
        except ValueError:
            model = AutoModelForImageTextToText.from_config(cfg, trust_remote_code=trust_remote_code)
    sd = _apply_hf5_weight_conversions(sd, model)
    missing_k, unexp_k = model.load_state_dict(sd, strict=False, assign=True)
    print(f'[convert] load_state_dict done: missing={len(missing_k)} unexpected={len(unexp_k)} sample_missing={missing_k[:6]}', flush=True)
    del sd
    # Materialize any remaining non-persistent meta buffers (e.g. rotary inv_freq / causal masks) on CPU
    for mod in model.modules():
        if hasattr(mod, "inv_freq") and mod.inv_freq.device.type == "meta":
            try:
                if hasattr(mod, "rope_init_fn"):
                    inv_f, att_sc = mod.rope_init_fn(mod.config, device="cpu")
                    mod.register_buffer("inv_freq", inv_f, persistent=False)
                    if hasattr(mod, "attention_scaling"):
                        mod.attention_scaling = att_sc
                else:
                    fresh = type(mod)(config=getattr(mod, "config", cfg), device=torch.device("cpu"))
                    mod.register_buffer("inv_freq", fresh.inv_freq.clone(), persistent=False)
            except Exception:
                pass
    for nm, b in list(model.named_buffers()):
        if b.device.type == "meta":
            parts = nm.split(".")
            par = model
            for pp in parts[:-1]:
                par = getattr(par, pp)
            par.register_buffer(parts[-1], torch.zeros(b.shape, dtype=b.dtype, device="cpu"), persistent=False)
    if hasattr(model, "tie_weights"):
        try:
            model.tie_weights()
        except Exception:
            pass
    # Validate no required parameters remain uninitialized on meta (never silently zero-fill missing weights!)
    missing_params = [nm for nm, prm in model.named_parameters() if prm.device.type == "meta"]
    if missing_params:
        raise RuntimeError(
            f"[convert] Missing {len(missing_params)} required model parameter(s) in checkpoint "
            f"(refusing to silently zero-fill): {missing_params[:10]}"
        )
    if load_dev.type == "cuda":
        model = model.to(device=load_dev, dtype=torch.bfloat16)
    model.eval()
    return model, fmt_info, load_dev


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--b-w", type=float, default=4.50)
    ap.add_argument("--b-a", type=float, default=8.0625)
    ap.add_argument("--b-kv", default="auto")
    ap.add_argument("--guard-kappa", type=float, default=1000.0)
    ap.add_argument("--trust-remote-code", action="store_true",
                    help="Allow execution of custom Hugging Face code. Only for reviewed models.")
    args = ap.parse_args()

    t_start = time.time()
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    model, fmt_info, load_dev = load_any_format_model(args.model, dev, trust_remote_code=args.trust_remote_code)
    out_head = model.get_output_embeddings()
    has_deltanet = any(hasattr(m, "linear_attn") for _, m in model.named_modules())

    print(f"[allint4_kit/convert] Loaded {os.path.basename(args.model.rstrip('/'))} ({fmt_info['format']}) on {load_dev} in {time.time()-t_start:.1f}s; running telemetry...", flush=True)
    # Built-in single-forward telemetry (E_j + kappa + physical k_proj.bias)
    # When model is CPU-staged (>65GB) and a GPU is available, stream telemetry layer-by-layer on GPU (O(1 layer) HBM, ~100x faster than CPU forward!)
    t_tel = time.time()
    def _to_dev_tree(obj, d_):
        if isinstance(obj, torch.Tensor): return obj.to(d_, non_blocking=True)
        if isinstance(obj, tuple): return tuple(_to_dev_tree(x, d_) for x in obj)
        if isinstance(obj, list): return [_to_dev_tree(x, d_) for x in obj]
        if isinstance(obj, dict): return {k: _to_dev_tree(v, d_) for k, v in obj.items()}
        return obj
    stream_hooks, pinned_to_gpu = [], []
    use_stream_gpu = (load_dev.type == "cpu" and dev.type == "cuda")
    if use_stream_gpu:
        bb = getattr(model, "model", None)
        if bb is not None and hasattr(bb, "language_model"):
            bb = bb.language_model
        layers_mod = getattr(bb, "layers", None) if bb is not None else None
        if layers_mod is not None:
            for cname, hm in bb.named_children():
                if cname in ("embed_tokens", "layers"):
                    continue
                if sum(p_.numel() * p_.element_size() for p_ in hm.parameters()) < 1024 ** 3:
                    hm.to(dev)
                    pinned_to_gpu.append(hm)
            stream_mods = []
            if getattr(bb, "embed_tokens", None) is not None:
                stream_mods.append(bb.embed_tokens)
            stream_mods.extend(list(layers_mod))
            if out_head is not None:
                stream_mods.append(out_head)
            for sm in stream_mods:
                sm_bytes = sum(p_.numel() * p_.element_size() for p_ in sm.parameters())
                if sm_bytes <= 20 * (1024 ** 3):
                    def _pre_gpu(m_, args_, kwargs_):
                        m_.to(dev)
                        return _to_dev_tree(args_, dev), _to_dev_tree(kwargs_, dev)
                    def _post_cpu(m_, args_, out_):
                        m_.to("cpu")
                    stream_hooks.append(sm.register_forward_pre_hook(_pre_gpu, with_kwargs=True))
                    stream_hooks.append(sm.register_forward_hook(_post_cpu))
                else:
                    def _pre_cpu(m_, args_, kwargs_):
                        return _to_dev_tree(args_, torch.device("cpu")), _to_dev_tree(kwargs_, torch.device("cpu"))
                    stream_hooks.append(sm.register_forward_pre_hook(_pre_cpu, with_kwargs=True))
            ood_seqs = [tok(BUILTIN_OOD_PROSE[0], return_tensors="pt", truncation=True, max_length=128)["input_ids"].to(dev)]
        else:
            use_stream_gpu = False
    if not use_stream_gpu:
        if load_dev.type == "cpu":
            torch.set_num_threads(min(32, os.cpu_count() or 16))
            ood_seqs = [tok(BUILTIN_OOD_PROSE[0], return_tensors="pt", truncation=True, max_length=96)["input_ids"].to(load_dev)]
        else:
            ood_seqs = [tok(t, return_tensors="pt", truncation=True, max_length=256)["input_ids"].to(load_dev) for t in BUILTIN_OOD_PROSE]
    ch_e2, ch_cnt, max_kappa, hooks = {}, {}, {}, []
    for nm, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and (mod is not out_head):
            def _mk(n_):
                def _hk(_m, inp, _o):
                    x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    e = x.pow(2).sum(dim=0).cpu()
                    ch_e2[n_] = e if n_ not in ch_e2 else (ch_e2[n_] + e)
                    ch_cnt[n_] = ch_cnt.get(n_, 0) + x.shape[0]
                    kp = float((x.abs().amax() / x.pow(2).mean().sqrt().clamp(min=1e-8)).item())
                    if kp > max_kappa.get(n_, 0.0):
                        max_kappa[n_] = kp
                return _hk
            hooks.append(mod.register_forward_hook(_mk(nm)))
    try:
        for seq in ood_seqs:
            model(seq, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
        for h in stream_hooks:
            h.remove()
        for hm in pinned_to_gpu:
            hm.to("cpu")
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    telemetry_s = round(time.time() - t_tel, 2)
    print(f"[allint4_kit/convert] Telemetry done in {telemetry_s}s (stream_gpu={use_stream_gpu}, hooked={len(ch_e2)}); packing...", flush=True)

    kv_head_dim = _infer_model_head_dim(model.config)
    if str(args.b_kv).lower() == "auto":
        raw_rope_dims, max_kb = auto_detect_rope_dims_physics(model, bias_thresh=1.0)
        auto_rope_dims = min(kv_head_dim, raw_rope_dims)
        eff_b_kv = compute_kv_sealed_bits_per_scalar(kv_head_dim, auto_rope_dims)
    else:
        _, max_kb = auto_detect_rope_dims_physics(model, bias_thresh=1.0)
        req_b_kv = float(args.b_kv)
        raw_rd = 128 if req_b_kv >= 8.0 else (96 if req_b_kv >= 6.0 else max(0, min(64, (int(round(((req_b_kv - 4.3125) / 2.0) * 128)) // 8) * 8)))
        auto_rope_dims = min(kv_head_dim, raw_rd)
        eff_b_kv = compute_kv_sealed_bits_per_scalar(kv_head_dim, auto_rope_dims)
    kv_sealed_block_bytes = compute_kv_sealed_block_bytes(kv_head_dim, auto_rope_dims)

    tensors, layer_specs, auto_promoted, linear_names = {}, {}, [], set()
    for nm, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            linear_names.add(nm)
            is_head = (mod is out_head) or nm.endswith("lm_head")
            kp = max_kappa.get(nm, 0.0)
            is_guarded = (not is_head) and (args.guard_kappa > 0) and (kp > args.guard_kappa)
            if is_guarded:
                auto_promoted.append({"layer": nm, "max_kappa": round(kp, 2)})
            W = mod.weight.detach().to(device=dev, dtype=torch.float32)
            in_f, out_f = mod.in_features, mod.out_features
            k_pad = ((in_f + 127) // 128) * 128
            n_groups = k_pad // 128
            if k_pad > in_f:
                W = F.pad(W, (0, k_pad - in_f))
            perm = None
            if (not is_head) and (not is_guarded) and (args.b_w < 8.0 or (8.0625 < args.b_w < 12.0)) and nm in ch_e2:
                e2_dev = ch_e2[nm].to(dev)
                sal = (e2_dev / max(1, ch_cnt[nm])) * W[:, :in_f].pow(2).sum(dim=0)
                perm = torch.argsort(sal, descending=True)
                perm_pad = torch.cat([perm, torch.arange(in_f, k_pad, device=perm.device)]) if k_pad > in_f else perm
                W = W[:, perm_pad].contiguous()
                tensors[f"{nm}.perm"] = perm_pad.to(torch.int32).cpu()
            if mod.bias is not None:
                tensors[f"{nm}.bias"] = mod.bias.detach().to(torch.bfloat16).cpu()
            if is_head or is_guarded or (args.b_w >= 12.0):
                q0, q1, q2, sw = split_g128_e5m3(W, 3, 1.0)
                tensors[f"{nm}.s3_w0"] = pack_int4_nibbles(q0).cpu()
                tensors[f"{nm}.s3_w1"] = pack_int4_nibbles(q1).cpu()
                tensors[f"{nm}.s3_w2"] = pack_int4_nibbles(q2).cpu()
                tensors[f"{nm}.s3_sw"] = encode_e5m3_u8(sw).cpu()
                layer_specs[nm] = {"mode": "s3", "in_features": in_f, "out_features": out_f, "k_pad": k_pad}
            elif args.b_w > 8.0625:
                rho_3 = max(0.0, min(1.0, (args.b_w - 8.0625) / 4.0))
                g_s3 = int(round(n_groups * rho_3))
                n_s3 = g_s3 * 128
                n_w2 = k_pad - n_s3
                if n_s3 == k_pad:
                    q0, q1, q2, sw = split_g128_e5m3(W, 3, 1.0)
                    tensors[f"{nm}.s3_w0"] = pack_int4_nibbles(q0).cpu()
                    tensors[f"{nm}.s3_w1"] = pack_int4_nibbles(q1).cpu()
                    tensors[f"{nm}.s3_w2"] = pack_int4_nibbles(q2).cpu()
                    tensors[f"{nm}.s3_sw"] = encode_e5m3_u8(sw).cpu()
                    layer_specs[nm] = {"mode": "s3", "in_features": in_f, "out_features": out_f, "k_pad": k_pad}
                elif n_s3 == 0:
                    q0, q1, _, sw = split_g128_e5m3(W, 2, 1.0)
                    tensors[f"{nm}.w2_w0"] = pack_int4_nibbles(q0).cpu()
                    tensors[f"{nm}.w2_w1"] = pack_int4_nibbles(q1).cpu()
                    tensors[f"{nm}.w2_sw"] = encode_e5m3_u8(sw).cpu()
                    layer_specs[nm] = {"mode": "triphase", "in_features": in_f, "out_features": out_f, "k_pad": k_pad, "n_w2": k_pad, "n_a2_cold": 0, "n_a1": 0}
                else:
                    q0, q1, q2, sw = split_g128_e5m3(W[:, :n_s3], 3, 1.0)
                    tensors[f"{nm}.s23_w0"] = pack_int4_nibbles(q0).cpu()
                    tensors[f"{nm}.s23_w1"] = pack_int4_nibbles(q1).cpu()
                    tensors[f"{nm}.s23_w2"] = pack_int4_nibbles(q2).cpu()
                    tensors[f"{nm}.s23_sw"] = encode_e5m3_u8(sw).cpu()
                    q0b, q1b, _, swb = split_g128_e5m3(W[:, n_s3:], 2, 1.0)
                    tensors[f"{nm}.w2_w0"] = pack_int4_nibbles(q0b).cpu()
                    tensors[f"{nm}.w2_w1"] = pack_int4_nibbles(q1b).cpu()
                    tensors[f"{nm}.w2_sw"] = encode_e5m3_u8(swb).cpu()
                    layer_specs[nm] = {"mode": "s23", "in_features": in_f, "out_features": out_f, "k_pad": k_pad, "n_s3": n_s3, "n_w2": n_w2}
            else:
                rho_w = max(0.0, min(1.0, (args.b_w - 4.0625) / 4.0))
                rho_a = max(rho_w, min(1.0, (args.b_a - 4.0625) / 4.0))
                g_w2 = int(round(n_groups * rho_w))
                g_a2 = max(g_w2, int(round(n_groups * rho_a)))
                n_w2, n_a2_cold = g_w2 * 128, (g_a2 - g_w2) * 128
                n_a1 = k_pad - n_w2 - n_a2_cold
                if n_w2 > 0:
                    q0, q1, _, sw = split_g128_e5m3(W[:, :n_w2], 2, 1.0)
                    tensors[f"{nm}.w2_w0"] = pack_int4_nibbles(q0).cpu()
                    tensors[f"{nm}.w2_w1"] = pack_int4_nibbles(q1).cpu()
                    tensors[f"{nm}.w2_sw"] = encode_e5m3_u8(sw).cpu()
                if k_pad - n_w2 > 0:
                    Wc = fwht_128_addsub(W[:, n_w2:])
                    q0, _, _, sw = split_g128_e5m3(Wc, 1, 1.0)
                    tensors[f"{nm}.cold_w0"] = pack_int4_nibbles(q0).cpu()
                    tensors[f"{nm}.cold_sw"] = encode_e5m3_u8(sw).cpu()
                spec_d = {"mode": "triphase", "in_features": in_f, "out_features": out_f, "k_pad": k_pad, "n_w2": n_w2, "n_a2_cold": n_a2_cold, "n_a1": n_a1}
                if args.b_w < 4.0625 and ("down_proj" in nm):
                    spec_d["keep_ratio"] = round(max(0.25, min(1.0, args.b_w / 4.0625)), 6)
                layer_specs[nm] = spec_d
            if load_dev.type == "cpu":
                mod._parameters["weight"] = None

    # Pack custom TopKRouter (2D self.weight) & 3D MoE Experts (gate_up_proj [E, 2I, H], down_proj [E, H, I])!
    for nm, mod in model.named_modules():
        if nm in linear_names:
            continue
        cls_l = type(mod).__name__.lower()
        if ("router" in cls_l or nm.endswith(".gate")) and hasattr(mod, "weight") and isinstance(mod.weight, nn.Parameter) and mod.weight.ndim == 2:
            linear_names.add(nm)
            W = mod.weight.detach().to(device=dev, dtype=torch.float32)
            out_f, in_f = W.shape
            k_pad = ((in_f + 127) // 128) * 128
            if k_pad > in_f: W = F.pad(W, (0, k_pad - in_f))
            q0, q1, q2, sw = split_g128_e5m3(W, 3, 1.0)
            tensors[f"{nm}.s3_w0"] = pack_int4_nibbles(q0).cpu()
            tensors[f"{nm}.s3_w1"] = pack_int4_nibbles(q1).cpu()
            tensors[f"{nm}.s3_w2"] = pack_int4_nibbles(q2).cpu()
            tensors[f"{nm}.s3_sw"] = encode_e5m3_u8(sw).cpu()
            layer_specs[nm] = {"mode": "s3_router", "in_features": in_f, "out_features": out_f, "k_pad": k_pad}
            if load_dev.type == "cpu": mod._parameters["weight"] = None
        elif hasattr(mod, "gate_up_proj") and hasattr(mod, "down_proj") and isinstance(mod.gate_up_proj, nn.Parameter) and mod.gate_up_proj.ndim == 3:
            linear_names.add(nm)
            E, out_gu, in_gu = mod.gate_up_proj.shape
            _, out_dn, in_dn = mod.down_proj.shape
            h_pad = ((in_gu + 127) // 128) * 128
            i_pad = ((in_dn + 127) // 128) * 128
            a_slices = 1 if args.b_a <= 4.1 else (3 if args.b_a >= 12.0 else 2)
            moe_keep_ratio = round(max(0.25, min(1.0, args.b_w / 4.0625)), 6) if args.b_w < 4.0625 else 1.0

            def _pack_3d_proj(param_3d, in_d, k_pad_d, prefix):
                ng = k_pad_d // 128
                if args.b_w > 8.0625:
                    rho3 = max(0.0, min(1.0, (args.b_w - 8.0625) / 4.0))
                    n_s3 = int(round(ng * rho3)) * 128
                    n_w2 = k_pad_d - n_s3
                    n_c1 = 0
                else:
                    n_s3 = 0
                    rho2 = max(0.0, min(1.0, (args.b_w - 4.0625) / 4.0))
                    n_w2 = int(round(ng * rho2)) * 128
                    n_c1 = k_pad_d - n_w2
                s3_0, s3_1, s3_2, s3_s = [], [], [], []
                w2_0, w2_1, w2_s = [], [], []
                c1_0, c1_s = [], []
                bs_e = 16
                for e0 in range(0, E, bs_e):
                    e1 = min(E, e0 + bs_e)
                    ne = e1 - e0
                    We = param_3d.data[e0:e1].to(device=dev, dtype=torch.float32)
                    out_d = We.shape[1]
                    if k_pad_d > in_d: We = F.pad(We, (0, k_pad_d - in_d))
                    We2 = We.reshape(ne * out_d, k_pad_d)
                    if n_s3 > 0:
                        q0, q1, q2, sw = split_g128_e5m3(We2[:, :n_s3], 3, 1.0)
                        s3_0.append(pack_int4_nibbles(q0).reshape(ne, out_d, -1).cpu())
                        s3_1.append(pack_int4_nibbles(q1).reshape(ne, out_d, -1).cpu())
                        s3_2.append(pack_int4_nibbles(q2).reshape(ne, out_d, -1).cpu())
                        s3_s.append(encode_e5m3_u8(sw).reshape(ne, out_d, -1).cpu())
                    if n_w2 > 0:
                        q0, q1, _, sw = split_g128_e5m3(We2[:, n_s3:n_s3 + n_w2], 2, 1.0)
                        w2_0.append(pack_int4_nibbles(q0).reshape(ne, out_d, -1).cpu())
                        w2_1.append(pack_int4_nibbles(q1).reshape(ne, out_d, -1).cpu())
                        w2_s.append(encode_e5m3_u8(sw).reshape(ne, out_d, -1).cpu())
                    if n_c1 > 0:
                        q0, _, _, sw = split_g128_e5m3(fwht_128_addsub(We2[:, n_s3 + n_w2:]), 1, 1.0)
                        c1_0.append(pack_int4_nibbles(q0).reshape(ne, out_d, -1).cpu())
                        c1_s.append(encode_e5m3_u8(sw).reshape(ne, out_d, -1).cpu())
                if n_s3 > 0:
                    tensors[f"{nm}.{prefix}_s3_w0"] = torch.cat(s3_0, dim=0)
                    tensors[f"{nm}.{prefix}_s3_w1"] = torch.cat(s3_1, dim=0)
                    tensors[f"{nm}.{prefix}_s3_w2"] = torch.cat(s3_2, dim=0)
                    tensors[f"{nm}.{prefix}_s3_sw"] = torch.cat(s3_s, dim=0)
                if n_w2 > 0:
                    tensors[f"{nm}.{prefix}_w2_w0"] = torch.cat(w2_0, dim=0)
                    tensors[f"{nm}.{prefix}_w2_w1"] = torch.cat(w2_1, dim=0)
                    tensors[f"{nm}.{prefix}_w2_sw"] = torch.cat(w2_s, dim=0)
                if n_c1 > 0:
                    tensors[f"{nm}.{prefix}_w0"] = torch.cat(c1_0, dim=0)
                    tensors[f"{nm}.{prefix}_sw"] = torch.cat(c1_s, dim=0)
                return n_s3, n_w2, n_c1

            n_s3_gu, n_w2_gu, n_c1_gu = _pack_3d_proj(mod.gate_up_proj, in_gu, h_pad, "gu")
            n_s3_dn, n_w2_dn, n_c1_dn = _pack_3d_proj(mod.down_proj, in_dn, i_pad, "dn")
            layer_specs[nm] = {
                "mode": "moe3d", "num_experts": E,
                "in_gu": in_gu, "out_gu": out_gu, "h_pad": h_pad,
                "n_s3_gu": n_s3_gu, "n_w2_gu": n_w2_gu, "n_c1_gu": n_c1_gu,
                "in_dn": in_dn, "out_dn": out_dn, "i_pad": i_pad,
                "n_s3_dn": n_s3_dn, "n_w2_dn": n_w2_dn, "n_c1_dn": n_c1_dn,
                "a_slices": a_slices, "moe_keep_ratio": moe_keep_ratio,
            }
            if load_dev.type == "cpu":
                mod._parameters["gate_up_proj"] = None
                mod._parameters["down_proj"] = None

    # Save persistent non-inv_freq buffers on packed linear/router modules (e.g. MoE router e_score_correction_bias)
    for bname, buf in model.named_buffers():
        if (
            (buf is not None)
            and (not buf.is_meta)
            and ("inv_freq" not in bname)
            and ("rotary_emb" not in bname)
            and (bname.rpartition(".")[0] in linear_names)
            and (bname not in tensors)
        ):
            tensors[bname] = buf.detach().cpu().contiguous().clone()
    for pname, param in model.named_parameters():
        p_mod, _, p_attr = pname.rpartition(".")
        if p_mod in linear_names and p_attr in ("weight", "bias", "gate_up_proj", "down_proj"):
            continue
        if (pname.endswith("embed_tokens.weight") or "ngram_embedding" in pname) and param.ndim == 2:
            pf = param.detach().float()
            if not torch.isfinite(pf).all():
                raise ValueError(f"Non-finite values in embedding parameter {pname}")
            row_amax = pf.abs().amax(dim=-1, keepdim=True)
            nonzero_row = row_amax > 0.0
            sc_raw = row_amax / 127.0
            if (nonzero_row & (~torch.isfinite(sc_raw) | (sc_raw <= 0.0))).any():
                raise ValueError(
                    f"Embedding row scale non-finite or underflowed to zero in FP32 for {pname}"
                )
            sc_div = torch.where(nonzero_row, sc_raw, torch.ones_like(sc_raw))
            q8 = torch.where(
                nonzero_row,
                torch.round(pf / sc_div).clamp(-127, 127),
                torch.zeros_like(pf),
            ).to(torch.int8)
            sc_f32 = torch.where(nonzero_row, sc_raw, torch.zeros_like(sc_raw)).squeeze(-1).to(torch.float32)
            recon_bf16 = (q8.float() * sc_f32.unsqueeze(-1)).to(torch.bfloat16)
            if not torch.isfinite(recon_bf16).all():
                raise ValueError(f"Embedding quantization produced non-finite BF16 values for {pname}")
            src_nonzero_bf16 = param.detach().to(torch.bfloat16).abs().amax(dim=-1) > 0
            if (src_nonzero_bf16 & (recon_bf16.abs().amax(dim=-1) == 0)).any():
                raise ValueError(
                    f"Embedding quantization underflowed non-zero BF16 row(s) to all-zero for {pname}"
                )
            tensors[f"__emb_q8__.{pname}"] = q8.cpu()
            tensors[f"__emb_sc__.{pname}"] = sc_f32.cpu()
        else:
            tensors[f"__raw__.{pname}"] = param.detach().to(torch.bfloat16).cpu() if param.is_floating_point() else param.detach().cpu()

    for bname, buf in model.named_buffers():
        if buf is None or buf.is_meta or bname.rpartition(".")[0] in linear_names or "rotary_emb" in bname:
            continue
        tensors[f"__buf__.{bname}"] = buf.detach().cpu().contiguous().clone()

    # Deduplicate/clone any tensors sharing underlying CPU storage so safetensors.save_file never rejects them
    seen_storage_ptrs = set()
    for tk in list(tensors.keys()):
        t = tensors[tk].detach().cpu().contiguous()
        if t.numel() > 0:
            s_ptr = t.untyped_storage().data_ptr()
            if s_ptr in seen_storage_ptrs:
                t = t.clone()
                s_ptr = t.untyped_storage().data_ptr()
            seen_storage_ptrs.add(s_ptr)
        tensors[tk] = t

    for pat in ["config.json", "generation_config.json", "tokenizer*", "vocab*", "merges*", "special_tokens_map.json", "chat_template*"]:
        for fp in glob.glob(os.path.join(args.model, pat)):
            if os.path.isfile(fp):
                shutil.copy2(fp, os.path.join(args.out, os.path.basename(fp)))
    # Strip source quantization_config from copied config.json so standalone runner builds clean skeleton
    dst_cfg_p = os.path.join(args.out, "config.json")
    if os.path.exists(dst_cfg_p):
        cobj = json.load(open(dst_cfg_p))
        cobj.pop("quantization_config", None)
        with open(dst_cfg_p, "w") as f:
            json.dump(cobj, f, indent=2)

    save_file(tensors, os.path.join(args.out, "model_allint4.safetensors"))
    src_b, dst_b = dir_size_bytes(args.model), dir_size_bytes(args.out)
    manifest = {
        "format": "AllINT4-Physical-Packed-v1", "source_format_detected": fmt_info["format"],
        "source_model": os.path.basename(args.model.rstrip("/")),
        "b_W": args.b_w, "b_A": args.b_a, "b_KV_effective": eff_b_kv,
        "kv_head_dim": kv_head_dim,
        "kv_sealed_bytes_per_block_per_head": kv_sealed_block_bytes,
        "kv_bits_scope": "complete_sealed_32tok_block_excluding_unsealed_tail_and_transient_raw",
        "auto_rope_dims": auto_rope_dims, "max_k_proj_bias": max_kb,
        "auto_promoted_layers": auto_promoted, "has_deltanet": has_deltanet,
        "telemetry_s": telemetry_s, "src_disk_gb": round(src_b / (1024**3), 3),
        "packed_disk_gb": round(dst_b / (1024**3), 3), "disk_compression_ratio": round(src_b / max(1, dst_b), 2),
        "convert_total_s": round(time.time() - t_start, 1), "layer_specs": layer_specs,
    }
    with open(os.path.join(args.out, "allint4_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[allint4_kit/convert] {manifest['source_model']} ({fmt_info['format']}) -> {manifest['packed_disk_gb']}GB ({manifest['disk_compression_ratio']}x) | d_RoPE={auto_rope_dims} | total={manifest['convert_total_s']}s")

if __name__ == "__main__":
    main()
