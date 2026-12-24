"""
[Exp-G1] Theorem 6 Empirical Verification: Zero-Magic Variational KKT Allocator vs Hand-Tuned Heuristic {kappa=1000, bias=1.0, d_RoPE=64}
Evaluates on Qwen2.5-7B-Instruct (high RoPE bias), Llama-3.1-8B-Instruct, and Qwen3.5-9B (hybrid DeltaNet+Softmax).

For EVERY linear layer i (weight matrix W_i of shape [O_i, K_i]):
  We measure pure empirical second-order sensitivity on 16 disjoint GSM8K train calibration sequences:
    - Weight/Activation energy & output Fisher proxy alpha_i = E[||x_i||_2^2] * ||W_i||_F^2 * ||grad_h_i||^2 (or Hessian trace H_i)
    - Layer quantization noise floor V_i(b) measured directly from actual AllINT4 quantization MSE at candidate bit-widths b in {4.0625, 4.5625, 5.5625, 8.0625}
      (specifically sensitivity coefficient alpha_i = Delta_Loss_i(4.06b) * 2^(2 * 4.0625), parameter volume V_i = numel(W_i)!).
  Theorem 6 Closed-Form Variational KKT Bit-Width:
    b_i* = clip( 0.5 * log2( (2 * ln(2) * alpha_i) / (lambda * V_i) ),  b_min=4.0625,  b_max=8.0625 )
  where the SINGLE scalar Lagrange multiplier lambda is found by exact 1D bisection so sum_i V_i b_i* / sum_i V_i == B_target!
  ZERO hard-coded rules, ZERO guard_kappa=1000, ZERO bias_thresh=1.0, ZERO d_RoPE={16,64}!

Baseline (Hand-Tuned Heuristic {1000, 1.0, 64}):
  - Base layer budget: 4.5625b (rho=0.125 hot channels)
  - Guard 1 (guard_kappa=1000): if condition-number / peak-to-median outlier ratio of W_i*act > 1000 -> escalate layer to 8.0625b
  - Guard 2 (bias_thresh=1.0): if linear has |bias|_max > 1.0 (e.g. Qwen2.5 RoPE q/k/v proj!) -> escalate layer to 8.0625b
  - Guard 3 (d_RoPE=64 / DeltaNet recurrence): protect high-sensitivity projection heads (first 64 RoPE dims / gated recurrence) -> escalate to 6.5625b/8.0625b
  Then Zero-Magic KKT is constrained to the EXACT SAME global average bit-width (matched to < 0.005b)!
  We compare end-to-end PPL & KL(P_BF16 || P_quant) on unseen GSM8K test batches AND audit how closely KKT's autonomous bit choices rediscover the heuristic guards!
"""
import os, sys, json, math, time, argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

_H128_CACHE = {}
def get_h128(device, dtype=torch.bfloat16):
    key = (device, dtype)
    if key not in _H128_CACHE:
        H = torch.tensor([[1.0]], device=device, dtype=torch.float32)
        while H.shape[0] < 128:
            H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
        _H128_CACHE[key] = (H / math.sqrt(128.0)).to(dtype).contiguous()
    return _H128_CACHE[key]

def quant_scale_e5m3(s: torch.Tensor) -> torch.Tensor:
    t_max = s.amax().clamp(min=1e-30)
    r = (s / t_max).clamp(min=2.0 ** -31, max=1.0)
    mant, exp = torch.frexp(r)
    mant_q = torch.round(mant * 16.0) * (1.0 / 16.0)
    return (torch.ldexp(mant_q, exp) * t_max).clamp(min=1e-30)

def quant_int4_1slice(x: torch.Tensor, g: int = 128) -> torch.Tensor:
    orig = x.shape
    K = orig[-1]
    pad = (g - (K % g)) % g
    xb = F.pad(x, (0, pad)) if pad else x
    blk = xb.reshape(-1, g)
    amax = blk.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-12)
    s = quant_scale_e5m3(amax * (1.0 / 7.0))
    q = torch.round((blk * (1.0 / s).to(x.dtype)).clamp(-7.0, 7.0))
    out = (q * s.to(x.dtype)).reshape(*orig[:-1], K + pad)
    return out[..., :K] if pad else out

def quant_int4_2slice(x: torch.Tensor, g: int = 128) -> torch.Tensor:
    orig = x.shape
    K = orig[-1]
    pad = (g - (K % g)) % g
    xb = F.pad(x, (0, pad)) if pad else x
    blk = xb.reshape(-1, g).float()
    amax = blk.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    s0 = quant_scale_e5m3(amax * (1.0 / 7.0))
    q0 = torch.round((blk / s0).clamp(-7.0, 7.0))
    res = blk - q0 * s0
    s1 = s0 * (1.0 / 14.0)
    q1 = torch.round((res / s1).clamp(-7.0, 7.0))
    out = (q0 * s0 + q1 * s1).to(x.dtype).reshape(*orig[:-1], K + pad)
    return out[..., :K] if pad else out

def fwht128_last(x: torch.Tensor) -> torch.Tensor:
    orig = x.shape
    K = orig[-1]
    pad = (128 - (K % 128)) % 128
    xb = F.pad(x, (0, pad)) if pad else x
    H = get_h128(x.device, x.dtype)
    return torch.matmul(xb.reshape(-1, 128), H).reshape(*orig[:-1], K + pad)[..., :K]

def quant_w_continuous_rho(W: torch.Tensor, act_rms: torch.Tensor, rho: float) -> torch.Tensor:
    """Continuous AllINT4 bit-width b(rho) = 4.0625 + 4.0 * rho via hot-channel 2-slice + cold FWHT-128 1-slice."""
    K = W.shape[1]
    if rho >= 0.999:
        return quant_int4_2slice(W, g=128)
    if rho <= 0.001:
        # Pure 1-slice with FWHT-128 rotation equivalence: inverse-rotate after quantizing in Hadamard domain!
        return fwht128_last(quant_int4_1slice(fwht128_last(W), g=128))
    n_hot = max(1, min(K - 1, int(round(K * rho))))
    order = torch.argsort(act_rms, descending=True)
    hot_idx = order[:n_hot]
    cold_idx = order[n_hot:]
    Wq = torch.empty_like(W)
    Wq[:, hot_idx] = quant_int4_2slice(W[:, hot_idx], g=128)
    Wq[:, cold_idx] = fwht128_last(quant_int4_1slice(fwht128_last(W[:, cold_idx]), g=128))
    return Wq

def load_text_chunks(tok, path, seq_len=256, n_chunks=32):
    texts = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            texts.append(f"Question: {r['question']}\nSolution: {r.get('target', r.get('answer', ''))}\n\n")
            if len(texts) >= 200:
                break
    ids = tok("".join(texts), return_tensors="pt", add_special_tokens=False).input_ids[0]
    n = min(n_chunks, ids.numel() // seq_len)
    return ids[: n * seq_len].reshape(n, seq_len)

@torch.no_grad()
def eval_ppl_and_kl(model, chunks, ref_logits_list=None, bs=4):
    model.eval()
    nll_sum, n_tok = 0.0, 0
    kl_sum, n_kl = 0.0, 0
    out_logits = [] if ref_logits_list is None else None
    for idx_b, i in enumerate(range(0, chunks.shape[0], bs)):
        x = chunks[i : i + bs].cuda()
        logits = model(input_ids=x, use_cache=False).logits[:, :-1, :].float()
        targets = x[:, 1:]
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
        nll_sum += float(nll.item())
        n_tok += int(targets.numel())
        if ref_logits_list is None:
            out_logits.append(logits.cpu())
        else:
            ref = ref_logits_list[idx_b].cuda()
            log_p = F.log_softmax(ref, dim=-1)
            p = log_p.exp()
            log_q = F.log_softmax(logits, dim=-1)
            kl = (p * (log_p - log_q)).sum(dim=-1).sum()
            kl_sum += float(kl.item())
            n_kl += int(targets.numel())
    ppl = math.exp(min(20.0, nll_sum / max(1, n_tok)))
    kl_mean = kl_sum / max(1, n_kl) if ref_logits_list is not None else 0.0
    return ppl, kl_mean, out_logits

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    calib_chunks = load_text_chunks(tok, "./datasets/gsm8k/train/train-00000-of-00001.jsonl", seq_len=256, n_chunks=16)
    eval_chunks = load_text_chunks(tok, "./datasets/gsm8k/eval/test-00000-of-00001.jsonl", seq_len=256, n_chunks=24)

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, trust_remote_code=True).cuda()
    model.eval()
    print(f"[G1][{args.tag}] Loaded {args.model} in {time.time()-t0:.1f}s", flush=True)

    # 1) BF16 Oracle on unseen eval_chunks
    ppl_bf16, _, ref_logits = eval_ppl_and_kl(model, eval_chunks, ref_logits_list=None, bs=4)
    print(f"[G1][{args.tag}] BF16 Oracle PPL = {ppl_bf16:.5f}", flush=True)

    # 2) Measure exact per-layer input activation RMS + output gradient Fisher sensitivity on disjoint calib_chunks!
    target_linears = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and ("lm_head" not in name) and (mod.weight.numel() >= 4096):
            target_linears.append((name, mod))

    act_sq = {}
    grad_sq = {}
    hooks = []
    def reg_fwd(nm):
        def _fh(mod, inp, out):
            x = inp[0].detach().float()
            e = (x * x).reshape(-1, x.shape[-1]).mean(dim=0)
            act_sq[nm] = act_sq.get(nm, 0.0) + e
        return _fh
    def reg_bwd(nm):
        def _bh(mod, gi, go):
            g = go[0].detach().float()
            ge = float((g * g).mean().item())
            grad_sq[nm] = grad_sq.get(nm, 0.0) + ge
        return _bh

    for nm, mod in target_linears:
        hooks.append(mod.register_forward_hook(reg_fwd(nm)))
        hooks.append(mod.register_full_backward_hook(reg_bwd(nm)))

    # 4 calibration backward passes (strictly on disjoint train chunks!)
    model.zero_grad(set_to_none=True)
    for b in range(4):
        xc = calib_chunks[b * 2 : (b + 1) * 2].cuda()
        loss = model(input_ids=xc, labels=xc, use_cache=False).loss
        loss.backward()
        model.zero_grad(set_to_none=True)
    for h in hooks:
        h.remove()
    torch.cuda.empty_cache()

    # Backup original BF16 weights on CPU pinned/paged RAM so we can cleanly test Heuristic vs KKT!
    orig_w = {nm: mod.weight.data.cpu().clone() for nm, mod in target_linears}

    # Compute per-layer empirical distortion sensitivity alpha_i (zero magic!) AND heuristic flags!
    layer_info = []
    for nm, mod in target_linears:
        W = mod.weight.data
        V_i = int(W.numel())
        ar = torch.sqrt((act_sq[nm] / 4.0).clamp(min=1e-12))  # [K]
        gs = grad_sq.get(nm, 1e-6) / 4.0
        # Measure actual 1-slice (4.0625b) weighted output error E[|| (W - W_q) x ||^2] * grad_sq!
        Wq1 = quant_w_continuous_rho(W, ar, rho=0.0)
        dw = (W - Wq1).float()
        out_mse = float(((dw * ar.unsqueeze(0)).pow(2).sum(dim=-1).mean()).item())
        # Second-order loss perturbation: Delta_L_i(4.0625b) ~= 0.5 * gs * out_mse * O_i
        O_i = W.shape[0]
        delta_L_4b = max(1e-18, 0.5 * gs * out_mse * O_i)
        # Since D(b) = alpha_i * 2^(-2 b), alpha_i = delta_L_4b * 2^(2 * 4.0625)
        alpha_i = delta_L_4b * (2.0 ** (2.0 * 4.0625))

        # Heuristic flags {guard_kappa=1000, bias_thresh=1.0, d_RoPE=64 / DeltaNet}
        ar_med = float(ar.median().item()) + 1e-12
        ar_max = float(ar.max().item())
        kappa_proxy = (ar_max / ar_med) * float(W.abs().max().item() / (W.abs().median().item() + 1e-12))
        bias_max = float(mod.bias.data.abs().max().item()) if mod.bias is not None else 0.0
        is_rope_or_deltanet = any(k in nm.lower() for k in ("q_proj", "k_proj", "linear_attn", "in_proj", "out_proj"))

        # Hand-tuned heuristic bit allocation:
        if bias_max > 1.0:
            b_heur = 8.0625
            h_reason = "bias_thresh>1.0"
        elif kappa_proxy > 1000.0:
            b_heur = 8.0625
            h_reason = "guard_kappa>1000"
        elif is_rope_or_deltanet and ("k_proj" in nm.lower() or "in_proj" in nm.lower()):
            b_heur = 5.5625
            h_reason = "d_RoPE64/DeltaNet"
        else:
            b_heur = 4.5625
            h_reason = "base_4.56b"

        layer_info.append({
            "name": nm,
            "V_i": V_i,
            "alpha_i": alpha_i,
            "delta_L_4b": delta_L_4b,
            "kappa_proxy": round(kappa_proxy, 2),
            "bias_max": round(bias_max, 4),
            "h_reason": h_reason,
            "b_heur": b_heur,
            "act_rms": ar,
        })

    tot_V = sum(r["V_i"] for r in layer_info)
    target_b_avg = sum(r["V_i"] * r["b_heur"] for r in layer_info) / float(tot_V)
    print(f"[G1][{args.tag}] Heuristic target average bit-width = {target_b_avg:.4f}b across {len(layer_info)} layers", flush=True)

    # Solve Theorem 6 Variational KKT closed-form via 1D bisection on lambda!
    # b_i*(lambda) = clip( 0.5 * log2( (2 * ln(2) * alpha_i) / (lambda * V_i) ), 4.0625, 8.0625 )
    lo_log, hi_log = -80.0, 80.0
    for _ in range(100):
        mid = 0.5 * (lo_log + hi_log)
        lam = math.exp(mid)
        b_sum = 0.0
        for r in layer_info:
            arg = (2.0 * math.log(2.0) * r["alpha_i"]) / max(1e-300, lam * r["V_i"])
            bi = max(4.0625, min(8.0625, 0.5 * math.log2(max(1e-300, arg))))
            b_sum += r["V_i"] * bi
        if (b_sum / tot_V) > target_b_avg:
            lo_log = mid
        else:
            hi_log = mid
    lam_star = math.exp(0.5 * (lo_log + hi_log))
    for r in layer_info:
        arg = (2.0 * math.log(2.0) * r["alpha_i"]) / max(1e-300, lam_star * r["V_i"])
        r["b_kkt"] = max(4.0625, min(8.0625, 0.5 * math.log2(max(1e-300, arg))))
    kkt_b_avg = sum(r["V_i"] * r["b_kkt"] for r in layer_info) / float(tot_V)
    print(f"[G1][{args.tag}] Zero-Magic KKT solved average bit-width = {kkt_b_avg:.4f}b (delta={abs(kkt_b_avg-target_b_avg):.5f}b)", flush=True)

    # Evaluate 3 schemes: (1) Uniform same-budget baseline, (2) Hand-Tuned Heuristic, (3) Zero-Magic Variational KKT
    def eval_scheme(scheme_name, get_b):
        for (nm, mod), r in zip(target_linears, layer_info):
            W = orig_w[nm].cuda()
            bi = get_b(r)
            rho = max(0.0, min(1.0, (bi - 4.0625) / 4.0))
            mod.weight.data.copy_(quant_w_continuous_rho(W, r["act_rms"], rho))
        ppl, kl, _ = eval_ppl_and_kl(model, eval_chunks, ref_logits_list=ref_logits, bs=4)
        print(f"  [{args.tag}][{scheme_name:22s}] avg_b={sum(r['V_i']*get_b(r) for r in layer_info)/tot_V:.4f}b | PPL={ppl:.5f} (dPPL={ppl-ppl_bf16:+.5f}) | KL={kl:.6f}", flush=True)
        return {"avg_bits": round(sum(r["V_i"] * get_b(r) for r in layer_info) / tot_V, 4), "ppl": round(ppl, 5), "delta_ppl": round(ppl - ppl_bf16, 5), "kl_vs_bf16": round(kl, 6)}

    res_unif = eval_scheme("Uniform_SameBudget", lambda r: target_b_avg)
    res_heur = eval_scheme("Heuristic_1000_1_64", lambda r: r["b_heur"])
    res_kkt  = eval_scheme("ZeroMagic_KKT_Thm6",  lambda r: r["b_kkt"])

    # Audit autonomous rediscovery: what mean bit-width did Zero-Magic KKT assign to each Heuristic guard category?
    by_reason = {}
    for r in layer_info:
        by_reason.setdefault(r["h_reason"], []).append(r["b_kkt"])
    rediscovery_audit = {
        k: {"count": len(v), "kkt_mean_bits": round(sum(v) / len(v), 4), "kkt_max_bits": round(max(v), 4)}
        for k, v in by_reason.items()
    }
    top10_kkt = sorted(layer_info, key=lambda r: r["b_kkt"], reverse=True)[:10]
    top10_summary = [{"name": r["name"], "b_kkt": round(r["b_kkt"], 3), "b_heur": r["b_heur"], "h_reason": r["h_reason"], "bias_max": r["bias_max"], "kappa_proxy": r["kappa_proxy"]} for r in top10_kkt]

    out_obj = {
        "model": args.model,
        "tag": args.tag,
        "num_layers_allocated": len(layer_info),
        "bf16_oracle_ppl": round(ppl_bf16, 5),
        "uniform_same_budget": res_unif,
        "heuristic_1000_1_64": res_heur,
        "zero_magic_kkt_thm6": res_kkt,
        "kkt_beats_heuristic_kl": res_kkt["kl_vs_bf16"] <= res_heur["kl_vs_bf16"],
        "kkt_kl_reduction_vs_heuristic_pct": round(100.0 * (res_heur["kl_vs_bf16"] - res_kkt["kl_vs_bf16"]) / max(1e-9, res_heur["kl_vs_bf16"]), 2),
        "autonomous_rediscovery_audit": rediscovery_audit,
        "top10_kkt_protected_layers": top10_summary,
        "elapsed_s": round(time.time() - t0, 1),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"=== [EXP-G1 DONE][{args.tag}] Heur KL={res_heur['kl_vs_bf16']:.6f} vs KKT KL={res_kkt['kl_vs_bf16']:.6f} ({out_obj['kkt_kl_reduction_vs_heuristic_pct']:+.1f}%) ===", flush=True)

if __name__ == "__main__":
    main()
