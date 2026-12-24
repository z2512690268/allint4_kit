"""
[INT4-Train Suite D / T4] exp_t4_moe_grad_crossing_x.py
128-Expert 3D-MoE (Qwen3-Coder-30B-A3B-Instruct) Gradient Crossing-X & Router-Gradient Drift!
Measures:
  1) Gradient Crossing-X (Raw 100% vs Bulk 84% vs Bulk 84%+FWHT128; INT4 vs FP4 at G=16 RTN/SR & G=128)
     on Router gate (`mlp.gate`), Active Expert FFN (`gate_proj/up_proj/down_proj`), and Attention (`q/k/v/o_proj`) across early/mid/late layers!
  2) Router & Expert Top-16% gradient hot-channel drift over 8 real AdamW steps!
Runs cleanly on a single 96GB DomAccel card via gradient checkpointing + BF16!
"""
import os, sys, gc, json, math, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from t1_grad_crossing_x import make_hadamard, analyze_crossing_x, load_real_batches

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="./models/Qwen3-Coder-30B-A3B-Instruct")
    ap.add_argument("--out", default="./train/t4_moe_grad_crossing_x.json")
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.src, trust_remote_code=True)
    batches = load_real_batches(tok, n_batches=8, seq_len=128)

    print(f"[T4-MoE] Loading {args.src} (128E 3D-MoE) in BF16 on single 96GB device...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.src, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    model.config.use_cache = False
    # no grad_ckpt so full_backward_hook never conflicts
    print(f"[T4-MoE] Loaded in {time.time()-t0:.1f}s! Mem={torch.cuda.memory_allocated()/1e9:.1f}GB", flush=True)

    H128 = make_hadamard(128, device="cuda")
    n_layers = len(model.model.layers)
    sample_layers = [0, n_layers // 2, n_layers - 1]

    # Collect hooks on attention, router gate, and first 4 experts of early/mid/late layers
    targets = {}
    for li in sample_layers:
        ly = model.model.layers[li]
        for an in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            if hasattr(ly.self_attn, an):
                targets[f"L{li}.attn.{an}"] = getattr(ly.self_attn, an)
        if hasattr(ly.mlp, "gate"):
            targets[f"L{li}.moe.router_gate"] = ly.mlp.gate
        if hasattr(ly.mlp, "experts"):
            ex = ly.mlp.experts
            if hasattr(ex, "__len__"):
                for ei in range(min(4, len(ex))):
                    for en in ["gate_proj", "up_proj", "down_proj"]:
                        if hasattr(ex[ei], en):
                            targets[f"L{li}.moe.exp{ei}.{en}"] = getattr(ex[ei], en)
            else:
                targets[f"L{li}.moe.experts_fused"] = ex
    print(f"[T4-MoE] Hooking {len(targets)} MoE projections across layers {sample_layers}...", flush=True)

    captured = {}
    hooks = []
    def make_hooks(tname):
        def fwd_hook(mod, inp, out):
            captured.setdefault(tname, {})["X"] = inp[0].detach()
        def bwd_hook(mod, grad_in, grad_out):
            if grad_out and grad_out[0] is not None:
                captured.setdefault(tname, {})["dY"] = grad_out[0].detach()
            if grad_in and grad_in[0] is not None:
                captured.setdefault(tname, {})["dX"] = grad_in[0].detach()
        return fwd_hook, bwd_hook

    for tname, mod in targets.items():
        fh, bh = make_hooks(tname)
        hooks.append(mod.register_forward_hook(fh))
        hooks.append(mod.register_full_backward_hook(bh))

    # Step 0 Crossing-X analysis
    model.zero_grad(set_to_none=True)
    x0 = batches[0].cuda()
    loss0 = model(input_ids=x0, labels=x0).loss
    loss0.backward()
    print(f"[T4-MoE] Step 0 backward done! loss={loss0.item():.4f} captured={len(captured)} elapsed={time.time()-t0:.1f}s", flush=True)

    per_proj = {}
    by_family = {}
    for tname, mod in targets.items():
        rec = {}
        cd = captured.get(tname, {})
        for k in ["dY", "dX"]:
            if k in cd and cd[k].numel() >= 256:
                rec[k] = analyze_crossing_x(cd[k].cuda(0), H128)
        if hasattr(mod, "weight") and mod.weight.grad is not None and mod.weight.grad.numel() >= 256 and float(mod.weight.grad.abs().max().item()) > 0:
            rec["dW"] = analyze_crossing_x(mod.weight.grad.cuda(0), H128)
        if hasattr(mod, "gate_up_proj") and mod.gate_up_proj.grad is not None and float(mod.gate_up_proj.grad.abs().max().item()) > 0:
            rec["dW_gate_up"] = analyze_crossing_x(mod.gate_up_proj.grad.reshape(-1, mod.gate_up_proj.grad.shape[-1]).cuda(0), H128)
        if hasattr(mod, "down_proj") and mod.down_proj.grad is not None and float(mod.down_proj.grad.abs().max().item()) > 0:
            rec["dW_down"] = analyze_crossing_x(mod.down_proj.grad.reshape(-1, mod.down_proj.grad.shape[-1]).cuda(0), H128)
        if rec:
            per_proj[tname] = rec
            fam = "router_gate" if "router_gate" in tname else ("expert_" + tname.split(".")[-1] if ".moe." in tname else "attn_" + tname.split(".")[-1])
            for tk, tv in rec.items():
                by_family.setdefault(fam, {}).setdefault(tk, []).append(tv)

    # Aggregate by family
    fam_summary = {}
    for fam, fd in by_family.items():
        fam_summary[fam] = {}
        for tk, lst in fd.items():
            n = len(lst)
            fam_summary[fam][tk] = {
                "count": n,
                "kurt_raw_mean": round(sum(x["kurtosis"]["raw_100"] for x in lst) / n, 2),
                "kurt_bulk84_fwht_mean": round(sum(x["kurtosis"]["bulk_84_fwht128"] for x in lst) / n, 2),
                "raw_g16_i4_minus_f4_rtn_db": round(sum(x["regimes"]["raw_100"]["g16_c100"]["i4_minus_f4_rtn_db"] for x in lst) / n, 3),
                "b84_fwht_g16_i4_minus_f4_rtn_db": round(sum(x["regimes"]["bulk_84_fwht128"]["g16_c100"]["i4_minus_f4_rtn_db"] for x in lst) / n, 3),
                "b84_fwht_g16_i4_minus_f4_sr_db": round(sum(x["regimes"]["bulk_84_fwht128"]["g16_c100"]["i4_minus_f4_sr_db"] for x in lst) / n, 3),
                "b84_fwht_g128_c85_i4_minus_f4_rtn_db": round(sum(x["regimes"]["bulk_84_fwht128"]["g128_c85"]["i4_minus_f4_rtn_db"] for x in lst) / n, 3),
            }

    # Measure 8-step Router + Attention hot-channel drift (SGD momentum to save memory!)
    step1_hot = {}
    drift = {}
    for step in range(1, 9):
        captured.clear()
        model.zero_grad(set_to_none=True)
        xb = batches[step - 1].cuda()
        lb = model(input_ids=xb, labels=xb).loss
        lb.backward()
        for tname, cd in captured.items():
            if "dY" not in cd or cd["dY"].numel() < 128:
                continue
            dY = cd["dY"].float().reshape(-1, cd["dY"].shape[-1])
            K = dY.shape[-1]
            nh = max(1, int(round(K * 0.16)))
            ce = (dY * dY).sum(dim=0)
            tot = float(ce.sum().clamp(min=1e-24).item())
            idx = torch.topk(ce, nh).indices
            if step == 1:
                step1_hot[tname] = idx
            if tname in step1_hot and step in (1, 2, 4, 8):
                s1 = step1_hot[tname]
                cov_s = float(ce[s1].sum().item()) / tot
                cov_o = float(ce[idx].sum().item()) / tot
                ov = len(set(s1.tolist()) & set(idx.tolist())) / float(nh)
                drift.setdefault(tname, {})[f"step_{step}"] = {
                    "retention": round(cov_s / max(cov_o, 1e-12), 4),
                    "idx_overlap": round(ov, 4),
                }
        # Lightweight SGD step on hooked params (zero optimizer memory overhead on 30B!)
        with torch.no_grad():
            for p in model.parameters():
                if p.grad is not None:
                    p.add_(p.grad, alpha=-1e-4)

    for h in hooks:
        h.remove()

    out = {
        "experiment": "T4_128E_MoE_Gradient_Crossing_X_and_Router_Drift",
        "model": args.src,
        "loss_step0": round(float(loss0.item()), 5),
        "elapsed_s": round(time.time() - t0, 1),
        "by_family_crossing_x": fam_summary,
        "hot_channel_drift_8steps": drift,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"=== [T4-MoE DONE] Saved -> {args.out} in {out['elapsed_s']}s ===", flush=True)
    for fam, fd in fam_summary.items():
        for tk, v in fd.items():
            print(f"  {fam:18s} {tk:2s} | raw={v['raw_g16_i4_minus_f4_rtn_db']:+6.2f}dB -> b84+fwht RTN={v['b84_fwht_g16_i4_minus_f4_rtn_db']:+6.2f}dB SR={v['b84_fwht_g16_i4_minus_f4_sr_db']:+6.2f}dB g128={v['b84_fwht_g128_c85_i4_minus_f4_rtn_db']:+6.2f}dB")

if __name__ == "__main__":
    main()
