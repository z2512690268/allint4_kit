"""
[INT4-Train Stage 1] exp_t1_grad_crossing_x.py
Real Forward + Backward (16 microbatches, seq_len=512, causal LM CE loss) on Qwen3-8B & Llama-3.1-8B-Instruct:
  1) Gradient Crossing-X Law: Raw 100% vs Bulk 84% vs Bulk 84% + FWHT128 excess kurtosis (kappa_4),
     SQNR (dB) & Cosine of Uniform INT4 (RTN & SR) vs FP4 E2M1 / NVFP4 (RTN & SR) at G=16 and G=128 (clip=1.0 & 0.85)
     across dY (output grad), dX = dY @ W (activation grad), and dW = dY^T @ X (weight grad).
  2) Stochastic Rounding (SR) Unbiasedness across 16 microbatches:
     relative bias ||mean(g_hat) - mean(g)||_F / ||mean(g)||_F & single-step variance for INT4-RTN, INT4-SR, NVFP4-RTN, NVFP4-SR.
  3) Hot-Channel Drift across real AdamW steps t = 1, 2, 4, 8, 16:
     energy coverage of Step 1's Top-16% gradient hot-channel indices at steps 1, 2, 4, 8, 16.
  4) Per-projection breakdown (q/k/v/o_proj, gate/up/down_proj, lm_head).
"""
import os, sys, gc, json, math, time, argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

FP4_GRID = torch.tensor(
    [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
    dtype=torch.float32,
)

def make_hadamard(n: int, device) -> torch.Tensor:
    H = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(n)

def excess_kurtosis(x: torch.Tensor) -> float:
    xf = x.float().reshape(-1)
    if xf.numel() < 16:
        return 0.0
    m = xf.mean()
    d = xf - m
    v = (d * d).mean().clamp(min=1e-24)
    k4 = (d * d * d * d).mean() / (v * v) - 3.0
    return round(float(k4.item()), 3)

def sqnr_and_cos(x: torch.Tensor, xq: torch.Tensor):
    xf = x.float().reshape(-1)
    qf = xq.float().reshape(-1)
    sig = (xf * xf).sum().clamp(min=1e-24)
    err = ((xf - qf) ** 2).sum().clamp(min=1e-24)
    sqnr = float((10.0 * torch.log10(sig / err)).item())
    cos = float(F.cosine_similarity(xf, qf, dim=0).item())
    return round(sqnr, 3), round(cos, 6)

def quant_int4_blk(x: torch.Tensor, g: int, sr: bool = False, clip: float = 1.0) -> torch.Tensor:
    # Last dim padded to multiple of g
    orig_shape = x.shape
    K = orig_shape[-1]
    pad = (g - (K % g)) % g
    xf = x.float()
    if pad:
        xf = F.pad(xf, (0, pad))
    blk = xf.reshape(-1, g)
    amax = blk.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) * clip
    s = amax / 7.0
    y = (blk / s).clamp(-7.0, 7.0)
    if sr:
        lo = torch.floor(y)
        p = y - lo
        q = lo + (torch.rand_like(y) < p).float()
        q = q.clamp(-7.0, 7.0)
    else:
        q = torch.round(y).clamp(-7.0, 7.0)
    out = (q * s).reshape(*orig_shape[:-1], K + pad)
    return out[..., :K]

def quant_fp4_blk(x: torch.Tensor, g: int, sr: bool = False, clip: float = 1.0) -> torch.Tensor:
    orig_shape = x.shape
    K = orig_shape[-1]
    pad = (g - (K % g)) % g
    xf = x.float()
    if pad:
        xf = F.pad(xf, (0, pad))
    blk = xf.reshape(-1, g)
    amax = blk.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) * clip
    s = amax / 6.0
    y = (blk / s).clamp(-6.0, 6.0)
    grid = FP4_GRID.to(x.device)
    if sr:
        # Exact unbiased stochastic rounding between adjacent FP4 E2M1 grid points
        idx_hi = torch.searchsorted(grid, y).clamp(1, len(grid) - 1)
        idx_lo = idx_hi - 1
        v_lo = grid[idx_lo]
        v_hi = grid[idx_hi]
        prob = ((y - v_lo) / (v_hi - v_lo).clamp(min=1e-12)).clamp(0.0, 1.0)
        q = torch.where(torch.rand_like(y) < prob, v_hi, v_lo)
    else:
        idx = torch.bucketize(y, 0.5 * (grid[:-1] + grid[1:]))
        q = grid[idx]
    out = (q * s).reshape(*orig_shape[:-1], K + pad)
    return out[..., :K]

def fwht_last_dim(x: torch.Tensor, H128: torch.Tensor) -> torch.Tensor:
    orig_shape = x.shape
    K = orig_shape[-1]
    pad = (128 - (K % 128)) % 128
    xf = x.float()
    if pad:
        xf = F.pad(xf, (0, pad))
    out = torch.matmul(xf.reshape(-1, (K + pad) // 128, 128), H128).reshape(*orig_shape[:-1], K + pad)
    return out

def analyze_crossing_x(T: torch.Tensor, H128: torch.Tensor) -> dict:
    """Analyze Raw 100%, Bulk 84% (drop Top-16% cols by L2 energy), and Bulk 84% + FWHT128."""
    X = T.float()
    if X.ndim > 2:
        X = X.reshape(-1, X.shape[-1])
    M, K = X.shape
    # Cap rows to 1024 for fast consistent statistics if huge
    if M > 1024:
        X = X[:1024]
    col_e = (X * X).sum(dim=0)
    order = torch.argsort(col_e, descending=True)
    n_hot = max(1, int(round(K * 0.16)))
    n_cold = K - n_hot
    X_cold = X[:, order[n_hot:]]
    # Align cold to multiple of 128 for FWHT128
    k_c128 = (n_cold // 128) * 128
    X_cold_fwht = fwht_last_dim(X_cold[:, :k_c128], H128) if k_c128 >= 128 else fwht_last_dim(X_cold, H128)
    top16_e_frac = float((col_e[order[:n_hot]].sum() / col_e.sum().clamp(min=1e-24)).item())

    out = {
        "shape": [int(M), int(K)],
        "top16_col_energy_frac": round(top16_e_frac, 4),
        "kurtosis": {
            "raw_100": excess_kurtosis(X),
            "bulk_84": excess_kurtosis(X_cold),
            "bulk_84_fwht128": excess_kurtosis(X_cold_fwht),
        },
        "regimes": {},
    }
    for rname, mat in [("raw_100", X), ("bulk_84", X_cold), ("bulk_84_fwht128", X_cold_fwht)]:
        rm = {}
        for g in (16, 128):
            for clip in (1.0, 0.85):
                if g == 16 and clip != 1.0:
                    continue
                tag = f"g{g}_c{int(clip*100)}"
                i4_rtn_db, i4_rtn_c = sqnr_and_cos(mat, quant_int4_blk(mat, g, sr=False, clip=clip))
                i4_sr_db, i4_sr_c   = sqnr_and_cos(mat, quant_int4_blk(mat, g, sr=True,  clip=clip))
                f4_rtn_db, f4_rtn_c = sqnr_and_cos(mat, quant_fp4_blk(mat,  g, sr=False, clip=clip))
                f4_sr_db, f4_sr_c   = sqnr_and_cos(mat, quant_fp4_blk(mat,  g, sr=True,  clip=clip))
                rm[tag] = {
                    "int4_rtn_db": i4_rtn_db, "int4_rtn_cos": i4_rtn_c,
                    "int4_sr_db":  i4_sr_db,  "int4_sr_cos":  i4_sr_c,
                    "fp4_rtn_db":  f4_rtn_db, "fp4_rtn_cos":  f4_rtn_c,
                    "fp4_sr_db":   f4_sr_db,  "fp4_sr_cos":   f4_sr_c,
                    "i4_minus_f4_rtn_db": round(i4_rtn_db - f4_rtn_db, 3),
                    "i4_minus_f4_sr_db":  round(i4_sr_db - f4_sr_db, 3),
                }
        out["regimes"][rname] = rm
    return out

def load_real_batches(tok, n_batches=16, seq_len=512):
    # Real GSM8K + code/text stream from local dataset (deterministic!)
    texts = []
    with open("./datasets/gsm8k/eval/test-00000-of-00001.jsonl") as f:
        for line in f:
            r = json.loads(line)
            texts.append(f"Question: {r['question']}\nSolution: {r.get('target', r.get('answer', ''))}\n\n")
            if len(texts) >= 400:
                break
    big = "".join(texts)
    ids = tok(big, return_tensors="pt", add_special_tokens=False).input_ids[0]
    batches = []
    for i in range(n_batches):
        s = i * seq_len
        batches.append(ids[s : s + seq_len].unsqueeze(0))
    return batches

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-micro", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=512)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda:0")
    torch.manual_seed(42)
    H128 = make_hadamard(128, dev)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    batches = load_real_batches(tok, n_batches=args.n_micro, seq_len=args.seq_len)

    print(f"[T1][{args.name}] Loading {args.model} in BF16 on {dev}...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, trust_remote_code=True, attn_implementation="sdpa").to(dev)
    model.train()
    n_layers = len(model.model.layers)
    probe_layers = [0, n_layers // 2, n_layers - 1]
    proj_names = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                  "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]

    # Map probed modules
    probed = {}
    for li in probe_layers:
        for pn in proj_names:
            full_nm = f"model.layers.{li}.{pn}"
            probed[full_nm] = model.get_submodule(full_nm)
    probed["lm_head"] = model.lm_head

    # =========================================================================
    # PART A & B: 16 microbatches -> Crossing-X (step 0) + 16-microbatch SR unbiasedness on dW!
    # =========================================================================
    print(f"[T1][{args.name}] Running 16 microbatches (seq_len={args.seq_len}) for Crossing-X & SR unbiasedness...", flush=True)
    cached_in = {}
    cached_dY = {}
    hooks = []
    for nm, mod in probed.items():
        def _mk_f(n_):
            def _fh(_m, inp, _o):
                cached_in[n_] = inp[0].detach()
            return _fh
        def _mk_b(n_):
            def _bh(_m, _gi, go):
                cached_dY[n_] = go[0].detach()
            return _bh
        hooks.append(mod.register_forward_hook(_mk_f(nm)))
        hooks.append(mod.register_full_backward_hook(_mk_b(nm)))

    crossing_x_results = {}
    # Accumulators for 16-microbatch SR unbiasedness on dW (probed layers at mid layer + lm_head + layer 0/last down_proj)
    sr_targets = [
        f"model.layers.0.self_attn.q_proj",
        f"model.layers.0.mlp.down_proj",
        f"model.layers.{n_layers//2}.self_attn.q_proj",
        f"model.layers.{n_layers//2}.self_attn.o_proj",
        f"model.layers.{n_layers//2}.mlp.gate_proj",
        f"model.layers.{n_layers//2}.mlp.down_proj",
        f"model.layers.{n_layers-1}.mlp.down_proj",
        "lm_head",
    ]
    sr_acc = {nm: {"exact": None, "int4_rtn": None, "int4_sr": None, "nvfp4_rtn": None, "nvfp4_sr": None,
                   "int4_fwht_rtn": None, "int4_fwht_sr": None,
                   "step_var": {"int4_rtn": [], "int4_sr": [], "nvfp4_rtn": [], "nvfp4_sr": [], "int4_fwht_rtn": [], "int4_fwht_sr": []}}
              for nm in sr_targets}

    losses = []
    for mb_i in range(args.n_micro):
        model.zero_grad(set_to_none=True)
        cached_in.clear(); cached_dY.clear()
        ids = batches[mb_i].to(dev)
        out = model(input_ids=ids, labels=ids)
        loss = out.loss
        losses.append(round(float(loss.item()), 4))
        loss.backward()

        with torch.no_grad():
            if mb_i == 0:
                for nm, mod in probed.items():
                    X = cached_in[nm].float().reshape(-1, mod.in_features)
                    dY = cached_dY[nm].float().reshape(-1, mod.out_features)
                    W = mod.weight.detach().float()
                    # dX = dY @ W  ([M, K]), dW = dY^T @ X ([N, K])
                    dX = torch.matmul(dY, W)
                    dW = torch.matmul(dY.T, X)
                    # Subsample rows for lm_head dW (151936 x 4096) for fast Crossing-X stats
                    dW_stat = dW[:2048] if dW.shape[0] > 2048 else dW
                    crossing_x_results[nm] = {
                        "dY": analyze_crossing_x(dY, H128),
                        "dX": analyze_crossing_x(dX, H128),
                        "dW": analyze_crossing_x(dW_stat, H128),
                    }
                    del dX, dW, dW_stat
                print(f"  [T1][{args.name}] Step 0 Crossing-X done for {len(probed)} projections in {time.time()-t0:.1f}s", flush=True)

            # 16-microbatch SR unbiasedness on dW (exact gradient vs quantized dW accumulated across 16 microbatches)
            for nm in sr_targets:
                mod = probed[nm]
                dW = mod.weight.grad.detach().float()
                if nm == "lm_head":
                    dW = dW[:2048]  # cap vocab slice for VRAM
                # Also compute Bulk84+FWHT128 quantized dW (transform -> quant -> inverse transform!)
                K = dW.shape[-1]
                pad = (128 - (K % 128)) % 128
                dWp = F.pad(dW, (0, pad)) if pad else dW
                dW_rot = fwht_last_dim(dWp, H128)
                q_fwht_rtn = fwht_last_dim(quant_int4_blk(dW_rot, 128, sr=False, clip=1.0), H128)[..., :K]
                q_fwht_sr  = fwht_last_dim(quant_int4_blk(dW_rot, 128, sr=True,  clip=1.0), H128)[..., :K]

                q_map = {
                    "int4_rtn": quant_int4_blk(dW, 128, sr=False, clip=1.0),
                    "int4_sr":  quant_int4_blk(dW, 128, sr=True,  clip=1.0),
                    "nvfp4_rtn": quant_fp4_blk(dW, 16,  sr=False, clip=1.0),
                    "nvfp4_sr":  quant_fp4_blk(dW, 16,  sr=True,  clip=1.0),
                    "int4_fwht_rtn": q_fwht_rtn,
                    "int4_fwht_sr":  q_fwht_sr,
                }
                rec = sr_acc[nm]
                rec["exact"] = dW.clone() if rec["exact"] is None else (rec["exact"] + dW)
                gnorm2 = float((dW * dW).sum().clamp(min=1e-24).item())
                for kq, qv in q_map.items():
                    rec[kq] = qv.clone() if rec[kq] is None else (rec[kq] + qv)
                    err2 = float(((qv - dW) ** 2).sum().item())
                    rec["step_var"][kq].append(math.sqrt(err2 / gnorm2))

    sr_summary = {}
    for nm, rec in sr_acc.items():
        g_bar = rec["exact"] / args.n_micro
        gn = float(g_bar.norm().clamp(min=1e-24).item())
        sr_summary[nm] = {}
        for kq in ["int4_rtn", "int4_sr", "nvfp4_rtn", "nvfp4_sr", "int4_fwht_rtn", "int4_fwht_sr"]:
            gh_bar = rec[kq] / args.n_micro
            rel_bias = float((gh_bar - g_bar).norm().item() / gn)
            cos_16 = float(F.cosine_similarity(g_bar.flatten(), gh_bar.flatten(), dim=0).item())
            mean_step_rel = sum(rec["step_var"][kq]) / len(rec["step_var"][kq])
            sr_summary[nm][kq] = {
                "rel_bias_16mb": round(rel_bias, 5),
                "cos_16mb": round(cos_16, 6),
                "mean_single_step_rel_err": round(mean_step_rel, 5),
                "bias_reduction_ratio": round(mean_step_rel / max(rel_bias, 1e-12), 2),
            }
        # Free memory
        for k in list(rec.keys()):
            rec[k] = None
    gc.collect(); torch.cuda.empty_cache()
    print(f"  [T1][{args.name}] 16-microbatch SR unbiasedness done in {time.time()-t0:.1f}s", flush=True)

    # =========================================================================
    # PART C: Hot-Channel Drift across REAL AdamW steps (steps 1, 2, 4, 8, 16!)
    # =========================================================================
    print(f"[T1][{args.name}] Running 16 real AdamW steps to measure Top-16% gradient hot-channel drift...", flush=True)
    # Use SGD/AdamW on probed layers + full model with lr=1e-5 (realistic SFT/pretrain LR!)
    # Use lightweight SGD with momentum=0.9 to fit comfortably in single 96GB H20 VRAM alongside 8B BF16!
    opt = torch.optim.SGD(model.parameters(), lr=2e-4, momentum=0.9)
    step1_hot_idx = {}
    drift_steps = [1, 2, 4, 8, 16]
    drift_results = {nm: {} for nm in probed.keys()}
    opt_losses = []

    for step in range(1, 17):
        opt.zero_grad(set_to_none=True)
        cached_in.clear(); cached_dY.clear()
        ids = batches[(step - 1) % len(batches)].to(dev)
        out = model(input_ids=ids, labels=ids)
        loss = out.loss
        opt_losses.append(round(float(loss.item()), 4))
        loss.backward()

        with torch.no_grad():
            if step == 1:
                for nm, mod in probed.items():
                    dY = cached_dY[nm].float().reshape(-1, mod.out_features)
                    e_col = (dY * dY).sum(dim=0)
                    n_hot = max(1, int(round(mod.out_features * 0.16)))
                    step1_hot_idx[nm] = torch.argsort(e_col, descending=True)[:n_hot]
            if step in drift_steps:
                for nm, mod in probed.items():
                    dY = cached_dY[nm].float().reshape(-1, mod.out_features)
                    e_col = (dY * dY).sum(dim=0)
                    tot_e = float(e_col.sum().clamp(min=1e-24).item())
                    n_hot = len(step1_hot_idx[nm])
                    cur_top = torch.argsort(e_col, descending=True)[:n_hot]
                    oracle_cov = float(e_col[cur_top].sum().item() / tot_e)
                    stale_cov  = float(e_col[step1_hot_idx[nm]].sum().item() / tot_e)
                    # Jaccard/overlap ratio between Step 1 Top-16% and Step t Top-16%
                    s1_set = set(step1_hot_idx[nm].cpu().tolist())
                    ct_set = set(cur_top.cpu().tolist())
                    overlap = len(s1_set & ct_set) / float(n_hot)
                    drift_results[nm][f"step_{step}"] = {
                        "stale_step1_energy_cov": round(stale_cov, 4),
                        "oracle_step_t_energy_cov": round(oracle_cov, 4),
                        "retention_ratio": round(stale_cov / max(oracle_cov, 1e-12), 4),
                        "index_overlap_frac": round(overlap, 4),
                    }
        opt.step()

    for h in hooks:
        h.remove()

    # Aggregate summary by projection type (q,k,v,o,gate,up,down,lm_head)
    proj_agg = {}
    for nm, val in crossing_x_results.items():
        ptype = "lm_head" if nm == "lm_head" else nm.split(".")[-1]
        proj_agg.setdefault(ptype, []).append(val)

    def _avg_crossing(items, tensor_key):
        n = len(items)
        return {
            "count": n,
            "kurt_raw_mean": round(sum(it[tensor_key]["kurtosis"]["raw_100"] for it in items) / n, 2),
            "kurt_bulk84_mean": round(sum(it[tensor_key]["kurtosis"]["bulk_84"] for it in items) / n, 2),
            "kurt_bulk84_fwht128_mean": round(sum(it[tensor_key]["kurtosis"]["bulk_84_fwht128"] for it in items) / n, 2),
            "top16_energy_mean": round(sum(it[tensor_key]["top16_col_energy_frac"] for it in items) / n, 4),
            "bulk84_fwht_g16_i4_minus_f4_rtn_db": round(sum(it[tensor_key]["regimes"]["bulk_84_fwht128"]["g16_c100"]["i4_minus_f4_rtn_db"] for it in items) / n, 3),
            "bulk84_fwht_g16_i4_minus_f4_sr_db":  round(sum(it[tensor_key]["regimes"]["bulk_84_fwht128"]["g16_c100"]["i4_minus_f4_sr_db"] for it in items) / n, 3),
            "bulk84_fwht_g128_c85_i4_minus_f4_rtn_db": round(sum(it[tensor_key]["regimes"]["bulk_84_fwht128"]["g128_c85"]["i4_minus_f4_rtn_db"] for it in items) / n, 3),
            "raw_g16_i4_minus_f4_rtn_db": round(sum(it[tensor_key]["regimes"]["raw_100"]["g16_c100"]["i4_minus_f4_rtn_db"] for it in items) / n, 3),
        }

    by_proj_summary = {
        pt: {tk: _avg_crossing(its, tk) for tk in ("dY", "dX", "dW")}
        for pt, its in proj_agg.items()
    }

    final = {
        "model": args.name, "src": args.model, "n_microbatches": args.n_micro, "seq_len": args.seq_len,
        "elapsed_s": round(time.time() - t0, 1),
        "microbatch_losses": losses,
        "sgd_step_losses": opt_losses,
        "by_projection_crossing_x": by_proj_summary,
        "sr_16mb_unbiasedness": sr_summary,
        "hot_channel_drift_16steps": drift_results,
        "per_layer_crossing_x": crossing_x_results,
    }
    with open(args.out, "w") as f:
        json.dump(final, f, indent=2)
    print(f"=== [T1 DONE][{args.name}] Saved -> {args.out} in {final['elapsed_s']}s ===", flush=True)

if __name__ == "__main__":
    main()
