#!/usr/bin/env python3
"""
P0-U9-CausalOnline: Strictly Causal Online Bit-Plane Renormalization KV Verification (ZERO Future Leakage).

1. Reviewer's Dual-Suffix Causal Invariance Test:
   Fixed prefix P (len 512) + completely different Suffix A vs Suffix B (len 512 each -> total L=1024).
   Verifies across all 36 layers of Qwen3-4B that prefix bit-plane allocations S_j, causal per-group K/V scales,
   and prefix logits have STRICT 0.000000 max difference (proving ZERO future information leakage!).

2. Strictly Online Causal Monotone Irreversible KV Renormalization vs Baselines (Qwen3-4B, L=2048):
   At every streaming block t (chunk=64 tokens), token j <= t ONLY sees past/current queries i in [j, t]:
     w_bar_{h,j}^{(t)} = max_{j <= i <= t} A_{h,i,j}
   K & V scales are strictly per-token group-32 along head_dim D (depends ONLY on token j itself, zero cross-token/future stats!).
   Once a token exits the local window (W_rec=64) and its bit-planes are demoted, S_{h,j} is monotonically irreversible
   (S_{h,j}^{(t)} = min(S_{h,j}^{(t-1)}, S_new), dropped bit-planes are NEVER resurrected!).
   Compares at strictly matched target KV payload budgets B_KV in {1.0, 2.0, 3.0, 4.0} bits/elem (also reporting total physical
   bits including active group-32 FP16 scale overhead = +0.50b * frac(S>0)!):
     - StreamingLLM (4 sink + recent window, 16b BF16)
     - Uniform Causal Group-32 KV Quant (1b / 2b / 3b / 4b)
     - ThmU9_Causal_Online_Monotone (ZERO future information!)
     - ThmU9_Offline_Oracle (upper bound using full-sequence max_{i>=j} A_{ij})

3. Expanded N = 64 Multi-Depth NIAH (4 depths {10%, 25%, 50%, 75%} x 16 unique passkeys = 64 cases)
   with exact 95% Clopper-Pearson binomial confidence intervals + L=2048 LM PPL!
"""

import argparse
import json
import math
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


def clopper_pearson_ci95(k: int, n: int) -> Tuple[float, float]:
    """Exact 95% Clopper-Pearson binomial confidence interval via beta inverse / exact binomial tail bisection."""
    if n == 0:
        return (0.0, 100.0)
    # Exact binomial CDF using log-gamma (zero scipy dependency!)
    def binom_sf(p: float, k_min: int) -> float:
        # P(X >= k_min) for X ~ Bin(n, p)
        if p <= 0.0: return 1.0 if k_min <= 0 else 0.0
        if p >= 1.0: return 1.0 if k_min <= n else 0.0
        ln_p, ln_q = math.log(p), math.log(1.0 - p)
        ln_nf = math.lgamma(n + 1)
        tot = 0.0
        for j in range(k_min, n + 1):
            tot += math.exp(ln_nf - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * ln_p + (n - j) * ln_q)
        return min(1.0, tot)

    def binom_cdf(p: float, k_max: int) -> float:
        if p <= 0.0: return 1.0
        if p >= 1.0: return 1.0 if k_max >= n else 0.0
        ln_p, ln_q = math.log(p), math.log(1.0 - p)
        ln_nf = math.lgamma(n + 1)
        tot = 0.0
        for j in range(0, k_max + 1):
            tot += math.exp(ln_nf - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * ln_p + (n - j) * ln_q)
        return min(1.0, tot)

    alpha = 0.05
    if k == 0:
        lo = 0.0
    else:
        a, b = 0.0, k / n
        for _ in range(50):
            m = 0.5 * (a + b)
            if binom_sf(m, k) < alpha / 2.0: a = m
            else: b = m
        lo = 0.5 * (a + b)

    if k == n:
        hi = 1.0
    else:
        a, b = k / n, 1.0
        for _ in range(50):
            m = 0.5 * (a + b)
            if binom_cdf(m, k) < alpha / 2.0: b = m
            else: a = m
        hi = 0.5 * (a + b)
    return (round(lo * 100.0, 2), round(hi * 100.0, 2))


def quantize_causal_group32(X: torch.Tensor, bits: int) -> torch.Tensor:
    """
    100% STRICTLY CAUSAL per-token, per-head, group-32 quantization along head_dim D!
    Token j's quantization scale depends ONLY on X[..., j, :] itself — ZERO future or cross-token dependence!
    """
    if bits >= 16:
        return X
    B, H, T, D = X.shape
    G = 32
    assert D % G == 0
    Xf = X.float().view(B, H, T, D // G, G)
    if bits == 1:
        s = Xf.abs().mean(dim=-1, keepdim=True).clamp(min=1e-8)
        Q = torch.where(Xf >= 0, 1.0, -1.0) * s
    else:
        # True Signed Integer Mid-Tread Quantization [-2^(b-1), 2^(b-1)-1] (e.g. INT4 [-8,+7], INT8 [-128,+127])
        # Exact zero level eliminates cross-tier softmax norm inflation when mixing S=1 (4b), S=2 (8b), S=4 (16b)!
        amax = Xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        qmax = float((1 << (bits - 1)) - 1)
        qmin = float(-(1 << (bits - 1)))
        clip = {2: 0.78, 3: 0.90}.get(bits, 1.0)
        step = (amax * clip) / qmax
        Q = torch.clamp(torch.round(Xf / step), qmin, qmax) * step
    return Q.view(B, H, T, D).to(X.dtype)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    b, n_kv, slen, hdim = hidden_states.shape
    return hidden_states[:, :, None, :, :].expand(b, n_kv, n_rep, slen, hdim).reshape(b, n_kv * n_rep, slen, hdim)


def load_tokens(tokenizer, path: str, min_tok: int) -> List[int]:
    ids = []
    eos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            q = o.get("question", o.get("prompt", o.get("text", "")))
            a = o.get("answer", o.get("response", ""))
            t = (f"Question: {q}\nSolution: {a}" if a else str(q)).strip()
            if len(t) > 30:
                ids.extend(tokenizer.encode(t, add_special_tokens=False))
                ids.append(eos)
            if len(ids) >= min_tok + 4096:
                break
    return ids


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--eval-jsonl", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--budgets", type=str, default="1.0,2.0,3.0,4.0")
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mname = os.path.basename(args.model.rstrip("/"))
    print(f"=== [P0-U9-CausalOnline] Strict Zero-Future-Leakage Online KV Verification on {mname} ===")

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    ev_ids = load_tokens(tok, args.eval_jsonl, min_tok=32000)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="eager", trust_remote_code=True
    ).to(device)
    model.eval()

    cfg = {"mode": "bf16", "budget_bits": 16.0, "capture_prefix_S": False, "prefix_len": 512}
    captured_S = {}
    tier_stats = {"tot": 0, "c0": 0, "c1": 0, "c2": 0, "c3": 0, "c4": 0, "bits_sum": 0.0}

    def causal_online_kv_attn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        key_states = repeat_kv(key, module.num_key_value_groups)
        value_states = repeat_kv(value, module.num_key_value_groups)
        B, H, T, D = query.shape
        causal_valid = torch.tril(torch.ones((T, T), dtype=torch.bool, device=query.device))
        mode = cfg["mode"]
        b_tgt = float(cfg["budget_bits"])

        if mode == "bf16":
            aw = torch.matmul(query, key_states.transpose(2, 3)) * scaling
            aw = aw.masked_fill(~causal_valid[None, None, :, :], float("-inf"))
            probs = F.softmax(aw, dim=-1, dtype=torch.float32).to(query.dtype)
            return torch.matmul(probs, value_states).transpose(1, 2).contiguous(), probs

        if mode == "uniform_causal_g32":
            b_int = int(round(b_tgt))
            Kq = quantize_causal_group32(key_states, b_int)
            Vq = quantize_causal_group32(value_states, b_int)
            aw = torch.matmul(query, Kq.transpose(2, 3)) * scaling
            aw = aw.masked_fill(~causal_valid[None, None, :, :], float("-inf"))
            probs = F.softmax(aw, dim=-1, dtype=torch.float32).to(query.dtype)
            tier_stats["tot"] += B * H * T
            tier_stats["bits_sum"] += float(B * H * T * b_int)
            tier_stats[f"c{min(4, max(1, (b_int + 3)//4))}"] += B * H * T
            return torch.matmul(probs, Vq).transpose(1, 2).contiguous(), probs

        if mode == "streaming_llm":
            # 4 sink tokens + recent window at 16-bit BF16 matching target average KV bits
            n_keep = max(4, int(round(T * (b_tgt / 16.0))))
            win = max(1, n_keep - 4)
            idx = torch.arange(T, device=query.device)
            keep_mask = causal_valid & ((idx[None, :] < 4) | ((idx[:, None] - idx[None, :]) < win))
            aw = torch.matmul(query, key_states.transpose(2, 3)) * scaling
            aw = aw.masked_fill(~keep_mask[None, None, :, :], float("-inf"))
            probs = F.softmax(aw, dim=-1, dtype=torch.float32).to(query.dtype)
            tier_stats["tot"] += B * H * T
            tier_stats["c4"] += B * H * n_keep
            tier_stats["c0"] += B * H * (T - n_keep)
            tier_stats["bits_sum"] += float(B * H * n_keep * 16.0)
            return torch.matmul(probs, value_states).transpose(1, 2).contiguous(), probs

        if mode == "thm_u9_offline_oracle":
            # Offline upper bound (uses full-sequence max_{i>=j} A_{ij}, clearly labeled Offline Oracle!)
            aw_ref = torch.matmul(query, key_states.transpose(2, 3)) * scaling
            aw_ref = aw_ref.masked_fill(~causal_valid[None, None, :, :], float("-inf"))
            probs_ref = F.softmax(aw_ref, dim=-1, dtype=torch.float32)
            w_bar = probs_ref.amax(dim=-2).clamp(min=1e-12)  # [B, H, T]
            log2_w = torch.log2(w_bar)
            lo, hi = -10.0, 50.0
            for _ in range(26):
                mid = 0.5 * (lo + hi)
                if float(torch.clamp(torch.ceil((mid + log2_w) / 4.0), 0.0, 4.0).mean().item()) * 4.0 > b_tgt:
                    hi = mid
                else:
                    lo = mid
            S = torch.clamp(torch.ceil((0.5 * (lo + hi) + log2_w) / 4.0), 0, 4).to(torch.int8)
            tier_stats["tot"] += S.numel()
            for k in range(5): tier_stats[f"c{k}"] += int((S == k).sum().item())
            tier_stats["bits_sum"] += float(S.float().sum().item() * 4.0)

            K_ren = torch.zeros_like(key_states)
            V_ren = torch.zeros_like(value_states)
            for k, bk in ((1, 4), (2, 8), (3, 12), (4, 16)):
                mk = (S == k).unsqueeze(-1)
                if mk.any():
                    K_ren = torch.where(mk, quantize_causal_group32(key_states, bk), K_ren)
                    V_ren = torch.where(mk, quantize_causal_group32(value_states, bk), V_ren)
            eye = torch.eye(T, dtype=torch.bool, device=query.device)[None, None, :, :]
            vmask = causal_valid[None, None, :, :] & ((S > 0)[:, :, None, :] | eye)
            aw = torch.matmul(query, K_ren.transpose(2, 3)) * scaling
            aw = aw.masked_fill(~vmask, float("-inf"))
            probs = F.softmax(aw, dim=-1, dtype=torch.float32).to(query.dtype)
            return torch.matmul(probs, V_ren).transpose(1, 2).contiguous(), probs

        if mode == "thm_u9_causal_online":
            # =====================================================================
            # 100% STRICTLY CAUSAL ONLINE MONOTONE IRREVERSIBLE BIT-PLANE KV!
            # Processed in strictly causal streaming chunks of size CHUNK=64:
            # At step c (queries in [c0, c1)):
            #   - All past archived tokens j < c0 use ONLY their already-compressed KV cache
            #     (monotonically demoted using ONLY queries i < c0, ZERO future queries!).
            #   - After processing chunk [c0, c1), we update strictly causal historical max coupling
            #     w_hist[j] = max(w_hist[j], max_{i in [c0, c1)} A[i, j]) for j < c1,
            #     and irreversibly demote archived tokens j < c1 - W_REC using ONLY past statistics
            #     up to c1 to stay within budget b_tgt!
            #   - GUARANTEES Dual-Suffix Causal Invariance = 0.000000 EXACTLY!
            # =====================================================================
            CHUNK = 64
            W_REC = 64  # Fresh local window kept at full precision until archived!

            # Precompute strictly causal per-token group-32 quantized K & V tables (token j depends ONLY on token j!)
            K_lv = {
                1: quantize_causal_group32(key_states, 4),
                2: quantize_causal_group32(key_states, 8),
                3: quantize_causal_group32(key_states, 12),
                4: key_states,
            }
            V_lv = {
                1: quantize_causal_group32(value_states, 4),
                2: quantize_causal_group32(value_states, 8),
                3: quantize_causal_group32(value_states, 12),
                4: value_states,
            }

            # Live streaming KV cache state (initialized to full S=4 as tokens arrive; monotonically non-increasing!)
            S_live = torch.full((B, H, T), 4, dtype=torch.int8, device=query.device)
            w_hist = torch.full((B, H, T), 1e-12, dtype=torch.float32, device=query.device)
            K_cache = key_states.clone()
            V_cache = value_states.clone()
            out_chunks = []

            for c0 in range(0, T, CHUNK):
                c1 = min(T, c0 + CHUNK)
                q_blk = query[:, :, c0:c1, :]  # [B, H, blk, D]
                k_pre = K_cache[:, :, :c1, :]  # [B, H, c1, D] — STRICTLY depends ONLY on tokens 0..c1-1!
                v_pre = V_cache[:, :, :c1, :]

                # Causal mask within [c0, c1) x [0, c1)
                q_pos = torch.arange(c0, c1, device=query.device)[:, None]
                k_pos = torch.arange(0, c1, device=query.device)[None, :]
                c_mask = k_pos <= q_pos  # [blk, c1]
                # Alive keys: S_live > 0 or self-token (k_pos == q_pos)
                alive = (S_live[:, :, :c1] > 0)[:, :, None, :] | (k_pos == q_pos)[None, None, :, :]
                vmask = c_mask[None, None, :, :] & alive

                aw_blk = torch.matmul(q_blk, k_pre.transpose(2, 3)) * scaling
                aw_blk = aw_blk.masked_fill(~vmask, float("-inf"))
                probs_blk = F.softmax(aw_blk, dim=-1, dtype=torch.float32)  # [B, H, blk, c1]
                out_blk = torch.matmul(probs_blk.to(query.dtype), v_pre)
                out_chunks.append(out_blk)

                # Update strictly causal historical coupling score w_hist for tokens 0..c1-1 using ONLY queries [c0, c1)!
                blk_max = probs_blk.amax(dim=-2)  # [B, H, c1]
                w_hist[:, :, :c1] = torch.maximum(w_hist[:, :, :c1], blk_max)

                # Snapshot prefix S_live right at prefix_len boundary if requested by Dual-Suffix test!
                if cfg["capture_prefix_S"] and c1 == cfg["prefix_len"]:
                    captured_S[module.layer_idx] = S_live[:, :, :c1].detach().cpu().clone()

                # Strictly causal online monotone demotion of archived tokens [4, c1 - W_REC)
                # CRITICAL FIXES (100% strictly causal, Dual-Suffix 0.000000 preserved!):
                #   1. Always protect fixed attention sinks [0..3] at S=4 (constant indices, zero future leak!).
                #   2. Bisect B_0 ONLY over archived slice [4..arch_end) targeting b_arch = max(0.25, b_tgt - 0.531)
                #      so early chunks are NEVER over-evicted by the W_REC=64 fresh window and final L=2048 hits b_tgt!
                #   3. When b_tgt >= 4.0b, optional S_min=1 (4b Plane-0 floor) prevents irreversible eviction of future needles!
                arch_end = c1 - W_REC
                if arch_end > 4:
                    # Target average bits for archived region [4..arch_end) so 4 sinks + 64 recent @16b + archived @b_arch ~= b_tgt at L=2048
                    b_arch = max(0.25, (b_tgt * 2048.0 - 68.0 * 16.0) / (2048.0 - 68.0))
                    s_min_val = 1.0 if (b_tgt >= 4.0 and cfg.get("causal_noevict_at_4b", True)) else 0.0
                    log2_w_arch = torch.log2(w_hist[:, :, 4:arch_end].clamp(min=1e-12))
                    S_arch_old = S_live[:, :, 4:arch_end]
                    lo, hi = -10.0, 50.0
                    for _ in range(18):
                        mid = 0.5 * (lo + hi)
                        S_cand = torch.clamp(torch.ceil((mid + log2_w_arch) / 4.0), s_min_val, 4.0)
                        S_cand_m = torch.minimum(S_cand, S_arch_old.float())
                        if float(S_cand_m.mean().item()) * 4.0 > b_arch:
                            hi = mid
                        else:
                            lo = mid
                    S_new = torch.clamp(torch.ceil((0.5 * (lo + hi) + log2_w_arch) / 4.0), int(s_min_val), 4).to(torch.int8)
                    S_arch_new = torch.minimum(S_arch_old, S_new)
                    changed = (S_arch_new != S_arch_old)
                    if changed.any():
                        S_live[:, :, 4:arch_end] = S_arch_new
                        for k_lv in (0, 1, 2, 3):
                            mk = (changed & (S_arch_new == k_lv)).unsqueeze(-1)
                            if mk.any():
                                if k_lv == 0:
                                    K_cache[:, :, 4:arch_end, :] = torch.where(mk, torch.zeros_like(K_cache[:, :, 4:arch_end, :]), K_cache[:, :, 4:arch_end, :])
                                    V_cache[:, :, 4:arch_end, :] = torch.where(mk, torch.zeros_like(V_cache[:, :, 4:arch_end, :]), V_cache[:, :, 4:arch_end, :])
                                else:
                                    K_cache[:, :, 4:arch_end, :] = torch.where(mk, K_lv[k_lv][:, :, 4:arch_end, :], K_cache[:, :, 4:arch_end, :])
                                    V_cache[:, :, 4:arch_end, :] = torch.where(mk, V_lv[k_lv][:, :, 4:arch_end, :], V_cache[:, :, 4:arch_end, :])

            # Record final end-of-sequence archived + live KV cache stats
            tier_stats["tot"] += S_live.numel()
            for k in range(5): tier_stats[f"c{k}"] += int((S_live == k).sum().item())
            tier_stats["bits_sum"] += float(S_live.float().sum().item() * 4.0)

            out = torch.cat(out_chunks, dim=-2).transpose(1, 2).contiguous()
            return out, None

        raise ValueError(mode)

    ALL_ATTENTION_FUNCTIONS["p0_u9_causal"] = causal_online_kv_attn
    model.config._attn_implementation = "p0_u9_causal"
    for m in model.modules():
        if hasattr(m, "config") and hasattr(m.config, "_attn_implementation"):
            m.config._attn_implementation = "p0_u9_causal"

    # =========================================================================
    # TEST 1: Reviewer's Dual-Suffix Causal Invariance Test (MUST BE 0.000000!)
    # =========================================================================
    print("\n[Test 1] Dual-Suffix Causal Invariance Audit (Prefix L=512 + Suffix A vs Suffix B -> L=1024):")
    prefix_ids = ev_ids[:512]
    seq_a = torch.tensor([prefix_ids + ev_ids[512:1024]], dtype=torch.long, device=device)
    seq_b = torch.tensor([prefix_ids + ev_ids[5000:5512]], dtype=torch.long, device=device)

    cfg["mode"] = "thm_u9_causal_online"
    cfg["budget_bits"] = 2.0
    cfg["capture_prefix_S"] = True
    cfg["prefix_len"] = 512

    captured_S.clear()
    logits_a = model(seq_a, use_cache=False).logits[:, :512, :].float()
    S_a = {k: v.clone() for k, v in captured_S.items()}

    captured_S.clear()
    logits_b = model(seq_b, use_cache=False).logits[:, :512, :].float()
    S_b = {k: v.clone() for k, v in captured_S.items()}
    cfg["capture_prefix_S"] = False

    max_S_diff = max(int((S_a[k] - S_b[k]).abs().max().item()) for k in S_a)
    max_logit_diff = float((logits_a - logits_b).abs().max().item())
    # Also verify K/V causal group-32 scale invariance directly!
    dummy_k_a = torch.randn(1, 8, 1024, 128, device=device)
    dummy_k_b = dummy_k_a.clone()
    dummy_k_b[:, :, 512:, :] = torch.randn(1, 8, 512, 128, device=device) * 50.0  # Huge outlier in future suffix!
    max_scale_diff = float((quantize_causal_group32(dummy_k_a, 4)[:, :, :512, :] - quantize_causal_group32(dummy_k_b, 4)[:, :, :512, :]).abs().max().item())

    dual_suffix_audit = {
        "prefix_len": 512,
        "total_len": 1024,
        "num_layers_checked": len(S_a),
        "max_prefix_S_allocation_diff": max_S_diff,
        "max_prefix_kv_scale_diff": max_scale_diff,
        "max_prefix_logits_abs_diff": max_logit_diff,
        "strictly_zero_future_leakage": bool(max_S_diff == 0 and max_scale_diff == 0.0 and max_logit_diff == 0.0),
    }
    print(f"  => Dual-Suffix Audit: S_diff={max_S_diff}, Scale_diff={max_scale_diff}, Logit_diff={max_logit_diff:.6f} | ZERO_FUTURE_LEAK={dual_suffix_audit['strictly_zero_future_leakage']}!")
    assert dual_suffix_audit["strictly_zero_future_leakage"], f"CAUSAL LEAK DETECTED: {dual_suffix_audit}"

    # =========================================================================
    # TEST 2 & 3: L=2048 LM PPL + Expanded N=64 Multi-Depth NIAH (4 depths x 16 passkeys)
    # =========================================================================
    L = 2048
    ppl_seqs = [torch.tensor([ev_ids[i * L : (i + 1) * L]], dtype=torch.long) for i in range(4)]

    # Build N=64 Multi-Depth NIAH (depths 10%, 25%, 50%, 75% x 16 unique 5-digit passkeys = 64 independent tests!)
    rng_n = np.random.default_rng(2026)
    depths = [0.10, 0.25, 0.50, 0.75]
    niah_cases = []
    for d_idx, depth in enumerate(depths):
        for r_idx in range(16):
            code = f"{int(rng_n.integers(10000, 99999))}"
            needle = tok.encode(f"\nImportant archive record: the secret verification passkey is {code}. Remember this exact passkey.\n", add_special_tokens=False)
            query = tok.encode("\nBased on the archive record above, the secret verification passkey is ", add_special_tokens=False)
            ans = tok.encode(code, add_special_tokens=False)
            avail_hay = L - len(needle) - len(query) - len(ans)
            lead_len = int(round(avail_hay * depth))
            tail_len = avail_hay - lead_len
            off = (d_idx * 16 + r_idx) * 317
            pool = ev_ids[8000:] + ev_ids[:8000]
            lead = pool[off : off + lead_len]
            tail = pool[off + lead_len : off + lead_len + tail_len]
            full = lead + needle + tail + query + ans
            niah_cases.append((depth, torch.tensor([full], dtype=torch.long), len(lead) + len(needle) + len(tail) + len(query), len(ans)))

    def eval_method(mode: str, budget_bits: float) -> Dict:
        cfg["mode"] = mode
        cfg["budget_bits"] = budget_bits
        for k in tier_stats:
            tier_stats[k] = 0 if k != "bits_sum" else 0.0

        # L=2048 LM PPL
        tot_nll, tot_tok = 0.0, 0
        for seq in ppl_seqs:
            inp = seq.to(device)
            lg = model(inp, use_cache=False).logits[:, :-1, :].float()
            tot_nll += float(F.cross_entropy(lg.reshape(-1, lg.size(-1)), inp[:, 1:].reshape(-1), reduction="sum").item())
            tot_tok += inp.size(1) - 1
        ppl = math.exp(min(20.0, tot_nll / max(1, tot_tok)))

        tot_c = max(1, tier_stats["tot"])
        payload_bits = 16.0 if mode == "bf16" else (tier_stats["bits_sum"] / tot_c)
        tiers = {f"f{k}_pct": round(100.0 * tier_stats[f"c{k}"] / tot_c, 2) for k in range(5)}
        # Physical bits including group-32 FP16 scale overhead (16 bits / 32 elems = 0.50 bits/elem for quantized active 0<S<4 tokens!)
        if mode in ("bf16", "streaming_llm"):
            scale_overhead = 0.0
        elif mode == "uniform_causal_g32":
            scale_overhead = 0.50  # 16b scale per 32 elems
        else:
            frac_quant_active = (tier_stats["c1"] + tier_stats["c2"] + tier_stats["c3"]) / tot_c
            scale_overhead = 0.50 * frac_quant_active
        phys_bits = payload_bits + scale_overhead

        # N=64 Multi-Depth NIAH
        ok_by_depth = {d: 0 for d in depths}
        n_ok = 0
        niah_nll, niah_toks = 0.0, 0
        for depth, seq, sp, na in niah_cases:
            inp = seq.to(device)
            lg = model(inp, use_cache=False).logits[0, sp - 1 : sp - 1 + na, :].float()
            gt = inp[0, sp : sp + na]
            niah_nll += float(F.cross_entropy(lg, gt, reduction="sum").item())
            niah_toks += na
            if torch.equal(lg.argmax(dim=-1), gt):
                n_ok += 1
                ok_by_depth[depth] += 1

        ci_lo, ci_hi = clopper_pearson_ci95(n_ok, len(niah_cases))
        return {
            "mode": mode,
            "target_payload_bits": budget_bits,
            "actual_payload_bits": round(payload_bits, 3),
            "scale_overhead_g32_bits": round(scale_overhead, 3),
            "total_physical_kv_bits": round(phys_bits, 3),
            "ppl_L2048_gsm8k_stream": round(ppl, 4),
            "niah_N64_correct": n_ok,
            "niah_N64_total": len(niah_cases),
            "niah_N64_acc_pct": round(100.0 * n_ok / len(niah_cases), 2),
            "niah_N64_ci95_clopper_pearson": [ci_lo, ci_hi],
            "niah_N64_by_depth_pct": {f"{int(d*100)}pct": round(100.0 * ok_by_depth[d] / 16.0, 1) for d in depths},
            "niah_N64_passkey_nll": round(niah_nll / max(1, niah_toks), 4),
            "emergent_tiers": tiers,
        }

    print("\n[Test 2 & 3] L=2048 PPL + N=64 Multi-Depth NIAH (10%/25%/50%/75% x 16 = 64):")
    bf16_res = eval_method("bf16", 16.0)
    print(f"  [BF16 Oracle 16.0b] PPL={bf16_res['ppl_L2048_gsm8k_stream']:.4f} | NIAH_64={bf16_res['niah_N64_acc_pct']:5.1f}% ({bf16_res['niah_N64_correct']}/64, 95%CI={bf16_res['niah_N64_ci95_clopper_pearson']})")

    sweep = []
    for b_kv in [float(x) for x in args.budgets.split(",") if x.strip()]:
        r_str = eval_method("streaming_llm", b_kv)
        r_uni = eval_method("uniform_causal_g32", b_kv)
        r_onl = eval_method("thm_u9_causal_online", b_kv)
        r_off = eval_method("thm_u9_offline_oracle", b_kv)
        sweep.append({
            "target_budget_bits": b_kv,
            "streaming_llm": r_str,
            "uniform_causal_g32": r_uni,
            "thm_u9_causal_online": r_onl,
            "thm_u9_offline_oracle": r_off,
        })
        print(f"  === Budget {b_kv:.1f}b ===")
        for r in (r_str, r_uni, r_onl, r_off):
            t = r["emergent_tiers"]
            print(
                f"    {r['mode']:22s} | pay={r['actual_payload_bits']:4.2f}b (phys={r['total_physical_kv_bits']:4.2f}b) | "
                f"PPL={r['ppl_L2048_gsm8k_stream']:7.3f} | NIAH_64={r['niah_N64_acc_pct']:5.1f}% ({r['niah_N64_correct']:2d}/64, CI={r['niah_N64_ci95_clopper_pearson']}) "
                f"depths={r['niah_N64_by_depth_pct']} | [f0={t['f0_pct']:.0f}% f1={t['f1_pct']:.0f}% f2={t['f2_pct']:.0f}% f4={t['f4_pct']:.0f}%]"
            )

    out = {
        "experiment": "P0-U9-CausalOnline Strictly Causal Online Monotone KV Renormalization + Dual-Suffix 0.000000 Audit + N=64 NIAH",
        "model": mname,
        "ppl_corpus_honest_label": "GSM8K-Eval continuous token stream (L=2048, 4 seqs = 8,188 tokens; WikiText-2 not present locally)",
        "dual_suffix_causal_invariance_audit": dual_suffix_audit,
        "bf16_oracle": bf16_res,
        "budget_sweep": sweep,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n=== [P0-U9-CAUSAL-ONLINE DONE] saved {args.out} in {out['elapsed_s']}s ===")


if __name__ == "__main__":
    main()
