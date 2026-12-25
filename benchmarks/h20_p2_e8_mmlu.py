#!/usr/bin/env python3
"""
H20 Problem 2: End-to-End Real-LLM MMLU Verification of Carry-Propagated E_8 / 16^S E_8
vs Centered_Z1 vs Classic_Z1 at STRICT EQUAL BIT-RATE (4.000 bits/dim/slice + E8M0 + H128).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Tuple
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers.modeling_utils as _mu
if getattr(_mu, "ALL_PARALLEL_STYLES", None) is None:
    _mu.ALL_PARALLEL_STYLES = {
        "colwise", "rowwise", "colwise_rep", "rowwise_rep",
        "local_colwise", "local_rowwise", "local", "gather", "sequence_parallel",
    }

sys.path.insert(0, "/mnt/cephfs/keyaozhang/mmlu_fisher_pareto")
import eval_mmlu_fisher_pareto_h20 as base

A_E8_TIE_LIST = [0.0011, 0.0023, 0.0037, 0.0053, 0.0071, 0.0113, 0.0137, 0.0173]


@torch.no_grad()
def quantize_d8_gpu(x: torch.Tensor) -> torch.Tensor:
    orig = x.shape
    x2 = x.reshape(-1, 8)
    f2 = torch.round(x2)
    parity = (f2.to(torch.int64).sum(dim=-1) & 1) != 0
    if parity.any():
        d2 = x2 - f2
        idx = d2.abs().argmax(dim=-1)
        sel = torch.nonzero(parity, as_tuple=False).squeeze(-1)
        chosen_idx = idx[sel]
        step = torch.where(d2[sel, chosen_idx] >= 0, 1.0, -1.0)
        f2[sel, chosen_idx] += step
    return f2.reshape(orig)


@torch.no_grad()
def quantize_e8_gpu(x: torch.Tensor) -> torch.Tensor:
    q0 = quantize_d8_gpu(x)
    q1 = quantize_d8_gpu(x - 0.5) + 0.5
    d0 = ((x - q0) ** 2).sum(dim=-1, keepdim=True)
    d1 = ((x - q1) ** 2).sum(dim=-1, keepdim=True)
    return torch.where(d0 <= d1, q0, q1)


@torch.no_grad()
def quantize_weight_mode_gpu(W: torch.Tensor, mode: str, slices: int, H128: torch.Tensor, a_tie: torch.Tensor) -> Tuple[torch.Tensor, float]:
    orig_dtype = W.dtype
    out_f, in_f = W.shape
    G = 128
    pad = (G - (in_f % G)) % G
    W_fp = W.float()
    if pad > 0:
        W_fp = F.pad(W_fp, (0, pad))
    W_blk = W_fp.view(out_f, -1, G)
    X = torch.matmul(W_blk, H128)
    M = 16.0

    if mode in ("classic_z1", "centered_z1"):
        max_abs = X.abs().amax(dim=-1, keepdim=True).clamp(min=1e-30)
        exp0 = torch.ceil(torch.log2(max_abs / 7.5))
        delta = torch.pow(2.0, exp0)
        rem = X.clone()
        rec = torch.zeros_like(X)
        for s in range(slices):
            if s == 0 or mode == "classic_z1":
                q = torch.round(rem / delta).clamp(-8.0, 7.0)
            else:
                q = torch.floor(rem / delta).clamp(-8.0, 7.0) + 0.5
            rec.add_(q * delta)
            rem.sub_(q * delta)
            delta = delta / M
    elif mode == "carry_e8":
        n_grp = X.shape[1]
        X8 = X.view(out_f * n_grp, 16, 8)
        norms = torch.linalg.norm(X8, dim=-1)
        max_norm = norms.amax(dim=-1)
        exp0 = torch.ceil(torch.log2(max_norm.clamp(min=1e-30) / (8.0 * math.sqrt(2.0))))
        for _ in range(3):
            cand_exp = exp0 - 1.0
            q_cand = quantize_e8_gpu(X8 / torch.pow(2.0, cand_exp)[:, None, None])
            ok = (quantize_e8_gpu((q_cand - a_tie) / M) == 0.0).all(dim=(1, 2))
            exp0 = torch.where(ok, cand_exp, exp0)
        max_s = max(slices, 2)
        delta0 = torch.pow(2.0, exp0)[:, None, None]
        delta_fine = delta0 / (M ** (max_s - 1))
        cur = quantize_e8_gpu(X8 / delta_fine)
        digits = [None] * max_s
        for s in range(max_s - 1, 0, -1):
            carry = quantize_e8_gpu((cur - a_tie) / M)
            digits[s] = cur - M * carry
            cur = carry
        need_up = (quantize_e8_gpu((cur - a_tie) / M) != 0.0).any(dim=(1, 2))
        if need_up.any():
            exp0 = torch.where(need_up, exp0 + 1.0, exp0)
            delta0 = torch.pow(2.0, exp0)[:, None, None]
            delta_fine = delta0 / (M ** (max_s - 1))
            cur = quantize_e8_gpu(X8 / delta_fine)
            for s in range(max_s - 1, 0, -1):
                carry = quantize_e8_gpu((cur - a_tie) / M)
                digits[s] = cur - M * carry
                cur = carry
        digits[0] = cur
        rec8 = torch.zeros_like(X8)
        d = delta0
        for s in range(slices):
            rec8.add_(digits[s] * d)
            d = d / M
        rec = rec8.view(out_f, n_grp, G)
    else:
        raise ValueError(mode)

    sig = (X ** 2).mean().item()
    err = ((X - rec) ** 2).mean().item()
    sqnr = 10.0 * math.log10(sig / max(err, 1e-30))
    W_rec = torch.matmul(rec, H128).view(out_f, -1)
    if pad > 0:
        W_rec = W_rec[:, :in_f]
    return W_rec.to(dtype=orig_dtype), sqnr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_eval", type=int, default=1000)
    ap.add_argument("--batch_size", type=int, default=32)
    args = ap.parse_args()

    t0 = time.time()
    model_name = os.path.basename(args.model_dir.rstrip("/"))
    device = torch.device("cuda")
    print(f"[{model_name}] Loading model & stratified N={args.n_eval} MMLU...", flush=True)

    items = base.load_mmlu_jsonl_gz("/mnt/cephfs/keyaozhang/mmlu_science_20261223/mmlu_test_14042.jsonl.gz")
    idx = np.linspace(0, len(items) - 1, args.n_eval, dtype=int).tolist()
    eval_items = [items[i] for i in idx]
    answers = np.array([int(x["answer"]) for x in eval_items], dtype=np.int64)

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, torch_dtype=torch.bfloat16, trust_remote_code=True, attn_implementation="eager"
    ).to(device)
    model.eval()

    choice_ids, suffix = base.resolve_choice_token_ids(tokenizer)
    prompts = base.format_mmlu_prompts(eval_items, suffix=suffix)

    z0 = base.evaluate_abcd_logits(model, tokenizer, prompts, choice_ids, args.batch_size, device, "BF16")
    ref_pred = z0.argmax(axis=-1)
    ref_acc = float((ref_pred == answers).mean())
    print(f"[{model_name}] BF16 Ref Acc = {ref_acc*100:.2f}% (N={len(eval_items)})", flush=True)

    special_mods, linear_mods, _ = base.discover_model_modules(model)
    print(f"[{model_name}] Quantizing {len(linear_mods)} Transformer linear layers (special={len(special_mods)} kept BF16).", flush=True)
    orig_w = {name: mod.weight.detach().cpu().clone() for name, mod in linear_mods}
    H128 = torch.from_numpy(base.build_hadamard_matrix_np(128)).to(device=device, dtype=torch.float32)
    a_tie = torch.tensor(A_E8_TIE_LIST, device=device, dtype=torch.float32)

    arms = [
        ("classic_z1", 1),
        ("centered_z1", 1),
        ("carry_e8", 1),
        ("classic_z1", 2),
        ("centered_z1", 2),
        ("carry_e8", 2),
    ]
    results = {"model": model_name, "n_eval": len(eval_items), "bf16_acc": ref_acc, "arms": {}}
    print(f"\n[{model_name}] === STRICT EQUAL-RATE MMLU (4.000 S b/dim + E8M0 + H128) ===", flush=True)
    print(f"  {'Arm':18s} | {'W_SQNR':>8s} | {'Acc':>7s} {'dAcc':>8s} | {'KL_mean':>9s} | {'Flips':>7s} {'n10/n01':>9s}", flush=True)
    for mode, slices in arms:
        t_a = time.time()
        sqnrs = []
        with torch.no_grad():
            for name, mod in linear_mods:
                wq, sq = quantize_weight_mode_gpu(orig_w[name].to(device), mode, slices, H128, a_tie)
                mod.weight.data.copy_(wq)
                sqnrs.append(sq)
        zq = base.evaluate_abcd_logits(model, tokenizer, prompts, choice_ids, args.batch_size, device, f"{mode}_S{slices}")
        kl = base.kl_abcd_fp64(z0, zq)
        pred = zq.argmax(axis=-1)
        acc = float((pred == answers).mean())
        flips = float((pred != ref_pred).mean())
        c_ref = (ref_pred == answers)
        c_q = (pred == answers)
        n10 = int((c_ref & (~c_q)).sum())
        n01 = int(((~c_ref) & c_q).sum())
        arm_key = f"{mode}_S{slices}"
        res = {
            "mode": mode, "slices": slices, "mean_weight_sqnr_db": float(np.mean(sqnrs)),
            "acc": acc, "delta_acc_pp": (acc - ref_acc) * 100.0,
            "kl_mean": float(kl.mean()), "flips": flips, "n10": n10, "n01": n01, "wall_s": time.time() - t_a,
        }
        results["arms"][arm_key] = res
        print(
            f"  {arm_key:18s} | {res['mean_weight_sqnr_db']:7.2f}dB | {acc*100:6.2f}% {res['delta_acc_pp']:+7.2f}pp | "
            f"{res['kl_mean']:9.5f} | {flips*100:6.2f}% {n10:4d}/{n01:<4d} ({res['wall_s']:.1f}s)",
            flush=True,
        )

    for s in [1, 2]:
        z_c = results["arms"][f"centered_z1_S{s}"]
        z_o = results["arms"][f"classic_z1_S{s}"]
        e8 = results["arms"][f"carry_e8_S{s}"]
        print(
            f"  [S={s} SUMMARY] Carry_E8 vs Centered_Z1: W_SQNR={e8['mean_weight_sqnr_db']-z_c['mean_weight_sqnr_db']:+.2f} dB | "
            f"KL cut={z_c['kl_mean']/max(e8['kl_mean'],1e-12):.2f}x | Flips cut={z_c['flips']/max(e8['flips'],1e-12):.2f}x | "
            f"Centered vs Classic KL cut={z_o['kl_mean']/max(z_c['kl_mean'],1e-12):.2f}x",
            flush=True,
        )

    with open(args.out, "w") as fp:
        json.dump(results, fp, indent=2)
    print(f"[{model_name}] DONE in {time.time()-t0:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
