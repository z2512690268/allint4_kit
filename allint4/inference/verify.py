#!/usr/bin/env python3
"""
[AllINT4 Kit] One-Command Artifact Verification Suite (`verify.py`)
Checks a packed checkpoint on a short test sequence:
  1. Strict Zero-Float Sandbox (`banned_aten_float_gemm_calls == 0`, `banned_aten_sdpa_calls == 0`)
  2. Zero-Lookahead Causality (`rev17 == 0.0`, `rev32 == 0.0`)
  3. Physical `uint8` KV Cache Parity (`pos31 == 0.0`, `pos35 == 0.0`)
  4. Batch-size comparison on CUDA (B=1 vs B=8)
  5. CUDA tensor allocation & Greedy Generation Sanity

Usage:
  python3 verify.py --ckpt ./packed_allint4 --device cuda
  ALLINT4_EXACT_I64=1 python3 verify.py --ckpt ./packed_allint4 --device cuda
  OMP_NUM_THREADS=32 python3 verify.py --ckpt ./packed_allint4 --device cpu
"""
import argparse
import os
import sys
import time
import torch
from transformers import AutoTokenizer

try:
    from .backend_ops import BACKEND
    from .run import load_packed_model, make_allint4_cache
    from .sandbox import AllINT4Sandbox
except ImportError:
    from backend_ops import BACKEND
    from run import load_packed_model, make_allint4_cache
    from sandbox import AllINT4Sandbox


def _mem_gb(dev):
    if dev.type == "cuda":
        return torch.cuda.memory_allocated(dev) / (1024 ** 3)
    return None


def main():
    ap = argparse.ArgumentParser(description="AllINT4 one-command zero-float & exactness verifier")
    ap.add_argument("--ckpt", required=True, help="Path to packed AllINT4 checkpoint directory")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--deltanet-mode", choices=["exact", "chunk"], default="exact")
    ap.add_argument("--skip-batch-inv", action="store_true", help="Skip the CUDA B=8 batch-invariance test")
    ap.add_argument("--trust-remote-code", action="store_true",
                    help="Allow execution of custom Hugging Face code. Only for reviewed models.")
    args = ap.parse_args()

    dev = torch.device("cuda:0" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu")
    tok = AutoTokenizer.from_pretrained(args.ckpt, trust_remote_code=args.trust_remote_code)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model, manifest, load_s = load_packed_model(args.ckpt, dev, deltanet_mode=args.deltanet_mode,
                                               trust_remote_code=args.trust_remote_code)
    res_gb = _mem_gb(dev)
    memory = f" | CUDA allocated={res_gb:.2f} GiB" if res_gb is not None else ""
    has_deltanet = any("linear_attn" in n for n, _ in model.named_modules())

    # Deterministic 48-token test prompt
    base_text = (
        "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning "
        "and bakes muffins for her friends every day with four. She sells the remainder "
        "at the farmers' market daily for $2 per fresh duck egg. How much in dollars does "
        "she make every day at the farmers' market? Solve step by step."
    )
    ids_full = tok(base_text, return_tensors="pt")["input_ids"][:, :48].to(dev)
    if ids_full.shape[1] < 48:
        ids_full = ids_full.repeat(1, (48 // ids_full.shape[1]) + 1)[:, :48]

    BACKEND.reset_audit()
    sb = AllINT4Sandbox(strict=True)

    with torch.no_grad(), sb:
        # 1. Full 48-token forward
        logits_48 = model(input_ids=ids_full, use_cache=False).logits.float()

        # 2. Causality: reverse suffix after pos 17 and pos 32
        ids_rev17 = ids_full.clone()
        ids_rev17[:, 17:] = torch.flip(ids_full[:, 17:], dims=[1])
        logits_rev17 = model(input_ids=ids_rev17, use_cache=False).logits.float()
        rev17_diff = (logits_48[:, :17] - logits_rev17[:, :17]).abs().max().item()

        ids_rev32 = ids_full.clone()
        ids_rev32[:, 32:] = torch.flip(ids_full[:, 32:], dims=[1])
        logits_rev32 = model(input_ids=ids_rev32, use_cache=False).logits.float()
        rev32_diff = (logits_48[:, :32] - logits_rev32[:, :32]).abs().max().item()

        # 3. Cached single-step decode parity at pos=31 and pos=35
        cache_diffs = {}
        for pos in (31, 35):
            if has_deltanet:
                out_pre = model(input_ids=ids_full[:, :pos], use_cache=True)
                out_step = model(input_ids=ids_full[:, pos:pos + 1], past_key_values=out_pre.past_key_values, use_cache=True)
            else:
                pkv = make_allint4_cache(model)
                out_pre = model(input_ids=ids_full[:, :pos], past_key_values=pkv, use_cache=True)
                out_step = model(input_ids=ids_full[:, pos:pos + 1], past_key_values=out_pre.past_key_values, use_cache=True)
            cache_diffs[pos] = (logits_48[:, pos] - out_step.logits[:, 0].float()).abs().max().item()

        # 4. Batch-size invariance (B=1 vs B=8 on last token)
        batch_diff = None
        if not args.skip_batch_inv and dev.type == "cuda":
            ids_b8 = ids_full[:, :16].repeat(8, 1)
            l_b1 = model(input_ids=ids_full[:, :16], use_cache=False).logits[0, -1].float()
            l_b8 = model(input_ids=ids_b8, use_cache=False).logits[0, -1].float()
            batch_diff = (l_b1 - l_b8).abs().max().item()

        # 5. Short greedy generation sanity
        t0 = time.perf_counter()
        gen_in = tok("Janet's ducks lay 16 eggs per day. She eats 3 and bakes 4. How many remain?", return_tensors="pt").to(dev)
        out_ids = model.generate(**gen_in, max_new_tokens=16, do_sample=False, pad_token_id=tok.pad_token_id)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        gen_s = time.perf_counter() - t0
        generated = out_ids.shape[1] - gen_in["input_ids"].shape[1]
        gen_txt = tok.decode(out_ids[0][gen_in["input_ids"].shape[1]:], skip_special_tokens=True).replace("\n", " ")

    banned_g = sb.banned_aten_float_gemm_calls
    banned_s = sb.banned_aten_sdpa_calls
    exact_i64 = os.environ.get("ALLINT4_EXACT_I64", "0") == "1"

    print("\n================ AllINT4 Verification Scorecard ================")
    print(f"Model         : {manifest.get('source_model', args.ckpt)}")
    print(f"Device        : {dev} | load={load_s:.2f}s{memory} | d_RoPE={manifest.get('auto_rope_dims')}")
    i64_ready = dev.type == "cuda" and BACKEND.i64_exact_lib is not None
    i64_status = "READY" if i64_ready else ("UNAVAILABLE" if exact_i64 else "NOT_REQUESTED")
    print(f"Exact-i64     : requested={exact_i64}, CUDA kernel available={i64_ready} ({i64_status})")
    gate1_ok = (banned_g == 0 and banned_s == 0 and BACKEND.int_mm_calls > 0)
    gate2_ok = (rev17_diff == 0.0 and rev32_diff == 0.0)
    gate3_ok = (cache_diffs[31] == 0.0 and cache_diffs[35] == 0.0)
    gate5_ok = (generated > 0)

    print(f"Gate 1 Sandbox: banned_gemm={banned_g}, banned_sdpa={banned_s}, int_mm_calls={BACKEND.int_mm_calls}  -> {'PASS' if gate1_ok else 'FAIL'}")
    print(f"Gate 2 Causal : rev17={rev17_diff:.2e}, rev32={rev32_diff:.2e}  -> {'PASS' if gate2_ok else 'FAIL'}")
    print(f"Gate 3 Cache  : pos31={cache_diffs[31]:.2e}, pos35={cache_diffs[35]:.2e}  -> {'PASS' if gate3_ok else 'FAIL'}")
    if batch_diff is not None:
        g4_status = "EXACT 0.0" if batch_diff == 0.0 else ("FAIL" if (exact_i64 and i64_ready) else "DIFF")
        print(f"Gate 4 Batch  : B1_vs_B8={batch_diff:.2e}  -> {g4_status}")
    elif exact_i64:
        g4_reason = "UNAVAILABLE (CUDA Exact-i64 kernel unavailable on host)" if not i64_ready else "NOT_RUN (--skip-batch-inv)"
        print(f"Gate 4 Batch  : {g4_reason}")
    print(f"Gate 5 Gen    : {generated} tok in {gen_s:.2f}s ({generated/max(gen_s,1e-6):.1f} tok/s) | preview: {gen_txt[:80]!r}")
    print("================================================================\n")

    failed = []
    if not gate1_ok:
        failed.append("Gate 1 Sandbox")
    if not gate2_ok:
        failed.append("Gate 2 Causal")
    if not gate3_ok:
        failed.append("Gate 3 Cache")
    if exact_i64:
        if not i64_ready:
            failed.append("Exact-i64 UNAVAILABLE")
        elif batch_diff is None:
            failed.append("Gate 4 Batch Exact-i64 NOT_RUN")
        elif batch_diff != 0.0:
            failed.append("Gate 4 Batch Exact-i64")
    if not gate5_ok:
        failed.append("Gate 5 Gen")
    if failed:
        print(f"[verify] FAILED mandatory verification gate(s): {', '.join(failed)}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
