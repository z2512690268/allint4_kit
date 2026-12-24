"""
[Exp-S2a] Token-Level Surprise-Gated Sparse Backward Plasticity Pareto Curve on Qwen3-4B (400 steps, GSM8K)
All arms run AllINT4-4.50b-SR-EMA (identical data stream, identical seed, identical AdamW + cosine LR).
Every step computes per-token NLL surprise S_t = -log P_theta(x_t | x_{<t}).
Backward computes gradients ONLY for selected Top-p% surprise tokens (or matched Random-p% control tokens);
remaining (1-p)% token losses/gradients are strictly zeroed before backward!

Arms:
  - dense_100pct   : 100% tokens backprop
  - surprise_top50 : Top 50% surprise tokens backprop
  - surprise_top30 : Top 30% surprise tokens backprop
  - surprise_top20 : Top 20% surprise tokens backprop
  - surprise_top10 : Top 10% surprise tokens backprop
  - random_30      : Strict Random Control (30% random tokens)
  - random_20      : Strict Random Control (20% random tokens)
"""
import os, sys, json, math, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "train"))
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from t2_allint4_train_engine import patch_model_quant, QuantLinear, load_gsm8k_stream, eval_val_loss

def parse_arm(arm: str):
    if arm == "dense_100pct":
        return "dense", 1.0
    if arm.startswith("surprise_top"):
        return "surprise", float(arm.replace("surprise_top", "")) / 100.0
    if arm.startswith("random_"):
        return "random", float(arm.replace("random_", "")) / 100.0
    raise ValueError(f"Unknown arm: {arm}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--src", default="./models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    policy, keep_frac = parse_arm(args.arm)
    t0 = time.time()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    tok = AutoTokenizer.from_pretrained(args.src)
    train_chunks = load_gsm8k_stream(tok, "./datasets/gsm8k/train/train-00000-of-00001.jsonl", args.seq_len, 2400)
    val_chunks = load_gsm8k_stream(tok, "./datasets/gsm8k/eval/test-00000-of-00001.jsonl", args.seq_len, 128)

    model = AutoModelForCausalLM.from_pretrained(args.src, dtype=torch.bfloat16).cuda()
    qlayers = patch_model_quant(
        model, mode="allint4_static_sr_ema", rho=0.125,
        scale_fmt="e5m3", use_fwht=True, ema_refresh=16, lm_head_mode="3slice",
    )
    print(f"[S2a][{args.arm}] Patched {len(qlayers)} AllINT4 layers (policy={policy}, keep={keep_frac*100:.0f}%) in {time.time()-t0:.1f}s", flush=True)

    init_val = eval_val_loss(model, val_chunks, bs=args.bs, n_batches=8)
    print(f"  [Step   0/{args.steps}] val_loss={init_val:.5f} elapsed={time.time()-t0:.1f}s", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, foreach=False)
    warmup = 20
    def lr_lambda(st):
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = (st - warmup) / max(1.0, float(args.steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    rng = torch.Generator(device="cpu")
    rng.manual_seed(args.seed + 777)

    val_hist = [{"step": 0, "val_loss": round(init_val, 6)}]
    train_hist = []
    tot_tok = 0
    tot_kept = 0
    surp_kept_sum, surp_skip_sum, n_steps_stat = 0.0, 0.0, 0

    model.train()
    for step in range(1, args.steps + 1):
        for ql in qlayers:
            ql.state["step"] = step - 1
            ql.state["rho"] = 0.125
            ql.state["eval_wq"] = None

        b_idx = ((step - 1) * args.bs) % (train_chunks.shape[0] - args.bs)
        x = train_chunks[b_idx : b_idx + args.bs].cuda()

        opt.zero_grad(set_to_none=True)
        out = model(input_ids=x, use_cache=False)
        logits = out.logits[:, :-1, :].contiguous()  # [B, T-1, V]
        targets = x[:, 1:].contiguous()              # [B, T-1]
        per_tok = F.cross_entropy(
            logits.view(-1, logits.shape[-1]),
            targets.view(-1),
            reduction="none",
        )  # [N_tok]
        N_tok = per_tok.numel()
        k_keep = max(1, int(round(keep_frac * N_tok)))

        with torch.no_grad():
            surp = per_tok.detach()
            if policy == "dense":
                mask = torch.ones(N_tok, device=x.device, dtype=per_tok.dtype)
            elif policy == "surprise":
                _, top_idx = torch.topk(surp, k_keep, largest=True, sorted=False)
                mask = torch.zeros(N_tok, device=x.device, dtype=per_tok.dtype)
                mask[top_idx] = 1.0
            elif policy == "random":
                perm = torch.randperm(N_tok, generator=rng)[:k_keep].to(x.device)
                mask = torch.zeros(N_tok, device=x.device, dtype=per_tok.dtype)
                mask[perm] = 1.0

            kept_bool = mask > 0.5
            tot_tok += N_tok
            tot_kept += int(kept_bool.sum().item())
            surp_kept_sum += float(surp[kept_bool].mean().item())
            if (~kept_bool).any():
                surp_skip_sum += float(surp[~kept_bool].mean().item())
            n_steps_stat += 1

        # Strictly zero gradients on skipped (1-p)% tokens
        loss = (per_tok * mask).sum() / mask.sum().clamp(min=1.0)
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()
        sched.step()

        train_hist.append({
            "step": step,
            "full_nll": round(float(per_tok.detach().mean().item()), 6),
            "masked_loss": round(float(loss.item()), 6),
            "grad_norm": round(gnorm, 4),
        })

        if step % args.eval_every == 0 or step == args.steps:
            for ql in qlayers:
                ql.state["step"] = step
            vl = eval_val_loss(model, val_chunks, bs=args.bs, n_batches=8)
            val_hist.append({"step": step, "val_loss": round(vl, 6)})
            print(f"  [{args.arm}][Step {step:3d}/{args.steps}] val_loss={vl:.5f} full_nll={train_hist[-1]['full_nll']:.5f} gnorm={gnorm:.3f} elapsed={time.time()-t0:.1f}s", flush=True)

    actual_kept_frac = tot_kept / float(max(1, tot_tok))
    actual_skip_frac = 1.0 - actual_kept_frac
    # Effective backward FLOPs: lm_head + token-wise MLP/output-proj skip (1-p)% rows; note causal attn still carries upstream grads from kept future tokens.
    eff_lm_head_and_local_bwd_frac = actual_kept_frac
    res = {
        "arm": args.arm,
        "policy": policy,
        "target_keep_frac": keep_frac,
        "actual_kept_token_frac": round(actual_kept_frac, 4),
        "actual_skipped_token_frac": round(actual_skip_frac, 4),
        "effective_token_bwd_flops_frac": round(eff_lm_head_and_local_bwd_frac, 4),
        "mean_surprise_kept_tokens": round(surp_kept_sum / max(1, n_steps_stat), 4),
        "mean_surprise_skipped_tokens": round(surp_skip_sum / max(1, n_steps_stat), 4),
        "init_val_loss": round(init_val, 6),
        "final_val_loss": val_hist[-1]["val_loss"],
        "best_val_loss": round(min(r["val_loss"] for r in val_hist), 6),
        "elapsed_s": round(time.time() - t0, 1),
        "val_history": val_hist,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"=== [EXP-S2a DONE][{args.arm}] final_val={res['final_val_loss']:.5f} best={res['best_val_loss']:.5f} kept={actual_kept_frac*100:.1f}% elapsed={res['elapsed_s']}s ===", flush=True)

if __name__ == "__main__":
    main()
