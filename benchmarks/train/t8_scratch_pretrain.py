"""
[INT4-Train Suite C] exp_t2_scratch125m.py
From-Scratch 125M Llama-architecture pretraining arena (2,000 steps, random init, real GSM8K+code corpus)
+ Gradient SNR measurement every 100 steps: SNR_g(t) = ||mean(g)||^2 / Var(g) over 8 microbatches
to directly fit & test the Continuous Curriculum Law: b*(t) = b_0 + 0.5 * log2(SNR_g(t))!
"""
import os, sys, json, math, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn as nn
from transformers import LlamaConfig, LlamaForCausalLM, AutoTokenizer
from t2_allint4_train_engine import patch_model_quant, get_rho_at_step, _GLOBAL_LABELS_BOX, QuantLinear, PureIntAdamW

def load_pretrain_stream(tok, seq_len=256, max_chunks=20000):
    texts = []
    # Mix GSM8K train + train_1126 reasoning/code corpus for rich pretraining diversity
    for path in [
        "./datasets/gsm8k/train/train-00000-of-00001.jsonl",
        "./datasets/train_1126/easy_1109_fix.jsonl",
        "./datasets/train_1126/mid_1112_fix.jsonl",
    ]:
        if not os.path.exists(path):
            continue
        with open(path) as f:
            for i, line in enumerate(f):
                try:
                    r = json.loads(line)
                    if "question" in r:
                        texts.append(f"Question: {r['question']}\nSolution: {r.get('target', r.get('answer', ''))}\n\n")
                    elif "prompt" in r or "text" in r or "messages" in r:
                        texts.append(str(r.get("text", r.get("prompt", r.get("messages", ""))))[:1500] + "\n\n")
                except Exception:
                    pass
                if i >= 6000:
                    break
    big = "".join(texts)
    ids = tok(big, return_tensors="pt", add_special_tokens=False).input_ids[0]
    # Map vocab into 32000 mod space if using compact 32K vocab for fast 125M scratch pretraining
    ids = ids % 32000
    n = min(max_chunks, ids.numel() // seq_len)
    return ids[: n * seq_len].reshape(n, seq_len)

def measure_grad_snr(model, chunks, start_idx, n_mb=8):
    """Compute gradient signal-to-noise ratio SNR_g = ||mean(g)||^2 / mean(||g_i - mean(g)||^2)
    across n_mb=8 single-sequence microbatches on 3 representative layers (early/mid/late mlp.down_proj)."""
    tracked = []
    for name, p in model.named_parameters():
        if any(k in name for k in ("layers.0.mlp.down_proj.weight", "layers.6.mlp.down_proj.weight", "layers.11.mlp.down_proj.weight")):
            tracked.append((name, p))
    grads = {n: [] for n, _ in tracked}
    for i in range(n_mb):
        model.zero_grad(set_to_none=True)
        idx = (start_idx + i) % chunks.shape[0]
        x = chunks[idx : idx + 1].cuda()
        _GLOBAL_LABELS_BOX[0] = x
        out = model(input_ids=x, labels=x)
        out.loss.backward()
        for n, p in tracked:
            if p.grad is not None:
                grads[n].append(p.grad.detach().float().reshape(-1).cpu())
    model.zero_grad(set_to_none=True)
    snrs = {}
    all_sig, all_var = 0.0, 0.0
    for n, gl in grads.items():
        if not gl:
            continue
        G = torch.stack(gl, dim=0)  # [8, P]
        mu = G.mean(dim=0)
        sig2 = float((mu * mu).sum().item())
        var = float(((G - mu) ** 2).sum(dim=-1).mean().item())
        snrs[n] = round(sig2 / max(var, 1e-24), 6)
        all_sig += sig2
        all_var += var
    snrs["global_snr"] = round(all_sig / max(all_var, 1e-24), 6)
    return snrs

@torch.no_grad()
def eval_val(model, val_chunks, bs=8, n_batches=16):
    model.eval()
    ls = []
    for i in range(n_batches):
        x = val_chunks[i * bs : (i + 1) * bs].cuda()
        _GLOBAL_LABELS_BOX[0] = x
        ls.append(float(model(input_ids=x, labels=x).loss.item()))
    model.train()
    return sum(ls) / len(ls)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=[
        "bf16", "fp8_blk128", "nvfp4_sr",
        "allint4_static_rtn", "allint4_static_sr_ema", "allint4_static_sr_static1",
        "allint4_curriculum_sr_ema", "allint4_u_curriculum", "allint4_pure_int_opt"
    ])
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--size", default="125m", choices=["125m", "350m"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    tok = AutoTokenizer.from_pretrained("./models/Qwen3-4B-Instruct-2507", trust_remote_code=True)
    all_chunks = load_pretrain_stream(tok, seq_len=args.seq_len, max_chunks=24000)
    val_chunks = all_chunks[:256]
    train_chunks = all_chunks[256:]
    g_cpu = torch.Generator().manual_seed(args.seed)
    train_chunks = train_chunks[torch.randperm(train_chunks.shape[0], generator=g_cpu)]

    # 125M Llama-style architecture from random initialization!
    if args.size == "350m":
        cfg = LlamaConfig(
            vocab_size=32000, hidden_size=1024, intermediate_size=2816,
            num_hidden_layers=24, num_attention_heads=16, num_key_value_heads=16,
            max_position_embeddings=512, rms_norm_eps=1e-5, tie_word_embeddings=False,
        )
    else:
        cfg = LlamaConfig(
            vocab_size=32000, hidden_size=768, intermediate_size=2048,
            num_hidden_layers=12, num_attention_heads=12, num_key_value_heads=12,
            max_position_embeddings=512, rms_norm_eps=1e-5, tie_word_embeddings=False,
        )
    model = LlamaForCausalLM(cfg).to(dtype=torch.bfloat16).cuda()
    n_params = sum(p.numel() for p in model.parameters())
    qlayers = patch_model_quant(model, args.mode, rho=0.125, scale_fmt="e5m3", use_fwht=True, ema_refresh=16, lm_head_mode="3slice")
    print(f"[SCRATCH-125M][{args.mode}] params={n_params/1e6:.1f}M train_chunks={train_chunks.shape} loaded in {time.time()-t0:.1f}s", flush=True)

    init_val = eval_val(model, val_chunks, bs=args.bs)
    init_snr = measure_grad_snr(model, train_chunks, 0)
    print(f"  [Step    0/{args.steps}] val_loss={init_val:.5f} grad_snr={init_snr['global_snr']:.5f} elapsed={time.time()-t0:.1f}s", flush=True)

    warmup = 100
    def lr_lambda(st):
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = (st - warmup) / max(1.0, float(args.steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
    is_int_opt = (args.mode == "allint4_pure_int_opt")
    if is_int_opt:
        opt = PureIntAdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
        sched = None
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1, foreach=False)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    val_hist = [{"step": 0, "val_loss": round(init_val, 6), "rho": get_rho_at_step(0, args.steps, args.mode, 0.125), "grad_snr": init_snr}]
    train_losses = []

    model.train()
    for step in range(1, args.steps + 1):
        rho = get_rho_at_step(step - 1, args.steps, args.mode, 0.125)
        for ql in qlayers:
            ql.state["step"] = step - 1
            ql.state["rho"] = rho
            ql.state["eval_wq"] = None

        b_idx = ((step - 1) * args.bs) % (train_chunks.shape[0] - args.bs)
        x = train_chunks[b_idx : b_idx + args.bs].cuda()
        _GLOBAL_LABELS_BOX[0] = x

        opt.zero_grad(set_to_none=True)
        out = model(input_ids=x, labels=x)
        out.loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        if is_int_opt:
            opt.step(lr_mult=lr_lambda(step - 1))
        else:
            opt.step()
            sched.step()
        train_losses.append(round(float(out.loss.item()), 5))

        if step % args.eval_every == 0 or step == args.steps:
            for ql in qlayers:
                ql.state["step"] = step
            vl = eval_val(model, val_chunks, bs=args.bs)
            snr = measure_grad_snr(model, train_chunks, b_idx)
            val_hist.append({"step": step, "val_loss": round(vl, 6), "rho": rho, "grad_snr": snr})
            avg_tr = sum(train_losses[-args.eval_every:]) / min(len(train_losses), args.eval_every)
            print(f"  [Step {step:4d}/{args.steps}] rho={rho:.3f} train_avg={avg_tr:.5f} val_loss={vl:.5f} grad_snr={snr['global_snr']:.5f} gnorm={gnorm:.3f} elapsed={time.time()-t0:.1f}s", flush=True)

    final_val_q = val_hist[-1]["val_loss"]
    if args.mode != "bf16":
        def _restore(mod):
            for name, child in list(mod.named_children()):
                if isinstance(child, QuantLinear):
                    lin = nn.Linear(child.weight.shape[1], child.weight.shape[0], bias=(child.bias is not None), device=child.weight.device, dtype=child.weight.dtype)
                    lin.weight = child.weight; lin.bias = child.bias
                    setattr(mod, name, lin)
                else:
                    _restore(child)
        _restore(model)
        final_val_bf16 = eval_val(model, val_chunks, bs=args.bs)
    else:
        final_val_bf16 = final_val_q

    res = {
        "experiment": "Suite_C_FromScratch_125M_Pretraining",
        "mode": args.mode, "n_params": n_params, "steps": args.steps, "bs": args.bs, "seq_len": args.seq_len,
        "init_val_loss": round(init_val, 6),
        "final_val_loss_quant": round(final_val_q, 6),
        "final_val_loss_bf16_weights": round(final_val_bf16, 6),
        "best_val_loss_quant": round(min(r["val_loss"] for r in val_hist), 6),
        "elapsed_s": round(time.time() - t0, 1),
        "val_history": val_hist,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"=== [SCRATCH DONE][{args.mode}] final_val_q={final_val_q:.5f} final_val_bf16={final_val_bf16:.5f} elapsed={res['elapsed_s']}s -> {args.out} ===", flush=True)

if __name__ == "__main__":
    main()
