"""
[Exp-S2b] Continual Domain Shift (Phase 1: Math/GSM8K -> Phase 2: Code/SW-Eng Specs) + Hippocampal Sleep Replay
All 5 arms run AllINT4-4.50b-SR-EMA on Qwen3-4B-Instruct-2507:
  Phase 1 (Steps 1..200)   : Domain A (GSM8K English Math Reasoning)
  Phase 2 (Steps 201..400) : Domain B (Code / Software Engineering & Structured Test-Case Specs — stark distribution shift!)
  Evaluates BOTH val_loss_A (forgetting!) and val_loss_B (adaptation!) every 40 steps!

Arms:
  1) dense_100_noreplay
  2) random_25_noreplay
  3) surprise_top25_noreplay
  4) surprise_top25_surprise_sleep : Phase 1 keeps ONLY top-5% highest-surprise Domain A sequences in Hippocampal Buffer;
                                     Phase 2 replays 1 sleep-consolidation step every 10 steps from that Top-5% buffer!
  5) random_25_random_sleep        : STRICT Random Control — identical 5%-sized Uniform Random Domain A buffer + every 10 steps replay!
"""
import os, sys, json, math, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "train"))
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from t2_allint4_train_engine import patch_model_quant, load_gsm8k_stream, eval_val_loss

def load_code_domain_b_stream(tok, path, seq_len=256, max_chunks=2600):
    texts = []
    with open(path) as f:
        for i, line in enumerate(f):
            if i >= 1200:
                break
            r = json.loads(line)
            q = str(r.get("question", ""))[:900]
            t = str(r.get("target", ""))[:900]
            texts.append(f"Spec:\n{q}\nTestSuite:\n{t}\n\n")
    ids = tok("".join(texts), return_tensors="pt", add_special_tokens=False).input_ids[0]
    n = min(max_chunks, ids.numel() // seq_len)
    return ids[: n * seq_len].reshape(n, seq_len)

def parse_arm(arm: str):
    cfg = {
        "dense_100_noreplay":            ("dense",    1.00, "none"),
        "random_25_noreplay":            ("random",   0.25, "none"),
        "surprise_top25_noreplay":       ("surprise", 0.25, "none"),
        "surprise_top25_surprise_sleep": ("surprise", 0.25, "surprise_sleep"),
        "random_25_random_sleep":        ("random",   0.25, "random_sleep"),
    }
    if arm not in cfg:
        raise ValueError(f"Unknown arm: {arm}")
    return cfg[arm]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--src", default="./models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--p1-steps", type=int, default=200)
    ap.add_argument("--p2-steps", type=int, default=200)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2.0e-5)
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    policy, keep_frac, replay_mode = parse_arm(args.arm)
    total_steps = args.p1_steps + args.p2_steps
    t0 = time.time()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    tok = AutoTokenizer.from_pretrained(args.src)
    # Domain A: GSM8K Math
    domA_train = load_gsm8k_stream(tok, "./datasets/gsm8k/train/train-00000-of-00001.jsonl", args.seq_len, 2000)
    domA_val = load_gsm8k_stream(tok, "./datasets/gsm8k/eval/test-00000-of-00001.jsonl", args.seq_len, 128)
    # Domain B: Code / SW-Eng Specs (strictly disjoint train / val split)
    domB_all = load_code_domain_b_stream(tok, "./datasets/code/train_0324/function_sampled_3072_resampled_v4.jsonl", args.seq_len, 2200)
    domB_val = domB_all[-128:]
    domB_train = domB_all[:-128]
    print(f"[S2b][{args.arm}] Domain A train={domA_train.shape} val={domA_val.shape} | Domain B train={domB_train.shape} val={domB_val.shape}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(args.src, dtype=torch.bfloat16).cuda()
    qlayers = patch_model_quant(
        model, mode="allint4_static_sr_ema", rho=0.125,
        scale_fmt="e5m3", use_fwht=True, ema_refresh=16, lm_head_mode="3slice",
    )

    init_val_A = eval_val_loss(model, domA_val, bs=args.bs, n_batches=8)
    init_val_B = eval_val_loss(model, domB_val, bs=args.bs, n_batches=8)
    print(f"  [Step   0/{total_steps}] val_A={init_val_A:.5f} val_B={init_val_B:.5f} elapsed={time.time()-t0:.1f}s", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, foreach=False)
    rng = torch.Generator(device="cpu")
    rng.manual_seed(args.seed + 999)

    val_hist = [{"step": 0, "phase": 0, "val_loss_A": round(init_val_A, 6), "val_loss_B": round(init_val_B, 6)}]

    # Track ALL Phase 1 seen sequences & their scalar mean surprise so we can extract EXACT 5% Hippocampal Buffer!
    p1_seen_seqs = []
    p1_seen_surp = []
    hippo_buf = None
    sleep_steps_done = 0

    def train_one_step(x_batch, step_idx, use_policy, use_keep):
        for ql in qlayers:
            ql.state["step"] = step_idx
            ql.state["rho"] = 0.125
            ql.state["eval_wq"] = None
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=x_batch, use_cache=False)
        logits = out.logits[:, :-1, :].contiguous()
        targets = x_batch[:, 1:].contiguous()
        per_tok = F.cross_entropy(
            logits.view(-1, logits.shape[-1]),
            targets.view(-1),
            reduction="none",
        ).view(x_batch.shape[0], -1)  # [B, T-1]
        seq_surp = per_tok.detach().mean(dim=-1)  # [B]
        flat = per_tok.view(-1)
        N_tok = flat.numel()
        k_keep = max(1, int(round(use_keep * N_tok)))
        with torch.no_grad():
            if use_policy == "dense":
                mask = torch.ones(N_tok, device=x_batch.device, dtype=flat.dtype)
            elif use_policy == "surprise":
                _, top_idx = torch.topk(flat.detach(), k_keep, largest=True, sorted=False)
                mask = torch.zeros(N_tok, device=x_batch.device, dtype=flat.dtype)
                mask[top_idx] = 1.0
            elif use_policy == "random":
                perm = torch.randperm(N_tok, generator=rng)[:k_keep].to(x_batch.device)
                mask = torch.zeros(N_tok, device=x_batch.device, dtype=flat.dtype)
                mask[perm] = 1.0
        loss = (flat * mask).sum() / mask.sum().clamp(min=1.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        return float(flat.detach().mean().item()), seq_surp.cpu()

    model.train()
    for step in range(1, total_steps + 1):
        in_p1 = (step <= args.p1_steps)
        if in_p1:
            b_idx = ((step - 1) * args.bs) % (domA_train.shape[0] - args.bs)
            x_cpu = domA_train[b_idx : b_idx + args.bs]
            _, seq_s = train_one_step(x_cpu.cuda(), step - 1, policy, keep_frac)
            for j in range(x_cpu.shape[0]):
                p1_seen_seqs.append(x_cpu[j].clone())
                p1_seen_surp.append(float(seq_s[j].item()))
            # End of Phase 1: freeze 5% Hippocampal Buffer!
            if step == args.p1_steps and replay_mode != "none":
                n_seen = len(p1_seen_seqs)
                k_buf = max(args.bs, int(round(0.05 * n_seen)))
                if replay_mode == "surprise_sleep":
                    order = sorted(range(n_seen), key=lambda i: p1_seen_surp[i], reverse=True)
                    sel = order[:k_buf]
                else:  # random_sleep
                    g_cpu = torch.Generator()
                    g_cpu.manual_seed(args.seed + 2026)
                    sel = torch.randperm(n_seen, generator=g_cpu)[:k_buf].tolist()
                hippo_buf = torch.stack([p1_seen_seqs[i] for i in sel], dim=0)
                buf_mean_s = sum(p1_seen_surp[i] for i in sel) / len(sel)
                all_mean_s = sum(p1_seen_surp) / len(p1_seen_surp)
                print(f"  [{args.arm}] Built 5% Hippocampal Buffer ({replay_mode}): size={k_buf}/{n_seen} mean_surp={buf_mean_s:.4f} (all={all_mean_s:.4f})", flush=True)
        else:
            p2_step = step - args.p1_steps
            b_idx = ((p2_step - 1) * args.bs) % (domB_train.shape[0] - args.bs)
            x_cpu = domB_train[b_idx : b_idx + args.bs]
            train_one_step(x_cpu.cuda(), step - 1, policy, keep_frac)

            # Every 10 steps in Phase 2, perform 1 Sleep Consolidation Replay step from the 5% Hippocampal Buffer!
            if hippo_buf is not None and (p2_step % 10 == 0):
                s_idx = torch.randint(0, hippo_buf.shape[0], (args.bs,))
                x_sleep = hippo_buf[s_idx].cuda()
                # Sleep replay consolidates full buffered episode (dense on the tiny 5% high-surprise buffer)
                train_one_step(x_sleep, step - 1, "dense", 1.0)
                sleep_steps_done += 1

        if step % args.eval_every == 0 or step == total_steps:
            for ql in qlayers:
                ql.state["step"] = step
            vA = eval_val_loss(model, domA_val, bs=args.bs, n_batches=8)
            vB = eval_val_loss(model, domB_val, bs=args.bs, n_batches=8)
            val_hist.append({
                "step": step,
                "phase": 1 if in_p1 else 2,
                "val_loss_A": round(vA, 6),
                "val_loss_B": round(vB, 6),
            })
            print(f"  [{args.arm}][Step {step:3d}/{total_steps} P{1 if in_p1 else 2}] val_A={vA:.5f} val_B={vB:.5f} sleep={sleep_steps_done} elapsed={time.time()-t0:.1f}s", flush=True)

    p1_end = [r for r in val_hist if r["step"] == args.p1_steps][0]
    p2_end = val_hist[-1]
    forgetting_A = round(p2_end["val_loss_A"] - p1_end["val_loss_A"], 6)
    adapt_gain_B = round(p1_end["val_loss_B"] - p2_end["val_loss_B"], 6)
    res = {
        "arm": args.arm,
        "policy": policy,
        "keep_frac": keep_frac,
        "replay_mode": replay_mode,
        "hippo_buffer_size": int(hippo_buf.shape[0]) if hippo_buf is not None else 0,
        "sleep_replay_steps": sleep_steps_done,
        "init_val_A": round(init_val_A, 6),
        "init_val_B": round(init_val_B, 6),
        "p1_end_val_A": p1_end["val_loss_A"],
        "p1_end_val_B": p1_end["val_loss_B"],
        "p2_end_val_A": p2_end["val_loss_A"],
        "p2_end_val_B": p2_end["val_loss_B"],
        "forgetting_delta_A": forgetting_A,
        "adaptation_gain_B": adapt_gain_B,
        "avg_final_AB": round(0.5 * (p2_end["val_loss_A"] + p2_end["val_loss_B"]), 6),
        "elapsed_s": round(time.time() - t0, 1),
        "val_history": val_hist,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"=== [EXP-S2b DONE][{args.arm}] P1_A={p1_end['val_loss_A']:.5f} -> P2_A={p2_end['val_loss_A']:.5f} (forget={forgetting_A:+.5f}) | P2_B={p2_end['val_loss_B']:.5f} | avgAB={res['avg_final_AB']:.5f} elapsed={res['elapsed_s']}s ===", flush=True)

if __name__ == "__main__":
    main()
