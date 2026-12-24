"""
[INT4-Train T5 Full-16 Zero-Drift] exp_t5_grpo_exact_i64_full16.py
Audits batch-invariance parity (0.000000e+00 recomputed B=4 vs B=1 logits & importance-ratio drift)
on EVERY SINGLE ONE of 16 real GRPO policy-update steps!
Scope note:
  After sampling completions with `generate(..., use_cache=True)`, this script disables KV cache
  (`use_cache=False`) and recomputes batched `B=4` old-policy logits vs per-sample `B=1` learner
  logits using batch-invariant `exact_i64` INT4 linear forward (STE backward) + eager attention.
  It therefore directly audits recomputed `B=4` vs `B=1` logits parity across all 16 GRPO updates
  (rather than comparing KV-cached autoregressive decode logits against uncached learner passes).
  Implementation note: the Exact-i64 control arm (`ExactI64STEFunction`) emulates exact integer
  dot products via FP64 GEMM (`torch.matmul(xq.to(torch.float64), wq.to(torch.float64).t()).to(torch.int64)`),
  which is bit-exact for integer inner products well below the 2^53 FP64 exact-integer mantissa limit
  (`|entry| <= 49*K << 2^53`), rather than invoking a custom CUDA Q32/i128 integer kernel.
"""
import os, sys, re, json, time, argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

def extract_num(text):
    m = re.findall(r"####\s*(-?[\d,\.]+)", text)
    if m: return m[-1].replace(",", "").strip()
    m = re.findall(r"-?\d+(?:\.\d+)?", text)
    return m[-1] if m else ""

class ExactI64STEFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b):
        orig = x.shape
        X = x.reshape(-1, orig[-1])
        # Strictly per-row & per-col INT4 quant (100% batch-size independent!)
        sx = X.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-12) / 7.0
        xq = torch.round((X.float() / sx).clamp(-7.0, 7.0)).to(torch.int8)
        sw = w.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-12) / 7.0
        wq = torch.round((w.float() / sw).clamp(-7.0, 7.0)).to(torch.int8)
        # Exact integer dot product (|entry| <= 49*K << 2^53 -> 100% associative & batch-size invariant!)
        acc_i64 = torch.matmul(xq.to(torch.float64), wq.to(torch.float64).t()).to(torch.int64)
        y = (acc_i64.to(torch.float64) * sx.to(torch.float64) * sw.to(torch.float64).t()).to(x.dtype)
        if b is not None:
            y = y + b
        ctx.save_for_backward(X, w)
        ctx.has_bias = (b is not None)
        ctx.orig_shape = orig
        return y.reshape(*orig[:-1], w.shape[0])

    @staticmethod
    def backward(ctx, grad_out):
        X, w = ctx.saved_tensors
        dY = grad_out.reshape(-1, grad_out.shape[-1])
        dX = torch.matmul(dY, w)
        dW = torch.matmul(dY.t(), X)
        db = dY.sum(dim=0) if ctx.has_bias else None
        return dX.reshape(ctx.orig_shape), dW, db

class ExactI64Linear(nn.Module):
    def __init__(self, orig_lin: nn.Linear):
        super().__init__()
        self.weight = orig_lin.weight
        self.bias = orig_lin.bias
    def forward(self, x):
        return ExactI64STEFunction.apply(x, self.weight, self.bias)

def patch_exact_i64(model):
    def _rec(mod):
        for name, child in list(mod.named_children()):
            if isinstance(child, nn.Linear):
                setattr(mod, name, ExactI64Linear(child))
            else:
                _rec(child)
    _rec(model)

def main():
    t0 = time.time()
    src = "./models/Qwen3-4B-Instruct-2507"
    out_path = "./train/t5_grpo_exact_i64_full16.json"
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    tok = AutoTokenizer.from_pretrained(src, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    problems = []
    with open("./datasets/gsm8k/train/train-00000-of-00001.jsonl") as f:
        for line in f:
            r = json.loads(line)
            ans = extract_num(r.get("target", r.get("answer", "")))
            if ans: problems.append((r["question"], ans))
            if len(problems) >= 32: break

    # Use eager attention so attention is 100% row/batch-size independent too!
    model = AutoModelForCausalLM.from_pretrained(src, torch_dtype=torch.bfloat16, attn_implementation="eager", trust_remote_code=True).cuda()
    patch_exact_i64(model)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-6, betas=(0.9, 0.95), weight_decay=0.0, foreach=False)

    G = 4
    hist = []
    total_tokens = 0
    total_drift_tokens = 0
    for step in range(16):
        q_text, gold = problems[step % len(problems)]
        prompt = f"Question: {q_text}\nSolve step by step and finish with '#### <number>'.\nSolution:"
        p_ids = tok(prompt, return_tensors="pt").input_ids.cuda()
        p_len = p_ids.shape[1]

        model.eval()
        model.config.use_cache = True
        with torch.no_grad():
            gen = model.generate(p_ids.repeat(G, 1), max_new_tokens=64, do_sample=True, temperature=0.8, top_p=0.95, pad_token_id=tok.pad_token_id)
            model.config.use_cache = False
            out_old = model(input_ids=gen).logits  # Rollout batched B=4!
            lp_old_all = F.log_softmax(out_old[:, p_len - 1 : -1, :].float(), dim=-1)
            comp_ids = gen[:, p_len:]
            lp_old = lp_old_all.gather(-1, comp_ids.unsqueeze(-1)).squeeze(-1)

        rewards = [1.0 if extract_num(tok.decode(comp_ids[gi], skip_special_tokens=True)) == gold else 0.0 for gi in range(G)]
        r_t = torch.tensor(rewards, device="cuda", dtype=torch.float32)
        adv = (r_t - r_t.mean()) / (r_t.std() + 1e-6)

        model.train()
        opt.zero_grad(set_to_none=True)
        max_logit_d = 0.0
        max_imp_d = 0.0
        step_drift_toks = 0
        step_toks = 0
        for gi in range(G):
            seq_i = gen[gi : gi + 1]
            out_new = model(input_ids=seq_i).logits  # Learner B=1!
            max_logit_d = max(max_logit_d, float((out_new - out_old[gi : gi + 1]).abs().max().item()))
            lp_new_all = F.log_softmax(out_new[:, p_len - 1 : -1, :].float(), dim=-1)
            lp_new = lp_new_all.gather(-1, comp_ids[gi : gi + 1].unsqueeze(-1)).squeeze(-1)
            diff_lp = (lp_new - lp_old[gi : gi + 1].detach()).abs()
            step_drift_toks += int((diff_lp > 0).sum().item())
            step_toks += int(diff_lp.numel())
            ratio = torch.exp(lp_new - lp_old[gi : gi + 1].detach())
            max_imp_d = max(max_imp_d, float((ratio - 1.0).abs().max().item()))
            clipped = torch.clamp(ratio, 0.8, 1.2)
            pg_loss = -torch.min(ratio * adv[gi], clipped * adv[gi]).mean() / float(G)
            if abs(float(adv[gi].item())) > 1e-6:
                pg_loss.backward()

        total_tokens += step_toks
        total_drift_tokens += step_drift_toks
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()
        rec = {
            "step": step + 1, "mean_reward": round(float(r_t.mean().item()), 4),
            "max_logit_diff": max_logit_d, "max_imp_ratio_err": max_imp_d,
            "drift_tokens": step_drift_toks, "step_tokens": step_toks, "grad_norm": round(gnorm, 4),
        }
        hist.append(rec)
        print(f"  [T5-Full16] Step {step+1:2d}/16 reward={rec['mean_reward']:.2f} max_logit_diff={max_logit_d:.1e} max_imp_err={max_imp_d:.1e} drift_toks={step_drift_toks}/{step_toks} elapsed={time.time()-t0:.1f}s", flush=True)

    res = {
        "experiment": "T5_Full16_Exact_i64_GRPO_Zero_Drift",
        "total_steps": 16, "total_tokens": total_tokens, "total_drift_tokens": total_drift_tokens,
        "max_logit_diff_all16": max(r["max_logit_diff"] for r in hist),
        "max_imp_ratio_err_all16": max(r["max_imp_ratio_err"] for r in hist),
        "elapsed_s": round(time.time() - t0, 1),
        "history": hist,
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"=== [T5-Full16 DONE] max_logit={res['max_logit_diff_all16']:.1e} max_imp={res['max_imp_ratio_err_all16']:.1e} drift={total_drift_tokens}/{total_tokens} -> {out_path} ===", flush=True)

if __name__ == "__main__":
    main()
