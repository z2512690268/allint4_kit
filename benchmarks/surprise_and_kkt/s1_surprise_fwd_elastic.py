"""
[Exp-S1] Forward Surprise/Margin-Gated Elastic Bit-Plane Escalation on Llama-3.1-8B-Instruct (GSM8K N=128)
Each decode step runs AllINT4-4.56b (12.5% hot 2-slice + 87.5% cold FWHT-128 1-slice, E5M3 scales).
When bifurcation margin Delta_z12(t) = z_(1) - z_(2) < tau (calibrated on 16 strictly disjoint GSM8K train problems),
the triggered sequence(s) escalate IN-PLACE to AllINT4-8.06b (100% 2-slice) for that exact token step!

Arms:
  - static_4.50b   : 0% escalated (lower bound)
  - static_8.06b   : 100% escalated (upper bound)
  - surprise_5pct  : Margin-gated target ~5% escalation
  - surprise_10pct : Margin-gated target ~10% escalation
  - surprise_20pct : Margin-gated target ~20% escalation
  - random_5pct    : Strict Random Control (5% random tokens escalated)
  - random_10pct   : Strict Random Control (10% random tokens escalated)
  - random_20pct   : Strict Random Control (20% random tokens escalated)
"""
import os, re, sys, gc, json, math, time, argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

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
    y = torch.matmul(xb.reshape(-1, 128), H).reshape(*orig[:-1], K + pad)
    return y

class ElasticINT4Linear(nn.Module):
    """
    Holds pre-quantized AllINT4 low (4.5625b: 12.5% hot 2-slice + 87.5% cold FWHT-128 1-slice)
    and high (8.0625b: 100% 2-slice) bit-planes for zero-overhead in-place bit-plane escalation!
    """
    def __init__(self, orig_lin: nn.Linear, hot_idx: torch.Tensor, cold_idx: torch.Tensor, shared_mode: dict):
        super().__init__()
        self.shared_mode = shared_mode
        self.register_buffer("hot_idx", hot_idx)
        self.register_buffer("cold_idx", cold_idx)
        W = orig_lin.weight.data  # [Out, In]
        self.has_bias = orig_lin.bias is not None
        if self.has_bias:
            self.register_buffer("bias", orig_lin.bias.data.clone())
        else:
            self.bias = None

        # Precompute 8.0625b high bit-plane (2-slice on all channels)
        W_high = quant_int4_2slice(W, g=128)
        self.register_buffer("W_high", W_high)

        # Precompute 4.5625b low bit-plane: hot channels 2-slice + cold channels FWHT-128 1-slice
        W_hot = quant_int4_2slice(W.index_select(-1, hot_idx), g=128)
        W_cold_rot = fwht128_last(W.index_select(-1, cold_idx))
        W_cold_q = quant_int4_1slice(W_cold_rot, g=128)
        self.register_buffer("W_low_hot", W_hot)
        self.register_buffer("W_low_cold", W_cold_q)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.shared_mode["mode"] == "high":
            xq = quant_int4_2slice(x, g=128)
            return F.linear(xq, self.W_high, self.bias)
        else:
            xh = quant_int4_2slice(x.index_select(-1, self.hot_idx), g=128)
            xc = quant_int4_1slice(fwht128_last(x.index_select(-1, self.cold_idx)), g=128)
            out = F.linear(xh, self.W_low_hot, None) + F.linear(xc, self.W_low_cold, self.bias)
            return out

def extract_gold(ans: str):
    m = re.search(r"####\s*([-+]?[0-9,]*\.?[0-9]+)", ans)
    if m:
        return m.group(1).replace(",", "")
    nums = re.findall(r"[-+]?[0-9,]*\.?[0-9]+", ans)
    return nums[-1].replace(",", "") if nums else None

def extract_pred(txt: str):
    # Stop at next Question: if model continues
    if "\nQuestion:" in txt:
        txt = txt.split("\nQuestion:")[0]
    m = re.search(r"####\s*\$?\s*([-+]?[0-9,]*\.?[0-9]+)", txt)
    if m:
        return m.group(1).replace(",", "")
    m2 = re.search(r"\\boxed\{\s*\$?\s*([-+]?[0-9,]*\.?[0-9]+)", txt)
    if m2:
        return m2.group(1).replace(",", "")
    nums = re.findall(r"[-+]?[0-9,]*\.?[0-9]+", txt)
    return nums[-1].replace(",", "") if nums else None

def load_gsm8k_jsonl(path: str, n: int):
    items = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            ans = r.get("target", r.get("answer", ""))
            items.append({"question": r["question"], "answer": ans, "gold": extract_gold(ans)})
            if len(items) >= n:
                break
    return items

FEWSHOT_PREFIX = (
    "Solve the math problem step by step and end your final answer with '#### <number>'.\n\n"
    "Question: A store had 20 apples. It sold 7 in the morning and 5 in the afternoon. How many apples remain?\n"
    "Solution: Start with 20 apples. After morning sales: 20 - 7 = 13. After afternoon sales: 13 - 5 = 8. #### 8\n\n"
    "Question: Mark buys 3 packs of pencils with 12 pencils in each pack. He gives 8 pencils to his sister. How many pencils does Mark have left?\n"
    "Solution: Mark buys 3 * 12 = 36 pencils. After giving 8 away, he has 36 - 8 = 28 pencils left. #### 28\n\n"
)

def make_sub_cache(cache: DynamicCache, idx: torch.Tensor, prev_len: int) -> DynamicCache:
    """Slice rows `idx` and sequence positions `:prev_len` into a fresh DynamicCache (transformers 4.57 layers API)."""
    sub = DynamicCache()
    for l_idx, layer in enumerate(cache.layers):
        k_sub = layer.keys.index_select(0, idx)[:, :, :prev_len, :].contiguous()
        v_sub = layer.values.index_select(0, idx)[:, :, :prev_len, :].contiguous()
        sub.update(k_sub, v_sub, l_idx)
    return sub

def overwrite_cache_last_token(dst: DynamicCache, src_sub: DynamicCache, idx: torch.Tensor, pos: int):
    """Overwrite position `pos` of rows `idx` in `dst` with the escalated 8.06b KV vector from `src_sub`."""
    for l_idx in range(len(dst.layers)):
        dst.layers[l_idx].keys[idx, :, pos : pos + 1, :] = src_sub.layers[l_idx].keys[:, :, pos : pos + 1, :]
        dst.layers[l_idx].values[idx, :, pos : pos + 1, :] = src_sub.layers[l_idx].values[:, :, pos : pos + 1, :]

@torch.no_grad()
def calibrate_hot_channels(model, tok, calib_items, device):
    """Measure per-layer input channel RMS on 16 disjoint GSM8K train samples."""
    stats = {}
    hooks = []
    def make_hook(name):
        def _h(mod, inp, out):
            x = inp[0].detach().float()
            e = (x * x).reshape(-1, x.shape[-1]).mean(dim=0)
            if name not in stats:
                stats[name] = e
            else:
                stats[name] = stats[name] + e
        return _h

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and ("lm_head" not in name):
            hooks.append(mod.register_forward_hook(make_hook(name)))

    model.eval()
    for i in range(0, len(calib_items), 4):
        chunk = calib_items[i : i + 4]
        texts = [FEWSHOT_PREFIX + f"Question: {it['question']}\nSolution: {it['answer']}" for it in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=384).to(device)
        model(**enc, use_cache=False)

    for h in hooks:
        h.remove()
    return stats

def patch_elastic_int4(model, stats, shared_mode, rho=0.125):
    """Replace all transformer linears with ElasticINT4Linear (4.56b <-> 8.06b)."""
    n_patched = 0
    def _rec(mod, prefix=""):
        nonlocal n_patched
        for name, child in list(mod.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear) and (name != "lm_head"):
                K = child.weight.shape[1]
                e = stats[full]
                n_hot = max(1, min(K, int(round(K * rho))))
                order = torch.argsort(e, descending=True)
                hot_idx = order[:n_hot].contiguous()
                cold_idx = order[n_hot:].contiguous()
                el = ElasticINT4Linear(child, hot_idx, cold_idx, shared_mode)
                setattr(mod, name, el)
                n_patched += 1
            else:
                _rec(child, full)
    _rec(model)
    return n_patched

@torch.no_grad()
def run_batched_decode(model, tok, items, shared_mode, arm: str, tau_margin: float, rand_p: float,
                       device, batch_size: int = 16, max_new_tokens: int = 256, collect_margins: bool = False):
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    eos_ids = {tok.eos_token_id}
    if tok.convert_tokens_to_ids("<|eot_id|>") is not None:
        eos_ids.add(tok.convert_tokens_to_ids("<|eot_id|>"))

    correct = 0
    total_active_tokens = 0
    total_escalated_tokens = 0
    total_flipped_tokens = 0
    margins_all = []
    ent_esc_sum, ent_esc_n = 0.0, 0
    ent_low_sum, ent_low_n = 0.0, 0
    mgn_esc_sum, mgn_low_sum = 0.0, 0.0

    rng = torch.Generator(device=device)
    rng.manual_seed(12345)

    for b0 in range(0, len(items), batch_size):
        chunk = items[b0 : b0 + batch_size]
        B = len(chunk)
        prompts = [FEWSHOT_PREFIX + f"Question: {it['question']}\nSolution:" for it in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True).to(device)
        input_ids = enc.input_ids
        attn_mask = enc.attention_mask

        # Prefill
        shared_mode["mode"] = "high" if arm == "static_8.06b" else "low"
        out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=True)
        past_kv = out.past_key_values
        logits = out.logits[:, -1, :]  # [B, V]

        # First token decision (no escalation on prefill step or treat identically)
        next_tok = logits.argmax(dim=-1)
        gen_tokens = [next_tok.clone()]
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        for eid in eos_ids:
            finished |= (next_tok == eid)

        cur_mask = torch.cat([attn_mask, torch.ones((B, 1), dtype=attn_mask.dtype, device=device)], dim=1)

        for step in range(1, max_new_tokens):
            if finished.all():
                break
            active = ~finished
            prev_len = past_kv.get_seq_length()
            cur_in = next_tok.unsqueeze(1)  # [B, 1]

            if arm == "static_8.06b":
                shared_mode["mode"] = "high"
                out = model(input_ids=cur_in, attention_mask=cur_mask, past_key_values=past_kv, use_cache=True)
                past_kv = out.past_key_values
                logits = out.logits[:, -1, :]
                n_act = int(active.sum().item())
                total_active_tokens += n_act
                total_escalated_tokens += n_act
                next_tok = logits.argmax(dim=-1)
            else:
                # 1) Fast 4.56b low bit-plane forward
                shared_mode["mode"] = "low"
                out = model(input_ids=cur_in, attention_mask=cur_mask, past_key_values=past_kv, use_cache=True)
                past_kv = out.past_key_values
                logits_low = out.logits[:, -1, :]  # [B, V]

                # Compute bifurcation margin Delta_z12 = z_(1) - z_(2) and entropy H(P_t)
                top2 = torch.topk(logits_low.float(), k=2, dim=-1).values
                margin = top2[:, 0] - top2[:, 1]  # [B]
                probs = F.softmax(logits_low.float(), dim=-1)
                ent = -(probs * torch.log(probs.clamp(min=1e-12))).sum(dim=-1)  # [B]
                pred_low = logits_low.argmax(dim=-1)

                if collect_margins:
                    margins_all.extend(margin[active].detach().cpu().tolist())

                # Determine which active sequences escalate in-place to 8.06b
                if arm == "static_4.50b":
                    esc_mask = torch.zeros(B, dtype=torch.bool, device=device)
                elif arm.startswith("surprise_"):
                    esc_mask = active & (margin < tau_margin)
                elif arm.startswith("random_"):
                    esc_mask = active & (torch.rand(B, generator=rng, device=device) < rand_p)
                else:
                    raise ValueError(arm)

                n_act = int(active.sum().item())
                n_esc = int(esc_mask.sum().item())
                total_active_tokens += n_act
                total_escalated_tokens += n_esc

                if n_esc > 0:
                    ent_esc_sum += float(ent[esc_mask].sum().item())
                    mgn_esc_sum += float(margin[esc_mask].sum().item())
                    ent_esc_n += n_esc
                low_only = active & (~esc_mask)
                n_low = int(low_only.sum().item())
                if n_low > 0:
                    ent_low_sum += float(ent[low_only].sum().item())
                    mgn_low_sum += float(margin[low_only].sum().item())
                    ent_low_n += n_low

                next_tok = pred_low.clone()
                if n_esc > 0:
                    # 2) IN-PLACE 8.06b bit-plane escalation for ONLY triggered rows!
                    esc_idx = torch.nonzero(esc_mask, as_tuple=False).squeeze(-1)
                    sub_kv = make_sub_cache(past_kv, esc_idx, prev_len)
                    shared_mode["mode"] = "high"
                    out_h = model(
                        input_ids=cur_in.index_select(0, esc_idx),
                        attention_mask=cur_mask.index_select(0, esc_idx),
                        past_key_values=sub_kv,
                        use_cache=True,
                    )
                    logits_high = out_h.logits[:, -1, :]
                    pred_high = logits_high.argmax(dim=-1)
                    flipped = int((pred_high != pred_low[esc_idx]).sum().item())
                    total_flipped_tokens += flipped
                    next_tok[esc_idx] = pred_high
                    overwrite_cache_last_token(past_kv, out_h.past_key_values, esc_idx, prev_len)

            # Mask finished rows with pad
            next_tok = torch.where(finished, torch.full_like(next_tok, tok.pad_token_id), next_tok)
            gen_tokens.append(next_tok.clone())
            for eid in eos_ids:
                finished |= (next_tok == eid)
            cur_mask = torch.cat([cur_mask, (~finished).to(cur_mask.dtype).unsqueeze(1)], dim=1)

        gen_mat = torch.stack(gen_tokens, dim=1)  # [B, T_gen]
        for j, it in enumerate(chunk):
            txt = tok.decode(gen_mat[j], skip_special_tokens=True)
            pred = extract_pred(txt)
            if pred is not None and it["gold"] is not None:
                try:
                    if abs(float(pred) - float(it["gold"])) < 1e-4:
                        correct += 1
                except ValueError:
                    pass

        print(f"  [{arm}] batch {b0+B:3d}/{len(items)} acc_so_far={correct}/{b0+B} ({100.0*correct/(b0+B):.2f}%) esc={100.0*total_escalated_tokens/max(1,total_active_tokens):.2f}% flips={total_flipped_tokens}", flush=True)

    esc_frac = total_escalated_tokens / float(max(1, total_active_tokens))
    # Effective average bits per weight+act read:
    # Low = 4.5625b; when escalated in-place, incremental 2nd bit-plane adds +3.50b (or full re-read adds +8.0625b; report BOTH!)
    eff_bits_incremental = 4.5625 + esc_frac * (8.0625 - 4.5625)
    eff_bits_reread = 4.5625 + esc_frac * 8.0625 if arm != "static_8.06b" else 8.0625
    return {
        "arm": arm,
        "correct": correct,
        "total": len(items),
        "gsm8k_acc_pct": round(100.0 * correct / len(items), 2),
        "total_active_tokens": total_active_tokens,
        "total_escalated_tokens": total_escalated_tokens,
        "actual_escalation_pct": round(100.0 * esc_frac, 3),
        "total_argmax_flips": total_flipped_tokens,
        "flip_rate_among_escalated_pct": round(100.0 * total_flipped_tokens / max(1, total_escalated_tokens), 3),
        "eff_avg_bits_incremental_plane": round(eff_bits_incremental, 4),
        "eff_avg_bits_full_reread": round(eff_bits_reread, 4),
        "bandwidth_saving_vs_8.06b_incremental_x": round(8.0625 / eff_bits_incremental, 3),
        "bandwidth_saving_vs_bf16_incremental_x": round(16.0 / eff_bits_incremental, 3),
        "mean_entropy_escalated": round(ent_esc_sum / max(1, ent_esc_n), 4),
        "mean_entropy_non_escalated": round(ent_low_sum / max(1, ent_low_n), 4),
        "mean_margin_escalated": round(mgn_esc_sum / max(1, ent_esc_n), 4),
        "mean_margin_non_escalated": round(mgn_low_sum / max(1, ent_low_n), 4),
        "margins_calib": margins_all if collect_margins else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--model", default="./models/Llama-3.1-8B-Instruct")
    ap.add_argument("--n-test", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda:0")
    train_calib = load_gsm8k_jsonl("./datasets/gsm8k/train/train-00000-of-00001.jsonl", 16)
    test_items = load_gsm8k_jsonl("./datasets/gsm8k/eval/test-00000-of-00001.jsonl", args.n_test)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(device)
    model.eval()
    print(f"[S1][{args.arm}] Loaded {args.model} in {time.time()-t0:.1f}s", flush=True)

    stats = calibrate_hot_channels(model, tok, train_calib, device)
    shared_mode = {"mode": "low"}
    n_p = patch_elastic_int4(model, stats, shared_mode, rho=0.125)
    torch.cuda.empty_cache()
    print(f"[S1][{args.arm}] Patched {n_p} ElasticINT4Linear layers in {time.time()-t0:.1f}s", flush=True)

    # Calibrate margin threshold tau strictly on 16 disjoint train items for surprise_* arms!
    tau_margin = -1.0
    rand_p = 0.0
    if args.arm.startswith("surprise_"):
        target_p = float(args.arm.replace("surprise_", "").replace("pct", "")) / 100.0
        cal = run_batched_decode(model, tok, train_calib, shared_mode, "static_4.50b", -1.0, 0.0,
                                 device, batch_size=16, max_new_tokens=192, collect_margins=True)
        m_sorted = sorted(cal["margins_calib"])
        q_idx = max(0, min(len(m_sorted) - 1, int(round(target_p * len(m_sorted)))))
        tau_margin = float(m_sorted[q_idx])
        print(f"[S1][{args.arm}] Disjoint train calib (N_tok={len(m_sorted)}) -> target={target_p*100:.1f}% => tau_margin={tau_margin:.4f}", flush=True)
    elif args.arm.startswith("random_"):
        rand_p = float(args.arm.replace("random_", "").replace("pct", "")) / 100.0

    res = run_batched_decode(model, tok, test_items, shared_mode, args.arm, tau_margin, rand_p,
                             device, batch_size=args.batch_size, max_new_tokens=args.max_new_tokens)
    res.pop("margins_calib", None)
    res["tau_margin"] = round(tau_margin, 5)
    res["rand_p_target"] = rand_p
    res["model"] = args.model
    res["elapsed_s"] = round(time.time() - t0, 1)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"=== [EXP-S1 DONE][{args.arm}] acc={res['gsm8k_acc_pct']}% ({res['correct']}/{res['total']}) esc={res['actual_escalation_pct']}% flips={res['total_argmax_flips']} eff_bits={res['eff_avg_bits_incremental_plane']} elapsed={res['elapsed_s']}s ===", flush=True)

if __name__ == "__main__":
    main()
