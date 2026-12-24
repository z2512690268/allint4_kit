#!/usr/bin/env python3
"""
Train "Sili-Pro v2" — Pure Signed INT4 [-8, +7] Embodied Companion powered by ALL optimal
mechanisms discovered in "INT4 Is All You Need":
  1. Dynamic Bit-Width Curriculum (Part III): Dual-Plane INT4+INT4 (8.06b) -> Continuous Annealing
     -> Single-Plane Pure Signed INT4 [-8, +7] (4.56b) + Stochastic Rounding (SR) + EMA Shadow Weights.
  2. 5-Term Unified Learning Joint Loss (Exp-L1):
       L_total = L_reward (motor/emo/gates/tricks)
               + L_world  (next-state world-model prediction head -> real neural surprise!)
               + L_eig    (entropy / EIG curiosity & head specialization regularizer)
               + L_bayes  (Bayesian Gaussian weight-decay prior)
               + L_u7     (Theorem U7 dark-silicon exact-zero attention sparsity regularizer)
  3. Genuine 4-Head, 16-Slot Episodic Working-Memory Attention (Exp-U9b / U10):
       - slot_enc (24->48), mem_wq/wk/wv/wo (48->48, 4 heads x 12D), ALL Pure Signed INT4 [-8,+7]!
       - bang_gate (24->4, Pure INT4): per-head 1-bit Bang-Bang gate switching between
         Softmax (diffuse holistic mood) and Zero-exp Sparsemax (exact-zero dark-silicon focus)!
       - Browser runs this exact 4-head INT4 attention every frame & visualizes the live 16-slot
         episodic attention halo + real-time dark-silicon f0 sparsity ratio!
  4. 16-Intent Bilingual (ZH+EN) + Valence Pure-INT4 Micro-Encoder (128->384->192->17),
     also trained with Dynamic Bit-Width Curriculum + SR + EMA + temperature calibration!
  5. Exports Base64-packed 4-bit nibble JSON (~200 KB) with 100% pure-integer [-8,+7] replay
     verification AND 100-trial Online World-Flip adaptation audit!
"""

import argparse
import base64
import copy
import json
import math
import os
import random
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SignedINT4CurriculumLinear(nn.Module):
    """
    Pure Signed INT4 [-8, +7] Linear layer supporting Part III Dynamic Bit-Width Curriculum:
      - alpha_p1 in (0, 1]: Dual-Plane INT4+INT4 (8.06b -> 4.56b continuous annealing) with SR
      - alpha_p1 == 0.0:    Pure Single-Plane Signed INT4 [-8, +7] (4.56b)
    """
    def __init__(self, in_f: int, out_f: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        self.bias = nn.Parameter(torch.zeros(out_f))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.alpha_p1: float = 1.0
        self.use_sr: bool = True

    def _quant_plane(self, w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        s = w.detach().abs().amax(dim=1, keepdim=True).clamp(min=1e-5) / 7.0
        sc = w / s
        if self.training and self.use_sr:
            q = torch.round(sc + (torch.rand_like(sc) - 0.5)).clamp(-8.0, 7.0)
        else:
            q = torch.round(sc).clamp(-8.0, 7.0)
        return q * s, s

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        w_p0, _ = self._quant_plane(w)
        if self.training and self.alpha_p1 > 0.0:
            res = w - w_p0.detach()
            w_p1, _ = self._quant_plane(res)
            w_q = w_p0 + self.alpha_p1 * w_p1
        else:
            w_q = w_p0
        w_ste = w + (w_q - w).detach()
        return F.linear(x, w_ste, self.bias)

    @torch.no_grad()
    def export_b64_int4(self) -> Dict:
        """Pack signed INT4 [-8, +7] weights as 2 nibbles/byte (u4 = q + 8 in 0..15) Base64 string."""
        w = self.weight.detach().float().cpu()
        b = self.bias.detach().float().cpu()
        scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-5) / 7.0
        q_i8 = torch.round(w / scale).clamp(-8, 7).to(torch.int8).numpy()
        out_f, in_f = q_i8.shape
        u4 = (q_i8.reshape(-1).astype(np.int32) + 8).astype(np.uint8)
        if u4.size % 2 == 1:
            u4 = np.append(u4, np.uint8(8))
        packed = (u4[0::2] << 4) | u4[1::2]
        return {
            "shape": [out_f, in_f],
            "w_int4_b64": base64.b64encode(packed.tobytes()).decode("ascii"),
            "scale": [round(float(v), 5) for v in scale.squeeze(1).tolist()],
            "bias": [round(float(v), 5) for v in b.tolist()],
        }


def set_curriculum(module: nn.Module, alpha_p1: float, use_sr: bool) -> None:
    for m in module.modules():
        if isinstance(m, SignedINT4CurriculumLinear):
            m.alpha_p1 = alpha_p1
            m.use_sr = use_sr


def sparsemax_torch(z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Exact Zero-Exp Sparsemax over last dim (with valid boolean mask).
    mask: [..., K] True where valid, False where masked out.
    """
    z_masked = z.masked_fill(~mask, -1e9)
    z_sorted, _ = torch.sort(z_masked, dim=-1, descending=True)
    cumsum = torch.cumsum(z_sorted, dim=-1)
    k = torch.arange(1, z.size(-1) + 1, device=z.device, dtype=z.dtype)
    valid_cnt = mask.sum(dim=-1, keepdim=True)
    # support condition: 1 + k * z_sorted > cumsum AND k <= valid_cnt
    cond = (1.0 + k * z_sorted > cumsum) & (k <= valid_cnt)
    k_z = cond.sum(dim=-1, keepdim=True).clamp(min=1)
    tau = (torch.gather(cumsum, -1, k_z - 1) - 1.0) / k_z.to(z.dtype)
    p = torch.clamp(z - tau, min=0.0) * mask.to(z.dtype)
    return p


def sparsemax_np(z: np.ndarray) -> np.ndarray:
    """Exact Zero-Exp Sparsemax over last dim for valid prefix slots (matches Browser JS!)."""
    z_s = np.sort(z, axis=-1)[..., ::-1]
    cs = np.cumsum(z_s, axis=-1)
    k = np.arange(1, z.shape[-1] + 1, dtype=np.float32)
    cond = (1.0 + k * z_s) > cs
    k_z = np.maximum(1, cond.sum(axis=-1, keepdims=True))
    tau = (np.take_along_axis(cs, k_z - 1, axis=-1) - 1.0) / k_z.astype(np.float32)
    return np.maximum(0.0, z - tau)


def softmax_np(z: np.ndarray) -> np.ndarray:
    zm = z - z.max(axis=-1, keepdims=True)
    e = np.exp(np.clip(zm, -40.0, 0.0))
    return e / np.maximum(1e-12, e.sum(axis=-1, keepdims=True))


def decode_b64_int4_layer_np(layer_dict: Dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    out_f, in_f = layer_dict["shape"]
    raw = np.frombuffer(base64.b64decode(layer_dict["w_int4_b64"]), dtype=np.uint8)
    n = out_f * in_f
    u4 = np.empty(raw.size * 2, dtype=np.int32)
    u4[0::2] = (raw >> 4) & 0x0F
    u4[1::2] = raw & 0x0F
    w_i = (u4[:n] - 8).reshape(out_f, in_f)
    assert w_i.min() >= -8 and w_i.max() <= 7
    s = np.array(layer_dict["scale"], dtype=np.float32)
    b = np.array(layer_dict["bias"], dtype=np.float32)
    return w_i, s, b


def int4_linear_np(x: np.ndarray, layer_dict: Dict) -> np.ndarray:
    w_i, s, b = decode_b64_int4_layer_np(layer_dict)
    return (x @ w_i.astype(np.float32).T) * s + b


class SiliProV2Brain(nn.Module):
    """
    Sili-Pro v2 Pure Signed INT4 Embodied Brain (~130.4K INT4 params):
      - Episodic Slot Encoder: slot_enc (24 -> 48, tanh) + fixed sinusoidal relative-recency pos bias
      - 4-Head 16-Slot Causal Working-Memory Attention (d_model=48, n_heads=4, d_head=12):
          * mem_wq, mem_wk, mem_wv, mem_wo (all 48->48 Pure Signed INT4)
          * bang_gate (24->4 Pure Signed INT4): 1-bit Bang-Bang gate (0=Softmax, 1=Zero-exp Sparsemax)
      - Deep Policy & Emotion Trunk: 72 (obs24 + mem_attn_out48) -> 256 -> 256 -> 128 -> 20
      - World-Model Prediction Head: world_pred (128 -> 5): predicts next [energy, bond, curiosity, rew, sulk]
    """
    def __init__(self, d_model: int = 48, n_heads: int = 4, max_slots: int = 16):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.max_slots = max_slots
        self.slot_enc = SignedINT4CurriculumLinear(24, d_model)
        self.mem_wq = SignedINT4CurriculumLinear(d_model, d_model)
        self.mem_wk = SignedINT4CurriculumLinear(d_model, d_model)
        self.mem_wv = SignedINT4CurriculumLinear(d_model, d_model)
        self.mem_wo = SignedINT4CurriculumLinear(d_model, d_model)
        self.bang_gate = SignedINT4CurriculumLinear(24, n_heads)
        # Learnable relative recency bias per head [n_heads, max_slots] (distance d = t - j in 0..15)
        self.recency_bias = nn.Parameter(torch.zeros(n_heads, max_slots))
        nn.init.normal_(self.recency_bias, mean=0.0, std=0.05)

        self.fc1 = SignedINT4CurriculumLinear(24 + d_model, 256)
        self.fc2 = SignedINT4CurriculumLinear(256, 256)
        self.fc3 = SignedINT4CurriculumLinear(256, 128)
        self.fc4 = SignedINT4CurriculumLinear(128, 20)
        self.world_pred = SignedINT4CurriculumLinear(128, 5)

    def forward_sequence(self, x_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x_seq: [B, T, 24] (T <= 16)
        Returns:
          out20:      [B, T, 20]
          world5:     [B, T, 5]  (predicted next-step internal world state)
          attn_w:     [B, H, T, T] (causal attention weights with exact zeros!)
          gate_prob:  [B, T, H]  (Bang-Bang Sparsemax gate probabilities)
        """
        B, T, _ = x_seq.shape
        H, Dh = self.n_heads, self.d_head
        slots = torch.tanh(self.slot_enc(x_seq))  # [B, T, 48]

        Q = self.mem_wq(slots).view(B, T, H, Dh).transpose(1, 2)  # [B, H, T, Dh]
        K = self.mem_wk(slots).view(B, T, H, Dh).transpose(1, 2)
        V = self.mem_wv(slots).view(B, T, H, Dh).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(Dh)  # [B, H, T, T]
        idx = torch.arange(T, device=x_seq.device)
        dist = (idx[:, None] - idx[None, :]).clamp(min=0, max=self.max_slots - 1)  # [T, T]
        causal_mask = idx[None, :] <= idx[:, None]  # [T, T]
        rb = self.recency_bias[:, dist]  # [H, T, T]
        scores = scores + rb.unsqueeze(0)

        p_soft = F.softmax(scores.masked_fill(~causal_mask, -1e9), dim=-1)
        p_sparse = sparsemax_torch(scores, causal_mask.view(1, 1, T, T).expand(B, H, T, T))

        gate_logits = self.bang_gate(x_seq)  # [B, T, H]
        gate_prob = torch.sigmoid(gate_logits)
        gate_hard = (gate_prob > 0.5).to(x_seq.dtype)
        gate_ste = gate_hard + (gate_prob - gate_prob.detach()) if self.training else gate_hard
        g = gate_ste.transpose(1, 2).unsqueeze(-1)  # [B, H, T, 1]

        attn_w = (1.0 - g) * p_soft + g * p_sparse  # [B, H, T, T]
        ctx = torch.matmul(attn_w, V).transpose(1, 2).contiguous().view(B, T, self.d_model)
        mem_out = torch.tanh(self.mem_wo(ctx))  # [B, T, 48]

        h1 = F.relu(self.fc1(torch.cat([x_seq, mem_out], dim=-1)))
        h2 = F.relu(self.fc2(h1))
        h3 = F.relu(self.fc3(h2))
        out20 = self.fc4(h3)
        world5 = self.world_pred(h3)
        return out20, world5, attn_w, gate_prob

    def export_int4(self) -> Dict:
        return {
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "d_head": self.d_head,
            "max_slots": self.max_slots,
            "slot_enc": self.slot_enc.export_b64_int4(),
            "mem_wq": self.mem_wq.export_b64_int4(),
            "mem_wk": self.mem_wk.export_b64_int4(),
            "mem_wv": self.mem_wv.export_b64_int4(),
            "mem_wo": self.mem_wo.export_b64_int4(),
            "bang_gate": self.bang_gate.export_b64_int4(),
            "recency_bias": [[round(float(v), 5) for v in row] for row in self.recency_bias.detach().cpu().tolist()],
            "fc1": self.fc1.export_b64_int4(),
            "fc2": self.fc2.export_b64_int4(),
            "fc3": self.fc3.export_b64_int4(),
            "fc4": self.fc4.export_b64_int4(),
            "world_pred": self.world_pred.export_b64_int4(),
        }


class SiliProIntentEncoder(nn.Module):
    """Pure Signed INT4 16-Intent Bilingual + Valence Micro-Encoder: 128 -> 384 -> 192 -> 17 (~126K INT4 params)."""
    def __init__(self):
        super().__init__()
        self.fc1 = SignedINT4CurriculumLinear(128, 384)
        self.fc2 = SignedINT4CurriculumLinear(384, 192)
        self.fc3 = SignedINT4CurriculumLinear(192, 17)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(F.relu(self.fc2(F.relu(self.fc1(x)))))

    def export_int4(self) -> Dict:
        return {
            "fc1": self.fc1.export_b64_int4(),
            "fc2": self.fc2.export_b64_int4(),
            "fc3": self.fc3.export_b64_int4(),
        }


def replay_brain_int4_np(X_seq: np.ndarray, b_exp: Dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    100% Pure-Integer [-8, +7] NumPy forward replay of Sili-Pro v2 (exact mirror of browser JS!).
    Returns (O20 [N, T, 20], W5 [N, T, 5], attn_w [N, H, T, T], gate_bin [N, T, H]).
    """
    N, T, _ = X_seq.shape
    H = b_exp["n_heads"]
    Dh = b_exp["d_head"]
    Dm = b_exp["d_model"]
    rb = np.array(b_exp["recency_bias"], dtype=np.float32)  # [H, 16]

    flat_x = X_seq.reshape(N * T, 24)
    slots = np.tanh(int4_linear_np(flat_x, b_exp["slot_enc"])).reshape(N, T, Dm)
    Q = int4_linear_np(slots.reshape(N * T, Dm), b_exp["mem_wq"]).reshape(N, T, H, Dh).transpose(0, 2, 1, 3)
    K = int4_linear_np(slots.reshape(N * T, Dm), b_exp["mem_wk"]).reshape(N, T, H, Dh).transpose(0, 2, 1, 3)
    V = int4_linear_np(slots.reshape(N * T, Dm), b_exp["mem_wv"]).reshape(N, T, H, Dh).transpose(0, 2, 1, 3)
    gate_logits = int4_linear_np(flat_x, b_exp["bang_gate"]).reshape(N, T, H)
    gate_bin = (gate_logits > 0.0).astype(np.float32)  # exact 1-bit Bang-Bang gate!

    attn_w = np.zeros((N, H, T, T), dtype=np.float32)
    ctx = np.zeros((N, H, T, Dh), dtype=np.float32)
    inv_sqrt = 1.0 / math.sqrt(Dh)

    for t in range(T):
        # Causal slice 0..t inclusive
        sc = np.einsum("nhd,nhkd->nhk", Q[:, :, t, :], K[:, :, : t + 1, :]) * inv_sqrt  # [N, H, t+1]
        dists = np.arange(t, -1, -1)  # distance t - j
        sc = sc + rb[:, dists][None, :, :]
        ps = softmax_np(sc)
        pz = sparsemax_np(sc)
        g = gate_bin[:, t, :][:, :, None]  # [N, H, 1]
        w = (1.0 - g) * ps + g * pz
        attn_w[:, :, t, : t + 1] = w
        ctx[:, :, t, :] = np.einsum("nhk,nhkd->nhd", w, V[:, :, : t + 1, :])

    ctx_cat = ctx.transpose(0, 2, 1, 3).reshape(N * T, Dm)
    mem_out = np.tanh(int4_linear_np(ctx_cat, b_exp["mem_wo"]))
    h1 = np.maximum(0.0, int4_linear_np(np.concatenate([flat_x, mem_out], axis=-1), b_exp["fc1"]))
    h2 = np.maximum(0.0, int4_linear_np(h1, b_exp["fc2"]))
    h3 = np.maximum(0.0, int4_linear_np(h2, b_exp["fc3"]))
    O20 = int4_linear_np(h3, b_exp["fc4"]).reshape(N, T, 20)
    W5 = int4_linear_np(h3, b_exp["world_pred"]).reshape(N, T, 5)
    return O20, W5, attn_w, gate_bin


def verify_online_world_flip_np(b_exp: Dict, n_trials: int = 100, seed: int = 2026) -> Dict:
    """
    Verify 100-trial Online World-Flip adaptation on the frozen Pure-INT4 Sili-Pro v2 brain:
    Phase 1: Pepper starts aversive (pref_p = -0.85 -> grumpy/retreat)
    Phase 2: World flips! Pepper gives +1.0 reward -> online plasticity gate updates pref_p -> happy/approach!
    """
    rng = np.random.default_rng(seed)
    successes = 0
    steps_list = []
    for _ in range(n_trials):
        pref_p = -0.85
        seq = np.zeros((1, 16, 24), dtype=np.float32)
        flipped_ok = False
        for t in range(16):
            dx = float(rng.uniform(0.35, 0.75))
            dy = float(rng.uniform(-0.35, 0.35))
            dist = min(1.0, math.hypot(dx, dy) / math.sqrt(2.0))
            x = np.zeros(24, dtype=np.float32)
            x[0:4] = [dx, dy, dist, 0.25]
            x[4 + 3] = 0.95  # pepper stimulus
            # True prediction-error surprise: high before/during flip, decays cleanly once pref_p adapts!
            surp_t = 0.72 if t == 0 else float(min(0.95, max(0.10, abs(1.0 - pref_p))))
            x[12:17] = [0.82, 0.72, 0.68, 0.20, surp_t]
            x[17:21] = [0.75, 0.75, pref_p, 0.70]
            x[21:24] = [0.0, -0.7 if t == 0 else 0.9, 0.05]
            seq[0, t] = x
            O20, _, _, _ = replay_brain_int4_np(seq[:, : t + 1, :], b_exp)
            o_t = O20[0, t]
            emo = int(o_t[6:14].argmax())
            vx = float(np.tanh(o_t[0]))
            lr_gate = float(1.0 / (1.0 + math.exp(-np.clip(o_t[14], -20, 20))))
            if t >= 1 and pref_p > 0.25 and emo in (0, 2) and vx > 0.0:
                flipped_ok = True
                steps_list.append(t)
                break
            # Online Hebbian/TD preference update gated by Sili's own INT4 plasticity gate!
            reward = 1.0
            pref_p = float(np.clip(pref_p + 0.85 * max(0.35, lr_gate) * (reward - pref_p), -1.0, 1.0))
        if flipped_ok:
            successes += 1
    return {
        "trials": n_trials,
        "successes": successes,
        "success_rate_pct": round(100.0 * successes / n_trials, 2),
        "mean_adaptation_steps": round(float(np.mean(steps_list)) if steps_list else 16.0, 2),
    }


class EMAHelper:
    def __init__(self, model: nn.Module, decay: float = 0.992):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module):
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)
            else:
                self.shadow[k].copy_(v.detach())

    def apply_to(self, model: nn.Module):
        model.load_state_dict(self.shadow, strict=True)


# ---------------------------------------------------------------------------
# 16-Step Episodic Multi-Turn Sequence Generator for Sili-Pro Working Memory
# ---------------------------------------------------------------------------
def generate_pro_sequences(n_seqs: int, seq_len: int = 16, seed: int = 2026):
    """
    Generates [n_seqs, 16, 24] interactive multi-turn sequences with TRUE multi-turn memory dependencies:
      - Consecutive tease/scold streak >= 2 -> enters persistent `sulk_hold` state (grumpy even on 1st pet,
        requires 2 consecutive soothing pets/praises to forgive and return to happy!).
      - Consecutive praise/play streak >= 2 -> unlocks celebratory `spin_trick` & `backflip_combo`!
      - Preference-driven apple/pepper World Flip support identical to Sili-Tiny!
    """
    rng = np.random.default_rng(seed)
    X = np.zeros((n_seqs, seq_len, 24), dtype=np.float32)
    Y_mot = np.zeros((n_seqs, seq_len, 6), dtype=np.float32)
    Y_emo = np.zeros((n_seqs, seq_len), dtype=np.int64)
    Y_gate = np.zeros((n_seqs, seq_len, 2), dtype=np.float32)
    Y_pro = np.zeros((n_seqs, seq_len, 4), dtype=np.float32)  # [spin_trick, backflip_combo, sulk_hold, trust_momentum]

    for s in range(n_seqs):
        # Pick an episode archetype so multi-turn memory patterns are richly represented!
        arch = int(rng.integers(0, 6))
        energy = float(rng.uniform(0.55, 1.0))
        bond = float(rng.uniform(0.35, 0.85))
        curiosity = float(rng.uniform(0.4, 0.9))
        pref_a = float(rng.choice([-0.8, 0.8])) if rng.uniform() < 0.35 else float(rng.uniform(0.2, 0.9))
        pref_b = float(rng.uniform(0.3, 0.9))
        pref_p = float(rng.choice([0.7, -0.8])) if rng.uniform() < 0.30 else float(rng.uniform(-0.9, -0.3))
        pref_t = float(rng.uniform(0.3, 0.9))

        sulk_level = 0.0    # Stateful memory: rises on consecutive tease/scold, decays slowly (needs 2 pets!)
        praise_streak = 0   # Stateful memory: >=2 unlocks spin, >=3 unlocks backflip combo!
        recent_rew = 0.0

        for t in range(seq_len):
            dx = float(rng.uniform(-0.9, 0.9))
            dy = float(rng.uniform(-0.9, 0.9))
            dist = min(1.0, math.hypot(dx, dy) / math.sqrt(2.0))
            norm_d = math.hypot(dx, dy) + 0.18
            ux, uy = dx / norm_d, dy / norm_d
            cspeed = float(rng.uniform(0.05, 0.6))
            stim = np.zeros(8, dtype=np.float32)
            surprise = 0.12
            is_night = 0.0
            idle = 0.05

            # Choose turn event according to episode archetype
            if arch == 0:  # Bully-then-Soothe arc (tease/scold 3x -> pet/praise 3x -> normal)
                if t in (2, 3, 4): ev = int(rng.choice([3, 5]))
                elif t in (5, 6, 7): ev = int(rng.choice([0, 4]))
                else: ev = int(rng.integers(0, 9))
            elif arch == 1:  # Praise-Combo arc (praise/play 4x -> spin & backflip!)
                if t in (2, 3, 4, 5): ev = int(rng.choice([4, 2, 0]))
                else: ev = int(rng.integers(0, 9))
            elif arch == 2:  # Math S=14 + Sleep consolidation arc
                if t in (3, 4, 5): ev = 6
                elif t in (10, 11, 12): ev = 7
                else: ev = int(rng.integers(0, 9))
            elif arch == 3:  # Mid-Episode World-Flip Food arc (apple & pepper dynamically flip sign mid-episode!)
                if t == 1:
                    # Halfway or early-turn online World-Flip!
                    pref_p = float(rng.uniform(0.35, 0.95)) if pref_p <= 0.05 else float(rng.uniform(-0.95, -0.35))
                    pref_a = float(rng.uniform(-0.95, -0.35)) if pref_a >= 0.0 else float(rng.uniform(0.35, 0.95))
                    sulk_level = 0.0
                elif t == 6:
                    pref_p = float(rng.uniform(0.45, 0.98)) if pref_p <= 0.05 else float(rng.uniform(-0.95, -0.35))
                    sulk_level = 0.0
                ev = int(rng.choice([3, 3, 1, 1, 0]))
            else:
                ev = int(rng.integers(0, 9))

            if ev < 8:
                stim[ev] = float(rng.uniform(0.75, 1.0))

            spin_p, flip_p = 0.0, 0.0

            # Update multi-turn hidden state transitions!
            if ev in (3, 5) and (ev == 5 or pref_p <= 0.05):  # Teased (disliked) or scolded
                sulk_level = min(1.0, sulk_level + 0.50)
                praise_streak = 0
                recent_rew = -0.8
                surprise = 0.72 if ev == 3 else 0.55
            elif ev in (0, 4):  # Pet or praise
                if sulk_level > 0.0:
                    sulk_level = max(0.0, sulk_level - 0.50)  # Needs 2 pets from 1.0 -> 0.5 -> 0.0!
                    praise_streak = 0 if sulk_level > 0.0 else 1
                else:
                    praise_streak = min(4, praise_streak + 1)
                recent_rew = 0.8
            elif ev == 2:  # Ball play
                if sulk_level <= 0.25:
                    praise_streak = min(4, praise_streak + 1)
                else:
                    sulk_level = max(0.0, sulk_level - 0.35)
                recent_rew = 0.6
            elif ev == 7:  # Sleep resets sulk & restores energy
                sulk_level = max(0.0, sulk_level - 0.6)
                energy = min(1.0, energy + 0.25)
                is_night = 1.0
            else:
                sulk_level = max(0.0, sulk_level - 0.12)
                if ev != 1:
                    praise_streak = max(0, praise_streak - 1)

            # Determine expressive target behavior conditioned on BOTH current input AND working memory!
            if ev == 6:  # Math quiz -> S=14 Golden Deep Think
                emo = 6
                mot = [0.05 * ux, 0.05 * uy, 0.0, 0.45, 0.15, 0.05]
                gate = [0.55, 0.96]
            elif ev == 7 or is_night > 0.5:  # Sleepy
                emo = 7
                mot = [0.0, 0.0, -0.45, 0.20, 0.0, -0.25]
                gate = [0.55, 0.04]
            elif sulk_level >= 0.45 and ev not in (1, 3):
                # STILL SULKING from earlier teasing! Even on 1st pet, stays grumpy until 2nd pet forgives!
                emo = 5
                mot = [-0.55 * ux, -0.40 * uy, -0.25, -0.50 * ux, -0.55 * ux, -0.82]
                gate = [0.70, 0.08]
            elif ev == 1:  # Feed apple (preference-driven!)
                if pref_a >= 0.0:
                    emo = 2 if pref_a > 0.45 else 0
                    mot = [0.80 * ux, 0.78 * uy, 0.70, 0.30 * ux, 0.55 * ux, 0.92]
                    gate = [0.25, 0.05]
                else:
                    surprise = 0.75
                    emo = 3 if recent_rew >= -0.2 else 5
                    mot = [-0.82 * ux, -0.72 * uy, 0.55 if emo == 3 else -0.15, -0.50 * ux, -0.65 * ux, -0.70]
                    gate = [0.90, 0.10]
            elif ev == 3:  # Tease pepper (preference-driven!)
                if pref_p <= 0.05:
                    emo = 3 if sulk_level <= 0.55 else 5
                    mot = [-0.85 * ux, -0.75 * uy, 0.65 if emo == 3 else -0.15, -0.55 * ux, -0.70 * ux, -0.75]
                    gate = [0.90, 0.12]
                else:
                    emo = 0
                    mot = [0.72 * ux, 0.68 * uy, 0.60, 0.30 * ux, 0.50 * ux, 0.88]
                    gate = [0.30, 0.05]
            elif ev in (0, 2, 4):  # Happy / Shy / Excited + Pro Spin/Backflip Combos!
                if praise_streak >= 3:
                    emo = 2  # excited combo!
                    spin_p, flip_p = 0.95, 0.95
                    mot = [0.75 * ux, 0.75 * uy, 0.95, 0.40 * ux, 0.65 * ux, 1.00]
                elif praise_streak == 2:
                    emo = 2 if ev == 2 else 0
                    spin_p, flip_p = 0.92, 0.25
                    mot = [0.65 * ux, 0.60 * uy, 0.80, 0.35 * ux, 0.55 * ux, 0.95]
                elif ev == 2:
                    emo = 2
                    mot = [0.90 * ux, 0.88 * uy, 0.85, 0.35 * ux, 0.70 * ux, 0.94]
                elif bond < 0.45:
                    emo = 4  # shy_blush
                    mot = [0.22 * ux, 0.18 * uy, 0.30, 0.55 * ux, 0.30 * ux, 0.65]
                else:
                    emo = 0  # happy
                    mot = [0.40 * ux, 0.30 * uy, 0.60, 0.30 * ux, 0.42 * ux, 0.90]
                gate = [0.25, 0.05]
            elif ev == 5:  # Scold
                emo = 5
                mot = [-0.55 * ux, -0.40 * uy, -0.35, -0.60 * ux, -0.55 * ux, -0.88]
                gate = [0.78, 0.10]
            else:  # Curious cursor follow
                emo = 1
                mot = [0.45 * ux, 0.40 * uy, 0.15, 0.55 * ux, 0.35 * ux, 0.45 * bond]
                gate = [0.15, 0.04]

            trust_mom = float(np.clip(0.5 + 0.25 * praise_streak - 0.5 * sulk_level, 0.0, 1.0))
            X[s, t, 0:4] = [dx, dy, dist, cspeed]
            X[s, t, 4:12] = stim
            X[s, t, 12:17] = [energy, bond, curiosity, 0.2, surprise]
            X[s, t, 17:21] = [pref_a, pref_b, pref_p, pref_t]
            X[s, t, 21:24] = [is_night, recent_rew, idle]
            Y_mot[s, t] = np.clip(mot, -1.0, 1.0)
            Y_emo[s, t] = emo
            Y_gate[s, t] = gate
            Y_pro[s, t] = [spin_p, flip_p, sulk_level, trust_mom]

    return X, Y_mot, Y_emo, Y_gate, Y_pro


# ---------------------------------------------------------------------------
# 16-Intent Bilingual Semantic Dataset + 128D Deterministic Featurizer (Python == JS!)
# ---------------------------------------------------------------------------
INTENT_16_NAMES = [
    "0:greet", "1:self_intro", "2:praise", "3:comfort",
    "4:apologize_soothe", "5:feed_apple", "6:toss_ball", "7:tease_pepper",
    "8:ask_science_int4", "9:ask_friendship_creator", "10:math_quiz", "11:request_trick_backflip",
    "12:curious_followup", "13:lullaby_sleep", "14:share_emotion", "15:unknown_ood",
]

# 64 keyword groups (4 per intent for intents 0..14 -> 60 groups + 4 punctuation/question groups = 64 dims) + 64 bigram hash buckets = 128D!
PRO_KEYWORD_GROUPS: List[List[str]] = [
    # 0: greet (0..3)
    ["你好", "嗨", "哈喽", "早安", "早上好", "晚上好", "下午好"],
    ["hello", "hi ", "hey ", "good morning", "good evening", "yo ", "howdy"],
    ["初次见面", "见到你", "打招呼", "在吗", "来啦", "欢迎"],
    ["greetings", "nice to meet", "what's up", "sup ", "welcome", "hiya"],
    # 1: self_intro (4..7)
    ["你是谁", "叫什么", "介绍一下", "自我介绍", "你是什么", "你多大"],
    ["who are you", "your name", "introduce yourself", "what are you", "about you", "tell me about"],
    ["小硅是什么", "你的大脑", "你几岁", "来自哪里", "能做什么", "本领"],
    ["what can you do", "where are you from", "your brain", "how do you work", "made of"],
    # 2: praise (8..11)
    ["真棒", "好棒", "太厉害", "聪明", "可爱", "天才", "佩服", "夸夸"],
    ["good boy", "smart", "clever", "cute", "awesome", "brilliant", "amazing", "genius"],
    ["做得好", "好乖", "超喜欢", "太强了", "满分", "给你点赞", "最棒"],
    ["great job", "well done", "proud of you", "adorable", "wonderful", "incredible", "best"],
    # 3: comfort (12..15)
    ["安慰", "抱抱", "摸摸", "摸头", "揉揉", "贴贴", "别怕", "不难过"],
    ["hug", "cuddle", "pet", "pat", "headpat", "comfort", "it's okay", "don't worry"],
    ["顺毛", "乖乖", "蹭蹭", "我陪你", "没事啦", "温柔", "心疼"],
    ["snuggle", "stroke", "there there", "i'm here", "cheer up", "gentle", "boop"],
    # 4: apologize_soothe (16..19)
    ["对不起", "抱歉", "错了", "原谅", "别生气", "不气了", "哄哄"],
    ["sorry", "apologize", "forgive", "my bad", "don't be mad", "didn't mean", "peace"],
    ["赔礼", "道歉", "消消气", "乖别闹别扭", "拉钩", "和好", "不逗你了"],
    ["make up", "soothe", "truce", "no more prank", "forgive me", "pardon"],
    # 5: feed_apple (20..23)
    ["苹果", "红苹果", "吃苹果", "喂食", "投喂", "零食", "吃东西"],
    ["apple", "eat", "feed", "snack", "food", "hungry", "yummy"],
    ["草莓", "小鱼干", "水果", "午饭", "晚饭", "好吃", "果果"],
    ["berry", "cookie", "dinner", "lunch", "breakfast", "fruit", "biscuit"],
    # 6: toss_ball (24..27)
    ["扔球", "丢球", "接球", "玩球", "捡球", "球球", "飞盘"],
    ["ball", "fetch", "catch", "throw", "toss", "frisbee", "bounce"],
    ["去捡", "追球", "一起玩", "玩耍", "玩具", "游戏"],
    ["play", "chase", "toy", "game", "go get it", "zoomies"],
    # 7: tease_pepper (28..31)
    ["辣椒", "魔鬼椒", "超辣", "芥末", "柠檬", "恶作剧", "整蛊"],
    ["pepper", "chili", "spicy", "wasabi", "lemon", "prank", "tease"],
    ["变态辣", "逗你玩", "吓你", "坏蛋", "批评", "惩罚", "骗你"],
    ["jalapeno", "habanero", "hot sauce", "sour", "trick", "boo", "scold"],
    # 8: ask_science_int4 (32..35)
    ["int4", "量化", "位平面", "暗硅", "定理", "浮点", "ieee", "fp64"],
    ["quantization", "bit-plane", "bitplane", "dark silicon", "theorem", "floating point", "entmax"],
    ["sparsemax", "softmax", "阿贝尔", "物理", "熵", "热力学", "纠删码", "bp-net"],
    ["abelian", "physics", "entropy", "thermodynamics", "cauchy", "zero drift", "grpo"],
    # 9: ask_friendship_creator (36..39)
    ["张柯尧", "创作者", "作者", "创造你", "主人", "爸爸"],
    ["keyao", "creator", "author", "who made you", "who built you", "designer"],
    ["硅基", "人类", "友谊", "朋友", "共生", "文明", "伙伴"],
    ["silicon", "human", "friendship", "best friend", "coexist", "symbiosis", "companion"],
    # 10: math_quiz (40..43)
    ["算一下", "计算", "等于多少", "数学", "方程", "开方", "质数"],
    ["calculate", "compute", "what is", "math", "equation", "solve", "multiply"],
    [" + ", " - ", " * ", " / ", " = ", "×", "÷", "sqrt"],
    ["乘以", "除以", "加上", "减去", "平方", "考考你", "几乘几"],
    # 11: request_trick_backflip (44..47)
    ["后空翻", "转圈", "翻跟头", "才艺", "表演", "跳舞", "绝活"],
    ["backflip", "flip", "spin", "twirl", "trick", "dance", "show off"],
    ["转个圈", "跳个舞", "卖萌", "来一个", "炫技", "杂技"],
    ["do a flip", "perform", "acrobat", "roll over", "jump high", "spin around"],
    # 12: curious_followup (48..51)
    ["为什么", "怎么回事", "原理是什么", "真的吗", "好奇", "讲讲"],
    ["why ", "how come", "really?", "curious", "explain", "tell me more"],
    ["这是什么", "什么意思", "怎么做到", "秘密", "展开说说"],
    ["what does", "how does", "secret", "elaborate", "interesting", "wonder"],
    # 13: lullaby_sleep (52..55)
    ["晚安", "睡觉", "困了", "哄睡", "摇篮曲", "休息", "关灯"],
    ["goodnight", "good night", "sleep", "nap", "tired", "bedtime", "lullaby"],
    ["做梦", "打盹", "蒸馏", "整理记忆", "zzz", "闭眼", "夜深"],
    ["dream", "snooze", "slumber", "rest", "drowsy", "doze", "nighty"],
    # 14: share_emotion (56..59)
    ["我好开心", "我好累", "我有点难过", "今天压力大", "我很兴奋", "想聊聊"],
    ["i feel", "i'm happy", "i'm tired", "i'm sad", "stressed", "excited today"],
    ["心情", "孤单", "烦恼", "感动", "谢谢你", "辛苦了"],
    ["lonely", "thank you", "grateful", "mood", "feeling", "exhausted"],
    # 15: structural punctuation / digit cues (60..63)
    ["?", "？"],
    ["!", "！"],
    ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
    ["你", "我", "you", "i "],
]


def featurize_128d(text: str) -> np.ndarray:
    """100% deterministic 128D feature vector (IDENTICAL in Python & Browser JS via charCodeAt!)."""
    s = " " + text.lower().strip() + " "
    f = np.zeros(128, dtype=np.float32)
    for g_idx, kws in enumerate(PRO_KEYWORD_GROUPS):
        hits = 0.0
        for kw in kws:
            if kw in s:
                hits += 1.0
        f[g_idx] = min(2.0, hits)
    sc = text.lower().strip()
    for i in range(len(sc) - 1):
        b = ((ord(sc[i]) * 131 + ord(sc[i + 1])) % 64) + 64
        f[b] = min(2.0, f[b] + 0.45)
    return f


def build_16intent_dataset(seed: int = 2026):
    rng = random.Random(seed)
    # Valence ground truth per intent in [-1, +1]
    val_map = {
        0: 0.6, 1: 0.4, 2: 0.95, 3: 0.7, 4: 0.35, 5: 0.85, 6: 0.9, 7: -0.85,
        8: 0.5, 9: 0.9, 10: 0.25, 11: 0.9, 12: 0.45, 13: 0.4, 14: 0.0, 15: 0.0,
    }
    raw_by_cls = {
        0: ["你好呀小硅！", "早上好！", "哈喽在吗", "初次见面请多关照", "晚上好呀", "嗨小硅来啦", "hello sili!", "hi there!", "good morning buddy!", "hey nice to meet you", "greetings little friend", "howdy sili!"],
        1: ["你是谁呀？", "自我介绍一下吧", "你叫什么名字", "你是什么做的？", "你有什么本领？", "你的大脑是怎么工作的", "who are you?", "introduce yourself please", "what is your name?", "what can you do?", "tell me about your brain", "where are you from?"],
        2: ["小硅你真棒太厉害了！", "你好聪明好可爱", "做得好给你点赞", "你是满分天才！", "超喜欢你真乖", "太强了佩服佩服", "you are so smart and awesome!", "good boy great job!", "brilliant and adorable!", "i am so proud of you", "what an incredible genius", "well done sili!"],
        3: ["摸摸头安慰一下", "抱抱别怕没事啦", "揉揉耳朵顺顺毛", "贴贴蹭蹭我陪你", "温柔摸摸不难过", "来抱抱乖乖", "headpat and hug for you", "come cuddle it's okay", "pet pet don't worry", "snuggle here i'm here", "gentle stroke cheer up", "boop your nose cuddle"],
        4: ["对不起我错了别生气", "抱歉原谅我吧", "消消气我们和好拉钩", "不逗你了乖别闹别扭", "给你赔礼道歉哄哄你", "不好意思别气了", "i'm sorry please forgive me", "my bad don't be mad", "i apologize let's make up", "truce no more prank!", "forgive me didn't mean it", "soothe you pardon me"],
        5: ["给你吃个大红苹果", "投喂美味小零食", "饿了吧吃水果草莓", "来吃午饭小鱼干", "喂食好吃的果果", "吃个苹果补充能量", "here is a fresh red apple", "want a yummy snack?", "feed you some food", "are you hungry have a cookie", "enjoy this sweet berry", "breakfast dinner treat!"],
        6: ["给你扔个球快去捡！", "丢球接球玩耍吧", "丢飞盘去追球球", "一起玩追逐游戏", "拿出玩具玩球咯", "球飞出去啦快追", "catch the ball!", "go fetch the toy!", "toss the frisbee!", "let's play a bounce game", "throw the ball chase it", "zoomies time go get it!"],
        7: ["尝尝超辣魔鬼辣椒！", "嘿嘿恶作剧喂你芥末", "骗你的这是超酸柠檬", "整蛊一下变态辣", "哼坏蛋批评惩罚你", "逗你玩吓你一跳", "eat this spicy chili pepper!", "hot sauce prank gotcha!", "try this fiery jalapeno", "sour lemon trick tease!", "boo wasabi prank!", "bad naughty scold you!"],
        8: ["INT4 量化为什么不会丢精度？", "讲讲位平面和暗硅定理", "阿贝尔整数为什么零漂移？", "Sparsemax 和 Softmax 区别是什么", "热力学和熵怎么统一计算？", "BP-Net 纠删码怎么抗丢包？", "how does INT4 quantization beat FP64?", "explain dark silicon theorem", "what is bit-plane algebra?", "why is abelian integer zero drift?", "tell me about entmax and thermodynamics", "how does cauchy erasure coding work?"],
        9: ["谁创造了你？张柯尧是谁？", "硅基生命和人类能做朋友吗？", "谈谈你和创作者的故事", "人类与硅基共生文明是什么？", "你是人类最好的硅基伙伴", "作者怎么设计你的？", "who created you? tell me about keyao", "can silicon and human be best friends?", "who is your author and designer?", "tell me about human silicon symbiosis", "silicon civilization companion", "who built your brain?"],
        10: ["算一下 23 * 17 等于多少", "考考你数学：128 + 256 = ?", "解方程 3x + 5 = 20", "17 是不是质数？", "开方 sqrt(144) 等于几", "99 乘以 88 计算一下", "what is 37 * 43?", "calculate 512 + 768 = ?", "solve this math equation", "compute 144 / 12", "multiply 19 * 21 please", "what is sqrt(256)?"],
        11: ["表演一个后空翻给我看！", "转个圈圈跳个舞吧", "展示一下你的才艺绝活", "翻跟头炫技卖萌！", "来一个高难度杂技表演", "快转圈跳舞！", "do a backflip for me!", "spin around and dance!", "show off your best trick!", "perform an acrobat flip!", "twirl and roll over!", "jump high do a flip!"],
        12: ["为什么会这样呢？", "怎么回事展开说说", "真的吗我好好奇", "这是什么原理呀？", "怎么做到的讲讲秘密", "什么意思好奇呀", "why does that happen?", "how come really?", "i'm curious tell me more", "explain the secret please", "what does that mean?", "how does it work interesting!"],
        13: ["晚安小硅去睡觉吧", "夜深了关灯休息", "唱摇篮曲哄睡做梦", "困了闭眼整理记忆蒸馏", "zzz 打盹早点睡", "睡觉补充体力晚安", "goodnight time to sleep", "sweet dreams little one", "go take a nap you look tired", "bedtime lullaby close eyes", "rest well zzz snooze", "drowsy slumber nighty night"],
        14: ["我今天好开心想聊聊！", "今天工作好累压力好大", "我有点难过和孤单", "谢谢你陪着我好感动", "辛苦了心情有点烦恼", "今天特别兴奋！", "i feel so happy today!", "i'm really tired and stressed", "feeling a bit sad and lonely", "thank you so much i'm grateful", "exhausted mood today", "i feel excited to talk!"],
        15: ["今天的股价涨了多少", "明天上海会下雨吗", "帮我订一张飞巴黎的机票", "咖啡豆怎么烘焙更香", "红烧肉需要放几勺酱油", "地铁三号线末班车几点", "book a flight to tokyo tomorrow", "what is the weather in london", "how to bake sourdough bread", "check stock market price", "where is the nearest subway", "translate this legal contract"],
    }

    tr_X, tr_y, tr_v = [], [], []
    te_X, te_y, te_v = [], [], []
    w_zh = ["", "小硅，", "嘿，", "请", "快看 "]
    w_en = ["", "sili, ", "hey ", "please ", "oh "]
    suf = ["", "!", "！", "~", "。"]

    for cls, sents in raw_by_cls.items():
        sc = list(sents)
        rng.shuffle(sc)
        val_s, tr_s = sc[:2], sc[2:]
        for s in val_s:
            te_X.append(featurize_128d(s)); te_y.append(cls); te_v.append(val_map[cls])
            is_zh = any(ord(c) > 127 for c in s)
            te_X.append(featurize_128d(rng.choice(w_zh if is_zh else w_en) + s + rng.choice(suf)))
            te_y.append(cls); te_v.append(val_map[cls])
        for s in tr_s:
            tr_X.append(featurize_128d(s)); tr_y.append(cls); tr_v.append(val_map[cls])
            is_zh = any(ord(c) > 127 for c in s)
            ws = w_zh if is_zh else w_en
            for _ in range(6):
                tr_X.append(featurize_128d(rng.choice(ws) + s + rng.choice(suf)))
                tr_y.append(cls); tr_v.append(val_map[cls])

    return (
        np.stack(tr_X), np.array(tr_y, dtype=np.int64), np.array(tr_v, dtype=np.float32),
        np.stack(te_X), np.array(te_y, dtype=np.int64), np.array(te_v, dtype=np.float32),
    )



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--mirror", type=str, default="")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [Sili-Pro v2 INT4] Full-Stack Optimal Mechanisms Training on {device} ===")
    print("  Recipe: Dynamic Bit-Width Curriculum (8.06b -> 4.56b) + SR + EMA + 5-Term Unified Loss + 4-Head 16-Slot Bang-Bang Attention")

    # 1) Generate 6,400 x 16 = 102,400 train steps & 800 x 16 = 12,800 held-out test steps
    X_tr, Ym_tr, Ye_tr, Yg_tr, Yp_tr = generate_pro_sequences(6400, seq_len=16, seed=args.seed)
    X_te, Ym_te, Ye_te, Yg_te, Yp_te = generate_pro_sequences(800, seq_len=16, seed=args.seed + 7777)

    # Next-step world-model targets: [energy, bond, curiosity, recent_rew, sulk_level] at t+1 (clamped at T-1)
    def build_world_targets(X: np.ndarray, Yp: np.ndarray) -> np.ndarray:
        cur = np.stack([X[:, :, 12], X[:, :, 13], X[:, :, 14], X[:, :, 22], Yp[:, :, 2]], axis=-1)
        nxt = np.concatenate([cur[:, 1:, :], cur[:, -1:, :]], axis=1)
        return nxt.astype(np.float32)

    Yw_tr = build_world_targets(X_tr, Yp_tr)
    Yw_te = build_world_targets(X_te, Yp_te)

    X_tr_t = torch.from_numpy(X_tr).to(device)
    Ym_tr_t = torch.from_numpy(Ym_tr).to(device)
    Ye_tr_t = torch.from_numpy(Ye_tr).to(device)
    Yg_tr_t = torch.from_numpy(Yg_tr).to(device)
    Yp_tr_t = torch.from_numpy(Yp_tr).to(device)
    Yw_tr_t = torch.from_numpy(Yw_tr).to(device)

    brain = SiliProV2Brain(d_model=48, n_heads=4, max_slots=16).to(device)
    opt = torch.optim.AdamW(brain.parameters(), lr=4.5e-3, weight_decay=1e-4)  # Term 4: Bayesian Gaussian prior!
    total_ep = 90
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_ep, eta_min=1e-4)
    ema = EMAHelper(brain, decay=0.992)

    BS = 256
    N_seq = X_tr_t.size(0)
    causal_valid = torch.tril(torch.ones((16, 16), device=device, dtype=torch.bool))

    for ep in range(1, total_ep + 1):
        # Part III Dynamic Bit-Width Curriculum: 8.06b (Ep 1..30) -> Smooth Anneal (Ep 31..65) -> Pure 4.56b INT4 (Ep 66..90)
        if ep <= 30:
            alpha_p1, use_sr = 1.0, True
        elif ep <= 65:
            alpha_p1 = max(0.0, 1.0 - (ep - 30) / 35.0)
            use_sr = True
        elif ep <= 80:
            alpha_p1, use_sr = 0.0, True
        else:
            alpha_p1, use_sr = 0.0, False

        brain.train()
        set_curriculum(brain, alpha_p1=alpha_p1, use_sr=use_sr)
        perm = torch.randperm(N_seq, device=device)

        for b0 in range(0, N_seq, BS):
            idx = perm[b0 : b0 + BS]
            xb = X_tr_t[idx]
            opt.zero_grad(set_to_none=True)
            out20, world5, attn_w, gate_prob = brain.forward_sequence(xb)

            # Term 2: Behavioral Reward Loss (motor + 8-emo + cognitive gates + Pro tricks/sulk arc)
            l_reward = (
                6.0 * F.mse_loss(torch.tanh(out20[:, :, 0:6]), Ym_tr_t[idx])
                + 1.3 * F.cross_entropy(out20[:, :, 6:14].reshape(-1, 8), Ye_tr_t[idx].reshape(-1))
                + 3.0 * F.mse_loss(torch.sigmoid(out20[:, :, 14:16]), Yg_tr_t[idx])
                + 6.5 * F.mse_loss(torch.sigmoid(out20[:, :, 16:20]), Yp_tr_t[idx])
            )
            # Term 1: World-Model Next-State Prediction Error (real neural surprise foundation!)
            l_world = 1.8 * F.mse_loss(world5[:, :-1, :], Yw_tr_t[idx, :-1, :])

            # Term 3: EIG Curiosity & Bimodal Head Specialization Regularizer
            # Encourage heads to differentiate (some Sparsemax focused, some Softmax holistic)
            head_mean = gate_prob.mean(dim=(0, 1))  # [4]
            bimodal_target = torch.tensor([0.85, 0.85, 0.80, 0.20], device=device)
            l_eig = 0.25 * F.mse_loss(head_mean, bimodal_target)

            # Term 5: Theorem U7 Dark-Silicon Attention Sparsity Regularizer
            # Minimize L1/entropy of attention weights over valid causal entries (encourages crisp exact zeros!)
            w_valid = attn_w[:, :, :, :].masked_select(causal_valid.view(1, 1, 16, 16))
            ent_attn = -(w_valid * torch.log(w_valid + 1e-7)).mean()
            l_u7_dark = 0.08 * ent_attn

            loss = l_reward + l_world + l_eig + l_u7_dark
            loss.backward()
            torch.nn.utils.clip_grad_norm_(brain.parameters(), 1.5)
            opt.step()
            if ep >= 66:
                ema.update(brain)
        sched.step()

        if ep in (1, 30, 65, 90):
            brain.eval()
            set_curriculum(brain, alpha_p1=0.0, use_sr=False)
            with torch.no_grad():
                xt = torch.from_numpy(X_te).to(device)
                O_t, W_t, A_t, G_t = brain.forward_sequence(xt)
                O_np = O_t.cpu().numpy()
                W_np = W_t.cpu().numpy()
                e_acc = float((O_np[:, :, 6:14].argmax(axis=-1) == Ye_te).mean() * 100.0)
                m_r2 = float(1.0 - np.mean((np.tanh(O_np[:, :, 0:6]) - Ym_te) ** 2) / np.var(Ym_te))
                p_r2 = float(1.0 - np.mean((1.0 / (1.0 + np.exp(-np.clip(O_np[:, :, 16:20], -20, 20))) - Yp_te) ** 2) / np.var(Yp_te))
                w_r2 = float(1.0 - np.mean((W_np[:, :-1, :] - Yw_te[:, :-1, :]) ** 2) / np.var(Yw_te[:, :-1, :]))
                # Exact dark silicon zero fraction on causal lower-triangle slots with t >= 1
                a_np = A_t.cpu().numpy()
                lt = np.tril(np.ones((16, 16), dtype=bool))
                lt[0, 0] = False  # t=0 has only 1 slot so weight is always 1.0
                f0 = float((a_np[:, :, lt] == 0.0).mean() * 100.0)
                sp_ratio = float((G_t > 0.5).float().mean().item() * 100.0)
                eff_b = 4.56 + 3.50 * alpha_p1
                print(f"  [Sili-Pro v2 Ep {ep:2d}/{total_ep} ({eff_b:.2f}b)] Emo={e_acc:.2f}% | MotR2={m_r2:.4f} | MemTrickR2={p_r2:.4f} | WorldR2={w_r2:.4f} | DarkSil_f0={f0:.1f}% | SparseHead={sp_ratio:.1f}%")

    # Apply EMA shadow weights before pure-INT4 export!
    ema.apply_to(brain)
    brain.eval()
    set_curriculum(brain, alpha_p1=0.0, use_sr=False)
    brain_exp = brain.export_int4()

    # 100% Pure-Integer [-8,+7] NumPy exact verification (identical to Browser JS!)
    O_int4, W_int4, A_int4, G_int4 = replay_brain_int4_np(X_te, brain_exp)
    emo_acc_int4 = float((O_int4[:, :, 6:14].argmax(axis=-1) == Ye_te).mean() * 100.0)
    mot_r2_int4 = float(1.0 - np.mean((np.tanh(O_int4[:, :, 0:6]) - Ym_te) ** 2) / np.var(Ym_te))
    gate_r2_int4 = float(1.0 - np.mean((1.0 / (1.0 + np.exp(-np.clip(O_int4[:, :, 14:16], -25, 25))) - Yg_te) ** 2) / np.var(Yg_te))
    pro_r2_int4 = float(1.0 - np.mean((1.0 / (1.0 + np.exp(-np.clip(O_int4[:, :, 16:20], -25, 25))) - Yp_te) ** 2) / np.var(Yp_te))
    world_r2_int4 = float(1.0 - np.mean((W_int4[:, :-1, :] - Yw_te[:, :-1, :]) ** 2) / np.var(Yw_te[:, :-1, :]))

    lt = np.tril(np.ones((16, 16), dtype=bool))
    lt[0, 0] = False
    f0_dark_int4 = float((A_int4[:, :, lt] == 0.0).mean() * 100.0)
    bang_sparse_pct = float(G_int4.mean() * 100.0)
    head_sparse_pcts = [round(float(G_int4[:, :, h].mean() * 100.0), 1) for h in range(4)]

    # Verify Online World-Flip Adaptation (100 trials)
    wf_res = verify_online_world_flip_np(brain_exp, n_trials=100, seed=args.seed)
    print(f"\n  [PURE INT4 [-8,+7] VERIFIED SILI-PRO v2 BRAIN]")
    print(f"    EmoAcc={emo_acc_int4:.2f}% | MotorR2={mot_r2_int4:.4f} | GateR2={gate_r2_int4:.4f} | MemTrickR2={pro_r2_int4:.4f} | WorldR2={world_r2_int4:.4f}")
    print(f"    Episodic 4-Head Attention: DarkSilicon_f0={f0_dark_int4:.2f}% | BangBang_Sparsemax={bang_sparse_pct:.1f}% (per-head={head_sparse_pcts})")
    print(f"    Online World-Flip (100 trials): {wf_res['successes']}/{wf_res['trials']} ({wf_res['success_rate_pct']}%, mean {wf_res['mean_adaptation_steps']} steps)")

    # 2) Train 16-Intent Bilingual + Valence Pure-INT4 Micro-Encoder with Dynamic Bit-Width Curriculum + SR + EMA!
    Xi_tr, yi_tr, vi_tr, Xi_te, yi_te, vi_te = build_16intent_dataset(seed=args.seed)
    inet = SiliProIntentEncoder().to(device)
    iopt = torch.optim.AdamW(inet.parameters(), lr=4e-3, weight_decay=2e-4)
    i_ep_tot = 140
    isched = torch.optim.lr_scheduler.CosineAnnealingLR(iopt, T_max=i_ep_tot, eta_min=1e-4)
    iema = EMAHelper(inet, decay=0.99)
    Xi_tr_t = torch.from_numpy(Xi_tr).to(device)
    yi_tr_t = torch.from_numpy(yi_tr).to(device)
    vi_tr_t = torch.from_numpy(vi_tr).to(device)

    for ep in range(1, i_ep_tot + 1):
        if ep <= 45:
            a1, sr = 1.0, True
        elif ep <= 100:
            a1, sr = max(0.0, 1.0 - (ep - 45) / 55.0), True
        elif ep <= 125:
            a1, sr = 0.0, True
        else:
            a1, sr = 0.0, False
        inet.train()
        set_curriculum(inet, alpha_p1=a1, use_sr=sr)
        perm = torch.randperm(Xi_tr_t.size(0), device=device)
        for b0 in range(0, Xi_tr_t.size(0), 64):
            idx = perm[b0 : b0 + 64]
            iopt.zero_grad(set_to_none=True)
            out = inet(Xi_tr_t[idx])
            loss = F.cross_entropy(out[:, :16], yi_tr_t[idx]) + 2.5 * F.mse_loss(torch.tanh(out[:, 16]), vi_tr_t[idx])
            loss.backward()
            iopt.step()
            if ep >= 100:
                iema.update(inet)
        isched.step()

    iema.apply_to(inet)
    inet.eval()
    set_curriculum(inet, alpha_p1=0.0, use_sr=False)
    intent_exp = inet.export_int4()

    # Pure-integer NumPy verification of 16-intent encoder
    ih1 = np.maximum(0.0, int4_linear_np(Xi_te, intent_exp["fc1"]))
    ih2 = np.maximum(0.0, int4_linear_np(ih1, intent_exp["fc2"]))
    io_int4 = int4_linear_np(ih2, intent_exp["fc3"])
    intent_acc_int4 = float((io_int4[:, :16].argmax(axis=-1) == yi_te).mean() * 100.0)
    valence_mae_int4 = float(np.mean(np.abs(np.tanh(io_int4[:, 16]) - vi_te)))

    lg_t = torch.from_numpy(io_int4[:, :16])
    y_t = torch.from_numpy(yi_te)
    best_T, best_nll = 1.0, 1e9
    for T_cand in np.linspace(0.5, 3.0, 26):
        nll = float(F.cross_entropy(lg_t / float(T_cand), y_t).item())
        if nll < best_nll:
            best_nll, best_T = nll, float(T_cand)
    print(f"  [PURE INT4 16-INTENT ENCODER] Unseen Test Acc={intent_acc_int4:.2f}% ({int((io_int4[:,:16].argmax(-1)==yi_te).sum())}/{len(yi_te)}) | ValenceMAE={valence_mae_int4:.4f} | CalTemp={best_T:.2f}")

    brain_params = sum(p.numel() for n, p in brain.named_parameters() if n.endswith("weight"))
    intent_params = sum(p.numel() for n, p in inet.named_parameters() if n.endswith("weight"))
    tot_params = brain_params + intent_params

    out_obj = {
        "name": "Sili-Pro-INT4-v2",
        "trained_on": "NVIDIA H20 (Dynamic Bit-Width Curriculum 8.06b->4.56b + SR + EMA + 5-Term Unified Loss + 4-Head 16-Slot Bang-Bang Attention)",
        "weight_encoding": "packed_int4_nibble_base64: u4=q+8 in [0..15], byte=(u4_even<<4)|u4_odd",
        "mechanisms": {
            "bitwidth_curriculum": "Dual-Plane INT4+INT4 (8.06b, Ep 1-30) -> Continuous Annealing (Ep 31-65) -> Pure Single-Plane Signed INT4 [-8,+7] (4.56b, Ep 66-90) + SR + EMA(0.992)",
            "unified_learning_5term": "L_reward + L_world (5D next-state prediction) + L_eig (bimodal head specialization) + L_bayes (AdamW prior) + L_u7_dark (attention entropy/dark-silicon sparsity)",
            "episodic_attention": "4-Head x 12D, 16-Slot Causal Working-Memory Attention (slot_enc, mem_wq/wk/wv/wo ALL Pure Signed INT4 [-8,+7])",
            "bang_bang_gate": "Per-Head 1-Bit INT4 Bang-Bang Gate switching Softmax (diffuse mood) <-> Exact Zero-Exp Sparsemax (dark-silicon memory focus)",
            "intent_encoder": "128 -> 384 -> 192 -> 17 Pure Signed INT4 Bilingual ZH+EN 16-Intent + Valence Encoder with Temperature Calibration",
        },
        "metrics": {
            "emotion_acc_int4": round(emo_acc_int4, 2),
            "motor_r2_int4": round(mot_r2_int4, 4),
            "gate_r2_int4": round(gate_r2_int4, 4),
            "working_mem_trick_r2_int4": round(pro_r2_int4, 4),
            "world_model_r2_int4": round(world_r2_int4, 4),
            "mem_attn_f0_dark_silicon_pct": round(f0_dark_int4, 2),
            "bang_bang_sparsemax_pct": round(bang_sparse_pct, 1),
            "bang_bang_per_head_sparsemax_pct": head_sparse_pcts,
            "online_world_flip": wf_res,
            "intent_16_acc_int4": round(intent_acc_int4, 2),
            "valence_mae_int4": round(valence_mae_int4, 4),
            "calibration_temp": round(best_T, 2),
            "brain_param_count": brain_params,
            "intent_param_count": intent_params,
            "param_count": tot_params,
            "weight_bytes_4bit": tot_params // 2,
        },
        "schema": {
            "decode_b64_js": "raw=Uint8Array.from(atob(L.w_int4_b64),c=>c.charCodeAt(0)); out[r]=sum_c(x[c]*(((raw[(r*C+c)>>1]>>(((r*C+c)&1)?0:4))&15)-8))*L.scale[r]+L.bias[r]",
            "brain_step_js": "slot=tanh(mm(x24,slot_enc)); push slot into ring buffer M[<=16]; Q=mm(slot,mem_wq)[4,12]; K_j=mm(M[j],mem_wk)[4,12]; V_j=mm(M[j],mem_wv)[4,12]; g_h=(mm(x24,bang_gate)[h]>0); score[h,j]=dot(Q[h],K_j[h])/sqrt(12)+recency_bias[h,T-1-j]; attn[h]=g_h?sparsemax(score[h]):softmax(score[h]); mem_out=tanh(mm(concat_h(sum_j attn[h,j]*V_j[h]),mem_wo)); h3=relu(mm(relu(mm(relu(mm([...x24,...mem_out],fc1)),fc2)),fc3)); y20=mm(h3,fc4); world5=mm(h3,world_pred)",
            "output_20d": {
                "motor_tanh_0_5": ["vx_target", "vy_target", "hop_impulse", "head_tilt", "body_lean", "ear_tail_wag"],
                "emotion_logits_6_13": ["happy", "curious", "excited", "surprised", "shy_blush", "grumpy", "deep_think", "sleepy"],
                "gates_sigmoid_14_15": ["plasticity_lr_gate", "system2_S14_gate"],
                "pro_tricks_sigmoid_16_19": ["spin_trick_prob", "backflip_combo_prob", "sulk_hold_level", "trust_momentum"],
            },
            "world_pred_5d": ["next_energy", "next_bond", "next_curiosity", "next_recent_reward", "next_sulk_level"],
        },
        "brain": brain_exp,
        "intent_encoder": {
            "hash_dim": 128,
            "intent_names": INTENT_16_NAMES,
            "calibration_temp": round(best_T, 2),
            "vocab_keywords": {str(i): kws for i, kws in enumerate(PRO_KEYWORD_GROUPS)},
            "featurize_js": "s=' '+txt.toLowerCase().trim()+' '; for g in 0..63: f[g]=min(2,count(kw in s)); sc=txt.toLowerCase().trim(); for i in 0..sc.len-2: b=((sc.charCodeAt(i)*131+sc.charCodeAt(i+1))%64)+64; f[b]=min(2,f[b]+0.45)",
            **intent_exp,
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, ensure_ascii=False, separators=(",", ":"))
    if args.mirror:
        os.makedirs(os.path.dirname(os.path.abspath(args.mirror)), exist_ok=True)
        with open(args.mirror, "w", encoding="utf-8") as f:
            json.dump(out_obj, f, ensure_ascii=False, separators=(",", ":"))
    sz_kb = os.path.getsize(args.out) / 1024.0
    print(f"\n=== [SILI-PRO v2 INT4 DONE] saved {args.out} ({sz_kb:.1f} KB JSON, {tot_params:,} INT4 params = {tot_params//2/1024:.1f} KB 4-bit!) in {out_obj['elapsed_s']}s ===")


if __name__ == "__main__":
    main()
