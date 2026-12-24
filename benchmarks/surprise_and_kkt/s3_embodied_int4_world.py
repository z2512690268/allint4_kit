"""
[Exp-S3] Pure Signed INT4 Embodied Agent in GPU Physics World (B=256 parallel worlds)
100% Pure Signed INT4 ([-7,7] + E5M3 scale STE) across ALL layers (World Predictor + Homeostatic Critic + Policy):
  1) World Predictor Head  : (o_t, a_t) -> (o_hat_{t+1}, r_hat_t) => real physical surprise S_t = ||o_{t+1}-o_hat||^2 + 3*(r-r_hat)^2
  2) Homeostatic Critic    : o_t -> V(o_t)
  3) Homeostatic Policy    : o_t -> Gaussian mean mu(o_t) in [-1,1]^2 (trained via On-Policy Advantage Policy Gradient on REAL physics outcomes — ZERO hallucinated model exploitation!)

Phase 1 (Epochs 1..200): Normal physics (Green = Energy Charger, Red = High-Temp Hazard, Yellow = Moving Target)
Mid-Life World Shift (Epochs 201..350): Charger <-> Hazard visual colors COMPLETELY SWAPPED!
"""
import os, sys, json, math, time, copy, argparse
import torch
import torch.nn as nn
import torch.nn.functional as F

def quant_scale_e5m3(s: torch.Tensor) -> torch.Tensor:
    t_max = s.amax().clamp(min=1e-30)
    r = (s / t_max).clamp(min=2.0 ** -31, max=1.0)
    mant, exp = torch.frexp(r)
    mant_q = torch.round(mant * 16.0) * (1.0 / 16.0)
    return (torch.ldexp(mant_q, exp) * t_max).clamp(min=1e-30)

def int4_sym_ste(x: torch.Tensor, g: int = 32, sr: bool = False) -> torch.Tensor:
    orig = x.shape
    K = orig[-1]
    pad = (g - (K % g)) % g
    xb = F.pad(x, (0, pad)) if pad else x
    blk = xb.reshape(-1, g)
    amax = blk.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    s = quant_scale_e5m3(amax * (1.0 / 7.0))
    y = (blk / s).clamp(-7.0, 7.0)
    if sr:
        lo = torch.floor(y)
        q = (lo + (torch.rand_like(y) < (y - lo)).to(y.dtype)).clamp(-7.0, 7.0)
    else:
        q = torch.round(y).clamp(-7.0, 7.0)
    out = (q * s).reshape(*orig[:-1], K + pad)
    out = out[..., :K] if pad else out
    return x + (out - x).detach()

class PureINT4Linear(nn.Module):
    def __init__(self, in_f: int, out_f: int, g: int = 32):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        self.bias = nn.Parameter(torch.zeros(out_f))
        self.g = g
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xq = int4_sym_ste(x, self.g, sr=False)
        wq = int4_sym_ste(self.weight, self.g, sr=False)
        y = F.linear(xq, wq, self.bias)
        if y.requires_grad and y.shape[-1] >= 8:
            y.register_hook(lambda grad: int4_sym_ste(grad, min(self.g, grad.shape[-1]), sr=True))
        return y

class EmbodiedINT4Brain(nn.Module):
    def __init__(self, obs_dim: int = 32, act_dim: int = 2, hid: int = 128):
        super().__init__()
        self.w_fc1 = PureINT4Linear(obs_dim + act_dim, hid, g=32)
        self.w_fc2 = PureINT4Linear(hid, hid, g=32)
        self.w_obs = PureINT4Linear(hid, obs_dim, g=32)
        self.w_rew = PureINT4Linear(hid, 1, g=32)

        self.v_fc1 = PureINT4Linear(obs_dim, hid, g=32)
        self.v_fc2 = PureINT4Linear(hid, hid, g=32)
        self.v_out = PureINT4Linear(hid, 1, g=32)

        self.p_fc1 = PureINT4Linear(obs_dim, hid, g=32)
        self.p_fc2 = PureINT4Linear(hid, hid, g=32)
        self.p_out = PureINT4Linear(hid, act_dim, g=32)

    def predict_world(self, obs: torch.Tensor, act: torch.Tensor):
        h = F.silu(self.w_fc1(torch.cat([obs, act], dim=-1)))
        h = F.silu(self.w_fc2(h))
        return obs + 0.5 * torch.tanh(self.w_obs(h)), self.w_rew(h).squeeze(-1)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.v_fc1(obs))
        h = F.silu(self.v_fc2(h))
        return self.v_out(h).squeeze(-1)

    def act_mean(self, obs: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.p_fc1(obs))
        h = F.silu(self.p_fc2(h))
        return torch.tanh(self.p_out(h))

class GPUPhysicsWorld:
    def __init__(self, B: int = 256, device: str = "cuda"):
        self.B = B
        self.device = torch.device(device)
        self.ray_angles = torch.linspace(0.0, 2.0 * math.pi, 9, device=self.device)[:-1]
        self.r_obj = 0.27
        self.r_tgt = 0.19

    def reset(self, seed_gen: torch.Generator):
        B, dev = self.B, self.device
        self.pos = (torch.rand((B, 2), generator=seed_gen, device=dev) * 0.5 - 0.25)
        self.vel = torch.zeros((B, 2), device=dev)
        self.theta = torch.zeros((B,), device=dev)
        self.battery = torch.full((B,), 0.72, device=dev)
        self.temp = torch.full((B,), 0.14, device=dev)
        self.alive = torch.ones((B,), dtype=torch.bool, device=dev)

        quads = torch.tensor([[-0.50, -0.50], [0.50, 0.50], [-0.50, 0.50], [0.50, -0.50]], device=dev)
        perm = torch.argsort(torch.rand((B, 4), generator=seed_gen, device=dev), dim=-1)
        q_sel = quads[perm] + (torch.rand((B, 4, 2), generator=seed_gen, device=dev) * 0.22 - 0.11)
        self.chargers = q_sel[:, :2, :].clamp(-0.74, 0.74)
        self.hazards = q_sel[:, 2:4, :].clamp(-0.74, 0.74)
        self.target = (torch.rand((B, 1, 2), generator=seed_gen, device=dev) * 1.1 - 0.55)
        t_ang = torch.rand((B, 1), generator=seed_gen, device=dev) * (2.0 * math.pi)
        self.target_vel = torch.stack([torch.cos(t_ang), torch.sin(t_ang)], dim=-1) * 0.035

    def observe(self, color_swapped: bool = False) -> torch.Tensor:
        B, dev = self.B, self.device
        ang = self.theta.unsqueeze(1) + self.ray_angles.unsqueeze(0)
        dx, dy = torch.cos(ang), torch.sin(ang)
        dirs = torch.stack([dx, dy], dim=-1)
        px, py = self.pos[:, 0:1], self.pos[:, 1:2]
        eps = 1e-6
        tx_pos = torch.where(dx > eps, (1.0 - px) / dx.clamp(min=eps), torch.full_like(dx, 4.0))
        tx_neg = torch.where(dx < -eps, (-1.0 - px) / dx.clamp(max=-eps), torch.full_like(dx, 4.0))
        ty_pos = torch.where(dy > eps, (1.0 - py) / dy.clamp(min=eps), torch.full_like(dy, 4.0))
        ty_neg = torch.where(dy < -eps, (-1.0 - py) / dy.clamp(max=-eps), torch.full_like(dy, 4.0))
        best_t = torch.minimum(torch.minimum(tx_pos, tx_neg), torch.minimum(ty_pos, ty_neg)).clamp(0.0, 2.83)
        best_r = torch.full_like(best_t, 0.15)
        best_g = torch.full_like(best_t, 0.15)

        objs = torch.cat([self.chargers, self.hazards, self.target], dim=1)
        radii = torch.tensor([self.r_obj, self.r_obj, self.r_obj, self.r_obj, self.r_tgt], device=dev).view(1, 1, 5)
        if not color_swapped:
            col_r = torch.tensor([0.0, 0.0, 1.0, 1.0, 0.85], device=dev).view(1, 1, 5)
            col_g = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.85], device=dev).view(1, 1, 5)
        else:
            col_r = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.85], device=dev).view(1, 1, 5)
            col_g = torch.tensor([0.0, 0.0, 1.0, 1.0, 0.85], device=dev).view(1, 1, 5)

        oc = objs.unsqueeze(1) - self.pos.unsqueeze(1).unsqueeze(2)
        proj = (oc * dirs.unsqueeze(2)).sum(dim=-1)
        oc_sq = (oc * oc).sum(dim=-1)
        disc = proj * proj - (oc_sq - radii * radii)
        hit = (disc > 0.0) & (proj > 0.0)
        t_hit = torch.where(hit, (proj - torch.sqrt(disc.clamp(min=1e-9))).clamp(min=0.0), torch.full_like(proj, 9.0))
        t_hit = torch.where(oc_sq <= (radii * radii), torch.zeros_like(t_hit), t_hit)

        min_obj_t, min_obj_idx = t_hit.min(dim=-1)
        use_obj = min_obj_t < best_t
        best_t = torch.where(use_obj, min_obj_t, best_t)
        cr_hit = col_r.expand(B, 8, 5).gather(-1, min_obj_idx.unsqueeze(-1)).squeeze(-1)
        cg_hit = col_g.expand(B, 8, 5).gather(-1, min_obj_idx.unsqueeze(-1)).squeeze(-1)
        best_r = torch.where(use_obj, cr_hit, best_r)
        best_g = torch.where(use_obj, cg_hit, best_g)

        prox = (1.0 - best_t / 2.0).clamp(0.0, 1.0)
        rays = torch.stack([prox, best_r, best_g], dim=-1).reshape(B, 24)
        wall_prox = (1.0 - (1.0 - self.pos.abs().amax(dim=-1))).clamp(0.0, 1.0)
        speed = self.vel.norm(dim=-1)
        imu = torch.stack([self.vel[:, 0] * 3.0, self.vel[:, 1] * 3.0, torch.cos(self.theta), torch.sin(self.theta), wall_prox, speed * 3.0], dim=-1)
        intero = torch.stack([self.battery, self.temp], dim=-1)
        return torch.cat([rays, imu, intero], dim=-1)

    def step(self, act: torch.Tensor, color_swapped: bool = False):
        acc = act.clamp(-1.0, 1.0)
        alive_f = self.alive.float().unsqueeze(-1)
        self.vel = (0.60 * self.vel + 0.16 * acc) * alive_f
        new_pos = self.pos + self.vel
        wall_hit = (new_pos.abs() > 0.95).any(dim=-1) & self.alive
        self.pos = new_pos.clamp(-0.95, 0.95)
        self.vel = torch.where(new_pos.abs() > 0.95, -0.35 * self.vel, self.vel)

        self.target = self.target + self.target_vel
        oob = self.target.abs() > 0.80
        self.target_vel = torch.where(oob, -self.target_vel, self.target_vel)
        self.target = self.target.clamp(-0.80, 0.80)

        d_chg = (self.pos.unsqueeze(1) - self.chargers).norm(dim=-1).min(dim=-1).values
        d_haz = (self.pos.unsqueeze(1) - self.hazards).norm(dim=-1).min(dim=-1).values
        d_tgt = (self.pos.unsqueeze(1) - self.target).norm(dim=-1).min(dim=-1).values

        in_chg = (d_chg < self.r_obj) & self.alive
        in_haz = (d_haz < self.r_obj) & self.alive
        in_tgt = (d_tgt < self.r_tgt) & self.alive

        # Passive drain -0.024/step * 36 = -0.864 > initial 0.72 -> MUST find charger to survive!
        d_bat = -0.024 + 0.24 * in_chg.float() + 0.18 * in_tgt.float() - 0.12 * in_haz.float() - 0.02 * wall_hit.float()
        d_tmp = -0.055 + 0.005 * (acc * acc).sum(dim=-1) + 0.34 * in_haz.float()

        prev_alive = self.alive.clone()
        self.battery = torch.where(self.alive, (self.battery + d_bat).clamp(0.0, 1.0), self.battery)
        self.temp = torch.where(self.alive, (self.temp + d_tmp).clamp(0.0, 1.0), self.temp)
        died_now = prev_alive & ((self.battery <= 0.02) | (self.temp >= 0.95))
        self.alive = self.alive & (~died_now)

        # Pure interoceptive survival reward (NO color knowledge!)
        rew = (
            1.6 * in_chg.float()
            + 0.9 * in_tgt.float()
            - 2.2 * in_haz.float()
            - 0.20 * wall_hit.float()
            - 2.0 * died_now.float()
            + 0.25 * self.battery * prev_alive.float()
            - 0.45 * F.relu(self.temp - 0.22) * prev_alive.float()
        )
        obs_next = self.observe(color_swapped=color_swapped)
        return obs_next, rew, in_haz.float(), in_chg.float(), prev_alive.float()


def run_arm(arm_name: str, init_state: dict, device: str = "cuda", epochs: int = 350, shift_epoch: int = 201, B: int = 256, steps_per_ep: int = 36):
    t0 = time.time()
    torch.manual_seed(42)
    gen = torch.Generator(device=device)
    gen.manual_seed(2026)

    world = GPUPhysicsWorld(B=B, device=device)
    brain = EmbodiedINT4Brain().to(device)
    brain.load_state_dict(copy.deepcopy(init_state))

    w_params = list(brain.w_fc1.parameters()) + list(brain.w_fc2.parameters()) + list(brain.w_obs.parameters()) + list(brain.w_rew.parameters())
    v_params = list(brain.v_fc1.parameters()) + list(brain.v_fc2.parameters()) + list(brain.v_out.parameters())
    p_params = list(brain.p_fc1.parameters()) + list(brain.p_fc2.parameters()) + list(brain.p_out.parameters())

    opt_w = torch.optim.Adam(w_params, lr=5.0e-3)
    opt_v = torch.optim.Adam(v_params, lr=5.0e-3)
    opt_p = torch.optim.Adam(p_params, lr=1.8e-3)

    # Hippocampal Surprise Buffer for Sleep Replay
    buf_cap = 3072
    buf_o = torch.zeros((buf_cap, 32), device=device)
    buf_a = torch.zeros((buf_cap, 2), device=device)
    buf_o2 = torch.zeros((buf_cap, 32), device=device)
    buf_r = torch.zeros((buf_cap,), device=device)
    buf_ret = torch.zeros((buf_cap,), device=device)
    buf_adv = torch.zeros((buf_cap,), device=device)
    buf_oldlp = torch.zeros((buf_cap,), device=device)
    buf_s = torch.zeros((buf_cap,), device=device)
    buf_n = 0

    gamma = 0.93
    sigma = 0.35
    surprise_ema = 0.30
    history = []
    total_transitions = 0
    total_updated_transitions = 0
    total_sleep_transitions = 0

    def grad_update_batch(bo, ba, bo2, br, bret, badv, boldlp):
        # 1) World Predictor (Pure INT4)
        opt_w.zero_grad(set_to_none=True)
        po2, pr = brain.predict_world(bo, ba)
        loss_w = (po2 - bo2).pow(2).mean() + 2.0 * (pr - br).pow(2).mean()
        loss_w.backward()
        torch.nn.utils.clip_grad_norm_(w_params, 1.0)
        opt_w.step()

        # 2) Homeostatic Critic (Pure INT4)
        opt_v.zero_grad(set_to_none=True)
        loss_v = (brain.value(bo) - bret).pow(2).mean()
        loss_v.backward()
        torch.nn.utils.clip_grad_norm_(v_params, 1.0)
        opt_v.step()

        # 3) PPO-Clipped Advantage Policy Gradient (Pure INT4): rock-solid stability without overshoot!
        opt_p.zero_grad(set_to_none=True)
        mu = brain.act_mean(bo)
        logp = -0.5 * ((ba - mu) / sigma).pow(2).sum(dim=-1)
        ratio = torch.exp((logp - boldlp).clamp(-4.0, 4.0))
        adv_n = (badv - badv.mean()) / (badv.std() + 1e-6)
        surr1 = ratio * adv_n
        surr2 = torch.clamp(ratio, 0.80, 1.20) * adv_n
        loss_p = -torch.minimum(surr1, surr2).mean()
        loss_p.backward()
        torch.nn.utils.clip_grad_norm_(p_params, 0.5)
        opt_p.step()

    for ep in range(1, epochs + 1):
        shifted = (ep >= shift_epoch)
        world.reset(gen)
        obs = world.observe(color_swapped=shifted)

        ep_obs, ep_act, ep_obs2, ep_rew, ep_surp, ep_alive = [], [], [], [], [], []
        ep_burns = 0.0
        ep_charges = 0.0

        for st in range(steps_per_ep):
            with torch.no_grad():
                mu = brain.act_mean(obs)
                act = (mu + torch.randn_like(mu) * sigma).clamp(-1.0, 1.0)
                obs_pred, rew_pred = brain.predict_world(obs, act)

            obs_next, rew, burned, charged, was_alive = world.step(act, color_swapped=shifted)
            ep_burns += float(burned.mean().item())
            ep_charges += float(charged.mean().item())

            with torch.no_grad():
                surp = (obs_next - obs_pred).pow(2).mean(dim=-1) + 3.0 * (rew - rew_pred).pow(2)

            ep_obs.append(obs)
            ep_act.append(act)
            ep_obs2.append(obs_next)
            ep_rew.append(rew)
            ep_surp.append(surp)
            ep_alive.append(was_alive)
            obs = obs_next

        # Discounted returns & advantages
        ep_ret = [None] * steps_per_ep
        running_r = torch.zeros(B, device=device)
        for st in range(steps_per_ep - 1, -1, -1):
            running_r = ep_rew[st] + gamma * running_r * ep_alive[st]
            ep_ret[st] = running_r

        O = torch.cat(ep_obs, dim=0)
        A = torch.cat(ep_act, dim=0)
        O2 = torch.cat(ep_obs2, dim=0)
        R = torch.cat(ep_rew, dim=0)
        RET = torch.cat(ep_ret, dim=0)
        S = torch.cat(ep_surp, dim=0)
        ALIVE = torch.cat(ep_alive, dim=0) > 0.5
        with torch.no_grad():
            ADV = RET - brain.value(O)
            OLDLP = -0.5 * ((A - brain.act_mean(O)) / sigma).pow(2).sum(dim=-1)

        N = O.shape[0]
        mean_surp = float(S[ALIVE].mean().item()) if ALIVE.any() else float(S.mean().item())
        total_transitions += N

        # Gate online plasticity
        do_update = True
        if arm_name == "frozen_after_200" and shifted:
            do_update = False
            mask = torch.zeros(N, dtype=torch.bool, device=device)
        elif arm_name in ("uniform_dense", "frozen_after_200"):
            mask = ALIVE
        elif arm_name in ("surprise_sparse", "surprise_sparse_sleep"):
            if ep <= 25:
                mask = ALIVE
            else:
                tau = surprise_ema * 1.40
                mask = ALIVE & (S > tau)
                min_k = max(64, int(0.05 * N))
                if int(mask.sum().item()) < min_k:
                    top_idx = torch.topk(S * ALIVE.float(), min_k).indices
                    mask = torch.zeros(N, dtype=torch.bool, device=device)
                    mask[top_idx] = True
            surprise_ema = 0.93 * surprise_ema + 0.07 * min(mean_surp, surprise_ema * 1.15 if ep > 30 else mean_surp)
        elif arm_name == "random_sparse_control":
            if ep <= 25:
                mask = ALIVE
            else:
                mask = ALIVE & (torch.rand(N, device=device) < 0.22)
        else:
            raise ValueError(arm_name)

        trig_n = int(mask.sum().item())
        trig_rate = trig_n / float(N)
        total_updated_transitions += trig_n

        if do_update and trig_n > 0:
            idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            n_grad_steps = 4 if trig_rate > 0.40 else (3 if trig_rate > 0.16 else 2)
            batch_sz = min(512, idx.numel())
            for _ in range(n_grad_steps):
                sel = idx[torch.randint(0, idx.numel(), (batch_sz,), device=device)]
                grad_update_batch(O[sel], A[sel], O2[sel], R[sel], RET[sel], ADV[sel], OLDLP[sel])

        # Hippocampal Surprise Buffer & Offline Sleep Consolidation (Arm 4!)
        if arm_name == "surprise_sparse_sleep":
            k_store = min(256, max(64, int(0.03 * N)))
            top_s_val, top_s_idx = torch.topk(S * ALIVE.float(), k_store)
            if buf_n < buf_cap:
                end = min(buf_cap, buf_n + k_store)
                cnt = end - buf_n
                buf_o[buf_n:end] = O[top_s_idx[:cnt]]
                buf_a[buf_n:end] = A[top_s_idx[:cnt]]
                buf_o2[buf_n:end] = O2[top_s_idx[:cnt]]
                buf_r[buf_n:end] = R[top_s_idx[:cnt]]
                buf_ret[buf_n:end] = RET[top_s_idx[:cnt]]
                buf_adv[buf_n:end] = ADV[top_s_idx[:cnt]]
                buf_oldlp[buf_n:end] = OLDLP[top_s_idx[:cnt]]
                buf_s[buf_n:end] = top_s_val[:cnt]
                buf_n = end
            else:
                buf_s.mul_(0.78)
                _, low_idx = torch.topk(buf_s, k_store, largest=False)
                buf_o[low_idx] = O[top_s_idx]
                buf_a[low_idx] = A[top_s_idx]
                buf_o2[low_idx] = O2[top_s_idx]
                buf_r[low_idx] = R[top_s_idx]
                buf_ret[low_idx] = RET[top_s_idx]
                buf_adv[low_idx] = ADV[top_s_idx]
                buf_oldlp[low_idx] = OLDLP[top_s_idx]
                buf_s[low_idx] = top_s_val

            if ep >= 15 and (ep % 5 == 0 or mean_surp > surprise_ema * 1.25):
                n_sweeps = 6 if mean_surp > surprise_ema * 1.25 else 2
                for _ in range(n_sweeps):
                    bsz = min(256, buf_n)
                    probs = (buf_s[:buf_n] + 1e-5)
                    probs = probs / probs.sum()
                    si = torch.multinomial(probs, bsz, replacement=True)
                    total_sleep_transitions += bsz
                    grad_update_batch(buf_o[si], buf_a[si], buf_o2[si], buf_r[si], buf_ret[si], buf_adv[si], buf_oldlp[si])

        surv = float(world.alive.float().mean().item())
        avg_bat = float(world.battery.mean().item())
        avg_tmp = float(world.temp.mean().item())
        rec = {
            "epoch": ep, "shifted": shifted, "survival_rate": round(surv, 4),
            "avg_battery": round(avg_bat, 4), "avg_temp": round(avg_tmp, 4),
            "burns_per_ep": round(ep_burns, 4), "charges_per_ep": round(ep_charges, 4),
            "mean_surprise": round(mean_surp, 5), "update_trigger_rate": round(trig_rate, 4),
        }
        history.append(rec)
        if ep in (1, 30, 80, 140, 200, 201, 205, 210, 220, 240, 270, 310, 350):
            print(f"[{arm_name:22s}][Ep {ep:3d}] surv={surv*100:5.1f}% bat={avg_bat:.3f} tmp={avg_tmp:.3f} burns={ep_burns:.2f} chg={ep_charges:.2f} surp={mean_surp:.4f} trig={trig_rate*100:5.1f}%", flush=True)

    p1_tail = history[160:200]
    p2_shock = history[200:210]
    p2_tail = history[310:350]
    pre_surv = sum(r["survival_rate"] for r in p1_tail) / len(p1_tail)
    pre_bat = sum(r["avg_battery"] for r in p1_tail) / len(p1_tail)
    pre_burns = sum(r["burns_per_ep"] for r in p1_tail) / len(p1_tail)
    shock_surv = sum(r["survival_rate"] for r in p2_shock) / len(p2_shock)
    shock_burns = sum(r["burns_per_ep"] for r in p2_shock) / len(p2_shock)
    post_surv = sum(r["survival_rate"] for r in p2_tail) / len(p2_tail)
    post_bat = sum(r["avg_battery"] for r in p2_tail) / len(p2_tail)
    post_burns = sum(r["burns_per_ep"] for r in p2_tail) / len(p2_tail)

    rec_ep = None
    for idx_e in range(shift_epoch - 1, epochs - 4):
        win = history[idx_e : idx_e + 5]
        w_surv = sum(r["survival_rate"] for r in win) / 5.0
        w_burn = sum(r["burns_per_ep"] for r in win) / 5.0
        if w_surv >= 0.85 * pre_surv and w_burn <= max(pre_burns * 1.6, pre_burns + 0.35):
            rec_ep = (idx_e + 1) - shift_epoch
            break

    eff_update_frac = (total_updated_transitions + total_sleep_transitions) / float(total_transitions)
    bw_energy_vs_bf16_dense = (4.25 / 16.0) * (1.0 / 3.0 + (2.0 / 3.0) * eff_update_frac)
    return {
        "arm": arm_name,
        "pre_shift_ep161_200": {"survival_rate": round(pre_surv, 4), "avg_battery": round(pre_bat, 4), "burns_per_ep": round(pre_burns, 4)},
        "shock_ep201_210": {"survival_rate": round(shock_surv, 4), "burns_per_ep": round(shock_burns, 4), "peak_surprise": round(max(r["mean_surprise"] for r in p2_shock), 5)},
        "post_shift_ep311_350": {"survival_rate": round(post_surv, 4), "avg_battery": round(post_bat, 4), "burns_per_ep": round(post_burns, 4)},
        "recovery_epochs_after_shift": rec_ep,
        "online_update_trigger_frac": round(total_updated_transitions / float(total_transitions), 4),
        "sleep_replay_equiv_frac": round(total_sleep_transitions / float(total_transitions), 4),
        "total_effective_plasticity_frac": round(eff_update_frac, 4),
        "int4_energy_vs_bf16_dense_ratio": round(bw_energy_vs_bf16_dense, 4),
        "energy_saving_x_vs_bf16_dense": round(1.0 / max(bw_energy_vs_bf16_dense, 1e-6), 2),
        "elapsed_s": round(time.time() - t0, 1),
        "history": history,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./outputs/surprise/exp_s3_embodied_int4_world.json")
    ap.add_argument("--epochs", type=int, default=350)
    ap.add_argument("--shift-epoch", type=int, default=201)
    ap.add_argument("--B", type=int, default=256)
    args = ap.parse_args()

    torch.manual_seed(42)
    base_brain = EmbodiedINT4Brain().cuda()
    init_state = copy.deepcopy(base_brain.state_dict())
    del base_brain

    arms = ["frozen_after_200", "uniform_dense", "surprise_sparse", "surprise_sparse_sleep", "random_sparse_control"]
    results = {}
    t_all = time.time()
    for arm in arms:
        print(f"\n=== Running Exp-S3 Arm: {arm} ===", flush=True)
        results[arm] = run_arm(arm, init_state, device="cuda", epochs=args.epochs, shift_epoch=args.shift_epoch, B=args.B)

    out_obj = {
        "experiment": "Exp-S3 Pure-INT4 Embodied Agent in GPU Physics World (On-Policy Actor-Critic + World Predictor)",
        "config": {
            "B_parallel_worlds": args.B, "epochs": args.epochs, "shift_epoch": args.shift_epoch, "steps_per_epoch": 36,
            "quant_format": "Pure Signed INT4 [-7,7] + E5M3 per-group(32) STE (4.25b eff)",
            "shift_type": "Complete visual color swap between Energy Chargers (Green<->Red) and High-Temp Hazards (Red<->Green)",
        },
        "total_elapsed_s": round(time.time() - t_all, 1),
        "arms": results,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"\n=== [EXP-S3 DONE] saved to {args.out} in {time.time()-t_all:.1f}s ===", flush=True)

if __name__ == "__main__":
    main()
