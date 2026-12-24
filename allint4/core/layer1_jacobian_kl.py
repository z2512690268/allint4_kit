"""
Layer 1 Repaired Estimator: Exact Directional-Jacobian Softmax KL Law.

Replaces the uncoupled diagonal-Fisher quadratic approximation
    KL_diag = 1/2 * sum_l <g_l^2, dW_l^2>
with the zero-free-parameter directional-Jacobian Softmax KL estimator:
    K_jac_sm(b) = E_x[ KL( P_0(x) || softmax( z_0(x) + sum_l delta_z_l^(1)(x; b_l) ) ) ]
where delta_z_l^(1)(x; b_l) = J_l(x) [dW_l(b_l)] is the exact first-order logit
perturbation of layer l on calibration sample x (stored compactly as [L, N_cal, C],
~2 MB for a 36-layer 8B model on 4-choice MMLU).

Why this unifies all three coupled failure modes of diagonal Fisher with ZERO fitted
constants:
  1. Within-layer off-diagonal Hessian: captured via exact directional product J_l[dW_l].
  2. Cross-layer covariance: captured via vector sum sum_l delta_z_l^(1) before KL.
  3. Non-asymptotic Softmax curvature (4th-cumulant sign flip at p1 ~ 0.8):
     captured via exact KL(P_0 || softmax(z_0 + delta_z)) instead of 2nd-order Taylor.

Explicit Applicability Boundary (First-Principles Weak-Perturbation Condition):
  First-order network linearization (delta_z ~= sum_l delta_z_l^(1)) requires
  max_l KL_l < 0.03 (equivalently promoting extreme early bottleneck layers such
  as L1/L6 down_proj to T2 8-bit). Outside this regime (uniform 4-bit rho=0.0),
  2nd-order cross-layer propagation turns on with architecture-dependent sign
  (0.24x RMSNorm damping on Qwen3-8B vs 1.32x amplification on Llama-3.1-8B).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F


WEAK_PERTURBATION_MAX_SINGLE_LAYER_KL = 0.03


@dataclass
class Layer1Prediction:
    k_jac_sm: float
    k_cov_quad: float
    k_full_1l_sum: float
    pred_flip_rate: float
    max_single_layer_kl: float
    in_weak_perturbation_regime: bool
    bottleneck_layers: List[Tuple[str, float]]


class DirectionalJacobianKLEstimator:
    """
    Zero-free-parameter Layer 1 KL & flip predictor from precomputed per-layer
    first-order logit shifts delta_z_l^(1) for candidate bit-width tiers (e.g. T1, T2).
    """

    def __init__(
        self,
        z0: torch.Tensor,
        layer_names: Sequence[str],
        delta_z_by_tier: Dict[int, torch.Tensor],
        weak_kl_threshold: float = WEAK_PERTURBATION_MAX_SINGLE_LAYER_KL,
    ) -> None:
        """
        Args:
            z0: [N_cal, C] baseline full-precision logits on calibration set.
            layer_names: length-L ordered list of quantized linear layer names.
            delta_z_by_tier: mapping tier -> [L, N_cal, C] first-order logit shifts
                (e.g. {1: dz_t1, 2: dz_t2}).
            weak_kl_threshold: applicability threshold on max_l KL_l.
        """
        self.z0 = z0.detach().to(torch.float64)
        self.p0 = F.softmax(self.z0, dim=-1)
        self.log_p0 = F.log_softmax(self.z0, dim=-1)
        self.y0 = self.z0.argmax(dim=-1)
        self.layer_names = list(layer_names)
        self.L = len(self.layer_names)
        self.N, self.C = self.z0.shape
        self.weak_kl_threshold = float(weak_kl_threshold)
        self.delta_z_by_tier: Dict[int, torch.Tensor] = {}
        self.single_layer_kl: Dict[int, torch.Tensor] = {}

        for tier, dz in delta_z_by_tier.items():
            dz64 = dz.detach().to(torch.float64)
            assert dz64.shape == (self.L, self.N, self.C), (
                f"Expected ({self.L}, {self.N}, {self.C}), got {tuple(dz64.shape)}"
            )
            self.delta_z_by_tier[int(tier)] = dz64
            # Exact single-layer KL_l for applicability check and sensitivity ranking
            kl_l = torch.empty(self.L, dtype=torch.float64, device=self.z0.device)
            for idx in range(self.L):
                log_q = F.log_softmax(self.z0 + dz64[idx], dim=-1)
                kl_l[idx] = (self.p0 * (self.log_p0 - log_q)).sum(dim=-1).mean()
            self.single_layer_kl[int(tier)] = kl_l

    def _quadratic_kl(self, dz: torch.Tensor) -> float:
        """Exact 2nd-order Softmax Fisher quadratic form: 0.5 * E[Var_{P0}(dz)]."""
        mean_dz = (self.p0 * dz).sum(dim=-1, keepdim=True)
        centered = dz - mean_dz
        var_dz = (self.p0 * centered * centered).sum(dim=-1)
        return float(0.5 * var_dz.mean().item())

    def predict(self, layer_tiers: Sequence[int]) -> Layer1Prediction:
        """
        Predict exact Directional-Jacobian Softmax KL and flip rate for a given
        per-layer tier assignment `layer_tiers` (length L), plus check whether
        the configuration lies inside the weak-perturbation applicability regime.
        """
        assert len(layer_tiers) == self.L, f"Expected {self.L} tiers, got {len(layer_tiers)}"
        dz_total = torch.zeros_like(self.z0)
        k_1l_sum = 0.0
        max_kl = 0.0
        bottlenecks: List[Tuple[str, float]] = []

        for idx, tier in enumerate(layer_tiers):
            t = int(tier)
            dz_l = self.delta_z_by_tier[t][idx]
            dz_total = dz_total + dz_l
            kl_val = float(self.single_layer_kl[t][idx].item())
            k_1l_sum += kl_val
            if kl_val > max_kl:
                max_kl = kl_val
            if kl_val >= self.weak_kl_threshold:
                bottlenecks.append((self.layer_names[idx], kl_val))

        z_pred = self.z0 + dz_total
        log_q = F.log_softmax(z_pred, dim=-1)
        k_jac_sm = float((self.p0 * (self.log_p0 - log_q)).sum(dim=-1).mean().item())
        k_cov_quad = self._quadratic_kl(dz_total)
        pred_flip = float((z_pred.argmax(dim=-1) != self.y0).to(torch.float64).mean().item())
        bottlenecks.sort(key=lambda kv: kv[1], reverse=True)

        return Layer1Prediction(
            k_jac_sm=k_jac_sm,
            k_cov_quad=k_cov_quad,
            k_full_1l_sum=k_1l_sum,
            pred_flip_rate=pred_flip,
            max_single_layer_kl=max_kl,
            in_weak_perturbation_regime=(max_kl < self.weak_kl_threshold),
            bottleneck_layers=bottlenecks,
        )

    def recommend_tier_allocation(
        self,
        promote_fraction: float,
        base_tier: int = 1,
        high_tier: int = 2,
    ) -> List[int]:
        """Rank layers by exact single-layer KL reduction (T1 -> T2) and promote top rho."""
        kl_base = self.single_layer_kl[base_tier]
        kl_high = self.single_layer_kl[high_tier]
        gain = kl_base - kl_high
        k_promote = int(round(max(0.0, min(1.0, promote_fraction)) * self.L))
        order = torch.argsort(gain, descending=True).tolist()
        tiers = [int(base_tier)] * self.L
        for idx in order[:k_promote]:
            tiers[idx] = int(high_tier)
        return tiers
