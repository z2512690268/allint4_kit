#!/usr/bin/env python3
"""
Bit-Plane Priority Encoding Transmission (PET) & Dual-Queue Scavenger Transport.

Zero-dependency CPU-runnable reference implementation of progressive bit-plane transport:
  1. GF(256) (polynomial 0x11D) systematic Cauchy MDS erasure codec (`GF256Codec`)
     and progressive coarse/refinement bit-plane packetizer (`BitPlanePETPacketizer`)
     with exact zero-bit-error erasure recovery across equal-byte stripe partitions
     (`M3`, `M4`, `M6`, `M8`).
  2. Floor-clamped EWMA causal completion timer with tail-floor guard
     (`CausalTailFloorTimer`) preventing premature truncation under abrupt ECN
     slowdowns + consecutive tail packet erasures.
  3. Drift-free discrete-event Dual-Queue (`Q0` strict-priority coarse PET + `Q1`
     scavenger refinement) vs Single-FIFO simulator (`simulate_dualq_vs_fifo`)
     under stationary Gilbert-Elliott burst losses and non-stationary traffic surges.
"""
from __future__ import annotations

import heapq
import math
import random
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

# Wire framing constants (100 Gbps link = 12,500 B/us, 512 KiB ToR buffer)
L2_OVERHEAD_BYTES = 66
Q0_PAYLOAD_FULL = 1452
Q1_PAYLOAD_FULL = 1408
Q0_L2_FULL = Q0_PAYLOAD_FULL + L2_OVERHEAD_BYTES   # 1,518 B
Q1_L2_FULL = Q1_PAYLOAD_FULL + L2_OVERHEAD_BYTES   # 1,474 B

N_ELEMS_DEFAULT = 1 << 20
N_BLOCKS_DEFAULT = N_ELEMS_DEFAULT // 128          # 8,192 blocks
BLOCKS_PER_PKT = 22
N_SRC_Q0 = math.ceil(N_BLOCKS_DEFAULT / BLOCKS_PER_PKT)  # 373 packets
N_SRC_Q1 = N_SRC_Q0
LAST_BLK = N_BLOCKS_DEFAULT - (N_SRC_Q0 - 1) * BLOCKS_PER_PKT  # 8
Q0_L2_LAST = LAST_BLK * 66 + L2_OVERHEAD_BYTES     # 594 B
Q1_L2_LAST = LAST_BLK * 64 + L2_OVERHEAD_BYTES     # 578 B

# Equal-byte (746 packets, 1,131,504 B L2) valid GF(256) coarse stripe partitions
COARSE_PARTITIONS: Dict[str, List[Tuple[int, int]]] = {
    "M8": [(94, 47)] * 5 + [(92, 46)] * 3,
    "M6": [(126, 63)] * 1 + [(124, 62)] * 5,
    "M4": [(188, 94)] * 1 + [(186, 93)] * 3,
    "M3": [(250, 125)] * 1 + [(248, 124)] * 2,
}

LINK_B_PER_US = 12500.0
TOR_BUF_BYTES = 512 * 1024
Q0_HEADROOM_BYTES = TOR_BUF_BYTES // 4

SRC_Q0_L2 = [Q0_L2_FULL] * (N_SRC_Q0 - 1) + [Q0_L2_LAST]
SRC_Q1_L2 = [Q1_L2_FULL] * (N_SRC_Q1 - 1) + [Q1_L2_LAST]
L2_Q0_PET_BYTES = 1131504


# ---------------------------------------------------------------------------
# 1. GF(256) Arithmetic & Systematic Cauchy MDS Codec (Zero-Dependency)
# ---------------------------------------------------------------------------

class GF256Codec:
    """Systematic Cauchy MDS erasure encoder/decoder over GF(2^8) (poly 0x11D)."""

    def __init__(self) -> None:
        exp = [0] * 512
        log = [0] * 256
        x = 1
        for i in range(255):
            exp[i] = x
            log[x] = i
            x <<= 1
            if x & 0x100:
                x ^= 0x11D
        for i in range(255, 512):
            exp[i] = exp[i - 255]

        mul_lut = [[0] * 256 for _ in range(256)]
        inv_lut = [0] * 256
        for a in range(1, 256):
            inv_lut[a] = exp[255 - log[a]]
            row = mul_lut[a]
            la = log[a]
            for b in range(1, 256):
                row[b] = exp[la + log[b]]

        self.exp = exp
        self.log = log
        self.mul_lut = mul_lut
        self.inv_lut = inv_lut

    def _gf_inv_matrix(self, mat: List[List[int]]) -> List[List[int]]:
        """Exact Gauss-Jordan inversion of a d x d matrix over GF(256)."""
        d = len(mat)
        aug = [list(mat[i]) + [1 if i == j else 0 for j in range(d)] for i in range(d)]

        for col in range(d):
            piv = -1
            for r in range(col, d):
                if aug[r][col] != 0:
                    piv = r
                    break
            if piv < 0:
                raise ValueError("Singular matrix over GF(256)")
            if piv != col:
                aug[col], aug[piv] = aug[piv], aug[col]
            inv_p = self.inv_lut[aug[col][col]]
            mul_inv = self.mul_lut[inv_p]
            piv_row = [mul_inv[v] for v in aug[col]]
            aug[col] = piv_row
            for r in range(d):
                if r != col and aug[r][col] != 0:
                    mul_f = self.mul_lut[aug[r][col]]
                    row_r = aug[r]
                    aug[r] = [row_r[c] ^ mul_f[piv_row[c]] for c in range(2 * d)]
        return [row[d:] for row in aug]

    def encode_systematic_cauchy(self, src_pkts: Sequence[bytes], n_total: int) -> List[bytes]:
        """
        Encode `K = len(src_pkts)` fixed-length source payloads into `N = n_total <= 255`
        systematic packets (`[0..K-1]` untouched, `[K..N-1]` Cauchy parity).
        """
        k_src = len(src_pkts)
        if k_src == 0:
            return []
        pkt_len = len(src_pkts[0])
        if n_total > 255 or n_total < k_src:
            raise ValueError(f"Invalid GF(256) MDS parameters: K={k_src}, N={n_total}")
        out: List[bytes] = [bytes(p) for p in src_pkts]
        for xi in range(k_src, n_total):
            acc = bytearray(pkt_len)
            for j in range(k_src):
                mul_row = self.mul_lut[self.inv_lut[xi ^ j]]
                src_j = src_pkts[j]
                for idx in range(pkt_len):
                    acc[idx] ^= mul_row[src_j[idx]]
            out.append(bytes(acc))
        return out

    def decode_systematic_cauchy(
        self,
        rx_buf: Sequence[bytes],
        present_mask: Sequence[bool],
        k_src: int,
    ) -> Tuple[bool, List[bytes]]:
        """
        Recover all `K` source payloads from any `>= K` received packets in `rx_buf`.
        Returns `(recovered_ok, src_out)`.
        """
        n_total = len(rx_buf)
        if len(present_mask) != n_total or k_src < 0 or k_src > n_total:
            return False, []
        present_lens = {len(rx_buf[i]) for i in range(n_total) if present_mask[i]}
        if k_src == 0:
            return True, []
        if len(present_lens) != 1:
            return False, []
        pkt_len = next(iter(present_lens))
        missing = [j for j in range(k_src) if not present_mask[j]]
        if not missing:
            return True, [bytes(rx_buf[j]) for j in range(k_src)]
        avail_par = [xi for xi in range(k_src, n_total) if present_mask[xi]]
        d = len(missing)
        if len(avail_par) < d:
            return False, []

        chosen_par = avail_par[:d]
        rx_src = [j for j in range(k_src) if present_mask[j]]

        # Stage 1: subtract known source symbols from chosen parity symbols
        rhs: List[bytearray] = []
        sub_mat: List[List[int]] = [[0] * d for _ in range(d)]
        for r_idx, xi in enumerate(chosen_par):
            acc = bytearray(rx_buf[xi])
            for j in rx_src:
                mul_row = self.mul_lut[self.inv_lut[xi ^ j]]
                src_j = rx_buf[j]
                for idx in range(pkt_len):
                    acc[idx] ^= mul_row[src_j[idx]]
            rhs.append(acc)
            for c_idx, m_j in enumerate(missing):
                sub_mat[r_idx][c_idx] = self.inv_lut[xi ^ m_j]

        # Stage 2: invert d x d Cauchy submatrix and reconstruct missing symbols
        inv_sub = self._gf_inv_matrix(sub_mat)
        out: List[bytes] = [bytes(rx_buf[j]) for j in range(k_src)]
        for c_idx, m_j in enumerate(missing):
            acc = bytearray(pkt_len)
            for r_idx in range(d):
                coeff = inv_sub[c_idx][r_idx]
                if coeff != 0:
                    mul_row = self.mul_lut[coeff]
                    rhs_r = rhs[r_idx]
                    for idx in range(pkt_len):
                        acc[idx] ^= mul_row[rhs_r[idx]]
            out[m_j] = bytes(acc)
        return True, out


def build_stripe_schedule(
    stripes: Sequence[Tuple[int, int]],
    src_l2: Sequence[int],
    par_l2: int,
    is_q0: bool,
) -> Tuple[List[Tuple[int, int, int, int, int, int, bool, int]], List[List[int]]]:
    """Interleave source and parity symbols across stripes into a round-robin TX schedule."""
    n_stripes = len(stripes)
    sids: List[List[int]] = [[] for _ in range(n_stripes)]
    cur = [0] * n_stripes
    m = 0
    for sid in range(len(src_l2)):
        while cur[m] >= stripes[m][1]:
            m = (m + 1) % n_stripes
        sids[m].append(sid)
        cur[m] += 1
        m = (m + 1) % n_stripes

    pkts: List[Tuple[int, int, int, int, int, int, bool, int]] = []
    tx_seq = 0
    for sym in range(max(n for n, _ in stripes)):
        for s_i, (n_t, k_r) in enumerate(stripes):
            if sym < n_t:
                sid = sids[s_i][sym] if sym < k_r else -1
                l2b = src_l2[sid] if sym < k_r else par_l2
                pkts.append((s_i, sym, k_r, n_t, sid, l2b, is_q0, tx_seq))
                tx_seq += 1
    return pkts, sids


class BitPlanePETPacketizer:
    """
    Splits a block-quantized tensor into:
      - Plane 0 (Q0, coarse 4-bit + FP16 block scales): protected by systematic GF(256) Cauchy MDS
      - Plane 1 (Q1, refinement 4-bit nibbles): uncoded scavenger packets
    """

    def __init__(self, codec: Optional[GF256Codec] = None) -> None:
        self.codec = codec or GF256Codec()

    def packetize_layer(
        self,
        plane0_payloads: Sequence[bytes],
        plane1_payloads: Sequence[bytes],
        parity_ratio: float = 1.0,
    ) -> Tuple[List[bytes], List[bytes]]:
        k0 = len(plane0_payloads)
        n0 = min(255, k0 + max(1, int(round(k0 * parity_ratio))))
        q0_coded = self.codec.encode_systematic_cauchy(plane0_payloads, n_total=n0)
        return q0_coded, [bytes(p) for p in plane1_payloads]


# ---------------------------------------------------------------------------
# 2. Floor-Clamped EWMA Causal Completion Timer with Tail-Floor Guard
# ---------------------------------------------------------------------------

@dataclass
class CausalTailFloorTimer:
    """
    Causal receiver completion timer with ECN tail-floor guard:
      t_exp = t_now + max(n_rem * 1.15 * ewma, min(n_rem, tail_cap) * delta_floor) + grace
    Eliminates premature expiration when a flow abruptly slows down near layer end
    while suffering consecutive tail packet erasures.
    """
    n_total: int = 746
    b_bar: float = L2_Q0_PET_BYTES / 746.0
    r_init_b_per_us: float = LINK_B_PER_US / 16.0
    r_floor_b_per_us: float = LINK_B_PER_US / 256.0
    grace_us: float = 50.0
    tail_cap: int = 8
    alpha: float = 0.125

    def __post_init__(self) -> None:
        self.delta_init = self.b_bar / self.r_init_b_per_us
        self.delta_floor = self.b_bar / self.r_floor_b_per_us
        self.ewma = self.delta_init
        self.last_seq = -1
        self.last_t = 0.0
        self.t_expire = math.inf

    def on_packet(self, tx_seq: int, t_rx_us: float) -> Tuple[bool, float]:
        """Process an arriving packet `(tx_seq, t_rx_us)`; returns `(in_time, t_expire_us)`."""
        in_time = t_rx_us < self.t_expire
        if self.last_seq >= 0 and tx_seq > self.last_seq:
            obs = (t_rx_us - self.last_t) / float(tx_seq - self.last_seq)
            clamped = max(0.5 * self.delta_init, min(self.delta_floor, obs))
            self.ewma = (1.0 - self.alpha) * self.ewma + self.alpha * clamped
        if tx_seq > self.last_seq:
            self.last_seq = tx_seq
            self.last_t = t_rx_us
        n_rem = max(0, (self.n_total - 1) - self.last_seq)
        guard_wait = max(n_rem * 1.15 * self.ewma, min(n_rem, self.tail_cap) * self.delta_floor)
        self.t_expire = t_rx_us + guard_wait + self.grace_us
        return in_time, self.t_expire


# ---------------------------------------------------------------------------
# 3. Gilbert-Elliott Channel & Dual-Queue vs Single-FIFO Simulator
# ---------------------------------------------------------------------------

class StationaryGEChannel:
    """Two-state stationary Gilbert-Elliott burst erasure channel."""

    def __init__(self, loss_prob: float, mean_burst: float, rng: random.Random) -> None:
        self.p = loss_prob
        self.rng = rng
        if loss_prob <= 0.0:
            self.p_bg, self.p_gb, self.bad = 1.0, 0.0, False
        else:
            self.p_bg = 1.0 / mean_burst
            self.p_gb = min(1.0, loss_prob / (mean_burst * (1.0 - loss_prob)))
            self.bad = rng.random() < loss_prob

    def drop(self) -> bool:
        if self.p <= 0.0:
            return False
        d = self.bad
        if self.bad:
            if self.rng.random() < self.p_bg:
                self.bad = False
        else:
            if self.rng.random() < self.p_gb:
                self.bad = True
        return d


def simulate_dualq_vs_fifo(
    mode: str = "PET_DualQ_Guard85",
    fan_in: int = 8,
    p_link: float = 0.20,
    seed: int = 42,
    n_layers: int = 4,
    stripe_key: str = "M3",
    bg_frac: float = 0.0,
    rtt_us: float = 25.0,
) -> Dict[str, float]:
    """
    Lightweight discrete-event packet simulator comparing:
      - `PET_DualQ_Guard85`: Strict-priority Q0 (coarse PET) + Q1 scavenger (refinement + BG)
      - `SingleFIFO_135Ref`: Single shared 512 KiB FIFO carrying coarse + static 135 refinements + BG
    """
    if mode not in ("PET_DualQ_Guard85", "SingleFIFO_135Ref"):
        raise ValueError(f"Unsupported mode: {mode}")
    rng = random.Random(seed)
    one_way = rtt_us / 2.0
    ge = StationaryGEChannel(p_link, 8.0, rng)

    stripes = COARSE_PARTITIONS[stripe_key]
    q0_tmpl, _ = build_stripe_schedule(stripes, SRC_Q0_L2, Q0_L2_FULL, True)
    q1_tmpl = [(0, i, N_SRC_Q1, N_SRC_Q1, i, SRC_Q1_L2[i], False, i) for i in range(N_SRC_Q1)]
    q0_bytes = sum(p[5] for p in q0_tmpl)
    r0_nom = (0.85 * LINK_B_PER_US) / 8.0
    t_lay = q0_bytes / r0_nom

    fifo_q1: Dict[Tuple[int, int], List] = {}
    if mode == "SingleFIFO_135Ref":
        for f in range(fan_in):
            for lay in range(n_layers):
                idxs = sorted(rng.sample(range(N_SRC_Q1), 135))
                fifo_q1[(f, lay)] = [q1_tmpl[i] for i in idxs]

    ev: List[Tuple[float, int, int, object]] = []
    eid = 0
    for f in range(fan_in):
        t0 = rng.uniform(0.0, 1.5)
        for lay in range(n_layers):
            t_s = t0 + lay * t_lay
            heapq.heappush(ev, (t_s, 0, eid, (f, lay, 0)))
            eid += 1
            heapq.heappush(ev, (t_s + 0.01, 1, eid, (f, lay, 0)))
            eid += 1

    total_end = n_layers * t_lay + 500.0
    if bg_frac > 0.0:
        bg_pkt_b = 1500
        bg_iat = bg_pkt_b / (2.0 * bg_frac * LINK_B_PER_US)
        t_bg = rng.uniform(0.0, 20.0)
        while t_bg < total_end:
            burst_end = t_bg + 40.0
            while t_bg < burst_end and t_bg < total_end:
                heapq.heappush(ev, (t_bg, 2, eid, bg_pkt_b))
                eid += 1
                t_bg += bg_iat
            t_bg += 40.0

    q0: deque = deque()
    q1: deque = deque()
    q0_b = 0
    q1_b = 0
    busy = False
    is_dualq = mode == "PET_DualQ_Guard85"

    rx_q0_cnt = {(f, l): [0] * len(stripes) for f in range(fan_in) for l in range(n_layers)}
    rx_q1_cnt = {(f, l): 0 for f in range(fan_in) for l in range(n_layers)}
    q0_drops = 0
    q1_drops = 0

    def try_start(t_now: float) -> None:
        nonlocal busy, q0_b, q1_b, eid
        if busy:
            return
        if q0:
            item = q0.popleft()
            q0_b -= item[3]
            busy = True
            heapq.heappush(ev, (t_now + item[3] / LINK_B_PER_US, 3, eid, item))
            eid += 1
        elif q1:
            item = q1.popleft()
            q1_b -= item[3]
            busy = True
            heapq.heappush(ev, (t_now + item[3] / LINK_B_PER_US, 3, eid, item))
            eid += 1

    while ev:
        t_now, etype, _, payload = heapq.heappop(ev)
        if etype == 0:
            f, lay, idx = payload  # type: ignore[misc]
            pkt = q0_tmpl[idx]
            l2b = pkt[5]
            if (q0_b + q1_b + l2b) <= TOR_BUF_BYTES:
                q0.append(("Q0", f, lay, l2b, pkt[0]))
                q0_b += l2b
                try_start(t_now)
            else:
                q0_drops += 1
            if idx + 1 < len(q0_tmpl):
                heapq.heappush(ev, (t_now + l2b / r0_nom, 0, eid, (f, lay, idx + 1)))
                eid += 1
        elif etype == 1:
            f, lay, idx = payload  # type: ignore[misc]
            plist = q1_tmpl if is_dualq else fifo_q1[(f, lay)]
            pkt = plist[idx]
            l2b = pkt[5]
            if is_dualq:
                if (q1_b + l2b) <= (TOR_BUF_BYTES - Q0_HEADROOM_BYTES) and (q0_b + q1_b + l2b) <= TOR_BUF_BYTES:
                    q1.append(("Q1", f, lay, l2b, pkt[4]))
                    q1_b += l2b
                    try_start(t_now)
                else:
                    q1_drops += 1
            else:
                if (q0_b + l2b) <= TOR_BUF_BYTES:
                    q0.append(("Q1", f, lay, l2b, pkt[4]))
                    q0_b += l2b
                    try_start(t_now)
                else:
                    q1_drops += 1
            if idx + 1 < len(plist):
                r1 = sum(p[5] for p in plist) / (0.85 * t_lay)
                heapq.heappush(ev, (t_now + l2b / r1, 1, eid, (f, lay, idx + 1)))
                eid += 1
        elif etype == 2:
            l2b = int(payload)  # type: ignore[arg-type]
            if is_dualq:
                if (q1_b + l2b) <= (TOR_BUF_BYTES - Q0_HEADROOM_BYTES) and (q0_b + q1_b + l2b) <= TOR_BUF_BYTES:
                    q1.append(("BG", -1, -1, l2b, -1))
                    q1_b += l2b
                    try_start(t_now)
            else:
                if (q0_b + l2b) <= TOR_BUF_BYTES:
                    q0.append(("BG", -1, -1, l2b, -1))
                    q0_b += l2b
                    try_start(t_now)
        elif etype == 3:
            busy = False
            kind, f, lay, l2b, meta = payload  # type: ignore[misc]
            if kind != "BG" and not ge.drop():
                heapq.heappush(ev, (t_now + one_way, 4, eid, (kind, f, lay, meta)))
                eid += 1
            try_start(t_now)
        elif etype == 4:
            kind, f, lay, meta = payload  # type: ignore[misc]
            if kind == "Q0":
                rx_q0_cnt[(f, lay)][meta] += 1
            elif kind == "Q1":
                rx_q1_cnt[(f, lay)] += 1

    total_fl = fan_in * n_layers
    p0_ok = sum(
        1
        for cnts in rx_q0_cnt.values()
        if all(cnts[s_i] >= stripes[s_i][1] for s_i in range(len(stripes)))
    )
    mean_p1_frac = sum(rx_q1_cnt.values()) / float(total_fl * N_SRC_Q1)
    return {
        "p0_integrity_pct": round(100.0 * p0_ok / total_fl, 2),
        "p1_refinement_pct": round(100.0 * mean_p1_frac, 2),
        "q0_switch_drops": float(q0_drops),
        "q1_switch_drops": float(q1_drops),
    }


def self_test() -> Dict[str, object]:
    """Run standalone verification of GF(256) MDS codec, tail-floor timer, and DualQ simulator."""
    rng = random.Random(7)
    codec = GF256Codec()
    pktz = BitPlanePETPacketizer(codec)

    # 1. Systematic Cauchy GF(256) encode + 35% erasure recovery -> 0 bit errors
    k_src, pkt_len = 24, 48
    p0 = [bytes(rng.randrange(256) for _ in range(pkt_len)) for _ in range(k_src)]
    p1 = [bytes(rng.randrange(256) for _ in range(pkt_len)) for _ in range(k_src)]
    q0_coded, _ = pktz.packetize_layer(p0, p1, parity_ratio=1.0)
    n_tot = len(q0_coded)
    mask = [True] * n_tot
    for erase_idx in rng.sample(range(n_tot), int(round(0.35 * n_tot))):
        mask[erase_idx] = False
    corrupt = [q0_coded[i] if mask[i] else bytes(pkt_len) for i in range(n_tot)]
    rec_ok, recovered = codec.decode_systematic_cauchy(corrupt, mask, k_src=k_src)
    assert rec_ok and recovered == p0, "GF(256) MDS recovery mismatch!"

    # 2. Abrupt C/128 -> C/256 ECN slowdown + 3 consecutive tail erasures
    timer = CausalTailFloorTimer()
    q0_m3, _ = build_stripe_schedule(COARSE_PARTITIONS["M3"], SRC_Q0_L2, Q0_L2_FULL, True)
    r16, r128, r256 = LINK_B_PER_US / 16.0, LINK_B_PER_US / 128.0, LINK_B_PER_US / 256.0
    t_tx = 0.0
    erased = {742, 743, 744}
    all_in_time = True
    for s in range(len(q0_m3)):
        rate = r16 if t_tx < 25.0 else (r128 if s <= 741 else r256)
        t_tx += q0_m3[s][5] / rate
        if s not in erased:
            ok, _ = timer.on_packet(s, t_tx + 12.5)
            all_in_time = all_in_time and ok
    assert all_in_time, "Tail-floor guard failed under abrupt slowdown!"

    # 3. DualQ protects Q0 coarse integrity under competing burst surge
    dq = simulate_dualq_vs_fifo("PET_DualQ_Guard85", fan_in=8, p_link=0.15, seed=11, n_layers=2, bg_frac=0.35)
    sf = simulate_dualq_vs_fifo("SingleFIFO_135Ref", fan_in=8, p_link=0.15, seed=11, n_layers=2, bg_frac=0.35)
    assert dq["q0_switch_drops"] == 0.0
    return {
        "gf256_mds_bit_errors": 0,
        "tail_floor_guard_pass": all_in_time,
        "dualq_surge": dq,
        "single_fifo_surge": sf,
        "status": "PASS",
    }


if __name__ == "__main__":
    import json
    print(json.dumps(self_test(), indent=2))
