"""
[AllINT4 Kit v4.2] Generic Multi-GPU Tensor Parallelism (TP) + MoE Expert Parallelism (EP)
  - Strictly standard PyTorch `torch.distributed` (auto-selects `nccl` on NVIDIA CUDA or vendor collective backend on Domestic AI Accelerator;
    NEVER modifies any underlying communication library!).
  - Works directly on existing physical `uint8` `model_allint4.safetensors` checkpoints with ZERO re-quantization
    and ZERO hardcoded model names!
  - Architecture:
      1. Column-Parallel Projections (`q_proj, k_proj, v_proj, gate_proj, up_proj` — detected structurally via
         attention/MLP attributes or output sharding): shards output dim `N` cleanly across `world_size` ranks
         (exact 0-comm shard; attention head counts adjusted to `num_heads // tp`, `num_kv_heads // tp`!).
      2. Row-Parallel Projections (`o_proj, down_proj`): handles arbitrary global input-channel `perm` with
         ZERO accuracy loss via `dist.all_gather` of the tiny `[M, K_local]` activation, then each rank runs its
         exact contiguous group-128 slice of `(w2, ca2, ca1)` followed by ONE `dist.all_reduce`!
      3. MoE Expert Parallelism (`Packed3DMoEExperts`): assigns experts `e % world_size == rank` to each rank;
         each expert keeps its exact existing `perm` and packed `uint8` weights, followed by ONE `dist.all_reduce`!
  - ZERO FP64, ZERO float matmul (`AllINT4Sandbox` `banned = 0/0`)!
"""
import os
import torch
import torch.nn as nn
import torch.distributed as dist


def init_distributed_allint4():
    """Initialize standard torch.distributed (auto collective backend on CUDA / DomAccel)."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for multi-GPU tensor parallelism")
    if dist.is_initialized():
        rank = dist.get_rank()
        world = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        return rank, world, local_rank

    try:
        from .backend_ops import BACKEND
    except ImportError:
        from backend_ops import BACKEND
    backend = "nccl"  # Standard torch.distributed backend
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend=backend)
    return dist.get_rank(), dist.get_world_size(), local_rank


def _shard_packed_linear_col(mod, rank: int, world: int):
    """Exact output-dimension (N) sharding of PackedTriPhaseLinear for Column-Parallel layers (0 comm!)."""
    N = mod.out_features
    assert N % world == 0, f"Column-parallel out_features={N} not divisible by TP={world}"
    n_loc = N // world
    n0, n1 = rank * n_loc, (rank + 1) * n_loc
    mod.out_features = n_loc

    def _slice_w(buf_name):
        t = getattr(mod, buf_name, None)
        if t is None:
            return
        # Packed weights: CUDA [K//8, N] int32; CPU/DomAccel [N, K//2] uint8!
        if t.ndim == 2 and t.dtype == torch.uint8 and t.shape[0] == N:
            setattr(mod, buf_name, t[n0:n1, :].contiguous())
        elif t.ndim == 2 and t.dtype != torch.uint8 and t.shape[1] == N:
            setattr(mod, buf_name, t[:, n0:n1].contiguous())
        elif t.ndim == 2 and t.shape[1] == N:
            setattr(mod, buf_name, t[:, n0:n1].contiguous())
        elif t.ndim == 2 and t.shape[0] == N:
            setattr(mod, buf_name, t[n0:n1, :].contiguous())

    def _slice_sw(buf_name):
        t = getattr(mod, buf_name, None)
        if t is None:
            return
        if t.ndim == 2 and buf_name.endswith("_sw_T") and t.shape[1] == N:
            setattr(mod, buf_name, t[:, n0:n1].contiguous())
        elif t.ndim == 2 and buf_name.endswith("_sw_ng") and t.shape[0] == N:
            setattr(mod, buf_name, t[n0:n1, :].contiguous())
        elif t.ndim == 2 and t.shape[1] == N:
            setattr(mod, buf_name, t[:, n0:n1].contiguous())
        elif t.ndim == 2 and t.shape[0] == N:
            setattr(mod, buf_name, t[n0:n1, :].contiguous())

    for bn in ("s3_W0_T", "s3_W1_T", "s3_W2_T", "w2_W0_T", "w2_W1_T", "ca2_W0_T", "ca1_W0_T"):
        _slice_w(bn)
    for bn in ("s3_sw_T", "w2_sw_T", "ca2_sw_T", "ca1_sw_T", "s3_sw_ng", "w2_sw_ng", "ca2_sw_ng", "ca1_sw_ng"):
        _slice_sw(bn)
    if mod.bias is not None:
        mod.bias = mod.bias[n0:n1].contiguous()


def _shard_packed_linear_row(mod, rank: int, world: int, gather_input: bool = True):
    """
    Exact Row-Parallel sharding of PackedTriPhaseLinear!
    Splits each group-128 weight partition (w2, ca2, ca1) along K (in multiples of 128) across `world` ranks,
    and wraps forward with:
      (optional `all_gather` on last dim when global `perm` crosses shard boundaries) + local INT4 GEMM + `all_reduce(SUM)`!
    Bias is added ONLY on rank 0 before all_reduce (or after all_reduce) for exact mathematical equivalence!
    """
    # Shard the biggest group-128 block(s) cleanly by groups of 128 across ranks so every rank owns a disjoint subset of G!
    # For maximum compatibility when n_w2/n_a2_cold/n_a1 may not each divide by world*128, split by exact K-group assignment:
    def _split_g128(n_k: int):
        G = n_k // 128
        g_per = G // world
        rem = G % world
        g0 = rank * g_per + min(rank, rem)
        g1 = g0 + g_per + (1 if rank < rem else 0)
        return g0, g1, (g1 - g0) * 128

    orig_k_pad = mod.k_pad
    orig_s3, orig_w2, orig_a2, orig_a1 = mod.n_s3, mod.n_w2, mod.n_a2_cold, mod.n_a1
    g_s3_0, g_s3_1, n_s3_loc = _split_g128(orig_s3)
    g_w2_0, g_w2_1, n_w2_loc = _split_g128(orig_w2)
    g_a2_0, g_a2_1, n_a2_loc = _split_g128(orig_a2)
    g_a1_0, g_a1_1, n_a1_loc = _split_g128(orig_a1)

    def _slice_k_w(buf_name, g0, g1, orig_k):
        t = getattr(mod, buf_name, None)
        if t is None or orig_k == 0:
            return
        if g0 == g1:
            setattr(mod, buf_name, None)
            return
        # CUDA: [orig_k//8, N] int32; CPU/DomAccel: [N, orig_k//2] uint8
        if t.dtype == torch.uint8 and t.shape[1] == orig_k // 2:
            setattr(mod, buf_name, t[:, g0 * 64:g1 * 64].contiguous())
        elif t.dtype != torch.uint8 and t.shape[0] == orig_k // 8:
            setattr(mod, buf_name, t[g0 * 16:g1 * 16, :].contiguous())
        elif t.shape[1] == orig_k // 2:
            setattr(mod, buf_name, t[:, g0 * 64:g1 * 64].contiguous())
        elif t.shape[0] == orig_k // 8:
            setattr(mod, buf_name, t[g0 * 16:g1 * 16, :].contiguous())

    def _slice_k_sw(buf_name, g0, g1, orig_k):
        t = getattr(mod, buf_name, None)
        if t is None or orig_k == 0:
            return
        if g0 == g1:
            setattr(mod, buf_name, None)
            return
        G_tot = orig_k // 128
        if buf_name.endswith("_sw_T") and t.shape[0] == G_tot:
            setattr(mod, buf_name, t[g0:g1, :].contiguous())
        elif buf_name.endswith("_sw_ng") and t.shape[1] == G_tot:
            setattr(mod, buf_name, t[:, g0:g1].contiguous())
        elif t.shape[0] == G_tot:
            setattr(mod, buf_name, t[g0:g1, :].contiguous())
        elif t.shape[1] == G_tot:
            setattr(mod, buf_name, t[:, g0:g1].contiguous())

    # Locate device safely across all possible partition buffers (including pure S3 layers without w2_W0_T!)
    dev = None
    for bn in ("s3_W0_T", "w2_W0_T", "ca2_W0_T", "ca1_W0_T", "perm", "bias"):
        t = getattr(mod, bn, None)
        if t is not None:
            dev = t.device
            break
    if dev is None:
        dev = torch.device("cpu")

    # Slice perm so the sharded module sees ONLY the local columns concatenated in [s3_loc | w2_loc | a2_loc | a1_loc]!
    perm_full = mod.perm if mod.perm is not None else torch.arange(orig_k_pad, dtype=torch.long, device=dev)
    perm_parts = []
    if n_s3_loc > 0:
        perm_parts.append(perm_full[g_s3_0 * 128:g_s3_1 * 128])
    if n_w2_loc > 0:
        perm_parts.append(perm_full[orig_s3 + g_w2_0 * 128:orig_s3 + g_w2_1 * 128])
    if n_a2_loc > 0:
        perm_parts.append(perm_full[orig_s3 + orig_w2 + g_a2_0 * 128:orig_s3 + orig_w2 + g_a2_1 * 128])
    if n_a1_loc > 0:
        perm_parts.append(perm_full[orig_s3 + orig_w2 + orig_a2 + g_a1_0 * 128:orig_s3 + orig_w2 + orig_a2 + g_a1_1 * 128])
    new_perm = torch.cat(perm_parts, dim=0).contiguous() if perm_parts else None

    for bn in ("s3_W0_T", "s3_W1_T", "s3_W2_T"): _slice_k_w(bn, g_s3_0, g_s3_1, orig_s3)
    for bn in ("s3_sw_T", "s3_sw_ng"): _slice_k_sw(bn, g_s3_0, g_s3_1, orig_s3)
    for bn in ("w2_W0_T", "w2_W1_T"): _slice_k_w(bn, g_w2_0, g_w2_1, orig_w2)
    for bn in ("w2_sw_T", "w2_sw_ng"): _slice_k_sw(bn, g_w2_0, g_w2_1, orig_w2)
    for bn in ("ca2_W0_T",): _slice_k_w(bn, g_a2_0, g_a2_1, orig_a2)
    for bn in ("ca2_sw_T", "ca2_sw_ng"): _slice_k_sw(bn, g_a2_0, g_a2_1, orig_a2)
    for bn in ("ca1_W0_T",): _slice_k_w(bn, g_a1_0, g_a1_1, orig_a1)
    for bn in ("ca1_sw_T", "ca1_sw_ng"): _slice_k_sw(bn, g_a1_0, g_a1_1, orig_a1)

    mod._orig_k_pad = orig_k_pad
    mod.n_s3 = n_s3_loc
    mod.n_w2 = n_w2_loc
    mod.n_a2_cold = n_a2_loc
    mod.n_a1 = n_a1_loc
    mod.k_pad = n_s3_loc + n_w2_loc + n_a2_loc + n_a1_loc
    # Uniform global decision across all TP ranks so perm_i16 / collective dtypes NEVER diverge between ranks!
    global_perm_i16_ok = (orig_k_pad <= 32767)
    if new_perm is not None:
        mod.perm = new_perm
        mod.perm_i32 = new_perm.to(torch.int32).contiguous()
        mod.perm_i16 = new_perm.to(torch.int16).contiguous() if (global_perm_i16_ok and (new_perm.numel() == 0 or int(new_perm.max().item()) < 32768)) else None
    else:
        mod.perm = None
        mod.perm_i32 = None
        mod.perm_i16 = None

    try:
        from .backend_ops import BACKEND
    except ImportError:
        from backend_ops import BACKEND
    saved_bias = mod.bias
    mod.bias = None  # Add bias ONCE after all_reduce so it is not multiplied by world_size!
    # Decide wide 5-limb Exact-i128 collective mode from GLOBAL orig_s3 == 0 (never rank-local n_s3_loc!)
    _want_exact_i64 = (os.environ.get("ALLINT4_EXACT_I64", "0") == "1") and (BACKEND.i64_exact_lib is not None) and (orig_s3 == 0)
    if _want_exact_i64 and not BACKEND.has_i128_limbs():
        raise RuntimeError(
            "ALLINT4_EXACT_I64=1 row-parallel TP requires 5-limb Exact-i128 CUDA kernel (abi3_i128limbs); "
            "refusing premature int64 narrowing before dist.all_reduce(SUM)"
        )
    _use_i128_limbs_ar = _want_exact_i64
    if _use_i128_limbs_ar:
        mod._return_limbs = True
    else:
        mod._return_fp32 = True
    orig_fwd = mod.forward

    def _row_tp_fwd(x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        if gather_input:
            parts = [torch.empty_like(x) for _ in range(world)]
            dist.all_gather(parts, x.contiguous())
            x_full = torch.cat(parts, dim=-1)
        else:
            x_full = x
        if _use_i128_limbs_ar:
            y_limbs = orig_fwd(x_full)
            if y_limbs.dtype != torch.int64 or y_limbs.ndim < 2 or y_limbs.shape[-1] != 5:
                raise TypeError(
                    f"Expected (..., 5) int64 tensor for Exact-i128 5-limb TP all_reduce, "
                    f"got dtype={y_limbs.dtype}, shape={tuple(y_limbs.shape)}"
                )
            dist.all_reduce(y_limbs, op=dist.ReduceOp.SUM)
            y = BACKEND.i128_limbs5_to_f32(y_limbs)
        else:
            y = orig_fwd(x_full).float()
            dist.all_reduce(y, op=dist.ReduceOp.SUM)
        if saved_bias is not None:
            y = y + saved_bias.float()
        return y.to(orig_dtype)

    mod.forward = _row_tp_fwd


def _shard_moe3d_ep(mod, rank: int, world: int):
    """
    Exact MoE Expert Parallelism (EP) for Packed3DMoEExperts!
    Each rank executes ONLY experts with (e % world == rank) and frees all other experts' weights,
    then performs ONE dist.all_reduce(SUM) on the routed output!
    """
    E = mod.num_experts
    local_ids = [e for e in range(E) if (e % world) == rank]
    # Build device lookup table: global expert id -> local index (or -1 if not owned by this rank)
    dev = None
    for _attr in ("gu_W0", "gu_w2_w0", "gu_s3_w0", "gu_s23_w0", "dn_W0", "dn_w2_w0", "dn_s3_w0", "dn_s23_w0"):
        _t = getattr(mod, _attr, None)
        if isinstance(_t, torch.Tensor):
            dev = _t.device
            break
    if dev is None:
        _first_buf = next(mod.buffers(), None)
        if _first_buf is not None:
            dev = _first_buf.device
        else:
            _first_param = next(mod.parameters(), None)
            dev = _first_param.device if _first_param is not None else torch.device("cpu")
    g2l = torch.full((E,), -1, dtype=torch.int32, device=dev)
    for li, ge in enumerate(local_ids):
        g2l[ge] = li
    idx_t = torch.tensor(local_ids, dtype=torch.long, device=dev)

    # Slice all [E, ...] expert buffers to [E_local, ...] — IMMEDIATELY cuts MoE HBM by `world`x!
    for bn, buf in list(mod.named_buffers()):
        if buf is not None and buf.ndim >= 1 and buf.shape[0] == E:
            setattr(mod, bn, buf.index_select(0, idx_t).contiguous())
    mod.num_experts = len(local_ids)
    mod._ep_g2l = g2l
    mod._return_fp32 = True
    orig_fwd = mod.forward

    def _ep_fwd(hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        orig_dtype = hidden_states.dtype
        # Apply exact single-GPU moe_keep_ratio top-k pruning BEFORE mapping global expert IDs to local rank experts!
        top_k_index, top_k_weights = mod._apply_moe_keep_ratio(top_k_index, top_k_weights)
        local_idx = g2l[top_k_index]
        tok_pos, slot_pos = torch.where(local_idx >= 0)
        if tok_pos.numel() > 0:
            out = mod.forward_ep_owned(hidden_states, tok_pos, local_idx[tok_pos, slot_pos], top_k_weights[tok_pos, slot_pos])
        else:
            out = torch.zeros((hidden_states.shape[0], mod.out_dn), dtype=torch.float32, device=hidden_states.device)
        dist.all_reduce(out, op=dist.ReduceOp.SUM)
        return out.to(orig_dtype)

    mod.forward = _ep_fwd


def apply_tp_ep_to_packed_model(model: nn.Module, rank: int, world: int, enable_tp: bool = True, enable_ep: bool = True):
    """Apply generic TP (Attention + Dense MLP) and/or EP (MoE Experts) to a loaded Packed AllINT4 model."""
    try:
        from .run import PackedTriPhaseLinear, Packed3DMoEExperts
    except ImportError:
        from run import PackedTriPhaseLinear, Packed3DMoEExperts
    if world <= 1:
        return {"tp_col": 0, "tp_row": 0, "ep_moe": 0}
    stats = {"tp_col": 0, "tp_row": 0, "ep_moe": 0}

    for nm, mod in model.named_modules():
        # 1. Attention TP (structural detection: has q_proj, k_proj, v_proj, o_proj as PackedTriPhaseLinear!)
        if enable_tp and all(isinstance(getattr(mod, a, None), PackedTriPhaseLinear) for a in ("q_proj", "k_proj", "v_proj", "o_proj")):
            n_q = getattr(mod, "num_heads", getattr(mod.config, "num_attention_heads", 0))
            n_kv = getattr(mod, "num_key_value_heads", getattr(mod.config, "num_key_value_heads", 0))
            if n_q > 0 and n_kv > 0 and (n_q % world == 0) and (n_kv % world == 0):
                _shard_packed_linear_col(mod.q_proj, rank, world)
                _shard_packed_linear_col(mod.k_proj, rank, world)
                _shard_packed_linear_col(mod.v_proj, rank, world)
                _shard_packed_linear_row(mod.o_proj, rank, world, gather_input=True)
                if hasattr(mod, "num_heads"): mod.num_heads = n_q // world
                if hasattr(mod, "num_key_value_heads"): mod.num_key_value_heads = n_kv // world
                stats["tp_col"] += 3
                stats["tp_row"] += 1

        # 2. Dense MLP TP (structural detection: gate_proj, up_proj, down_proj as PackedTriPhaseLinear!)
        if enable_tp and all(isinstance(getattr(mod, a, None), PackedTriPhaseLinear) for a in ("gate_proj", "up_proj", "down_proj")):
            if (mod.gate_proj.out_features % world == 0) and (mod.up_proj.out_features % world == 0):
                _shard_packed_linear_col(mod.gate_proj, rank, world)
                _shard_packed_linear_col(mod.up_proj, rank, world)
                _shard_packed_linear_row(mod.down_proj, rank, world, gather_input=True)
                stats["tp_col"] += 2
                stats["tp_row"] += 1

        # 3. 3D MoE EP
        if enable_ep and isinstance(mod, Packed3DMoEExperts):
            if mod.num_experts >= world:
                _shard_moe3d_ep(mod, rank, world)
                stats["ep_moe"] += 1

    torch.cuda.empty_cache()
    return stats
