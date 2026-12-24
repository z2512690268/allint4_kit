"""
Regression tests for Codex Round 9 Group 3 (Inference & KV Cache P1s):
  - R9-P1-06: Embedding FP32 row scales (2^24 & 2^-25 round-trip + legacy FP16 validation)
  - R9-P1-07: Immutable _ProxyUnsqueezed.expand + exact PyTorch repeat_interleave(dim=None / -3 / non-head)
  - R9-P1-08: Transactional 17-block consolidation on OOM + immediate rope_dims validation
  - R9-P1-13: Transformers 5.x ALL_MASK_ATTENTION_FUNCTIONS registration (2D padding mask on Llama & Qwen3)
  - R9-P1-14: Overflow-safe canonical V-scale rounding `(vmax*0.5 - vmin*0.5)/7.5` (24.375 -> 1.625)
"""
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    DynamicCache,
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
    Qwen3Config,
    Qwen3ForCausalLM,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from allint4.inference.backend_ops import portable_blk32_e5m3_q2p2_sdpa
from allint4.inference.kv_cache import (
    AllINT4DynamicCache,
    AllINT4KVLayer,
    AllINT4KVProxy,
    compute_kv_sealed_block_bytes,
    compute_minmax_u4_e5m3_scale,
)
from allint4.inference.run import load_packed_model, make_allint4_cache


def _save_tiny_tokenizer(path: Path):
    tokens = ["<unk>", "<pad>", "<s>", "</s>"] + [chr(i) for i in range(33, 127)]
    tok = Tokenizer(models.WordLevel(dict(zip(tokens, range(len(tokens)))), unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token=tokens[0],
        pad_token=tokens[1],
        bos_token=tokens[2],
        eos_token=tokens[3],
        model_input_names=["input_ids", "attention_mask"],
    )
    fast.save_pretrained(path)


def _convert_ckpt(src_dir: Path, dst_dir: Path):
    _save_tiny_tokenizer(src_dir)
    env = dict(os.environ, HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")
    res = subprocess.run(
        [sys.executable, str(ROOT / "allint4/inference/convert.py"), "--model", str(src_dir), "--out", str(dst_dir)],
        cwd=ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert res.returncode == 0, f"convert.py failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


# ---------------------------------------------------------------------------
# R9-P1-06: Embedding scale precision & validation
# ---------------------------------------------------------------------------
def test_r9_p1_06_embedding_extreme_scale_roundtrip_and_legacy_validation():
    with TemporaryDirectory() as d:
        src, packed = Path(d) / "src", Path(d) / "packed"
        torch.manual_seed(106)
        cfg = LlamaConfig(
            vocab_size=128,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
        )
        model = LlamaForCausalLM(cfg).to(torch.bfloat16).eval()
        with torch.no_grad():
            model.model.embed_tokens.weight[5].fill_(float(2.0 ** 24))
            model.model.embed_tokens.weight[6].fill_(float(2.0 ** -25))
            model.model.embed_tokens.weight[7].zero_()
            model.model.embed_tokens.weight[8].fill_(float(-(2.0 ** -120)))
            model.model.embed_tokens.weight[9].fill_(float(2.0 ** 100))
        model.save_pretrained(src)

        _convert_ckpt(src, packed)
        st_path = packed / "model_allint4.safetensors"
        raw_tensors = load_file(str(st_path))
        sc_key = "__emb_sc__.model.embed_tokens.weight"
        assert sc_key in raw_tensors
        assert raw_tensors[sc_key].dtype == torch.float32
        assert torch.isfinite(raw_tensors[sc_key]).all()

        loaded, _, _ = load_packed_model(str(packed), torch.device("cpu"))
        ew = loaded.model.embed_tokens.weight.detach()
        assert torch.isfinite(ew).all(), "Loaded embedding contains Inf/NaN!"
        assert torch.all(ew[5] == torch.tensor(2.0 ** 24, dtype=torch.bfloat16)), f"Row 5 mismatch: {ew[5][:4]}"
        assert torch.all(ew[6] == torch.tensor(2.0 ** -25, dtype=torch.bfloat16)), f"Row 6 mismatch: {ew[6][:4]}"
        assert torch.all(ew[7] == 0.0), f"Zero row corrupted: {ew[7][:4]}"
        assert torch.all(ew[8] == torch.tensor(-(2.0 ** -120), dtype=torch.bfloat16))
        assert torch.all(ew[9] == torch.tensor(2.0 ** 100, dtype=torch.bfloat16))

        # Legacy valid FP16 scale checkpoint still loads cleanly
        legacy_ok = Path(d) / "legacy_ok"
        legacy_ok.mkdir()
        for f in packed.iterdir():
            if f.name != "model_allint4.safetensors":
                (legacy_ok / f.name).write_bytes(f.read_bytes())
        t_ok = dict(raw_tensors)
        t_ok["__emb_q8__.model.embed_tokens.weight"] = torch.ones_like(t_ok["__emb_q8__.model.embed_tokens.weight"])
        t_ok[sc_key] = torch.full_like(t_ok[sc_key], 0.01, dtype=torch.float16)
        save_file(t_ok, str(legacy_ok / "model_allint4.safetensors"))
        m_ok, _, _ = load_packed_model(str(legacy_ok), torch.device("cpu"))
        assert torch.isfinite(m_ok.model.embed_tokens.weight).all()

        # Legacy FP16 overflow (Inf scale from 2^24) MUST be rejected
        legacy_inf = Path(d) / "legacy_inf"
        legacy_inf.mkdir()
        for f in packed.iterdir():
            if f.name != "model_allint4.safetensors":
                (legacy_inf / f.name).write_bytes(f.read_bytes())
        t_inf = dict(raw_tensors)
        t_inf[sc_key] = raw_tensors[sc_key].to(torch.float16)  # row 5 -> Inf, row 6 -> 0.0
        save_file(t_inf, str(legacy_inf / "model_allint4.safetensors"))
        with pytest.raises(ValueError, match="non-finite|negative"):
            load_packed_model(str(legacy_inf), torch.device("cpu"))

        # Legacy FP16 underflow (0.0 scale on non-zero q8 row from 2^-25) MUST be rejected
        legacy_zero = Path(d) / "legacy_zero"
        legacy_zero.mkdir()
        for f in packed.iterdir():
            if f.name != "model_allint4.safetensors":
                (legacy_zero / f.name).write_bytes(f.read_bytes())
        t_zero = dict(t_ok)
        sc_z = t_ok[sc_key].clone()
        sc_z[6] = 0.0  # q8 row 6 is all 1s (non-zero!)
        t_zero[sc_key] = sc_z
        save_file(t_zero, str(legacy_zero / "model_allint4.safetensors"))
        with pytest.raises(ValueError, match="underflowed to zero"):
            load_packed_model(str(legacy_zero), torch.device("cpu"))


# ---------------------------------------------------------------------------
# R9-P1-07: Immutable _ProxyUnsqueezed.expand & exact repeat_interleave
# ---------------------------------------------------------------------------
def test_r9_p1_07_proxy_unsqueezed_expand_immutable():
    torch.manual_seed(107)
    layer = AllINT4KVLayer(rope_dims=16)
    k = torch.randn(1, 2, 1, 32, dtype=torch.bfloat16)
    v = torch.randn(1, 2, 1, 32, dtype=torch.bfloat16)
    kp, _ = layer.update(k, v)

    u = kp[:, :, None, :, :]
    a = u.expand(1, 2, 2, 1, 32)
    b = u.expand(1, 2, 3, 1, 32)

    assert a is not b
    assert a is not u
    assert b is not u
    assert u.shape == torch.Size((1, 2, 1, 1, 32))
    assert a.shape == torch.Size((1, 2, 2, 1, 32))
    assert b.shape == torch.Size((1, 2, 3, 1, 32))

    # Both sibling reshapes must succeed independently!
    ra = a.reshape(1, 4, 1, 32)
    rb = b.reshape(1, 6, 1, 32)
    assert isinstance(ra, AllINT4KVProxy) and ra.shape == torch.Size((1, 4, 1, 32))
    assert isinstance(rb, AllINT4KVProxy) and rb.shape == torch.Size((1, 6, 1, 32))

    dense = kp.materialize()
    assert torch.equal(ra.materialize(), dense[:, :, None, :, :].expand(1, 2, 2, 1, 32).reshape(1, 4, 1, 32))
    assert torch.equal(rb.materialize(), dense[:, :, None, :, :].expand(1, 2, 3, 1, 32).reshape(1, 6, 1, 32))

    # Re-expanding already-expanded non-singleton dim 2 from 2 -> 3 must fail like PyTorch
    with pytest.raises(ValueError):
        a.expand(1, 2, 3, 1, 32)
    # Expanding with -1 preserves cur_r=2
    a2 = a.expand(1, 2, -1, 1, 32)
    assert a2 is not a and a2.shape == torch.Size((1, 2, 2, 1, 32))


def test_r9_p1_07_proxy_repeat_interleave_exact_pytorch_semantics():
    torch.manual_seed(1072)
    layer = AllINT4KVLayer(rope_dims=16)
    k = torch.randn(1, 1, 32, 32, dtype=torch.bfloat16)
    v = torch.randn(1, 1, 32, 32, dtype=torch.bfloat16)
    kp, vp = layer.update(k, v)
    kd, vd = kp.materialize(), vp.materialize()

    # Exact Counterexample 2: torch.repeat_interleave(p, 2) with dim=None -> flattened [2048]
    out_none = torch.repeat_interleave(kp, 2)
    ref_none = torch.repeat_interleave(kd, 2)
    assert isinstance(out_none, torch.Tensor)
    assert out_none.shape == torch.Size((2048,))
    assert torch.equal(out_none, ref_none)

    # Method call without dim and keyword-arg call both match PyTorch dim=None
    assert torch.equal(kp.repeat_interleave(2), ref_none)
    assert torch.equal(torch.repeat_interleave(input=vp, repeats=2), torch.repeat_interleave(vd, 2))

    # dim=1 and dim=-3 stay zero-copy AllINT4KVProxy and match dense
    for d_arg in (1, -3):
        rep_p = torch.repeat_interleave(kp, 3, dim=d_arg)
        assert isinstance(rep_p, AllINT4KVProxy)
        assert rep_p.shape == torch.Size((1, 3, 32, 32))
        assert torch.equal(rep_p.materialize(), torch.repeat_interleave(kd, 3, dim=d_arg))

    # Non-head dims (0, 2, 3, -1) materialize cleanly and match dense
    for d_arg in (0, 2, 3, -1):
        out_d = torch.repeat_interleave(vp, 2, dim=d_arg)
        ref_d = torch.repeat_interleave(vd, 2, dim=d_arg)
        assert isinstance(out_d, torch.Tensor)
        assert out_d.shape == ref_d.shape
        assert torch.equal(out_d, ref_d)


# ---------------------------------------------------------------------------
# R9-P1-08: Transactional OOM consolidation & immediate rope_dims validation
# ---------------------------------------------------------------------------
def test_r9_p1_08_oom_during_17_block_consolidation_is_transactional():
    torch.manual_seed(108)
    layer = AllINT4KVLayer(rope_dims=16)
    ref = AllINT4KVLayer(rope_dims=16)

    blocks = [(torch.randn(1, 1, 32, 32, dtype=torch.bfloat16), torch.randn(1, 1, 32, 32, dtype=torch.bfloat16)) for _ in range(17)]
    for i in range(16):
        layer.update(*blocks[i])
        ref.update(*blocks[i])
    assert (layer.seq_len, layer.n_full_blocks, len(layer._v_q0)) == (512, 16, 16)

    real_cat = torch.cat

    def _oom_on_17(tensors, *args, **kwargs):
        if len(tensors) == 17:
            raise torch.OutOfMemoryError("injected OOM on 17-tensor consolidation")
        return real_cat(tensors, *args, **kwargs)

    with patch("torch.cat", side_effect=_oom_on_17):
        with pytest.raises(torch.OutOfMemoryError):
            layer.update(*blocks[16])

    # State after OOM MUST remain strictly (512, 16) with all lists length 16!
    assert (layer.seq_len, layer.n_full_blocks) == (512, 16)
    assert len(layer._v_q0) == 16
    assert len(layer._v_s) == 16
    assert len(layer._v_min) == 16
    assert len(layer._kb_q0) == 16
    assert len(layer._kr_q0) == 16
    assert layer.k_tail is None and layer.v_tail is None

    # Retry succeeds and matches clean reference 100% bit-for-bit!
    layer.update(*blocks[16])
    ref.update(*blocks[16])
    assert (layer.seq_len, layer.n_full_blocks) == (544, 17)
    assert (ref.seq_len, ref.n_full_blocks) == (544, 17)
    assert len(layer._v_q0) == 1
    k_blk_l, k_tok_l, vq_l, vs_l, vz_l = layer.unpack_chunk(0, 544)
    k_blk_r, k_tok_r, vq_r, vs_r, vz_r = ref.unpack_chunk(0, 544)
    assert torch.equal(k_blk_l, k_blk_r)
    assert torch.equal(k_tok_l, k_tok_r)
    assert torch.equal(vq_l, vq_r)
    assert torch.equal(vs_l, vs_r)
    assert torch.equal(vz_l, vz_r)


def test_r9_p1_08_consolidate_all_midway_oom_preserves_consistency():
    layer = AllINT4KVLayer(rope_dims=16)
    for _ in range(3):
        z = torch.zeros(1, 1, 32, 32, dtype=torch.bfloat16)
        layer.update(z, z.clone())
    assert len(layer._kb_q0) == 3 and len(layer._v_q0) == 3

    real_cat = torch.cat
    calls = {"n": 0}

    def _oom_second_cat(tensors, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise torch.OutOfMemoryError("mid-consolidation OOM")
        return real_cat(tensors, *args, **kwargs)

    with patch("torch.cat", side_effect=_oom_second_cat):
        with pytest.raises(torch.OutOfMemoryError):
            layer.consolidate_all()

    # None of the lists may be partially consolidated!
    assert len(layer._kb_q0) == 3
    assert len(layer._kb_s) == 3
    assert len(layer._kb_min) == 3
    assert len(layer._kr_q0) == 3
    assert len(layer._v_q0) == 3
    assert len(layer._v_s) == 3
    assert len(layer._v_min) == 3


def test_r9_p1_08_invalid_rope_dims_rejected_immediately():
    with pytest.raises(ValueError, match="even rope_dims"):
        AllINT4KVLayer(rope_dims=1)
    with pytest.raises(ValueError, match="even rope_dims"):
        AllINT4DynamicCache(rope_dims=1)
    with pytest.raises(ValueError, match="even rope_dims"):
        AllINT4KVLayer(rope_dims=-2)
    with pytest.raises(ValueError, match="even rope_dims"):
        compute_kv_sealed_block_bytes(32, 1)

    # Even if mutated after construction, first 1-token update rejects immediately before accepting ANY token!
    layer = AllINT4KVLayer(rope_dims=16)
    layer.rope_dims = 1
    k1 = torch.zeros(1, 1, 1, 32, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="even rope_dims"):
        layer.update(k1, k1.clone())
    assert layer.seq_len == 0
    assert not layer.is_initialized
    assert layer.k_tail is None


# ---------------------------------------------------------------------------
# R9-P1-13: 2D attention_mask on packed Llama & Qwen3 across all 3 cache modes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("arch", ["llama", "qwen3", "qwen3_sliding"])
def test_r9_p1_13_2d_attention_mask_exact_zero_leakage(arch):
    with TemporaryDirectory() as d:
        src, packed = Path(d) / "src", Path(d) / "packed"
        torch.manual_seed(113)
        if arch == "llama":
            cfg = LlamaConfig(
                vocab_size=128,
                hidden_size=128,
                intermediate_size=256,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=32,
            )
            model_cls = LlamaForCausalLM
        elif arch == "qwen3":
            cfg = Qwen3Config(
                vocab_size=128,
                hidden_size=128,
                intermediate_size=256,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=32,
            )
            model_cls = Qwen3ForCausalLM
        else:
            cfg = Qwen3Config(
                vocab_size=128,
                hidden_size=128,
                intermediate_size=256,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=32,
                use_sliding_window=True,
                sliding_window=4,
                max_window_layers=1,
            )
            model_cls = Qwen3ForCausalLM

        model_cls(cfg).to(torch.bfloat16).eval().save_pretrained(src)
        _convert_ckpt(src, packed)
        model, _, _ = load_packed_model(str(packed), torch.device("cpu"))

        ids_a = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long)
        ids_b = torch.tensor([[1, 21, 3, 4, 5, 6, 7, 8]], dtype=torch.long)
        mask_2d = torch.tensor([[1, 0, 1, 1, 1, 1, 1, 1]], dtype=torch.long)
        visible_idx = [0, 2, 3, 4, 5, 6, 7]

        with torch.no_grad():
            # Unmasked baseline MUST differ when index 1 changes (proves model is sensitive to token 1)
            out_nomask_a = model(ids_a, use_cache=False).logits
            out_nomask_b = model(ids_b, use_cache=False).logits
            assert (out_nomask_a[:, -1] - out_nomask_b[:, -1]).abs().max().item() > 1e-4

            # All 3 cache modes: dense (use_cache=False), HF DynamicCache, AllINT4DynamicCache
            for mode in ("dense", "dynamic", "allint4"):
                if mode == "dense":
                    la = model(ids_a, attention_mask=mask_2d, use_cache=False).logits
                    lb = model(ids_b, attention_mask=mask_2d, use_cache=False).logits
                elif mode == "dynamic":
                    la = model(ids_a, attention_mask=mask_2d, past_key_values=DynamicCache(), use_cache=True).logits
                    lb = model(ids_b, attention_mask=mask_2d, past_key_values=DynamicCache(), use_cache=True).logits
                else:
                    la = model(ids_a, attention_mask=mask_2d, past_key_values=make_allint4_cache(model), use_cache=True).logits
                    lb = model(ids_b, attention_mask=mask_2d, past_key_values=make_allint4_cache(model), use_cache=True).logits

                vis_diff = (la[:, visible_idx] - lb[:, visible_idx]).abs().max().item()
                assert vis_diff == 0.0, f"[{arch}/{mode}] Masked token 1 leaked into visible logits: diff={vis_diff}"
                # Output with 2D mask must actually differ from unmasked output
                vs_nomask = (la[:, -1] - out_nomask_a[:, -1]).abs().max().item()
                assert vs_nomask > 1e-4, f"[{arch}/{mode}] 2D attention_mask had no effect!"

            # Explicit 4D boolean mask masking index 1 also gives exact 0.0 leakage
            t_len = ids_a.shape[1]
            m4d = torch.tril(torch.ones((1, 1, t_len, t_len), dtype=torch.bool))
            m4d[:, :, :, 1] = False
            l4a = model(ids_a, attention_mask=m4d, use_cache=False).logits
            l4b = model(ids_b, attention_mask=m4d, use_cache=False).logits
            assert (l4a[:, visible_idx] - l4b[:, visible_idx]).abs().max().item() == 0.0

        # Verify nested native HF model inside a hook on packed model remains 100% native
        native = model_cls(cfg).to(torch.bfloat16).eval()
        with torch.no_grad():
            native_ref = native(ids_a, attention_mask=mask_2d, use_cache=False).logits
        captured = {}

        def _hook(_mod, _args, _out):
            with torch.no_grad():
                captured["native_logits"] = native(ids_a, attention_mask=mask_2d, use_cache=False).logits
                captured["active_rd"] = torch.nn.functional._allint4_active_rd.get()

        h = model.model.register_forward_hook(_hook)
        try:
            with torch.no_grad():
                _ = model(ids_a, attention_mask=mask_2d, use_cache=False)
        finally:
            h.remove()
        assert captured["active_rd"] is None
        assert torch.equal(captured["native_logits"], native_ref)


# ---------------------------------------------------------------------------
# R9-P1-14: Canonical overflow-safe E5M3 V-scale rounding
# ---------------------------------------------------------------------------
def test_r9_p1_14_v_scale_rounding_and_overflow_safety():
    # Exact counterexample: [0, 24.375, 8, 0, ...] -> span = 24.375, 24.375 / 15.0 = 1.625 exact E5M3!
    v = torch.zeros(1, 1, 32, 32, dtype=torch.float32)
    v[:, :, :, 1] = 24.375
    v[:, :, :, 2] = 8.0
    k = torch.zeros_like(v)

    vmin, vmax = v.amin(dim=-1, keepdim=True), v.amax(dim=-1, keepdim=True)
    sc = compute_minmax_u4_e5m3_scale(vmin, vmax)
    assert torch.all(sc == 1.625), f"Expected exact 1.625, got {sc.unique().tolist()}"

    # Sealed 32-token block in AllINT4KVLayer must produce exact 1.625
    layer_sealed = AllINT4KVLayer(rope_dims=16)
    layer_sealed.update(k, v)
    _, _, _, vs_sealed, _ = layer_sealed.unpack_chunk(0, 32)
    assert torch.all(vs_sealed == 1.625), f"Sealed V scale expected 1.625, got {vs_sealed.unique().tolist()}"

    # Unsealed tail (<32 tokens) in AllINT4KVLayer must ALSO produce exact 1.625
    layer_tail = AllINT4KVLayer(rope_dims=16)
    layer_tail.update(k[:, :, :8, :], v[:, :, :8, :])
    _, _, _, vs_tail, _ = layer_tail.unpack_chunk(0, 8)
    assert torch.all(vs_tail == 1.625), f"Tail V scale expected 1.625, got {vs_tail.unique().tolist()}"

    # Overflow safety on extreme spans (+-2^125, +-3e38)
    for mag in (2.0 ** 125, 3.0e38):
        mn = torch.tensor([-mag], dtype=torch.float32)
        mx = torch.tensor([mag], dtype=torch.float32)
        sc_ext = compute_minmax_u4_e5m3_scale(mn, mx)
        assert torch.isfinite(sc_ext).all() and sc_ext.item() == 122880.0

    # End-to-end SDPA parity on exact R9-P1-14 counterexample (D=32, Q=K=0, 32 V rows [0, 24.375, 8, 0, ...])
    q = torch.zeros(1, 1, 1, 32, dtype=torch.float32)
    layer_sdpa = AllINT4KVLayer(rope_dims=16)
    kp, vp = layer_sdpa.update(k, v)
    out_dense = portable_blk32_e5m3_q2p2_sdpa(q, k, v, rope_dims=16, is_causal=False, scale=1.0)
    out_cache = portable_blk32_e5m3_q2p2_sdpa(q, kp, vp, rope_dims=16, is_causal=False, scale=1.0)
    assert torch.equal(out_dense, out_cache), (
        f"Dense vs physical KV cache SDPA mismatch on 24.375 counterexample: "
        f"max_diff={(out_dense - out_cache).abs().max().item()}"
    )
