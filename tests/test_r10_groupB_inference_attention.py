#!/usr/bin/env python3
"""
Round 10 Group B Surgical Fix Regression Suite:
  - P1-05: Strict __emb_q8__ dtype/rank/shape validation in allint4/inference/run.py
  - P1-06: Transactional AllINT4DynamicCache.update() (zero partial layer mutation on error/OOM)
  - P1-09: 2-Band Independent-Exponent Pure-FP32 Shewchuk accumulator in CUDA decode/prefill/Split-K
  - P1-10: General 2D/4D padding & sliding-window masks on AllINT4DynamicCache across T=31..65 prefill+decode
  - P1-11: PyTorch 2.9.1 safe two-half _safe_ldexp (zero 0*Inf->NaN on subnormals down to 2^-149)
  - P1-12: Exact zero-span V (vmax==vmin -> v_scale=0.0, E5M3 0x00==0.0) & exact 0.0 / +-2^-149 outputs
  - P1-13: Shift-invariant (raw_dot - m_raw)*scale + attn_mask for arbitrary finite scales (+-1..+-FLT_MAX)
  - P1-14: Direct sealed 2-slice RoPE nibble dot in portable & DomAccel matching CUDA (zero RoPE re-quant!)
"""
import importlib.util
import itertools
import math
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import types
from fractions import Fraction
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

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from allint4.inference import backend_ops as bo
from allint4.inference.kv_cache import (
    AllINT4DynamicCache,
    AllINT4KVLayer,
    compute_minmax_u4_e5m3_scale,
)
from allint4.inference.run import load_packed_model, make_allint4_cache


def _save_tiny_tokenizer(path: pathlib.Path):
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


def _convert_ckpt(src_dir: pathlib.Path, dst_dir: pathlib.Path):
    _save_tiny_tokenizer(src_dir)
    env = dict(os.environ, HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "allint4/inference/convert.py"), "--model", str(src_dir), "--out", str(dst_dir)],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert res.returncode == 0, f"convert.py failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def _load_dom_accel_module(mod_name: str = "dom_accel_triton_ops_r10_test"):
    had_triton = "triton" in sys.modules
    had_tl = "triton.language" in sys.modules
    old_triton = sys.modules.get("triton")
    old_tl = sys.modules.get("triton.language")
    if not had_triton:
        fake_triton = types.ModuleType("triton")
        fake_triton.jit = lambda fn: fn
        fake_tl = types.ModuleType("triton.language")
        fake_tl.constexpr = int
        fake_triton.language = fake_tl
        sys.modules["triton"] = fake_triton
        sys.modules["triton.language"] = fake_tl
    try:
        spec = importlib.util.spec_from_file_location(
            mod_name,
            str(REPO_ROOT / "hardware" / "kernels" / "dom_accel_triton_ops.py"),
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if not had_triton:
            sys.modules.pop("triton", None)
            sys.modules.pop("triton.language", None)
        else:
            sys.modules["triton"] = old_triton
            if had_tl:
                sys.modules["triton.language"] = old_tl


def _build_packed_model(tmp_dir: pathlib.Path, arch: str):
    src = tmp_dir / f"src_{arch}"
    packed = tmp_dir / f"packed_{arch}"
    torch.manual_seed(1010)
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
        cls = LlamaForCausalLM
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
        cls = Qwen3ForCausalLM
    elif arch == "qwen3_sliding":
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
        cls = Qwen3ForCausalLM
    else:
        raise ValueError(arch)
    cls(cfg).to(torch.bfloat16).eval().save_pretrained(src)
    _convert_ckpt(src, packed)
    return packed


# =============================================================================
# P1-05: Strict __emb_q8__ dtype / rank / shape validation in run.py
# =============================================================================
def test_r10_p1_05_embedding_q8_strict_validation():
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        packed = _build_packed_model(root, "llama")
        st_path = packed / "model_allint4.safetensors"
        base_tensors = load_file(str(st_path))
        q8_key = "__emb_q8__.model.embed_tokens.weight"
        sc_key = "__emb_sc__.model.embed_tokens.weight"
        assert base_tensors[q8_key].dtype == torch.int8
        assert tuple(base_tensors[q8_key].shape) == (128, 128)

        def _make_variant(name: str, mutator):
            vdir = root / name
            vdir.mkdir()
            for f in packed.iterdir():
                if f.name != "model_allint4.safetensors":
                    (vdir / f.name).write_bytes(f.read_bytes())
            t = {k: v.clone() for k, v in base_tensors.items()}
            mutator(t)
            save_file(t, str(vdir / "model_allint4.safetensors"))
            return vdir

        # Counterexample (a): FP32 tensor with [2, 0] = 300.25 must be rejected!
        def _mut_fp32(t):
            bad = t[q8_key].float()
            bad[2, 0] = 300.25
            t[q8_key] = bad

        v_fp32 = _make_variant("bad_fp32", _mut_fp32)
        with pytest.raises(ValueError, match="int8"):
            load_packed_model(str(v_fp32), torch.device("cpu"))

        # Counterexample (b): Truncated [128, 1] q8 must be rejected (no silent broadcast)!
        def _mut_trunc(t):
            t[q8_key] = t[q8_key][:, :1].contiguous()

        v_trunc = _make_variant("bad_trunc", _mut_trunc)
        with pytest.raises(ValueError, match="shape mismatch"):
            load_packed_model(str(v_trunc), torch.device("cpu"))

        # Extra invalid cases: 1D q8, wrong vocab rows, mismatched sc length
        v_1d = _make_variant("bad_1d", lambda t: t.__setitem__(q8_key, t[q8_key].reshape(-1)))
        with pytest.raises(ValueError, match="rank"):
            load_packed_model(str(v_1d), torch.device("cpu"))

        v_rows = _make_variant(
            "bad_rows",
            lambda t: (t.__setitem__(q8_key, t[q8_key][:64].contiguous()), t.__setitem__(sc_key, t[sc_key][:64].contiguous())),
        )
        with pytest.raises(ValueError, match="shape mismatch"):
            load_packed_model(str(v_rows), torch.device("cpu"))

        v_sc_len = _make_variant("bad_sc", lambda t: t.__setitem__(sc_key, t[sc_key][:64].contiguous()))
        with pytest.raises(ValueError, match="scale shape mismatch"):
            load_packed_model(str(v_sc_len), torch.device("cpu"))

        # Legacy valid FP16 & BF16 __emb_sc__ with valid int8 [128, 128] q8 MUST still load & forward!
        for sc_dt in (torch.float32, torch.float16, torch.bfloat16):
            v_ok = _make_variant(
                f"ok_{str(sc_dt).split('.')[-1]}",
                lambda t, dt=sc_dt: (
                    t.__setitem__(q8_key, torch.ones_like(t[q8_key], dtype=torch.int8)),
                    t.__setitem__(sc_key, torch.full_like(t[sc_key], 0.01, dtype=dt)),
                ),
            )
            m_ok, _, _ = load_packed_model(str(v_ok), torch.device("cpu"))
            with torch.no_grad():
                logits = m_ok(torch.tensor([[1, 2]])).logits
            assert logits.shape == (1, 2, 128) and torch.isfinite(logits).all()


# =============================================================================
# P1-06: Transactional AllINT4DynamicCache.update()
# =============================================================================
def test_r10_p1_06_dynamic_cache_transactional_update():
    c = AllINT4DynamicCache(rope_dims=16)
    x = torch.zeros(1, 1, 1, 32)
    c.update(x, x, 0)
    assert len(c) == 1
    assert c.batch_size == 1
    assert c.get_seq_length(0) == 1

    # Exact Codex counterexample: invalid head_dim=7 on layer 1 MUST NOT append empty layer 1!
    with pytest.raises(ValueError):
        c.update(x[..., :7], x[..., :7], 1)
    assert len(c) == 1
    assert c.batch_size == 1
    assert c.get_seq_length(0) == 1

    # Cross-layer batch_size mismatch (B=2 vs existing B=1) MUST reject without mutating self.layers
    x_b2 = torch.zeros(2, 1, 1, 32)
    with pytest.raises(ValueError, match="batch_size"):
        c.update(x_b2, x_b2, 1)
    assert len(c) == 1
    assert c.batch_size == 1

    # Invalid layer_idx rejected without mutating
    for bad_idx in (-1, True, "0"):
        with pytest.raises(ValueError):
            c.update(x, x, bad_idx)
    assert len(c) == 1 and c.batch_size == 1

    # OOM during new layer creation (tail clone AND 32-token sealing) leaves cache 100% unchanged!
    x32 = torch.randn(1, 1, 32, 32)
    with patch.object(AllINT4KVLayer, "_prepare_sealed_blocks", side_effect=torch.OutOfMemoryError("oom")):
        with pytest.raises(torch.OutOfMemoryError):
            c.update(x32, x32, 1)
    assert len(c) == 1
    assert c.batch_size == 1
    assert c.get_seq_length(0) == 1

    # Valid layer 1 update afterwards succeeds cleanly
    c.update(x, x, 1)
    assert len(c) == 2
    assert c.batch_size == 1
    assert c.get_seq_length(0) == 1 and c.get_seq_length(1) == 1


# =============================================================================
# P1-09: Compiled CPU harness for BOTH CUDA .cu 2-band Shewchuk accumulators
# =============================================================================
def test_r10_p1_09_cuda_2band_shewchuk_compiled_cpu_harness():
    decode_cu = REPO_ROOT / "hardware" / "kernels" / "cuda_flash_decode_u8_kv.cu"
    prefill_cu = REPO_ROOT / "hardware" / "kernels" / "cuda_flash_prefill_u8_kv.cu"
    dec_txt = decode_cu.read_text(encoding="utf-8")
    pre_txt = prefill_cu.read_text(encoding="utf-8")

    # Zero FP64 in both .cu files
    for name, txt in (("decode", dec_txt), ("prefill", pre_txt)):
        code_only = "\n".join(line.split("//", 1)[0] for line in txt.splitlines())
        assert "double" not in code_only, f"{name} .cu must remain 100% pure FP32 (ZERO double)!"

    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        # 1. Full -std=c++17 -fsyntax-only -Wall syntax verification on BOTH full .cu files!
        (d / "cuda.h").write_text("")
        (d / "cuda_fp16.h").write_text("struct __half { unsigned short x; };")
        (d / "cuda_bf16.h").write_text("struct __nv_bfloat16 { unsigned short x; };")
        (d / "cuda_runtime.h").write_text(
            """
#pragma once
#include <cmath>
#include <cstdint>
#include <algorithm>
#define __device__
#define __host__
#define __global__
#define __forceinline__ inline
#define __shared__ static
#define __restrict__
struct uint3 { unsigned int x, y, z; };
struct dim3 { unsigned int x, y, z; dim3(unsigned int a=1, unsigned int b=1, unsigned int c=1):x(a),y(b),z(c){} };
static thread_local uint3 threadIdx{0,0,0}, blockIdx{0,0,0}, blockDim{1,1,1}, gridDim{1,1,1};
using cudaStream_t = void*;
enum cudaError_t { cudaSuccess = 0 };
inline cudaError_t cudaGetDevice(int* dev) { *dev = 0; return cudaSuccess; }
template<typename T> inline cudaError_t cudaMalloc(T** p, size_t) { *p = nullptr; return cudaSuccess; }
inline cudaError_t cudaFree(void*) { return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline void __syncwarp() {}
inline void __syncthreads() {}
inline int32_t __dp4a(int32_t a, int32_t b, int32_t c) { return c + (a & 0xFF) * (b & 0xFF); }
inline float __fdiv_rn(float a, float b) { return a / b; }
template<typename T> inline T __shfl_xor_sync(unsigned, T v, int) { return v; }
template<typename T> inline T __shfl_sync(unsigned, T v, int) { return v; }
using std::min;
using std::max;
using std::isnan;
using std::isfinite;
using std::isinf;
"""
        )
        for cu_path in (decode_cu, prefill_cu):
            cpp_file = d / (cu_path.stem + "_syntax.cpp")
            cpp_file.write_text(re.sub(r"<<<[^>]+>>>", "", cu_path.read_text(encoding="utf-8")))
            r = subprocess.run(
                ["clang++", "-std=c++17", "-fsyntax-only", "-Wall", f"-I{d}", str(cpp_file)],
                capture_output=True,
                text=True,
            )
            assert r.returncode == 0, f"Syntax check failed for {cu_path.name}: {r.stderr}"
            assert r.stderr.strip() == "", f"Unexpected warnings in {cu_path.name}: {r.stderr}"

        # 2. Extract exact helper blocks from BOTH .cu files & execute native CPU binary!
        dec_helpers = dec_txt.split("__global__ void flash_u8_kv_dp4a_kernel")[0]
        pre_helpers = pre_txt.split("__device__ __forceinline__ void mma_m16n8k32_s8")[0]
        # Strip #include <cuda...> so our stub header cleanly drives both in one TU
        dec_helpers = "\n".join(l for l in dec_helpers.splitlines() if not l.startswith("#include"))
        pre_helpers = "\n".join(l for l in pre_helpers.splitlines() if not l.startswith("#include"))

        harness = d / "test_2band_harness.cpp"
        harness.write_text(
            f"""
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include "cuda_runtime.h"

namespace dec_ns {{
{dec_helpers}
}}

namespace pre_ns {{
{pre_helpers}
}}

static float run_dec_seq(const float* vals, const float* wts, int n) {{
    dec_ns::Exp2BandF32 acc;
    dec_ns::exp2band_zero(acc);
    float lh = 0.0f, ll = 0.0f;
    for (int i = 0; i < n; ++i) {{
        dec_ns::df_add_f32(lh, ll, wts[i], 0.0f, lh, ll);
        dec_ns::df_convex_merge(acc, 1.0f, vals[i], wts[i], 0.0f);
    }}
    return dec_ns::exp2band_finalize_f32(acc, lh, ll);
}}

static float run_pre_seq(const float* vals, const float* wts, int n) {{
    pre_ns::Exp2BandF32P acc;
    pre_ns::exp2band_zero_p(acc);
    float lh = 0.0f, ll = 0.0f;
    for (int i = 0; i < n; ++i) {{
        pre_ns::df_add_f32_p(lh, ll, wts[i], 0.0f, lh, ll);
        pre_ns::df_convex_merge_p(acc, 1.0f, vals[i], wts[i], 0.0f);
    }}
    return pre_ns::exp2band_finalize_p(acc, lh, ll);
}}

static float run_dec_splitk(const float* vals, const float* wts, const float* split_w, int n, int split_at) {{
    dec_ns::Exp2BandF32 p0, p1;
    dec_ns::exp2band_zero(p0);
    dec_ns::exp2band_zero(p1);
    float l0h = 0.0f, l0l = 0.0f, l1h = 0.0f, l1l = 0.0f;
    for (int i = 0; i < split_at; ++i) {{
        dec_ns::df_add_f32(l0h, l0l, wts[i], 0.0f, l0h, l0l);
        dec_ns::df_convex_merge(p0, 1.0f, vals[i], wts[i], 0.0f);
    }}
    for (int i = split_at; i < n; ++i) {{
        dec_ns::df_add_f32(l1h, l1l, wts[i], 0.0f, l1h, l1l);
        dec_ns::df_convex_merge(p1, 1.0f, vals[i], wts[i], 0.0f);
    }}
    dec_ns::Exp2BandF32 comb;
    dec_ns::exp2band_zero(comb);
    float lth = 0.0f, ltl = 0.0f;
    float s0h, s0l, s1h, s1l;
    dec_ns::df_mul_f32(l0h, l0l, split_w[0], s0h, s0l);
    dec_ns::df_add_f32(lth, ltl, s0h, s0l, lth, ltl);
    dec_ns::df_add_weighted(comb, p0, split_w[0]);
    dec_ns::df_mul_f32(l1h, l1l, split_w[1], s1h, s1l);
    dec_ns::df_add_f32(lth, ltl, s1h, s1l, lth, ltl);
    dec_ns::df_add_weighted(comb, p1, split_w[1]);
    return dec_ns::exp2band_finalize_f32(comb, lth, ltl);
}}

int main() {{
    const float big = ldexpf(1.0f, 120);
    const float w_small = ldexpf(32.0f, -100);
    // Test both Codex exact quantized v_mid=1.0000605583190918f AND exact v_mid=1.0f!
    const float v_mids[2] = {{1.0000605583190918f, 1.0f}};
    for (int m_idx = 0; m_idx < 2; ++m_idx) {{
        float vm = v_mids[m_idx];
        float base_v[3] = {{big, vm, -big}};
        float base_w[3] = {{32.0f, w_small, 32.0f}};
        int perm[3] = {{0, 1, 2}};
        int pid = 0;
        do {{
            float pv[3] = {{base_v[perm[0]], base_v[perm[1]], base_v[perm[2]]}};
            float pw[3] = {{base_w[perm[0]], base_w[perm[1]], base_w[perm[2]]}};
            float rd = run_dec_seq(pv, pw, 3);
            float rp = run_pre_seq(pv, pw, 3);
            float sw_eq[2] = {{1.0f, 1.0f}};
            float rs1 = run_dec_splitk(pv, pw, sw_eq, 3, 1);
            float rs2 = run_dec_splitk(pv, pw, sw_eq, 3, 2);
            printf("CASE %d %d %.17g %.17g %.17g %.17g\\n", m_idx, pid, rd, rp, rs1, rs2);
            ++pid;
        }} while (std::next_permutation(perm, perm + 3));
    }}
    // Split-K with unequal softmax weight w=2^-100 applied during combine!
    {{
        dec_ns::Exp2BandF32 s0, s1, s2, comb;
        dec_ns::exp2band_zero(s0); dec_ns::exp2band_zero(s1); dec_ns::exp2band_zero(s2); dec_ns::exp2band_zero(comb);
        dec_ns::df_convex_merge(s0, 1.0f, big, 32.0f, 0.0f);
        dec_ns::df_convex_merge(s1, 1.0f, 1.0000605583190918f, 32.0f, 0.0f);
        dec_ns::df_convex_merge(s2, 1.0f, -big, 32.0f, 0.0f);
        float w_tiny = ldexpf(1.0f, -100);
        float lh = 0.0f, ll = 0.0f, th, tl;
        dec_ns::df_add_f32(lh, ll, 32.0f, 0.0f, lh, ll);
        dec_ns::df_add_weighted(comb, s0, 1.0f);
        dec_ns::df_mul_f32(32.0f, 0.0f, w_tiny, th, tl);
        dec_ns::df_add_f32(lh, ll, th, tl, lh, ll);
        dec_ns::df_add_weighted(comb, s1, w_tiny);
        dec_ns::df_add_f32(lh, ll, 32.0f, 0.0f, lh, ll);
        dec_ns::df_add_weighted(comb, s2, 1.0f);
        float r_sk3 = dec_ns::exp2band_finalize_f32(comb, lh, ll);
        printf("SPLITK3 %.17g\\n", r_sk3);
    }}
    // 64 blocks of +FLT_MAX -> finite +FLT_MAX
    {{
        const float fmax = 3.4028234663852886e+38f;
        float vals[64], wts[64];
        for (int i = 0; i < 64; ++i) {{ vals[i] = fmax; wts[i] = 32.0f; }}
        printf("FLTMAX %.17g %.17g\\n", run_dec_seq(vals, wts, 64), run_pre_seq(vals, wts, 64));
    }}
    // Multi-scale 3-tier [2^100, 2^50, 1, -2^100, -2^50] with weight 19
    {{
        float vals[5] = {{ldexpf(1.0f, 100), ldexpf(1.0f, 50), 1.0f, -ldexpf(1.0f, 100), -ldexpf(1.0f, 50)}};
        float wts[5] = {{19.0f, 19.0f, 19.0f, 19.0f, 19.0f}};
        printf("MULTI3 %.17g %.17g\\n", run_dec_seq(vals, wts, 5), run_pre_seq(vals, wts, 5));
    }}
    return 0;
}}
"""
        )
        exe = d / "test_2band_harness"
        comp = subprocess.run(
            ["clang++", "-O2", "-std=c++17", "-Wall", f"-I{d}", str(harness), "-o", str(exe)],
            capture_output=True,
            text=True,
        )
        assert comp.returncode == 0, f"Harness compile failed: {comp.stderr}"
        run = subprocess.run([str(exe)], capture_output=True, text=True, check=True)

        oracle_0 = float(
            (Fraction(float(torch.tensor(1.0000605583190918, dtype=torch.float32).item())) * Fraction(32) * Fraction(1, 1 << 100))
            / (Fraction(64) + Fraction(32, 1 << 100))
        )
        oracle_1 = float((Fraction(32, 1 << 100)) / (Fraction(64) + Fraction(32, 1 << 100)))
        assert abs(oracle_0 - 3.944543386557146e-31) < 1e-37
        oracles = [oracle_0, oracle_1]

        seen_cases = 0
        for line in run.stdout.strip().splitlines():
            parts = line.split()
            if parts[0] == "CASE":
                m_idx = int(parts[1])
                pid = int(parts[2])
                expected = oracles[m_idx]
                for label, val_s in zip(("decode", "prefill", "splitk_1", "splitk_2"), parts[3:]):
                    got = float(val_s)
                    rel = abs(got - expected) / expected
                    assert rel < 1e-6, f"P1-09 {label} m_idx={m_idx} perm={pid}: got={got}, expected={expected}, rel={rel}"
                seen_cases += 1
            elif parts[0] == "SPLITK3":
                got = float(parts[1])
                assert abs(got - oracle_0) / oracle_0 < 1e-6, f"SPLITK3 mismatch: got={got}, expected={oracle_0}"
            elif parts[0] == "FLTMAX":
                fmax = float(torch.finfo(torch.float32).max)
                for got in (float(parts[1]), float(parts[2])):
                    assert math.isfinite(got) and abs(got - fmax) / fmax < 1e-6
            elif parts[0] == "MULTI3":
                for got in (float(parts[1]), float(parts[2])):
                    assert abs(got - 0.2) < 1e-6
        assert seen_cases == 12


# =============================================================================
# P1-10: Real Llama, Qwen3, Qwen3 sliding_window=4 across T=31..65 prefill+decode
# =============================================================================
@pytest.mark.parametrize("arch", ["llama", "qwen3", "qwen3_sliding"])
def test_r10_p1_10_real_models_4d_mask_and_sliding_window_prefill_decode(arch):
    with tempfile.TemporaryDirectory() as td:
        packed = _build_packed_model(pathlib.Path(td), arch)
        model, _, _ = load_packed_model(str(packed), torch.device("cpu"))

        for T in (31, 32, 33, 63, 64, 65):
            ids_a = torch.arange(1, T + 1, dtype=torch.long)[None, :]
            ids_b = ids_a.clone()
            ids_b[0, 1] = (ids_a[0, 1] + 17) % 120 + 1  # change masked token 1
            mask_2d = torch.ones((1, T), dtype=torch.long)
            mask_2d[0, 1] = 0
            vis_idx = [i for i in range(T) if i != 1]

            next_tok = torch.tensor([[99]], dtype=torch.long)
            mask_2d_dec = torch.cat([mask_2d, torch.ones((1, 1), dtype=torch.long)], dim=1)

            with torch.no_grad():
                # Prefill + Decode with AllINT4DynamicCache and 2D mask [1, 0, 1, ..., 1]
                cache_a = make_allint4_cache(model)
                cache_b = make_allint4_cache(model)
                la_pre = model(ids_a, attention_mask=mask_2d, past_key_values=cache_a, use_cache=True).logits
                lb_pre = model(ids_b, attention_mask=mask_2d, past_key_values=cache_b, use_cache=True).logits
                assert [l.get_seq_length() for l in cache_a.layers] == [T, T]
                assert [l.get_seq_length() for l in cache_b.layers] == [T, T]
                pre_diff = (la_pre[:, vis_idx] - lb_pre[:, vis_idx]).abs().max().item()
                assert pre_diff == 0.0, f"[{arch} T={T} prefill] Masked token 1 leaked: diff={pre_diff}"

                la_dec = model(next_tok, attention_mask=mask_2d_dec, past_key_values=cache_a, use_cache=True).logits
                lb_dec = model(next_tok, attention_mask=mask_2d_dec, past_key_values=cache_b, use_cache=True).logits
                assert [l.get_seq_length() for l in cache_a.layers] == [T + 1, T + 1]
                assert [l.get_seq_length() for l in cache_b.layers] == [T + 1, T + 1]
                dec_diff = (la_dec - lb_dec).abs().max().item()
                assert dec_diff == 0.0, f"[{arch} T={T} decode] Masked token 1 leaked into decode logits: diff={dec_diff}"
                assert torch.isfinite(la_dec).all()

                # Also verify HF DynamicCache succeeds on the exact T=32 counterexample
                if T == 32:
                    hf_c = DynamicCache()
                    model(ids_a, attention_mask=mask_2d, past_key_values=hf_c, use_cache=True)
                    model(next_tok, attention_mask=mask_2d_dec, past_key_values=hf_c, use_cache=True)
                    assert hf_c.get_seq_length() == 33

                # Qwen3 sliding_window=4 WITHOUT user mask MUST also succeed across ALL T prefill + decode!
                if arch == "qwen3_sliding":
                    cache_nomask = make_allint4_cache(model)
                    l_pre_nm = model(ids_a, past_key_values=cache_nomask, use_cache=True).logits
                    assert [l.get_seq_length() for l in cache_nomask.layers] == [T, T]
                    l_dec_nm = model(next_tok, past_key_values=cache_nomask, use_cache=True).logits
                    assert [l.get_seq_length() for l in cache_nomask.layers] == [T + 1, T + 1]
                    assert torch.isfinite(l_pre_nm).all() and torch.isfinite(l_dec_nm).all()


# =============================================================================
# P1-11: PyTorch 2.9.1 safe _safe_ldexp (zero NaN on subnormals down to 2^-149)
# =============================================================================
def test_r10_p1_11_safe_ldexp_subnormal_no_nan():
    # Exact Codex PyTorch 2.9.1 counterexample
    p = torch.zeros(1, 1, 32, dtype=torch.float32)
    p[..., 0] = 2.0 ** -140
    vt = torch.zeros(1, 32, 32, dtype=torch.int8)
    y = bo._pure_int_pv_chunk(p, vt, torch.zeros_like(p), torch.ones_like(p))
    assert torch.isfinite(y).all(), f"Got non-finite values: {y}"
    assert abs(float(y[0, 0, 0].item()) - (2.0 ** -140)) <= (2.0 ** -142)

    # Direct _safe_ldexp sweep across extreme exponents (>127 and <-127) with zeros + nonzeros
    for exp_val in (-149, -140, -128, 128, 140, 149):
        x = torch.tensor([0.0, 2.0 ** -140 if exp_val > 0 else 1.0], dtype=torch.float32)
        e = torch.tensor([exp_val, exp_val], dtype=torch.int32)
        out = bo._safe_ldexp(x, e)
        assert not torch.isnan(out).any(), f"_safe_ldexp produced NaN at exp={exp_val}: {out}"
        assert float(out[0].item()) == 0.0


# =============================================================================
# P1-12: Zero-span V (vmax==vmin -> v_scale=0.0, E5M3 0x00==0.0) & boundary matrix
# =============================================================================
def test_r10_p1_12_zero_span_v_and_boundary_property_matrix():
    # E5M3 0x00 == 0.0 and full 256-code bijection
    codes = torch.arange(256, dtype=torch.uint8)
    dec = bo.decode_e5m3_u8(codes)
    assert float(dec[0].item()) == 0.0
    assert float(dec[1].item()) == (2.0 ** -15) * 1.125
    assert torch.equal(bo.encode_e5m3_u8(dec), codes)
    assert int(bo.encode_e5m3_u8(torch.tensor([0.0])).item()) == 0

    flt_max = float(torch.finfo(torch.float32).max)
    for cval in (0.0, 2.0 ** -149, -(2.0 ** -149), 1.0, -3.5, flt_max, -flt_max):
        t = torch.tensor([cval], dtype=torch.float32)
        assert float(compute_minmax_u4_e5m3_scale(t, t).item()) == 0.0

    # Full boundary property matrix: V=0, V=+-2^-149, V=const, V=random across T in {1,19,31,32,33,63,64,65}
    for T in (1, 19, 31, 32, 33, 63, 64, 65):
        q = torch.zeros(1, 1, 1, 32, dtype=torch.float32)
        k = torch.zeros(1, 1, T, 32, dtype=torch.float32)
        for exact_val in (0.0, 2.0 ** -149, -(2.0 ** -149)):
            v = torch.full((1, 1, T, 32), exact_val, dtype=torch.float32)
            layer = AllINT4KVLayer(rope_dims=16)
            kp, vp = layer.update(k, v)
            od = bo.portable_blk32_e5m3_q2p2_sdpa(q, k, v, rope_dims=16)
            op = bo.portable_blk32_e5m3_q2p2_sdpa(q, kp, vp, rope_dims=16)
            assert torch.equal(od, op), f"Dense != proxy for V={exact_val}, T={T}"
            assert torch.all(od == exact_val), (
                f"Expected exact {exact_val} at T={T}, got min={od.min().item()}, max={od.max().item()}"
            )
            if T >= 32:
                assert (layer._v_s[0] == 0).all()
                assert (layer._v_q0[0] == 0).all()

        # General constant V=2.5 and random V: dense == physical cache bit-for-bit!
        v_const = torch.full((1, 1, T, 32), 2.5, dtype=torch.float32)
        lc = AllINT4KVLayer(rope_dims=16)
        kpc, vpc = lc.update(k, v_const)
        od_c = bo.portable_blk32_e5m3_q2p2_sdpa(q, k, v_const, rope_dims=16)
        op_c = bo.portable_blk32_e5m3_q2p2_sdpa(q, kpc, vpc, rope_dims=16)
        assert torch.equal(od_c, op_c) and abs(float(od_c[0, 0, 0, 0].item()) - 2.5) < 1e-3

        torch.manual_seed(1200 + T)
        qr = torch.randn(1, 2, 1, 32, dtype=torch.float32)
        kr = torch.randn(1, 1, T, 32, dtype=torch.float32)
        vr = torch.randn(1, 1, T, 32, dtype=torch.float32)
        lr = AllINT4KVLayer(rope_dims=16)
        kpr, vpr = lr.update(kr, vr)
        od_r = bo.portable_blk32_e5m3_q2p2_sdpa(qr, kr, vr, rope_dims=16)
        op_r = bo.portable_blk32_e5m3_q2p2_sdpa(qr, kpr, vpr, rope_dims=16)
        assert torch.equal(od_r, op_r), f"Random dense != proxy at T={T}"


# =============================================================================
# P1-13: Shift-invariant additive attn_mask across ALL finite scales
# =============================================================================
def test_r10_p1_13_shift_invariant_additive_mask_all_scales():
    flt_max = float(torch.finfo(torch.float32).max)
    # Exact Codex counterexample: D=32, Q=K0=K1=e_0, V0=0, V1=1, attn_mask=[0, -100]
    q = torch.zeros(1, 1, 1, 32, dtype=torch.float32)
    q[..., 0] = 1.0
    k = torch.zeros(1, 1, 2, 32, dtype=torch.float32)
    k[..., 0] = 1.0
    v = torch.zeros(1, 1, 2, 32, dtype=torch.float32)
    v[:, :, 1, :] = 1.0
    mask = torch.tensor([0.0, -100.0], dtype=torch.float32)

    layer = AllINT4KVLayer(rope_dims=16)
    kp, vp = layer.update(k, v)
    ref = float(bo.portable_blk32_e5m3_q2p2_sdpa(q, k, v, attn_mask=mask, scale=1.0)[0, 0, 0, 0].item())
    assert ref < 1e-6, f"Expected ~0 at scale=1.0, got {ref}"

    for sc in (1.0, 1e10, 1e18, 1e20, 1e38, flt_max, -1.0, -1e10, -1e18, -1e20, -1e38, -flt_max):
        od = float(bo.portable_blk32_e5m3_q2p2_sdpa(q, k, v, attn_mask=mask, scale=sc)[0, 0, 0, 0].item())
        op = float(bo.portable_blk32_e5m3_q2p2_sdpa(q, kp, vp, attn_mask=mask, scale=sc)[0, 0, 0, 0].item())
        assert od == ref and op == ref, f"P1-13 scale={sc}: dense={od}, proxy={op}, ref={ref}"

    # Multi-block identical keys across Block 0 and Block 1 (T=64)
    k64 = torch.zeros(1, 1, 64, 32, dtype=torch.float32)
    k64[..., 0] = 1.0
    v64 = torch.zeros(1, 1, 64, 32, dtype=torch.float32)
    v64[:, :, 32:, :] = 1.0
    m64 = torch.zeros(64, dtype=torch.float32)
    m64[32:] = -100.0
    for sc in (1.0, 1e10, 1e18, 1e38, flt_max, -1e38):
        o64 = float(bo.portable_blk32_e5m3_q2p2_sdpa(q, k64, v64, attn_mask=m64, scale=sc)[0, 0, 0, 0].item())
        assert o64 < 1e-6, f"Multi-block identical keys failed at scale={sc}: got {o64}"

    # Multi-block different keys: Block 0 has raw_dot=0, Block 1 has two keys with raw_dot=1 and mask [0, -100]
    k64_d = torch.zeros(1, 1, 64, 32, dtype=torch.float32)
    k64_d[:, :, 32:34, 0] = 1.0
    v64_d = torch.zeros(1, 1, 64, 32, dtype=torch.float32)
    v64_d[:, :, :32, :] = 5.0
    v64_d[:, :, 32, :] = 0.0
    v64_d[:, :, 33, :] = 1.0
    m64_d = torch.full((64,), float("-inf"), dtype=torch.float32)
    m64_d[:32] = 0.0
    m64_d[32] = 0.0
    m64_d[33] = -100.0
    for sc in (1e10, 1e18, 1e38, flt_max):
        o64_d = float(bo.portable_blk32_e5m3_q2p2_sdpa(q, k64_d, v64_d, attn_mask=m64_d, scale=sc)[0, 0, 0, 0].item())
        assert o64_d < 1e-6, f"Multi-block dominant block failed at scale={sc}: got {o64_d}"


# =============================================================================
# P1-14: Direct sealed physical 2-slice RoPE nibbles parity across ALL backends
# =============================================================================
def test_r10_p1_14_direct_sealed_rope_2slice_parity_all_backends():
    # Exact Codex Round 10 counterexample: D=rd=32, T=33
    D, rd, T = 32, 32, 33
    q = torch.zeros(1, 1, 1, D, dtype=torch.float32)
    q[0, 0, 0, 0] = 16.0
    q[0, 0, 0, 3] = -14.0
    k = torch.zeros(1, 1, T, D, dtype=torch.float32)
    k[0, 0, :16, :4] = torch.tensor([-2.2204, 0.2890, -0.2031, -2.5602], dtype=torch.float32)
    v = torch.ones(1, 1, T, D, dtype=torch.float32)
    v[0, 0, 16:, :] = 0.0

    layer = AllINT4KVLayer(rope_dims=rd)
    kp, vp = layer.update(k, v)

    # 1. Verify direct physical 2-slice RoPE dot score == exact CUDA score 0.230712890625!
    sub_q = bo._subspace_2slice_quant_pack(q.reshape(1, 1, D), [(0, rd)])
    kr0, kr1, krs = layer.unpack_sealed_rope_2slice(0, 1)
    sc_direct = bo._subspace_qk_dot(sub_q, [(kr0.reshape(1, 32, rd), kr1.reshape(1, 32, rd), krs.reshape(1, 32, 1))], 0, 1)
    assert float(sc_direct[0, 0, 0].item()) == 0.230712890625, (
        f"Expected exact CUDA score 0.230712890625, got {sc_direct[0, 0, 0].item()}"
    )

    # 2. Verify portable dense == portable physical proxy BIT-FOR-BIT and matches direct CUDA score output!
    od = bo.portable_blk32_e5m3_q2p2_sdpa(q, k, v, rope_dims=rd, scale=1.0)
    op = bo.portable_blk32_e5m3_q2p2_sdpa(q, kp, vp, rope_dims=rd, scale=1.0)
    assert torch.equal(od, op), f"Portable dense != proxy: diff={(od - op).abs().max().item()}"
    # Softmax weight for 16 tokens with score 0.230712890625 vs 17 tokens with score 0.0:
    expected_w = (16.0 * math.exp(0.230712890625)) / (16.0 * math.exp(0.230712890625) + 17.0)
    got_out = float(op[0, 0, 0, 0].item())
    assert abs(got_out - expected_w) < 5e-4, f"Expected output ~{expected_w:.8f} (0.54231089), got {got_out:.8f}"
    # Specifically MUST NOT match the old buggy re-quantized output 0.60267431!
    assert abs(got_out - 0.60267431) > 0.05

    # 3. Verify DomAccel Triton _dom_accel_qkt_sealed_k directly dots kr0_raw/kr1_raw/krs_raw (ZERO re-quantization!)
    dom_accel_src = (REPO_ROOT / "hardware" / "kernels" / "dom_accel_triton_ops.py").read_text(encoding="utf-8")
    qkt_fn = dom_accel_src.split("def _dom_accel_qkt_sealed_k")[1].split("def _dom_accel_prep_p_blk_k")[0]
    assert "kr_f" not in qkt_fn and "rkr" not in qkt_fn, "DomAccel _dom_accel_qkt_sealed_k must NOT re-quantize sealed RoPE!"
    assert "tl.sum(kr0_raw * qr0[None, :], axis=1)" in qkt_fn
    assert "(sqr * krs_raw)" in qkt_fn

    # 4. DomAccel Triton direct dot numerical replay matches 0.230712890625 EXACTLY!
    q0, q1, sqr = sub_q[0]
    r00 = (kr0[0, 0, 0].int() * q0[0, 0].int()).sum().float()
    r01 = (kr1[0, 0, 0].int() * q0[0, 0].int()).sum().float()
    r10 = (kr0[0, 0, 0].int() * q1[0, 0].int()).sum().float()
    r11 = (kr1[0, 0, 0].int() * q1[0, 0].int()).sum().float()
    sc_dom_accel = float(((r00 + (r01 + r10) * 0.0625 + r11 * 0.00390625) * (sqr[0, 0, 0] * krs[0, 0, 0, 0])).item())
    assert sc_dom_accel == 0.230712890625
