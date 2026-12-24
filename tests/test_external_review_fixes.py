"""Regression tests for external review findings (tied embed protection, self-contained --mode optimal, FP64 KL)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from allint4.ucmc.ucmc_converter import convert_state_dict_to_ucmc, dequantize_ucmc_state_dict
from allint4.ucmc.ucmc_dual_mode_codec import pack_optimal_model_dir


class TestExternalReviewFixes(unittest.TestCase):
    def test_tied_embed_promoted_to_int8_s2_while_untied_stays_int4(self):
        torch.manual_seed(0)
        # 1. Tied-embedding model (like Qwen2.5-0.5B: no separate lm_head.weight, tie_word_embeddings=True)
        sd_tied = {
            "model.embed_tokens.weight": torch.randn(128, 64, dtype=torch.bfloat16) * 0.1,
            "model.layers.0.self_attn.q_proj.weight": torch.randn(64, 64, dtype=torch.bfloat16) * 0.05,
            "model.layers.1.mlp.up_proj.weight": torch.randn(128, 64, dtype=torch.bfloat16) * 0.05,
            "model.layers.2.mlp.down_proj.weight": torch.randn(64, 128, dtype=torch.bfloat16) * 0.05,
        }
        pkg_tied = convert_state_dict_to_ucmc(
            sd_tied,
            hf_config={"num_hidden_layers": 3, "hidden_size": 64, "num_attention_heads": 4, "vocab_size": 128, "tie_word_embeddings": True},
        )
        self.assertEqual(pkg_tied["tensor_specs"]["model.embed_tokens.weight"]["format"], "int8_s2")
        self.assertEqual(pkg_tied["counts"]["embed_int4"], 0)
        self.assertTrue(pkg_tied["physical_container_format"]["tied_embed_protected"])

        # Round-trip accuracy on tied embed_tokens/lm_head must be near-exact (INT8 per-row, rel err < 1%)
        rec = dequantize_ucmc_state_dict(pkg_tied)
        orig = sd_tied["model.embed_tokens.weight"].float()
        rel_err = (rec["model.embed_tokens.weight"].float() - orig).norm().item() / orig.norm().item()
        self.assertLess(rel_err, 0.01)

        # 2. Untied model (separate lm_head.weight, tie_word_embeddings=False) still uses embed_int4
        sd_untied = dict(sd_tied)
        sd_untied["lm_head.weight"] = torch.randn(128, 64, dtype=torch.bfloat16) * 0.1
        pkg_untied = convert_state_dict_to_ucmc(
            sd_untied,
            hf_config={"num_hidden_layers": 3, "hidden_size": 64, "num_attention_heads": 4, "vocab_size": 128, "tie_word_embeddings": False},
        )
        self.assertEqual(pkg_untied["tensor_specs"]["model.embed_tokens.weight"]["format"], "embed_int4")
        self.assertEqual(pkg_untied["tensor_specs"]["lm_head.weight"]["format"], "int8_s2")
        self.assertEqual(pkg_untied["counts"]["embed_int4"], 1)
        self.assertFalse(pkg_untied["physical_container_format"]["tied_embed_protected"])

    def test_dual_mode_codec_optimal_self_contained(self):
        from safetensors.torch import save_file

        torch.manual_seed(7)
        with tempfile.TemporaryDirectory() as td:
            model_dir = Path(td) / "tiny_tied_hf"
            out_dir = Path(td) / "out_opt"
            model_dir.mkdir()
            cfg = {
                "architectures": ["Qwen2ForCausalLM"],
                "num_hidden_layers": 4,
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "vocab_size": 128,
                "tie_word_embeddings": True,
            }
            (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            sd = {"model.embed_tokens.weight": torch.randn(128, 64, dtype=torch.bfloat16) * 0.1}
            for i in range(4):
                sd[f"model.layers.{i}.mlp.gate_proj.weight"] = torch.randn(128, 64, dtype=torch.bfloat16) * 0.05
                sd[f"model.layers.{i}.mlp.down_proj.weight"] = torch.randn(64, 128, dtype=torch.bfloat16) * 0.05
            save_file(sd, str(model_dir / "model.safetensors"))

            res = pack_optimal_model_dir(model_dir, out_dir, group_size=64)
            self.assertEqual(res["mode"], "optimal")
            self.assertTrue(res["tied_embed_protected"])
            self.assertGreater(res["compress_x"], 1.5)
            self.assertTrue(Path(res["weights_file"]).is_file())
            self.assertTrue(Path(res["manifest_file"]).is_file())

    def test_u8_fp64_renormalized_kl_zero_self_drift(self):
        # Exact ChatGPT counterexample: 2-class and 1000-class uniform distributions must yield 0.0 KL
        for vocab in (2, 1000):
            logits = torch.zeros(1, 4, vocab, dtype=torch.float32)
            log_p_f64 = F.log_softmax(logits.double(), dim=-1)
            saved = log_p_f64.to(torch.float32)
            rlp = F.log_softmax(saved.double(), dim=-1)
            kl = float((rlp.exp() * (rlp - log_p_f64)).sum().item()) / 4.0
            self.assertEqual(kl, 0.0)


if __name__ == "__main__":
    unittest.main()
