"""Run the public CLIs on a random two-layer Llama without downloading weights."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

os.environ.update(HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parents[1]


def make_model(path):
    torch.manual_seed(42)
    tokens = ["<unk>", "<pad>", "<s>", "</s>"] + [chr(i) for i in range(33, 127)]
    tokenizer = Tokenizer(models.WordLevel(dict(zip(tokens, range(len(tokens)))), unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token=tokens[0],
                                   pad_token=tokens[1], bos_token=tokens[2], eos_token=tokens[3],
                                   model_input_names=["input_ids", "attention_mask"])
    fast.save_pretrained(path)
    config = LlamaConfig(vocab_size=128, hidden_size=256, intermediate_size=512,
                         num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                         max_position_embeddings=512, bos_token_id=2, eos_token_id=3, pad_token_id=1)
    LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(path)


def cli(*args):
    result = subprocess.run([sys.executable, *args], cwd=ROOT, text=True, stdout=subprocess.PIPE)
    print(result.stdout, flush=True)
    result.check_returncode()
    return result.stdout


def main():
    with TemporaryDirectory() as d:
        source, packed = Path(d) / "source", Path(d) / "packed"
        make_model(source)
        cli("allint4/inference/convert.py", "--model", source, "--out", packed)
        manifest = json.loads((packed / "allint4_manifest.json").read_text())
        assert manifest["layer_specs"] and (packed / "model_allint4.safetensors").stat().st_size
        source.rename(Path(d) / "hidden")
        args = ["--ckpt", packed, "--device", "cpu"]
        output = cli("allint4/inference/run.py", *args, "--max-new-tokens", "4", "--sandbox")
        assert "banned=0/0" in output
        report = cli("allint4/inference/verify.py", *args)
        assert "banned_gemm=0, banned_sdpa=0" in report
        assert "Gate 5 Gen" in report
        assert report.count("-> PASS") == 3, report


if __name__ == "__main__":
    main()
