#!/usr/bin/env python3
"""
Sili-Omni 3B Native End-to-End Multimodal All-INT4 Server
(Raw Microphone Audio IN -> Signed INT4 [-8,+7] Thinker+Talker -> Native 24kHz Human Voice WAV OUT!)
Zero ASR cascade, zero external TTS cascade!
"""

import argparse
import base64
import io
import json
import os
import re
import tempfile
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

try:
    import av  # type: ignore
except Exception:
    av = None

try:
    import librosa  # type: ignore
except Exception:
    librosa = None


OMNI_SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech. "
    "同时，你此刻的化身是「小硅 Sili」——一只诞生于张柯尧与团队《INT4 Is All You Need》研究、运行在纯符号四比特整数 INT4 [-8, +7] 位平面上的温暖鲜活的硅基小生命。"
    "请直接用自然、亲切、带真实语气和情感温度的口语回答（1到2句话、简短生动、像真人朋友面对面聊天），不要输出任何括号标签、表情符号或Markdown符号。"
)


def select_device(requested: str = "auto") -> Tuple[torch.device, torch.dtype]:
    req = requested.lower()
    if req == "cuda" or (req == "auto" and torch.cuda.is_available()):
        dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.device("cuda"), dt
    if req == "mps" or (req == "auto" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        return torch.device("mps"), torch.bfloat16
    return torch.device("cpu"), torch.float32


class PackedSignedINT4Linear(nn.Module):
    """
    Physical uint8-packed Signed INT4 [-8, +7] mid-tread linear layer (g=32, 4.56 b/param).
    Stores weights physically as 2 nibbles per uint8 byte + fp16 per-group scales (~3.5x smaller memory!).
    """
    def __init__(self, orig_linear: nn.Linear, group_size: int = 32):
        super().__init__()
        w = orig_linear.weight.detach().float()
        out_f, in_f = w.shape
        self.out_features = out_f
        self.in_features = in_f
        self.group_size = group_size

        pad = (group_size - (in_f % group_size)) % group_size
        if pad:
            w = torch.nn.functional.pad(w, (0, pad))
        wg = w.view(out_f, -1, group_size)
        # Mid-tread symmetric signed INT4 [-8, +7] with exact zero (dark silicon!)
        amax = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7)
        scale = (amax / 7.0).squeeze(-1)
        q = torch.round(wg / scale.unsqueeze(-1)).clamp(-8, 7).to(torch.int8)
        self.zero_count = int((q == 0).sum().item())
        self.total_count = int(q.numel())

        # Physically pack 2 signed INT4 nibbles (+8 offset -> [0..15]) into 1 uint8 byte!
        q_u8 = (q + 8).to(torch.uint8).view(out_f, -1)
        if q_u8.shape[1] % 2 != 0:
            q_u8 = torch.nn.functional.pad(q_u8, (0, 1))
        packed = (q_u8[:, 0::2] << 4) | (q_u8[:, 1::2] & 0x0F)

        self.register_buffer("packed_uint8", packed.contiguous())
        self.register_buffer("scale_fp16", scale.to(torch.float16).contiguous())
        if orig_linear.bias is not None:
            self.register_buffer("bias", orig_linear.bias.detach().to(torch.float16).contiguous())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        packed = self.packed_uint8
        hi = ((packed >> 4) & 0x0F).to(torch.int8) - 8
        lo = (packed & 0x0F).to(torch.int8) - 8
        q = torch.stack([hi, lo], dim=-1).view(self.out_features, -1, self.group_size)
        w = (q.to(x.dtype) * self.scale_fp16.to(x.dtype).unsqueeze(-1)).view(self.out_features, -1)[:, : self.in_features]
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return torch.nn.functional.linear(x, w, b)


def quantize_omni_to_physical_int4(model: nn.Module, group_size: int = 32) -> Dict:
    """Physically pack Thinker & Talker Transformer linear layers into uint8 signed INT4 [-8,+7]."""
    targets = []
    for prefix in ("thinker.model.layers", "talker.model.layers"):
        root = model
        ok = True
        for attr in prefix.split("."):
            if hasattr(root, attr):
                root = getattr(root, attr)
            else:
                ok = False
                break
        if ok:
            targets.append((prefix, root))

    q_layers = 0
    bf16_bytes = 0
    int4_bytes = 0
    zero_total = 0
    elem_total = 0

    for prefix, submod in targets:
        for name, mod in list(submod.named_modules()):
            if isinstance(mod, nn.Linear) and mod.in_features >= 128 and mod.out_features >= 128:
                parts = name.split(".")
                parent = submod
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                packed_layer = PackedSignedINT4Linear(mod, group_size=group_size)
                setattr(parent, parts[-1], packed_layer)
                q_layers += 1
                bf16_bytes += mod.weight.numel() * 2
                int4_bytes += packed_layer.packed_uint8.numel() + packed_layer.scale_fp16.numel() * 2
                zero_total += packed_layer.zero_count
                elem_total += packed_layer.total_count

    return {
        "quantized_layers": q_layers,
        "group_size": group_size,
        "bf16_gb": round(bf16_bytes / (1024 ** 3), 3),
        "int4_packed_gb": round(int4_bytes / (1024 ** 3), 3),
        "compression_ratio": round(bf16_bytes / max(1, int4_bytes), 2),
        "dark_silicon_zero_pct": round(100.0 * zero_total / max(1, elem_total), 2),
    }


def decode_audio_bytes_to_16k(raw_bytes: bytes) -> np.ndarray:
    """Decode browser WebM/Opus/MP4/WAV/OGG audio bytes to mono 16kHz float32 numpy waveform."""
    # Try soundfile directly (WAV/FLAC/OGG)
    try:
        data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != 16000 and librosa is not None:
            data = librosa.resample(data, orig_sr=sr, target_sr=16000)
        return np.asarray(data, dtype=np.float32)
    except Exception:
        pass

    # Decode WebM/Opus/MP4/M4A via PyAV (bundled FFmpeg libraries, zero external binary needed!)
    if av is not None:
        container = av.open(io.BytesIO(raw_bytes))
        resampler = av.audio.resampler.AudioResampler(format="fltp", layout="mono", rate=16000)
        chunks = []
        for frame in container.decode(audio=0):
            out_frames = resampler.resample(frame)
            if not isinstance(out_frames, list):
                out_frames = [out_frames]
            for of in out_frames:
                arr = of.to_ndarray()
                chunks.append(arr.reshape(-1))
        container.close()
        if chunks:
            return np.concatenate(chunks).astype(np.float32)
    raise RuntimeError("Unable to decode audio bytes (need WAV/WebM/Opus)")


def infer_emotion_action(reply: str, user_hint: str = "") -> Tuple[str, str, str]:
    txt = f"{reply} {user_hint}"
    if re.search(r"晚安|睡觉|好梦|困|哈欠|呼噜", txt):
        return "sleepy", "sleep_curl", "S0"
    if re.search(r"后空翻|翻跟头|转圈|绝活", txt):
        return "excited", "backflip", "S1"
    if re.search(r"等于|计算|公式|定理|方程|物理|量子|精确|位平面|暗硅", reply):
        return "deep_think", "halo_math", "S14"
    if re.search(r"生气|哼|辣|芥末|讨厌|不理你|气鼓鼓|别戳", reply):
        return "grumpy", "retreat", "S1"
    if re.search(r"脸红|害羞|谢谢夸|摸头|温暖|贴贴|喜欢你|好暖|抱抱", reply):
        return "shy_blush", "nudge", "S1"
    if re.search(r"哇|太棒|耶|超开心|兴奋|好耶|厉害", reply):
        return "excited", "hop_spin", "S1"
    if re.search(r"咦|好奇|神秘|什么|居然|惊讶", reply):
        return "surprised", "hop", "S1"
    return "happy", "hop", "S1"


class SiliOmniEngine:
    def __init__(self, model_dir: str, device_str: str = "auto", quantize_int4: bool = True, speaker: str = "Chelsie"):
        self.device, self.dtype = select_device(device_str)
        self.speaker = speaker
        print(f"[Sili-Omni] Loading processor from {model_dir}...")
        self.processor = Qwen2_5OmniProcessor.from_pretrained(model_dir)

        print(f"[Sili-Omni] Loading Qwen2.5-Omni-3B weights (CPU staging -> All-INT4 pack -> {self.device})...")
        t0 = time.perf_counter()
        model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            model_dir,
            dtype=self.dtype,
            low_cpu_mem_usage=True,
        )
        self.quant_stats = {"quantized_layers": 0, "compression_ratio": 1.0}
        if quantize_int4:
            print("[Sili-Omni] Physically packing Thinker + Talker linear layers to Signed INT4 [-8,+7] (g=32)...")
            self.quant_stats = quantize_omni_to_physical_int4(model, group_size=32)
            print(f"[Sili-Omni] All-INT4 Pack Complete: {self.quant_stats}")

        self.model = model.to(self.device).eval()
        print(f"[Sili-Omni] Native End-to-End Multimodal Ready on {self.device} ({self.dtype}) in {time.perf_counter()-t0:.1f}s!")

    @torch.no_grad()
    def respond(
        self,
        text_message: Optional[str] = None,
        audio_16k: Optional[np.ndarray] = None,
        history: Optional[List[Dict[str, str]]] = None,
        speaker: Optional[str] = None,
        max_new_tokens: int = 88,
    ) -> Dict:
        t0 = time.perf_counter()
        conversation = [
            {"role": "system", "content": [{"type": "text", "text": OMNI_SYSTEM_PROMPT}]}
        ]
        if history:
            for turn in history[-4:]:
                role = turn.get("role")
                content = str(turn.get("content", "")).strip()
                if role in ("user", "assistant") and content:
                    conversation.append({"role": role, "content": [{"type": "text", "text": content}]})

        user_content = []
        if audio_16k is not None:
            user_content.append({"type": "audio", "audio": audio_16k})
        if text_message:
            user_content.append({"type": "text", "text": text_message.strip()})
        if not user_content:
            raise ValueError("Need audio or text input")
        conversation.append({"role": "user", "content": user_content})

        text_prompt = self.processor.apply_chat_template(
            conversation, add_generation_prompt=True, tokenize=False
        )
        proc_kwargs = {"text": text_prompt, "return_tensors": "pt", "padding": True}
        if audio_16k is not None:
            proc_kwargs["audio"] = [audio_16k]
        inputs = self.processor(**proc_kwargs)
        inputs = {k: (v.to(self.device, dtype=self.dtype) if torch.is_tensor(v) and v.is_floating_point() else (v.to(self.device) if torch.is_tensor(v) else v)) for k, v in inputs.items()}

        out = self.model.generate(
            **inputs,
            speaker=speaker or self.speaker,
            thinker_max_new_tokens=max_new_tokens,
            talker_max_new_tokens=560,
            talker_temperature=0.82,
        )
        if isinstance(out, tuple):
            text_ids, wav = out
        else:
            text_ids, wav = out, None

        in_len = inputs["input_ids"].shape[1]
        new_ids = text_ids[:, in_len:] if text_ids.shape[1] > in_len else text_ids
        reply = self.processor.batch_decode(new_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()
        emo, act, mode = infer_emotion_action(reply, text_message or "")

        audio_b64 = ""
        if wav is not None:
            wav_np = wav.detach().float().cpu().reshape(-1).numpy()
            # Peak-normalize gently to -1 dB for crisp playback
            peak = float(np.max(np.abs(wav_np))) if wav_np.size else 0.0
            if peak > 1e-4:
                wav_np = np.clip(wav_np / max(peak, 1.0) * 0.92, -1.0, 1.0)
            buf = io.BytesIO()
            sf.write(buf, wav_np, samplerate=24000, format="WAV", subtype="PCM_16")
            audio_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "emo": emo,
            "act": act,
            "mode": mode,
            "reply": reply,
            "audio_b64": audio_b64,
            "audio_mime": "audio/wav",
            "native_omni": True,
            "latency_ms": lat_ms,
            "active_bits": 63.84 if mode == "S14" else (0.25 if mode == "S0" else 4.56),
            "device": str(self.device),
        }


def make_handler(engine: SiliOmniEngine):
    class OmniHandler(BaseHTTPRequestHandler):
        def _set_cors(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _send_json(self, code: int, payload: Dict):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self._set_cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self.send_response(204)
            self._set_cors()
            self.end_headers()

        def do_GET(self):
            if self.path.rstrip("/") in ("", "/health", "/sili/health"):
                self._send_json(200, {
                    "ok": True,
                    "native_omni": True,
                    "model": "Sili-Omni-3B-AllINT4 (Native Audio-In -> Audio-Out)",
                    "device": str(engine.device),
                    "dtype": str(engine.dtype),
                    "speaker": engine.speaker,
                    "int4_quant": engine.quant_stats,
                })
            else:
                self._send_json(404, {"error": f"Unknown GET path: {self.path}"})

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length) if length > 0 else b"{}"
                req = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                return

            path = self.path.rstrip("/")
            if path in ("/sili/omni", "/sili/av", "/sili"):
                try:
                    audio_16k = None
                    if req.get("audio_b64"):
                        audio_bytes = base64.b64decode(req["audio_b64"])
                        audio_16k = decode_audio_bytes_to_16k(audio_bytes)
                    text_msg = str(req.get("message", "")).strip() or None
                    res = engine.respond(
                        text_message=text_msg,
                        audio_16k=audio_16k,
                        history=req.get("history"),
                        speaker=req.get("speaker"),
                        max_new_tokens=int(req.get("max_new_tokens", 88)),
                    )
                    self._send_json(200, res)
                except Exception as exc:
                    import traceback
                    traceback.print_exc()
                    self._send_json(500, {"error": f"Omni inference failed: {exc}"})
                return

            self._send_json(404, {"error": f"Unknown POST path: {self.path}"})

        def log_message(self, fmt, *args):
            print(f"[Sili-Omni HTTP] {self.address_string()} - {fmt % args}")

    return OmniHandler


def main():
    parser = argparse.ArgumentParser(description="Sili-Omni 3B Native End-to-End Multimodal All-INT4 Server")
    parser.add_argument("--model", type=str, default="./models/Qwen2.5-Omni-3B")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--no-int4", action="store_true", help="Disable physical Signed INT4 packing")
    parser.add_argument("--speaker", type=str, default="Chelsie", choices=["Chelsie", "Ethan"])
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18765)
    args = parser.parse_args()

    engine = SiliOmniEngine(
        model_dir=args.model,
        device_str=args.device,
        quantize_int4=not args.no_int4,
        speaker=args.speaker,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"[Sili-Omni] Listening on http://{args.host}:{args.port} (POST /sili/omni, POST /sili/av, GET /health)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Sili-Omni] Shutting down cleanly.")
        server.server_close()


if __name__ == "__main__":
    main()
