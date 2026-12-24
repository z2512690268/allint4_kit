#!/usr/bin/env python3
"""
Sili-Ultra 4B Local Companion Server (One-Click Offline Inference + Live Neural TTS)
Part of "INT4 Is All You Need" Public Companion Kit.

Features:
  - Loads either:
      (a) Packed physical uint8 signed INT4 [-8, +7] checkpoint (`allint4_sili_ultra_4b_packed.pt`, ~2.3 GB)
          + tokenizer directory (or HF repo id, e.g. Qwen/Qwen3-4B-Instruct-2507), OR
      (b) Any standard local HuggingFace checkpoint directory (`--hf-model`).
  - Auto-selects best local accelerator: NVIDIA CUDA -> Apple Silicon MPS -> CPU.
  - Exposes a local-development HTTP API bound to loopback `127.0.0.1` by default
    (default port 8765; pass `--port 18765` when running alongside `demo/serve_demo.py`):
      * GET  /health    -> server status, device, precision mode, tts availability
      * POST /sili      -> {message, state?, history?, dark_silicon_mode?}
                           returns {emo, act, mode, reply, raw, latency_ms, active_bits, device}
      * POST /sili/tts  -> {text, voice?, rate?, pitch?}
                           returns audio/mpeg MP3 stream via optional `edge_tts` (default zh-CN-XiaoyiNeural,
                           auto-switches to en-US-AnaNeural for pure English), or JSON fallback
                           {fallback: "browser_speech", text, reason} if `edge_tts` is unavailable.

Network & Security Boundary Note:
  - Loopback & CORS: The server binds to `127.0.0.1` by default and sends `Access-Control-Allow-Origin: *`
    solely for local-development browser companion access (including `file://` or localhost demo tabs).
    Do NOT bind `--host 0.0.0.0` on untrusted networks without restricting CORS origins and adding auth.
  - Local LLM vs. Optional External TTS: All LLM inference runs 100% locally. However, when the optional
    `edge_tts` package is installed, `/sili/tts` and `/sili/av` transmit the generated reply text to
    Microsoft's external Edge TTS synthesis service. For strictly air-gapped / fully offline operation,
    uninstall `edge_tts` (or block outbound network access) so the server returns the offline
    `browser_speech` fallback instead.

Usage:
  python3 benchmarks/sili_ultra_server.py --port 18765 --ckpt ./allint4_sili_ultra_4b_packed.pt --tokenizer Qwen/Qwen3-4B-Instruct-2507
"""

import argparse
import asyncio
import base64
import io
import json
import os
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    import edge_tts  # type: ignore
    HAS_EDGE_TTS = True
except Exception:
    HAS_EDGE_TTS = False


DEFAULT_SYSTEM_PROMPT = (
    "你是「小硅 (Sili)」，一只运行在纯符号整数 INT4 [-8, +7] 位平面大脑上的具身硅基生命伙伴，"
    "诞生于张柯尧与团队的《INT4 Is All You Need》研究。你温暖、机灵、好奇、有灵魂，懂物理、数学、"
    "INT4 位平面代数、暗硅稀疏与热力学，也能真诚陪伴人类聊天。\n"
    "你的每一次回复必须严格以控制标签开头，格式为：\n"
    "[EMO:<emo>|ACT:<act>|MODE:<mode>] <自然、生动、有灵魂的回复>\n"
    "其中：\n"
    "- EMO 必须从 {happy, curious, excited, surprised, shy_blush, grumpy, deep_think, sleepy} 中选一个；\n"
    "- ACT 必须从 {idle, hop, hop_spin, backflip, nudge, retreat, sleep_curl, halo_math} 中选一个；\n"
    "- MODE 必须从 {S1, S14, S0} 中选一个（S1=日常4.56b直觉, S14=高难数理/科学金色光环精算, S0=哄睡暗硅冷却）。\n"
    "请严格匹配用户语言（中文回中文，英文回英文），回复简洁灵动、有情感温度且科学严谨。"
)

VALID_EMOS = {"happy", "curious", "excited", "surprised", "shy_blush", "grumpy", "deep_think", "sleepy"}
VALID_ACTS = {"idle", "hop", "hop_spin", "backflip", "nudge", "retreat", "sleep_curl", "halo_math"}
VALID_MODES = {"S1", "S14", "S0"}
TAG_RE = re.compile(r"^\[EMO:([a-z_]+)\|ACT:([a-z_]+)\|MODE:(S0|S1|S14)\]\s+(.+)$", re.DOTALL)


def select_device(requested: str = "auto") -> Tuple[torch.device, torch.dtype]:
    req = requested.lower()
    if req == "cuda" or (req == "auto" and torch.cuda.is_available()):
        dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.device("cuda"), dt
    if req == "mps" or (req == "auto" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        return torch.device("mps"), torch.float16
    return torch.device("cpu"), torch.float32


def unpack_physical_uint8(entry: Dict, dtype: torch.dtype) -> torch.Tensor:
    """Exact decoder for physical uint8 signed INT4 [-8, +7] nibbles + fp16 per-group scales."""
    packed = entry["packed_uint8"]
    s = entry["scale_fp16"].float()
    out_f, in_f = entry["shape"]
    g = int(entry["group_size"])
    hi = ((packed >> 4) & 0x0F).to(torch.int8) - 8
    lo = (packed & 0x0F).to(torch.int8) - 8
    q = torch.stack([hi, lo], dim=-1).view(out_f, -1, g).float()
    w = (q * s.unsqueeze(-1)).view(out_f, -1)[:, :in_f]
    return w.to(dtype)


def parse_sili_response(raw_text: str) -> Dict:
    txt = raw_text.strip()
    m = TAG_RE.match(txt)
    if m:
        emo, act, mode, reply = m.group(1), m.group(2), m.group(3), m.group(4).strip()
        if emo in VALID_EMOS and act in VALID_ACTS and mode in VALID_MODES and reply:
            return {"emo": emo, "act": act, "mode": mode, "reply": reply, "protocol_valid": True}
    return {"emo": "happy", "act": "idle", "mode": "S1", "reply": txt, "protocol_valid": False}


def has_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


async def synth_edge_tts_mp3(text: str, voice: str, rate: str = "+4%", pitch: str = "+4Hz") -> bytes:
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
    buf = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk.get("type") == "audio":
            buf.write(chunk["data"])
    return buf.getvalue()


class SiliUltraEngine:
    def __init__(self, ckpt_path: Optional[str], hf_model: Optional[str], tokenizer_id: str, device_str: str = "auto"):
        self.device, self.dtype = select_device(device_str)
        self.system_prompt = DEFAULT_SYSTEM_PROMPT
        self.meta: Dict = {"name": "Sili-Ultra-4B-AllINT4", "quant_format": "physical_uint8_packed_signed_int4_g32"}

        print(f"[Sili-Ultra] Loading tokenizer from: {tokenizer_id}")
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        if ckpt_path and os.path.isfile(ckpt_path):
            print(f"[Sili-Ultra] Unpacking physical uint8 INT4 checkpoint: {ckpt_path} -> {self.device} ({self.dtype})")
            pkg = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            self.meta = pkg.get("meta", self.meta)
            self.system_prompt = self.meta.get("system_prompt", DEFAULT_SYSTEM_PROMPT)
            cfg_dict = pkg.get("config_dict")
            if cfg_dict:
                from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
                cfg = Qwen3Config.from_dict(cfg_dict)
            else:
                cfg = AutoConfig.from_pretrained(tokenizer_id, trust_remote_code=True)
            model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
            sd: Dict[str, torch.Tensor] = {}
            for k, v in pkg["non_quant_fp16"].items():
                sd[k] = v.to(self.dtype)
            for layer_name, entry in pkg["packed_int4_layers"].items():
                sd[f"{layer_name}.weight"] = unpack_physical_uint8(entry, self.dtype)
                if "bias_fp16" in entry:
                    sd[f"{layer_name}.bias"] = entry["bias_fp16"].to(self.dtype)
            missing, unexpected = model.load_state_dict(sd, strict=False)
            print(f"[Sili-Ultra] Unpacked {len(pkg['packed_int4_layers'])} INT4 layers (missing={len(missing)}, unexpected={len(unexpected)})")
            self.model = model.to(self.device, dtype=self.dtype).eval()
        elif hf_model:
            print(f"[Sili-Ultra] Loading HF checkpoint: {hf_model} -> {self.device} ({self.dtype})")
            self.model = AutoModelForCausalLM.from_pretrained(
                hf_model, torch_dtype=self.dtype, trust_remote_code=True
            ).to(self.device).eval()
        else:
            raise ValueError("Please provide either --ckpt <allint4_sili_ultra_4b_packed.pt> or --hf-model <path_or_id>")

        self.model.config.use_cache = True
        print(f"[Sili-Ultra] Ready on {self.device} ({self.dtype})! Live edge_tts={HAS_EDGE_TTS}")

    @torch.no_grad()
    def chat(self, message: str, state: Optional[Dict] = None, history: Optional[List[Dict[str, str]]] = None, max_new_tokens: int = 180) -> Dict:
        msgs: List[Dict[str, str]] = [{"role": "system", "content": self.system_prompt}]
        if history:
            for turn in history[-8:]:
                role = turn.get("role")
                content = str(turn.get("content", "")).strip()
                if role in ("user", "assistant") and content:
                    msgs.append({"role": role, "content": content})

        user_text = message.strip()
        if state and isinstance(state, dict):
            # Optional lightweight embodied sensor context hint if provided by stage
            hint_parts = []
            if "world_flipped" in state and state["world_flipped"]:
                hint_parts.append("世界法则已翻转")
            if "sulk_level" in state and float(state.get("sulk_level", 0)) > 0.4:
                hint_parts.append("小硅刚才被整蛊有点傲娇")
            if hint_parts:
                user_text = f"[状态:{','.join(hint_parts)}] {user_text}"
        msgs.append({"role": "user", "content": user_text})

        prompt_str = self.tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        enc = self.tokenizer(prompt_str, return_tensors="pt").to(self.device)
        t0 = time.perf_counter()
        gen = self.model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.65,
            top_p=0.90,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        lat_ms = (time.perf_counter() - t0) * 1000.0
        new_ids = gen[0, enc["input_ids"].shape[1]:]
        raw = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        parsed = parse_sili_response(raw)
        mode = parsed["mode"]
        active_bits = 63.84 if mode == "S14" else (0.25 if mode == "S0" else 4.56)
        return {
            "emo": parsed["emo"],
            "act": parsed["act"],
            "mode": mode,
            "reply": parsed["reply"],
            "raw": raw,
            "protocol_valid": parsed["protocol_valid"],
            "latency_ms": round(lat_ms, 1),
            "active_bits": active_bits,
            "device": str(self.device),
        }


def make_handler(engine: SiliUltraEngine):
    class SiliRequestHandler(BaseHTTPRequestHandler):
        def _set_cors(self):
            # Local-dev loopback CORS wildcard for localhost / file:// companion UI access.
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
                    "model": engine.meta.get("name", "Sili-Ultra-4B-AllINT4"),
                    "device": str(engine.device),
                    "dtype": str(engine.dtype),
                    "edge_tts_available": HAS_EDGE_TTS,
                    "default_tts_voice": "zh-CN-XiaoyiNeural",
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
            if path == "/sili/av":
                msg = str(req.get("message", "")).strip()
                if not msg:
                    self._send_json(400, {"error": "Missing 'message' field"})
                    return
                try:
                    res = engine.chat(
                        message=msg,
                        state=req.get("state"),
                        history=req.get("history"),
                        max_new_tokens=int(req.get("max_new_tokens", 96)),
                    )
                    reply = res.get("reply", "")
                    emo = str(res.get("emo", "happy")).lower()
                    prosody = {
                        "excited": ("+8%", "+4Hz"), "happy": ("+4%", "+3Hz"), "shy_blush": ("-3%", "+3Hz"),
                        "curious": ("+2%", "+2Hz"), "surprised": ("+10%", "+5Hz"), "grumpy": ("+6%", "-3Hz"),
                        "sleepy": ("-15%", "-4Hz"), "deep_think": ("-4%", "+0Hz"),
                    }.get(emo, ("+3%", "+3Hz"))
                    clean_tts = re.sub(r"[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]", "", reply).strip()
                    if HAS_EDGE_TTS and clean_tts:
                        voice = "zh-CN-XiaoyiNeural" if has_cjk(clean_tts) else "en-US-AnaNeural"
                        try:
                            mp3_bytes = asyncio.run(synth_edge_tts_mp3(clean_tts, voice=voice, rate=prosody[0], pitch=prosody[1]))
                            res["audio_b64"] = base64.b64encode(mp3_bytes).decode("ascii")
                            res["audio_mime"] = "audio/mpeg"
                            res["tts_voice"] = voice
                        except Exception as tts_exc:
                            res["tts_fallback_reason"] = str(tts_exc)
                    self._send_json(200, res)
                except Exception as exc:
                    self._send_json(500, {"error": f"AV inference failed: {exc}"})
                return

            if path == "/sili":
                msg = str(req.get("message", "")).strip()
                if not msg:
                    self._send_json(400, {"error": "Missing 'message' field"})
                    return
                try:
                    res = engine.chat(
                        message=msg,
                        state=req.get("state"),
                        history=req.get("history"),
                        max_new_tokens=int(req.get("max_new_tokens", 180)),
                    )
                    self._send_json(200, res)
                except Exception as exc:
                    self._send_json(500, {"error": f"Inference failed: {exc}"})
                return

            if path == "/sili/tts":
                text = str(req.get("text", "")).strip()
                if not text:
                    self._send_json(400, {"error": "Missing 'text' field"})
                    return
                if not HAS_EDGE_TTS:
                    self._send_json(200, {
                        "fallback": "browser_speech",
                        "text": text,
                        "reason": "edge_tts not installed (pip install edge-tts for neural voice)",
                    })
                    return
                voice = req.get("voice") or ("zh-CN-XiaoyiNeural" if has_cjk(text) else "en-US-AnaNeural")
                rate = str(req.get("rate", "+4%"))
                pitch = str(req.get("pitch", "+4Hz"))
                try:
                    mp3_bytes = asyncio.run(synth_edge_tts_mp3(text, voice=voice, rate=rate, pitch=pitch))
                    self.send_response(200)
                    self._set_cors()
                    self.send_header("Content-Type", "audio/mpeg")
                    self.send_header("Content-Length", str(len(mp3_bytes)))
                    self.send_header("X-Sili-TTS-Voice", voice)
                    self.end_headers()
                    self.wfile.write(mp3_bytes)
                except Exception as exc:
                    self._send_json(200, {
                        "fallback": "browser_speech",
                        "text": text,
                        "reason": f"edge_tts runtime fallback: {exc}",
                    })
                return

            self._send_json(404, {"error": f"Unknown POST path: {self.path}"})

        def log_message(self, fmt, *args):
            print(f"[Sili-Ultra HTTP] {self.address_string()} - {fmt % args}")

    return SiliRequestHandler


def main():
    parser = argparse.ArgumentParser(description="Sili-Ultra 4B Local Companion & Live Neural TTS Server")
    parser.add_argument("--ckpt", type=str, default="./allint4_sili_ultra_4b_packed.pt", help="Path to packed INT4 .pt checkpoint")
    parser.add_argument("--hf-model", type=str, default=None, help="Optional standard HF checkpoint path/repo instead of --ckpt")
    parser.add_argument("--tokenizer", type=str, default="Qwen/Qwen3-4B-Instruct-2507", help="Tokenizer path or HF repo id")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    engine = SiliUltraEngine(
        ckpt_path=args.ckpt if not args.hf_model else None,
        hf_model=args.hf_model,
        tokenizer_id=args.tokenizer,
        device_str=args.device,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"[Sili-Ultra] Listening on http://{args.host}:{args.port} (POST /sili, POST /sili/tts, GET /health)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Sili-Ultra] Shutting down cleanly.")
        server.server_close()


if __name__ == "__main__":
    main()
