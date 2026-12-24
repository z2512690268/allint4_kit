"""Small deterministic checks for the checkpoint representation and audit hooks."""
from pathlib import Path
import sys
import unittest

_INFERENCE_DIR = str(Path(__file__).resolve().parents[1] / "allint4" / "inference")
if _INFERENCE_DIR not in sys.path:
    sys.path.insert(0, _INFERENCE_DIR)

import torch

from backend_ops import (BACKEND, decode_e5m3_u8, encode_e5m3_u8, fwht_128_addsub,
                         pack_int4_nibbles, unpack_int4_nibbles)
from sandbox import AllINT4Sandbox
from source_adapters import decode_fp4_e2m1_nibbles, decode_ue8m0


class TestCore(unittest.TestCase):
    def test_nibbles(self):
        q = torch.tensor([[-8, 7, 0, 1, 8, -1]], dtype=torch.int8)
        packed = pack_int4_nibbles(q)
        self.assertEqual(packed.tolist(), [[0xF1, 0x98, 0x7F]])
        self.assertTrue(torch.equal(unpack_int4_nibbles(packed), q.clamp(-7, 7)))

    def test_scales(self):
        codes = torch.arange(256, dtype=torch.uint8)
        self.assertTrue(torch.equal(encode_e5m3_u8(decode_e5m3_u8(codes)), codes))

    def test_fp4(self):
        packed = torch.tensor([[0xF1, 0x73]], dtype=torch.uint8)
        self.assertEqual(decode_fp4_e2m1_nibbles(packed).tolist(), [[0.5, -6.0, 1.5, 6.0]])
        self.assertEqual(decode_ue8m0(torch.tensor([126, 127, 128])).tolist(), [0.5, 1.0, 2.0])

    def test_fwht(self):
        x = torch.linspace(-1, 1, 512).view(2, 256)
        torch.testing.assert_close(fwht_128_addsub(fwht_128_addsub(x)), x)

    def test_audit(self):
        q = torch.ones((2, 2), dtype=torch.int32)
        with AllINT4Sandbox() as audit:
            self.assertTrue(torch.equal(q @ q, 2 * q))
            with self.assertRaisesRegex(RuntimeError, "BLOCKED float GEMM"):
                torch.mm(q.float(), q.float())
        self.assertEqual(audit.banned_aten_float_gemm_calls, 1)
        self.assertEqual(audit.int_gemm_calls, 1)

    @unittest.skipIf(BACKEND.cpu_lib is None, "CPU kernel unavailable")
    def test_cpu_gemm(self):
        # A five-row weight tests both the four-row tile and the tail.
        gen = torch.Generator().manual_seed(7)
        x, w = [torch.randint(-7, 8, (n, 256), generator=gen, dtype=torch.int8)
                for n in (3, 5)]
        packed = pack_int4_nibbles(w)
        sx, sw = torch.ones(3, 2), torch.ones(5, 2)
        out = torch.empty(3, 5)
        BACKEND.cpu_lib.cpu_g128_u8_gemm(
            x.data_ptr(), None, sx.data_ptr(), packed.data_ptr(), None, sw.data_ptr(),
            out.data_ptr(), 3, 5, 256, 0, 0)
        torch.testing.assert_close(out, (x.int() @ w.int().T).float(), atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
