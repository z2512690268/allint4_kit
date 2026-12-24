#!/usr/bin/env python3
"""Regression tests for Codex Round 10 Group C (P1-15, P1-16, P1-17)."""

import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ARCHIVE_DIR = REPO_ROOT / "data" / "archive"
MANIFEST_PATH = ARCHIVE_DIR / "MANIFEST.json"
QUERY_SCRIPT = ARCHIVE_DIR / "query_archive.py"
ARTICLE_27 = (
    REPO_ROOT / "docs" / "articles" / "27_margin_density_flip_law_and_bstar_phase_transition.md"
)


def _load_query_archive():
    spec = importlib.util.spec_from_file_location("query_archive_r10", QUERY_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class TestR10GroupCArchiveAndTheory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qa = _load_query_archive()

    # ------------------------------------------------------------------
    # P1-15: Embedded paths, keys, Windows paths, and RTL JSON cleanup
    # ------------------------------------------------------------------
    def test_p1_15_rtl_synthesis_jsons_sanitized(self):
        for rel in (
            "04_architecture_rtl_and_simplex/dual_pdk_synthesis.json",
            "04_architecture_rtl_and_simplex/exp005b_rtl_synthesis_isow.json",
        ):
            p = ARCHIVE_DIR / rel
            raw_text = p.read_text(encoding="utf-8")
            self.assertNotIn("/workspace/", raw_text, f"{rel} still leaks /workspace/ path")
            obj = json.loads(raw_text)
            self.assertIn("clang++", obj["yosys_version"])
            self.assertEqual(self.qa._find_abs_paths(obj), [], f"{rel} triggered abs-path scanner")

    def test_p1_15_abs_path_scanner_values_keys_windows_and_no_false_positives(self):
        # Must detect whole-string POSIX, embedded POSIX, file:///, Windows drive/UNC, and dict keys
        bad_payload = {
            "whole_posix": "/etc/passwd",
            "embedded_posix": "Yosys 0.72 (Clang /workspace/YoWASP/yosys/bin/clang++ 22.1.0)",
            "embedded_home": "saved=(/home/alice/run.json)",
            "file_uri": "see file:///Users/bob/report.json for details",
            "win_drive_bs": r"log at C:\Users\alice\run.log",
            "win_drive_fs": "output D:/builds/out.json",
            "win_unc": r"share \\fileserver01\archive\data.json",
            "/workspace/secret_key": "benign_value",
            "embedded_key /mnt/data/cache": 42,
            r"C:\Windows\System32": 0,
        }
        hits = self.qa._find_abs_paths(bad_payload)
        hit_vals = {val for _, val in hits}
        self.assertEqual(len(hits), 10, f"Expected 10 detections, got {hits}")
        for expected in (
            "/etc/passwd",
            "Yosys 0.72 (Clang /workspace/YoWASP/yosys/bin/clang++ 22.1.0)",
            "saved=(/home/alice/run.json)",
            "see file:///Users/bob/report.json for details",
            r"log at C:\Users\alice\run.log",
            "output D:/builds/out.json",
            r"share \\fileserver01\archive\data.json",
            "/workspace/secret_key",
            "embedded_key /mnt/data/cache",
            r"C:\Windows\System32",
        ):
            self.assertIn(expected, hit_vals)

        # Must NOT false-positive on URLs or harmless ratios / fractions
        good_payload = {
            "url_https": "https://arxiv.org/abs/2612.34098",
            "url_with_home": "https://example.com/home/user/docs",
            "url_with_port": "http://localhost:8080/data/metrics",
            "fraction": "1/2",
            "quant_ratio": "W4/W8",
            "dtype_pair": "INT4/INT8",
            "units": "1200 tok/s",
            "relative_path": "04_architecture_rtl_and_simplex/dual_pdk_synthesis.json",
            "W4/W8": "ratio_key_ok",
        }
        self.assertEqual(self.qa._find_abs_paths(good_payload), [])

    def test_p1_15_verify_cli_passes_across_all_216_jsons(self):
        res = subprocess.run(
            [sys.executable, "-B", str(QUERY_SCRIPT), "--verify"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
        self.assertIn("216 JSON files", res.stdout)
        self.assertIn("15 domains", res.stdout)

    # ------------------------------------------------------------------
    # P1-16: Per-entry domain prefix validation & per-domain summaries
    # ------------------------------------------------------------------
    def test_p1_16_real_archive_passes_and_swapped_domains_report_2_errors(self):
        errors, n_files, n_domains, total_bytes = self.qa.verify_archive(ARCHIVE_DIR)
        self.assertEqual(errors, [])
        self.assertEqual(n_files, 216)
        self.assertEqual(n_domains, 15)
        self.assertGreater(total_bytes, 0)

        # Swap entry["domain"] between two entries from different domains in memory
        man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        idx_a = 0
        dom_a = man["files"][idx_a]["domain"]
        idx_b = next(i for i, e in enumerate(man["files"]) if e["domain"] != dom_a)
        man["files"][idx_a]["domain"], man["files"][idx_b]["domain"] = (
            man["files"][idx_b]["domain"],
            man["files"][idx_a]["domain"],
        )
        swapped_text = json.dumps(man)

        orig_read_text = Path.read_text

        def _patched_read_text(path_self, *args, **kwargs):
            if path_self.resolve() == MANIFEST_PATH.resolve():
                return swapped_text
            return orig_read_text(path_self, *args, **kwargs)

        try:
            Path.read_text = _patched_read_text
            swapped_errors, _, _, _ = self.qa.verify_archive(ARCHIVE_DIR)
        finally:
            Path.read_text = orig_read_text

        self.assertEqual(
            len(swapped_errors),
            2,
            f"Swapping 2 entries' domain fields must report exactly 2 explicit errors, got: {swapped_errors}",
        )
        self.assertIn(man["files"][idx_a]["path"], swapped_errors[0])
        self.assertIn(man["files"][idx_b]["path"], swapped_errors[1])
        for err in swapped_errors:
            self.assertIn("Domain mismatch", err)

    def test_p1_16_domain_counts_summary_mismatch_detected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            d1 = root / "01_alpha"
            d2 = root / "02_beta"
            d1.mkdir()
            d2.mkdir()
            f1 = d1 / "a.json"
            f2 = d2 / "b.json"
            f1.write_text('{"x": 1}\n', encoding="utf-8")
            f2.write_text('{"y": 2}\n', encoding="utf-8")

            b1, b2 = f1.read_bytes(), f2.read_bytes()
            man = {
                "total_files": 2,
                "total_bytes": len(b1) + len(b2),
                "domains": ["01_alpha", "02_beta"],
                "domain_counts": {"01_alpha": 2, "02_beta": 0},  # corrupted summary
                "files": [
                    {
                        "domain": "01_alpha",
                        "path": "01_alpha/a.json",
                        "size_bytes": len(b1),
                        "sha256_16": hashlib.sha256(b1).hexdigest()[:16],
                    },
                    {
                        "domain": "02_beta",
                        "path": "02_beta/b.json",
                        "size_bytes": len(b2),
                        "sha256_16": hashlib.sha256(b2).hexdigest()[:16],
                    },
                ],
            }
            (root / "MANIFEST.json").write_text(json.dumps(man), encoding="utf-8")
            errs, _, _, _ = self.qa.verify_archive(root)
            self.assertTrue(
                any("domain_counts mismatch" in e for e in errs),
                f"Expected domain_counts mismatch error, got: {errs}",
            )

    # ------------------------------------------------------------------
    # P1-17: Article 27 Theorem 2 assumptions & withdrawn McNemar ordering
    # ------------------------------------------------------------------
    def test_p1_17_article27_theorem2_complete_assumptions_and_counterexamples(self):
        text = ARTICLE_27.read_text(encoding="utf-8")

        # 1. Exact general prefactor with E[U_+] and Gaussian assumption U ~ N(0, 1)
        self.assertIn(r"\mathbb{E}[U_+]", text)
        self.assertIn(r"U \sim \mathcal{N}(0, 1)", text)
        self.assertIn(r"\sqrt{2/\pi}", text)
        self.assertIn(r"R \in \{0, \sqrt{2}\}", text)
        self.assertIn(r"1/\sqrt{2}", text)

        # Verify math of Gaussian prefactor & radial mixture counterexample
        eu_plus_gauss = 1.0 / math.sqrt(2.0 * math.pi)
        self.assertAlmostEqual(2.0 * eu_plus_gauss, math.sqrt(2.0 / math.pi), places=12)
        er2 = 0.5 * (0.0 ** 2) + 0.5 * (math.sqrt(2.0) ** 2)
        er = 0.5 * 0.0 + 0.5 * math.sqrt(2.0)
        self.assertAlmostEqual(er2, 1.0, places=12)
        self.assertAlmostEqual(er, 1.0 / math.sqrt(2.0), places=12)

        # 2. Boundary calibration / label-balance condition and one-sided flip worst case
        self.assertIn(r"P(y = y_{(1)} \mid \Delta \to 0^+) = P(y = y_{(2)} \mid \Delta \to 0^+)", text)
        self.assertIn(r"\Theta(\overline{\mathrm{KL}}_{\mathrm{ABCD}}^{1/2})", text)

        # 3. Unconditional McNemar <= flip ordering MUST be withdrawn
        self.assertNotIn(
            r"$$b^*_{\text{acc}}(M,\epsilon) \;\le\; b^*_{\text{McNemar}}(M,\alpha) \;\le\; b^*_{\text{flip}}(M,\epsilon).$$",
            text,
        )
        # Only b*_acc <= b*_flip is unconditional via |Delta Acc| = |p_01 - p_10| <= p_10 + p_01 = F_corr
        self.assertIn(r"|p_{01} - p_{10}|", text)
        self.assertIn(r"p_{10} + p_{01} = F_{\text{corr}}", text)
        self.assertIn(r"b^*_{\text{acc}}(M,\epsilon) \;\le\; b^*_{\text{flip}}(M,\epsilon)", text)

        # 4. Exact n_10 = 10, n_01 = 0 counterexample numerically and in text
        n_total, eps, alpha, n10, n01 = 14042, 0.005, 0.05, 10, 0
        f_corr = (n10 + n01) / n_total
        mcnemar_p = 2.0 / (2 ** (n10 + n01))
        self.assertLess(f_corr, eps)
        self.assertLess(mcnemar_p, alpha)
        self.assertIn("n_{10} = 10", text)
        self.assertIn("n_{01} = 0", text)
        self.assertIn("2 / 2^{10}", text)

        # 5. Empirical ordering & exact archived Llama joint gate field name
        self.assertIn("bstar_discrete_acc_and_mcnemar", text)
        self.assertIn("8.250256948", text)
        self.assertIn(r"b^*_{\text{acc}} \le b^*_{\text{acc\_and\_mcnemar}} \le b^*_{\text{flip}}", text)


if __name__ == "__main__":
    unittest.main()
