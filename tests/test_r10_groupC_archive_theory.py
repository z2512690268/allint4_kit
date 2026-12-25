#!/usr/bin/env python3
"""Regression tests for archive sanitization, manifest verification, and path scanner."""

import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ARCHIVE_DIR = REPO_ROOT / "data" / "archive"
MANIFEST_PATH = ARCHIVE_DIR / "MANIFEST.json"
QUERY_SCRIPT = ARCHIVE_DIR / "query_archive.py"


def _load_query_archive():
    spec = importlib.util.spec_from_file_location("query_archive_r10", QUERY_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class TestArchiveIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qa = _load_query_archive()

    def test_rtl_synthesis_jsons_sanitized(self):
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

    def test_abs_path_scanner_values_keys_windows_and_no_false_positives(self):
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
        self.assertEqual(len(hits), 10, f"Expected 10 detections, got {hits}")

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

    def test_verify_cli_passes_across_all_retained_jsons(self):
        res = subprocess.run(
            [sys.executable, "-B", str(QUERY_SCRIPT), "--verify"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
        self.assertIn("OK: verified", res.stdout)
        self.assertIn("10 domains", res.stdout)

    def test_real_archive_passes_and_swapped_domains_report_2_errors(self):
        errors, n_files, n_domains, total_bytes = self.qa.verify_archive(ARCHIVE_DIR)
        self.assertEqual(errors, [])
        self.assertEqual(n_domains, 10)
        self.assertGreater(n_files, 100)
        self.assertGreater(total_bytes, 0)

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

        self.assertEqual(len(swapped_errors), 2)
        for err in swapped_errors:
            self.assertIn("Domain mismatch", err)

    def test_domain_counts_summary_mismatch_detected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            d1, d2 = root / "01_alpha", root / "02_beta"
            d1.mkdir()
            d2.mkdir()
            f1, f2 = d1 / "a.json", d2 / "b.json"
            f1.write_text('{"x": 1}\n', encoding="utf-8")
            f2.write_text('{"y": 2}\n', encoding="utf-8")
            b1, b2 = f1.read_bytes(), f2.read_bytes()
            man = {
                "total_files": 2,
                "total_bytes": len(b1) + len(b2),
                "domains": ["01_alpha", "02_beta"],
                "domain_counts": {"01_alpha": 2, "02_beta": 0},
                "files": [
                    {"domain": "01_alpha", "path": "01_alpha/a.json", "size_bytes": len(b1), "sha256_16": hashlib.sha256(b1).hexdigest()[:16]},
                    {"domain": "02_beta", "path": "02_beta/b.json", "size_bytes": len(b2), "sha256_16": hashlib.sha256(b2).hexdigest()[:16]},
                ],
            }
            (root / "MANIFEST.json").write_text(json.dumps(man), encoding="utf-8")
            errs, _, _, _ = self.qa.verify_archive(root)
            self.assertTrue(any("domain_counts mismatch" in e for e in errs))


if __name__ == "__main__":
    unittest.main()
