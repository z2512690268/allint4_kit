#!/usr/bin/env python3
"""Regression tests for Codex Round 9 Group 1 (R9-P1-20, R9-P1-21, R9-P1-22, R9-P1-23)."""

import hashlib
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ARCHIVE_DIR = REPO_ROOT / "data" / "archive"
MANIFEST_PATH = ARCHIVE_DIR / "MANIFEST.json"
QUERY_SCRIPT = ARCHIVE_DIR / "query_archive.py"
ARCHIVE_README = ARCHIVE_DIR / "README.md"
ROOT_README = REPO_ROOT / "README.md"
ARTICLE_27 = REPO_ROOT / "docs" / "articles" / "27_margin_density_flip_law_and_bstar_phase_transition.md"
OVERVIEW_00 = REPO_ROOT / "docs" / "articles" / "00_start_here_3min_overview.md"

EXPECTED_6_MODELS = {
    "Llama-3.1-8B-Instruct",
    "Qwen2.5-7B-Instruct",
    "Qwen3-4B-Instruct-2507",
    "Qwen3-8B",
    "Qwen3.5-0.8B",
    "Qwen3.5-4B",
}


def _find_abs_paths(obj, loc=""):
    hits = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            hits.extend(_find_abs_paths(v, f"{loc}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            hits.extend(_find_abs_paths(v, f"{loc}[{i}]"))
    elif isinstance(obj, str):
        if os.path.isabs(obj) or any(tok in obj for tok in ("/mnt/", "/home/", "/Users/", "/tmp/")):
            hits.append((loc, obj))
    return hits


class TestR9Group1ArchiveAndDocs(unittest.TestCase):
    def test_r9_p1_20_zero_absolute_paths_in_all_archive_jsons(self):
        all_jsons = sorted(ARCHIVE_DIR.rglob("*.json"))
        self.assertGreaterEqual(len(all_jsons), 211)
        offenders = []
        for jf in all_jsons:
            data = json.loads(jf.read_text(encoding="utf-8"))
            hits = _find_abs_paths(data)
            for loc, val in hits:
                offenders.append(f"{jf.relative_to(ARCHIVE_DIR)}{loc}={val!r}")
        self.assertEqual(offenders, [], f"Found unsanitized absolute paths: {offenders}")

    def test_r9_p1_21_manifest_bidirectional_completeness_and_checksums(self):
        man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        entries = man["files"]
        manifest_paths = [e["path"] for e in entries]
        self.assertEqual(len(manifest_paths), len(set(manifest_paths)), "Duplicate manifest entries")

        disk_paths = sorted(
            p.relative_to(ARCHIVE_DIR).as_posix()
            for p in ARCHIVE_DIR.rglob("*.json")
            if p.name != "MANIFEST.json"
        )
        self.assertEqual(set(manifest_paths), set(disk_paths), "Manifest and disk JSON sets differ")
        self.assertEqual(man["total_files"], len(disk_paths))
        self.assertEqual(man["total_files"], 216)

        domains_on_disk = sorted({p.split("/")[0] for p in disk_paths})
        self.assertEqual(sorted(man["domains"]), domains_on_disk)
        self.assertEqual(len(domains_on_disk), 15)
        self.assertIn("14_mmlu_14042_intelligence_lossless", domains_on_disk)
        self.assertIn("15_mmlu_bstar_pareto_and_gsm8k", domains_on_disk)

        total_bytes = 0
        for e in entries:
            p = ARCHIVE_DIR / e["path"]
            self.assertTrue(p.is_file(), f"Missing archived file: {e['path']}")
            raw = p.read_bytes()
            total_bytes += len(raw)
            self.assertEqual(e["size_bytes"], len(raw), f"Size mismatch for {e['path']}")
            sha16 = hashlib.sha256(raw).hexdigest()[:16]
            self.assertEqual(e["sha256_16"], sha16, f"SHA-256 mismatch for {e['path']}")
        self.assertEqual(man["total_bytes"], total_bytes)

    def test_r9_p1_21_query_archive_cli_domains_and_verify(self):
        res_verify = subprocess.run(
            [sys.executable, "-B", str(QUERY_SCRIPT), "--verify"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_verify.returncode, 0, msg=res_verify.stdout + res_verify.stderr)
        self.assertIn("216 JSON files", res_verify.stdout)
        self.assertIn("15 domains", res_verify.stdout)

        res14 = subprocess.run(
            [sys.executable, "-B", str(QUERY_SCRIPT), "--domain", "14_mmlu"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res14.returncode, 0, msg=res14.stderr)
        self.assertIn("Matched 6 files.", res14.stdout)

        res15 = subprocess.run(
            [sys.executable, "-B", str(QUERY_SCRIPT), "--domain", "15_mmlu"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res15.returncode, 0, msg=res15.stderr)
        self.assertIn("Matched 14 files.", res15.stdout)

    def test_r9_p1_21_readme_counts_synced(self):
        arch_md = ARCHIVE_README.read_text(encoding="utf-8")
        root_md = ROOT_README.read_text(encoding="utf-8")
        for label, text in [("data/archive/README.md", arch_md), ("README.md", root_md)]:
            self.assertIn("210", text, f"{label} missing updated count 210")
            self.assertNotIn("196 份", text, f"{label} still has stale count '196 份'")
        self.assertIn("15 大领域", arch_md)
        self.assertNotIn("13 大领域", arch_md)
        self.assertIn("14_mmlu_14042_intelligence_lossless/", arch_md)
        self.assertIn("15_mmlu_bstar_pareto_and_gsm8k/", arch_md)

    def test_r9_p1_22_archived_models_and_rho_grid_match_docs(self):
        d14_models = set()
        for jf in (ARCHIVE_DIR / "14_mmlu_14042_intelligence_lossless").glob("*.json"):
            d14_models.add(json.loads(jf.read_text(encoding="utf-8"))["model_name"])
        self.assertEqual(d14_models, EXPECTED_6_MODELS)

        d15_models = set()
        for jf in (ARCHIVE_DIR / "15_mmlu_bstar_pareto_and_gsm8k").glob("*_pareto_act.json"):
            obj = json.loads(jf.read_text(encoding="utf-8"))
            d15_models.add(obj["config"]["model"])
            self.assertEqual(obj["config"]["rhos_parsed"], [0.0, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0])
        self.assertEqual(d15_models, EXPECTED_6_MODELS)

        llama = json.loads(
            (ARCHIVE_DIR / "15_mmlu_bstar_pareto_and_gsm8k" / "Llama-3.1-8B-Instruct_pareto_act.json").read_text(
                encoding="utf-8"
            )
        )
        bs = llama["summary"]["bstar_empirical"]
        self.assertAlmostEqual(bs["bstar_discrete_acc_only"], 8.250256948, places=6)
        self.assertEqual(bs["bstar_discrete_acc_only"], bs["bstar_discrete_acc_and_mcnemar"])

        art27 = ARTICLE_27.read_text(encoding="utf-8")
        ov00 = OVERVIEW_00.read_text(encoding="utf-8")
        root_md = ROOT_README.read_text(encoding="utf-8")

        for label, text in [("Article 27", art27), ("00_start_here", ov00), ("README.md", root_md)]:
            self.assertNotIn("Qwen3-1.7B", text, f"{label} erroneously lists Qwen3-1.7B")
            self.assertNotIn("0.75", text, f"{label} still contains wrong rho value 0.75")
            if label != "README.md":
                for model in EXPECTED_6_MODELS:
                    self.assertIn(model, text, f"{label} missing archived model {model}")
                self.assertIn("0.70", text, f"{label} missing exact rho value 0.70")
                for count_str in ("589,764", "84,252", "674,016"):
                    self.assertIn(count_str, text, f"{label} missing evaluation count {count_str}")

    def test_r9_p1_23_mathematical_and_statistical_rigor(self):
        art27 = ARTICLE_27.read_text(encoding="utf-8")
        ov00 = OVERVIEW_00.read_text(encoding="utf-8")
        root_md = ROOT_README.read_text(encoding="utf-8")

        # 1. Explicit perturbation assumptions & theorem vs empirical fit distinction in Article 27
        for required_phrase in (
            "各向同性",
            "正交",
            "局部独立",
            "二路平局主导",
            "对抗性",
            "渐近定理",
            "经验幂律拟合",
        ):
            self.assertIn(required_phrase, art27, f"Article 27 missing rigor term: {required_phrase}")

        # 2. Weak ordering <= (not unconditional strict ordering <) and archived coincidence cited
        self.assertIn(r"\le", art27)
        self.assertNotIn(
            r"b^*_{\text{acc}}(M,\epsilon) \;<\; b^*_{\text{McNemar}}(M,\alpha) \;<\; b^*_{\text{flip}}(M,\epsilon)",
            art27,
        )
        self.assertIn("8.250256948", art27)

        # 3. No equating McNemar p > 0.05 with unconditional statistical equivalence across all 3 docs
        forbidden_claims = (
            "达 McNemar 统计等价",
            "恢复到 McNemar 统计无损",
            "恢复到和 BF16 统计等价",
            "恢复到与 BF16 统计等价",
        )
        for label, text in [("Article 27", art27), ("00_start_here", ov00), ("README.md", root_md)]:
            for bad in forbidden_claims:
                self.assertNotIn(bad, text, f"{label} still contains unrigorous claim: {bad}")
            if label != "README.md":
                self.assertIn("TOST", text, f"{label} missing TOST/equivalence-bound rigor note")
                self.assertIn("[-0.292, +0.157]", text, f"{label} missing paired 95% Bootstrap CI example")


if __name__ == "__main__":
    unittest.main()
