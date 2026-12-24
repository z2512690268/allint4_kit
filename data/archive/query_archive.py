#!/usr/bin/env python3
"""Zero-dependency CLI query tool for AllINT4 raw experiment data archive (`data/archive/`).

Usage:
  python3 data/archive/query_archive.py --summary
  python3 data/archive/query_archive.py --domain 15_mmlu
  python3 data/archive/query_archive.py --search "5.1036"
  python3 data/archive/query_archive.py --show 06_production_serving_and_dom_accel/03_prod_349task_high_concurrency_summary.json
  python3 data/archive/query_archive.py --verify
"""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

ARCH = Path(__file__).resolve().parent
MANIFEST = ARCH / "MANIFEST.json"


def load_manifest():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


_EMBEDDED_POSIX_ABS_RE = re.compile(
    r"(?<![A-Za-z0-9_.:/-])/(?:workspace|mnt|home|Users|tmp|var|opt|etc|usr|root|data|srv|bin|sbin|lib|proc|dev|sys|run|media|Volumes)/[^\s\"'`)]+"
)
_FILE_URI_RE = re.compile(r"file:///", re.IGNORECASE)
_WINDOWS_ABS_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_.:/\\])[A-Za-z]:(?:\\|/(?!/))|(?<![A-Za-z0-9_.:/\\])\\\\[A-Za-z0-9_.-]+\\)"
)


def _contains_abs_path(text: str) -> bool:
    return bool(
        os.path.isabs(text)
        or _EMBEDDED_POSIX_ABS_RE.search(text)
        or _FILE_URI_RE.search(text)
        or _WINDOWS_ABS_RE.search(text)
    )


def _find_abs_paths(obj, loc=""):
    hits = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and _contains_abs_path(k):
                hits.append((f"{loc}[key]", k))
            hits.extend(_find_abs_paths(v, f"{loc}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            hits.extend(_find_abs_paths(v, f"{loc}[{i}]"))
    elif isinstance(obj, str):
        if _contains_abs_path(obj):
            hits.append((loc, obj))
    return hits


def verify_archive(arch_dir: Path = ARCH):
    """Bidirectionally verify MANIFEST.json against on-disk archive JSONs."""
    manifest_path = arch_dir / "MANIFEST.json"
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors = []

    manifest_entries = man.get("files", [])
    manifest_paths = [e["path"] for e in manifest_entries]
    manifest_set = set(manifest_paths)

    if len(manifest_paths) != len(manifest_set):
        errors.append("Duplicate paths found in MANIFEST.json")

    disk_paths = sorted(
        p.relative_to(arch_dir).as_posix()
        for p in arch_dir.rglob("*.json")
        if p.name != "MANIFEST.json"
    )
    disk_set = set(disk_paths)

    missing_on_disk = sorted(manifest_set - disk_set)
    unlisted_on_disk = sorted(disk_set - manifest_set)
    for rel in missing_on_disk:
        errors.append(f"Listed in MANIFEST.json but missing on disk: {rel}")
    for rel in unlisted_on_disk:
        errors.append(f"Present on disk but missing from MANIFEST.json: {rel}")

    total_bytes = 0
    entry_domain_counts = {}
    path_domain_counts = {}
    path_domain_bytes = {}
    for e in manifest_entries:
        rel = e["path"]
        entry_domain = e.get("domain")
        if "/" not in rel:
            errors.append(f"Path missing domain prefix in MANIFEST.json: {rel!r}")
            path_domain = ""
        else:
            path_domain = rel.split("/")[0]
            if entry_domain != path_domain:
                errors.append(
                    f"Domain mismatch for {rel}: manifest domain={entry_domain!r} != path prefix={path_domain!r}"
                )
        if isinstance(entry_domain, str) and entry_domain:
            entry_domain_counts[entry_domain] = entry_domain_counts.get(entry_domain, 0) + 1
        if path_domain:
            path_domain_counts[path_domain] = path_domain_counts.get(path_domain, 0) + 1

        p = arch_dir / rel
        if not p.is_file():
            continue
        raw = p.read_bytes()
        total_bytes += len(raw)
        if path_domain:
            path_domain_bytes[path_domain] = path_domain_bytes.get(path_domain, 0) + len(raw)
        if len(raw) != e["size_bytes"]:
            errors.append(f"Size mismatch for {rel}: manifest={e['size_bytes']} actual={len(raw)}")
        sha16 = hashlib.sha256(raw).hexdigest()[:16]
        if sha16 != e["sha256_16"]:
            errors.append(f"SHA256 mismatch for {rel}: manifest={e['sha256_16']} actual={sha16}")
        try:
            obj = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            errors.append(f"Invalid JSON in {rel}: {exc}")
            continue
        abs_hits = _find_abs_paths(obj)
        for loc, val in abs_hits:
            errors.append(f"Absolute path in {rel}{loc}: {val!r}")

    if man.get("total_files") != len(manifest_entries):
        errors.append(f"total_files mismatch: manifest={man.get('total_files')} actual={len(manifest_entries)}")
    if man.get("total_bytes") != total_bytes:
        errors.append(f"total_bytes mismatch: manifest={man.get('total_bytes')} actual={total_bytes}")

    expected_domains = sorted(path_domain_counts)
    if sorted(man.get("domains", [])) != expected_domains:
        errors.append(f"domains mismatch: manifest={man.get('domains')} actual={expected_domains}")
    if entry_domain_counts != path_domain_counts:
        errors.append(
            f"per-domain file count mismatch between entry domains and path prefixes: "
            f"entries={entry_domain_counts} paths={path_domain_counts}"
        )
    if "domain_counts" in man and man["domain_counts"] != path_domain_counts:
        errors.append(
            f"domain_counts mismatch: manifest={man['domain_counts']} actual={path_domain_counts}"
        )
    if "domain_bytes" in man and man["domain_bytes"] != path_domain_bytes:
        errors.append(
            f"domain_bytes mismatch: manifest={man['domain_bytes']} actual={path_domain_bytes}"
        )

    return errors, len(manifest_entries), len(expected_domains), total_bytes


def main():
    ap = argparse.ArgumentParser(description="Query AllINT4 sanitized raw benchmark & verification archive.")
    ap.add_argument("--summary", action="store_true", help="Show domain breakdown and archive totals")
    ap.add_argument("--domain", type=str, help="List files matching domain substring")
    ap.add_argument("--search", type=str, help="Case-insensitive regex/text search across all archived JSON files")
    ap.add_argument("--show", type=str, help="Pretty-print a specific archived JSON file (relative to data/archive/)")
    ap.add_argument("--verify", action="store_true", help="Bidirectionally verify MANIFEST.json against all on-disk archive JSON files")
    ap.add_argument("--max-hits", type=int, default=30, help="Max search hits to display")
    args = ap.parse_args()

    if args.verify:
        errors, n_files, n_domains, total_bytes = verify_archive(ARCH)
        if errors:
            for err in errors:
                print(f"ERROR: {err}")
            raise SystemExit(f"Archive verification FAILED with {len(errors)} error(s).")
        print(f"OK: verified {n_files} JSON files ({total_bytes} bytes) across {n_domains} domains; 0 missing/unlisted/corrupt/abs-path errors.")
        return

    man = load_manifest()
    if args.show:
        target = (ARCH / args.show).resolve()
        if not target.is_file() or ARCH not in target.parents:
            raise SystemExit(f"Not found in archive: {args.show}")
        print(target.read_text(encoding="utf-8"))
        return

    if args.search:
        pat = re.compile(args.search, re.I)
        hits = 0
        for entry in man["files"]:
            p = ARCH / entry["path"]
            for ln, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                if pat.search(line):
                    print(f"{entry['path']}:{ln}: {line.strip()[:140]}")
                    hits += 1
                    if hits >= args.max_hits:
                        print(f"... (reached --max-hits={args.max_hits})")
                        return
        print(f"Total hits: {hits}")
        return

    if args.domain:
        sub = args.domain.lower()
        matched = [e for e in man["files"] if sub in e["domain"].lower() or sub in e["path"].lower()]
        for e in matched:
            print(f"{e['path']:72s} {e['size_bytes']/1024:7.1f} KB  sha={e['sha256_16']}  keys={e['top_keys'][:4]}")
        print(f"Matched {len(matched)} files.")
        return

    # Default: summary
    counts = {}
    for e in man["files"]:
        d = e["domain"]
        c, b = counts.get(d, (0, 0))
        counts[d] = (c + 1, b + e["size_bytes"])
    print(f"AllINT4 Raw Data Archive ({man['archive_version']}, {man['generated_date']})")
    print(f"Total: {man['total_files']} JSON files, {man['total_bytes']/1024/1024:.2f} MB across {len(counts)} domains\n")
    for d, (c, b) in sorted(counts.items()):
        print(f"  {d:35s} : {c:3d} files  ({b/1024:7.1f} KB)")


if __name__ == "__main__":
    main()
