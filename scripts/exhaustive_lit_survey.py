#!/usr/bin/env python3
"""
Exhaustive Multi-Database Automated Literature Survey Pipeline.

Queries 4 independent primary academic APIs with a cross-disciplinary synonym matrix:
  1. arXiv API (preprints & bleeding-edge 2024-2026 papers)
  2. OpenAlex API (250M+ cross-disciplinary works with citation counts & venues)
  3. DBLP API (CS conferences/journals: ISCA, MICRO, NeurIPS, ICML, ICLR, SC, etc.)
  4. Crossref API (DOI-backed IEEE/ACM/SIAM/Elsevier archival publications)

Outputs:
  - Raw deduplicated JSON database with full provenance (title, year, authors, venue,
    citations, DOI/URL, matched mechanism & synonym query)
  - Structured Markdown prior-art & hostile-reviewer novelty-kill report
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

# Official public scholarly metadata REST APIs (NO HTML scraping):
#   - arXiv Export API: https://info.arxiv.org/help/api/tou.html (1 conn, >= 3s delay)
#   - OpenAlex REST API: https://docs.openalex.org/ (CC0, polite pool via mailto, <= 10 req/s)
#   - DBLP Search API: https://dblp.org/faq/How+to+use+the+dblp+search+API.html (CC0, polite ~1 req/s)
#   - Crossref REST API: https://api.crossref.org/ (polite pool via mailto)
DEFAULT_MAILTO = os.environ.get("LIT_SURVEY_MAILTO", "user@example.org")
UA = f"AllINT4-LitSurvey/1.1 (polite-academic-api; mailto:{DEFAULT_MAILTO})"

_HOST_LOCKS: dict[str, threading.Lock] = {
    "arxiv": threading.Lock(),
    "openalex": threading.Lock(),
    "dblp": threading.Lock(),
    "crossref": threading.Lock(),
}
_HOST_LAST_TS: dict[str, float] = {k: 0.0 for k in _HOST_LOCKS}
_HOST_MIN_INTERVAL_S: dict[str, float] = {
    "arxiv": 3.1,     # arXiv official ToU: single connection, >= 3s between calls
    "dblp": 1.2,      # DBLP polite guideline: single connection, ~1 req/s
    "openalex": 0.25, # OpenAlex polite pool: well below 10 req/s
    "crossref": 0.25, # Crossref polite pool: well below 50 req/s
}

# Cross-disciplinary synonym matrix across all 5 core mechanisms
MECHANISM_QUERIES: dict[str, dict[str, Any]] = {
    "M1_Q32_Exact_Associative_Summation": {
        "label": "Mechanism 1: Exact Associative Accumulation & Deterministic Replay (Q32 / E8M0)",
        "queries": [
            "Kulisch superaccumulator reproducible summation",
            "ExBLAS reproducible floating point summation",
            "Ozaki scheme matrix multiplication FP64 low precision",
            "bitwise deterministic LLM inference batch invariance",
            "floating point non-determinism LLM inference",
        ],
    },
    "M2_BitPlane_BFP_Progressive_Memory": {
        "label": "Mechanism 2: Columnar Bit-Planes, Block Floating Point & Reversible Progressive Precision",
        "queries": [
            "block floating point microscaling MXFP deep learning",
            "progressive bit-plane quantization neural network anytime",
            "EBCOT SPIHT embedded bit-plane progressive coding",
            "DynamicKV reversible KV cache precision allocation",
            "KV cache quantization progressive mixed precision LLM",
        ],
    },
    "M3_Single_Primitive_MultiPrecision_Hardware": {
        "label": "Mechanism 3: Single Low-Bit Primitive Synthesizing Multi-Precision (Hardware / HPC / Integer-Only)",
        "queries": [
            "Bit Fusion bit-level dynamically composable accelerator",
            "Tender bit-serial variable precision tensor accelerator",
            "FP4 INT4 microscaling quantization comparison LLM",
            "I-BERT integer-only BERT quantization",
            "emulating FP64 matrix multiplication INT8 tensor cores",
        ],
    },
    "M4_Fisher_Hessian_WaterFilling_Allocation": {
        "label": "Mechanism 4: Fisher / Hessian Curvature Water-Filling & Rate-Distortion Bit Allocation",
        "queries": [
            "HAWQ Hessian aware mixed precision quantization",
            "Fisher information mixed precision quantization LLM",
            "rate distortion bit allocation quantization neural network",
            "Hadamard rotation incoherence quantization QuIP QTIP",
            "precision scaling law low-bit language models",
        ],
    },
    "M5_Margin_Flip_Law_and_Boundary_Pruning": {
        "label": "Mechanism 5: Per-Example Decision Flips, Margin Geometry & Progressive Boundary Pruning",
        "queries": [
            "quantization prediction flips disagreement LLM",
            "decision boundary margin quantization error classification",
            "progressive quantization approximate nearest neighbor search",
            "cascade ranking two-stage retrieval coarse fine",
            "zero-float ZKML fixed-point zero-knowledge neural network",
        ],
    },
}


def _http_get(url: str, host_key: str, timeout: int = 18) -> bytes:
    """Serialized per-host rate-limited GET complying with each official API's ToU."""
    lock = _HOST_LOCKS[host_key]
    min_gap = _HOST_MIN_INTERVAL_S[host_key]
    with lock:
        wait = min_gap - (time.monotonic() - _HOST_LAST_TS[host_key])
        if wait > 0:
            time.sleep(wait)
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
        finally:
            _HOST_LAST_TS[host_key] = time.monotonic()
        return data


def query_arxiv(q: str, max_results: int = 12) -> list[dict[str, Any]]:
    terms = [t for t in re.split(r"\s+", q.strip()) if t]
    search_q = " AND ".join(f"all:{t}" for t in terms[:6])
    url = (
        "https://export.arxiv.org/api/query?search_query="
        + urllib.parse.quote(search_q)
        + f"&start=0&max_results={max_results}&sortBy=relevance&sortOrder=descending"
    )
    out = []
    try:
        raw = _http_get(url, "arxiv")
        root = ET.fromstring(raw)
        ns = {"a": "http://www.w3.org/2005/Atom"}
        for entry in root.findall("a:entry", ns):
            title = re.sub(r"\s+", " ", (entry.findtext("a:title", "", ns) or "")).strip()
            if not title:
                continue
            pub = (entry.findtext("a:published", "", ns) or "")[:4]
            year = int(pub) if pub.isdigit() else 0
            authors = [a.findtext("a:name", "", ns) for a in entry.findall("a:author", ns)][:5]
            link = entry.findtext("a:id", "", ns) or ""
            summary = re.sub(r"\s+", " ", (entry.findtext("a:summary", "", ns) or "")).strip()[:280]
            out.append({
                "source": "arXiv",
                "title": title,
                "year": year,
                "authors": authors,
                "venue": "arXiv",
                "citations": None,
                "url": link,
                "abstract_snippet": summary,
            })
    except Exception as e:
        out.append({"source": "arXiv", "error": str(e), "query": q})
    return out


def query_openalex(q: str, max_results: int = 12) -> list[dict[str, Any]]:
    url = (
        "https://api.openalex.org/works?search="
        + urllib.parse.quote(q)
        + f"&per-page={max_results}&sort=relevance_score:desc"
        + f"&mailto={urllib.parse.quote(DEFAULT_MAILTO)}"
        + "&select=id,doi,title,publication_year,cited_by_count,primary_location,authorships"
    )
    out = []
    try:
        data = json.loads(_http_get(url, "openalex").decode("utf-8"))
        for w in data.get("results", []):
            title = (w.get("title") or "").strip()
            if not title:
                continue
            loc = w.get("primary_location") or {}
            src = (loc.get("source") or {}).get("display_name") or ""
            authors = [
                (a.get("author") or {}).get("display_name", "")
                for a in (w.get("authorships") or [])[:5]
            ]
            out.append({
                "source": "OpenAlex",
                "title": title,
                "year": w.get("publication_year") or 0,
                "authors": [a for a in authors if a],
                "venue": src,
                "citations": w.get("cited_by_count") or 0,
                "url": w.get("doi") or w.get("id") or "",
                "abstract_snippet": "",
            })
    except Exception as e:
        out.append({"source": "OpenAlex", "error": str(e), "query": q})
    return out


def query_dblp(q: str, max_results: int = 10) -> list[dict[str, Any]]:
    url = (
        "https://dblp.org/search/publ/api?q="
        + urllib.parse.quote(q)
        + f"&h={max_results}&format=json"
    )
    out = []
    try:
        data = json.loads(_http_get(url, "dblp").decode("utf-8"))
        hits = ((data.get("result") or {}).get("hits") or {}).get("hit") or []
        for h in hits:
            info = h.get("info") or {}
            title = (info.get("title") or "").strip().rstrip(".")
            if not title:
                continue
            yr_str = str(info.get("year") or "")
            year = int(yr_str) if yr_str.isdigit() else 0
            raw_auth = ((info.get("authors") or {}).get("author")) or []
            if isinstance(raw_auth, dict):
                raw_auth = [raw_auth]
            authors = [
                (a.get("text") if isinstance(a, dict) else str(a))
                for a in raw_auth[:5]
            ]
            out.append({
                "source": "DBLP",
                "title": title,
                "year": year,
                "authors": authors,
                "venue": info.get("venue") or "",
                "citations": None,
                "url": info.get("ee") or info.get("url") or "",
                "abstract_snippet": "",
            })
    except Exception as e:
        out.append({"source": "DBLP", "error": str(e), "query": q})
    return out


def query_crossref(q: str, max_results: int = 8) -> list[dict[str, Any]]:
    url = (
        "https://api.crossref.org/works?query="
        + urllib.parse.quote(q)
        + f"&rows={max_results}&mailto={urllib.parse.quote(DEFAULT_MAILTO)}"
        + "&select=DOI,title,author,published,container-title,is-referenced-by-count"
    )
    out = []
    try:
        data = json.loads(_http_get(url, "crossref").decode("utf-8"))
        for item in (data.get("message") or {}).get("items") or []:
            titles = item.get("title") or []
            title = (titles[0] if titles else "").strip()
            if not title:
                continue
            parts = ((item.get("published") or {}).get("date-parts") or [[0]])[0]
            year = int(parts[0]) if parts and parts[0] else 0
            authors = [
                f"{a.get('given', '')} {a.get('family', '')}".strip()
                for a in (item.get("author") or [])[:5]
            ]
            ct = item.get("container-title") or []
            doi = item.get("DOI") or ""
            out.append({
                "source": "Crossref",
                "title": title,
                "year": year,
                "authors": [a for a in authors if a],
                "venue": ct[0] if ct else "",
                "citations": item.get("is-referenced-by-count") or 0,
                "url": f"https://doi.org/{doi}" if doi else "",
                "abstract_snippet": "",
            })
    except Exception as e:
        out.append({"source": "Crossref", "error": str(e), "query": q})
    return out


def norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", t.lower())


def run_survey(out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "databases": ["arXiv", "OpenAlex", "DBLP", "Crossref"],
        "mechanisms": {},
        "api_errors": [],
    }

    tasks = []
    for mech_id, cfg in MECHANISM_QUERIES.items():
        for q in cfg["queries"]:
            tasks.append((mech_id, q))

    def _fetch_one(mech_id: str, q: str) -> tuple[str, str, list[dict[str, Any]]]:
        items = []
        items.extend(query_arxiv(q, max_results=10))
        items.extend(query_openalex(q, max_results=10))
        items.extend(query_dblp(q, max_results=8))
        items.extend(query_crossref(q, max_results=6))
        return mech_id, q, items

    raw_by_mech: dict[str, list[dict[str, Any]]] = {k: [] for k in MECHANISM_QUERIES}
    # Run at most 4 workers (1 per API host; per-host locks strictly serialize calls to each API)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_fetch_one, m, q) for m, q in tasks]
        for fut in concurrent.futures.as_completed(futs):
            mech_id, q, items = fut.result()
            for it in items:
                if "error" in it:
                    results["api_errors"].append({"mechanism": mech_id, **it})
                else:
                    it["matched_query"] = q
                    raw_by_mech[mech_id].append(it)

    # Deduplicate per mechanism & enrich citation/source metadata
    total_unique = 0
    for mech_id, cfg in MECHANISM_QUERIES.items():
        by_key: dict[str, dict[str, Any]] = {}
        for it in raw_by_mech[mech_id]:
            k = norm_title(it["title"])
            if not k or len(k) < 8:
                continue
            if k not in by_key:
                by_key[k] = {
                    "title": it["title"],
                    "year": it["year"],
                    "authors": it["authors"],
                    "venue": it["venue"],
                    "citations": it["citations"] if it["citations"] is not None else -1,
                    "url": it["url"],
                    "sources": [it["source"]],
                    "matched_queries": [it["matched_query"]],
                }
            else:
                cur = by_key[k]
                if it["source"] not in cur["sources"]:
                    cur["sources"].append(it["source"])
                if it["matched_query"] not in cur["matched_queries"]:
                    cur["matched_queries"].append(it["matched_query"])
                if (it["citations"] or -1) > cur["citations"]:
                    cur["citations"] = it["citations"]
                if not cur["venue"] and it["venue"]:
                    cur["venue"] = it["venue"]
                if not cur["year"] and it["year"]:
                    cur["year"] = it["year"]
                if not cur["url"] and it["url"]:
                    cur["url"] = it["url"]

        papers = list(by_key.values())
        total_unique += len(papers)
        top_cited = sorted(papers, key=lambda x: (x["citations"], x["year"]), reverse=True)[:18]
        recent_2024_2026 = sorted(
            [p for p in papers if p["year"] >= 2024],
            key=lambda x: (x["year"], x["citations"], len(x["sources"])),
            reverse=True,
        )[:18]
        results["mechanisms"][mech_id] = {
            "label": cfg["label"],
            "queries": cfg["queries"],
            "unique_papers_found": len(papers),
            "top_cited": top_cited,
            "recent_2024_2026": recent_2024_2026,
            "all_papers": papers,
        }

    results["total_unique_records_across_mechanisms"] = total_unique
    json_path = out_dir / "lit_survey_results.json"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write clean Markdown report
    md = [
        "# Automated Multi-Database Literature Survey Report",
        "",
        f"- Generated (UTC): `{results['generated_at']}`",
        f"- Databases queried: `{', '.join(results['databases'])}`",
        f"- Total deduplicated records across 5 mechanisms: **`{total_unique}`**",
        f"- API errors encountered: `{len(results['api_errors'])}`",
        "",
    ]
    for mech_id, mdata in results["mechanisms"].items():
        md.append(f"## {mdata['label']}")
        md.append(f"- Unique papers retrieved: **`{mdata['unique_papers_found']}`**")
        md.append(f"- Queries: `{' | '.join(mdata['queries'])}`")
        md.append("")
        md.append("### Top Cited Foundational / Archival Works")
        md.append("| Year | Citations | Title | Venue | Sources |")
        md.append("| ---: | ---: | :--- | :--- | :--- |")
        for p in mdata["top_cited"][:10]:
            cit = str(p["citations"]) if p["citations"] >= 0 else "-"
            t = p["title"].replace("|", "/")
            v = (p["venue"] or "-").replace("|", "/")
            link = f"[{t}]({p['url']})" if p["url"] else t
            md.append(f"| {p['year']} | {cit} | {link} | {v} | {', '.join(p['sources'])} |")
        md.append("")
        md.append("### Recent Bleeding-Edge Works (2024–2026)")
        md.append("| Year | Citations | Title | Venue | Sources |")
        md.append("| ---: | ---: | :--- | :--- | :--- |")
        for p in mdata["recent_2024_2026"][:10]:
            cit = str(p["citations"]) if p["citations"] >= 0 else "-"
            t = p["title"].replace("|", "/")
            v = (p["venue"] or "-").replace("|", "/")
            link = f"[{t}]({p['url']})" if p["url"] else t
            md.append(f"| {p['year']} | {cit} | {link} | {v} | {', '.join(p['sources'])} |")
        md.append("")

    md_path = out_dir / "LIT_SURVEY_REPORT.md"
    md_path.write_text("\n".join(md), encoding="utf-8")
    print(f"Survey complete! Total unique papers: {total_unique}, API errors: {len(results['api_errors'])}")
    print(f"JSON: {json_path}")
    print(f"Report: {md_path}")
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/Users/keyao/.gemini/antigravity/scratch/allint4-lit-survey"),
    )
    args = ap.parse_args()
    run_survey(args.out_dir)


if __name__ == "__main__":
    main()
