#!/usr/bin/env python3
"""Instant zero-amnesia lookup across all 145 deep-read papers, 27 reports, and local PDFs.

Usage:
  python3 docs/prior_art/lookup_paper.py 2502.09720            # exact arXiv ID -> full deep-read section
  python3 docs/prior_art/lookup_paper.py MFSA                  # acronym / keyword search across reports & titles
  python3 docs/prior_art/lookup_paper.py NestQuant --full      # print full matching report sections
  python3 docs/prior_art/lookup_paper.py 2608.06564 --pdf-grep "shrinkage"  # verbatim quote search inside original PDF
"""
from __future__ import annotations
import json, pathlib, re, subprocess, sys

DIR = pathlib.Path(__file__).resolve().parent
REPO = DIR.parents[1]
IDX = json.loads((DIR / 'deep_read_index.json').read_text())
PAPERS = IDX['papers']
REPS_DIR = DIR / 'deep_read_reports'


def extract_section(rep_path: pathlib.Path, target_line: int, max_lines: int = 80) -> str:
    lines = rep_path.read_text(encoding='utf-8', errors='replace').splitlines()
    # Walk upward to nearest markdown heading (## or ### or ####)
    start = target_line - 1
    while start > 0 and not lines[start].startswith('#'):
        start -= 1
    end = min(len(lines), start + max_lines)
    # Stop at next same-or-higher heading after target_line
    hdr_level = len(lines[start]) - len(lines[start].lstrip('#')) if lines[start].startswith('#') else 3
    for i in range(max(start + 1, target_line), len(lines)):
        if lines[i].startswith('#'):
            lvl = len(lines[i]) - len(lines[i].lstrip('#'))
            if lvl <= hdr_level:
                end = i
                break
    return f"=== {rep_path.name} (L{start+1}-L{end}) ===\n" + "\n".join(lines[start:end])


def grep_pdf_text(pdf_path: str, needle: str) -> str:
    p = pathlib.Path(pdf_path)
    if not p.exists():
        return f"[PDF not found on disk: {pdf_path}]"
    try:
        import pypdf
        reader = pypdf.PdfReader(str(p))
        hits = []
        for pi, page in enumerate(reader.pages, 1):
            txt = page.extract_text() or ""
            for m in re.finditer(re.escape(needle), txt, re.IGNORECASE):
                lo = max(0, m.start() - 160)
                hi = min(len(txt), m.end() + 240)
                hits.append(f"[p.{pi}] ...{txt[lo:hi].replace(chr(10), ' ')}...")
                if len(hits) >= 8:
                    return "\n".join(hits)
        return "\n".join(hits) if hits else f"[No verbatim match for '{needle}' in {p.name}]"
    except ImportError:
        # Fallback to pdftotext if available
        res = subprocess.run(["pdftotext", str(p), "-"], capture_output=True, text=True)
        if res.returncode != 0:
            return "[Install pypdf or poppler pdftotext for direct PDF verbatim grep]"
        txt = res.stdout
        hits = []
        for m in re.finditer(re.escape(needle), txt, re.IGNORECASE):
            lo, hi = max(0, m.start() - 160), min(len(txt), m.end() + 240)
            hits.append(f"...{txt[lo:hi].replace(chr(10), ' ')}...")
            if len(hits) >= 8:
                break
        return "\n".join(hits) if hits else f"[No verbatim match for '{needle}']"


def main() -> None:
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        sys.exit(0)
    full = '--full' in args
    pdf_grep = None
    if '--pdf-grep' in args:
        gi = args.index('--pdf-grep')
        pdf_grep = args[gi + 1]
        args = args[:gi] + args[gi + 2:]
    query = " ".join(a for a in args if a != '--full').strip()
    ql = query.lower()

    # 1. Exact ID match
    if query in PAPERS:
        rec = PAPERS[query]
        print(f"[{rec['id']}] ({rec['published']}) {rec['title']}")
        print(f"URL: {rec['url']} | Local PDF: {rec['pdf_local_path']}")
        for r in rec['reports']:
            rp = REPO / r['report']
            print(f"Report: {r['report']}#L{r['first_line']} ({r['mention_count']} mentions)")
            print(extract_section(rp, r['first_line'], max_lines=120 if full else 55))
        if pdf_grep:
            print("\n--- VERBATIM PDF GREP ---")
            print(grep_pdf_text(rec['pdf_local_path'], pdf_grep))
        return

    # 2. Keyword / acronym search across titles + all 27 deep-read reports
    matched_ids = []
    for k, rec in PAPERS.items():
        hay = (rec['id'] + ' ' + rec['title'] + ' ' + ' '.join(r['snippet'] for r in rec['reports'])).lower()
        if ql in hay:
            matched_ids.append(k)
    # Also scan full report text for acronyms (e.g., MFSA, HOLA, Calver, Downshift, UFP4, CertiSum)
    rep_hits = []
    for rf in sorted(REPS_DIR.glob('*.md')):
        for ln_no, line in enumerate(rf.read_text(encoding='utf-8', errors='replace').splitlines(), 1):
            if ql in line.lower():
                rep_hits.append((rf, ln_no, line.strip()[:160]))
                if len(rep_hits) >= 20:
                    break

    print(f"Query '{query}': {len(matched_ids)} paper metadata hit(s), {len(rep_hits)} report line hit(s)")
    for k in matched_ids[:10]:
        rec = PAPERS[k]
        r0 = rec['reports'][0]['report'] + f"#L{rec['reports'][0]['first_line']}" if rec['reports'] else 'none'
        print(f"  - [{k}] ({rec['published']}) {rec['title']} -> {r0}")
    if full and rep_hits:
        seen = set()
        for rf, ln_no, _ in rep_hits[:5]:
            if rf.name not in seen:
                seen.add(rf.name)
                print(extract_section(rf, ln_no, max_lines=90))
    else:
        for rf, ln_no, txt in rep_hits[:8]:
            print(f"  [{rf.name}:{ln_no}] {txt}")


if __name__ == '__main__':
    main()
