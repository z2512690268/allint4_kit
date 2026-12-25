#!/usr/bin/env python3
"""Offline keyword search over docs/prior_art/arxiv_ledger.json (title + abstract + notes).

Usage:
  python3 docs/prior_art/query_ledger.py bit-plane progressive     # all keywords must match
  python3 docs/prior_art/query_ledger.py --section A-net           # list one README section
"""
import json, pathlib, sys
led = json.loads((pathlib.Path(__file__).parent / 'arxiv_ledger.json').read_text())
args = sys.argv[1:]
if not args:
    print(__doc__); print('sections:', ', '.join(s['key'] for s in led['readme_sections'])); sys.exit(0)
if args[0] == '--section':
    sel = [p for p in led['papers'] if args[1] in p['readme_sections']]
else:
    kws = [k.lower() for k in args]
    sel = [p for p in led['papers'] if all(k in (p['title'] + ' ' + p['abstract'] + ' ' + p['relevance_note']).lower() for k in kws)]
for p in sel:
    note = f"  -> {p['relevance_note']}" if p['relevance_note'] else ''
    print(f"[{p['id']}] ({p['published']}) {p['title']}{note}")
print(f"-- {len(sel)} hit(s) in {led['n_papers']} archived papers")
