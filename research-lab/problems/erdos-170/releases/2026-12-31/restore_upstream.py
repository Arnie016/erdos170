#!/usr/bin/env python3
"""Locally restore exact public upstream dependencies supplied by the reviewer."""
import json,sys
from pathlib import Path
from hashlib import sha256
root=Path(__file__).resolve().parent
if len(sys.argv)!=2: raise SystemExit('Usage: python3 restore_upstream.py /path/to/extracted-v2-source')
source=Path(sys.argv[1]).resolve()
sha=lambda b: sha256(b).hexdigest()
plan=json.loads((root/'UPSTREAM-RESTORE.json').read_text())
prepared=[]
for row in plan:
    src=(source/row['source']).resolve();dst=(root/row['target']).resolve()
    if not src.is_relative_to(source) or not dst.is_relative_to(root):raise SystemExit('Unsafe path')
    data=src.read_bytes()
    if sha(data)!=row['source_sha256']:raise SystemExit('Upstream digest mismatch: '+row['source'])
    if row.get('edits'):
        lines=data.decode().splitlines(keepends=True)
        for e in reversed(row['edits']):lines[e['start']:e['end']]=e['replacement']
        data=''.join(lines).encode()
    if sha(data)!=row['output_sha256']:raise SystemExit('Restoration digest mismatch: '+row['target'])
    if dst.exists():
        if not dst.is_file() or sha(dst.read_bytes())!=row['output_sha256']:raise SystemExit('Would overwrite differing file: '+row['target'])
        continue
    prepared.append((dst,data))
for dst,data in prepared:
    dst.parent.mkdir(parents=True,exist_ok=True)
    with dst.open('xb') as f:f.write(data)
print(f'{len(prepared)} restored, {len(plan)-len(prepared)} already exact. No network or mathematical check.')
