#!/usr/bin/env python3
"""Check the released historical artifacts, not the mathematical theorem."""
from pathlib import Path
from hashlib import sha256
import json
root = Path(__file__).resolve().parent
rows = json.loads((root / 'RELEASE-MANIFEST.json').read_text())
checked = omitted = 0
for row in rows:
    path = (root / row['file']).resolve()
    if not path.is_relative_to(root): raise ValueError('invalid path')
    if row['status'] == 'omitted':
        omitted += 1
        continue
    if not path.is_file() or sha256(path.read_bytes()).hexdigest() != row['release_sha256']:
        raise SystemExit('FAIL: ' + row['file'])
    checked += 1
print(f'{checked} included file hashes verified; {omitted} omissions recorded. Integrity only.')
