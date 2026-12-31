from pathlib import Path as P
import os,hashlib
J=P('../erdos170-2026-12-30-case71')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(65536),b''):h.update(b)
    return h.hexdigest()
def guard():
    s=os.statvfs('.')
    assert s.f_bavail*s.f_frsize>16510000000
guard()
assert sha(J/'PRIVATE-170-case71.zip')=='a94c4a02f8285224ae26fdd4eb526306ea8292fd0ef4824c253979d5bca73d6d'
assert sha(J/'SHA256SUMS')=='60202b9acb8ed32fdcb291955533bdf36568bd7253931508c8948560b64e7413'
pins={l[66:]:l[:64] for l in (J/'SHA256SUMS').read_text().splitlines()}
for f in ('inputs/partial71.json','inputs/guard.sh','inputs/second.json','inputs/allcoeff.json','checks/arithmetic.js','checks/projection.js','notes/SCOPE.md','notes/WEIGHTED.md','notes/ZEROS.md','notes/SIXTEEN.md','notes/EXAMPLES.md','notes/TRANSFER.md','lean/Case71.lean','logs/lean.log','inputs/COVERAGE.md'):
    guard()
    out=P('inputs')/P(f).name
    assert sha(J/f)==pins[f]
    if not out.exists():
        with out.open('xb') as z:z.write((J/f).read_bytes())
    assert sha(out)==pins[f]
    print(pins[f],f)
