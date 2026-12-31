from pathlib import Path
import hashlib, os
p=Path('../erdos170-2026-12-30-case71')
assert hashlib.sha256((p/'SHA256SUMS').read_bytes()).hexdigest()=='60202b9acb8ed32fdcb291955533bdf36568bd7253931508c8948560b64e7413'
files={l[66:]:l[:64] for l in (p/'SHA256SUMS').read_text().splitlines()}
for name in ('inputs/lower71.json','inputs/upper71.json','inputs/restricted71.json','inputs/pilot71.json','checks/arithmetic64.js','inputs/TWO-GAPS-ROW.json','inputs/TWO-GAPS.md'):
    a=os.statvfs('.')
    assert a.f_frsize*a.f_bavail > 16510000000
    dst=Path('inputs')/Path(name).name
    dat=(p/name).read_bytes()
    sha=hashlib.sha256(dat).hexdigest()
    assert sha==files[name]
    if not dst.exists():
        with dst.open('xb') as f: f.write(dat)
    assert dat==dst.read_bytes()
    print(sha,name)
