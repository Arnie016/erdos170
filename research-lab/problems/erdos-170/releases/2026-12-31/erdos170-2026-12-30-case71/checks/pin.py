# Create the new folder's small, hash-checked, local evidence snapshots once.
import hashlib,os
from pathlib import Path
root=Path(__file__).resolve().parents[1]
old=root.parent/'erdos170-2026-12-30-transfer'
a=os.statvfs(root)
assert __debug__ and a.f_bavail*a.f_frsize>16505000000
pins={s[66:]:s[:64] for s in (old/'SHA256SUMS').read_text().splitlines()}
for f in ['inputs/'+x+'71.json' for x in ('partial','upper','lower','pilot','restricted')]+[
    'TWO-GAPS-ROW.json','checks/guard.sh','inputs/lean.sh','notes/TWO-GAPS.md','notes/ANNULUS.md','notes/COMB.md','notes/WINDOWS.md','inputs/MAP.md','inputs/LIMIT.md','inputs/trees71.log','logs/family.log','checks/twogaps.js','checks/homogeneous.js','checks/family.py','checks/disks.py']:
    z=(old/f).read_bytes()
    assert hashlib.sha256(z).hexdigest()==pins[f]
    out=root/'inputs'/Path(f).name
    if out.exists():assert out.read_bytes()==z
    else:
        with out.open('xb') as o:o.write(z)
    print(pins[f],f)
