"""Prepare a minimal read-only input snapshot for this private continuation."""
from pathlib import Path
import os,hashlib,sys
base=Path(__file__).resolve().parents[1]
p=base.parent/'erdos170-2026-12-30-reconciliation'
def sha(data):return hashlib.sha256(data).hexdigest()
m={f:h for h,f in (l.split('  ',1) for l in (p/'SHA256SUMS').read_text().splitlines())}
assert sha((p/'PRIVATE-170-review.zip').read_bytes())=='9030ca586446499dfe5ebca1cab1c6c818edfad562210b56dc9be47bc717520f'
def cp(old,new):
 z=(p/old).read_bytes()
 assert sha(z)==m[old]
 f=os.statvfs('.');assert f.f_bavail*f.f_frsize>16500000000
 with (base/'inputs'/new).open('xb') as o:o.write(z)
 print(sha(z),old,new)
cp('inputs/lag-witness.json','lags.json')
for name in ['partial','lower','upper','restricted']:
 cp('inputs/snapshot/joint/'+name+'/071.json',name+'71.json')
for name in ['balls','control','dual']:
 cp('inputs/snapshot/2026-12-23-erdos170-weekly-b/programs/hexmod/'+name+'.py',name+'.py')
cp('lean/Distances.lean','Distances.lean')
cp('lean/Verified.lean','Verified.lean')
cp('logs/trees.log','trees.log')
cp('checks/lean.sh','lean.sh')
cp('review/STAR.md','STAR.md');cp('review/TRIANGLES.md','TRIANGLES.md')
