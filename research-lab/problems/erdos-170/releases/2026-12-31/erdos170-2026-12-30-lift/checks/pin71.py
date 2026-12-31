"""Pin only the receipt dependencies needed for the full case 71 replay."""
from pathlib import Path
import os,hashlib
base=Path(__file__).resolve().parents[1]
p=base.parent/'erdos170-2026-12-30-reconciliation'
def sha(d):return hashlib.sha256(d).hexdigest()
m={f:h for h,f in (l.split('  ',1) for l in (p/'SHA256SUMS').read_text().splitlines())}
assert sha((p/'PRIVATE-170-review.zip').read_bytes())=='9030ca586446499dfe5ebca1cab1c6c818edfad562210b56dc9be47bc717520f'
def cp(name):
    data=(p/name).read_bytes()
    assert sha(data)==m[name]
    dst=base/name
    z=os.statvfs(base)
    assert z.f_bavail*z.f_frsize>16500000000+len(data)
    dst.parent.mkdir(parents=True,exist_ok=True)
    with dst.open('xb') as f:f.write(data)
    print(sha(data),name)
cp('checks/replay_trees.py')
for name in ['data.json','verify.py']:
    cp('inputs/snapshot/2026-12-23-erdos170-weekly/data/hexagon-2612.03517v2/anc/'+name)
for name in ['balls','dual','control','rules']:
    cp('inputs/snapshot/2026-12-23-erdos170-weekly-b/programs/hexmod/'+name+'.py')
for name in ['partial','lower','upper','pilot','restricted']:
    cp('inputs/snapshot/joint/'+name+'/071.json')
cp('inputs/snapshot/joint/SHA256SUMS')
cp('inputs/snapshot/joint/PROOF.md')
