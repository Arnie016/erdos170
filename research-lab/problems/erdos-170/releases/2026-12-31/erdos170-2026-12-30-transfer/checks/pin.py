"""Pin the scoped pieces from the two existing private checkpoints. No mutation of sources."""
from pathlib import Path
import hashlib,os
assert __debug__
here=Path(__file__).resolve().parents[1]
def sha(x):return hashlib.sha256(x).hexdigest()
def copy(tag,zipname,checksum,files):
    p=here.parent/('erdos170-2026-12-30-'+tag)
    assert sha((p/zipname).read_bytes())==checksum
    pins={s[66:]:s[:64] for s in (p/'SHA256SUMS').read_text().splitlines()}
    for old,new in files:
        a=os.statvfs(here)
        assert a.f_bavail*a.f_frsize>16500000000
        data=(p/old).read_bytes()
        assert sha(data)==pins[old]
        with (here/'inputs'/new).open('xb') as out:out.write(data)
        print(sha(data),tag,old,new)
copy('lift','PRIVATE-170-lift.zip','e22c71908e8e2cca5057530a2ca8784f582d1b244eb79c62e412e172c61060ce',
     [('inputs/'+s,s) for s in ('partial71.json','lower71.json','upper71.json','restricted71.json','lean.sh')]+
     [('inputs/snapshot/joint/pilot/071.json','pilot71.json'),('inputs/snapshot/2026-12-23-erdos170-weekly/data/hexagon-2612.03517v2/anc/data.json','data.json'),
     ('logs/trees71.log','trees71.log'),('notes/LIMIT.md','LIMIT.md'),('notes/MAP.md','MAP.md'),('lean/Diffuse.lean','Diffuse.lean')])
copy('reconciliation','PRIVATE-170-review.zip','9030ca586446499dfe5ebca1cab1c6c818edfad562210b56dc9be47bc717520f',
     [('inputs/snapshot/joint/map/rectangles.csv','rectangles.csv'),('inputs/profile.json','profile.json'),('review/PROFILE.md','PROFILE.md')])
