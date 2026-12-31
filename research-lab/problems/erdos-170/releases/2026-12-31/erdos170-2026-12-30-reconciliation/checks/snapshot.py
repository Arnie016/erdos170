"""Build a private offline copy of the minimum replay dependencies, once per directory."""
import os,hashlib,sys,json
from pathlib import Path
if not __debug__: raise RuntimeError('Assertions required')
dst=Path(__file__).resolve().parents[1]/'inputs'/'snapshot'
runs=Path(os.environ.get('ERDOS_RUNS',Path.home()/'Documents/ChatGPT/math breakthroughs/runs'))
j=dst.parents[2]/'erdos170-2026-12-26'/'joint'
v=Path('2026-12-23-erdos170-weekly/data/hexagon-2612.03517v2/anc')
m=Path('2026-12-23-erdos170-weekly-b/programs/hexmod')
def sha(raw):return hashlib.sha256(raw).hexdigest()
assert not dst.exists()
def cp(src,rel,expected=None):
 s=os.statvfs('.')
 assert s.f_frsize*s.f_bavail>16_500_000_000
 raw=src.read_bytes()
 if expected:assert sha(raw)==expected
 dest=dst/rel
 dest.parent.mkdir(parents=True,exist_ok=True)
 with dest.open('xb') as f:f.write(raw)
 assert dest.read_bytes()==raw
 print(sha(raw),str(rel))
pin={s.split(None,1)[1].strip().removeprefix('./'):s.split()[0] for s in (j/'SHA256SUMS').read_text().splitlines()}
assert sha((j/'SHA256SUMS').read_bytes())=='57c30e8636904905af5c2c49d7cf487b3ec36b31edd74abc828bab764b3c8795'
cp(j/'SHA256SUMS','joint/SHA256SUMS')
for n in ['PROOF.md','check_joint.py','bootstrap.py','edge.py','peel.py','map/rectangles.csv']+['%s/%03d.json'%(t,i) for i in (15,70,71,74,75) for t in ('partial','lower','upper')]+['restricted/071.json','pilot/071.json']:
 cp(j/n,'joint/'+n,pin[n])
for n in (v/'data.json',v/'verify.py',m/'rules.py',m/'dual.py',m/'balls.py',m/'control.py'):
 cp(runs/n,n)
print('The joint SHA256SUMS file is the original manifest. Only the named subset belongs to the snapshot.')
