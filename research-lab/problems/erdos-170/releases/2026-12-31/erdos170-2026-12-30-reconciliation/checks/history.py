"""Independent hash and coverage recount of earlier public-bound logs. No positivity rerun."""
import hashlib,json,os,zipfile
from pathlib import Path
if not __debug__:raise RuntimeError('Assertions required')
base=Path(__file__).resolve().parents[1]
runs=Path(os.environ.get('ERDOS_RUNS',Path.home()/'Documents/ChatGPT/math breakthroughs/runs'))
p=runs/'2026-12-23-erdos170-weekly'
v=p/'data/hexagon-2612.03517v2/anc'
digest=lambda b:hashlib.sha256(b).hexdigest()
blob=(v/'data.json').read_bytes()
src=json.loads(blob);assert len(src)==182 and digest(blob)=='6b306a958003e399eb33fd11f933c1a1d476145b262b5e15ff76d4dd41f87257'
seen=set();nwin=nleaf=nwords=affine=0
for k in (0,1):
 data=(p/'logs'/('replay-part%d-of-2.log'%k)).read_text().splitlines()
 assert data[-1]=='PASS shard integer %d 2 182'%k and digest(blob) in data[0]
 for s in data:
  v0=s.split()
  if not v0 or v0[0]!='CASE':continue
  i=int(v0[1]);assert i not in seen and i%2==k;seen.add(i)
  row=src[i]
  assert v0[2]==digest((json.dumps(row,separators=(',',':'),ensure_ascii=True)+'\n').encode('ascii'))
  n,k0=int(v0[3]),int(v0[4])
  assert len(row[3])==n and len(row[5])==k0
  at=1<<(n-1)
  for word in sorted(row[5]):
   s0=1<<(n-len(word));assert word.startswith('1') and int(word,2)*s0==at
   at+=s0
  assert at==1<<n
  nwin+=n;nleaf+=k0;nwords+=at//2;affine+=int(v0[5])
assert seen==set(range(182)) and (nwin,nleaf,nwords,affine)==(3737,4684,3285660672,1755389)
print('historical CASE lines matched v2',len(seen),nwin,nleaf,nwords,affine)
dst=base/'inputs/snapshot/2026-12-23-erdos170-weekly-b/programs/hexmod'
for name in ['balls.py','control.py','dual.py','rules.py']:
 b=(v/'integer'/name).read_bytes()
 if name=='control.py': b=b.replace(b'R=rat(1949,800)',b"import os\n_num,_den=map(int,os.environ.get('HEX_R','1949/800').split('/'))\nR=rat(_num,_den)")
 assert b==(dst/name).read_bytes(),name
print('verified shared modules against v2 with only trial substitution')
if (base/'.work/hex-zip').is_file():
 z=base/'.work/hex-zip'
 print('public ZIP',digest(z.read_bytes()))
 with zipfile.ZipFile(z) as f:
  for item in ('data.json','verify.py','integer/balls.py','integer/control.py','integer/dual.py','integer/rules.py'):
   one,=[p for p in f.namelist() if p.endswith('anc/'+item)]
   assert (v/item).read_bytes()==f.read(one)
 print('v2 live source bytes matched')
