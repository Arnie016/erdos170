"""Check the structure and file dependencies of the earlier #53 result only."""
from direct import SRC,R
from pathlib import Path
from collections import defaultdict
import json,os,hashlib
BASE=Path(os.environ.get('ERDOS_RUNS',str(Path.home()/'Documents/ChatGPT/math breakthroughs/runs')))
OLD=BASE/'2026-12-23-erdos170-allones-cells'
cover=BASE/'2026-12-23-erdos170-exact-cover/tailored.json'
dig=hashlib.sha256()
def read(f):
    data=f.read_bytes()
    dig.update(hashlib.sha256(data).digest())
    return json.loads(data)
a=read(cover)
assert a['source_sha256']==SRC and a['rectangle']==53
cases={(z['i'],z['j']):z for z in a['cells']}
assert len(cases)==100
gx,gy=a['edges']
covered=defaultdict(list)
pieces=0;other=0
for f in sorted((OLD/'trees').glob('tree-*.json')):
    t=read(f)
    b=read(OLD/'cells'/t['piece'])
    assert b['rect']==53 and b['R']==str(R) and t['status']=='WHOLE_TREE' and b['status']=='PASS'
    i,j=b['cell']
    assert b['cell_lo'][:4]==a['lo']+[gx[i],gy[j]] and b['cell_hi'][:4]==a['hi']+[gx[i+1],gy[j+1]]
    z=cases[i,j];assert z['m']<=0
    q=z['range137']
    covered[i,j].append((b['cell_lo'][4],b['cell_hi'][4]) if len(b['cell_lo'])==5 else (q['lo'],q['hi']))
    n=b['windows']
    assert t['windows']==n==len(b['params']) and b['word']=='1'*n and b['word'] not in t['leaves']
    assert all(v[-1]>0 for v in [b['leaf'],*t['leaves'].values()])
    at=1<<(n-1)
    for w in sorted([*t['leaves'],b['word']]):
        assert w[0]=='1' and 1<=len(w)<=n and int(w,2)<<(n-len(w))==at
        at+=1<<(n-len(w))
    assert at==1<<n
    pieces+=1;other+=len(t['leaves'])
assert set(covered)=={ij for ij,c in cases.items() if c['m']<=0}
for ij,intervals in covered.items():
    q=cases[ij]['range137']; end=q['lo']
    for x,y in sorted(intervals): assert x==end<y;end=y
    assert end==q['hi']
assert (len(covered),pieces,other)==(75,78,1946)
print('STRUCTURE PASS 53. 25 recorded empty cells, 75 retained cells, 78 pieces, 1946 other branches.')
print('Saved inequalities were not rerun by this check. Combined input digest',dig.hexdigest())
