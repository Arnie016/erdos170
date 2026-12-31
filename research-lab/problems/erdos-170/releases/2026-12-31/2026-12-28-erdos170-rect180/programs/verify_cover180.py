"""Check the full rectangle 180 cover at R=6091/2500.
Keep parent caps for 13 non-all-ones leaves; each of four closed moment cells
has either an exact emptiness proof or a positive all-ones separator.
Changing caps in a child is used only for that child's all-ones branch.
Original integer modules; no float search in this wrapper."""
import os,json,sys,hashlib
from pathlib import Path
from fractions import Fraction
sys.path.insert(0,str(Path(__file__).parent/'hexmod'))
import control as c, rules as m
from dual import Box,S
D=Path(__file__).resolve().parent.parent
source=D/'data'/'original-data.json'
assert hashlib.sha256(source.read_bytes()).hexdigest()=='6b306a958003e399eb33fd11f933c1a1d476145b262b5e15ff76d4dd41f87257'
assert os.environ.get('HEX_R')=='6091/2500'
row=json.loads(source.read_bytes())[180]
target,lo,hi,params,k,tree=row
d=json.loads((D/'data/recert-180-6091_2500.json').read_text())
assert d['rect']==180 and d['R']=='6091/2500'
assert len(params)==len(d['caps'])==len(d['rhos'])==9
den,h,theta=c.common()
parent=Box(h,lo,hi);m.check_slope(parent,k)
roots=[m.root(p[:4]+cp+rr,den,parent) for p,cp,rr in zip(params,d['caps'],d['rhos'])]
print('9 parent roots PASS',flush=True)
W=list(tree); ALL='1'*9
assert len(W)==14 and all(w.startswith('1') for w in W)
intervals=sorted((int(w,2)*2**(9-len(w)),(int(w,2)+1)*2**(9-len(w))) for w in W)
assert intervals[0][0]==256 and intervals[-1][1]==512 and all(a[1]==b[0] for a,b in zip(intervals,intervals[1:]))
assert ALL in tree
patch=json.loads((D/'data/leaf180-111111110.json').read_text())
assert patch['word']=='111111110'
for w in W:
    if w==ALL:continue
    L=patch['leaf'] if w==patch['word'] else tree[w]
    margin=patch['exact_slack'] if w==patch['word'] else dict(d['slacks'])[w]
    m.branch(w,[*L[:3],margin],roots,theta,parent,k)
print('13 non-all-ones leaves PASS; prefix partition complete',flush=True)
edges=[[a,(a+b)//2,b] for a,b in zip(lo,hi)]
passing=0
for i,j in [(0,0),(0,1),(1,0),(1,1)]:
    l=[edges[0][i],edges[1][j]];u=[edges[0][i+1],edges[1][j+1]]
    chosen=None
    for stem in ('split','recap'):
        f=D/'data'/f'{stem}-{i}-{j}.json'
        if not f.exists():continue
        r=json.loads(f.read_text())
        assert [r['i'],r['j']]==[i,j] and r['lo']==l and r['hi']==u
        if r.get('exact_empty') or r.get('exact_slack',0): chosen=r;break
    if chosen is None:
        print('cell',i,j,'NOT CERTIFIED',flush=True);continue
    box=Box(h,l,u)
    if chosen.get('exact_empty'):
        assert box.pos(box.one.times(-S*S))
        print('cell',i,j,'EXACT EMPTY',flush=True)
    else:
        assert chosen['word']==ALL
        m.check_slope(box,k)
        rr=roots
        if 'params' in chosen:
            pp=chosen['params']
            assert len(pp)==9 and all(p[:4]==q[:4] for p,q in zip(pp,params))
            assert all(p[7]<=q[7] and p[8]<=q[8] for p,q in zip(pp,[x[:4]+cp+rr for x,cp,rr in zip(params,d['caps'],d['rhos'])]))
            rr=[m.root(p,den,box) for p in pp]
        margin=chosen['exact_slack']
        m.branch(ALL,[*chosen['leaf'][:3],margin],rr,theta,box,k)
        print('cell',i,j,'PASS',margin,'child caps' if 'params' in chosen else 'parent caps',flush=True)
    passing+=1
print('all-ones cells',passing,'/4 PASS',flush=True)
sys.exit(passing!=4)
