import json,hashlib
from pathlib import Path
from fractions import Fraction as F
import control as c, rules as r
from dual import Box
D=Path(__file__).resolve().parent.parent/'data'
def read(f):return json.loads((D/f).read_bytes())
raw=(D/'original-data.json').read_bytes()
assert hashlib.sha256(raw).hexdigest()=='6b306a958003e399eb33fd11f933c1a1d476145b262b5e15ff76d4dd41f87257'
_,lo,hi,params,k,tree=json.loads(raw)[180]
p=read('recert-180-6091_2500.json'); assert p['R']=='6091/2500' and p['rect']==180
P=[a[:4]+b+z for a,b,z in zip(params,p['caps'],p['rhos'])]
assert len(params)==len(p['caps'])==len(p['rhos'])==len(P)==9
den,h,theta=c.common()
parent=Box(h,lo,hi);r.check_slope(parent,k)
roots=[r.root(a,den,parent) for a in P];print('parent roots 9 PASS',flush=True)
words=['1'+format(j,'08b') for j in range(256)]
assert len(tree)==14 and all(sum(w.startswith(prefix) for prefix in tree)==1 for w in words)
print('all 256 words covered exactly once',flush=True)
all1='1'*9
patch=read('leaf180-111111110.json')
for w,L in sorted(tree.items()):
    if w==all1:continue
    slack=dict(p['slacks'])[w]
    if w==patch['word']:L=patch['leaf'];slack=patch['exact_slack']
    assert type(slack)==int and slack>0
    r.branch(w,[*L[:3],slack],roots,theta,parent,k)
    print('parent leaf',w,slack,'PASS',flush=True)
cells=[read(n+'.json') for n in ('recap-0-0','recap-0-1','split-1-0','split-1-1')]
# Sweep every elementary grid cell to check cover independently, including all closed edges.
assert all(all(l<=a<b<=u for l,a,b,u in zip(lo,x['lo'],x['hi'],hi)) for x in cells)
xs=sorted(set([lo[0],hi[0]]+[x[u][0] for x in cells for u in ('lo','hi')]))
ys=sorted(set([lo[1],hi[1]]+[x[u][1] for x in cells for u in ('lo','hi')]))
samples=lambda edges:sorted(set(edges+[F(a+b,2) for a,b in zip(edges,edges[1:])]))
assert all(any(q['lo'][0]<=x<=q['hi'][0] and q['lo'][1]<=y<=q['hi'][1] for q in cells) for x in samples(xs) for y in samples(ys))
assert all(sum(q['lo'][0]<F(a+b,2)<q['hi'][0] and q['lo'][1]<F(d+e,2)<q['hi'][1] for q in cells)==1 for a,b in zip(xs,xs[1:]) for d,e in zip(ys,ys[1:]))
print('exact closed cell geometry PASS',xs,ys,flush=True)
for cell in cells:
    assert cell['word']==all1
    box=Box(h,cell['lo'],cell['hi']);r.check_slope(box,k)
    rr=roots
    if 'params' in cell:
        pp=cell['params']
        assert len(pp)==len(P) and all(a[:4]==b[:4] and 0<a[7]<=b[7] for a,b in zip(pp,P))
        assert pp==[a[:4]+b+z for a,b,z in zip(params,cell['caps'],cell['rhos'])]
        rr=[r.root(a,den,box) for a in pp]
        print('nested rho roots 9 PASS',cell['i'],cell['j'],flush=True)
    s=cell['exact_slack'];assert type(s)==int and s>0
    r.branch(all1,[*cell['leaf'][:3],s],rr,theta,box,k)
    print('child leaf',cell['i'],cell['j'],s,'PASS',flush=True)
print('RECT180 17 leaves PASS; all roots and nested rho verified',flush=True)
