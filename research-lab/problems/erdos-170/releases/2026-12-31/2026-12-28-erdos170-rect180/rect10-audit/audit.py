import sys,json,copy,hashlib
from pathlib import Path
from fractions import Fraction
import control as c, rules as r
from dual import Box
base=Path(__file__).resolve().parent
source=base.parent/'data/original-data.json'
dpath=base
raw=source.read_bytes()
print('data SHA256',hashlib.sha256(raw).hexdigest(),flush=True)
row=json.loads(raw)[10]
target,lo,hi,params,k,tree=row
d=json.loads((dpath/'recert-10-6091_2500.json').read_bytes())
lf=json.loads((dpath/('leaf10-R6091_2500-'+'1'*27+'.json')).read_bytes())
assert d['rect']==10 and d['R']=='6091/2500' and lf['word']=='1'*27
assert len(params)==len(d['rhos'])==len(d['caps'])==27
den,h,theta=c.common()
box=Box(h,lo,hi)
r.check_slope(box,k)
roots=[]
for p,cp,rr in zip(params,d['caps'],d['rhos']):
    roots.append(r.root(p[:4]+cp+rr,den,box))
print('27 roots exact PASS',flush=True)
W=dict(tree); W[lf['word']]=lf['leaf']
slacks=dict(d['slacks']); slacks[lf['word']]=lf['exact_slack']
assert set(W)==set(slacks)
# Half-open binary-prefix intervals directly check exact partition of sign words.
intervals=sorted(((int(w,2)<<(27-len(w))),((int(w,2)+1)<<(27-len(w)))) for w in W)
assert intervals[0][0]==2**26 and intervals[-1][1]==2**27
assert all(a[1]==b[0] for a,b in zip(intervals,intervals[1:]))
assert len(W)==32
print('32 intervals partition exactly',2**26,'words',flush=True)
for w,L in sorted(W.items()):
    s=slacks[w];assert isinstance(s,int) and s>0
    r.branch(w,[*L[:3],s],roots,theta,box,k)
    print('PASS',w,s,flush=True)
def reject(L,s):
    try:r.branch(lf['word'],[*L[:3],s],roots,theta,box,k)
    except ArithmeticError:return True
    return False
A=lf['leaf']; B=copy.deepcopy(A);B[0][0]=[-z for z in B[0][0]]
C=copy.deepcopy(A);C[0]=[[0,0] for _ in C[0]]
assert all([reject(A,4*slacks[lf['word']]),reject(B,1),reject(C,1),reject(tree[lf['word']],1)])
print('4 exact negative controls rejected; prefix removal gap',2**27-intervals[-2][1],flush=True)
print('full certificate PASS min slack',min(slacks.values()),flush=True)
