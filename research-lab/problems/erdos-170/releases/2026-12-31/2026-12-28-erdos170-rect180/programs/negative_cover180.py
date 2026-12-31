import json,copy,os,sys
from pathlib import Path
from fractions import Fraction as F
sys.path.insert(0,str(Path(__file__).parent/'hexmod'))
import control as c, rules as m
from dual import Box
assert os.environ.get('HEX_R')=='6091/2500'
D=Path(__file__).resolve().parent.parent/'data'
read=lambda f: json.loads((D/f).read_text())
_,lo,hi,params,k,tree=read('original-data.json')[180]
p=read('recert-180-6091_2500.json')
P=[a[:4]+b+r for a,b,r in zip(params,p['caps'],p['rhos'])]
C=[read(n+'.json') for n in ('recap-0-0','recap-0-1','split-1-0','split-1-1')]
def covers(cs):
    if not all(all(l<=a<b<=u for l,a,b,u in zip(lo,x['lo'],x['hi'],hi)) for x in cs):return False
    xs=sorted(set([lo[0],hi[0]]+[x[u][0] for x in cs for u in ('lo','hi')]))
    ys=sorted(set([lo[1],hi[1]]+[x[u][1] for x in cs for u in ('lo','hi')]))
    sample=lambda e: e+[F(a+b,2) for a,b in zip(e,e[1:])]
    return all(any(q['lo'][0]<=x<=q['hi'][0] and q['lo'][1]<=y<=q['hi'][1] for q in cs) for x in sample(xs) for y in sample(ys))
assert covers(C) and not covers(C[1:])
B=copy.deepcopy(C); B[0]['hi'][0]-=1; assert not covers(B)
print('missing cell and 1-unit gap rejected',flush=True)
W=['1'+format(j,'08b') for j in range(256)]
assert all(sum(w.startswith(s) for s in tree)==1 for w in W)
assert not all(sum(w.startswith(s) for s in tree if s!='1'*9)==1 for w in W)
print('missing all-ones prefix rejected',flush=True)
Q=copy.deepcopy(C[0]['params']);Q[-1][7]=P[-1][7]+1
assert not all(q[:4]==p[:4] and q[7]<=p[7] and q[8]<=p[8] for p,q in zip(P,Q))
print('nonnested child radius rejected',flush=True)
den,h,theta=c.common()
cell=C[1]; box=Box(h,cell['lo'],cell['hi']);m.check_slope(box,k)
roots=[m.root(q,den,box) for q in cell['params']]
A=cell['leaf'];s=cell['exact_slack'];m.branch('1'*9,[*A[:3],s],roots,theta,box,k)
def rejects(L,mu):
    try: m.branch('1'*9,[*L[:3],mu],roots,theta,box,k);return False
    except ArithmeticError:return True
assert rejects(A,4*s)
B=copy.deepcopy(A);B[0]=[[0,0]]*len(B[0]);B[2]=[]
assert rejects(B,1)
print('4x margin and zero coefficients rejected',flush=True)
print('6/6 negative controls PASS',flush=True)
