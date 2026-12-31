"""Finite tests for the physical triangle obstruction. Run with -IBS."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from arith170 import *
from itertools import combinations,product
from collections import defaultdict

da=F(4,10**6)
db=F(4,10**4)
tol=F(1,10**39)
err=F(1,10**49)/da**2+F(7,10**41)/db**2
eta=F(12,10**34)
rho=F(14,10**7)
gap=F(3,1000)
cut=F(8,10**18)
low=F(198,10**5)
cap=F(1,500)
def constants():
    assert low<delta()[0]<delta()[1]<cap
    assert TH*L/2<F(9,4) and 1-F(9,4)**2/6>F(15,100)
    assert F(15,100)**2*TH**2/2>F(1,8)
    assert (TH*h)**2/2<2
    assert 2*err+tol/da<eta
    assert rho<eps/h<F(15,10**7)<gap/2
    assert rho**2*(gap-rho)**2/2>cut
    assert eta/cut==F(15,10**17)<F(4,10**16)
    assert (8*gamma)**2*F(1,10**7)/(8*cap)==F(4,10**16)
    assert tol+eta/cut<F(1,1000)
    assert (1+eps/(gap*h))**2*(1+TH*eps/db)<F(101,100)
    assert eta+eta/rho**2<(1-F(9,10)*F(101,100))*gap**2/200
    assert 16*eps+F(1,10**7)==F(26,10**8)

def check(w):
    assert 2<=len(w)<=3 and 0<sum(w.values())<=1
    S=sorted(w)
    assert min(S)>10*gamma and all(w[t]>0 for t in S)
    sep=min(b-a for a,b in combinations(S,2))
    miss=min(abs(a+b-c) for a,b,c in product(S,repeat=3))
    assert sep>20*gamma and miss>3*gamma
    beta={t:low*F(9,10)*w[t]/min(2,TH**2*(t+eps)**2/2) for t in S}
    a,b=sorted(S,key=beta.get,reverse=True)[:2]
    floor=2*beta[a]*beta[b]/(25*R)-16*eps
    assert floor>F(1,10**7) and min(w[a],w[b])>=F(1,100)
    roots=defaultdict(list)
    for t in S:
        j,u=cell(t)
        roots[j].append(u)
    assert len(roots[0])<=1 and max(map(len,roots.values()))<=2
    gaps=[]
    for j,A in roots.items():
        if len(A)==2:
            gaps.append(A[1]-A[0])
            assert j and gaps[-1]>=gap
        c=coeff((A+([F(0)] if not j else []))*2)
        assert j or c[:2]==[0,0]
        for u in A:
            assert sum(c[i]*comb(16,i)*u**i*(1-u)**(16-i) for i in range(17))==0
            if len(A)==2:
                v=A[1] if u==A[0] else A[0]
                g=coeff([v,v])
                assert sum(g[i]*comb(16,i)*u**i*(1-u)**(16-i) for i in range(17))==(u-v)**2
    return (floor,sep,miss,min(w[a],w[b]),min(gaps,default=F(1)),a,b)
if __name__=='__main__':
    assert __debug__
    constants()
    vals=array()
    print('Dbar minimum',min(vals.values()),'min outside first or at last i',min(v for (j,i),v in vals.items() if j or i==16))
    print('bound on uniform scalar pullback error',err,'distance threshold',tol,'comparison budget',eta)
    arr=list(laws())
    rows=[check(w) for w in arr]
    print('laws',len(arr),'centers',sum(map(len,arr)),'two in one cell',sum(r[4]<1 for r in rows),'touching L',sum(L in w for w in arr))
    for k,title in enumerate(['excess','spacing','additive miss','selected weight','local gap']):
        f,idx=min((v[k],j) for j,v in enumerate(rows))
        print(title,idx,f,float(f))
    print('PASS independent exact finite hypotheses, conditional on written map and physical extraction')
