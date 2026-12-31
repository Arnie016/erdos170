"""Standalone rational enclosures. Uses no archived arithmetic or control routines."""
from math import comb,factorial
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parents[1]
I=ROOT/'inputs'
TH=F(2239,500)
R=F(6091,2500)
L=F(501,500)
h=L/144
eps=F(1,10**8)
gamma=100*eps
scl=10**60
def trunc(x,scale):
    return F((x*scale)//1,scale)
@lru_cache(None)
def cs(x):
    # Both Taylor polynomials through degree 94. Each result within 2e-60.
    assert 0<=x<=6 and 6**95*10**60<factorial(95)
    c,s=F(0),F(0)
    v=F(1)
    for k in range(95):
        if k%2:s+=v
        else:c+=v
        v*=(-x if k%2 else x)/(k+1)
    return trunc(c,scl),trunc(s,scl)
def den(w,t):
    a=1-cs(w*t)[0]
    return a-F(2,scl),a+F(2,scl)
def delta():
    v=R-2+2*cs(TH)[1]/TH
    return v-F(2,scl),v+F(2,scl)
def cell(t):
    assert 0<t<=L
    j=min(143,t//h)
    return j,t/h-j
def array():
    # Dbar rounded down at scale 10^50. Check termwise radii including the tail.
    du=TH*h
    tail=du**17/factorial(17)
    assert tail+F(1,10**49)<F(7,10**41)
    b=[[du**k*comb(i,k)/(factorial(k)*comb(16,k)) for k in range(i+1)] for i in range(17)]
    assert all(2*sum(a)/scl+F(1,10**50)<F(1,10**49) for a in b)
    out={}
    for j in range(144):
        c,s=cs(j*du)
        z=(c,-s,-c,s)
        for i in range(17):
            v=trunc(1-sum(z[k%4]*a for k,a in enumerate(b[i])),10**50)
            if j==0 and i<2:
                assert not v
                continue
            radius=F(1,10**49) if i<16 else F(7,10**41)
            assert v-radius>=(F(4,10**6) if j==0 and i<16 else F(4,10**4))
            out[j,i]=v
    assert len(out)==2446
    return out
def coeff(roots):
    # direct endpoint-product recurrence in the Bernstein basis, elevated to 16
    a=[F(1)]
    for x in roots:
        n=len(a)
        a=[((n-k)*(-x)*(a[k] if k<n else 0)+k*(1-x)*(a[k-1] if k else 0))/n for k in range(n+1)]
    assert len(a)<=17
    while len(a)<17:
        n=len(a)
        a=[((n-k)*(a[k] if k<n else 0)+k*(a[k-1] if k else 0))/n for k in range(n+1)]
    assert all(isinstance(x,F) and abs(x)<=1 for x in a)
    return a
def laws():
    raw=(I/'lags.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='00dbd737bd8436c4fe8aaf6b86bfae5c8732f2b249db4655b8eecdf1bbd27d7a'
    z=json.loads(raw,parse_float=F)
    assert z['R']=='6091/2500' and z['n']==20 and len(z['pairs'])==97
    distinct=list(dict.fromkeys(tuple(map(tuple,a['law'])) for a in z['pairs']))
    assert len(distinct)==66
    for row in distinct:
        total=sum(w for _,w in row)
        assert total!=1 and all(w>0 for _,w in row) and len(dict(row))==len(row)
        yield {t:F(w,total) for t,w in row if t!='*'}
