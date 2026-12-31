"""Exact profile regularity and finite-grid price. Lag floor imported separately."""
from fractions import Fraction as F
from math import isqrt,comb
import json,hashlib
from pathlib import Path
assert __debug__
raw=(Path(__file__).resolve().parents[1]/'inputs/profile.json').read_bytes()
assert hashlib.sha256(raw).hexdigest()=='8aa13b614c8a4751dca0a2dde7ad556b09d9b9f225e824b0774ee22d7518340f'
p=json.loads(raw)
lower=F(p['T'])-F(12,10**38)
pieces=p['pieces']
assert len(pieces)==11 and F(pieces[10][0])==1<F(pieces[10][1])
m=F(1)
a=F(p['t1']);last=F(0);maxder=F(0)
assert 0<a<1
for i,(l,r,P) in enumerate(pieces[:10],1):
    assert F(l)==a<F(r)<=1
    t=F(r)-a
    c=list(map(F,P));d=len(c)-1
    assert d==(0 if i==10 else 20) and c[0]==last
    B=[sum(c[k]*t**k*comb(j,k)/comb(d,k) for k in range(j+1)) for j in range(d+1)]
    assert min(B)>=0
    der=[d*(v-u)/t for u,v in zip(B[:-1],B[1:],strict=True)]
    maxder=max([maxder,*map(abs,der)])
    assert maxder<6
    m+=sum(v*t**(j+1)/(j+1) for j,v in enumerate(c))
    last=B[-1]
    if i==9:
        eps=F(1,10**36)
        assert t>eps and der[-1]<0
        change=sum(v*(t-eps)**j for j,v in enumerate(c))-last
        assert change>0
        print('strict decrease at x =',F(r),'left step 10^-36')
        print('left derivative, h(x-step)-h(x)',float(der[-1]),float(change))
    a=F(r)
assert a==1 and lower>0
print('joins exact including first zero, max derivative hull',float(maxder))
n=10**40
a=F(1+isqrt(10**84//lower),10**42)
assert a>0 and a*a*lower>=1 and n>=2
target=F(2436776637802091835934739846898604421,10**36)
slack=target-(a*(m+F(12,n)))**2
assert slack>0
print('alpha',a,'n',n,'squared price headroom',float(slack))
print('PASS regularity, decrease, normalized price, conditional on imported floor')
