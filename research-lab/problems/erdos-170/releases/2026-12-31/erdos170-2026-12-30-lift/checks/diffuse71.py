"""Countermodel for the three averaged receipt inequalities with a synchronized Fourier mean."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify71 import *
assert __debug__
# Support of the diffuse law is strictly inside cells 11 and 14.
for j,t in [(11,F(78,1000)),(14,F(102,1000))]:
    assert j*h<t-F(5,10**6)<t+F(5,10**6)<(j+1)*h
    assert den(TH,t)[0]-TH*F(5,10**6)>F(1,20)
assert delta()[1]*20<R-2 and 0<delta()[0]<delta()[1]<R
for left,right,m,n,k in [(82720000,180000000,82502511,83660000,117497489),(100000000,185808000,190951,243000,309049)]:
    assert m*m+n*n==k*k
    assert 82000000<=left<right<=186000000
    for tag in ('lower','restricted','upper'):
        d=read(tag);p=d['joint'];z=F(p['z'],S)
        bins=list(map(F,p['bins']))
        groups={sum(h*(j+F(i,16))>cut for cut in bins) for j in (11,14) for i in range(17)}
        assert groups=={3,4,5} and len(p['T'])==11
        def stats(g):
            a,b=[F(v,S) for v in p['T'][g]]
            return (m*a-n*b)/k,a*a+b*b
        c,H=stats(10)
        tests=[]
        for g in groups:
            A,G=stats(g)
            assert min(A,c)>0
            for t in [left,right]:
                s=F(t,S)
                # The second derivative of the sole nonlinear term has this sign.
                assert 3*(c-A)*s-A<0
                r=F(isqrt(delta()[0]*s*10**44//R),10**22)
                assert r*r*R<=delta()[0]*s
                due=(F(d['shift'],S)*(1-s) if tag=='upper' else F(d['star_charge'],S**3)*s)-F(p['margin'],S)
                score=r*((1-s)*A+s*c)-D/2*(((1-s)*G+s*H)/z+z*s)+due
                tests.append((score,g,t))
        slack,g,t=min(tests)
        print(left,right,tag,'least lower bound',float(slack),'group',g,'at',t)
        assert slack>F(1,10**10)
print('PASS joint residual countermodel for the union, conditional on the written interpolation')
