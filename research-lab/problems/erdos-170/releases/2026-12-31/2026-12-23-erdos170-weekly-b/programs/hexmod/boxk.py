"""K-moment generalisation of the authors' Box (dual.py), written for the 23 Dec 2026 run.

Acceptance is the SAME exact packed-digit sign test as dual.Box.pos: a vector Y is accepted only if, for the
proposed integer slopes x_m, every column of   Y + sum_m x_m * D_m[x_m<0]   is strictly positive, where
D_m[0] = L_m - E - H_m (used for x_m >= 0) and D_m[1] = U_m + E - H_m (used for x_m < 0).  Each correction has a
nonpositive mean for every law whose rounded means lie in the enlarged cell, so positivity of all columns proves a
positive expectation.  The slopes are only *proposed* by a float LP (scipy/HiGHS); nothing about the LP is trusted.
"""
import numpy as np
from scipy.optimize import linprog
from balls import check
from dual import Col, pack, Box, S, E, BITS, BASE, HALF

class BoxK:
    def __init__(s,h,l,u):
        s.K=len(h); s.n=len(h[0])
        s.order=sorted(range(s.n-1),key=lambda j:(j*1597)%8192)+[s.n-1]
        s.one=Col(((1<<(s.n*BITS))-1)//(BASE-1),1)
        s.star=Col(1<<((s.n-1)*BITS),1)
        s.bias=s.one.a*(HALF-1)
        s.mask=s.one.a*HALF
        s.D=[];s.P=[]
        check(len(h)==len(l)==len(u) and s.K>=1)
        for H,L,U in zip(h,l,u,strict=True):
            check(len(H)==s.n and L<U and type(L)==int and type(U)==int and all(type(z)==int for z in H))
            d=[[L-E-H[i] for i in s.order],[U+E-H[i] for i in s.order]]
            s.D.append(d)
            s.P.append([pack(v) for v in d])
            check(max(abs(z) for v in d for z in v)<10**10)
        # float copy for the untrusted proposer:  rows  -sum lam+ D0 + sum lam- D1 + t <= v
        D0=np.array([d[0] for d in s.D],dtype=float).T/1e9; D1=np.array([d[1] for d in s.D],dtype=float).T/1e9
        s.Alp=np.hstack([-D0,D1,np.ones((s.n,1))])
        s.guess=(0,)*s.K
        s.queries=0; s.steps=0; s.lps=0
        s.nb=BITS//8
    def vector(s,j):
        check(len(j)==s.n)
        return pack([j[i] for i in s.order])
    def _test(s,Y,p,x):
        tot=Y.b; t=p
        for m,xm in enumerate(x):
            if xm:
                P=s.P[m][xm<0]
                tot+=abs(xm)*P.b; t+=xm*P.a
        if tot>=HALF: return False
        return not (s.mask^(s.mask&t))
    def pos(s,Y):
        check(Y.b<HALF,'majorant')
        p=Y.a+s.bias
        s.queries+=1; s.steps+=1
        if s._test(Y,p,s.guess): return True
        blob=p.to_bytes(s.n*s.nb,'little')
        v=np.array([float(int.from_bytes(blob[s.nb*k:s.nb*(k+1)],'little')-(HALF-1)) for k in range(s.n)])
        sv=float(np.abs(v).max()) or 1.0
        s.lps+=1
        c=np.zeros(2*s.K+1); c[-1]=-1
        res=linprog(c,A_ub=s.Alp,b_ub=v/sv,bounds=[(0,None)]*(2*s.K)+[(None,1.0)],method='highs')
        if res.status!=0 or res.x[-1]<=0: return False
        lam=res.x[:s.K]-res.x[s.K:2*s.K]
        for shrink in (1.0,0.999999,1.000001):
            x=tuple(int(round(float(l_)*shrink*sv/1e9)) for l_ in lam)
            s.steps+=1
            if s._test(Y,p,x):
                s.guess=x
                return True
        return False
    disk=Box.disk
