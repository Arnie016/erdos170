"""Countermodels to the per-column paired-gap test, at the two stronger endpoints."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify71 import *
H=readH()
for idx,(tag,start,end,_,__,_) in zip(([143,246,291],[45,204,291]),specs[2:],strict=True):
    s=F(end,S)
    # Hold both means inside the box even under 20 scaled units of rounding.
    x=F((low[0]+21)*S,S-end);y=F((high[1]-21)*S,S-end)
    (a,b),(c,d),(e,f)=[H[k] for k in idx]
    det=(a-e)*(d-f)-(b-f)*(c-e)
    A=((x-e)*(d-f)-(y-f)*(c-e))/det
    B=((a-e)*(y-f)-(b-f)*(x-e))/det
    p=[A,B,1-A-B]
    assert min(p)>0 and sum(p)==1
    for k,ideal in enumerate([low[0]+21,high[1]-21]):
        assert (1-s)*sum(m*H[i][k] for i,m in zip(idx,p))==ideal
    doc=read(tag); joint=doc['joint']; T=joint['T']
    z=F(joint['z'],S)
    due=(F(doc['shift'],S)*(1-s) if tag=='upper' else F(doc['star_charge'],S**3)*s)-F(joint['margin'],S)
    total=F(0)
    for k,m in zip(idx,p):
        j,i=divmod(k+2,17)
        assert 0<i<16 and j>0
        g=sum(h*(j+F(i,16))>F(t) for t in joint['bins'])
        a,b=[F(v,S) for v in T[g]];c,d=[F(v,S) for v in T[-1]]
        H2=(1-s)*(a*a+b*b)+s*(c*c+d*d)
        norm2=((1-s)*a+s*c)**2+((1-s)*b+s*d)**2
        n=isqrt((s*norm2*10**44)//1)
        assert F(n,10**22)**2<=s*norm2<F(n+1,10**22)**2
        total+=m*(D*((H2/z+z*s)/2-F(n,10**22))-due)
    assert total<-F(1,10**9) if tag=='restricted' else total<-F(5,10**10)
    print(tag,end,'indices',idx,'conditional weights',*[str(x) for x in p])
    print('upper bound on averaged optimal paired slack',float(total))
print('PASS. Countermodels to the paired-label test only. No physical law asserted.')
