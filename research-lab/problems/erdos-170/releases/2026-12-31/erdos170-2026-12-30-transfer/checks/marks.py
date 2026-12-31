"""Sufficiency of three simultaneous isolated root equations over the original disks."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from disks import *
def invert(M):
    n=len(M)
    a=[list(r)+[F(int(i==j)) for j in range(n)] for i,r in enumerate(M)]
    for i,row in enumerate(a):
        assert row[i]
        row[:]=[v/row[i] for v in row]
        for j,b in enumerate(a):
            if j!=i:b[:]=[x-b[i]*y for x,y in zip(b,row,strict=True)]
    W=[row[n:] for row in a]
    assert all(sum(W[i][k]*M[k][j] for k in range(n))==int(i==j) for i in range(n) for j in range(n))
    return W
def solve(xs):
    def col(x):
        return [F(1),*ex((x*T,F(0))),*(y for z,r in orig[:3] for y in ex(scale(z,1-x)))]
    M=list(zip(*(col(x) for x in xs),strict=True))
    W=invert(M)
    rad=[F(0),F(1,10**15),F(1,10**15)]
    for z,r in orig[:3]:
        rad.extend([r/(2*(z[1]-r))+F(1,10**15)]*2)
    q=[sum(abs(c)*v for c,v in zip(row,rad,strict=True)) for row in W]
    assert sum(q)<F(1,2) and F(1,500)*F(186,1000)<F(1,50)**2
    gaps=[row[0]-(abs(row[1])+abs(row[2]))/50-err for row,err in zip(W,q,strict=True)]
    print('minimum positive weight',float(min(gaps)),'contraction cap',float(sum(q)))
    assert min(gaps)>F(2,100)
    print('PASS first three simultaneous equations for any |phi|<=.02 and all roots in first three outer disks')
if __name__=='__main__':solve([F(v,36) for v in (0,3,13,16,20,22,27,32,36)])
