"""BoxK acceptance test against plain (unpacked) integer arithmetic, K=4, random data; plus negative controls."""
import sys,random
sys.path.insert(0,'/home/claude/w23/programs/hexmod')
from boxk import BoxK
from dual import HALF,E
rng=random.Random(20261223); n=2447; K=4
H=[[rng.randrange(0,10**9) for _ in range(n-1)]+[0] for _ in range(K)]
L=[300000000,200000000,400000000,100000000]; U=[x+20000000 for x in L]
box=BoxK(H,L,U)
assert sorted(box.order)==list(range(n)) and box.order[-1]==n-1
ok=0
for it in range(200):
    cols=[rng.randrange(-(1<<70),1<<70) for _ in range(n)]
    Y=box.vector(cols)
    x=tuple(rng.randrange(-(1<<40),1<<40) if rng.random()<0.8 else 0 for _ in range(K))
    packed=box._test(Y,Y.a+box.bias,x)
    direct=all(cols[j]+sum(xm*((L[m]-E-H[m][j]) if xm>=0 else (U[m]+E-H[m][j])) for m,xm in enumerate(x))>0 for j in range(n))
    assert packed==direct,(it,packed,direct); ok+=1
# all-positive and single-nonpositive-column controls
pos=[1]*n; assert box._test(box.vector(pos),box.vector(pos).a+box.bias,(0,)*K)
for j in (0,1,n//2,n-2,n-1):
    v=[1]*n; v[j]=0
    assert not box._test(box.vector(v),box.vector(v).a+box.bias,(0,)*K)
    v[j]=-5
    assert not box._test(box.vector(v),box.vector(v).a+box.bias,(0,)*K)
# pos() must reject a vector that is nonpositive at a column no law-correction can fix (star column: all H=0)
v=[10**12]*n; v[-1]=-(10**12)
Hs=[[0]*n for _ in range(K)]; b2=BoxK(Hs,[-1]*K,[1]*K)
assert not b2.pos(b2.vector(v))
print('PASS: 200 random packed-vs-direct comparisons (%d columns, K=%d), 11 negative controls'%(n,K))
