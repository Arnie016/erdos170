"""Bounded three-spread example for the averaged tests after imposing short mass."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from disks import *
assert __debug__
p0=F(1,10**7)
h=F(501,500*144)
a,b,f=F(78,1000),F(102,1000),F(6,1000)
eps=F(1,10**5)
tiny=F(1,10**15)
for x,j in [(a,11),(b,14),(f,0)]:
    assert j*h<x-eps<x+eps<(j+1)*h
    if j:assert 1-sc((T*x,F(0)))[1][0]-tiny-T*eps>F(1,20)
assert 9*(f-eps)**2>F(3,10000)
assert F(1,500)*(20+p0/F(3,10000))<R-2
assert 0<F(1,10**14)<p0 and T*T/18<2
D=F(2853950952968340477122819290111903193,10**38)
box=read('partial')['box']
assert box==[[531375000,29375000],[562750000,60750000]]
for i,w in enumerate([25,57]):
    d0=F(1,20)
    assert (T/w)**2*(w/d0+2*T/d0**2)<140
    assert (T/w)**2*2/d0<2
    assert (T/w)**2*(tiny/d0+2*tiny/d0**2)<F(1,10**11)
    def coord(t):
        return (T/w)**2*(1-sc((w*t,F(0)))[1][0])/(1-sc((T*t,F(0)))[1][0])
    # All three bands have 0<=h_w<=2. Thus the move costs <=2p0.
    rad=F(1,10**11)+140*eps+2*p0
    values=[]
    for s,x,y in [(82,220,698),(186,430,384)]:
        assert s+x+y==1000 and y>0
        values.append((x*coord(a)+y*coord(b))/1000)
    L,U=min(values)-rad,max(values)+rad
    assert F(box[0][i],S)<L<U<F(box[1][i],S)
    print('moment',w,'inside',float(L),float(U))
assert (delta+tiny)*F(186,1000)/R<F(1,50)**2
assert p0/(1-F(186,1000))<F(1,8000000)
rows=[(82720000,180000000,82502511,83660000,117497489),(100000000,185808000,190951,243000,309049)]
assert rows[1][0]<rows[0][1]
alltests=[]
for left,right,m,n,k in rows:
    assert m*m+n*n==k*k and 82000000<=left<right<=186000000
    for tag in ('lower','restricted','upper'):
        d=read(tag)
        assert d['rect']==71 and d['target']=='6091/2500'
        P=d['joint']; z=F(P['z'],S);assert z>0
        edges=list(map(F,P['bins']))
        def groups(j):return {sum(h*(j+F(i,16))>t for t in edges) for i in range(17)}
        assert groups(0)=={0} and groups(11)|groups(14)=={3,4,5} and len(P['T'])==11
        def stats(g):
            x,y=[F(t,S) for t in P['T'][g]]
            return (m*x-n*y)/k,x*x+y*y
        c,J=stats(10)
        def allowance(s):
            gain=F(d['shift'],S)*(1-s) if tag=='upper' else F(d['star_charge'],S**3)*s
            return gain-F(P['margin'],S)
        bounds={}
        for g in [0,3,4,5]:
            A,G=stats(g)
            test=[]
            for t in [left,right]:
                s=F(t,S)
                assert min(c,A)>0 and 3*s*(c-A)-A<0,(tag,g,float(A),float(c))
                r=lo((delta-tiny)*s/R)
                val=r*((1-s)*A+s*c)-D*(((1-s)*G+s*J)/z+z*s)/2+allowance(s)
                test.append(val)
            bounds[g]=min(test)
        before=min(bounds[g] for g in [3,4,5])
        after=before+min(0,bounds[0]-before)*F(1,8000000)
        print(left,tag,'bulk',float(before),'short',float(bounds[0]),'combined',float(after))
        alltests.append(after)
assert min(alltests)>0
print('PASS lower bounds through the two overlapping phase intervals')
