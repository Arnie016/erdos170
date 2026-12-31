"""Direct rational disks and mark systems. Independent of archived Bernstein/window routines."""
from pathlib import Path
from fractions import Fraction as F
from math import factorial,isqrt
from functools import lru_cache
import json,hashlib
assert __debug__
I=Path(__file__).resolve().parents[1]/'inputs'
S=10**9; H=10**36; T=F(2239,500); R=F(6091,2500)
def read(tag):return json.loads((I/(tag+'71.json')).read_text())
def add(x,y):return (x[0]+y[0],x[1]+y[1])
def mul(x,y):return (x[0]*y[0]-x[1]*y[1],x[0]*y[1]+x[1]*y[0])
def scale(x,t):return (x[0]*t,x[1]*t)
def sub(x,y):return add(x,scale(y,-1))
def sq(x):return x[0]**2+x[1]**2
def inv(x):return scale((x[0],-x[1]),F(1)/sq(x))
def lo(x):
    assert x>=0
    v=F(isqrt(x*10**40//1),10**20)
    assert v*v<=x<(v+F(1,10**20))**2
    return v
def norm(x):return lo(sq(x))+F(1,10**20)
one=(F(1),F(0))
def rd(z):return tuple(F(y*H//1,H) for y in z)
@lru_cache(None)
def ex(z):
    # exp(i z). Taylor at z/256 then eight squarings on a fixed grid.
    assert sq(z)<=256**2
    x=(-z[1]/256,z[0]/256)
    v=one
    for k in range(36,0,-1):
        v=add(one,scale(mul(x,v),F(1,k)))
    v=rd(v)
    err=F(3,factorial(37))+F(2,H)
    for i in range(8):
        assert sq(v)<10000 and err<1
        err=201*err+F(2,H)
        v=rd(mul(v,v))
    assert err<F(1,10**15)
    return v
def sc(z):
    p=ex(z);q=ex(scale(z,-1))
    return mul((F(0),F(-1,2)),sub(p,q)),scale(add(p,q),F(1,2))
delta=R-2+2*sc((T,F(0)))[0][0]/T
assert F(198,10**5)<delta-F(1,10**15)<delta+F(1,10**15)<F(1,500)
def cosh(x):
    assert 0<=x<=5
    return sum(x**(2*k)/factorial(2*k) for k in range(21))+F(3**5,factorial(42))*x**42
def row(v):return (F(v[0],S),F(v[1],S)),F(v[-1],S)
orig=[row(v) for v in read('partial')['windows']]
pilot=[row(v['p']) for v in read('pilot')['wins']]
assert len(orig)==len(pilot)==27
def test(z,r):
    Y=z[1]+r
    Z=lo(sq(z))-r
    assert 0<r<z[1] and Y<5 and Z>10 and norm(z)+r<180
    si,co=sc(z);iz=inv(z)
    B=add((R-2,F(0)),scale(mul(si,iz),2))
    der=scale(mul(sub(co,mul(si,iz)),iz),2)
    slope=lo(sq(der))-F(1,10**12)
    def U(t):
        d=1-sc((T*t,F(0)))[1][0]
        assert d>F(1,20)+F(1,10**5)*5+F(1,10**15)
        return scale(sub(one,sc(scale(z,t))[1]),delta/d)
    a,b=U(F(78,1000)),U(F(102,1000))
    residual=max(norm(sub(B,add(scale(a,F(x,1000)),scale(b,F(y,1000))))) for x,y in [(220,698),(430,384)])
    C=cosh(Y)*(1+2/Z+2/Z**2)/Z
    slack=slope*r-residual-C*r*r-F(9,1000)*r-F(1,10**5)
    assert slack>F(1,5000),(z,float(slack))
    return slack
def verify():
    assert cosh(F(55,100))<2
    assert 9*F(599,100000)**2>F(3,10000)
    tiny=F(1,10**15);U=F(1,500);d=F(1,20)
    # quotient error propagated from independent sin/cos inputs
    assert 2*tiny/10+(3*tiny/d+U*tiny/d+3*U*tiny/d**2)<F(1,10**10)
    assert 2*(tiny+tiny/10)/10<F(1,10**12)
    curve=U*(2*180**2/d+4*180*5/d**2+3*21/d**2+6*25/d**3)
    rem=curve*F(1,10**10)/2+F(1,10**7)*(20+F(12,100))+F(1,10**10)
    assert rem<F(1,10**5)
    assert U*2*F(11,100)/d+F(1,10**7)*U*2*F(7,1000)/F(3,10000)<F(9,1000)
    print('second t derivative cap',curve,'uniform error budget used',rem)
    gaps=[]
    for (z,r),(u,q) in zip(orig,pilot,strict=True):
        v=r-q-norm(sub(z,u))
        assert v>0
        gaps.append(v)
    assert all(orig[j][0][0]+orig[j][1]<orig[j+1][0][0]-orig[j+1][1] for j in range(26))
    print('27 strict inclusions, disjoint outer disks, min nesting slack',float(min(gaps)))
    for name,arr in [('original',orig),('conditioned',pilot)]:
        vals=[test(z,r) for z,r in arr]
        print(name,len(vals),'minimum boundary slack',vals.index(min(vals)),float(min(vals)),'strictly above 1/5000')
    print('PASS rational premises of the family-specific Rouche proof')
if __name__=='__main__':verify()
