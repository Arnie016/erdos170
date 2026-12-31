"""Independent residual diagnostic with rational arithmetic and unreduced Taylor series.
Does not import the JS arithmetic, the interpolation certificates or the generator.
Use only on the specific rational lags and centers in this file. Error proof in EDGE.md.
"""
import math,json
from fractions import Fraction as F
from pathlib import Path
def dat(k):
    return json.loads((Path(__file__).resolve().parents[1]/"inputs"/(k+".json")).read_text())
S=10**150
u=10**50
D=10**12
T=F("4.478")
R=F("2.4364")
assert 3**180*180**761*10**55 < math.factorial(761)
assert 2*761*3**180*10**55 < S
def trig(x,y=F(0)):
    x=F(x);y=F(y)
    assert x*x+y*y<=180**2
    d=math.lcm(x.denominator,y.denominator)
    a=int(x*d);b=int(y*d)
    p,q=S,0
    sn,sq=0,0
    cn,cq=S,0
    for k in range(1,761):
        p,q=(p*a-q*b)//(d*k),(p*b+q*a)//(d*k)
        if k%2:
            sn+=p if k%4==1 else -p
            sq+=q if k%4==1 else -q
        else:
            cn+=p if k%4==0 else -p
            cq+=q if k%4==0 else -q
    return tuple(F(z,S) for z in (sn,sq,cn,cq))
delta=R-2+2*trig(T)[0]/T
assert F(".00198")<delta<F(".002")
def prep(pts):
    arr=[]
    for x,p in pts:
        t=F(x)
        d=1-trig(T*t)[2]
        assert d>F(1,10**8)
        arr.append((t,F(p)*delta/d))
    assert sum(F(p) for x,p in pts)<=1
    return arr
def nucleus(x,y):
    sr,si,*_=trig(x,y)
    r=x*x+y*y
    assert r>100
    return R-2+2*(x*sr+y*si)/r,2*(x*si-y*sr)/r
def value(z,init,law):
    r,s=init
    for t,h in law:
        a,b=trig(z[0]*t,z[1]*t)[2:]
        assert abs(a)+abs(b)<10
        r-=h*(1-a)
        s+=h*b
    return r,s
# Signed interval results for the two examples require only lower bounds.
def down_norm(x,y):
    return F(math.isqrt(int((x*x+y*y)*10**40)),10**20)
cases={
   "A_mid_atoms":([(".078",".325"),(".102",".541")],F(0)),
   "X":([(".075",".34252"),(".113",".5524799"),(".0001",".0000001")],F(4,10**12))
}
bs=dat("second")["centers12"]
cs=dat("allcoeff")
ws=dat("partial71")["windows"]
assert len(bs)==27 and len(cs)==56 and len(ws)==27
zs=[(F(a,D),F(b,D)) for a,b in bs]
starts=[]
for (x,y),w in zip(zs,ws):
    assert y>1
    assert (x-F(w[0],10**9))**2+(y-F(w[1],10**9))**2 < F(w[8],10**9)**2
    starts.append(nucleus(x,y))
for name,(pts,spread) in cases.items():
    law=prep(pts)
    residual=[]
    weights=[]
    for j,(x,y) in enumerate(zs):
        r,s=value((x,y),starts[j],law)
        err=spread+F(1,10**20)
        residual.append(max(0,down_norm(r,s)-err))
        weights.append(down_norm(F(cs[2+2*j],10**10),F(cs[3+2*j],10**10))/y)
    peak=max(residual)
    total=sum(w*v for w,v in zip(weights,residual))
    assert peak>F(".00185") and total>F(".0512")
    print(name,"j",residual.index(peak),"max_g lower",int(peak*D),"weighted lower",int(total*D),"scale 1e-12")
print("PASS both laws force both alternatives of the earlier necessary disjunction.")
