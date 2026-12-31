"""Independent scalar inequalities and a cross-check of the actual window code.

Run python3 -I -B -S check_logic.py. The fresh bound uses rational arithmetic.
The compared integer enclosures are loaded only from the specified v2/hexmod files.
No solver, search cache, dynamic library or network is used.
"""
import hashlib
import json
import os
import sys
from fractions import Fraction as F
from functools import cache
from math import comb, factorial, isqrt
from pathlib import Path

if not __debug__:
    raise RuntimeError("Checks require assertions")
OUT = Path(__file__).resolve().parent
BASE = OUT.parents[1]/'erdos170-2026-12-26'
JOINT = BASE/'joint'
RUNS = Path(os.environ.get("ERDOS_RUNS", Path.home()/'Documents/ChatGPT/math breakthroughs/runs'))
V2 = RUNS/'2026-12-23-erdos170-weekly/data/hexagon-2612.03517v2'
MOD = RUNS/'2026-12-23-erdos170-weekly-b/programs/hexmod'
R = F(6091, 2500)
T = F(2239, 500)
L = F(501, 500)
K = 1 - T*T/6000000
S = 10**9
N = 10**48

def floor(x):
    return x.numerator // x.denominator

def ceil(x):
    return -floor(-x)

def root(x):
    z = isqrt(floor(x*N*N))
    assert z*z <= x*N*N < (z+1)**2
    return F(z, N), F(z+1, N)

def trig(x, p):
    """cos (p=0) or sin (p=1) via alternating upper then lower sums."""
    assert 0 <= x <= 5 and p in (0, 1)
    hi = sum((-1)**j*x**(2*j+p)/factorial(2*j+p) for j in range(41))
    return hi-x**(82+p)/factorial(82+p), hi

@cache
def exponential(x):
    """Bounds by positive terms and a geometric majorant after term 96."""
    if x < 0:
        a,b = exponential(-x)
        return 1/b,1/a
    assert x <= 10
    # Horner with exact common denominator.
    num,den=x.numerator,x.denominator
    p=q=1
    for k in range(96,0,-1):
        q=q*den*k
        p=p*num+q
    small=F(p,q)
    large=small+x**97/factorial(97)/(1-x/98)
    return F(floor(N*small),N),F(ceil(N*large),N)

def cosh_hi(x):
    return (exponential(x)[1]+exponential(-x)[1])/2

def print_bounds(name,lo,hi,digits=18):
    a=floor(lo*10**digits)
    b=ceil(hi*10**digits)
    assert a<=b
    print(name, 'in', f'[{a}, {b}] / 10^{digits}')

def check_source():
    src=V2/'anc/integer'
    for file in ('balls.py','rules.py','dual.py'):
        assert (src/file).read_bytes()==(MOD/file).read_bytes()
    assert (src/'control.py').read_bytes().replace(
        b'R=rat(1949,800)',
        b"import os\n_num,_den=map(int,os.environ.get('HEX_R','1949/800').split('/'))\nR=rat(_num,_den)"
    )==(MOD/'control.py').read_bytes()
    raw=(V2/'anc/data.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='6b306a958003e399eb33fd11f933c1a1d476145b262b5e15ff76d4dd41f87257'
    print("Source delta checked, integer modules differ only in the R selector")
    print("Local main.tex SHA-256",hashlib.sha256((V2/'main.tex').read_bytes()).hexdigest())

check_source()
os.environ['HEX_R']=str(R)
sys.path.insert(0,str(MOD))
import rules as v
c=v.c
assert c.R.e==0 and c.R.x*R.denominator==R.numerator*v.Q
slo,shi=trig(T,1)
clo,chi=trig(T,0)
dl,dh=(R-2+2*t/T for t in (slo,shi))
Dlo,Dhi=root(dl/R)[0]/K,root(dh/R)[1]/K
assert 0 < dl <= dh and 0 < Dlo <= Dhi < F(29,1000)
assert c.DELTA.x-c.DELTA.e <= v.Q*dl <= v.Q*dh <= c.DELTA.x+c.DELTA.e
assert Dhi*v.Q <= c.COST.x+c.COST.e
print_bounds('delta',dl,dh)
print_bounds('D',Dlo,Dhi)
print("Q",v.Q,"d",c.COST.x+c.COST.e)
assert 1+F(1,501) < L and 24*501**2 > 6000000
assert chi < -F('.23') and shi < -F('.972') and 2*(1-chi)>R
loss=R-2-F('1.944')/T
assert F(9,4000) < loss < F(23,10000)
# Different short-span check, direct lower bounds at 1..500 using telescoping
# and cos(x)/sin(x) >= (1 - x^2/2)/x for the positive low-frequency x.
short=[(2*(1-chi)-R,1)]
for n in range(2,501):
    x=T/(2*n)
    assert 0<x*x<2
    short.append((1-chi-shi*(1-x*x/2)/x-(R-2)*n,n))
assert min(short)[0]>0
print("Short spans, loss",loss,"least fresh slack >=",
      floor(min(short)[0]*S),"/ 1e9 at N",min(short)[1])

# Check the common Bernstein representation by expanding into monomials.
for d in (14,16):
    for k in range(d+1):
        for j in range(d+1):
            actual=sum(F(comb(i,k)*comb(d,i)*comb(d-i,j-i)*(-1)**(j-i),comb(d,k))
                       for i in range(k,j+1))
            assert actual==int(j==k)
    for mult in (0,1,2):
        power=d-mult+1
        assert power >= (d if mult<2 else 0)
for i in range(2520):
    cell,index=divmod(i,15)
    assert 2519-i==(167-cell)*15+14-index
for k in range(10):
    a,b,d=100-k*k,20*k,100+k*k
    assert a*a+b*b==d*d
assert 1-F(1,10)**2/2==F(199,200)
assert (2+F(895,1000))/3==F(193,200)
den,hm,theta=c.common()
assert len(den)==2446 and len(theta)==2520 and len(hm)==2
assert all(a.y==0 and a.x>a.e for a in den)
assert all(len(vv)==2447 and vv[-1]==0 for vv in hm)
print("Polynomial identities, endpoint reversal and denominator counts passed")
print("Smallest positive denominator lower bound, scaled by Q", min(a.x-a.e for a in den))

def upper_d(h):
    assert h>0 and 0<T*h<5
    denom=1-trig(T*h,0)[1]
    assert denom>0
    return F(ceil(dh*h*h*N/denom),N)
grid=[F(n,1000) for n in (168,350,550,750,875,1002)]
D={h:upper_d(h) for h in grid}

@cache
def scalar(row):
    assert len(row)==9 and all(type(k) is int for k in row)
    X,Y,Z,W,a,g,p,rho,r=(F(k,S) for k in row)
    assert X>0 and 0<r<Y and 0<a<rho<1 and g>0 and p>0
    w_lo,w_hi=root(X*X+Y*Y)
    b_lo=root(Z*Z+W*W)[0]
    assert b_lo>0 and w_lo>r
    P=Y+r
    lo=Y-r
    B=w_lo-r
    MB=2*exponential(-lo)[1]/B + (6+4/B)*cosh_hi(P)/B**2
    MU=D[grid[0]]*(1+w_hi+r)*cosh_hi(P*grid[0])
    for u,vv in zip(grid, grid[1:]):
        t=(1+1/u)*exponential(-lo*u)[1]
        t+=max(abs(1-1/u),abs(1-1/vv))*exponential(P*vv)[1]
        MU=max(MU, D[vv]*t/2)
    curvature=(MB+MU)/b_lo
    # Obtain the parameters actually used in constructing the mark disks.
    w,b,eta0,h,b20=v.calc(row)
    assert (w.x,w.y,b.x,b.y)==tuple(t*v.Q for t in (X,Y,Z,W))
    eta,b2=F(eta0,S),F(b20,S)
    assert (1-rho)*exponential(r)[0]>1
    J=curvature/(1-rho)
    lipschitz=g+rho*J
    assert lipschitz<1 and g*rho+J*rho**2/2<=eta and a+eta<rho
    strip=p+eta
    if 3*strip**2<rho**2:
        center=(rho**2+strip**2)/2
        R2=center+strip**2
    else:
        center,R2=0,rho**2
    assert h.e==h.y==0 and h.x==center*v.Q
    assert b2>=R2+F(193,200)*rho**3/(1-rho)
    return lipschitz,rho-a-eta,int(center>0)

def load(path):
    return json.loads(path.read_bytes())

def windows():
    count=0
    ntrees=0
    for branch in ('certificates','wide','partial','restricted'):
        for path in sorted((JOINT/branch).glob('*.json')):
            rec=load(path)
            rows=rec.get('windows')
            if branch=='restricted':
                rows=[q['p'] for q in load(JOINT/'pilot/071.json')['wins']]
            assert rec['target']==str(R)
            vals=[scalar(tuple(row)) for row in rows]
            n=len(rows)
            count+=n
            ntrees+=1
            word=rec['joint']['word']
            assert word=='1'*n and set(rec['others'])=={t['word'] for t in rec['tree']}-{word}
            pos=1<<(n-1)
            for key in sorted(list(rec['others'])+[word]):
                assert 1<=len(key)<=n and key[0]=='1' and set(key)<={'0','1'}
                dx=1<<(n-len(key))
                assert int(key,2)*dx==pos
                pos+=dx
                if key!=word:
                    pairs,tangent,adj,margin=rec['others'][key]
                    assert len(pairs)==len(key)+1 and tangent>0 and margin>0 and not adj
            assert pos==1<<n
            z=rec['joint']
            assert len(z['bins'])==10 and len(z['T'])==len(z['U'])==11
            assert len(z['c'])==n and z['z']>0 and z['margin']>0
            if branch=='wide':
                real=z['real']
                assert z['mass']==0 and len(real)==8
                for item in real:
                    w=F(item['w'])
                    assert 0<w<=300 and 1-w*w/6000000>0 and item['t']>0
                print('Wide 72 nonzero coefficients', [x['w'] for x in real if any(x['coef'])])
            print(branch,path.name,n,"windows",len(rec["tree"]),"prefixes",
                  "Lipschitz <=",ceil(max(r[0] for r in vals)*S),"/ 1e9",
                  "rho-a-eta >=",floor(min(r[1] for r in vals)*S),"/ 1e9",
                  "shifted",sum(r[2] for r in vals))
    print('Scalar checks:',count,'window uses in',ntrees,'trees and',scalar.cache_info().currsize,'distinct tuples')
    for path in sorted((BASE/'windows').glob('*.json')):
        for attempt in load(path)['attempts']:
            if attempt['parameters']:
                scalar(tuple(attempt['parameters']))
    print('Scalar checks also passed on available special final windows in 65, 145, 168')

def endpoints():
    for i in (15,70,71,74,75):
        name=f'{i:03d}.json'
        part=load(JOINT/'partial'/name)
        low=load(JOINT/'lower'/name)
        high=load(JOINT/'upper'/name)
        current=[part,low]
        if i==71:
            restricted=load(JOINT/'restricted'/name)
            assert low['sigma_floor_e9']>=59000000
            assert restricted['extract']==[59,1000]
            current.append(restricted)
        for x in current:
            j=x['joint']
            assert j['sigma_bound'] is True
            cost=ceil(F((c.COST.x+c.COST.e)*S*S*j['z'],2*v.Q))
            assert cost==x['star_charge'] and F(cost,S**3)>=Dhi*j['z']/(2*S)
            assert j['margin']*S**3//cost==x['sigma_floor_e9']
        j=high['joint']
        assert high['shift']>0 and not j.get('sigma_bound')
        assert ceil(S*(1-F(j['margin'],high['shift'])))==high['sigma_ceiling_e9']
        assert 0<current[-1]['sigma_floor_e9']<high['sigma_ceiling_e9']<S
        print('Endpoint arithmetic',i,[x['sigma_floor_e9'] for x in current],high['sigma_ceiling_e9'])

windows()
endpoints()
print('PASS scoped scalar and structural checks only. No branch or root-cap positivity replay.')
