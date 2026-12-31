"""Independent continuous half-plane proof via Bernstein ordinates and fixed scale powers."""
from fractions import Fraction as Q
from math import comb,factorial
from pathlib import Path
import hashlib,json
assert __debug__
I=Path(__file__).resolve().parents[1]/'inputs'
blob=(I/'envelope.json').read_bytes()
assert hashlib.sha256(blob).hexdigest()=='b2ef30a9c86ed176270da36e8d37dd0b135aabe55f1f594152a3aa916a57fb13'
raw=json.loads(blob)
assert Q(raw['target'])==Q(6091,2500)
assert hashlib.sha256((I/'data.json').read_bytes()).hexdigest()==raw['input']
cuts=[(Q(a),Q(b),Q(c),[(Q(w),Q(k)) for w,k in pairs]) for a,b,c,pairs in raw['cuts']]
L=Q(501,500);M=Q(1091,2500);T=Q(2239,500)
n=512;D=14;Z=10**23;h=L/n
def sine(x):
    return sum((-1)**j*x**(2*j+1)/factorial(2*j+1) for j in range(24))
delta=M+2*sine(T)/T
derr=2*T**47/factorial(48)
assert 0<derr<Q(1,10**29) and delta>derr
def mult(z,t):
    x,y=z;u,v=t
    return ((x*u-y*v)//Z,(x*v+y*u)//Z)
def step(x):
    assert 0<x<1 and Z<factorial(32)
    c=sum((-1)**j*x**(2*j)/factorial(2*j) for j in range(16))
    s=sum((-1)**j*x**(2*j+1)/factorial(2*j+1) for j in range(16))
    return c*Z//1,s*Z//1
def sinbig(w):
    v=step(w/n)
    err=4
    for i in range(9):
        assert v[0]**2+v[1]**2<4*Z*Z
        v=mult(v,v);err=3*err+2
    assert err<10**5
    return Q(v[1],Z)
def cosRows(w):
    u=w*h;z=step(u);base=(Z,0)
    masks=[]
    for i in range(D+1):
        f=[u**k*comb(i,k)/(factorial(k)*comb(D,k)) for k in range(i+1)]
        mask=tuple(sum((-1)**(k//2)*f[k] for k in range(j,i+1,2))*Z//1 for j in [0,1])
        assert mask[0]**2+mask[1]**2<9*Z**2
        masks.append(mask)
    # In units of 1/Z the base error increases by <=10 each step.
    # Multiplying by a mask and truncating gives <= 3*5120+4.
    assert 3*10*n+4<16000
    row=[]
    for j in range(n):
        assert base[0]**2+base[1]**2<4*Z*Z
        row.extend(mult(base,q)[0] for q in masks)
        base=mult(base,z)
    rad=Q(16000,Z)+u**(D+1)/factorial(D+1)
    return row,rad
def prove():
    freq=sorted({Q(25),Q(57)}|{w for _,_,_,p in cuts for w,k in p})
    data={w:cosRows(w) for w in freq}
    sines={w:sinbig(w) for w in freq}
    width=n*(D+1)
    worst=[]; leaves=0;depths=[]
    def bound(c,threshold,depth=0):
        nonlocal leaves
        if max(c)<threshold:
            leaves+=1;depths.append(depth)
            return max(c)
        assert depth<14 and c[0]<threshold and c[-1]<threshold
        # Integer ceiling at each average gives upper Bernstein ordinates.
        l=[c[0]];r=[c[-1]]
        while len(c)>1:
            c=[(u+v+1)//2 for u,v in zip(c,c[1:])]
            l.append(c[0]);r.append(c[-1])
        return max(bound(l,threshold,depth+1),bound(r[::-1],threshold,depth+1))
    for i,(a,b,c,p) in enumerate(cuts):
        assert all(w>0 and k>=0 for w,k in p)
        f={};const=Q(0);err=Q(0)
        for v,w in [(a,Q(25)),(b,Q(57))]:
            z=v*M*(T/w)**2
            const+=z/delta; f[w]=-z/delta
            err+=2*abs(z)*derr/(delta*(delta-derr))
        for w,k in p:
            const+=2*k*sines[w]/w
            f[w]=f.get(w,0)+k*M
            err+=2*k*10**5/(w*Z)
        # Approximate each cosine multiplier downward, then pay 3/Z in the
        # error because all unscaled polynomial coefficients have magnitude <3.
        v=[const*Z//1]*width
        for w,q in f.items():
            arr,rad=data[w];m=q*Z//1
            assert max(map(abs,arr))<3*Z
            err+=abs(q)*rad+Q(5,Z)
            v=[x+(m*y//Z) for x,y in zip(v,arr)]
        err+=Q(1,Z)
        cap=(c-err)*Z//1
        top=max(bound(v[j:j+D+1],cap) for j in range(0,width,D+1))
        slack=Q(cap-top,Z)
        assert slack>0
        worst.append((slack,i))
    print('cuts',len(cuts),'frequencies',len(freq),'initial cells',len(cuts)*n,'leaves',leaves,'depth',max(depths))
    print('smallest strict surplus, zero-based cut',*min(worst))
    print('PASS archived thresholds; no assertion about tightened thresholds')
if __name__=='__main__':prove()
