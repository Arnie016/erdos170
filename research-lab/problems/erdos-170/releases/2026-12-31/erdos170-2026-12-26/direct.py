"""Independent certificate for two necessary linear cuts on the 25/57 moments.
Standard library only. Does not use the paper's code, scipy, BLAS, or a grid heuristic.
Run with Python 3.10+ and assertions enabled. See PROOF.md for the reduction.
"""
from fractions import Fraction as F
from math import factorial
from functools import lru_cache
import hashlib,json,sys
from pathlib import Path
if not __debug__: raise RuntimeError("checks require assertions")
R=F(6091,2500); M=R-2; L=F(501,500); T=F(2239,500)
Q=10**40; N=1<<15
assert 8*N<Q//100
CUTS=[
    # xi_57 - a xi_25 < b, nonnegative multipliers of G
    ('0','0.7507',[('4.495','289.8'),('105','0.4555')]),
    ('0.88','0.029',[('4.5','7.74'),('200','0.0315')])
]
SRC='6b306a958003e399eb33fd11f933c1a1d476145b262b5e15ff76d4dd41f87257'
def mul(u,v):
    x,y=u; a,b=v
    return ((x*a-y*b)//Q,(x*b+y*a)//Q)
def tiny(x):
    # exp(ix), |x| <= 1. Degree 40, integral remainder <= 1/41!.
    assert 0<=x<=1 and factorial(41)>Q
    terms=[(-1)**(k//2)*x**k/factorial(k) for k in range(41)]
    return (sum(terms[::2])*Q//1,sum(terms[1::2])*Q//1) # norm error < 3/Q
def sin_bounds(x):
    k=0
    while x>1: k+=1;x/=2
    z=tiny(x); e=3
    for j in range(k):
        assert e<Q
        z=mul(z,z);e=3*e+2 # (2+e/Q)*e/Q plus <2/Q
    return F(z[1]-e,Q),F(z[1]+e,Q)
@lru_cache(maxsize=8)
def cosines(w):
    v=tiny(w*L/N); z=(Q,0); out=[Q]
    for _ in range(N):
        z=mul(z,v);out.append(z[0])
    # The kth error in units 1/Q is <=8k by induction:
    # e(k+1)<=(1+3/Q)e(k)+3+2, using |v-exp(i*h)|<=3/Q.
    return out
def check(cut):
    a,b,G=cut; a=F(a); b=F(b)
    assert a>=0
    dl,dh=(M+2*s/T for s in sin_bounds(T))
    assert 0<dl<=dh
    # Upper envelope since 1-cos is nonnegative
    A=M*(T/57)**2/dl; B=a*M*(T/25)**2/dh
    const=A-B; C={F(57):-A,F(25):B}
    for freq,weight in G:
        w=F(freq); lam=F(weight); assert w>0 and lam>=0
        const+=lam*2*sin_bounds(w)[1]/w
        C[w]=C.get(w,0)+lam*M
    # Bound the grid maximum from above using integer sums. Each rounded
    # coefficient differs by <1/Q. All absolute true cosines are <=1.
    coeffs=[(int(v*Q//1),cosines(w)) for w,v in C.items()]
    hi=max(sum(v*z[j] for v,z in coeffs) for j in range(N+1))
    err=F(len(C),Q)+F(8*N*sum(abs(v) for v,_ in coeffs),Q*Q)
    grid=const+F(hi,Q*Q)+err
    interp=sum(abs(v)*w*w for w,v in C.items())*L**2/(8*N**2)
    return grid,interp,b-grid-interp
def test(path=None):
    cert=[]
    for cut in CUTS:
        u,h,gap=check(cut)
        assert gap>0,('interval proof failed',cut)
        cert.append(dict(a=cut[0],b=cut[1],upper_ceiling_e12=-(-(u+h)*10**12//1),spare_floor_e12=gap*10**12//1))
    if path:
        blob=Path(path).read_bytes()
        assert hashlib.sha256(blob).hexdigest()==SRC
        rows=json.loads(blob);assert len(rows)==182
        for rec in cert:
            a,b=F(rec['a']),F(rec['b'])
            rec['excluded']=[i for i,(_,lo,hi,*_) in enumerate(rows) if (lo[1]-a*hi[0])/10**9>=b]
        assert [r['excluded'] for r in cert]==[[178,179,180,181],[63,172,178]]
    # Negative controls: overly strong conclusions with same multipliers fail.
    for i,value in [(0,'0.75'),(1,'0.028')]:
        a,b,G=CUTS[i]
        assert check((a,value,G))[2]<0
    return dict(target=str(R),pieces=N,results=cert,damaged_rejected=2)
if __name__=='__main__':print(json.dumps(test(sys.argv[1] if len(sys.argv)>1 else None),indent=2))
