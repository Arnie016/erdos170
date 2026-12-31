"""A rank-one / common-law necessary inequality applied to the archived blocker.
Decimal inputs interpreted as rationals; normalize each row and the outer mixture.
Uses elementary rational sine/cosine Taylor enclosures, NOT survey.py."""
from pathlib import Path
from fractions import Fraction as F
from math import factorial
from collections import defaultdict
import json,os,hashlib,sys
from direct import T,M,R,sin_bounds
BASE=Path(os.environ.get('ERDOS_RUNS',str(Path.home()/'Documents/ChatGPT/math breakthroughs/runs')))
file=BASE/'2026-12-23-erdos170-weekly-b/data/witness-exactprice-R6091_2500-n20-paper.json'
def close(z):
    z=F(z); assert 0<=z<=T
    # degree 40 in x, abs remainder for sin and cos bounded by z^41/41!
    v=F(1); re=v; im=F(0)
    for k in range(1,41):
        v*=z/k
        if k%2:im+=(-1)**(k//2)*v
        else:re+=(-1)**(k//2)*v
    return re,im,z**41/factorial(41)
def main():
    R0=F(29,1000)
    delta=M+2*sin_bounds(T)[1]/T
    assert 0<delta<R*(1-T*T/6000000)**2*R0**2
    witness=json.loads(file.read_text(),parse_float=F)
    assert witness['R']==str(R)
    cases=witness['pairs']; total=sum(z['weight'] for z in cases)
    cuts=[F(j,100) for j in [2,4,6,8,10,12,16,25,50]]+[F(501,500)]
    groups=defaultdict(lambda:[F(0)]*4)
    for row in cases:
        x=row['x'];assert 0<=x<=1 and row['weight']>=0
        re,im,e=close(x*T)
        mass=sum(F(q) for t,q in row['law']);assert mass>0
        for t,q in row['law']:
            assert q>=0 and (t=='*' or 0<=t<=F('1.002'))
            key='star' if t=='*' else str(next(b for b in cuts if t<=b))
            w=F(q)/mass*row['weight']/total
            for name in [key,'marginal']:
                for j,z in enumerate([1,re,im,e]):groups[name][j]+=w*z
    result={}
    for key,(w,x,y,eps) in groups.items():
        if not w:continue
        lower=max(abs(x)-eps,abs(y)-eps)/w
        upper2=((abs(x)+eps)**2+(abs(y)+eps)**2)/w**2
        result[key]=dict(weight=float(w),approx_cos=float(x/w),approx_sin=float(y/w),
                         component_floor_e6=lower*10**6//1,violates=bool(lower>R0))
        if key=='marginal':
            assert w==1 and upper2<R0**2
        if key=='1/10':assert lower>F('.677')
    print(json.dumps(dict(sha256=hashlib.sha256(file.read_bytes()).hexdigest(),theta=str(T),
                         cap=str(R0),records=len(cases),bins=result),indent=2))
if __name__=='__main__':main()
