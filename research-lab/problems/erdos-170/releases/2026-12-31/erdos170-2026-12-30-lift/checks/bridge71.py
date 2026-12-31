"""Bridge from replayed old allowances to the starting points of the new intervals."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify71 import *
for tag,left,right in [('restricted',82642158,82675782),('upper',186008334,185904534)]:
    doc=read(tag)
    p=doc['joint']
    upper=tag=='upper'
    M,Z=p['margin'],p['z']
    if upper:
        c=doc['shift']
        assert left==S-(M*S//c)==doc['sigma_ceiling_e9']
        due=lambda s:F(c,S)*(1-s)-F(M,S)
    else:
        c=doc['star_charge']
        assert left==M*S**3//c==doc['sigma_floor_e9']
        due=lambda s:F(c,S**3)*s-F(M,S)
    T=p['T']
    e,f=T[-1]
    out=[]; rows=[]
    for a,b in T[:-1]:
        B=lambda t:((S-t)*a+t*e)**2+((S-t)*b+t*f)**2
        W=isqrt(B(right)//(right*S))
        assert W>0 and a>0>b and e>0>f
        rows.append('('+','.join(map(str,[a,-b,W]))+')')
        for t in (left,right):
            H=(S-t)*(a*a+b*b)+t*(e*e+f*f)
            gap=F(H+Z*t*(Z-W),S**2*Z)-F(B(t),S**3*W)
            net=F(28539,2000000)*gap-due(F(t,S))
            assert gap>0 and net>0
            out.append(net)
    label='hi' if upper else 'lo'
    literal='theorem r71'+label+' : band '+' '.join(map(str,[str(upper).lower(),left,right,c,M,Z,e,-f]))+'\n    ['+','.join(rows)+'] = true := by decide +kernel'
    assert (I/'Verified.lean').read_text().count(literal)==1
    print(tag,left,right,len(out),'min',min(out))
raw=read('lower')
C=raw['star_charge'];p=raw['joint']
assert C-1<D*S**2*p['z']/2<=C
assert p['margin']*S**3//C==59380400>59000000
assert D>F(28539,10**6)
print('PASS prior two intervals, literals and extraction floor')
