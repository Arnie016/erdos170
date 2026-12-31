"""Cross-check the grouped Fourier leaf against scalar integer columns.
The shared enclosures, two-moment slope proposals and window checks are reused.
Packed sign checks do not decide the leaf: all 2520 x 2447 inequalities are expanded.
"""
from survey import *
from fractions import Fraction as F
from math import isqrt
import operator
def literal(i):
    narrowed=(HOME/'rank-clipped'/f'{i:03d}.json').exists()
    proof=json.loads((HOME/('rank-clipped' if narrowed else 'rank-leaves')/f'{i:03d}.json').read_text())
    inp=HOME/('clipped' if narrowed else 'fixed')/f'{i:03d}.json'
    d=json.loads(inp.read_text())
    if narrowed:
        from clipped import select
        assert proof['envelope']==d['envelope']==select(i)
        assert (d['lo'],d['hi'])==(rows[i][1],rows[i][2])
    assert hashlib.sha256(inp.read_bytes()).hexdigest()==proof['baseline_hash']
    assert proof['target']==d['target']==RAT and proof['input']==d['input']==SHA
    assert d['rect']==proof['rect']==i
    _,lo,hi,orig,k,tree=rows[i]
    coeff,Y,adjs,margin=proof['leaf']
    assert margin>0 and Y>0 and not adjs
    n=len(coeff)-1
    assert proof['word']=='1'*n and proof['word'] in tree
    den,h,angles=common; box=dual.Box(h,lo,hi)
    m.check_slope(box,k)
    price=proof.get('price',29_000_000)
    sig=proof.get('sigma',S)
    assert type(sig)==int and 0<sig<=S and price>0
    assert price**2*S>=c.COST.ceil(S)**2*sig or price**2*m.Q**2>=(c.COST.x+c.COST.e)**2*sig*S
    if sig<S:
        assert box.pos((box.one.times(sig)-box.star.times(S)).times(S))
        u,v=box.guess
        assert all(S*(sig-S*int(j==2446))+u*((lo[0]-20 if u>=0 else hi[0]+20)-h[0][j])+v*((lo[1]-20 if v>=0 else hi[1]+20)-h[1][j])>0 for j in range(2447))
    E=20
    alpha=proof['extra']
    bounds=list(map(F,proof['bins']))
    assert len(bounds)+1==len(alpha)
    labels=[sum(b < F(501,500)*F(zz//17*16+zz%17,144*16) for b in bounds)
            for zz in range(2,144*17)]+[len(bounds)]
    assert len(labels)==2447
    def norm(x,y):return isqrt(x*x+y*y)+1
    def complex_mul(a,b):return (a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0])
    def theta(z,xy):return complex_mul(z,xy)[0]-norm(*z)*E
    ax,ay=coeff[-1];az=norm(ax,ay)
    charge=az*(c.COST*m.rat(Y,2*S)).ceil(S*S)
    atom=az*(c.COST/m.rat(2*Y,S)).ceil(S*S)
    roots=[];features=[]
    for f in d['wins'][:n]:
        assert f['status']=='pass'
        p=f['p'];rt=m.root(p,den,box);roots.append(rt)
        # Regenerate unpermuted Fourier displacement columns, no unpacking.
        w,b,*_=m.calc(p)
        G=c.R-m.ONE.scale(2)+(w.cs()[1]/w).scale(2)
        vals=[c.approx((c.DELTA*loss/dm-G)/b) for (loss,_),dm in zip(c.lag(w,1),den,strict=True)]
        vals.append(c.approx(-G/b))
        # Rounding of the exact enclosures must agree column-for-column.
        for j,v in enumerate(zip(*vals)):
            q=box.vector(v)
            assert q.a==rt[0][j].a
            features.append(v)
    Fcols=list(zip(*features))
    assert len(Fcols)==2447
    masks=[box.vector([int(g==a) for g in labels]) for a in range(len(alpha))]
    ntest=0;minval=None
    for r,xy in enumerate(angles):
        block=[S*(theta(v,xy)-norm(*v)*price) for v in alpha]
        if 'more' in proof:
            assert len(proof['more'])==len(block)
            for g,row in enumerate(proof['more']):
                assert len(row)<=n
                for j,coef in enumerate(row):
                    fx,fy,qx,qy,Dq,cost=roots[j][2][r]
                    block[g]+=S*theta(coef,(fx,fy))-norm(*coef)*(cost+Dq*roots[j][1])
        constant=theta((ax,ay),xy)*S-charge-margin*S**2
        slope=[]
        for (u,v),(beta,cap,marks) in zip(coeff[:-1],roots,strict=True):
            fx,fy,qx,qy,D,err=marks[r]
            constant+=S*(u*fx-v*fy)-norm(u,v)*(err+E*(S+cap+D))
            qr,qi=complex_mul((u,v),(qx,qy))
            slope.extend((qr,-qi))
        poly=box.one.times(constant)-box.star.times(atom)
        for g,val in enumerate(block):poly=poly+masks[g].times(val)
        for a,(pair,_,_) in enumerate(roots):
            for e in (0,1):poly=poly+pair[e].times(slope[2*a+e])
        assert box.pos(poly),('slope search',r)
        p,q=box.guess
        off=constant+p*(lo[0]-E if p>=0 else hi[0]+E)+q*(lo[1]-E if q>=0 else hi[1]+E)
        # All integers below are ordinary signed integers. No digit packing or floats.
        for j,column in enumerate(Fcols):
            y=off+block[labels[j]]+sum(map(operator.mul,slope,column))-p*h[0][j]-q*h[1][j]
            if j==2446:y-=atom
            assert y>0,(i,r,j,y)
            if minval is None or y<minval:minval=y
            ntest+=1
        if r%500==0:print(i,r,ntest,flush=True)
    assert ntest==2520*2447
    print('LITERAL PASS',i,ntest,'positive entries, least corrected integer',minval,'margin units',margin,flush=True)
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):literal(i)
