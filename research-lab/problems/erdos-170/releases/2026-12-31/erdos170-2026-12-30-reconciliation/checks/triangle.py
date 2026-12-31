"""Independent exact overlap proof by truncated powers. Standard library only.
No project or generator code imports. Inputs are the exact public coefficients.
"""
from math import factorial as fac,comb,lcm
from collections import defaultdict
from fractions import Fraction as F
from decimal import Decimal, localcontext
from pathlib import Path
import hashlib,json,sys
if not __debug__:raise RuntimeError("Assertions required")
base=Path(__file__).resolve().parents[1]
raw=base/'inputs'
def digest(x):return hashlib.sha256(x).hexdigest()
pins={'profile':'8aa13b614c8a4751dca0a2dde7ad556b09d9b9f225e824b0774ee22d7518340f',
      'v2-profile':'afc9ace32a7a3035a73eb5ce7de2fbae3045258ee75ee3fe8de8021228eea9a8'}
def dec(x):
    with localcontext() as ctx:
        ctx.prec=62
        return str(Decimal(x.numerator)/Decimal(x.denominator))
def read(tag):
    x=(raw/(tag+'.json')).read_bytes()
    assert digest(x)==pins[tag]
    return json.loads(x)
def shifted(c,dx):
    return [sum(c[k]*comb(k,i)*dx**(k-i) for k in range(i,len(c))) for i in range(len(c))]
def asint(f):
    assert f.denominator==1
    return int(f)
def add(to,co,factor):
    for i,w in enumerate(co):to[i]+=factor*w
def bernstein(co,width):
    # Equal degree d, common binomial denominator d!.
    d=len(co)-1
    z=[co[j]*width**j*fac(j)*fac(d-j) for j in range(d+1)]
    return [sum(z[j]*comb(i,j) for j in range(i+1)) for i in range(d+1)]
def split(x):
    n=len(x)-1
    a=[];b=[]
    for i in range(n+1):
        a.append(x[0]<<(n-i));b.append(x[-1]<<(n-i))
        x=[x[j]+x[j+1] for j in range(len(x)-1)]
    return a,b[::-1]
def prove(x,den,floor,depth=0):
    t=min(x)
    if t*floor.denominator>=den*floor.numerator:return F(t,den),1,depth
    if min(x[0],x[-1])*floor.denominator<den*floor.numerator or depth>=60:
        raise ValueError('failed endpoint or depth limit',depth,dec(F(min(x[0],x[-1]),den)-floor))
    a,b=split(x);den<<=len(x)-1
    left,n,i=prove(a,den,floor,depth+1);right,m,j=prove(b,den,floor,depth+1)
    return min(left,right),n+m,max(i,j)
def grid(records):
    cells=[(F(a),F(b),list(map(F,c))) for a,b,c in records]
    assert cells[0][0]>0 and cells[-1][1]==1
    assert all(a<b and c for a,b,c in cells)
    assert all(b==q for (_,b,_),(q,_,_) in zip(cells,cells[1:]))
    Q=lcm(*(a.denominator for a,_,_ in cells))
    C=lcm(*((v/Q**i).denominator for a,b,c in cells for i,v in enumerate(c)))
    rows=[(asint(a*Q),asint(b*Q),[asint(v*C/Q**i) for i,v in enumerate(c)]) for a,b,c in cells]
    return Q,C,rows
def evaluate(tag,override=None,exponent=30):
    d=read(tag);records=d['pieces']
    if tag=='profile':
        assert F(records[-1][0])==1 and F(records[-1][1])==1+F(d['s'])/2
        records=records[:-1];T=F(d['T']);floor=T-F(1,10**exponent)
    else:T=floor=F(d['floor'])
    if override is not None:floor=override
    Q,C,pieces=grid(records)
    degree=max(len(c)-1 for _,_,c in pieces)
    D=2*degree+1
    K=Q*C**2*fac(D)
    # h(x) = sum J[a,i] (Qx-a)_+^i / C.
    # Backwards coefficients K[b,j] = (-1)^(j+1) J[b,j].
    jump=defaultdict(lambda:[0]*(degree+1))
    mass=F(1);nonnegative=[]
    for a,b,c in pieces:
        add(jump[a],c,1);add(jump[b],shifted(c,b-a),-1)
        mass+=sum(F(k*(b-a)**(i+1),C*Q*(i+1)) for i,k in enumerate(c))
        nonnegative.append(prove(bernstein(c,b-a),C*fac(len(c)-1),F(0)))
    # Check both truncated representations against every complete polynomial.
    cuts=sorted({0,*jump})
    for a in cuts:
        left=[0]*(degree+1);right=left.copy()
        for k,g in jump.items():
            add(left if k<=a else right,shifted(g,a-k),1 if k<=a else -1)
        assert left==right==next((c+[0]*(degree+1-len(c)) for x,_,c in pieces if x==a),[0]*(degree+1))
    E=defaultdict(lambda:[0]*(D+1))
    for a,U in jump.items():
        for b,V in jump.items():
            if b<=a:continue
            w=E[b-a]
            for i,u in enumerate(U):
                for j,v in enumerate(V):
                    n=i+j+1
                    w[n]+=(-1)**(j+1)*u*v*fac(i)*fac(j)*(fac(D)//fac(n))
    knots=sorted({0,*jump,*E})
    bounds=[];previous=None;count=depth=0;rows=[];endpoint=T*2
    for a,b in zip(knots,knots[1:]):
        r=[0]*(D+1)
        for k,c in E.items():
            if k>=b:
                v=shifted(c,k-a)
                for j in range(D+1):r[j]+=(-1)**j*v[j]
        if previous is not None:assert previous==r[0]
        previous=sum(x*(b-a)**j for j,x in enumerate(r))
        direct=[0]*(D+1)
        for x,y,c in pieces:
            if x<=a and b<=y:add(direct,shifted(c,a-x),K//C)
        add(r,direct,1)
        v=bernstein(r,b-a);den=K*fac(D)
        endpoint=min(endpoint,F(v[0],den),F(v[-1],den))
        low,n,m=prove(v,den,floor)
        assert low>=floor>0
        count+=n;depth=max(depth,m);bounds.append(low)
        rows.append([str(F(a,Q)),str(F(b,Q)),dec(low-T),n,m,digest(str(v).encode())])
    assert previous==0
    safe=min(bounds);ratio=mass**2/safe
    if tag=='profile':
        old=json.loads((raw/'historical.json').read_text())
        assert F(old['mass'])==mass and F(old['target'])==T-F(1,10**30)
        assert F(old['Bstar_bound'])==mass**2/F(old['target'])
        assert safe>=F(old['target'])
    else:assert ratio<F('2.436776637802093')
    return dict(tag=tag,sha256=pins[tag],num_pieces=len(pieces),lag_cells=len(rows),degree=D,
      subdivisions=count-len(rows),depth=depth,atom=1,nonnegative=all(t[0]>=0 for t in nonnegative),
      floor=str(floor),certified_floor=str(safe),mass=str(mass),cost=str(ratio),cost_decimal=dec(ratio),
      gap_from_T=dec(T-safe),gap_at_endpoint=dec(T-endpoint),cells=rows)
if __name__=='__main__':
    for tag in ['v2-profile','profile']:
        v=evaluate(tag)
        print(tag, v['lag_cells'],v['subdivisions'],v['cost_decimal'],v['gap_from_T'],v['gap_at_endpoint'],flush=True)
        print(json.dumps(v,sort_keys=True))
