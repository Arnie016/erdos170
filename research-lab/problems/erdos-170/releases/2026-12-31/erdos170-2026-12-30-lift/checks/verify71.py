"""Independent exact acceptance. No proposal, archived arithmetic, generator or LP imports."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from arith170 import *
from math import isqrt
S=10**9
D=F(2853950952968340477122819290111903193,10**38)
pins={'partial':'dda3ac881a8520ea7cfd2a185b18fcedc32755e23ee6627476026f1a76eef873',
      'lower':'785b3c659683720716f50ab175364ff0f91cb593b3dcfc9bb2b4b7d1e807bed4',
      'upper':'30f14a1d4acaf0c5484820462c0fd3bea37636429ca94113ea650460498628bb',
      'restricted':'1187f2f3242f2e82e540052795f00d5c7637010e84c3815678be820d18a0f226'}
def read(name):
    z=(I/(name+'71.json')).read_bytes()
    assert hashlib.sha256(z).hexdigest()==pins[name]
    d=json.loads(z)
    assert d['rect']==71 and d['target']=='6091/2500'
    return d
low,high=read('partial')['box']
assert low==[531375000,29375000] and high==[562750000,60750000]
assert read('upper')['companion_sha256']==pins['partial']
assert read('restricted')['anchor']==pins['lower']
assert read('lower')['sigma_floor_e9']==59380400 and read('restricted')['extract']==[59,1000]
assert D**2*R*(1-TH**2/6000000)**2>delta()[1]
def radius(i):
    return F(7,10**41) if i==16 else F(1,10**49)

def readH():
    z=(ROOT/'results/H.txt').read_bytes()
    assert hashlib.sha256(z).hexdigest()=='7b091c69f97f0313509b2949a02f23b5d4796a9cb7b2d058a6ad8e3d0c4081fd'
    v=[tuple(map(int,s.split())) for s in z.splitlines()]
    assert len(v)==2447 and v[-1]==(0,0) and all(len(p)==2 for p in v)
    return v[:-1]
def validateH(den,H):
    assert list(den)==[divmod(i,17) for i in range(2,2448)]
    for k,w in enumerate([25,57]):
        r=(TH/w)**2; t=w*h
        tail=t**17/factorial(17)
        mul=[[t**b*comb(i,b)/(factorial(b)*comb(16,b)) for b in range(i+1)] for i in range(17)]
        peak=F(0)
        for j in range(144):
            # Independent double angles, no use of the archived recurrences.
            c,s=cs(j*t/16)
            err=F(2,scl)
            for _ in range(4):
                assert max(abs(c),abs(s))<2
                c,s=trunc(c*c-s*s,scl),trunc(2*c*s,scl)
                err=6*err+F(1,scl)
            parity=[c,-s,-c,s]
            for i in range(2 if not j else 0,17):
                v=den[j,i];e=radius(i);x=H[17*j+i-2][k]
                n=1-sum(a*parity[b%4] for b,a in enumerate(mul[i]))
                ne=err*sum(mul[i])+(tail if i==16 else 0)
                terr=(abs(S*r*n-v*x)+S*r*ne+abs(x)*e)/(v-e)
                assert terr<20
                peak=max(peak,terr)
        print('independent bound on control rounding in scaled units',w,float(peak))
def table(tag,start,end):
    doc=read(tag);p=doc['joint'];Z=p['z'];M=p['margin'];T=p['T']
    assert p['rect']==71 and p['word']=='1'*27 and not p.get('mass') and 'real' not in p
    assert p['target']=='6091/2500' and Z>0 and M==doc['inequalities']['margin_units']>0
    assert doc['inequalities']['least_excess'][0]>0
    assert p['bins']==['.02','.04','.06','.08','.10','.12','.16','.25','.50','1.002']
    assert len(T)==11 and 0<min(start,end)<max(start,end)<S
    if tag=='restricted':
        assert start==82675782<end and p['sigma_bound']
        C=doc['star_charge']
        assert C-1<D*S*S*Z/2<=C
        due=lambda s:F(C,S**3)*s-F(M,S)
    else:
        assert tag=='upper' and start==185904534>end and not p.get('sigma_bound')
        due=lambda s:F(doc['shift'],S)*(1-s)-F(M,S)
    z=F(Z,S);c,d=[F(x,S) for x in T[-1]]
    def fee(A,B):
        a,b=F(A,S),F(B,S)
        norm=lambda s:((1-s)*a+s*c)**2+((1-s)*b+s*d)**2
        x=F(end,S)
        W=isqrt((S*S*norm(x))//x)
        w=F(W,S)
        assert W>0 and W*W*x<=S*S*norm(x)<(W+1)**2*x
        def f(s):
            gap=((1-s)*(a*a+b*b)+s*(c*c+d*d))/z+z*s-norm(s)/w-w*s
            assert gap>=0
            return D*gap/2-due(s)
        return min(f(F(start,S)),f(x)),W
    return [fee(*v) for v in T[:-1]],list(map(F,p['bins']))
def split(v):
    a=[v[0]];b=[v[-1]]
    while len(v)>1:
        v=[(x+y)/2 for x,y in zip(v,v[1:])]
        a.append(v[0]);b.append(v[-1])
    return a,b[::-1]
def verify_cells(v,n=0):
    if min(v)>=0:return 1,n
    assert n<16 and v[0]>=0 and v[-1]>=0,(n,float(v[0]),float(v[-1]),float(min(v)))
    (a,b),(c,d)=(verify_cells(q,n+1) for q in split(v))
    return a+c,max(b,d)
def band(info,den,H,verbose=True):
    tag,start,end,P,Q,sub=info
    assert P>0>Q
    a,b=F(low[0]-20,S-min(start,end)),F(high[1]+20,S-max(start,end))
    x,y=F(P,10**18),F(Q,10**18)
    groups,bins=table(tag,start,end)
    targets=[]; tmin=F(1,10**14)
    allv=[[F(0)]*17 for _ in range(144)]
    for k,((j,i),(u,v)) in enumerate(zip(den,H,strict=True)):
        t=h*(j+F(i,16))
        g=next(i for i,r in enumerate(bins) if t<=r)
        f=groups[g][0]+x*(a-F(u,S))+y*(b-F(v,S))
        targets.append((f,k,g))
        p=f-tmin
        allv[j][i]=p*den[j,i]-abs(p)*radius(i)
    assert len(targets)==2446
    mn,k,g=min(targets)
    bad=sum(z<0 for z,_,_ in targets)
    if not sub:assert mn>tmin
    else:assert mn<0
    leaves=[]
    for j,v in enumerate(allv):
        m,n=verify_cells(v)
        if n:
            leaves.append((j,m,n))
            key='theorem '+('l' if tag=='restricted' else 'u')+str(j)+' : cert 5 ['
            body=(ROOT/'lean/Critical.lean').read_text().split(key)[1].split(']')[0]
            ints=[int(x)-10**18 for x in body.split(',')]
            assert len(ints)==17 and all(F(a,10**24)<=b for a,b in zip(ints,v,strict=True))
    if verbose:
        print(tag,start,end,'cell mode',sub,'negative columns',bad,'least column',k,'group',g,'slack',float(mn))
        print('splits (cell,leaves,max depth)',leaves,'total leaves',144+sum(n-1 for _,n,_ in leaves))
        print('scales W',[w for f,w in groups])
        print('certified corrected expectation lower bound',tmin)
    return groups
specs=[
  ('restricted',82675782,82705580,61855465954,-244338409358,False),
  ('upper',185904534,185819720,227968087091,-213052776832,False),
  ('restricted',82675782,82706361,53038510135,-220729312587,True),
  ('upper',185904534,185819248,210750527958,-202770915701,True)]
if __name__=='__main__':
    assert __debug__
    H=readH();den=array()
    validateH(den,H)
    for info in specs:band(info,den,H)
    print('PASS conditional bands; uses the previous all-ones and companion implications')
