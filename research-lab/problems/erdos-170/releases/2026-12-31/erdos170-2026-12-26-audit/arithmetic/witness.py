"""Stand-alone rational challenge at the pivotal controls. Standard library.
No imports from the other checkers. Uses the archived rounded columns.
Rebuild each individual cost directly, with a separate product expansion.
"""
from bisect import bisect_left
from fractions import Fraction as F
from math import ceil,isqrt
from pathlib import Path
import json,hashlib,gzip
if not __debug__:raise RuntimeError("Remove -O")
A=Path(__file__).resolve().parents[1]
BASE=A.parent/'erdos170-2026-12-26'
J=BASE/'joint'
R=A/'arithmetic'/'results'
S=10**9
E=20
def load(path):return json.loads(path.read_bytes())
def squared(x):return x[0]**2+x[1]**2
def bound(x):return isqrt(squared(x))+1
def prod(a,b):return a[0]*b[0]-a[1]*b[1]
def tri(a,b,c):
    x,y=a;u,v=b;t,h=c
    return x*u*t-y*v*t-y*u*h-x*v*h
def ordinary(a,v):return (prod(a,v)-E*bound(a))*S
def columns(d,p,r,prior=None,override=None):
    D=F(*d['D'])
    z=override or p['z']
    edges=[F(t) for t in p['bins']]
    assert 0<z and len(edges)==10 and not p.get('mass')
    tx=d['theta'][r]
    if prior:
        c,t,adj,mu=prior['leaf']
        assert not adj and mu==1 and prior['word']==p['word']
        assert prior['more']==p['U'] and prior['bins']==p['bins'] and c[:-1]==p['c']
        assert c[-1]==p['base_theta'] and prior['sigma']==248912809
        assert F(prior['price'],S)**2>=D**2*F(prior['sigma'],S)
        common=ordinary(c[-1],tx)-bound(c[-1])*ceil(D*t*S/2)
        star=bound(c[-1])*ceil(D*S**3/(2*t))
        g=[ordinary(b,tx)-bound(b)*prior['price']*S for b in prior['extra']]
        for v,q in zip(prior['extra'],p['T'],strict=True):
            assert [u+j for u,j in zip(v,c[-1])]==q
    else:
        common=0
        star=ceil(D*S*S*z/2)
        g=[]
        for q in p['T']:
            t=p.get('base_theta')
            val=ordinary(q,tx)
            if t:
                delta=[u-j for u,j in zip(q,t)]
                val=ordinary(t,tx)+ordinary(delta,tx)
            g.append(val-ceil(D*S*S*squared(q)/(2*z)))
    for j,(c,w) in enumerate(zip(p['c'],d['w'],strict=True)):
        f=w['mark'][r];a=w['params'][4]
        common+=ordinary(c,f)-bound(c)*(f[5]+E*(a+f[4]))
        for i,us in enumerate(p['U']):
            if j<len(us):
                u=us[j]
                g[i]+=ordinary(u,f)-bound(u)*(f[5]+a*f[4])
    for term in p.get('real',[]):
        a=term['coef'];t=term['t']
        common+=ordinary(a,d['extra'][str(term['w'])][1][r])-ceil(F(S*S*squared(a),2*t))
    if prior:
        # The original direct triangle shortcut must fail here too.
        penalty=sum(bound(c)*w['mark'][r][4]*(w['params'][4]+E) for c,w in zip(p['c'],d['w']))
        assert common+min(g)-star-penalty<0
    for k in range(2447):
        cell,offset=divmod(k+2,17)
        idx=10 if k==2446 else bisect_left(edges,F(501*(16*cell+offset),500*144*16))
        v=common+g[idx]-(star if k==2446 else 0)
        for c,w in zip(p['c'],d['w']):
            v+=tri(c,w['mark'][r][2:4],w['beta'][k])
        for term in p.get('real',[]):
            v-=S//2*term['t']*d['extra'][str(term['w'])][0][k]
        yield v
def check(label,d,box,p,r,point,prior=None,override=None):
    values=list(columns(d,p,r,prior,override))
    support=point['support']
    weight=[F(*w) for w in point['weights']]
    assert min(weight)>0 and sum(weight)==1 and len(weight)==len(set(support))==len(support)
    target=F(*point['value_e27'])
    def average(v):return sum(a*v[k] for a,k in zip(weight,support))
    assert average(values)==target
    low,high=box
    dual=[F(*q) for q in point['dual']]
    for j,h in enumerate(d['h']):
        assert low[j]-E<=average(h)<=high[j]+E
        assert average(h)==F(*point['mean_e9'][j])
    # Min over all four box corners and all lag controls, independently.
    worst_corner=min(dual[0]*x+dual[1]*y for x in (low[0]-E,high[0]+E) for y in (low[1]-E,high[1]+E))
    residual=[a-worst for a,worst in zip(values,(target-worst_corner+dual[0]*x+dual[1]*y for x,y in zip(*d['h'])),strict=True)]
    assert min(residual)==0 and all(residual[k]==0 for k in support)
    assert sum(x==0 for x in residual)==point['zero_slacks']
    print('PASS direct witness',label,'mark',r,'support',support,'score',str(target/S**3))
    return target/S**3
def main():
    for tag in ('177','045','072','wide072'):
        raw=gzip.decompress((A/'captured'/(tag+'.json.gz')).read_bytes())
        a=load(R/('recorded-'+tag+'.json'))
        assert hashlib.sha256(raw).hexdigest()==a['reference_columns']
        d=json.loads(raw)
        tree=load(J/('wide' if tag=='wide072' else 'certificates')/(tag[-3:]+'.json'))
        for name in [tag]+(['frozen177'] if tag=='177' else []):
            p=(tree if name==tag else load(J/'comparison/frozen177.json'))['joint']
            receipt=load(R/('margin-'+name+'.json'))
            i=receipt['mark'];w=receipt['equalities'][str(i)]
            assert check(name,d,tree['box'],p,i,w)==F(*receipt['minimum'])>F(p['margin'],S)
            if name!='frozen177':continue
            for label,r,prior,z in [('separate626',626,load(BASE/'rank-misses-clipped/177.json'),None),
                ('balanced626',626,None,None),('solo2401',2401,None,209731816)]:
                pt=receipt['examples'][label]
                val=check(label,d,tree['box'],p,r,pt,prior,z)
                assert val>0 if label=='balanced626' else val<0
if __name__=='__main__':main()
