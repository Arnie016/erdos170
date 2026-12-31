"""Small controlled experiment on the last missing window.
Fit Fourier multipliers, then recompute all directional caps with literal integers.
No new rectangle is claimed by this experiment.
"""
from project import real_cut, mass_cut, bounds
from survey import *
from fractions import Fraction as F
from scipy.optimize import linprog
from functools import lru_cache
E=20
@lru_cache(None)
def extra(freq):
    if freq=='mass':return mass_cut()
    v=F(freq)
    if v.denominator==1:return real_cut(int(v))
    z=m.rat(v.numerator,v.denominator)
    B=m.real(c.R-m.ONE.scale(2)+z.cs()[1].scale(2)/z)
    raw=[c.DELTA*a/d for (a,_),d in zip(c.lag(z,0),common[0],strict=True)]
    return [(a.x-a.e)*S//m.Q-B.ceil(S) for a in raw]+[-B.ceil(S)]
def waves(p):
    w=m.rat(p[0],S)+m.I*m.rat(p[1],S)
    b=m.rat(p[2],S)+m.I*m.rat(p[3],S)
    co,si=w.cs()
    val=c.R-m.ONE.scale(2)+si.scale(2)/w
    base=m.ONE-(co-si/w).scale(2)/w/b
    A=[];G=[]
    for (v,t),d in zip(c.lag(w,1),common[0],strict=True):
        A.append(c.approx((c.DELTA*v/d-val)/b))
        G.append(c.approx(base+(c.DELTA*t/d)/b))
    A.append(c.approx(-val/b));G.append(c.approx(base))
    return A,G
def dirs():
    for k in range(10):
        a,b,d=100-k*k,20*k,100+k*k
        for r in range(4):
            yield a,b,d
            a,b=-b,a
def maximize(q,ds,table,ab,old):
    out=[]; bound=0
    for j,(a,b,d) in enumerate(ab):
        values=[a*x+b*y for x,y in q]
        if old is None:
            res=linprog(-np.asarray(values)/d/S,A_ub=table,b_ub=np.zeros(len(ds)),
                        A_eq=np.ones((1,len(q))),b_eq=[1],method='highs-ds')
            assert res.success
            v=[max(0,int(round(float(-x)*S))) for x in res.ineqlin.marginals]
        else:v=old[j]
        assert len(v)==len(ds) and all(type(u)==int and u>=0 for u in v)
        # ds has nonpositive means. Subtracting v*ds bounds expectations above.
        used=[(h*d,col) for h,col in zip(v,ds) if h]
        mval=max(S*x-sum(h*col[k] for h,col in used) for k,x in enumerate(values))
        bound=max(bound,F(mval,d*S)+E)
        out.append(v)
    if len(ab)>2:bound*=F(200,199)
    return bound.numerator//bound.denominator+1,out
def run_one(i,verify):
    path=HOME/'windows'/f'{i:03d}.json'
    z=json.loads((HOME/'fixed'/f'{i:03d}.json').read_text())
    j=len(z['wins'])-1
    w=z['wins'][j]; p=w['p']
    assert w['status']=='no_radius' and len(p)==7 and p[:4]==rows[i][3][j][:4]
    A,G=waves(p); tests=[(A,list(dirs())),(G,list(dirs())),(A,[(1,0,1),(-1,0,1)])]
    prior=json.loads(path.read_text()) if verify else None
    obj=dict(target=RAT,input=SHA,rect=i,j=j,original=p,attempts=[])
    for k,freq in enumerate([[],['mass','4.49','4.495','4.50','4.51',57,68,74,80,86,93,99,105,111,118,124,131,137,143,149,155,162,168,175,181,188,194,200]]):
        ds=bounds(rows[i])+[extra(t) for t in freq]; table=np.asarray(ds)/S
        caps=[]; mult=[]
        for h,(q,ab) in enumerate(tests):
            v,dualrow=maximize(q,ds,table,ab,prior['attempts'][k]['multipliers'][h] if verify else None)
            caps.append(v);mult.append(dualrow)
        cand=p[:4]+caps
        par=prior['attempts'][k]['parameters'] if verify else fit(cand)
        if par is not None:
            assert par[:7]==cand and all(type(x)==int for x in par)
            m.calc(par)
        obj['attempts'].append(dict(cuts=freq,caps=caps,parameters=par,multipliers=mult))
        print(i,j,'with cuts' if k else 'same box',caps,'WINDOW PASS' if par else 'no proposal',flush=True)
    if verify:assert prior==obj
    else:put(path,obj)
if __name__=='__main__':
    for i in sys.argv[1:]:
        if i.isdigit():run_one(int(i),'--verify' in sys.argv)
