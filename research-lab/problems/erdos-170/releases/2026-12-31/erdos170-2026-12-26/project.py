"""Filter projected rectangles by necessary conditions. Proposal search is floating;
acceptance uses literal integers on the common Bernstein columns, including star."""
import sys,json,math
from survey import rows,common,c,m,RAT,HOME,put,S,SHA,np
from scipy.optimize import linprog
E=20
def real_cut(w):
    z=m.rat(w)
    # G(w)=R-2+2 sin(w)/w - E_nu U(w,t) >= 0
    # B is real. Project the enclosing disk, retaining the full radius.
    B=m.real(c.R-m.ONE.scale(2)+z.cs()[1].scale(2,w))
    raw=[c.DELTA*a/d for (a,_),d in zip(c.lag(z,0),common[0],strict=True)]
    return [(a.x-a.e)*S//m.Q-B.ceil(S) for a in raw]+[-B.ceil(S)]
def mass_cut():
    raw=[(c.DELTA.x-c.DELTA.e)*S//(d.x+d.e) for d in common[0]]
    # Capping from above by taking min only WEAKENS this necessary inequality.
    lim=(c.R-m.ONE.scale(2)).ceil(S)
    return [min(a,10*S)-lim for a in raw]+[-lim]
def bounds(row):
    _,lo,hi,*_=row
    return [[l-E-v for v in h] for l,h in zip(lo,common[1])]+[[v-u-E for v in h] for u,h in zip(hi,common[1])]
def mincol(ds,ws):
    assert len(ds)==len(ws) and all(type(w)==int and w>=0 for w in ws)
    nonzero=[(w,d) for w,d in zip(ws,ds) if w]
    assert nonzero and all(len(d)==2447 for w,d in nonzero)
    return min(sum(w*d[j] for w,d in nonzero) for j in range(2447))
def propose(ds):
    n=len(ds)
    # First try primal feasibility; only require an exact dual for excluded rectangles.
    a=np.asarray(ds,dtype=float)/S
    r=linprog(np.zeros(a.shape[1]),A_ub=a,b_ub=np.zeros(n),A_eq=np.ones((1,a.shape[1])),b_eq=[1.])
    if r.success:return None
    res=linprog([0]*n+[-1],A_ub=np.c_[-a.T,np.ones(a.shape[1])],b_ub=np.zeros(a.shape[1]),
       A_eq=[[1]*n+[0]],b_eq=[1.],bounds=[(0,None)]*n+[(None,None)])
    if not res.success:raise ValueError(res.message)
    w=[max(0,round(float(x)*S)) for x in res.x[:-1]]
    v=mincol(ds,w)
    if v>0:return dict(weights=w,minimum=v)
    return None
def verify(d):
    assert d['target']==RAT and d['input']==SHA
    cuts={'mass':mass_cut()}
    for k in sorted({k for item in d['cuts'] for k in item['added'] if k!='mass'}):cuts[k]=real_cut(int(k))
    for item in d['cuts']:
        i=item['rect']
        assert 0<=i<len(rows)
        ds=bounds(rows[i])+[cuts[k] for k in item['added']]
        assert item['minimum']==mincol(ds,item['weights'])>0
    print('Integer replay passed:',len(d['cuts']),'separate exclusions',flush=True)
def main():
    out=HOME/'projection.json'
    if '--verify' in sys.argv:return verify(json.loads(out.read_text()))
    remaining=set(range(182))
    results=dict(target=RAT,input=SHA,cuts=[],stages={})
    cache={}
    for stage,W in [('geometry',[]),('mass',['mass']),('positivity',[57,68,74,80,86,93,99,105,111,118,124,131,137,143,149,155,162,168,175,181,188,194,200])]:
        for w in W:cache[str(w)]=mass_cut() if w=='mass' else real_cut(w)
        ruled=[]
        for i in sorted(remaining):
            q=propose(bounds(rows[i])+list(cache.values()))
            if q:
                w=q['weights']
                added=[key for j,key in enumerate(cache) if w[j+4]]
                q['weights']=w[:4]+[v for v in w[4:] if v]
                results['cuts'].append(dict(rect=i,stage=stage,added=added,**q))
                ruled.append(i)
        print(stage,ruled,'count',len(ruled),flush=True)
        results['stages'][stage]={'new':ruled,'tested':len(remaining),'add':[str(w) for w in W]}
        remaining.difference_update(ruled)
        put(out,results)
    verify(results)
if __name__=='__main__':main()
