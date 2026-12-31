"""A diagnostic for the sole remaining sign word on the narrow box of 177.
Only a discretized margin is evaluated. This file cannot certify a branch."""
from rank_search import *
from rank_cert import best_sig,charge
from clipped import select
i=177
digest=select(i)
path=HOME/'clipped'/f'{i:03d}.json'
d=json.loads(path.read_text())
_,lo,hi,params,k,tree=rows[i]
assert d['envelope']==digest and d['lo']==lo and d['hi']==hi
wins=windows(d); word='1'*len(wins)
assert len(wins)==10 and word in tree
Y=tree[word][1]/S
t=lp.grid(350);orc=lp.Oracle(t,np.array(lo)/S,np.array(hi)/S,R)
sig=best_sig(dual.Box(common[1],lo,hi))
price=charge(sig)
cuts=[.02,.04,.06,.08,.10,.12,.16,.25,.50,1.002]
result=dict(rect=i,envelope=digest,word=word,sigma=sig,price=price,Y=Y,grid=[121,len(t)],diagnostic=[])
for name,split,modes in [('base',None,()),('theta',cuts,()),('three_more',cuts,(1,2,3))]:
    s=Product(orc,t,R,wins,word,k,[],Y,np.linspace(0,1,121),split=split,modes=modes,charge=price/S)
    sol=s.solve(verbose=False,iters=35)
    v=None if sol is None else float(sol['worst'])
    result['diagnostic'].append(dict(method=name,margin=v))
    print(name,v,flush=True)
    put(HOME/'pilot177.json',result)
