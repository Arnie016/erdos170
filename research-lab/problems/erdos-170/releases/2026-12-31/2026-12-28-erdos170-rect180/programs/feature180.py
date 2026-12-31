import sys,os,time,json
from pathlib import Path
import numpy as np, scipy.sparse as sp, highspy
import lawlp as LP, leafopt as LO, int_slack as I
from functools import partial
# Warm-started proposal oracle, taken from Dec23 fastlp.py, acceptance unchanged.
INF=highspy.kHighsInf
def sup(s,f):
    if getattr(s,'_key',None)!=(id(s.A),id(s.b)):
        h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1)
        h.addVars(s.n,np.zeros(s.n),np.full(s.n,INF))
        A=sp.csr_matrix(s.A); m=A.shape[0]
        h.addRows(m,np.full(m,-INF),np.asarray(s.b,float),A.nnz,A.indptr[:-1].astype(np.int32),A.indices.astype(np.int32),A.data.astype(float))
        h.addRows(1,np.ones(1),np.ones(1),s.n,np.zeros(1,np.int32),np.arange(s.n,dtype=np.int32),np.ones(s.n))
        h.setOptionValue('presolve','off'); h.setOptionValue('simplex_strategy',4)
        s._h=h; s._key=(id(s.A),id(s.b)); s._ix=np.arange(s.n,dtype=np.int32)
    h=s._h; h.changeColsCost(s.n,s._ix,-np.asarray(f,float)); h.run()
    if h.getModelStatus()!=highspy.HighsModelStatus.kOptimal: return None,None
    return -h.getInfo().objective_function_value,np.array(h.getSolution().col_value)
LP.Oracle.sup=sup
D=Path(__file__).resolve().parent.parent
d=json.loads((D/'data/recert-180-6091_2500.json').read_text())
R=6091/2500; ri=180; w='1'*9
row=I.load(ri); box,roots,theta,k,tree,params=I.setup(row,caps=d['caps'],rhos=d['rhos'])
assert not any(r[0]=='FAIL' for r in roots)
for feat in [[0,1,4,7],[0,2,5,8],[0,*range(1,10)]]:
    t0=time.time(); print('features',feat,flush=True)
    out=LO.run(ri,w,R,caps_int=d['caps'],rhos_int=d['rhos'],features=feat,nmark=201,nlag=450,fine=(1001,1000),verbose=True)
    s=I.slack(w,out['leaf'],roots,theta,box,k) if out['fine']>0 else None
    print(w,'coarse',out['coarse'],'fine',out['fine'],'exact slack',s,'elapsed',time.time()-t0,flush=True)
    (D/'data'/f'features-{len(feat)}-{feat[1]}.json').write_text(json.dumps(dict(word=w,features=feat,leaf=out['leaf'],exact_slack=s,coarse=out['coarse'],fine=out['fine'])))
    if s: break
