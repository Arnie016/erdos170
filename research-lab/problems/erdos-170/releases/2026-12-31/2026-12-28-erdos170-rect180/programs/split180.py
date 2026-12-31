"""Explore two-moment subdivision with fixed, already certified root caps."""
import sys,json,time,os
from pathlib import Path
import warmoracle
import numpy as np, leafopt_split as LO, lawlp as LP, int_slack as I
from dual import Box,S
D=Path(__file__).resolve().parent.parent
d=json.loads((D/'data/recert-180-6091_2500.json').read_text())
R=6091/2500; ri=180; w='1'*9
row=I.load(ri); parent,roots,theta,k,tree,params=I.setup(row,caps=d['caps'],rhos=d['rhos'])
assert not any(r[0]=='FAIL' for r in roots)
_,h,_=I.COMMON
# root data and its cap are valid throughout parent, including every subbox.
edges=[[a,(a+b)//2,b] for a,b in zip(row[1],row[2])]
for i,j in [(0,0),(1,0),(0,1),(1,1)]:
    t0=time.time()
    lo=[edges[0][i],edges[1][j]]; hi=[edges[0][i+1],edges[1][j+1]]
    box=Box(h,lo,hi)
    if box.pos(box.one.times(-S*S)):
        rec=dict(i=i,j=j,lo=lo,hi=hi,exact_empty=True)
        print('cell',i,j,'EXACT EMPTY',flush=True)
    else:
        o=LP.Oracle(LP.grid(450),np.array(lo)/S,np.array(hi)/S,R)
        if not o.feasible():
            rec=dict(i=i,j=j,lo=lo,hi=hi,float_empty=True)
            print('cell',i,j,'FLOAT EMPTY ONLY',flush=True)
        else:
            out=LO.run(ri,w,R,caps_int=d['caps'],rhos_int=d['rhos'],nmark=201,nlag=450,fine=(1001,1000),subbox=(lo,hi))
            s=I.slack(w,out['leaf'],roots,theta,box,k) if out['fine']>0 else None
            rec=dict(i=i,j=j,lo=lo,hi=hi,word=w,leaf=out['leaf'],exact_slack=s,coarse=out['coarse'],fine=out['fine'])
            print('cell',i,j,'coarse',out['coarse'],'fine',out['fine'],'exact slack',s,'elapsed',time.time()-t0,flush=True)
    (D/'data'/f'split-{i}-{j}.json').write_text(json.dumps(rec))
