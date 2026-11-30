import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from pathlib import Path
import json
from lp_audit import audit
best=3
for m,indices in [(120,[140,145,150,155,160]),(240,[288,296,300,304,312]),(480,[592,600,608])]:
 for a in indices:
  n=m+2*a; j=np.arange(n)[None,:]; i=np.tile(np.arange(n),2)
  p=(i+np.repeat([0,1],n))[:,None]
  both=((a<=j+p)&(j+p<n)).astype(np.int16)+((a<=j-p)&(j-p<n)).astype(np.int16)
  both[np.arange(2*n),i]+=m
  mat=csr_matrix(np.column_stack((both,m*(i>=a))))
  cost=np.r_[np.ones(n),m]
  res=linprog(cost,A_ub=-mat,b_ub=np.full(2*n,-m),bounds=(0,None),method="highs")
  if not res.success: print(res.message,flush=True); continue
  scale=10**7
  w=np.ceil(np.maximum(0,res.x[:n])*scale+0.0001).astype(np.int64).tolist();c=int(np.ceil(res.x[n]*scale+0.0001))
  if min(mat@np.asarray(w+[c]))<m*scale:
   w=[x+1 for x in w]
  score=audit(m,a,scale,c,w)
  if score<best:
   best=score
   Path("candidate.json").write_text(json.dumps([m,a,scale,c,w])+"\n")
