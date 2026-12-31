"""Recompute caps on each child box, then exact all-ones separator proposal."""
import sys,json,time,os
from pathlib import Path
import warmoracle
import numpy as np, leafopt_split as LO, lawlp as LP, int_slack as I
import rules as m
from dual import Box,S
D=Path(__file__).resolve().parent.parent
d=json.loads((D/'data/recert-180-6091_2500.json').read_text())
R=6091/2500; ri=180; w='1'*9
row=I.load(ri); den,h,theta=I.COMMON; k=row[4]
r=LP.load(str(D/'data/original-data.json'))[180]
edges=[[a+(b-a)*i//4 for i in range(5)] for a,b in zip(row[1],row[2])]
for i,j in [(0,2),(1,2),(0,3),(1,3)]:
    t0=time.time(); lo=[edges[0][i],edges[1][j]]; hi=[edges[0][i+1],edges[1][j+1]]
    box=Box(h,lo,hi); rec=dict(i=i,j=j,lo=lo,hi=hi)
    def save():
        (D/'data'/f'fine-{i}-{j}.json').write_text(json.dumps(rec))
    if box.pos(box.one.times(-S*S)):
        rec['exact_empty']=True; save(); print('cell',i,j,'EXACT EMPTY',flush=True); continue
    t=LP.grid(600); orc=LP.Oracle(t,np.array(lo)/S,np.array(hi)/S,R)
    if not orc.feasible(): rec['float_empty']=True; save(); print('cell',i,j,'FLOAT EMPTY ONLY',flush=True); continue
    caps=[];rhos=[];roots=[];pars=[]
    for p,wd in zip(row[3],r['wins']):
        beta,gamma=LP.window_funcs(wd['w'],wd['b'],t,R)
        am,_=LP.supabs(orc,beta,24); gm,_=LP.supabs(orc,gamma,24)
        pr=max(orc.sup(np.real(beta))[0],orc.sup(-np.real(beta))[0])
        ok=False
        for infl in (1.02,1.04,1.08,1.12,1.25):
            a,g,p0=am*infl,gm*infl,pr*infl
            res=LP.lemma3_min(a,g,wd['w'],wd['b'],R)
            if res is None: break
            cp=[int(a*S)+1,int(g*S)+1,int(p0*S)+1]; rr=[int(res[0]*S)+1,int(res[1]*S)+1]
            q=p[:4]+cp+rr
            try: root=m.root(q,den,box)
            except ArithmeticError: continue
            caps.append(cp);rhos.append(rr);pars.append(q);roots.append(root);ok=True;break
        if not ok:break
    print('cell',i,j,'windows',len(roots),'elapsed',time.time()-t0,flush=True)
    rec.update(caps=caps,rhos=rhos,params=pars)
    if len(roots)!=9: save();continue
    for feat in ([],[0,4,7]):
        out=LO.run(ri,w,R,caps_int=caps,rhos_int=rhos,features=feat,nmark=301,nlag=600,fine=(1001,1000),subbox=(lo,hi))
        s=I.slack(w,out['leaf'],roots,theta,box,k) if out['fine']>0 else None
        rec.update(word=w,leaf=out['leaf'],features=feat,exact_slack=s,coarse=out['coarse'],fine=out['fine'])
        save();print('cell',i,j,'features',feat,'coarse',out['coarse'],'fine',out['fine'],'exact slack',s,'elapsed',time.time()-t0,flush=True)
        if s: break
