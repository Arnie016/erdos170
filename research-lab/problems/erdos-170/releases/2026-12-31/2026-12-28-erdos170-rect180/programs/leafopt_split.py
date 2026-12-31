"""Optimise one leaf's separator at R (float LP), check on a fine grid, integerise, and test it with the
authors' exact integer branch() at the same R (HEX_R env).  Returns integer slack."""
from pathlib import Path
import sys,os,json,time,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import lawlp as LP, sepopt as SO, int_slack as I
import rules as m
S=10**9
def leaf_to_z(M,leaf,n):
    z=np.zeros(M.nv); cs=leaf[0]
    z[M.v['C'][0]]=cs[-1][0]/S; z[M.v['C'][0]+1]=cs[-1][1]/S; z[M.v['sC'][0]]=abs(complex(*cs[-1]))/S
    for j in range(n):
        a,_=M.v[('c',j)]; z[a]=cs[j][0]/S; z[a+1]=cs[j][1]/S; z[M.v[('sc',j)][0]]=abs(complex(*cs[j]))/S
    for f,co in leaf[2]:
        if f not in M.feat: continue
        for j,cc in enumerate(co):
            a,_=M.v[('u',f,j)]; z[a]=cc[0]/S; z[a+1]=cc[1]/S; z[M.v[('su',f,j)][0]]=abs(complex(*cc))/S
    return z
def z_to_leaf(M,z,n,Y,mu0,scale=1.0):
    g=lambda a: [int(round(z[a]*S*scale)),int(round(z[a+1]*S*scale))]
    cs=[g(M.v[('c',j)][0]) for j in range(n)]+[g(M.v['C'][0])]
    adj=[]
    for f in M.feat:
        co=[g(M.v[('u',f,j)][0]) for j in range(n)]
        while co and co[-1]==[0,0]: co.pop()
        if co: adj.append([f,co])
    return [cs,int(round(Y*S)),adj,mu0]
def run(rect_i,word,R,caps_int=None,rhos_int=None,features=None,nmark=241,nlag=500,fine=(1201,1200),budget=None,verbose=False,Yover=None,subbox=None):
    rows=LP.load(str(Path(__file__).resolve().parent.parent/'data/original-data.json')); r=rows[rect_i]
    raw=I.load(rect_i)
    n=len(word); leaf=r['tree'].get(word)
    # caps (float) from integer caps if given
    wins=[dict(w) for w in r['wins']]
    if caps_int:
        for w,cp in zip(wins,caps_int):
            if cp: w['a'],w['g'],w['p0']=cp[0]/S,cp[1]/S,cp[2]/S
    if rhos_int:
        for w,rr in zip(wins,rhos_int):
            if rr: w['rho'],w['r']=rr[0]/S,rr[1]/S
    r=dict(r); r['wins']=wins
    if subbox is not None: r['lo'],r['hi']=np.asarray(subbox[0])/S,np.asarray(subbox[1])/S
    caps=[dict(a=q['a'],g=q['g'],p0=q['p0']) for q in wins]
    wfs=[LP.window_full(q,R,c) for q,c in zip(wins[:n],caps)]
    Y=(leaf[1]/S if leaf else 0.6) if Yover is None else Yover
    feats=features if features is not None else (sorted(set(i for i,_ in leaf[2])) if leaf else [])
    t=LP.grid(nlag); x=np.linspace(0,1,nmark)
    orc=LP.Oracle(t,r['lo'],r['hi'],R); H=np.vstack([LP.hom(25,t),LP.hom(57,t)])
    T=SO.build_terms(r,word,R,t,x,caps,wfs,Y,r['k']); M=SO.Model(T,feats)
    z0=leaf_to_z(M,leaf,n) if leaf else None
    if budget is None: budget=1.0
    best=SO.optimise(M,orc,H,r['lo'],r['hi'],budget,iters=40,z0=z0,verbose=verbose)
    z=best[1]
    # fine check
    tf=LP.grid(fine[1]); xf=np.linspace(0,1,fine[0])
    orcf=LP.Oracle(tf,r['lo'],r['hi'],R)
    Tf=SO.build_terms(r,word,R,tf,xf,caps,wfs,Y,r['k']); Mf=SO.Model(Tf,feats)
    Wf=Mf.W(z); fine_m=min(-orcf.sup(-Wf[i])[0] for i in range(len(xf)))
    return dict(coarse=best[0],fine=fine_m,leaf=z_to_leaf(M,z,n,Y,1),M=M,z=z)
