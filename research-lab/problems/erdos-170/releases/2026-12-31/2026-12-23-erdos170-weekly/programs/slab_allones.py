import sys,time,json,numpy as np
sys.path.insert(0,'/home/claude/w22/programs')
import lawlp as LP, recenter as RC, sepopt as SO
R=float(sys.argv[1]); om=float(sys.argv[2]); which=int(sys.argv[3]); n=int(sys.argv[4]); feats=[int(f) for f in sys.argv[5].split(',')] if len(sys.argv)>5 else [0,6,14]
rows=LP.load('/home/claude/src/hexagon/v2src/anc/data.json'); r=dict(rows[53])
ws=list(r['wins'])
while len(ws)<n:   # extrapolate deeper window centres (next zeros, spacing ~2pi); recentred below
    a_,b_=ws[-2],ws[-1]; nw=dict(b_); nw['w']=2*b_['w']-a_['w']; nw['b']=2*b_['b']-a_['b']; ws.append(nw)
r['wins']=ws
t=LP.grid(400); x=np.linspace(0,1,121)
orc=LP.Oracle(t,r['lo'],r['hi'],R)
h3=np.r_[LP.hom(om,t),0.]; hi3,_=orc.sup(h3); lo3=-orc.sup(-h3)[0]
cs=np.linspace(lo3,hi3,6)[1:-1]; dl=(hi3-lo3)/20; c=cs[which]
orc.A=np.vstack([orc.A,h3,-h3]); orc.b=np.r_[orc.b,c+dl,-(c-dl)]
wins=[]; caps=[]
for j,wd in enumerate(r['wins'][:n]):
    w,b=RC.recenter(wd,orc,t,R)
    beta,gam=LP.window_funcs(w,b,t,R)
    am,_=LP.supabs(orc,beta,24); gm,_=LP.supabs(orc,gam,24)
    pr=max(orc.sup(np.real(beta))[0],orc.sup(-np.real(beta))[0])
    res=LP.lemma3_min(am*1.02,gm*1.02,w,b,R)
    if not res: print('window',j,'FAILS Lemma 3 in slab'); sys.exit()
    wins.append(dict(w=w,b=b,a=am*1.02,g=gm*1.02,p0=pr*1.02,rho=res[0],r=res[1]))
r['wins']=wins
capd=[dict(a=q['a'],g=q['g'],p0=q['p0']) for q in wins]
wfs=[LP.window_full(q,R,cc) for q,cc in zip(wins,capd)]
print('R=%.5f omega3=%g slab %d (xi3 in [%.4f,%.4f]): all %d windows pass Lemma 3; deep caps'%(R,om,which,c-dl,c+dl,n),[round(q['a'],3) for q in wins[-4:]],flush=True)
word='1'*n
T=SO.build_terms(r,word,R,t,x,capd,wfs,0.62,r['k']); M=SO.Model(T,feats)
t0=time.time()
best=SO.optimise(M,orc,None,r['lo'],r['hi'],1.0,iters=40,verbose=True)
print('RESULT all-ones leaf n=%d feats %s: float margin %.4e (%.0fs)'%(n,feats,best[0],time.time()-t0),flush=True)
