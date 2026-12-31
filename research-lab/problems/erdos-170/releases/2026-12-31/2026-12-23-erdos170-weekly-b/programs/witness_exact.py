"""Exact-price version of the all-ones separator problem (two-moment cell): the theta term is charged the true
|C| D sqrt(sigma(law)), not a tangent.  Cutting planes over explicit laws: master LP over coefficients with one
row per generated (mark, law); oracle = exact worst law per mark (convex 1-D search over sigma, LP inside).
If the master optimum is 0, its dual is a witness pi over (mark, law) pairs that defeats family (17) itself."""
import sys,json,time,numpy as np, mpmath as mp
import scipy.sparse as sp
from scipy.optimize import linprog
sys.path.insert(0,'/home/claude/w23/programs')
import lawlp as LP, cert as CT
from run_cert import featset
def run(R_s,n,spec,nx=121,shrink=1e-7,iters=40,errscale=1.0):
    R=eval(R_s)
    rows=LP.load('/home/claude/src/hexagon/v2src/anc/data.json'); r=rows[53]
    t=LP.grid(450); lo=r['lo']+shrink; hi=r['hi']-shrink
    orc=LP.Oracle(t,lo,hi,R)
    wins=CT.prepare_windows(orc,t,R,r['wins'][:n],ndir=24)
    n=next((j for j,w in enumerate(wins) if w is None),len(wins)); wins=wins[:n]
    feats=featset(spec,n); word='1'*n
    for w in wins: w['eta']*=errscale; w['b2']*=errscale
    S=CT.Sep(orc,t,R,wins,word,r['k'],feats,0.62,np.linspace(0,1,nx),featmode='poly',chord_smax='none')
    nt=S.nt; D=S.D; nv=S.nv; K=S.K
    star=np.zeros(nt); star[-1]=1
    smax=orc.sup(star)[0]
    A0,b0=orc.A.copy(),orc.b.copy()
    def lpmin(w,s):
        orc.A=np.vstack([A0,star,-star]); orc.b=np.r_[b0,s+1e-12,-(s-1e-12)]
        v,nu=orc.sup(-w); orc.A,orc.b=A0,b0
        return (None,None) if v is None else (-v,nu)
    def oracle(w,sC):
        """min over laws of w.nu - sC*D*sqrt(sigma): golden section over sigma (convex)"""
        f=lambda s:(lambda v:(1e9,None) if v[0] is None else (v[0]-sC*D*np.sqrt(s),v[1]))(lpmin(w,s))
        a,b=0.0,smax; g=(np.sqrt(5)-1)/2
        c=b-g*(b-a); d=a+g*(b-a); fc=f(c); fd=f(d); best=min([f(a),f(b),fc,fd],key=lambda v:v[0])
        for _ in range(16):
            if fc[0]<fd[0]: b,d,fd=d,c,fc; c=b-g*(b-a); fc=f(c); cand=fc
            else: a,c,fc=c,d,fd; d=a+g*(b-a); fd=f(d); cand=fd
            if cand[0]<best[0]: best=cand
        return best
    gen=[]                                        # (mark index, law vector)
    for i in range(nx):                           # start: one law per mark (centre-ish vertex)
        v,nu=orc.sup(np.zeros(nt)); gen.append((i,nu.copy()))
    ang=np.linspace(0,2*np.pi,K,endpoint=False)
    nb=S.n+1+len(feats)*S.n
    NR=np.zeros((nb*K,nv+1))
    for b_ in range(nb):
        r0=b_*K; NR[r0:r0+K,3*b_]=np.cos(ang); NR[r0:r0+K,3*b_+1]=np.sin(ang); NR[r0:r0+K,3*b_+2]=-1
    bud=np.zeros((1,nv+1)); bud[0,2:S.nmain:3]=1
    bounds=[(None,None)]*(nv+1)
    for i in range(2,S.nmain,3): bounds[i]=(0,None)
    for i in range(S.nmain+2,nv,3): bounds[i]=(0,S.umax)
    bounds[nv]=(None,1.0)
    def lawrow(i,nu):
        sup=np.where(nu>1e-12)[0]
        row=(nu[sup][:,None]*S.rows(np.full(len(sup),i),sup)).sum(0)
        row[2]-=D*np.sqrt(nu[-1])
        return row
    M=[lawrow(i,nu) for i,nu in gen]
    t0=time.time()
    for it in range(iters):
        P=len(M); A=np.vstack([np.hstack([-np.array(M),np.ones((P,1))]),NR,bud]); b=np.r_[np.zeros(P+nb*K),1.0]
        c=np.zeros(nv+1); c[-1]=-1
        res=linprog(c,A_ub=sp.csr_matrix(A),b_ub=b,bounds=bounds,method='highs')
        z=res.x[:nv]; tau=res.x[-1]
        W=S.Wmat(z); sC=z[2]; worst=1e9; added=0
        for i in range(nx):
            val,nu=oracle(W[i],sC)
            worst=min(worst,val)
            if val<tau-1e-9: gen.append((i,nu.copy())); M.append(lawrow(i,nu)); added+=1
        print('  it %2d master %.4e  exact-price worst %.4e  added %d  rows %d (%.0fs)'%(it,tau,worst,added,P,time.time()-t0),flush=True)
        if tau<=1e-11 or added==0: break
    pi=np.maximum(-res.ineqlin.marginals[:P],0)
    return dict(tau=tau,worst=worst,pi=pi,gen=gen[:P],S=S,wins=wins,t=t,r=r,D=D,z=z)
if __name__=='__main__':
    R_s=sys.argv[1]; n=int(sys.argv[2]); spec=sys.argv[3]; es=float(sys.argv[4]) if len(sys.argv)>4 else 1.0
    out=run(R_s,n,spec,errscale=es)
    if es!=1.0: print('RESULT errscale %.2f: master optimum %.3e, exact-price worst %.3e'%(es,out['tau'],out['worst'])); sys.exit()
    print('RESULT exact-price model, R=%s, two-moment rect 53, all-ones n=%d, features %s: master optimum %.3e, exact-price worst %.3e'%(R_s,len(out['wins']),spec,out['tau'],out['worst']))
    if out['tau']<=1e-11:
        pi=out['pi']; pi=pi/pi.sum(); gen=out['gen']; S=out['S']; t=out['t']
        keep=[j for j in range(len(pi)) if pi[j]>1e-12]
        json.dump(dict(R=R_s,n=len(out['wins']),features=spec,pairs=[dict(x=float(S.x[gen[j][0]]),weight=float(pi[j]),law=[(float(t[k]) if k<len(t) else '*',float(v)) for k,v in enumerate(gen[j][1]) if v>1e-12]) for j in keep],
                       windows=[dict(w=[w['w'].real,w['w'].imag],b=[w['b'].real,w['b'].imag],a=w['a'],eta=w['eta'],h0=w['h0'],b2=w['b2']) for w in out['wins']],k=out['r']['k']),
                  open('/home/claude/w23/data/witness-exactprice-R%s-n%d-%s.json'%(R_s.replace('/','_'),len(out['wins']),spec),'w'))
        print('  witness saved: %d (mark, law) pairs on %d marks'%(len(keep),len(set(gen[j][0] for j in keep))))
