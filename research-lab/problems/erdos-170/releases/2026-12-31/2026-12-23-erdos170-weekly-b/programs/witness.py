"""Primal (dual-LP) witness for a failed all-ones separator, with an independent high-precision re-evaluation.

Model: cell of laws (rectangle 53, two moments), windows with LP caps, error terms as in the paper (Lemma 3/4),
separator family (17) with the given feature set.  If the LP optimum is 0 there is a probability pi on pairs
(mark x_i, lag column t_k) such that  (a) for each mark the conditional lag law lies in the cell, and
(b) for every coefficient block  |sum pi * Gamma_block| <= sum pi * cost_block.
Then for ANY coefficients  sum pi W <= 0, so min over (x, law) of W is <= 0: no separator of this family exists.
The re-evaluation below recomputes (a),(b) from scratch in mpmath (50 digits) at the witness support."""
import sys,json,time,numpy as np, mpmath as mp
sys.path.insert(0,'/home/claude/w23/programs')
import lawlp as LP, cert as CT
from run_cert import featset
mp.mp.dps=50
TH=mp.mpf('4.478'); SH=mp.mpf('0.895'); Lmax=mp.mpf('1.002')
def mpc(z): return mp.mpc(float(z.real),float(z.imag))
def run(R_s,n,spec,nx=161,shrink=1e-7):
    R=eval(R_s); Rm=mp.mpf(R_s.split('/')[0])/mp.mpf(R_s.split('/')[1])
    rows=LP.load('/home/claude/src/hexagon/v2src/anc/data.json'); r=rows[53]
    t=LP.grid(450)
    lo=r['lo']+shrink; hi=r['hi']-shrink                     # witness laws strictly inside the true cell
    orc=LP.Oracle(t,lo,hi,R)
    wins=CT.prepare_windows(orc,t,R,r['wins'][:n],ndir=24)
    nv=next((j for j,w in enumerate(wins) if w is None),len(wins)); n=nv; wins=wins[:n]
    feats=featset(spec,n); word='1'*n; Y=0.62
    star=np.r_[np.zeros(len(t)),1.0]; smax=LP.Oracle(t,r['lo'],r['hi'],R).sup(star)[0]+1e-6
    S=CT.Sep(orc,t,R,wins,word,r['k'],feats,Y,np.linspace(0,1,nx),featmode='poly')
    nt=S.nt
    best=S.solve(verbose=False); last=best['last']
    print('R=%s rect53 two-moment cell, all-ones n=%d, features %s (%d); sup sigma over the cell = %.5f'%(R_s,n,spec,len(feats),smax-1e-6))
    print('  LP optimum with tangent Y=%.2f for the sqrt(sigma) price and optimistic polygon norms = %.3e'%(Y,last['tau']),flush=True)
    if last['tau']>1e-9: print('  separator exists in the float model; no witness'); return None
    pi=np.maximum(last['duals'],0); ip=last['ip']; kp=last['kp']
    keep=pi>1e-13; pi=pi[keep]; ip=ip[keep]; kp=kp[keep]; pi=pi/pi.sum()
    xs=S.x[ip]; Ym=mp.mpf(Y)
    # ---------- high-precision re-evaluation ----------
    delta=Rm-2+2*mp.sin(TH)/TH; kap=1-TH**2/6000000; D=mp.sqrt(delta/Rm)/kap
    def Bz(z): return Rm-2+2*mp.sin(z)/z
    def U(z,tt): return delta*(1-mp.cos(z*tt))/(1-mp.cos(TH*tt))
    Wm=[dict(w=mpc(w['w']),b=mpc(w['b']),a=mp.mpf(w['a']),eta=mp.mpf(w['eta']),h0=mp.mpf(w['h0']),b2=mp.mpf(w['b2'])) for w in wins]
    def beta(j,k):
        w=Wm[j]
        return (-Bz(w['w'])/w['b']) if k==nt-1 else (U(w['w'],mp.mpf(float(t[k])))-Bz(w['w']))/w['b']
    def marks(j,x):
        w=Wm[j]; y=x-SH                                       # all-ones: bit 1
        f=mp.exp(-1j*y*w['w']); q=-1j*y*f; T2=y*(1-y)*f/2
        F=f-w['h0']*T2; e=w['eta']*abs(q)+w['b2']*abs(T2); A=e+w['a']*abs(q)
        return F,q,e,A
    pim=[mp.mpf(float(v)) for v in pi]
    blocks={}
    def acc(name,Gam,cost,wgt):
        a,c=blocks.get(name,(mp.mpc(0),mp.mpf(0))); blocks[name]=(a+wgt*Gam,c+wgt*cost)
    kk=r['k']
    cache_m={}; cache_b={}
    for pv,xi,k in zip(pim,xs,kp):
        x=mp.mpf(float(xi)); star=(k==nt-1)
        acc('C',mp.exp(1j*TH*x),D*(Ym/2+(1/(2*Ym) if star else 0)),pv)
        for j in range(n):
            if (j,float(xi)) not in cache_m: cache_m[(j,float(xi))]=marks(j,x)
            if (j,int(k)) not in cache_b: cache_b[(j,int(k))]=beta(j,int(k))
        for j in range(n):
            F,q,e,A=cache_m[(j,float(xi))]
            acc(('c',j+1),F+q*cache_b[(j,int(k))],e,pv)
            for (kind,l) in feats:
                if kind=='slack': acc(('u',kind,l,j+1),F*((kk if star else 0)-1),A,pv)
                elif kind=='m':   acc(('u',kind,l,j+1),F*cache_b[(l-1,int(k))],Wm[l-1]['a']*A,pv)
                else:             acc(('u',kind,l,j+1),F*mp.im(cache_b[(l-1,int(k))]),Wm[l-1]['a']*A,pv)
    worst=max((abs(a)-c,name) for name,(a,c) in blocks.items())
    tight=sorted(((abs(a)-c)/max(c,mp.mpf(10)**-30),name) for name,(a,c) in blocks.items())[-6:]
    # (a) cell membership of conditional laws, true cell (not shrunk), in high precision
    h=lambda om,tt:(TH/om)**2*(1-mp.cos(om*tt))/(1-mp.cos(TH*tt))
    viol=mp.mpf(-1); marksum={}
    for pv,xi,k in zip(pim,xs,kp):
        d=marksum.setdefault(float(xi),[mp.mpf(0),mp.mpf(0),mp.mpf(0),mp.mpf(0)])
        d[0]+=pv
        if k!=nt-1:
            tt=mp.mpf(float(t[k])); d[1]+=pv*h(25,tt); d[2]+=pv*h(57,tt)
        else: d[3]+=pv
    for xv,(w0,s1,s2,sg) in marksum.items():
        m1=s1/w0; m2=s2/w0
        viol=max(viol,mp.mpf(float(r['lo'][0]))-m1,m1-mp.mpf(float(r['hi'][0])),mp.mpf(float(r['lo'][1]))-m2,m2-mp.mpf(float(r['hi'][1])))
    AC=mp.fsum([pv*mp.exp(1j*TH*mp.mpf(float(xi))) for pv,xi in zip(pim,xs)])
    price=D*mp.fsum([w0*mp.sqrt(sg/w0) for xv,(w0,s1,s2,sg) in marksum.items()])
    print('  witness: %d support pairs on %d marks; total weight %s'%(len(pim),len(marksum),mp.nstr(mp.fsum(pim),15)))
    sbar=mp.fsum([sg for xv,(w0,s1,s2,sg) in marksum.items()])
    print('  theta block: |sum pi e^{i theta x}| = %s ; tangent price D(Y/2+sbar/(2Y)) = %s ; best common tangent D sqrt(sbar) = %s ; exact per-mark price D sum pi_i sqrt(sigma_i) = %s'%(mp.nstr(abs(AC),8),mp.nstr(D*(Ym/2+sbar/(2*Ym)),8),mp.nstr(D*mp.sqrt(sbar),8),mp.nstr(price,8)))
    print('  (b0) exact-price slack |A_C| - D sum pi_i sqrt(sigma_i) = %s  (<= 0 means the witness also defeats the exact price in (17))'%mp.nstr(abs(AC)-price,5))
    smx=max(float(sg/w0) for xv,(w0,s1,s2,sg) in marksum.items())
    print('  (a) conditional laws inside the true rectangle: max violation %s (negative = strictly inside); max sigma among them %.5f <= %.5f'%(mp.nstr(viol,5),smx,float(smax)))
    print('  (b) max over blocks of |sum pi Gamma| - sum pi cost = %s  at block %s'%(mp.nstr(worst[0],5),worst[1]))
    print('      => for every coefficient vector: min over (mark, law) of W <= %s * (sum of coefficient norms)'%mp.nstr(max(worst[0],0),5))
    print('  tightest blocks (relative slack):',[(mp.nstr(v,3),nm) for v,nm in tight])
    ms=sorted(marksum.items())
    print('  mark marginal (x: weight, sigma):',' '.join('%.3f:%.3f(%.2f)'%(xv,float(v[0]),float(v[3]/v[0])) for xv,v in ms if v[0]>0.004))
    # law variation across marks: support lags per mark
    lagsup={}
    for pv,xi,k in zip(pi,xs,kp):
        if k!=nt-1 and pv>1e-6: lagsup.setdefault(round(float(xi),4),[]).append((round(float(t[k]),4),round(float(pv),5)))
    ex=list(lagsup.items())
    print('  lag atoms of the conditional laws at 6 sample marks:',[ex[i] for i in np.linspace(0,len(ex)-1,6).astype(int)])
    out=dict(R=R_s,n=n,features=spec,lp_optimum=float(last['tau']),pairs=[(float(a),float(t[k]) if k!=nt-1 else '*',float(v)) for a,k,v in zip(xs,kp,pi)],
             windows=[dict(w=[w['w'].real,w['w'].imag],b=[w['b'].real,w['b'].imag],a=w['a'],eta=w['eta'],h0=w['h0'],b2=w['b2']) for w in wins],
             block_max=float(worst[0]),theta_exact_price_slack=float(abs(AC)-price),cell_violation=float(viol),Y=Y,k=kk)
    json.dump(out,open('/home/claude/w23/data/witness-R%s-n%d-%s.json'%(R_s.replace('/','_'),n,spec),'w'))
    return out
if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]),sys.argv[3])
