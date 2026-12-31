"""Warm-started HiGHS versions of lawlp.Oracle.sup, cert.Sep.solve and the slope proposer in boxk.BoxK.pos.
Same linear programs, float proposals only: the exact integer acceptance test in BoxK is unchanged."""
import numpy as np, scipy.sparse as sp, time, highspy
import lawlp as LP, cert as CT
INF=highspy.kHighsInf
def _quiet():
    h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); return h
def _addrows(h,A,ub):
    A=sp.csr_matrix(A); m=A.shape[0]
    h.addRows(m,np.full(m,-INF),np.asarray(ub,float),A.nnz,A.indptr[:-1].astype(np.int32),A.indices.astype(np.int32),A.data.astype(float))
def sup(s,f):
    if getattr(s,'_key',None)!=(id(s.A),id(s.b)):
        h=_quiet(); n=s.n; h.addVars(n,np.zeros(n),np.full(n,INF)); _addrows(h,s.A,s.b)
        h.addRows(1,np.ones(1),np.ones(1),n,np.zeros(1,np.int32),np.arange(n,dtype=np.int32),np.ones(n))
        h.setOptionValue('presolve','off'); h.setOptionValue('simplex_strategy',4)
        s._h=h; s._key=(id(s.A),id(s.b)); s._ix=np.arange(n,dtype=np.int32)
    h=s._h; h.changeColsCost(s.n,s._ix,-np.asarray(f,float)); h.run()
    if h.getModelStatus()!=highspy.HighsModelStatus.kOptimal: return None,None
    return -h.getInfo().objective_function_value,np.array(h.getSolution().col_value)
STAT={}
def _run(h,ipm_first=False):
    """Warm simplex with a time limit. It can stall on a degenerate master LP, so interior point with crossover
    and then a cold simplex are tried in turn. Any of them only proposes; the caller still tests the status."""
    ok=highspy.HighsModelStatus.kOptimal
    plans=[('simplex',45,False),('ipm',240,True),('simplex',240,True)]
    if ipm_first: plans=plans[1:]
    for solver,limit,cold in plans:
        if cold: h.clearSolver()
        h.setOptionValue('time_limit',float(h.getRunTime()+limit)); h.setOptionValue('solver',solver); h.run()
        if h.getModelStatus()==ok: break
        print('  master LP: %s gave %s, next method'%(solver,h.getModelStatus()),flush=True)
    h.setOptionValue('solver','simplex')
def solve(s,iters=40,tol=1e-8,verbose=True,act=None,time_limit=600,first='simplex'):
    nx=len(s.x); nt=s.nt; Aq,bq=s.orc.A,s.orc.b; nq=len(bq)
    act=[set([nt-1]) for _ in range(nx)] if act is None else [set(a) for a in act]
    nv=s.nv; N=nv+nq*nx+1; itau=N-1
    lo=np.zeros(N); up=np.full(N,INF); lo[itau]=-INF; up[itau]=1.0
    if s.mode=='outer':
        assert s.featmode!='poly'
        lo[:s.nmain]=-INF; lo[2:s.nmain:3]=0
    up[s.nmain:nv]=s.umax
    h=_quiet(); h.addVars(N,lo,up); h.changeColCost(itau,-1.0)
    bud=np.zeros((1,N))
    if s.mode=='outer':
        ang=np.linspace(0,2*np.pi,s.K,endpoint=False); nb=s.n+1; NR=np.zeros((nb*s.K,N))
        for b in range(nb):
            r=slice(b*s.K,(b+1)*s.K); NR[r,3*b]=np.cos(ang); NR[r,3*b+1]=np.sin(ang); NR[r,3*b+2]=-1
        _addrows(h,NR,np.zeros(nb*s.K)); bud[0,2:s.nmain:3]=1
    else: bud[0,:s.nmain]=1
    _addrows(h,bud,[1.0])
    def cuts(ip,kp):
        P=len(ip); M=s.rows(ip,kp); rr=np.repeat(np.arange(P),nq); cc=(nv+nq*ip[:,None]+np.arange(nq)).ravel()
        D=sp.csr_matrix((-(Aq[:,kp]-bq[:,None]).T.ravel(),(rr,cc)),shape=(P,N)); T=sp.csr_matrix((np.ones(P),(np.arange(P),np.full(P,itau))),shape=(P,N))
        _addrows(h,sp.hstack([sp.csr_matrix(-M),sp.csr_matrix((P,N-nv))]).tocsr()+D+T,np.zeros(P))
    ip=np.array([i for i in range(nx) for k in sorted(act[i])]); kp=np.array([k for i in range(nx) for k in sorted(act[i])]); cuts(ip,kp)
    best=None; T0=time.time()
    for it in range(iters):
        t0=time.time()
        _run(h,first=='ipm' and it==0); t1=time.time()
        if h.getModelStatus()!=highspy.HighsModelStatus.kOptimal:
            if verbose: print('  master status',h.getModelStatus(),flush=True)
            return best
        sol=np.array(h.getSolution().col_value); z=sol[:nv]; tau=sol[itau]
        Wm=s.Wmat(z); vals,supp=s.worst(Wm); worst=vals.min(); ni=[];nk=[]
        for i in range(nx):
            if vals[i]<tau-tol:
                for k in sorted(set(supp[i].tolist())-act[i]): ni.append(i); nk.append(k)
                act[i]|=set(supp[i].tolist())
        if verbose: print('  it %2d master %.4e worst %.4e added %d (lp %.1fs price %.1fs)'%(it,tau,worst,len(ni),t1-t0,time.time()-t1),flush=True)
        if best is None or worst>best['worst']: best=dict(worst=worst,z=z.copy(),tau=tau,act=[set(a) for a in act],vals=vals)
        if not ni: break
        cuts(np.array(ni),np.array(nk))
    return best
def pos(s,Y):
    """boxk.BoxK.pos with a warm-started proposer. Acceptance is still the exact integer test s._test."""
    from dual import HALF
    from balls import check
    check(Y.b<HALF,'majorant')
    p=Y.a+s.bias; s.queries+=1; s.steps+=1
    if s._test(Y,p,s.guess): return True
    blob=p.to_bytes(s.n*s.nb,'little')
    v=np.array([float(int.from_bytes(blob[s.nb*k:s.nb*(k+1)],'little')-(HALF-1)) for k in range(s.n)])
    sv=float(np.abs(v).max()) or 1.0
    s.lps+=1
    if getattr(s,'_h',None) is None:
        h=_quiet(); m=2*s.K+1; h.addVars(m,np.r_[np.zeros(m-1),-INF],np.r_[np.full(m-1,INF),1.0]); h.changeColCost(m-1,-1.0)
        _addrows(h,s.Alp,np.zeros(s.n)); h.setOptionValue('presolve','off'); s._h=h; s._ri=np.arange(s.n,dtype=np.int32); s._lo=np.full(s.n,-INF)
    h=s._h; h.changeRowsBounds(s.n,s._ri,s._lo,v/sv); h.run()
    if h.getModelStatus()!=highspy.HighsModelStatus.kOptimal: h.clearSolver(); h.run()
    if h.getModelStatus()!=highspy.HighsModelStatus.kOptimal: return False
    x=np.array(h.getSolution().col_value)
    if x[-1]<=0: return False
    lam=x[:s.K]-x[s.K:2*s.K]
    for shrink in (1.0,0.999999,1.000001):
        c=tuple(int(round(float(l_)*shrink*sv/1e9)) for l_ in lam); s.steps+=1
        if s._test(Y,p,c): s.guess=c; return True
    return False
def install():
    import boxk
    LP.Oracle.sup=sup; CT.Sep.solve=solve; boxk.BoxK.pos=pos
