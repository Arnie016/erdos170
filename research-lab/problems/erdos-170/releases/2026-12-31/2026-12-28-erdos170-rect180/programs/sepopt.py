"""LP re-optimisation of a separator (17) for one prefix (float; discovery only).
Variables: C, c_j, u_{f,j} (f in features), norm slacks; per-mark dual slopes; maximise margin tau.
Constraint generation over (mark x, lag t). The result is only a proposal: the exact integer
verifier (authors' code at the new R) decides."""
import numpy as np, scipy.sparse as sp
from scipy.optimize import linprog
import lawlp as LP

def build_terms(rect,word,R,t,x,caps,wfs,Y,k):
    delta,D=LP.consts(R); n=len(word)
    wins=rect['wins'][:n]
    betas=np.array([LP.window_funcs(w['w'],w['b'],t,R)[0] for w in wins])   # n x nt (star last)
    MT=[LP.mark_terms(w,wf,x,word[j]) for j,(w,wf) in enumerate(zip(wins,wfs))]
    F=np.array([m[0] for m in MT]); q=np.array([m[1] for m in MT]); e=np.array([m[2] for m in MT])
    A=e+np.array([c['a'] for c in caps[:n]])[:,None]*np.abs(q)
    return dict(betas=betas,F=F,q=q,e=e,A=A,D=D,Y=Y,k=k,n=n,x=x,t=t,caps=caps)

class Model:
    def __init__(s,T,features,K=24):
        s.T=T; s.feat=features; n=T['n']
        # variable layout
        idx=0; s.v={}
        def add(name,cnt=1):
            nonlocal idx; s.v[name]=(idx,idx+cnt); idx+=cnt
        add('C',2); add('sC')
        for j in range(n): add(('c',j),2); add(('sc',j))
        for f in features:
            for j in range(n): add(('u',f,j),2); add(('su',f,j))
        add('tau')
        s.nv=idx; s.K=K
        s.nx=len(T['x'])
    def row(s,ix,it):
        """coefficient row (dense over coefficient vars) of W_x(t)."""
        T=s.T; r=np.zeros(s.nv); x=T['x'][ix]; star=(it==len(T['t']))
        th=LP.TH
        a,b=s.v['C']; r[a]=np.cos(th*x); r[a+1]=-np.sin(th*x)
        r[s.v['sC'][0]]=-T['D']*(T['Y']/2+(1/(2*T['Y']) if star else 0))
        for j in range(T['n']):
            Fj=T['F'][j,ix]; qb=T['q'][j,ix]*T['betas'][j,it]
            a,_=s.v[('c',j)]; r[a]=Fj.real+qb.real; r[a+1]=-Fj.imag-qb.imag
            r[s.v[('sc',j)][0]]=-T['e'][j,ix]
            for f in s.feat:
                a,_=s.v[('u',f,j)]
                if f==0:
                    Z=(T['k'] if star else 0)-1.0
                    r[a]=Fj.real*Z; r[a+1]=-Fj.imag*Z; d=1.0
                else:
                    pb=Fj*T['betas'][f-1,it]
                    r[a]=pb.real; r[a+1]=-pb.imag; d=T['caps'][f-1]['a']
                r[s.v[('su',f,j)][0]]=-T['A'][j,ix]*d
        return r
    def W(s,z):
        """full W matrix for coefficient vector z (vectorised)."""
        T=s.T; x=T['x']; th=LP.TH; nt=len(T['t'])+1
        star=np.zeros(nt); star[-1]=1
        Cr,Ci=z[s.v['C'][0]:s.v['C'][1]]; C=Cr+1j*Ci
        W=np.real(C*np.exp(1j*th*x))[:,None]-z[s.v['sC'][0]]*T['D']*(T['Y']/2+star[None,:]/(2*T['Y']))
        for j in range(T['n']):
            a,_=s.v[('c',j)]; c=z[a]+1j*z[a+1]
            W=W+np.real(c*T['F'][j])[:,None]+np.real((c*T['q'][j])[:,None]*T['betas'][j][None,:])-z[s.v[('sc',j)][0]]*T['e'][j][:,None]
            for f in s.feat:
                a,_=s.v[('u',f,j)]; u=z[a]+1j*z[a+1]
                if f==0:
                    Z=T['k']*star-1; W=W+np.real(u*T['F'][j])[:,None]*Z[None,:]; d=1.0
                else:
                    W=W+np.real((u*T['F'][j])[:,None]*T['betas'][f-1][None,:]); d=T['caps'][f-1]['a']
                W=W-z[s.v[('su',f,j)][0]]*T['A'][j][:,None]*d
        return W

def optimise(model,orc,H,lo,hi,budget,iters=25,tol=1e-7,z0=None,verbose=True):
    T=model.T; nx=model.nx; nt=len(T['t'])+1
    Aq,bq=orc.A,orc.b; nq=len(bq)
    act=[set([nt-1]) for _ in range(nx)]
    if z0 is not None:
        W0=model.W(z0)
        for i in range(nx):
            v,nu=orc.sup(-W0[i]); act[i]|=set(np.where(nu>1e-9)[0].tolist())
    # dual slope vars per x: lp,lm (2 each) -> 4 per x
    nd=nq*nx; N=model.nv+nd
    best=None
    for it in range(iters):
        rows=[];cols=[];vals=[];b=[]; r_i=0
        for i in range(nx):
            for k in sorted(act[i]):
                r=model.row(i,k)
                # -(W + lp.(h-u) - lm.(h-l)) + tau <= 0
                nz=np.nonzero(r)[0]
                rows+= [r_i]*len(nz); cols+=nz.tolist(); vals+=(-r[nz]).tolist()
                base=model.nv+nq*i
                for m in range(nq):
                    rows.append(r_i); cols.append(base+m); vals.append(-(Aq[m,k]-bq[m]))
                rows.append(r_i); cols.append(model.v['tau'][0]); vals.append(1.0)
                b.append(0.0); r_i+=1
        # norm polygon constraints: |c| <= s  (outer: s >= <e_k, c>)
        ang=np.linspace(0,2*np.pi,model.K,endpoint=False)
        def normrows(cslice,sidx):
            nonlocal r_i
            for a_ in ang:
                rows.extend([r_i,r_i,r_i]); cols.extend([cslice,cslice+1,sidx]); vals.extend([np.cos(a_),np.sin(a_),-1.0]); b.append(0.0); r_i+=1
        normrows(model.v['C'][0],model.v['sC'][0])
        for j in range(T['n']):
            normrows(model.v[('c',j)][0],model.v[('sc',j)][0])
            for f in model.feat: normrows(model.v[('u',f,j)][0],model.v[('su',f,j)][0])
        # budget: sum of norm slacks <= budget
        sidx=[model.v['sC'][0]]+[model.v[('sc',j)][0] for j in range(T['n'])]+[model.v[('su',f,j)][0] for f in model.feat for j in range(T['n'])]
        rows.extend([r_i]*len(sidx)); cols.extend(sidx); vals.extend([1.0]*len(sidx)); b.append(budget); r_i+=1
        A=sp.csr_matrix((vals,(rows,cols)),shape=(r_i,N))
        c=np.zeros(N); c[model.v['tau'][0]]=-1
        bounds=[(None,None)]*N
        for name,(a_,b_) in model.v.items():
            if (isinstance(name,str) and name=='sC') or (isinstance(name,tuple) and name[0] in ('sc','su')):
                bounds[a_]=(0,None)
        for i in range(nd): bounds[model.nv+i]=(0,None)
        bounds[model.v['tau'][0]]=(None,1.0)
        res=linprog(c,A_ub=A,b_ub=np.array(b),bounds=bounds,method='highs')
        if res.status!=0: print('LP status',res.status,res.message); return best
        z=res.x[:model.nv]; tau=z[model.v['tau'][0]]
        Wf=model.W(z); worst=np.inf; added=0
        for i in range(nx):
            v,nu=orc.sup(-Wf[i]); val=-v
            worst=min(worst,val)
            if val<tau-tol:
                new=set(np.where(nu>1e-9)[0].tolist())-act[i]
                act[i]|=new; added+=len(new)
        if verbose: print('  iter %2d master tau=%.4e  true worst=%.4e  added %d rows=%d'%(it,tau,worst,added,r_i),flush=True)
        if best is None or worst>best[0]: best=(worst,z.copy())
        if added==0: break
    return best
