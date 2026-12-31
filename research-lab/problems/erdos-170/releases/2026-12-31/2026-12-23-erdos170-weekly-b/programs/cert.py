"""Separator LP with rich law-adaptive features (float; proposes certificates, never proves them).

W(x,k) = sum_f A_f(x;z) L_f(k), lag functions L: 1, star, Re beta_l, Im beta_l (l=1..n).
Features: ('slack',0): Z = k*1_* - 1 ; ('m',l): Z = m_l ; ('im',l): Z = Im m_l   (l is 1-based).
Main norms: conservative polygon (s >= |c|).  Feature norms: rotated L1 (>= |u|, exact when aligned).
"""
import numpy as np, scipy.sparse as sp, time
from scipy.optimize import linprog
import lawlp as LP, recenter as RC
TH=LP.TH

def prepare_windows(orc,t,R,wins0,infl=1.02,recentre=True,ndir=24):
    """re-centre, caps by LP over the cell, minimal rho; returns list of dicts or None for failing windows"""
    out=[]
    for wd in wins0:
        w,b=(RC.recenter(wd,orc,t,R) if recentre else (wd['w'],wd['b']))
        beta,gam=LP.window_funcs(w,b,t,R)
        am,_=LP.supabs(orc,beta,ndir); gm,_=LP.supabs(orc,gam,ndir)
        pr=max(orc.sup(np.real(beta))[0],orc.sup(-np.real(beta))[0])
        a,g,p0=am*infl,gm*infl,pr*infl
        res=LP.lemma3_min(a,g,w,b,R)
        if not res: out.append(None); continue
        d=dict(w=w,b=b,a=a,g=g,p0=p0,rho=res[0],r=res[1])
        d.update(LP.window_full(d,R,dict(a=a,g=g,p0=p0)))
        out.append(d)
    return out

class Sep:
    def __init__(s,orc,t,R,wins,word,k_slack,feats,Y,x,K=16,umax=50.0,mode='outer',Kg=8,featmode='rot',chord_smax=None):
        s.mode=mode; s.Kg=Kg; s.phim={}; s.featmode=featmode; s.chord_smax=chord_smax
        s.orc=orc; s.t=t; s.R=R; s.wins=wins; s.word=word; s.n=n=len(word); s.k=k_slack
        s.feats=list(feats); s.Y=Y; s.x=x; s.K=K; s.umax=umax
        delta,D=LP.consts(R); s.D=D
        nt=len(t)+1; s.nt=nt
        star=np.zeros(nt); star[-1]=1
        betas=[LP.window_funcs(w['w'],w['b'],t,R)[0] for w in wins[:n]]
        s.L=np.vstack([np.ones(nt),star]+[f(bj) for bj in betas for f in (np.real,np.imag)])   # (2+2n) x nt
        s.phi={}                                    # rotation angles of feature coefficients
        s._marks(x)
    def fRe(s,l): return 2+2*(l-1)
    def fIm(s,l): return 3+2*(l-1)
    def _marks(s,x):
        s.x=x; n=s.n
        MT=[LP.mark_terms(w,w,x,s.word[j]) for j,w in enumerate(s.wins[:n])]
        s.F=np.array([m[0] for m in MT]); s.q=np.array([m[1] for m in MT]); s.e=np.array([m[2] for m in MT])
        s.A=s.e+np.array([w['a'] for w in s.wins[:n]])[:,None]*np.abs(s.q)
        s._build()
    def _build(s):
        """variables: terms (f, xfunc). X[tt][v,x], Fi[tt][v]"""
        n=s.n; x=s.x; nx=len(x); names=[]; T0=[];T1=[];T2=[];F1=[];F2=[]
        Z=np.zeros(nx)
        if s.chord_smax=='none': pc=np.zeros(nx); ps=np.zeros(nx)      # price added by the caller
        elif s.chord_smax is None: pc=s.D*s.Y/2*np.ones(nx); ps=s.D/(2*s.Y)*np.ones(nx)
        else: pc=np.zeros(nx); ps=s.D/np.sqrt(s.chord_smax)*np.ones(nx)   # chord: D*sigma/sqrt(smax) <= D*sqrt(sigma)
        def add(name,c0,t1=None,t2=None):
            names.append(name); T0.append(c0)
            if t1 is None: T1.append(Z); F1.append(0)
            else: T1.append(t1[1]); F1.append(t1[0])
            if t2 is None: T2.append(Z); F2.append(0)
            else: T2.append(t2[1]); F2.append(t2[0])
        if s.mode=='outer':
            add(('C','re'),np.cos(TH*x)); add(('C','im'),-np.sin(TH*x))
            add(('C','s'),-pc,(1,-ps))
            for j in range(n):
                l=j+1
                add(('c',l,'re'),s.F[j].real,(s.fRe(l),s.q[j].real),(s.fIm(l),-s.q[j].imag))
                add(('c',l,'im'),-s.F[j].imag,(s.fRe(l),-s.q[j].imag),(s.fIm(l),-s.q[j].real))
                add(('c',l,'s'),-s.e[j])
        else:
            for kk in range(s.Kg):
                g=np.exp(1j*(s.phim.get(0,0.0)+2*np.pi*kk/s.Kg))
                add(('C',kk),np.real(g*np.exp(1j*TH*x))-pc,(1,-ps))
            for j in range(n):
                l=j+1
                for kk in range(s.Kg):
                    g=np.exp(1j*(s.phim.get(l,0.0)+2*np.pi*kk/s.Kg))
                    add(('c',l,kk),np.real(g*s.F[j])-s.e[j],(s.fRe(l),np.real(g*s.q[j])),(s.fIm(l),-np.imag(g*s.q[j])))
        s.nmain=len(names)
        for (kind,l) in s.feats:
            d=1.0 if kind=='slack' else s.wins[l-1]['a']
            for j in range(n):
                if s.mode=='outer' and s.featmode=='poly':
                    for tag,rot in (('re',1),('im',1j)):
                        g=rot*s.F[j]
                        if kind=='slack': add(('u',kind,l,j,tag),-g.real,(1,s.k*g.real))
                        elif kind=='m':   add(('u',kind,l,j,tag),Z,(s.fRe(l),g.real),(s.fIm(l),-g.imag))
                        elif kind=='im':  add(('u',kind,l,j,tag),Z,(s.fIm(l),g.real))
                    add(('u',kind,l,j,'s'),-d*s.A[j])
                    continue
                ph=s.phi.get((kind,l,j),0.0)
                for tag,rot in (('a1',1),('a2',-1),('b1',1j),('b2',-1j)):
                    g=rot*np.exp(1j*ph)*s.F[j]
                    cost=-d*s.A[j]
                    if kind=='slack': add(('u',kind,l,j,tag),cost-g.real,(1,s.k*g.real))
                    elif kind=='m':   add(('u',kind,l,j,tag),cost,(s.fRe(l),g.real),(s.fIm(l),-g.imag))
                    elif kind=='im':  add(('u',kind,l,j,tag),cost,(s.fIm(l),g.real))
        s.names=names; s.nv=len(names)
        s.X0=np.array(T0); s.X1=np.array(T1); s.X2=np.array(T2); s.F1=np.array(F1); s.F2=np.array(F2)
        s.index={nm:i for i,nm in enumerate(names)}
    def rows(s,ip,kp):
        """coefficients (P x nv) of W at pairs (mark index, lag column)"""
        return s.X0[:,ip].T+s.X1[:,ip].T*s.L[s.F1][:,kp].T+s.X2[:,ip].T*s.L[s.F2][:,kp].T
    def Wmat(s,z,X0=None,X1=None,X2=None):
        X0=s.X0 if X0 is None else X0; X1=s.X1 if X1 is None else X1; X2=s.X2 if X2 is None else X2
        nf=s.L.shape[0]; nx=X0.shape[1]
        Acoef=np.zeros((nf,nx)); Acoef[0]=z@X0
        np.add.at(Acoef,s.F1,z[:,None]*X1); np.add.at(Acoef,s.F2,z[:,None]*X2)
        return Acoef.T@s.L
    def worst(s,W):
        vals=np.empty(W.shape[0]); sup=[]
        for i in range(W.shape[0]):
            v,nu=s.orc.sup(-W[i]); vals[i]=-v; sup.append(np.where(nu>1e-9)[0])
        return vals,sup
    def solve(s,iters=40,tol=1e-8,verbose=True,act=None,time_limit=600):
        nx=len(s.x); nt=s.nt; Aq,bq=s.orc.A,s.orc.b; nq=len(bq)
        if act is None: act=[set([nt-1]) for _ in range(nx)]
        nv=s.nv; N=nv+nq*nx+1; itau=N-1
        ang=np.linspace(0,2*np.pi,s.K,endpoint=False); sc=1/np.cos(np.pi/s.K)
        best=None; hist=[]
        for it in range(iters):
            ip=np.array([i for i in range(nx) for k in sorted(act[i])]); kp=np.array([k for i in range(nx) for k in sorted(act[i])])
            M=s.rows(ip,kp); P=len(ip)
            Dm=np.zeros((P,nq*nx))
            for m in range(nq): Dm[np.arange(P),nq*ip+m]=-(Aq[m,kp]-bq[m])
            A1=np.hstack([-M,Dm,np.ones((P,1))])
            if s.mode=='outer':
                nb=s.n+1+(len(s.feats)*s.n if s.featmode=='poly' else 0); NR=np.zeros((nb*s.K,N))
                for b_ in range(nb):
                    r0=b_*s.K; NR[r0:r0+s.K,3*b_]=np.cos(ang); NR[r0:r0+s.K,3*b_+1]=np.sin(ang); NR[r0:r0+s.K,3*b_+2]=-1
                bud=np.zeros((1,N)); bud[0,2:s.nmain:3]=1
                A=sp.csr_matrix(np.vstack([A1,NR,bud])); b=np.r_[np.zeros(P+nb*s.K),1.0]
            else:
                bud=np.zeros((1,N)); bud[0,:s.nmain]=1
                A=sp.csr_matrix(np.vstack([A1,bud])); b=np.r_[np.zeros(P),1.0]
            c=np.zeros(N); c[itau]=-1
            bounds=[(None,None)]*N
            if s.mode=='outer':
                for i in range(2,s.nmain,3): bounds[i]=(0,None)
            else:
                for i in range(s.nmain): bounds[i]=(0,None)
            if s.mode=='outer' and s.featmode=='poly':
                for i in range(s.nmain+2,nv,3): bounds[i]=(0,s.umax)
            else:
                for i in range(s.nmain,nv): bounds[i]=(0,s.umax)
            for i in range(nv,N-1): bounds[i]=(0,None)
            bounds[itau]=(None,1.0)
            t0=time.time()
            res=linprog(c,A_ub=A,b_ub=b,bounds=bounds,method='highs',options=dict(time_limit=time_limit))
            if res.status not in (0,): 
                if verbose: print('  LP status',res.status,res.message,flush=True)
                if res.x is None: return best
            z=res.x[:nv]; tau=res.x[itau]
            W=s.Wmat(z); vals,sup=s.worst(W); worst=vals.min(); added=0
            for i in range(nx):
                if vals[i]<tau-tol:
                    new=set(sup[i].tolist())-act[i]; act[i]|=new; added+=len(new)
            hist.append((tau,worst))
            if verbose: print('  it %2d master %.4e worst %.4e added %d rows %d (%.0fs)'%(it,tau,worst,added,P,time.time()-t0),flush=True)
            if best is None or worst>best['worst']:
                best=dict(worst=worst,z=z.copy(),tau=tau,act=[set(a) for a in act],duals=-res.ineqlin.marginals[:P].copy(),ip=ip,kp=kp,vals=vals)
            best['last']=dict(tau=tau,duals=-res.ineqlin.marginals[:P].copy(),ip=ip,kp=kp,z=z.copy(),normduals=-res.ineqlin.marginals[P:].copy(),P=P)
            if added==0: break
        best['hist']=hist
        return best
    def coefficients(s,z):
        """complex C, c_j and feature coefficients u[(kind,l)][j]"""
        if s.mode=='outer':
            C=complex(z[0],z[1]); c=[complex(z[3+3*j],z[4+3*j]) for j in range(s.n)]
        else:
            dirs=lambda b_:np.exp(1j*(s.phim.get(b_,0.0)+2*np.pi*np.arange(s.Kg)/s.Kg))
            C=complex(np.dot(z[:s.Kg],dirs(0))); c=[complex(np.dot(z[s.Kg*(j+1):s.Kg*(j+2)],dirs(j+1))) for j in range(s.n)]
        u={}
        for (kind,l) in s.feats:
            arr=[]
            for j in range(s.n):
                i=s.index[('u',kind,l,j,'a1')]; ph=s.phi.get((kind,l,j),0.0)
                arr.append(np.exp(1j*ph)*complex(z[i]-z[i+1],z[i+2]-z[i+3]))
            u[(kind,l)]=np.array(arr)
        return C,np.array(c),u
    def rotate(s,z):
        C,c,u=s.coefficients(z)
        for (kind,l),arr in u.items():
            for j,v in enumerate(arr):
                if abs(v)>1e-12: s.phi[(kind,l,j)]=float(np.angle(v))
        if abs(C)>1e-12: s.phim[0]=float(np.angle(C))
        for j,v in enumerate(c):
            if abs(v)>1e-12: s.phim[j+1]=float(np.angle(v))
        s.mode='gauge'
        s._build()
    def true_margin(s,C,c,u,xf,Y=None):
        """evaluate with exact Euclidean norms on a (fine) mark grid: returns min over marks of min over laws"""
        Y=s.Y if Y is None else Y; n=s.n
        MT=[LP.mark_terms(w,w,xf,s.word[j]) for j,w in enumerate(s.wins[:n])]
        F=np.array([m[0] for m in MT]); q=np.array([m[1] for m in MT]); e=np.array([m[2] for m in MT])
        Aj=e+np.array([w['a'] for w in s.wins[:n]])[:,None]*np.abs(q)
        nf=s.L.shape[0]; Ac=np.zeros((nf,len(xf)))
        Ac[0]=np.real(C*np.exp(1j*TH*xf))-abs(C)*s.D*Y/2; Ac[1]=-abs(C)*s.D/(2*Y)
        for j in range(n):
            l=j+1
            Ac[0]+=np.real(c[j]*F[j])-abs(c[j])*e[j]
            cq=c[j]*q[j]; Ac[s.fRe(l)]+=cq.real; Ac[s.fIm(l)]+=-cq.imag
        for (kind,l),arr in u.items():
            d=1.0 if kind=='slack' else s.wins[l-1]['a']
            for j,v in enumerate(arr):
                if v==0: continue
                g=v*F[j]; Ac[0]-=abs(v)*d*Aj[j]
                if kind=='slack': Ac[0]-=g.real; Ac[1]+=s.k*g.real
                elif kind=='m': Ac[s.fRe(l)]+=g.real; Ac[s.fIm(l)]-=g.imag
                else: Ac[s.fIm(l)]+=g.real
        W=Ac.T@s.L
        vals,sup=s.worst(W)
        return vals,sup,W

def solve_refined(S,xpool,rounds=8,tol_rel=0.03,verbose=True,maxadd=60,iters=40):
    """outer (optimistic) solve -> conservative gauge solves with rotation -> add violated pool marks -> repeat."""
    best=S.solve(verbose=False,iters=iters)
    if best is None or best['worst']<=0:
        if verbose: print('  bootstrap (optimistic polygon) margin %s -> no separator on the coarse grid'%(None if best is None else '%.3e'%best['worst']),flush=True)
        return best,None
    if verbose: print('  bootstrap (optimistic polygon) margin %.4e'%best['worst'],flush=True)
    final=None
    for rnd in range(rounds):
        for _ in range(2):
            S.rotate(best['z']); nb=S.solve(act=best['act'],verbose=False,iters=iters)
            if nb is None: break
            best=nb
        C,c,u=S.coefficients(best['z'])
        vals,sup,W=S.true_margin(C,c,u,xpool)
        m=vals.min()
        if verbose: print('  round %d: marks %d, coarse margin %.4e, pool margin (exact norms) %.4e'%(rnd,len(S.x),best['worst'],m),flush=True)
        final=dict(C=C,c=c,u=u,pool_margin=m,coarse=best['worst'],best=best)
        if best['worst']<=0: break
        thr=best['worst']*(1-tol_rel)
        bad=[i for i in range(len(xpool)) if vals[i]<thr and (i==0 or vals[i]<=vals[i-1]) and (i==len(xpool)-1 or vals[i]<=vals[i+1])]
        bad=sorted(bad,key=lambda i:vals[i])[:maxadd]
        if not bad: break
        old={float(xv):set(a) for xv,a in zip(S.x,best['act'])}
        for i in bad: old.setdefault(float(xpool[i]),set(sup[i].tolist())|{S.nt-1})
        xs=np.array(sorted(old)); act=[old[float(xv)] for xv in xs]
        S._marks(xs)
        nb=S.solve(act=act,verbose=False,iters=iters)
        if nb is None: break
        best=nb
    return best,final
