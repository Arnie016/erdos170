"""Float law oracle for the Castro Puertas v2 relaxation (discovery only, never a proof).

Law nu: probability on (0,L] u {*}; moments h25,h57 in a rectangle.
Optional extra VALID constraints (not used in the paper):
  C1 (atom of H at 0 is >= 0):     E_nu[ delta/d_theta(t) ; t in (0,L] ] <= R-2
  C2 (real positivity G(x)>=0):    E_nu[ U(x,t) ] <= B(x)  for chosen real x
"""
import json, numpy as np
from scipy.optimize import linprog

TH=4.478; L=1.002; SH=0.895
def consts(R):
    delta=R-2+2*np.sin(TH)/TH
    kap=1-TH**2/6e6
    D=np.sqrt(delta/R)/kap
    return delta,D
def B(z,R): return R-2+2*np.sin(z)/z
def Bp(z): return 2*np.cos(z)/z-2*np.sin(z)/z**2
def U(z,t,delta): return delta*(np.sin(z*t/2)/np.sin(TH*t/2))**2
def Up(z,t,delta): return delta*t*np.sin(z*t)/(2*np.sin(TH*t/2)**2)
def hom(om,t): return (TH/om)**2*(np.sin(om*t/2)/np.sin(TH*t/2))**2
def grid(n=3000):
    # dense near 0 and near L
    u=np.linspace(0,1,n+1)[1:]
    t=L*(0.5-0.5*np.cos(np.pi*u))
    return np.unique(np.concatenate([t,np.linspace(1e-4,L,n)]))

class Oracle:
    def __init__(s,t,lo,hi,R,c1=False,c2=()):
        s.t=t; s.R=R; s.delta,s.D=consts(R)
        H=np.vstack([hom(25,t),hom(57,t)])
        n=len(t)
        Hs=np.hstack([H,np.zeros((2,1))])           # star column last
        A=[ Hs[0], -Hs[0], Hs[1], -Hs[1]]
        b=[hi[0],-lo[0],hi[1],-lo[1]]
        if c1:
            A.append(np.r_[s.delta/(2*np.sin(TH*t/2)**2),0.]); b.append(R-2)
        for x in c2:
            A.append(np.r_[U(x,t,s.delta),0.]); b.append(B(x,R))
        s.A=np.array(A); s.b=np.array(b); s.n=n+1
    def sup(s,f):
        """max E_nu f over the class; f has length n+1 (star last)."""
        r=linprog(-f,A_ub=s.A,b_ub=s.b,A_eq=np.ones((1,s.n)),b_eq=[1.],bounds=(0,None),method='highs')
        if r.status!=0: return None,None
        return -r.fun,r.x
    def feasible(s):
        v,_=s.sup(np.zeros(s.n)); return v is not None

def window_funcs(w,b,t,R):
    delta,_=consts(R)
    beta=np.r_[(U(w,t,delta)-B(w,R))/b, -B(w,R)/b]
    gam=np.r_[1+(Up(w,t,delta)-Bp(w))/b, 1-Bp(w)/b]
    return beta,gam

def supabs(orc,f,ndir=48):
    best=0;arg=None
    for k in range(ndir):
        a=2*np.pi*k/ndir
        v,x=orc.sup(np.real(np.exp(-1j*a)*f))
        if v is None: return None,None
        if v>best: best,arg=v,x
    return best/np.cos(np.pi/ndir),arg   # upper estimate of sup|E f|

def load(path):
    rows=json.load(open(path))
    S=1e9
    out=[]
    for (T,l,u,W,k,tree) in rows:
        wins=[dict(w=p[0]/S+1j*p[1]/S,b=p[2]/S+1j*p[3]/S,a=p[4]/S,g=p[5]/S,p0=p[6]/S,rho=p[7]/S,r=p[8]/S) for p in W]
        out.append(dict(lo=np.array(l)/S,hi=np.array(u)/S,wins=wins,k=k,tree=tree))
    return out

def curvature(w,b,r,R):
    """Float port of the paper's bound (10): M = (M_B + M_U)/|b| on the v-disk radius r."""
    delta,_=consts(R)
    b0=w.imag-r; P=w.imag+r; Z=abs(w)-r
    MB=2*np.exp(-b0)/Z+(6+4/Z)*np.cosh(P)/Z**2
    g=[0.168,0.35,0.55,0.75,0.875,1.002]
    dd=lambda u: delta*u*u/(1-np.cos(TH*u))
    MU=dd(g[0])*(1+abs(w)+r)*np.cosh(P*g[0])
    for u,v in zip(g,g[1:]):
        outer=max(abs(1/u-1),abs(1/v-1))
        MU=max(MU,0.5*dd(v)*((1+1/u)*np.exp(-b0*u)+outer*np.exp(P*v)))
    return (MB+MU)/abs(b)

def lemma3_best(a,g,p0,w,b,R):
    """Search rho (and r just above -log(1-rho)) satisfying (11) with the paper's eta rule.
    Returns (ok, rho, eta, slack) where slack = rho - a - eta at the best rho."""
    best=(False,None,None,-1e9)
    for rho in np.linspace(a*1.0005,min(0.9,50*a+0.05),400):
        r=-np.log(1-rho)*1.000001+1e-12
        if r>=w.imag: break
        M=curvature(w,b,r,R); J=M/(1-rho)
        if g+J*rho>=1: continue
        eta=max(rho*g+M*(np.exp(r)-1-r), rho*g+J*rho*rho/2)
        sl=rho-a-eta
        if sl>best[3]: best=(sl>0,rho,eta,sl)
    return best

def window_full(wd,R,cap=None):
    """eta, quadratic centre h0, b2 for a window (paper's formulas, float)."""
    a=wd['a'] if cap is None else cap['a']; g=wd['g'] if cap is None else cap['g']
    p0=wd['p0'] if cap is None else cap['p0']; rho=wd['rho']; r=wd['r']
    M=curvature(wd['w'],wd['b'],r,R); J=M/(1-rho)
    eta=rho*g+M*(np.exp(r)-1-r)
    eta=max(eta,rho*g+J*rho*rho/2)
    ok=(a+eta<rho) and (g+J*rho<1) and ((1-rho)*np.exp(r)>1)
    P0=p0+eta
    if 3*P0*P0<rho*rho: h0=(rho*rho+P0*P0)/2; R2=h0+P0*P0
    else: h0=0.; R2=rho*rho
    b2=R2+0.965*rho**3/(1-rho)
    return dict(eta=eta,h0=h0,b2=b2,ok=ok,M=M)

def mark_terms(wd,wf,x,bit):
    y=(x-SH) if bit=='1' else (1-x-SH)
    f=np.exp(-1j*y*wd['w'])
    q=-1j*y*f; T2=0.5*y*(1-y)*f
    F=f-wf['h0']*T2
    e=wf['eta']*np.abs(q)+wf['b2']*np.abs(T2)
    return F,q,e

def separator_matrix(rect,word,leaf,R,t,x,S=1e9,mu_scale=1.0,caps=None,wfs=None):
    """W[x_i, t_k] (last column star) for the stored leaf; returns W (real)."""
    delta,D=consts(R)
    cs,Y,adjust,mu0=leaf
    cs=[complex(c[0],c[1])/S for c in cs]; Y=Y/S; mu0=mu0/S*mu_scale
    C=cs[-1]; n=len(word); k=rect['k']
    wins=rect['wins'][:n]
    caps=caps or [dict(a=w['a'],g=w['g'],p0=w['p0']) for w in wins]
    wfs=wfs or [window_full(w,R,c) for w,c in zip(wins,caps)]
    betas=[window_funcs(w['w'],w['b'],t,R)[0] for w in wins]
    nt=len(t)+1
    star=np.zeros(nt); star[-1]=1
    W=np.zeros((len(x),nt))
    W+= (np.real(C*np.exp(1j*TH*x))-abs(C)*D*Y/2-mu0)[:,None] - (abs(C)*D/(2*Y))*star[None,:]
    MT=[mark_terms(w,wf,x,word[j]) for j,(w,wf) in enumerate(zip(wins,wfs))]
    for j in range(n):
        F,q,e=MT[j]
        W+= (np.real(cs[j]*F)-abs(cs[j])*e)[:,None]
        W+= np.real((cs[j]*q)[:,None]*betas[j][None,:])
    for idx,co in adjust:
        for j,z in enumerate(co):
            u=complex(z[0],z[1])/S
            F,q,e=MT[j]; A=e+caps[j]['a']*np.abs(q)
            if idx==0:
                Z=k*star-1; dl=1.
                W+= np.real(u*F)[:,None]*Z[None,:] - (abs(u)*A*dl)[:,None]
            else:
                l=idx-1; dl=caps[l]['a']
                W+= np.real((u*F)[:,None]*betas[l][None,:]) - (abs(u)*A*dl)[:,None]
    return W,wfs

def min_over_laws(orc,W):
    out=np.empty(W.shape[0]); args=[]
    for i in range(W.shape[0]):
        v,xx=orc.sup(-W[i]); out[i]=-v; args.append(xx)
    return out,args

def lemma3_min(a,g,w,b,R,rel=2e-4):
    """Smallest rho (paper-style) with a+eta(rho) < rho, r just above -log(1-rho)."""
    def slack(rho):
        r=-np.log(1-rho)*1.0002+2e-9
        if r>=w.imag: return None,None,None
        M=curvature(w,b,r,R); J=M/(1-rho)
        if g+J*rho>=1: return None,None,None
        eta=max(rho*g+M*(np.exp(r)-1-r), rho*g+J*rho*rho/2)
        return rho-a-eta,r,eta
    lo=a
    hi=None
    for f in np.geomspace(1.0001,40,300):
        s,r,eta=slack(min(a*f,0.95))
        if s is not None and s>rel*a: hi=min(a*f,0.95); break
    if hi is None: return None
    for _ in range(40):   # bisect smallest rho with slack>rel*a
        mid=(lo+hi)/2
        s,r,eta=slack(mid)
        if s is not None and s>rel*a: hi=mid
        else: lo=mid
    s,r,eta=slack(hi*1.0005)
    return hi*1.0005,r,eta
