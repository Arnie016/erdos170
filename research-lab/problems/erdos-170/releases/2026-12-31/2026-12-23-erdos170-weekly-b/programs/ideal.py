"""E1: ideal (error-free, single-law) all-ones separator problem.

For ONE law nu (atoms (t_i,p_i), mass sigma at *), G(z) = B(z) - sum p_i U(z,t_i) has zeros z_1, z_2, ... in the
open upper half-plane (Re z > 8).  In the all-ones word phi(-z_j) = 0 for all j, i.e. int exp(-i z_j x) dp(x) = 0.
A separator is S(x) = Re[ C e^{i theta x} + sum_j c_j e^{-i z_j (x-s)} ] with S(x) > |C| D sqrt(sigma) on [0,1].
If none exists there is a 'pseudo-solution' q (probability on [0,1]) with the same vanishing transforms: no
certificate using only these n zeros and the theta-bound can exclude this law, whatever the error handling.
Float LP; a discovery tool, not a proof."""
import sys, json, numpy as np
from scipy.optimize import linprog
import scipy.sparse as sp
TH=4.478; SH=0.895
def delta_of(R): return R-2+2*np.sin(TH)/TH
def Dcost(R): return np.sqrt(delta_of(R)/R)/(1-TH**2/6e6)
def G(z,R,atoms):
    d=delta_of(R)
    return R-2+2*np.sin(z)/z-sum(p*d*(1-np.cos(z*t))/(1-np.cos(TH*t)) for t,p in atoms)
def Gp(z,R,atoms):
    d=delta_of(R)
    return 2*np.cos(z)/z-2*np.sin(z)/z**2-sum(p*d*t*np.sin(z*t)/(1-np.cos(TH*t)) for t,p in atoms)
def newton(z,R,atoms,it=60):
    for _ in range(it):
        dz=G(z,R,atoms)/Gp(z,R,atoms); z=z-dz
        if abs(dz)<1e-14*abs(z): break
    return z
def zeros(R,atoms,n,seeds):
    """Follow the standard family: seeds are approximate centres; continue by extrapolation."""
    zs=[]
    for j in range(n):
        if j<len(seeds): z0=seeds[j]
        else: z0=2*zs[-1]-zs[-2]
        z=newton(z0,R,atoms)
        assert abs(G(z,R,atoms))<1e-9 and z.imag>0.3, (j,z,G(z,R,atoms))
        if zs: assert 4<z.real-zs[-1].real<8, (j,z,zs[-1])
        zs.append(z)
    return np.array(zs)
def count_zeros_box(R,atoms,x0,x1,y0,y1,m=200000):
    """argument principle on the rectangle [x0,x1]x[y0,y1]"""
    pts=np.concatenate([np.linspace(x0,x1,m)+1j*y0, x1+1j*np.linspace(y0,y1,m//10), np.linspace(x1,x0,m)+1j*y1, x0+1j*np.linspace(y1,y0,m//10)])
    v=G(pts,R,atoms); ang=np.unwrap(np.angle(v))
    return (ang[-1]-ang[0])/(2*np.pi)
def ideal_lp(R,sigma,zs,nx=2001,K=32,extra_real=(),atoms=None,return_dual=False):
    x=np.linspace(0,1,nx); n=len(zs)
    nb=1+n+len(extra_real)                  # blocks: C, c_1..c_n, extra real frequencies
    nv=3*nb+1
    modes=[np.exp(1j*TH*x)]+[np.exp(-1j*z*(x-SH)) for z in zs]+[np.exp(1j*xr*x) for xr in extra_real]
    costs=[Dcost(R)*np.sqrt(sigma)]+[0.0]*n
    for xr in extra_real:                    # |phi(xr)| <= sqrt(G(xr)/R)/kappa
        costs.append(np.sqrt(max(G(xr,R,atoms),0)/R)/(1-xr**2/6e6))
    A=np.zeros((nx,nv))
    for b,(m,c) in enumerate(zip(modes,costs)):
        A[:,3*b]=-m.real; A[:,3*b+1]=m.imag; A[:,3*b+2]=c
    A[:,-1]=1.0
    rows=[A]; rhs=[np.zeros(nx)]
    ang=np.linspace(0,2*np.pi,K,endpoint=False)
    for b in range(nb):
        P=np.zeros((K,nv)); P[:,3*b]=np.cos(ang); P[:,3*b+1]=np.sin(ang); P[:,3*b+2]=-1
        rows.append(P); rhs.append(np.zeros(K))
    bud=np.zeros((1,nv)); bud[0,2::3][:nb]=1; rows.append(bud); rhs.append(np.ones(1))
    A=np.vstack(rows); b=np.concatenate(rhs)
    c=np.zeros(nv); c[-1]=-1
    bounds=[(None,None)]*nv
    for bb in range(nb): bounds[3*bb+2]=(0,None)
    bounds[-1]=(None,1)
    res=linprog(c,A_ub=A,b_ub=b,bounds=bounds,method='highs')
    if res.status!=0: return None
    out=dict(margin=-res.fun,z=res.x)
    if return_dual: out['q']=-res.ineqlin.marginals[:nx]; out['x']=x
    return out
def single_atom_law(R,xi1,xi2):
    """t0, sigma with h25(t0)(1-sigma)=xi1, h57(t0)(1-sigma)=xi2 (first branch t0<0.11)"""
    h=lambda om,t:(TH/om)**2*(1-np.cos(om*t))/(1-np.cos(TH*t))
    ts=np.linspace(0.02,0.11,200001); r=h(57,ts)/h(25,ts)-xi2/xi1
    i=np.where(np.sign(r[:-1])!=np.sign(r[1:]))[0]
    out=[]
    for k in i:
        t0=ts[k]; sig=1-xi1/h(25,t0)
        if 0<=sig<=1: out.append((t0,sig))
    return out
if __name__=='__main__':
    rows=json.load(open('/home/claude/src/hexagon/v2src/anc/data.json'))
    r53=rows[53]; S=1e9
    seeds=[complex(p[0],p[1])/S for p in r53[3]]
    xi=((r53[1][0]+r53[2][0])/2/S,(r53[1][1]+r53[2][1])/2/S)
    print('rect53 centre xi=',xi)
    for R in (2.43625,2.4364,2.4365,2.4366):
        laws=single_atom_law(R,*xi)
        t0,sig=laws[0]
        atoms=[(t0,1-sig)]
        zs=zeros(R,atoms,45,seeds)
        if R==2.4364:
            print('  zero count by argument principle in [8,%.1f]x[0.2,7]: %.3f (family size 45)'%(zs[-1].real+3,count_zeros_box(R,atoms,8.0,zs[-1].real+3,0.2,7.0)))
            print('  first zeros',np.round(zs[:4],4),'... last',np.round(zs[-1],3))
        line=[]
        for n in (8,12,16,18,20,21,23,25,28,32,36,40,45):
            o=ideal_lp(R,sig,zs[:n])
            line.append('%d:%.2e'%(n,o['margin']))
        print('R=%.5f law t0=%.5f sigma=%.4f  ideal all-ones margin by n: '%(R,t0,sig)+' '.join(line),flush=True)
