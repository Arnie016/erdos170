"""Ideal all-ones margins (E1) across laws: (a) single-atom laws (t0,sigma); (b) the law shaped like the excess of
the best known feasible measure (Sag port: delta_0 + h on [t1,1]), scaled by lambda.  Float LPs; diagnostic only."""
import sys, json, numpy as np
from fractions import Fraction
sys.path.insert(0,'/home/claude/w23/programs')
import ideal as ID
TH=ID.TH
def profile():
    d=json.load(open('/home/claude/w23/data/pwcert_p20_dps40_S120.json'))
    T=float(Fraction(d['T'])); t1=float(Fraction(d['t1']))
    pcs=[(float(Fraction(lo)),min(float(Fraction(hi)),1.0),[float(Fraction(c)) for c in co]) for lo,hi,co in d['pieces'] if float(Fraction(lo))<1.0]
    def h(x):
        out=np.zeros_like(x)
        for lo,hi,co in pcs:
            m=(x>=lo)&(x<hi)
            if m.any(): out[m]=np.polynomial.polynomial.polyval(x[m]-lo,co)
        return out
    return T,t1,h
def excess_density(n=1<<16):
    T,t1,h=profile()
    x=(np.arange(n)+0.5)/n; hv=h(x)
    from scipy.signal import fftconvolve
    hh=fftconvolve(hv,hv[::-1])[n-1:]/n          # (h*h)(k/n), k=0..n-1
    t=np.arange(n)/n
    dens=(h(t)+hh)/T-1.0                         # excess density of (mu*mu~)/T - L on (0,1)
    inth=hv.mean(); Bstar=(1+inth)**2/T
    return t,dens,t1,Bstar,T,inth
class ShapeLaw:
    """G_R(z) = B_R(z) - lam * 2 int_0^{t1} (1-cos zt) Hdens(t) dt"""
    def __init__(s,m=3000):
        t,dens,t1,Bstar,T,inth=excess_density()
        s.Bstar=Bstar; s.t1=t1
        k=t<t1
        # Gauss-like midpoint rule on (0,t1)
        tt=(np.arange(m)+0.5)/m*t1
        s.t=tt; s.w=2*np.interp(tt,t[k],dens[k])*(t1/m)     # weights of H on +-t combined
        s.tail=float(np.abs(dens[t>t1+2e-4]).max())
        s.dmax=float(dens[k].max())
    def G(s,z,R,lam):
        z=np.asarray(z,dtype=complex)
        return R-2+2*np.sin(z)/z-lam*np.tensordot(1-np.cos(np.multiply.outer(z,s.t)),s.w,axes=([-1],[0]))
    def Gp(s,z,R,lam):
        z=np.asarray(z,dtype=complex)
        return 2*np.cos(z)/z-2*np.sin(z)/z**2-lam*np.tensordot(np.sin(np.multiply.outer(z,s.t))*s.t,s.w,axes=([-1],[0]))
    def sigma(s,R,lam):
        return float(np.real(s.G(TH,R,lam)))/ID.delta_of(R)
    def zeros(s,R,lam,n,seeds):
        zs=[]
        for j in range(n):
            z=seeds[j] if j<len(seeds) else 2*zs[-1]-zs[-2]
            for _ in range(80):
                dz=s.G(z,R,lam)/s.Gp(z,R,lam); z=z-dz
                if abs(dz)<1e-13*abs(z): break
            assert abs(s.G(z,R,lam))<1e-9 and z.imag>0.2,(j,z)
            if zs: assert 3.5<z.real-zs[-1].real<9,(j,z,zs[-1])
            zs.append(complex(z))
        return np.array(zs)
if __name__=='__main__':
    rows=json.load(open('/home/claude/src/hexagon/v2src/anc/data.json')); S=1e9
    seeds=[complex(p[0],p[1])/S for p in rows[53][3]]
    mode=sys.argv[1]
    if mode=='shape':
        L=ShapeLaw()
        print('B* (float) = %.12f  t1=%.6f  max excess density on (0,t1)=%.4f  |excess| beyond t1 <= %.1e'%(L.Bstar,L.t1,L.dmax,L.tail))
        h=lambda om,t:(TH/om)**2*(1-np.cos(om*t))/(1-np.cos(TH*t))
        for R in [float(x) for x in sys.argv[2:]]:
            d=ID.delta_of(R)
            lam_max=d/float(np.sum(L.w*(1-np.cos(TH*L.t))))       # sigma=0
            print('R=%.5f  delta=%.6f  lambda range (0,%.4f]; lambda=1 gives sigma=%.4f'%(R,d,lam_max,L.sigma(R,1.0)))
            for lam in sorted(set([1.0]+list(np.round(np.linspace(0.55,min(lam_max,1.15),7),4)))):
                if lam>lam_max: continue
                sig=L.sigma(R,lam)
                # law moments (which rectangle?)
                nu=lam*L.w*(1-np.cos(TH*L.t))/d
                xi1=float(np.sum(nu*h(25,L.t))); xi2=float(np.sum(nu*h(57,L.t)))
                zs=L.zeros(R,lam,45,seeds)
                ms=[]
                for n in (16,21,30,45):
                    o=ID.ideal_lp(R,max(sig,0),zs[:n]); ms.append('%d:%.2e'%(n,o['margin']))
                print('   lam=%.4f sigma=%.4f xi=(%.4f,%.4f) z1=%.4f%+.4fi  ideal margins '%(lam,sig,xi1,xi2,zs[0].real,zs[0].imag)+' '.join(ms),flush=True)
    if mode=='atoms':
        R=float(sys.argv[2])
        print('single-atom laws at R=%.5f: ideal all-ones margin (n=21 | n=45)'%R)
        sigs=[0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.8]
        print('  t0\\sigma  '+'            '.join('%.1f'%s for s in sigs))
        for t0 in (0.02,0.04,0.055,0.07,0.085,0.10,0.12,0.14,0.16,0.20,0.30):
            line=[]
            for sig in sigs:
                atoms=[(t0,1-sig)]
                try:
                    zs=ID.zeros(R,atoms,45,seeds)
                    a=ID.ideal_lp(R,sig,zs[:21])['margin']; b=ID.ideal_lp(R,sig,zs[:45])['margin']
                    line.append('%.1e|%.1e'%(a,b))
                except AssertionError as e:
                    line.append('  zero-fail    ')
            print('  %.3f  '%t0+'  '.join(line),flush=True)
