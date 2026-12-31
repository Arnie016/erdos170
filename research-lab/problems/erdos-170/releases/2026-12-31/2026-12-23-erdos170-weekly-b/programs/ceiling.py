import sys,json,numpy as np
sys.path.insert(0,'/home/claude/w23/programs')
import lawlp as LP, recenter as RC
from scipy.optimize import linprog
rows=LP.load('/home/claude/src/hexagon/v2src/anc/data.json'); r=rows[53]
t=LP.grid(700)
def cap_and_rouche(R,j,extra=None):
    orc=LP.Oracle(t,r['lo'],r['hi'],R)
    if extra is not None:
        om,c,dl=extra; h3=np.r_[LP.hom(om,t),0.]
        orc.A=np.vstack([orc.A,h3,-h3]); orc.b=np.r_[orc.b,c+dl,-(c-dl)]
        if not orc.feasible(): return None
    wd=r['wins'][j]; w,b=RC.recenter(wd,orc,t,R)
    beta,gam=LP.window_funcs(w,b,t,R)
    am,_=LP.supabs(orc,beta,24); gm,_=LP.supabs(orc,gam,24)
    res=LP.lemma3_min(am*1.02,gm*1.02,w,b,R)
    return am,(res[0] if res else None)
mode=sys.argv[1]
if mode=='R':
    for R in (2.43625,2.43628,2.43631,2.43634,2.43637,2.4364):
        a,rho=cap_and_rouche(R,20)
        print('R=%.5f window20 recentred cap a=%.4f Lemma3 %s'%(R,a,'ok rho=%.4f'%rho if rho else 'FAIL'),flush=True)
if mode=='third':
    R=2.4364
    orc=LP.Oracle(t,r['lo'],r['hi'],R)
    for om in (11,17,36,80,110,137):
        h3=np.r_[LP.hom(om,t),0.]
        hi3,_=orc.sup(h3); lo3=-orc.sup(-h3)[0]
        worst=0; okall=True; out=[]
        for c in np.linspace(lo3,hi3,6)[1:-1]:
            dl=(hi3-lo3)/20
            res=cap_and_rouche(R,20,(om,c,dl))
            if res is None: continue
            a,rho=res; worst=max(worst,a); okall&=rho is not None
            out.append('%.3f'%a)
        print('omega3=%3d range [%.3f,%.3f] window20 caps on slabs (width 1/20 of range): %s -> %s'%(om,lo3,hi3,' '.join(out),'ALL PASS' if okall else 'some FAIL'),flush=True)
