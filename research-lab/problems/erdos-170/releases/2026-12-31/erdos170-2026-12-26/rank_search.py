"""Finite-grid exploration. Rank-one restrictions as extra columns in the separator.
Outputs here are numerical, not interval certificates. Uses the same inputs on both sides."""
from repair import *
import highspy
def limited_master(h,ipm_first=False):
    h.setOptionValue('time_limit',float(h.getRunTime()+24.0))
    h.setOptionValue('solver','simplex'); h.run()
    if h.getModelStatus()==highspy.HighsModelStatus.kTimeLimit:print('TIME LIMIT',flush=True)
fastlp._run=limited_master
class Product(ct.Sep):
    def __init__(self,*args,split=None,modes=(),charge=.029,**kwargs):
        self.split=split;self.modes=modes;self.charge=charge
        super().__init__(*args,**kwargs)
    def _build(s):
        super()._build()
        if s.split is None:return
        n0=2+2*s.n
        s.L=s.L[:n0]
        labels=np.r_[np.searchsorted(s.split,s.t,side='left'),len(s.split)]
        assert np.max(labels[:-1])<len(s.split)
        gain=[];bound=[];ids=[]
        for b in sorted(set(labels)):
            ids0=len(s.L)
            s.L=np.vstack([s.L,(labels==b).astype(float)])
            for j in [0]+list(s.modes):
                v=np.exp(1j*lp.TH*s.x) if j==0 else s.F[j-1]
                fee=np.full(len(s.x),s.charge) if j==0 else s.A[j-1]
                for e in (1,-1,1j,-1j):
                    gain.append((e*v).real-fee);ids.append(ids0)
        ext=np.asarray(gain);s.rankstart=s.nv
        s.X1=np.vstack([s.X1,ext]);s.X0=np.vstack([s.X0,np.zeros_like(ext)])
        s.X2=np.vstack([s.X2,np.zeros_like(ext)])
        s.F1=np.r_[s.F1,ids];s.F2=np.r_[s.F2,np.zeros(len(gain),int)]
        s.nv+=len(gain)
    def true_margin(s,C,c,u,xf,Y=None):
        raise RuntimeError('use a separate evaluation with all rank terms')
def trial_rank(i,levels,first=121):
    path=HOME/'fixed'/f'{i:03d}.json'; d=json.loads(path.read_text())
    _,lo,hi,params,k,tree=rows[i]
    wins=windows(d);word='1'*len(wins)
    Y=tree.get(word,[0,620000000])[1]/S
    t=lp.grid(350);orc=lp.Oracle(t,np.array(lo)/S,np.array(hi)/S,R)
    print('rectangle',i,'n',len(wins),'Y',Y,flush=True)
    results=[]
    for name,split,modes in levels:
        s=Product(orc,t,R,wins,word,k,[],Y,np.linspace(0,1,first),split=split,modes=modes)
        print(name,'inputs',first,len(t),'variables',s.nv,flush=True)
        sol=s.solve(verbose=False,iters=35)
        if sol is None:
            print('undecided',flush=True);results.append(dict(name=name,status='no_solution'));continue
        print('outer',sol['worst'],sol['tau'],flush=True)
        rec=dict(name=name,outer=float(sol['worst']),tau=float(sol['tau']),rounds=[])
        results.append(rec)
        if sol['worst']<=1e-11:continue
        for cycle in range(4):
            for _ in range(2):
                s.rotate(sol['z']);sol=s.solve(verbose=False,act=sol['act'],iters=40)
                if sol is None: break
            if sol is None:break
            xs=s.x.copy();pool=np.linspace(0,1,1201);s._marks(pool)
            vals,supp=s.worst(s.Wmat(sol['z']));floor=vals.min()
            print('gauge',cycle,'n',len(xs),'coarse',sol['worst'],'fine',floor,flush=True)
            rec['rounds'].append([float(sol['worst']),float(floor)])
            if sol['worst']<=1e-11:break
            bad=[j for j,v in enumerate(vals) if v<.97*sol['worst'] and (j==0 or v<=vals[j-1]) and (j==len(vals)-1 or v<=vals[j+1])]
            if not bad:break
            active={float(x):set(a) for x,a in zip(xs,sol['act'])}
            for j in sorted(bad,key=lambda z:vals[z])[:40]:active.setdefault(float(pool[j]),set(supp[j].tolist())|{s.nt-1})
            s._marks(np.array(sorted(active)));sol=s.solve(verbose=False,act=[active[x] for x in s.x],iters=40)
            if sol is None:break
    put(HOME/f'rank-grid-{i:03}.json',dict(rect=i,windows=len(wins),Y=Y,results=results))
if __name__=='__main__':
    cuts=[.02,.04,.06,.08,.10,.12,.16,.25,.50,1.002]
    for i in map(int,sys.argv[1:]):
        trial_rank(i,[('control',None,()),('theta',cuts,()),('theta+3',cuts,(1,2,3))])
