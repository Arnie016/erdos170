"""Float discovery in the ORIGINAL excess measure. Acceptance only by direct.py."""
from survey import np,rows,HOME,S,R,put,SHA,RAT
from scipy.optimize import linprog
from fractions import Fraction
def grid(n):
    return np.unique(np.r_[np.linspace(0,1.002,n+1),np.linspace(0,0.12,n//2+1)])
T=4.478; M=R-2; delta=M+2*np.sin(T)/T
def matrix(t,lo,hi,omegas):
    coords=[M/delta*(T/w)**2*(1-np.cos(t*w)) for w in (25,57)]
    data=[lo[0]-coords[0],lo[1]-coords[1],coords[0]-hi[0],coords[1]-hi[1]]
    # sin(omega)/omega plus M/2 times the cosine transform >=0
    data+=[-M*np.cos(w*t)-2*np.sin(w)/w for w in omegas]
    return np.array(data)
def solve(t,lo,hi,omegas,obj=None):
    A=matrix(t,lo,hi,omegas)
    # maximize the least lower separation over the columns using normalized nonnegative multipliers.
    n=len(A)
    sol=linprog([0]*n+[-1],A_ub=np.c_[-A.T,np.ones(len(t))],b_ub=np.zeros(len(t)),A_eq=[[1]*n+[0]],b_eq=[1.],bounds=[(0,None)]*n+[(None,None)])
    assert sol.success,sol.message
    return sol.x[-1],sol.x[:-1],-sol.ineqlin.marginals
def check(i,t,lo,hi,initial,steps=10):
    W=list(initial)
    probes=np.r_[np.array([4.49,4.491,4.492,4.493,4.494,4.495,4.496,4.497,4.498,4.499,4.5]),np.arange(5,601,.5)]
    for step in range(steps):
        v,w,p=solve(t,lo,hi,W)
        if v>1e-7:
            num=[max(0,round(1e12*r)) for r in w]
            q=dict(id=i,lo=[round(x*S) for x in lo],hi=[round(x*S) for x in hi],bounds=num[:4],
                     freqs=[[str(z),k] for z,k in zip(W,num[4:]) if k],grid_min=float(v))
            return q
        idx=p>1e-9; mass=p[idx]; support=t[idx]
        bad=-M*np.cos(np.outer(probes,support))@mass-2*np.sin(probes)/probes
        which=np.argsort(-bad);add=[]
        for j in which:
            if bad[j]<1e-7:break
            if probes[j] not in W and (not add or min(abs(probes[j]-x) for x in add)>.5):add.append(float(probes[j]))
            if len(add)>=3:break
        if not add:break
        W+=add
    return None
def main():
    t=grid(1150)
    result=dict(target=RAT,input=SHA,N=1150,candidates=[],tested=[])
    initial=[T,4.49,4.5,57,80,93,105,111,137,162,175,200,230,275,350]
    for i in [181,180,179,178,175,172,173,63,64]+[z for z in range(182) if z not in [181,180,179,178,175,172,173,63,64]]:
        _,l,u,*_=rows[i]
        q=check(i,t,[v/S for v in l],[v/S for v in u],initial)
        result['tested'].append(i)
        if q:
            result['candidates'].append(q);print(i,q['grid_min'],q['freqs'],flush=True)
        if q or len(result['tested'])%10==0:put(HOME/'direct-proposals.json',result)
    for h in [.85,.82,.8,.79,.78,.77,.76,.75,.74,.73,.72,.71,.70]:
        q=check('ceiling',grid(3000),[0,h],[1,1],initial,20)
        if q is not None:
            print('h57',h,q['grid_min'],q['freqs'],flush=True); result['extra']=q
        else:break
    print('done',len(result['tested']),flush=True);put(HOME/'direct-proposals.json',result)
if __name__=='__main__':main()
