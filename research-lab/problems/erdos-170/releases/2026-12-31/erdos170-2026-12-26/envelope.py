"""Global outer polygon for the two moments, using nonnegative Fourier tests.
--verify uses Python standard library arithmetic. Search mode additionally needs scipy."""
import json,os,sys,hashlib
from pathlib import Path
from fractions import Fraction as F
from direct import R,M,L,T,Q,N,SRC,sin_bounds,cosines,CUTS
HOME=Path(__file__).resolve().parent
RUNS=Path(os.environ.get('ERDOS_RUNS',str(Path.home()/'Documents/ChatGPT/math breakthroughs/runs')))
DATA=RUNS/'2026-12-23-erdos170-weekly/data/hexagon-2612.03517v2/anc/data.json'
PFILE=HOME/'envelope.json'
def max_bound(a,b,dual):
    dl,dh=(M+2*s/T for s in sin_bounds(T))
    assert dh>=dl>0
    C={}; const=F(0)
    for scale,w in [(a,F(25)),(b,F(57))]:
        alpha=scale*M*(T/w)**2/(dl if scale>0 else dh)
        const+=alpha;C[w]=-alpha
    for v,z in dual:
        lam=F(z);w=F(v)
        assert lam>=0 and w>0
        const+=lam*2*sin_bounds(w)[1]/w
        C[w]=C.get(w,0)+lam*M
    coeffs=[(int(val*Q//1),cosines(freq)) for freq,val in C.items()]
    peak=max(sum(k*tab[j] for k,tab in coeffs) for j in range(N+1))
    err=F(len(C),Q)+F(8*N*sum(abs(k) for k,_ in coeffs),Q*Q)
    return const+F(peak,Q*Q)+err+sum(abs(val)*w*w for w,val in C.items())*L**2/(8*N**2)
def fit():
    for var in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[var]='1'
    import numpy as np
    from scipy.optimize import linprog
    t=np.unique(np.r_[np.linspace(0,1.002,2201),np.linspace(0,.13,1301)])
    W=[4.478,4.49,4.493,4.495,4.5,4.51,4.52,57,68,74,80,86,93,99,105,111,118,124,131,137,143,149,155,162,168,175,181,188,194,200,211,231,256,300]
    delta=float(M)+2*np.sin(float(T))/float(T)
    X,Y=[float(M)/delta*float(T/w)**2*(1-np.cos(t*w)) for w in [25,57]]
    A=np.array([float(M)*np.cos(w*t)+2*np.sin(w)/w for w in W])
    P=np.c_[A.T,-np.ones(len(t))];l=len(W)
    directions=[(1,0),(0,1),(1,1),(-1,0),(0,-1)]
    directions+=[(-q,1) for q in (.15,.3,.45,.55,.6,.65,.7,.75,.8,.85,.88,.9,.95,1,1.1,1.25,1.5,2,3,4,6)]
    directions+=[(1,-q) for q in (.04,.08,.1,.125,.15,.17,.19,.21,.23,.25,.3,.36,.45,.55,.7,1,1.5,2,3,5,10,20)]
    ds=[]
    for a,b in directions:
        sol=linprog([0.]*l+[1.],A_ub=P,b_ub=-(a*X+b*Y),bounds=[(0,None)]*l+[(None,None)])
        assert sol.success,sol.message
        lam=[[str(v),str(F(round(x*10**9),10**9))] for v,x in zip(W,sol.x[:-1]) if x>=1e-9]
        u=max_bound(F(str(a)),F(str(b)),lam)
        ds.append([str(a),str(b),str(F(-(-u*10**8//1)+1,10**8)),lam])
        print(a,b,len(lam),float(u),flush=True)
    return ds
def clip(P,a,b,u):
    O=[]
    if not P:return O
    for (x,y),(xx,yy) in zip(P,P[1:]+P[:1]):
        v=a*x+b*y-u;w=a*xx+b*yy-u
        if v<=0:O.append((x,y))
        if v*w<0:
            t=v/(v-w);O.append((x+t*(xx-x),y+t*(yy-y)))
    return O
def area(P):
    return abs(sum((x*yy-y*xx for (x,y),(xx,yy) in zip(P,P[1:]+P[:1])),F(0)))/2
def geometry(ds):
    assert hashlib.sha256(DATA.read_bytes()).hexdigest()==SRC
    rows=json.loads(DATA.read_text());assert len(rows)==182
    def cut(P):
        for a,b,c,_ in ds:P=clip(P,F(a),F(b),F(c))
        return P
    hull=cut([(F(0),F(0)),(F(1),F(0)),(F(1),F(1)),(F(0),F(1))])
    parts=[]; net=F(0);emp=[];part=[]
    for i,(_,lo,hi,*_) in enumerate(rows):
        x,y=[max(F(0),F(z,10**9)) for z in lo]; xx,yy=[min(F(1),F(z,10**9)) for z in hi]
        P=cut([(x,y),(xx,y),(xx,yy),(x,yy)])
        ar=area(P);net+=ar
        if not P:emp.append(i)
        else:assert ar>0
        box=None
        if P:
            X,Y=zip(*P);box=[min(X)*10**9//1,min(Y)*10**9//1,-(-max(X)*10**9//1),-(-max(Y)*10**9//1)]
            if ar<(xx-x)*(yy-y):part.append(i)
        parts.append(dict(id=i,box=box,retained=float(ar/((xx-x)*(yy-y)))))
    assert net==area(hull)
    return dict(rectangles=parts,empty=emp,partial=part,area=float(net),area_ceil_e9=-(-net*10**9//1),hull=[[float(x),float(y)] for x,y in hull])
def main():
    if '--verify' in sys.argv:
        obj=json.loads(PFILE.read_text());ds=obj['cuts']
        assert obj['input']==SRC and obj['target']==str(R)
        for a,b,u,lam in ds:
            assert max_bound(F(a),F(b),lam)<F(u)
        assert geometry(ds)==obj['map']
        print('All',len(ds),'Fourier bounds and rational polygon clipping replayed')
    else:
        ds=fit()
        for a,b,G in CUTS:ds.append([str(-F(a)),'1',b,G])
        obj=dict(target=str(R),input=SRC,cuts=ds,map=geometry(ds))
        PFILE.write_text(json.dumps(obj,indent=1)+'\n')
    p=obj['map']
    print('area',p['area'],'excluded',p['empty'],'partially clipped',len(p['partial']),p['partial'])
if __name__=='__main__':main()
