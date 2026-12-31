"""Tight lower/upper witnesses for the finite, rounded, all-ones LP.
For one mark: a probability on at most 3 columns and a dual affine
minorant must give the same value. For every other mark: an integer
plane clears that value, or a new exact optimum must be checked.
The numerical routine is only needed for proposing a support.
"""
import sys,os,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from independent import *
for k in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
SEED={'177':1817,'045':1789,'072':0,'wide072':0,'frozen177':628}
def system(mat,vec):
    a=[[Fraction(e) for e in v+[q]] for v,q in zip(mat,vec,strict=True)]
    for i in range(len(a)):
        r=next((j for j in range(i,len(a)) if a[j][i]),None)
        if r is None:return
        a[r],a[i]=a[i],a[r]
        a[i]=[z/a[i][i] for z in a[i]]
        for j in range(len(a)):
            if i!=j:a[j]=[x-a[j][i]*y for x,y in zip(a[j],a[i])]
    return [v[-1] for v in a]
def ratios(a):return [a.numerator,a.denominator]
def vector(dom,row):
    return [sum(a*b for a,b in zip(row,u,strict=True)) for u in zip(*dom.cols,strict=True)]
def primal_dual(dom,w,supp):
    # Coordinate 0 is x, 1 is y. Side 0 is lower, 1 upper.
    n=len(supp);h=dom.h;L=dom.limits
    assert 1<=n<=3 and len(set(supp))==n and all(0<=j<N for j in supp)
    for act in itertools.combinations((0,1),n-1):
        m=[[1]*n]+[[h[c][j] for j in supp] for c in act]
        plane=system([list(row) for row in zip(*m)],[w[j] for j in supp])
        if not plane:continue
        x,y=[plane[1+act.index(k)] if k in act else Fraction(0) for k in (0,1)]
        endpoints=[L[2*int(x<0)],L[1+2*int(y<0)]]
        primal=system(m,[1]+[endpoints[c] for c in act])
        if min(primal)<0:continue
        mean=[sum(h[c][j]*u for j,u in zip(supp,primal)) for c in range(2)]
        if not all(L[c]<=mean[c]<=L[c+2] for c in range(2)):continue
        lower=plane[0]+x*endpoints[0]+y*endpoints[1]
        assert sum(primal)==1 and lower==sum(u*w[j] for u,j in zip(primal,supp))
        den=math.lcm(lower.denominator,x.denominator,y.denominator)
        px,py,offset=map(int,(x*den,y*den,lower*den))
        residual=[den*wk+px*(endpoints[0]-a)+py*(endpoints[1]-b)-offset
                  for wk,a,b in zip(w,h[0],h[1],strict=True)]
        if min(residual)!=0:continue
        return lower,dict(support=supp,weights=list(map(ratios,primal)),
            mean_e9=list(map(ratios,mean)),dual=[ratios(x),ratios(y)],
            value_e27=ratios(lower),zero_slacks=sum(r==0 for r in residual))
    raise ArithmeticError(('basis rejected',supp))
def propose(dom,w):
    from scipy.optimize import linprog
    import numpy as np
    H=np.array(dom.h,dtype=float)/S
    L=np.array(dom.limits,dtype=float)/S
    out=linprog(np.array(w,dtype=float)/1.e25,A_ub=np.vstack((-H,H)),b_ub=np.r_[-L[:2],L[2:]],
        A_eq=np.ones((1,N)),b_eq=[1.],method='highs-ds',options={'dual_feasibility_tolerance':1e-10,
        'primal_feasibility_tolerance':1e-10})
    assert out.success
    return np.flatnonzero(out.x>1e-13).tolist()
def former(obj,p,original,r):
    # Replace exactly the joint square term with the two separate
    # historical fees. The conservative rounding allowance is unchanged.
    a=joint_row(obj,p,r)
    D,Q=obj['D'];z=p['z'];t=original['leaf'][1]
    last=p['base_theta'];q=gridnorm(last)
    assert last==original['leaf'][0][-1] and p['c']==original['leaf'][0][:-1]
    assert p['U']==original['more'] and p['bins']==original['bins']
    a[0]-=q*ceil(D*t*S,2*Q)
    a[1]=-q*ceil(D*S**3,2*t*Q)
    for g,(T,v) in enumerate(zip(p['T'],original['extra'],strict=True)):
        assert T==[x+y for x,y in zip(last,v)]
        a[2+2*len(p['c'])+g]+=ceil(D*(T[0]**2+T[1]**2)*S*S,2*Q*z)-gridnorm(v)*original['price']*S
    return a
def demonstrate(dom,obj,p):
    old=read(SOURCE/'rank-misses-clipped/177.json')
    cases=[('separate626',626,former(obj,p,old,626),[94,143]),
           ('solo2401',2401,joint_row(obj,{**p,'z':209731816},2401),[0,144,2446]),
           ('balanced626',626,joint_row(obj,p,626),[94,143])]
    results={}
    for label,r,row,s in cases:
        w=vector(dom,row)
        low,data=primal_dual(dom,w,s)
        assert (low>0 if label=='balanced626' else low<0)
        results[label]=dict(mark=r,**data)
        print(label,'zero requested margin',float(low/S**3),flush=True)
    return results
def run_margin(name,discover=False):
    tag=name[-3:] if name=='frozen177' else name
    d=read(cert(tag));summary_check(tag,d)
    obj=read(B/'.work'/'reference'/(tag+'.json'))
    compare_fresh(read(B/'.work'/'fresh'/(tag+'.json')),obj)
    p=read(SOURCE/'joint/comparison/frozen177.json')['joint'] if name=='frozen177' else d['joint']
    dom=Domain(d,obj);dom.hmax=[max(map(abs,r)) for r in dom.h]
    dom.matrix(joint_matrix(obj,p))
    target=p['margin'];p={**p,'margin':0}
    f=B/'arithmetic'/'results'/('margin-'+name+'.json')
    old=None if discover else read(f)
    t0=time.monotonic()
    def oracle(r,a):
        w=vector(dom,a)
        support=propose(dom,w) if discover else old['supports'][str(r)]
        low,point=primal_dual(dom,w,support)
        return low,point
    r0=SEED[name] if discover else old['mark']
    witness={};best=None;at=None
    for r in [r0]+[t for t in range(M) if t!=r0]:
        row=joint_row(obj,p,r)
        if best is not None:
            a=list(row)
            a[0]-=best.numerator//best.denominator
            ok,_,_=dom.test(a,'lp',r,record=False)
            if ok:continue
        val,point=oracle(r,row)
        witness[str(r)]=point
        if best is None or val<best:
            best,at=val,r
            print('witness',name,r,float(val/S**3),point['support'],flush=True)
    # Replay at the final extremum, keeping a complete independently
    # checkable dual transcript, not the candidate LP value.
    final={};slopes=[]
    for r in range(M):
        row=joint_row(obj,p,r)
        a=list(row);a[0]-=best.numerator//best.denominator
        if str(r) in witness:
            val,point=primal_dual(dom,vector(dom,row),witness[str(r)]['support'])
            assert val>=best
            if val==best:final[str(r)]=point;slopes.append(None);continue
        val,j=dom.test(a,'lp',r)
        slopes.append(dom.store[-1])
    assert str(at) in final and best>target*S*S
    examples=demonstrate(dom,obj,p) if name=='frozen177' else {}
    ans=dict(name=name,source=sha(cert(tag)),requested_e9=target,minimum=ratios(best/S**3),
        minimum_floor_e15=int(best//10**12),minimum_ceil_e15=int(-(-best//10**12)),
        mark=at,equalities=final,supports={k:v['support'] for k,v in final.items()},
        strict_integer_rows=len(dom.store),tests=N*M,examples=examples)
    transcript=f.with_suffix('.gz')
    if discover:
        transcript.write_bytes(gzip.compress(json.dumps(slopes,separators=(',',':')).encode(),compresslevel=4,mtime=0))
        write(f,ans)
    else:assert ans==old
    print('PASS tight LP',name,'requested',target,'e-9, min e-15',ans['minimum_floor_e15'],ans['minimum_ceil_e15'],
          'at',at,'equalities',list(final),'time',round(time.monotonic()-t0,2),flush=True)
if __name__=='__main__':
    for name in [t for t in sys.argv[1:] if not t.startswith('--')] or list(SEED):
        run_margin(name,'--propose' in sys.argv)
