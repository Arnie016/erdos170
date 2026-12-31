"""All-ones leaf in one cell of the tailored exact cover of rectangle 53 at R = 6091/2500.
A float LP only proposes the separator. The authors' integer modules with BoxK then check, with integer
arithmetic, the slack cap, every window and the leaf, or that the cell is empty.
Reads the sibling weekly, weekly-b and exact-cover folders and never writes to them.
usage: python3 -B allones_cell.py I J [--h137 LO HI] [--out DIR]     LO, HI are integers at scale 1e9"""
import os,sys,json,time,argparse
os.environ['HEX_R']='6091/2500'
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ.setdefault(v,'1')
from pathlib import Path
HERE=Path(__file__).resolve().parent; RUNS=HERE.parent.parent
WB=RUNS/'2026-12-23-erdos170-weekly-b'
DATA=RUNS/'2026-12-23-erdos170-weekly/data/hexagon-2612.03517v2/anc/data.json'
COVER=RUNS/'2026-12-23-erdos170-exact-cover/tailored.json'
sys.path[:0]=[str(HERE),str(WB/'programs'),str(WB/'programs/hexmod')]
import numpy as np
import lawlp as LP, cert as CT, exact_cell as EX, fastlp
from run_cert import featset
fastlp.install()
S9=10**9; R=6091/2500
def log(*a): print(*a,flush=True)
def make_oracle(r,t,slabs):
    orc=LP.Oracle(t,r['lo'],r['hi'],R)
    for om,lo,hi in slabs:
        vec=np.r_[LP.hom(float(om),t),0.0]
        orc.A=np.vstack([orc.A,vec,-vec]); orc.b=np.r_[orc.b,hi/S9,-lo/S9]
    return orc
def exact_box(raw,slabs):
    den,h,theta=EX.c.common(); H=list(h); lo=list(raw[1]); hi=list(raw[2])
    for om,l,u in slabs: H.append(EX.hcol(den,om)); lo.append(l); hi.append(u)
    return den,theta,EX.BoxK(H,lo,hi),lo,hi
def int_params(w):
    return [int(round(w['w'].real*S9)),int(round(w['w'].imag*S9)),int(round(w['b'].real*S9)),int(round(w['b'].imag*S9))]+[EX.up_i(w[q]) for q in ('a','g','p0','rho','r')]
def proven_empty(box):
    """positive expectation of the constant -1 for every law in the cell: only possible if there is none"""
    return bool(box.pos(box.one.times(-1).times(S9*S9)))
def check_leaf(word,leaf,roots,theta,box,k,mu):
    try: EX.m.branch(word,[leaf[0],leaf[1],leaf[2],mu],roots,theta,box,k); return True
    except ArithmeticError: return False
def solve_cell(i,j,h137=None):
    t0=time.time(); cov=json.load(open(COVER)); e=cov['edges']
    slabs=[(42,e[0][i],e[0][i+1]),(65,e[1][j],e[1][j+1])]
    if h137: slabs.append((137,int(h137[0]),int(h137[1])))
    rec=dict(cell=[i,j],rect=53,R='6091/2500',slabs=slabs)
    def done(status,**kw):
        rec.update(status=status,seconds=round(time.time()-t0,1),**kw); return rec
    r=LP.load(DATA)[53]; raw=json.load(open(DATA))[53]; k=raw[4]; t=LP.grid(450)
    orc=make_oracle(r,t,slabs)
    if not orc.feasible():
        _,_,box,_,_=exact_box(raw,slabs)
        return done('EMPTY_EXACT' if proven_empty(box) else 'FLOAT_GRID_EMPTY_NOT_PROVED')
    wins=CT.prepare_windows(orc,t,R,r['wins'][:21],ndir=16)
    nv=next((q for q,w in enumerate(wins) if w is None),len(wins)); wins=wins[:nv]; word='1'*nv
    # exact window checks first; a window that narrowly misses gets larger caps, and is dropped with all later ones if that fails
    den,theta,box,lo,hi=exact_box(raw,slabs); EX.m.check_slope(box,k); roots=[];good=[];params=[];retries=0
    for w in wins:
        for f in (1.0,1.02,1.05,1.1,1.2,1.4):
            x=dict(w)
            if f>1:
                retries+=1; x.update(a=w['a']*f,g=w['g']*f,p0=w['p0']*f); res=LP.lemma3_min(x['a'],x['g'],x['w'],x['b'],R)
                if not res: break
                x.update(rho=res[0],r=res[1]); x.update(LP.window_full(x,R,dict(a=x['a'],g=x['g'],p0=x['p0'])))
            p=int_params(x)
            try: roots.append(EX.m.root(p,den,box)); good.append(x); params.append(p); break
            except ArithmeticError as err: last=str(err)[:80]
        else: log('  window',len(good),'fails exactly:',last)
        if len(roots)==len(good) and (len(good)==0 or good[-1]['w']!=w['w']): break
    wins=good; nv=len(wins); word='1'*nv
    rec.update(windows=nv,window_retries=retries,caps=[float(w['a']) for w in wins]); log('  %d windows pass exactly, %d retries, %.0fs'%(nv,retries,time.time()-t0))
    if nv<4: return done('EMPTY_EXACT' if proven_empty(box) else 'TOO_FEW_WINDOWS')
    pool=np.linspace(0,1,1001)
    S=CT.Sep(orc,t,R,wins,word,r['k'],featset('paper',nv),0.62,np.linspace(0,1,121))
    best,fin=CT.solve_refined(S,pool,rounds=10,verbose=True)
    if fin is None: return done('NO_SEPARATOR_FLOAT',float_bound=None if best is None else float(best['worst']))
    mg=float(fin['pool_margin']); rec.update(float_margin=mg,float_coarse=float(fin['coarse'])); log('  float margin %.4e coarse %.4e %.0fs'%(mg,fin['coarse'],time.time()-t0))
    if mg<=0: return done('NO_SEPARATOR_FLOAT',float_bound=float(fin['coarse']))
    cert=dict(C=fin['C'],c=fin['c'],u=fin['u'],Y=0.62,wins=wins,info=[(om,0,0,l/S9,u/S9) for om,l,u in slabs])
    leaf=EX.leaf_from(cert,nv); mu=0
    for f in (0.95,0.85,0.7,0.4,0.1):
        m=max(1,int(f*mg*S9))
        if check_leaf(word,leaf,roots,theta,box,k,m): mu=m; break
    out=dict(certified_slack=mu,cell_lo=lo,cell_hi=hi,moments=[25,57]+[s[0] for s in slabs],k=k,params=params,word=word,leaf=[leaf[0],leaf[1],leaf[2],max(mu,1)])
    return done('PASS' if mu else 'LEAF_FAILS_EXACT',**out)
def tag(i,j,h137): return '%d-%d'%(i,j)+('' if not h137 else '-h137-%d-%d'%tuple(h137))
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('i',type=int); ap.add_argument('j',type=int)
    ap.add_argument('--h137',type=int,nargs=2); ap.add_argument('--out',default=str(HERE.parent/'cells')); a=ap.parse_args()
    rec=solve_cell(a.i,a.j,a.h137); (Path(a.out)/('cell-%s.json'%tag(a.i,a.j,a.h137))).write_text(json.dumps(rec))
    log('DONE',tag(a.i,a.j,a.h137),rec['status'],'certified slack',rec.get('certified_slack'),'%.0fs'%rec['seconds'])
