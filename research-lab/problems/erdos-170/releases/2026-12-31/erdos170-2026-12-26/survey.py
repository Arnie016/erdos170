"""Rerate v2's windows, then check the ORIGINAL sign tree with integer arithmetic.
No proof by solver status. Every attempted pass goes through rules and dual.
"""
import os,sys,json,time,hashlib,argparse,itertools,traceback
from pathlib import Path
from collections import Counter
for var in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
HOME=Path(__file__).resolve().parent
RUNS=Path(os.environ.get('ERDOS_RUNS',str(Path.home()/'Documents/ChatGPT/math breakthroughs/runs')))
PUB=RUNS/'2026-12-23-erdos170-weekly/data/hexagon-2612.03517v2/anc'
WB=RUNS/'2026-12-23-erdos170-weekly-b/programs'
EV=RUNS/'2026-12-23-erdos170-allones-cells'
DATA=PUB/'data.json'
SHA='6b306a958003e399eb33fd11f933c1a1d476145b262b5e15ff76d4dd41f87257'
RAT='6091/2500'
S=10**9
R=6091/2500
os.environ['HEX_R']=RAT
sys.path[:0]=list(map(str,[WB/'hexmod',WB,EV/'programs',PUB]))
assert hashlib.sha256(DATA.read_bytes()).hexdigest()==SHA
import verify as src
import rules as m,control as c,dual
import numpy as np
import lawlp as lp, fastlp, recenter
fastlp.install()
rows=src.decode(DATA.read_bytes())
for row in rows: src.shape(row)
assert len(rows)==182 and c.R.x*2500==6091*m.Q and c.R.e==0
src.tile(rows)
floatrows=lp.load(DATA)
common=c.common()
c.cover([r[1:5] for r in rows],common[1])
def put(path,d):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(d,separators=(',',':'))+'\n')
    temp.replace(path)
def propose(orc,t,p,do_center=False,inflate=1.02):
    w,b=complex(*p[:2])/S,complex(*p[2:4])/S
    if do_center:
        w,b=recenter.recenter(dict(w=w,b=b),orc,t,R,iters=3)
        p=[round(z*S) for z in (w.real,w.imag,b.real,b.imag)]+p[4:]
        w,b=complex(*p[:2])/S,complex(*p[2:4])/S
    beta,gam=lp.window_funcs(w,b,t,R)
    am,_=lp.supabs(orc,beta,24); gm,_=lp.supabs(orc,gam,24)
    if am is None or gm is None: return None,'proposal infeasible'
    pr=max(orc.sup(beta.real)[0],orc.sup(-beta.real)[0])
    a,g,p0=[int(v*inflate*S)+1 for v in (am,gm,pr)]
    cand=p[:4]+[a,g,p0]
    return cand,''
def fit(cand):
    w,b=complex(*cand[:2])/S,complex(*cand[2:4])/S
    res=lp.lemma3_min(cand[4]/S,cand[5]/S,w,b,R)
    if res is None: return None
    return cand+[int(z*S)+1 for z in res[:2]]
def checkwindow(inp,box):
    cand=inp.copy()
    for attempt in range(4):
        p=fit(cand)
        if p is None:return None,dict(p=cand,status='no_radius',tries=attempt+1)
        try:
            root=m.root(p,common[0],box)
            return root,dict(p=p,status='pass',tries=attempt+1)
        except ArithmeticError as e:
            err=str(e)
            if attempt<3 and e.args and e.args[0] in ('strip','beta','gamma'):
                idx={'strip':6,'beta':4,'gamma':5}[e.args[0]]
                cand[idx]=cand[idx]*103//100+2
            else: return None,dict(p=p,status='window_rejected',error=err,tries=attempt+1)
def checktree(roots,box,k,tree,only=None):
    leaves={}
    for w in sorted(tree,key=lambda key:(len(key),key)):
        if only is not None and w not in only:continue
        missing=[j for j in range(len(w)) if roots[j] is None]
        if missing: leaves[w]=dict(status='blocked',windows=missing); continue
        try:
            n=m.branch(w,tree[w][:3]+[1],roots,common[2],box,k)
            leaves[w]=dict(status='pass',margin=1,affine=n)
        except ArithmeticError as e:
            leaves[w]=dict(status='rejected',error=str(e))
    return leaves
def run(i,center=False):
    t0=time.monotonic();cpu=time.process_time()
    _,lo,hi,params,k,tree=rows[i]
    box=dual.Box(common[1],lo,hi);m.check_slope(box,k)
    t=lp.grid(450); orc=lp.Oracle(t,np.array(lo)/S,np.array(hi)/S,R)
    props=[propose(orc,t,p,center) for p in params]
    t1=time.monotonic()
    roots=[];wins=[]
    for p,err in props:
        if p is None: root,win=None,dict(status='no_proposal',error=err)
        else: root,win=checkwindow(p,box)
        roots.append(root);wins.append(win)
    t2=time.monotonic()
    leaves=checktree(roots,box,k,tree)
    return dict(rect=i,target=RAT,center=center,input=SHA,lo=lo,hi=hi,k=k,
         wins=wins,leaves=leaves,counts=dict(Counter(z['status'] for z in leaves.values())),
         queries=box.queries,steps=box.steps,wall=[round(x,3) for x in (t1-t0,t2-t1,time.monotonic()-t2)],cpu=round(time.process_time()-cpu,3))
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--ids',nargs='+',type=int);ap.add_argument('--part',type=int,nargs=2,default=[0,1])
    ap.add_argument('--center',action='store_true');ap.add_argument('--dir',default='fixed')
    ap.add_argument('--seconds',type=int,default=1500)
    a=ap.parse_args()
    end=time.monotonic()+a.seconds
    ids=a.ids or list(range(182))
    for i in ids[a.part[0]::a.part[1]]:
        path=HOME/a.dir/f'{i:03d}.json'
        if path.exists():
            old=json.loads(path.read_text());assert old['center']==a.center and old['rect']==i and old['target']==RAT
            continue
        if time.monotonic()>end:break
        try:
            out=run(i,a.center)
            put(path,out)
            print(time.strftime('%H:%M:%S'),i,out['counts'],out['wall'],out['cpu'],flush=True)
        except Exception:
            traceback.print_exc()
            raise
if __name__=='__main__':main()
