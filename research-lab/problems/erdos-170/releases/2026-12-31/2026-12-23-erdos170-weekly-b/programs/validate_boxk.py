"""BoxK (K=2) against the authors' Box on the same windows and leaves (rectangle 53, R from HEX_R)."""
import sys,os,json,time
sys.path.insert(0,'/home/claude/w23/programs'); sys.path.insert(0,'/home/claude/w23/programs/hexmod')
import int_slack as I, rules as m, control as c
from dual import Box
from boxk import BoxK
row=I.load(53); target,lo,hi,params,k,tree=row
d=json.load(open('/home/claude/w23/logs/recert-53-6091_2500.json')) if os.environ.get('HEX_R')=='6091/2500' else None
params=[list(p) for p in params]
if d:
    for p,cp,rr in zip(params,d['caps'],d['rhos']):
        p[4],p[5],p[6]=cp
        if rr: p[7],p[8]=rr
den,h,theta=I.COMMON
nwin=int(sys.argv[1]); words=sys.argv[2:]
res={}
for name,cls in (('authors Box',Box),('BoxK',BoxK)):
    t0=time.time(); box=cls(h,lo,hi); m.check_slope(box,k)
    roots=[m.root(p,den,box) for p in params[:nwin]]
    t1=time.time()
    out=[]
    for w in words:
        leaf=tree[w] if not d else json.load(open('/home/claude/w23/data/leaf53-R6091_2500-%s.json'%w))['leaf']
        out.append(I.slack(w,leaf,roots,theta,box,k))
    res[name]=out
    print('%-12s windows %d ok in %.0fs; slacks %s in %.0fs; queries %d steps %d%s'%(name,nwin,t1-t0,out,time.time()-t1,box.queries,box.steps,(' LPs %d'%box.lps) if hasattr(box,'lps') else ''),flush=True)
print('AGREE' if all(abs(a-b)<=max(2,a//40) for a,b in zip(*res.values())) else 'DISAGREE',res)
