"""Re-certify one rectangle at a new R with the authors' exact integer code (window caps re-derived by LP).
Usage: HEX_R=num/den python3 recert.py RECT [infl]"""
import sys,os,json,time,numpy as np
sys.path.insert(0,'/home/claude/w22/programs')
from fractions import Fraction
num,den=map(int,os.environ['HEX_R'].split('/')); Rf=num/den
import lawlp as LP
import int_slack as I
S=10**9
ri=int(sys.argv[1]); infl=float(sys.argv[2]) if len(sys.argv)>2 else 1.03
row=I.load(ri); target,lo,hi,params,k,tree=row
rows=LP.load('/home/claude/src/hexagon/v2src/anc/data.json'); r=rows[ri]
t=LP.grid(900)
orc=LP.Oracle(t,r['lo'],r['hi'],Rf)
caps=[];rhos=[];info=[]
for j,wd in enumerate(r['wins']):
    beta,gam=LP.window_funcs(wd['w'],wd['b'],t,Rf)
    am,_=LP.supabs(orc,beta,24); gm,_=LP.supabs(orc,gam,24)
    pr=max(orc.sup(np.real(beta))[0],orc.sup(-np.real(beta))[0])
    a,g,p0=am*infl,gm*infl,pr*infl
    res=LP.lemma3_min(a,g,wd['w'],wd['b'],Rf)
    caps.append((int(a*S)+1,int(g*S)+1,int(p0*S)+1))
    if res:
        rho,rr,eta=res
        rhos.append((int(rho*S)+1,int(rr*S)+1))
    else:
        rhos.append(None)
    info.append((j,bool(res),round(a,5),round(res[0] if res else 0,5)))
t0=time.time()
box,roots,theta,kk,tree,params2=I.setup(row,caps=caps,rhos=[x if x else None for x in rhos])
bad=[j for j,rt in enumerate(roots) if rt[0]=='FAIL']
print('R=%s rect %d windows %d, failing windows (integer root check): %s'%(os.environ['HEX_R'],ri,len(roots),[(j,roots[j][1][:40]) for j in bad]),flush=True)
res=[]
for w in sorted(tree,key=len):
    s=I.slack(w,tree[w],roots,theta,box,kk)
    res.append((w,s))
    print('  leaf %-28s n=%2d stored mu0=%7d  integer slack at new R: %s'%(w,len(w),tree[w][3],s),flush=True)
npass=sum(1 for w,s in res if s and s>0)
print('SUMMARY rect',ri,'leaves',len(res),'pass',npass,'fail',[w for w,s in res if not s],'time %.0fs'%(time.time()-t0))
json.dump(dict(R=os.environ['HEX_R'],rect=ri,caps=caps,rhos=rhos,slacks=res),open('/home/claude/w22/logs/recert-%d-%s.json'%(ri,os.environ['HEX_R'].replace('/','_')),'w'))
