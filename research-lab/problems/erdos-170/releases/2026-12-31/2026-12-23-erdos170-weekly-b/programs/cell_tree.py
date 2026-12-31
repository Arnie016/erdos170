"""Whole factor-sign tree of rectangle 53 inside ONE multi-moment cell at R (HEX_R), exact integer checks.
Windows and the all-ones leaf come from a saved cell4 certificate; every other leaf of the published prefix tree
is re-optimised by float LP for this cell's windows and then tested by the authors' exact branch() with BoxK."""
import sys,os,json,time,numpy as np
sys.path.insert(0,'/home/claude/w23/programs')
import lawlp as LP, cert as CT
import exact_cell as EX
m=EX.m
if __name__=='__main__':
    path=sys.argv[1]; cert=np.load(path,allow_pickle=True).item()
    num,den_=map(int,os.environ['HEX_R'].split('/')); R=num/den_
    rows=LP.load('/home/claude/src/hexagon/v2src/anc/data.json'); r=rows[53]
    raw=json.load(open('/home/claude/src/hexagon/v2src/anc/data.json'))[53]; k=raw[4]
    t=LP.grid(450); orc=LP.Oracle(t,r['lo'],r['hi'],R)
    for (om,lo_r,hi_r,slo,shi) in cert['info']:
        vec=np.r_[LP.hom(float(om),t),0.0]; orc.A=np.vstack([orc.A,vec,-vec]); orc.b=np.r_[orc.b,shi,-slo]
    wins=cert['wins']; nw=len(wins)
    t0=time.time()
    den,theta,box,params,lo,hi=EX.build(cert,raw[1],raw[2])
    m.check_slope(box,k)
    roots=[m.root(p,den,box) for p in params]
    print('R=%s cell lo %s hi %s: %d windows pass exact checks (%.0fs)'%(os.environ['HEX_R'],lo,hi,nw,time.time()-t0),flush=True)
    words=sorted(raw[5].keys(),key=lambda w:(len(w),w)); res={}
    leaves={}
    for w in words:
        t1=time.time(); n=len(w)
        if w=='1'*nw:
            c=cert
        else:
            S=CT.Sep(orc,t,R,wins[:n],w,k,[],0.62,np.linspace(0,1,121))
            best,fin=CT.solve_refined(S,np.linspace(0,1,1001),verbose=False)
            if fin is None:
                print('LEAF %-24s float LP found no separator'%w,flush=True); res[w]=None; continue
            c=dict(C=fin['C'],c=fin['c'],u=fin['u'],Y=0.62,wins=wins[:n],info=cert['info'])
            print('   %-24s float pool margin %.3e'%(w,fin['pool_margin']),flush=True)
        leaf=EX.leaf_from(c,n)
        s=EX.slack(w,leaf,roots,theta,box,k)
        res[w]=s; leaves[w]=[leaf[0],leaf[1],leaf[2],max(s,1)]
        print('LEAF %-24s n=%2d exact integer slack %9d e-9 %s (%.0fs)'%(w,n,s,'PASS' if s>0 else 'FAIL',time.time()-t1),flush=True)
    ok=all(v and v>0 for v in res.values())
    # prefix-tree completeness (same test as the authors' verify(): visited leaves partition all words starting with 1)
    cnt=sum(2**(nw-len(w)) for w in words)
    print('SUMMARY: %d/%d leaves pass exactly; words covered %d of %d; %s (%.0fs)'%(sum(1 for v in res.values() if v and v>0),len(words),cnt,2**(nw-1),'COMPLETE CELL CERTIFICATE' if ok and cnt==2**(nw-1) else 'incomplete',time.time()-t0),flush=True)
    json.dump(dict(R=os.environ['HEX_R'],rect=53,cell_lo=lo,cell_hi=hi,moments=[25,57]+[float(i[0]) for i in cert['info']],k=k,params=params,tree=leaves,slacks=res),open(path.replace('.npy','.tree.json'),'w'))
