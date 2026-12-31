"""Exact verification of one leaf in a K-moment cell with the authors' integer modules (root(), branch(),
check_slope(), control.lag/approx) and the BoxK acceptance test.  R is read from HEX_R.
usage: HEX_R=num/den python3 exact_cell.py cert.npy"""
import sys,os,json,time,numpy as np
sys.path.insert(0,'/home/claude/w23/programs/hexmod')
import control as c, rules as m
from balls import *
from boxk import BoxK
S=10**9
def hcol(den,om_num,om_den=1):
    om=rat(om_num,om_den); ratio=(c.T/om).sq()
    return [c.approx(ratio*u/d)[0] for (u,_),d in zip(c.lag(om,0),den,strict=True)]+[0]
def ints(z): return [int(round(z.real*S)),int(round(z.imag*S))]
def up_i(x): return int(np.ceil(x*S))
def build(cert,rect_lo,rect_hi):
    den,h,theta=c.common()
    lo=list(rect_lo); hi=list(rect_hi); H=list(h)
    for (om,lo_r,hi_r,slo,shi) in cert['info']:
        H.append(hcol(den,int(float(om)))); lo.append(int(round(slo*S))); hi.append(int(round(shi*S)))
    box=BoxK(H,lo,hi)
    params=[]
    for w in cert['wins']:
        params.append([int(round(w['w'].real*S)),int(round(w['w'].imag*S)),int(round(w['b'].real*S)),int(round(w['b'].imag*S)),
                       up_i(w['a']),up_i(w['g']),up_i(w['p0']),up_i(w['rho']),up_i(w['r'])])
    return den,theta,box,params,lo,hi
def leaf_from(cert,n):
    cs=[ints(v) for v in cert['c'][:n]]+[ints(cert['C'])]
    adj=[]
    for (kind,l),arr in cert['u'].items():
        co=[ints(v) for v in arr[:n]]
        while co and co[-1]==[0,0]: co.pop()
        if not co: continue
        idx=0 if kind=='slack' else (l if kind=='m' else -l)
        adj.append([idx,co])
    return [cs,int(round(cert['Y']*S)),adj,1]
def slack(word,leaf,roots,theta,box,k):
    cs,Y,adj,_=leaf
    def ok(mu0):
        try: m.branch(word,[cs,Y,adj,mu0],roots,theta,box,k); return True
        except ArithmeticError: return False
    if not ok(1): return 0
    lo,hi=1,2
    while ok(hi): lo=hi; hi*=4
    while hi-lo>max(1,lo//50):
        mid=(lo+hi)//2
        if ok(mid): lo=mid
        else: hi=mid
    return lo
if __name__=='__main__':
    cert=np.load(sys.argv[1],allow_pickle=True).item()
    rows=json.load(open('/home/claude/src/hexagon/v2src/anc/data.json')); row=rows[53]
    k=row[4]; n=len(cert['wins']); word='1'*n
    t0=time.time()
    den,theta,box,params,lo,hi=build(cert,row[1],row[2])
    print('R =',os.environ.get('HEX_R'),'| cell (units 1e-9): lo',lo,'hi',hi,'| moments: 25, 57,',[i[0] for i in cert['info']],'| lag columns',box.n,flush=True)
    m.check_slope(box,k); print('slack cap E[2-k 1*]>0 with k=%d: PASS'%k,flush=True)
    roots=[]
    for j,p in enumerate(params):
        try: roots.append(m.root(p,den,box))
        except ArithmeticError as e:
            print('window',j,'FAILS exact check:',str(e)[:100]); sys.exit(2)
    print('all %d windows pass the exact Lemma-3 and cap checks (%.0fs; %d sign queries, %d LP proposals)'%(n,time.time()-t0,box.queries,box.lps),flush=True)
    leaf=leaf_from(cert,n)
    s=slack(word,leaf,roots,theta,box,k)
    print('LEAF %s (n=%d): exact integer slack = %d e-9  -> %s  (%.0fs total; %d queries, %d LPs)'%(word,n,s,'PASS' if s>0 else 'FAIL',time.time()-t0,box.queries,box.lps),flush=True)
    out=dict(R=os.environ.get('HEX_R'),rect=53,cell_lo=lo,cell_hi=hi,moments=[25,57]+[float(i[0]) for i in cert['info']],k=k,params=params,word=word,leaf=[leaf[0],leaf[1],leaf[2],max(s,1)],exact_slack=s)
    json.dump(out,open(sys.argv[1].replace('.npy','.exact.json'),'w'))
