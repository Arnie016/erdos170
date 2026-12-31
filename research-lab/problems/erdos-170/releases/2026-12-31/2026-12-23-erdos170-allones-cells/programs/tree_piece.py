"""The other leaves of the published prefix tree of rectangle 53, for one saved piece and that piece's own windows.
For each word: first the centre cell's saved coefficients (no LP), then, if the exact test refuses them, coefficients
from a float LP for this piece. Acceptance is always the authors' exact branch() with BoxK.
With 20 windows the tree is cut at depth 20: its all-ones leaf is 1^20, already in the piece file.
usage: python3 -B tree_piece.py CELLFILE [--out DIR] [--verify TREEFILE]"""
import sys,json,time,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from allones_cell import *
DONOR=WB/'data/cell4-6091_2500-n21-paper-42-0.5-0.1_65-0.5-0.1.tree.json'
def words_for(nv,tree):
    return [w for w in sorted(tree,key=lambda w:(len(w),w)) if len(w)<=nv and w!='1'*nv]
def complete(words,nv):
    """prefix-free, all start with 1, and together with 1^nv they cover every word of length nv that starts with 1"""
    ws=words+['1'*nv]; pf=all(not(a!=b and b.startswith(a)) for a in ws for b in ws)
    return pf and len(set(ws))==len(ws) and all(w[0]=='1' for w in ws) and sum(2**(nv-len(w)) for w in ws)==2**(nv-1)
def setup(d,raw):
    den,theta,box,lo,hi=exact_box(raw,d['slabs']); assert d['cell_lo']==lo and d['cell_hi']==hi and d['k']==raw[4] and d['word']=='1'*len(d['params'])
    EX.m.check_slope(box,d['k']); return den,theta,box,[EX.m.root(p,den,box) for p in d['params']]
def test(word,leaf,mu,roots,theta,box,k): return check_leaf(word,leaf,roots,theta,box,k,mu)
def float_windows(params):
    out=[]
    for p in params:
        w=dict(w=complex(p[0],p[1])/S9,b=complex(p[2],p[3])/S9,**{q:v/S9 for q,v in zip(('a','g','p0','rho','r'),p[4:])}); w.update(LP.window_full(w,R)); out.append(w)
    return out
def run(path,out):
    t0=time.time(); d=json.load(open(path)); raw=json.load(open(DATA))[53]; donor=json.load(open(DONOR)); nv=len(d['params'])
    den,theta,box,roots=setup(d,raw); words=words_for(nv,raw[5]); assert complete(words,nv)
    log('%s: %d windows, %d other leaves (%.0fs)'%(Path(path).name,nv,len(words),time.time()-t0)); leaves={}; how={}; orc=wins=None
    for w in words:
        t1=time.time(); lf=donor['tree'][w]; got=0; via='centre-cell coefficients'
        for f in (0.5,0.1,0.02):
            mu=int(donor['slacks'][w]*f)
            if test(w,lf,mu,roots,theta,box,d['k']): got=mu; break
        if not got:
            via='own LP'
            if orc is None: orc=make_oracle(LP.load(DATA)[53],LP.grid(450),d['slabs']); wins=float_windows(d['params'])
            S=CT.Sep(orc,LP.grid(450),R,wins[:len(w)],w,d['k'],[],0.62,np.linspace(0,1,121)); best,fin=CT.solve_refined(S,np.linspace(0,1,1001),rounds=4,verbose=False)
            if fin is not None and fin['pool_margin']>0:
                lf=EX.leaf_from(dict(C=fin['C'],c=fin['c'],u=fin['u'],Y=0.62),len(w))
                for f in (0.9,0.7,0.4,0.1):
                    mu=max(1,int(f*fin['pool_margin']*S9))
                    if test(w,lf,mu,roots,theta,box,d['k']): got=mu; break
        leaves[w]=[lf[0],lf[1],lf[2],max(got,1)]; how[w]=[via,got]
        log('  %-22s %-24s slack %9d e-9 %s %.0fs'%(w,via,got,'PASS' if got else 'FAIL',time.time()-t1))
    ok=all(v[1]>0 for v in how.values()) and d['status']=='PASS'
    rec=dict(piece=Path(path).name,status='WHOLE_TREE' if ok else 'INCOMPLETE',windows=nv,words=len(words),leaves=leaves,how=how,seconds=round(time.time()-t0,1))
    (Path(out)/Path(path).name.replace('cell-','tree-')).write_text(json.dumps(rec)); log('DONE',rec['status'],'%d of %d other leaves pass, %.0fs'%(sum(v[1]>0 for v in how.values()),len(words),rec['seconds']))
def verify(path,tree):
    d=json.load(open(path)); raw=json.load(open(DATA))[53]; t=json.load(open(tree)); nv=len(d['params']); den,theta,box,roots=setup(d,raw)
    ok=t['piece']==Path(path).name and complete(list(t['leaves']),nv) and d['certified_slack']>0 and check_leaf(d['word'],d['leaf'],roots,theta,box,d['k'],d['certified_slack'])
    for w,l in t['leaves'].items(): ok=ok and l[3]>0 and check_leaf(w,l,roots,theta,box,d['k'],l[3])
    log(Path(path).name,'WHOLE TREE OK' if ok else 'BAD'); return ok
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('cell'); ap.add_argument('--out',default=str(HERE.parent/'trees')); ap.add_argument('--verify'); a=ap.parse_args()
    if a.verify: sys.exit(0 if verify(a.cell,a.verify) else 1)
    Path(a.out).mkdir(exist_ok=True); run(a.cell,a.out)
