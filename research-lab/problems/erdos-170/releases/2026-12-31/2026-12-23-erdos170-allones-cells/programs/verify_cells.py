"""Exact re-check of saved pieces, from their integers alone (no separator LP is run), and of how they cover the cells.
Per piece: slack cap, all windows, and the leaf at its certified slack, or emptiness. Then, for each outstanding cell,
the good pieces must be the whole cell or tile its certified E h137 range without gaps.
usage: python3 -B verify_cells.py [--cover-only] [--part K N] [--out FILE]"""
import json,sys,time,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from allones_cell import *
ap=argparse.ArgumentParser(); ap.add_argument('--cover-only',action='store_true'); ap.add_argument('--part',type=int,nargs=2,default=(0,1)); ap.add_argument('--cells',default=str(HERE.parent/'cells')); a=ap.parse_args()
cov=json.load(open(COVER)); raw=json.load(open(DATA))[53]; e=cov['edges']; files=sorted(Path(a.cells).glob('cell-*.json')); recs=[json.loads(f.read_text()) for f in files]
def slabs_ok(d):
    i,j=d['cell']; s=d['slabs']; return s[0]==[42,e[0][i],e[0][i+1]] and s[1]==[65,e[1][j],e[1][j+1]] and len(s)<=3 and (len(s)==2 or s[2][0]==137)
if not a.cover_only:
    bad=0; todo=[(f,d) for f,d in zip(files,recs) if d['status'] in ('PASS','EMPTY_EXACT')][a.part[0]::a.part[1]]; t0=time.time()
    for f,d in todo:
        ok=slabs_ok(d); den,theta,box,lo,hi=exact_box(raw,d['slabs'])
        if d['status']=='EMPTY_EXACT': ok=ok and proven_empty(box)
        else:
            ok=ok and d['cell_lo']==lo and d['cell_hi']==hi and d['k']==raw[4] and d['word']=='1'*len(d['params']) and d['certified_slack']>0
            try: EX.m.check_slope(box,d['k']); roots=[EX.m.root(p,den,box) for p in d['params']]; ok=ok and check_leaf(d['word'],d['leaf'],roots,theta,box,d['k'],d['certified_slack'])
            except ArithmeticError: ok=False
        bad+=not ok; log(f.name,'OK' if ok else 'BAD','%.0fs'%(time.time()-t0))
    log('pieces checked',len(todo),'bad',bad)
full=[];part=[];none=[]
for c in cov['cells']:
    ij=[c['i'],c['j']]
    if c['m']>0 or ij==[4,4]: continue
    P=[d for d in recs if d['cell']==ij and d['status'] in ('PASS','EMPTY_EXACT') and slabs_ok(d)]
    if any(len(d['slabs'])==2 for d in P): full.append(ij); continue
    end=lo137=c['range137']['lo']; hi137=c['range137']['hi']; done=0; last=lo137
    for l,u in sorted(d['slabs'][2][1:] for d in P):
        done+=max(0,u-max(l,last)); last=max(last,u)
        if l<=end: end=max(end,u)
    (full if end>=hi137 else part if P else none).append(ij)
log('cells with a whole all-ones certificate',len(full),'partly covered',len(part),part,'uncovered',len(none),none)
