"""Exact checker of rectangle 180 with the original integer modules, using stored caps.
Exit 0 only if 14/14 prefix leaves pass (not a global proof)."""
import sys,json,os,copy
from pathlib import Path
from fractions import Fraction
import int_slack as I
import rules as M
D=Path(__file__).resolve().parent.parent
assert os.environ.get('HEX_R')=='6091/2500'
d=json.loads((D/'data/recert-180-6091_2500.json').read_text())
assert d['rect']==180 and d['R']=='6091/2500'
box,roots,theta,k,tree,params=I.setup(I.load(180),caps=d['caps'],rhos=d['rhos'])
assert len(roots)==9 and not any(r[0]=='FAIL' for r in roots)
patch={}
for p in sorted((D/'data').glob('leaf180-*.json'))+sorted((D/'data').glob('features-*.json')):
    lf=json.loads(p.read_text())
    if lf['exact_slack'] and (lf['word'] not in patch or lf['exact_slack']>patch[lf['word']]['exact_slack']): patch[lf['word']]=lf
W=list(tree)
assert len(W)==14 and all(w.startswith('1') for w in W)
assert all(not b.startswith(a) for a in W for b in W if a!=b)
assert sum(Fraction(1,2**len(w)) for w in W)==Fraction(1,2)
intervals=sorted((int(w,2)*2**(9-len(w)),(int(w,2)+1)*2**(9-len(w))) for w in W)
assert intervals[0][0]==256 and intervals[-1][1]==512 and all(a[1]==b[0] for a,b in zip(intervals,intervals[1:]))
print('9 windows PASS; 14 tree prefixes cover exactly [256,512)',flush=True)
passing=0
for w in sorted(W,key=lambda w:(len(w),w)):
    lf=patch.get(w)
    raw=lf['leaf'] if lf else tree[w]
    margin=lf['exact_slack'] if lf else dict(d['slacks'])[w]
    try:
        M.branch(w,[*raw[:3],max(1,margin)],roots,theta,box,k)
        passing+=1
        print(w,'PASS margin',max(1,margin),'new',lf is not None,flush=True)
    except ArithmeticError:
        print(w,'FAIL',flush=True)
for w,lf in patch.items():
    def passes(raw,margin):
        try: M.branch(w,[*raw[:3],margin],roots,theta,box,k);return True
        except ArithmeticError:return False
    assert not passes(tree[w],1)
    assert not passes(lf['leaf'],4*lf['exact_slack'])
    zero=copy.deepcopy(lf['leaf']);zero[0]=[[0,0] for _ in zero[0]];zero[2]=[]
    assert not passes(zero,1)
    print(w,'three corruption tests rejected',flush=True)
print(f'{passing}/14 leaves PASS',flush=True)
sys.exit(passing!=14)
