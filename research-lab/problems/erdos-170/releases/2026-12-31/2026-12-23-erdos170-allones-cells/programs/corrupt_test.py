"""Damaged copies of saved certificates must be rejected; the untouched copy must pass. usage: python3 -B corrupt_test.py CELLFILE..."""
import sys,json,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from allones_cell import *
raw=json.load(open(DATA))[53]
def ok(d):
    try:
        den,theta,box,lo,hi=exact_box(raw,d['slabs'])
        if d['cell_lo']!=lo or d['cell_hi']!=hi or d['k']!=raw[4] or d['word']!='1'*len(d['params']) or d['certified_slack']<=0: return False
        EX.m.check_slope(box,d['k']); roots=[EX.m.root(p,den,box) for p in d['params']]
        return check_leaf(d['word'],d['leaf'],roots,theta,box,d['k'],d['certified_slack'])
    except ArithmeticError: return False
fails=0
for f in sys.argv[1:]:
    d=json.load(open(f)); mg=d['float_margin']; name=Path(f).name
    def case(label,want,edit):
        global fails
        x=copy.deepcopy(d); edit(x); got=ok(x); fails+=got!=want; log(name,label,'accepted' if got else 'rejected','as expected' if got==want else 'UNEXPECTED')
    case('untouched',True,lambda x:None)
    case('slack raised past the float margin',False,lambda x:x.update(certified_slack=int(1.5*mg*S9)+20000))
    def cap(x): x['params'][5][4]=int(x['params'][5][4]*0.8)
    case('cap of window 5 cut by 20%',False,cap)
    def flip(x): c=x['leaf'][0]; c[-1]=[-c[-1][0],-c[-1][1]] if isinstance(c[-1],(list,tuple)) else -c[-1]
    case('sign of the cost multiplier flipped',False,flip)
    def box2(x):
        x['slabs'][0][1]-=60_000_000; x['slabs'][0][2]+=60_000_000; x['cell_lo'][2]=x['slabs'][0][1]; x['cell_hi'][2]=x['slabs'][0][2]
    case('cell made wider by 0.12 in E h42',False,box2)
log('unexpected outcomes',fails)
