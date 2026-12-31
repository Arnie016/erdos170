"""Damaged trees must be rejected. usage: python3 -B corrupt_tree_test.py PIECE"""
import sys,json,copy,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tree_piece import *
n=sys.argv[1]; c=HERE.parent/'cells'/('cell-%s.json'%n); t=json.load(open(HERE.parent/'trees'/('tree-%s.json'%n))); bad=0
def drop(x): del x['leaves'][sorted(x['leaves'])[-1]]
def dup(x): x['leaves']['1111']=x['leaves']['11110']
def slack(x): x['leaves']['111110'][3]*=50
for label,want,edit in (('untouched',True,lambda x:None),('one leaf removed',False,drop),('overlapping prefix added',False,dup),('slack of one leaf raised 50 times',False,slack)):
    x=copy.deepcopy(t); edit(x)
    with tempfile.NamedTemporaryFile('w',suffix='.json',delete=False) as f: json.dump(x,f)
    got=verify(c,f.name); Path(f.name).unlink(); bad+=got!=want; log(n,label,'accepted' if got else 'rejected','as expected' if got==want else 'UNEXPECTED')
log('unexpected outcomes',bad)
