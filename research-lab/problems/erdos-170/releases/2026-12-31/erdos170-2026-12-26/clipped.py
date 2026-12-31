"""Re-score only the part not ruled out by the verified Fourier polygon.
Run envelope.py --verify first. No edits to original data. Bounds rounded outwards.
"""
from survey import *
import envelope
from repair import trial
def select(i):
    document=json.loads((HOME/'envelope.json').read_text())
    assert document['input']==SHA and document['target']==RAT
    rec=document['map']['rectangles'][i]
    assert rec['id']==i and 0<rec['retained']<1
    L=rec['box'][:2];U=rec['box'][2:]
    assert all(a<=b<d<=e for a,b,d,e in zip(rows[i][1],L,U,rows[i][2]))
    rows[i][1]=L;rows[i][2]=U
    return hashlib.sha256((HOME/'envelope.json').read_bytes()).hexdigest()
def fitclip(i):
    ref=select(i)
    f=HOME/'clipped'/f'{i:03}.json'
    if not f.exists():
        z=run(i,True);z['envelope']=ref;put(f,z)
    d=json.loads(f.read_text())
    print(i,d['counts'],d['wall'],flush=True)
    if 'blocked' not in d['counts'] and 'rejected' in d['counts']:
        trial(i,'none','clipped')
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):fitclip(i)
