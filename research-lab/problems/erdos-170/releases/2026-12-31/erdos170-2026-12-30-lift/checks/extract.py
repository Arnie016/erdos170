"""Extract integer H values via archived software, separately audited in verify71.py."""
import os,sys,hashlib
from pathlib import Path
p=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(p/'inputs'))
os.environ['HEX_R']='6091/2500'
import control
D,(X,Y),_=control.common()
assert len(D)==2446 and X[-1]==Y[-1]==0 and control.COST.x+control.COST.e==2853950952968340477122819290111903193
raw=''.join('%d %d\n'%(x,y) for x,y in zip(X,Y,strict=True)).encode()
file=p/'results/H.txt'
if not file.exists():
    f=os.statvfs(p)
    assert f.f_bavail*f.f_frsize>16500000000+len(raw)
    with file.open('xb') as out:out.write(raw)
assert file.read_bytes()==raw
print('H.txt',len(X),'rows, star last. SHA256',hashlib.sha256(raw).hexdigest())
