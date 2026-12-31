"""Verify the local private review bundle without loading project code."""
from pathlib import Path
import hashlib,re
root=Path(__file__).resolve().parents[1]
if not __debug__:raise RuntimeError("Assertions required")
manifest=root/'SHA256SUMS'
count=0
for line in manifest.read_text().splitlines():
 h,f=line.split('  ',1)
 p=root/f
 assert p.resolve().is_relative_to(root.resolve()) and p.is_file() and not p.is_symlink()
 assert hashlib.sha256(p.read_bytes()).hexdigest()==h,f
 count+=1
print('verified SHA-256 entries',count)
st=(root/'logs/trees.log').read_text().splitlines()
a=[v.split() for v in st if 'complete tree' in v]
b=[v.split() for v in st if 'all ones' in v]
expected={(15,0),(70,0),(71,0),(71,59),(74,0),(75,0)}
assert {(int(x[3]),int(x[4])) for x in a}==expected and len(a)==6
assert {(int(x[1]),int(x[4]),x[5]) for x in b}=={(i,z,kind) for i,z in expected for kind in (['True'] if z else ['True','False'])}
assert len(b)==11 and sum(int(x[9]) for x in b)==67830840
assert all(int(x[6])>0 for x in b) and max(int(x[10]) for x in b)==109
assert sum(int(x[7]) for x in a)==75655 and sum(int(x[5]) for x in a)==162
print('tree receipts',len(a),'window uses',sum(int(x[5]) for x in a),'all-ones comparisons',sum(int(x[9]) for x in b))
for name in ('Verified','Distances','LawNumbers','Rulers11'):
 src=(root/'lean'/(name+'.lean')).read_text()
 assert not re.search(r'\b(sorry|admit|native_decide|axiom|unsafe)\b',src)
logs=[(root/'logs'/('lean-'+s+'.log')).read_text() for s in ('verified','distances','numbers','rulers','tag','port')]
assert all('Lean (version 4.31.0' in l and 'sorryAx' not in l and 'error:' not in l for l in logs)
assert logs[0].count('Local170.Bands.r')==10 and 'Local170.reject' in logs[0]
print('checked saved log and source consistency. This is not a Lean rebuild.')
