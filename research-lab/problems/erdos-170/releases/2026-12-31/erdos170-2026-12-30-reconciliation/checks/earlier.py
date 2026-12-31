from pathlib import Path
from fractions import Fraction as Q
import sys,json,hashlib
if not __debug__:raise RuntimeError('Assertions required')
base=Path(__file__).resolve().parents[1]/'inputs'
r=json.loads((base/'earlier-screens.json').read_bytes())["rows"]
p=json.loads((base/'lag-witness.json').read_bytes(),parse_float=Q)
m={}
for t in p["pairs"]:
 k=tuple(map(tuple,t["law"]));m[k]=m.get(k,0)+t["weight"]
assert len(r)==len(m)==66
assert all(v==Q(a["weight"]) and i==a["index"] for i,(v,a) in enumerate(zip(m.values(),r)))
print('Recorded previous counts, matched by raw index and sum of pair weights')
print(sum(z["old_c1"] or z["old_c2"] for z in r),sum(z["exact_c1"] or z["old_c2"] for z in r),sum(z["shell"] for z in r))
print('original survivors',[z["index"] for z in r if not (z["old_c1"] or z["old_c2"])])
print('This check does not recertify the two original predicates.')
