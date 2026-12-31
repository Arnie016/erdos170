"""Exact checks for the physical-distance interpretation of the historical relaxed laws."""
import sys,math,json,hashlib
from pathlib import Path
from fractions import Fraction as F
from itertools import product,combinations
from collections import Counter
if not __debug__:raise RuntimeError("Assertions required")
root=Path(__file__).resolve().parents[1]
raw=(root/'inputs/lag-witness.json').read_bytes()
assert hashlib.sha256(raw).hexdigest()=='00dbd737bd8436c4fe8aaf6b86bfae5c8732f2b249db4655b8eecdf1bbd27d7a'
p=json.loads(raw,parse_float=F)
R=F(6091,2500); theta=F('4.478');eps=F(1,10**8);g=100*eps
assert F(p['R'])==R and p['n']==20 and p['features']=='paper'
# Taylor through degree 31, absolute real remainder at most theta^32/32!
a=sum((-1)**k*theta**(2*k+1)/math.factorial(2*k+1) for k in range(16))
e=theta**32/math.factorial(32)
assert F('.00198')<R-2+2*(a-e)/theta<R-2+2*(a+e)/theta<F('.002')
assert theta*F('1.002')/2<F('2.25')
assert F('2.25')**2/6<1-F('.15') and 2*(F('.15')*theta/2)**2>F(1,8)
assert (8*g)**2/8*F(1,10**7)/F('.002')==F(4,10**16)
laws={}
for k,pair in enumerate(p['pairs']):
 f=tuple(sorted(pair['law'],key=lambda q:-1 if q[0]=='*' else q[0]))
 laws.setdefault(tuple(map(tuple,f)),k)
totals=[]; rows=[];trips=[];distances=[]; normalized=set(); lean=[]; D=10**21
def exact(q):
 assert q.denominator==1
 return int(q)
for i,(f,index) in enumerate(laws.items()):
 assert len(dict(f))==len(f) and all(w>0 for _,w in f)
 mass=sum(w for t,w in f);totals.append(mass)
 normalized.add(tuple((t,w/mass) for t,w in f))
 coords=[t for t,w in f if t!='*']
 assert 2<=len(coords)<=3 and min(coords)>10*g and max(coords)<=F('1.002')
 distances.extend(abs(t-u) for t,u in combinations(coords,2))
 trips.extend(abs(t+u-v) for t,u,v in product(coords,repeat=3))
 def beta(t):
  return F('.00198')*F(9,10)*(dict(f)[t]/mass)/min(2,theta**2*(t+eps)**2/2)
 coords.sort(key=beta,reverse=True)
 x,y=coords[:2]
 outside=2*beta(x)*beta(y)/(25*R)-16*eps
 assert outside>F(1,10**7)
 rows.append((outside,i,index,x,y))
 star=exact(dict(f).get('*',F(0))*10**28)
 pairs=','.join('(%d,%d)'%(exact(t*D),exact(dict(f)[t]*10**28)) for t in coords)
 lean.append('theorem law%02d : ok %d [%s] = true := by decide +kernel'%(i,star,pairs))
assert min(trips)>3*g and min(distances)>20*g and len(normalized)==len(laws)==66
print('pairs and laws',len(p['pairs']),len(laws),'locations per law',Counter(len([t for t,w in f if t!="*"]) for f in laws))
print('nonunit law masses',sum(x!=1 for x in totals),'min and max',min(totals),max(totals),'outer total',sum(v['weight'] for v in p['pairs']))
print('nonstar minimum',min(t for f in laws for t,w in f if t!='*'))
print('spacing',len(distances),min(distances),'triangle gaps',len(trips),min(trips))
print('worst H lower bound, law, first pair, centers',*[str(q) for q in min(rows)])
print('worst H lower bound decimal',float(min(rows)[0]))
t='\n'.join(lean)+'\n'
if '--emit' in sys.argv:
 print(t,end='')
else:
 s=(root/'lean/LawNumbers.lean').read_text()
 assert t in s and s.count('theorem law')==66
 print('matched all exact Lean inputs')
