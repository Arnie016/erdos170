"""Exact rational tail upper bound for recovered law witness; no LP or new bound."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
from math import factorial,sqrt,sin
import json
HERE=Path(__file__).resolve().parent
data=HERE.parent/'2026-12-23-erdos170-weekly-b/data/witness-exactprice-R6091_2500-n20-paper.json'
R=F(6091,2500); theta=F('4.478'); S=10**12
d=json.load(data.open(),parse_float=Decimal)
def sinbounds(x):
  s=sum((-1)**k*x**(2*k+1)/factorial(2*k+1) for k in range(25)); e=abs(x)**51/factorial(51)
  return s-e,s+e
def db(z,t):
  a,b=sinbounds(z*t/2)
  return 2*(min(abs(a),abs(b))**2 if a*b>0 else 0),2*max(abs(a),abs(b))**2
delta=R-2+2*sinbounds(theta)[0]/theta
laws={}
for p in d['pairs']:
  key=tuple((t,F(w)) for t,w in p['law']); laws[key]=laws.get(key,F(0))+F(p['weight'])
# Rational certificate to minimum paired cell sum for even m.
# ell_r=floor(S*V_r)/S rigorously via integer square root;
# monotone z_i approximates waterfilled solution, downward quantization.
from math import isqrt
def shell(m):
  n=m//2
  ell=[F(isqrt(4*r*S*S*R.denominator//(m*R.numerator)),S) for r in range(n+1)]
  approx=[2*sqrt(r/(float(R)*m)) for r in range(n+1)]
  dd=[approx[i+1]-approx[i] for i in range(n)]
  j=next(j for j in range(n) if (1-approx[j])/(n-j)>=dd[j])
  c=(1-approx[j])/(n-j)
  z=[F(int(x*S),S) for x in dd[:j]+[c]*(n-j)]
  assert all(z[i]>=z[i+1]>=0 for i in range(n-1))
  # Lower bound R*L, valid with no floating assumptions on z beyond monotonicity.
  return R*(2*sum((z[i-1]-z[i])*ell[i] for i in range(1,n))+2*z[-1]-sum(v*v for v in z))/2
ms=list(range(4,202,2))+[250,500,1000,2000]
lower={m:shell(m) for m in ms}
rows=[]
for i,(law,w) in enumerate(laws.items()):
  s=sum(v for t,v in law)
  atoms=[(F(t),v/s) for t,v in law if t!='*']
  # Lower bound on excess mass contribution of each atom.
  tail=[(t,F(int(delta*v/db(theta,t)[1]*S),S)) for t,v in atoms]
  old_c1=sum(delta*v*2/(theta*t)**2 for t,v in atoms)>R-2
  exact_c1=sum(v for t,v in tail)>R-2
  # Same prior C2 scan, conservative exact G upper at candidate minimum.
  tf=[(float(t),float(v)*float(delta)/sin(float(theta*t/2))**2) for t,v in atoms]
  def qf(z): return (float(R)-2+(2*sin(z)/z if z else 2)-sum(c*sin(z*t/2)**2 for t,c in tf))/float(R)
  v,j=min((qf(i/20),i) for i in range(801)); z=F(j,20)
  old_c2=False
  if v<-1e-10 and j:
    upper=R-2+2*sinbounds(z)[1]/z-sum(v*delta*db(z,t)[0]/db(theta,t)[1] for t,v in atoms)
    old_c2=upper<0
  # lambda([0,1/m]) <= R-2+2/m - every positive excess tail atom.
  gaps=[(lower[m]-(R-2+F(2,m)-sum(v for t,v in tail if t>F(1,m))),m) for m in ms]
  gap,m=max(gaps)
  rows.append(dict(index=i,weight=str(w),old_c1=old_c1,old_c2=old_c2,exact_c1=exact_c1,shell=gap>0,gap=str(gap),m=m))
def stats(predicate):
  a=[r for r in rows if predicate(r)];return len(a),float(sum(F(r['weight']) for r in a)/sum(laws.values()))
for label,p in [('prior C1/C2',lambda r:r['old_c1'] or r['old_c2']),('stronger C1',lambda r:r['exact_c1']),('shell',lambda r:r['shell']),('shell beyond prior',lambda r:r['shell'] and not(r['old_c1'] or r['old_c2'])),('shell beyond stronger C1 and prior C2',lambda r:r['shell'] and not(r['exact_c1'] or r['old_c2']))]:
  print(label,stats(p))
new=[r for r in rows if r['shell'] and not(r['exact_c1'] or r['old_c2'])]
if new:
  v=max(new,key=lambda r:F(r['gap'])); print('largest additional proved gap',v['index'],v['m'],float(F(v['gap'])))
(HERE/'shell-results.json').write_text(json.dumps(dict(R=str(R),ms=ms,rows=rows),indent=2))
