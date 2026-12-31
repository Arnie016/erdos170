"""Rebuild the endpoint decisions from signed archived rows, then compare Lean literals.
No imports from the project. No solver. Uses exact Fractions. Run from anywhere.
"""
import sys,os
if not __debug__:raise SystemExit("Assertions required")
from fractions import Fraction as F
import json, math, hashlib
from pathlib import Path
HOME=Path(__file__).resolve().parents[1]
source=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else HOME.parent/'erdos170-2026-12-26'/'joint'
os.chdir(source)
S=10**9
D=F(28539,10**6)
def load(tag,i):
 p=Path(tag)/('%03d.json'%i)
 x=p.read_bytes()
 assert hashlib.sha256(x).hexdigest() ==pins[str(p)]
 return json.loads(x)
pins={s.split(None,1)[1].strip().removeprefix('./'):s.split()[0] for s in open('SHA256SUMS') if s.strip()}
def read(i):
 lo=load('restricted' if i==71 else 'lower',i)
 hi=load('upper',i)
 assert D<=(F(2*(lo['star_charge']-1),S*S*lo['joint']['z']))
 for d in [hi,lo]:
  p=d['joint']
  assert d['rect']==i==p['rect'] and d['target']==p['target']=='6091/2500'
  assert len(p['T'])==len(p['bins'])+1==11
  assert p['input']=='6b306a958003e399eb33fd11f933c1a1d476145b262b5e15ff76d4dd41f87257'
  assert d['inequalities']['margin_units']==p['margin'] and d['inequalities']['least_excess'][0]>0
 return lo,hi
def gap(d,a,b,s,x,mode='opt'):
 p=d['joint']; z=F(p['z'],S)
 u,v=[F(j,S) for j in p['T'][-1]]
 A=s*(u*u+v*v)+(1-s)*(a*a+b*b)
 def B(r):return (r*u+(1-r)*a)**2+(r*v+(1-r)*b)**2
 w=F(math.isqrt(B(x)*S*S//x),S) if mode=='opt' else z
 fee=D/2*(A/z+z*s-B(s)/w-w*s)
 due=F(d['star_charge'],S**3)*s if 'star_charge' in d else F(d['shift'],S)*(1-s)
 rebate=F(p['margin'],S)+fee-due
 return min(fee,rebate),fee,rebate,w
def check(d,s0,x,mode='opt'):
 return min((gap(d,F(a,S),F(b,S),F(s,S),F(x,S),mode)[0],g,s) for g,(a,b) in enumerate(d['joint']['T'][:-1]) for s in (s0,x))
def bound(d,s0,s1,mode='opt'):
 good=s0;bad=s1
 while abs(bad-good)>1:
  mid=(bad+good)//2
  if check(d,s0,mid,mode)[0]>0:good=mid
  else:bad=mid
 v=check(d,s0,good,mode)
 return good,v[1],v[2],float(v[0])
def get():
 for i,(l,u) in zip((15,70,71,74,75),((101258849,320791577),(77717807,257564469),(82675782,185904534),(91113868,284276244),(77327050,239124487))):
  lo,hi=read(i)
  for y,d,t,x,par in [(0,lo,lo["sigma_floor_e9"],l,lo["star_charge"]),(1,hi,hi["sigma_ceiling_e9"],u,hi["shift"])]:
   p=d["joint"];T=p["T"]
   assert p["bins"][-1]=="1.002"
   assert all(a>0 and b<0 for a,b in T)
   assert p["margin"]>0 and p["z"]>0 and 0<x<S and 0<t<S
   assert bool(p.get('sigma_bound'))==(y==0)
   assert check(d,t,x)[0]>0
   yield [i,y,t,x,str(par),p["margin"],p["z"],T[-1][0],-T[-1][1], [[a,-b,int(gap(d,F(a,S),F(b,S),F(x,S),F(x,S))[3]*S)] for a,b in T[:-1]]]

lean=(HOME/'lean/Verified.lean').read_text()
items=list(get())
assert items==json.loads((HOME/'inputs/star-coefficients.json').read_bytes())
global_min=1
for i,y,t,x,C,M,Z,c,d,rows in items:
 side='hi' if y else 'lo'
 args=[str(bool(y)).lower(),t,x,C,M,Z,c,d]
 record='theorem r'+str(i)+side+' : band '+' '.join(map(str,args))+'\n    ['+','.join('('+','.join(map(str,r))+')' for r in rows)+'] = true := by decide +kernel'
 assert lean.count(record)==1, record
 raw=read(i)[y]
 zz=F(Z,S)
 if y:assert x<t and t==S-M*S//int(C)
 else:assert x>t and t==M*S**3//int(C)
 delta=1-2*y
 q=F(x+delta,S)
 fails=[]; small=[]
 for g,(a,b,W) in enumerate(rows):
  for s in (t,x):
   _,fee,slack,w=gap(raw,F(a,S),-F(b,S),F(s,S),F(x,S))
   assert fee>0 and slack>0 and w*S==W>0
   small.append((slack,g,s))
  A=q*F(c*c+d*d,S**2)+(1-q)*F(a*a+b*b,S**2)
  B=((q*c+(1-q)*a)**2+(q*d+(1-q)*b)**2)/S**2
  due=F(int(C),S)*(1-q) if y else F(int(C),S**3)*q
  R=D/2*(A/zz+zz*q)+F(M,S)-due
  if 0<R and R**2<D**2*q*B:fails.append(g)
 assert fails
 width=bound(raw,t,read(i)[1-y]['sigma_floor_e9' if y else 'sigma_ceiling_e9'])
 assert width[0]==x
 global_min=min(global_min,min(small)[0])
 print(i,side,t,x,'adjacent failed groups',fails,'least strict slack',str(min(small)[0]))
print('PASS 10 hashed records and exact Lean literal matches, 100 scales, 200 endpoint tests, minimum slack',global_min,float(global_min))
