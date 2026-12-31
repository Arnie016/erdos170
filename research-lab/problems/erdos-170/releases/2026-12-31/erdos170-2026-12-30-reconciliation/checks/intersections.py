"""Second arithmetic path. Integrate each actual intersection at 42 interior points.
Newton interpolation in the lag coordinate, then a Bernstein hull. No triangle import.
"""
from pathlib import Path
from fractions import Fraction as Q
import math,json,hashlib
from decimal import Decimal,localcontext
if not __debug__:raise RuntimeError("Assertions required")
inp=Path(__file__).resolve().parents[1]/'inputs'
def dec(f):
 with localcontext() as ctx:
  ctx.prec=63
  return str(Decimal(f.numerator)/Decimal(f.denominator))
raw=(inp/'profile.json').read_bytes()
assert hashlib.sha256(raw).hexdigest()=='8aa13b614c8a4751dca0a2dde7ad556b09d9b9f225e824b0774ee22d7518340f'
h=json.loads(raw)
T=Q(h['T']); floor=T-Q(12,10**38)
witness=Q(7197555990377691,9007199254740992)
cells=[(Q(a),Q(b),list(map(Q,f))) for a,b,f in h['pieces'] if Q(a)<1]
assert len(cells)==10 and cells[-1][1]==1 and cells[0][0]>0
assert all(l<r and len(f)<=21 for l,r,f in cells)
assert all(x[1]==y[0] for x,y in zip(cells,cells[1:]))
D=43*math.lcm(witness.denominator,*(l.denominator for l,_,_ in cells))
C=math.lcm(*[(c/D**k).denominator for l,r,f in cells for k,c in enumerate(f)])
def Z(q):
 assert q.denominator==1
 return int(q)
cells=[(Z(l*D),Z(r*D),[Z(c*C/D**k) for k,c in enumerate(f)]) for l,r,f in cells]
L=math.lcm(*range(1,42))
scale=D*C*C*L
def shift(p,t):
 if not t:return p
 z=[p[-1]]
 for a in p[-2::-1]:
  z=[a+t*z[0]]+[y+t*x for x,y in zip(z[1:],z)]+[z[-1]]
 return z
def evaluate(t):
 amount=0
 for a,b,p in cells:
  if a<t<b:amount+=D*C*L*shift(p,t-a)[0]
  for l,r,q in cells:
   start=max(a,l-t);stop=min(b,r-t)
   if start>=stop:continue
   u=shift(p,start-a);v=shift(q,start+t-l)
   prod=[0]*(len(u)+len(v)-1)
   for i,x in enumerate(u):
    for j,y in enumerate(v):prod[i+j]+=x*y
   y=0
   for k in range(len(prod),0,-1):y=(y+prod[k-1]*(L//k))*(stop-start)
   amount+=y
 return amount
def newton(y):
 # nodes 1/43 to 42/43. Common output scale is 41 factorial.
 out=[0]*42;p=[1]
 for k in range(42):
  m=y[0]*(math.factorial(41)//math.factorial(k))
  for j,x in enumerate(p):out[j]+=x*m
  p=[43*a-(k+1)*b for a,b in zip([0]+p,p+[0])]
  y=[b-a for a,b in zip(y,y[1:])]
 return out
def bern(p):
 n=len(p)-1
 return [sum(Q(p[j]*math.comb(i,j),math.comb(n,j)) for j in range(i+1)) for i in range(n+1)]
def certify(p,threshold,depth=0):
 if min(p)>=threshold:return min(p),1,depth
 if depth>=30 or min(p[0],p[-1])<threshold: raise ArithmeticError('endpoint or depth',depth)
 l=[];r=[]
 while p:
  l.append(p[0]);r.append(p[-1]);p=[(a+b)/2 for a,b in zip(p,p[1:])]
 low,n,dl=certify(l,threshold,depth+1);hi,m,dr=certify(r[::-1],threshold,depth+1)
 return min(low,hi),n+m,max(dl,dr)
mass=Q(1)
for l,r,p in cells:
 coeff=[x*(r-l)**k for k,x in enumerate(p)]
 certify(bern(coeff),0)
 mass+=sum(Q(x*(r-l),D*C*(i+1)) for i,x in enumerate(coeff))
old=json.loads((inp/'historical.json').read_bytes())
assert mass==Q(old['mass'])
knots={0,D}|{x for a,b,_ in cells for x in (a,b)}
points=sorted({x-y for x in knots for y in knots if x>=y})
assert len(points)==17 and Z(witness*D) not in points
check=Q(evaluate(Z(witness*D)),scale)-T+Q(11,10**38)
assert check<0 and 0<witness<1
print('invalid stronger floor. lag',witness,'difference',dec(check),flush=True)
vals=[];nleaf=depth=0
for l,r in zip(points,points[1:]):
 assert (r-l)%43==0
 y=[evaluate(l+(r-l)*j//43) for j in range(1,43)]
 p=bern(newton(y))
 b,n,d=certify([v/(scale*math.factorial(41)) for v in p],floor)
 vals.append(b);nleaf+=n;depth=max(depth,d)
 print('cell',Q(l,D),Q(r,D),n,d,dec(b-T))
b=min(vals); key=hashlib.sha256(str(b).encode()).hexdigest()
print('pieces',len(cells),'cells',len(vals),'leaves',nleaf,'maxdepth',depth,'T-safe',dec(T-b))
print('lower coefficient sha256',key)
assert key=='0dd201f5dc451c3c01b4a2125fa1e404b7696545f8014fef18044815e27bce3b'
assert b>=floor>0
price=mass**2/floor
ceiling=Q('2.436776637802091835934739846898604421')
assert price<ceiling<Q(old['Bstar_bound'])
print('price',dec(price),'gain',dec(Q(old['Bstar_bound'])-price))
