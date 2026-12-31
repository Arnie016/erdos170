"""Reconstruct two LP inputs and the independent 256-bin threshold check."""
import re, json, math
from fractions import Fraction as F
from pathlib import Path
if not __debug__: raise RuntimeError('Assertions required')
folder=Path(__file__).resolve().parents[1]/'inputs'
src=(folder/'weights120.lean').read_text()
def chunk(n):
 return sum(json.loads(src.split('def '+n+' : List (List ℕ) := ')[1].split('\n]')[0]+'\n]'),[])
w=chunk('wChunks');pref=chunk('pChunks')
assert len(pref)==421 and pref[0]==0 and all(pref[j+1]-pref[j]==w[j] for j in range(420))
for m,a,d,c,row in [(120,150,10000,5451,w),json.loads((folder/'lp480.json').read_text())]:
 n=m+2*a; ps=[0]
 assert n==len(row)
 for v in row:
  assert type(v)==int and v>=0
  ps.append(ps[-1]+v)
 P=lambda j:ps[min(n,max(0,j))]
 table={}
 for i in range(n):
  base=m*(row[i]+(c if a<=i<n else 0))
  for e in (0,1):
   k=i+e
   val=base+sum(v*((a<=j+k<n)+(a<=j-k<n)) for j,v in enumerate(row))
   assert val==base+P(n-k)-P(a-k)+P(n+k)-P(a+k) and val>=d*m
   table[i,e]=val
 ratio=F(((m+n-a)*d+m*c+ps[-1])**2,2*n*m*d**2)
 print('M',m,'rows',len(table),'sum',ps[-1],'minimum',min(table.values()),'requirement',m*d,'indices',[k for k,v in table.items() if v==min(table.values())], 'price',ratio)
 assert ratio==({120:F(3269916340681,1120000000000),480:F(16806172142884655167,5760000000000000000)})[m]
v=256;U=100000;A=16040960;B=v*U**2
def corr(w):
 return [sum(x*y for x,y in zip(w,w[j:])) for j in range(v+1)]
def needs(w):
 c=corr(w)
 return [max(0,(B-min(x,y)+A-1)//A) for x,y in zip(c,c[1:])]
w=[U]*v
for _ in range(37):w=[(2*x+y)//3 for x,y in zip(w,needs(w))]
w=list(map(max,w,needs(w)))
c=corr(w)
slack=min((c[i+e]+A*w[i]-B,i,e) for i in range(v) for e in range(2))
price=F(A+sum(w),v*U)**2
print('Short170 (9)',sum(w),slack,price)
assert sum(w)==23964404 and slack==(1585624,201,1) and price==F(100026821798281,40960000000000)<F('2.4421')
