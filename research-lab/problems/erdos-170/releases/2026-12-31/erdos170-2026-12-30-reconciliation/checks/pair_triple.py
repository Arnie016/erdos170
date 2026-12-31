"""Find a pair of complete restricted rulers indistinguishable by all pair counts."""
from itertools import combinations,product
from collections import Counter
if not __debug__:raise RuntimeError("Assertions required")
def pair(a):return Counter(y-x for x,y in combinations(sorted(a),2))
def tri(a):return Counter((y-x,z-y) for x,y,z in combinations(sorted(a),3))
def search():
 for n in range(1,19):
  seen={}
  for k in range(n):
   for inner in combinations(range(1,n),k):
    a=(0,*inner,n);b=tuple(n-x for x in reversed(a))
    if a>b:continue
    u=pair(a)
    if len(u)!=n:continue
    key=tuple(u[j] for j in range(1,n+1))
    if key in seen:
     c=seen[key]
     t=tri(c);s=tri(a);q=tri(b)
     if t!=s and t!=q:return n,c,a,b,key
    seen[key]=a
n,c,a,b,count=search()
assert pair(c)==pair(a)==pair(b)
assert len(pair(c))==n and a!=c!=b
print('N',n,'first',c,'second',a,'reflected second',b,'positive differences',count)
for f in (a,b):
 t=tri(c);s=tri(f)
 diff=next(k for k in sorted(set(t)|set(s)) if t[k]!=s[k])
 print('consecutive gap pair',diff,'counts',t[diff],s[diff])
print('Physical counterexample to recovering every triple from pair counts. No bound on asymptotic costs follows.')
