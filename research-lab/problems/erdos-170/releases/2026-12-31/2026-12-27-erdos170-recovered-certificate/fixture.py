from collections import Counter
from itertools import combinations
A=(0,1,5,6,9,14,16,18)
B=(0,1,2,5,10,12,15,18)
def literal(A,N,k):
    return len(A)==len(set(A))==k and all(0<=x<=N for x in A) and {b-a for a,b in combinations(sorted(A),2)}>=set(range(1,N+1))
assert literal(A,18,8) and literal(B,18,8)
assert not literal(tuple(x+1 for x in A),18,8)
assert not literal(A[:-1]+(A[0],),18,8)
def directed(A):
    return Counter((a-b)%4 for a in A for b in A)
c=tuple((directed(A)[i]+directed(B)[i])//2 for i in range(4))
assert all((directed(A)[i]+directed(B)[i])%2==0 for i in range(4))
assert c==(20,15,14,15)
h=tuple((Counter(b-a for a,b in combinations(A,2))[i]+Counter(b-a for a,b in combinations(B,2))[i]) for i in range(1,19))
assert all(v%2==0 and v>=2 for v in h)
assert sum(h)==56
print("PASS: two literal complete rulers; translation and duplicate rejected")
print("Mean unordered lag counts",tuple(v//2 for v in h))
print("Mean cyclic counts",c,"gap",c[0]-c[2])
print("Lean theorem residue_four_fixture_impossible excludes any integer residue populations producing c0=20 and c2=14")
