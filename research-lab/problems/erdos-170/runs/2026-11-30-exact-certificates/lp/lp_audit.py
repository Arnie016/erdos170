import ast,json,re
from fractions import Fraction
from pathlib import Path
from itertools import accumulate
def audit(m,a,scale,c,w):
 n=m+2*a
 assert len(w)==n and min(w)>=0 and c>=0
 assert all(isinstance(t,int) for t in w+[c])
 B=lambda j:int(a<=j<n)
 vals=[m*(w[i]+c*B(i))+sum(wj*(B(j+i+e)+B(j-i-e)) for j,wj in enumerate(w)) for e in range(2) for i in range(n)]
 k=m*c+sum(w)
 score=(1+Fraction(n-a,m)+Fraction(k,m*scale))**2/Fraction(2*n,m)
 assert min(vals)>=m*scale,(m,a,min(vals),m*scale)
 print(f'M={m} aM={a} n={n} scale={scale} c={c} sumW={sum(w)} wMax={max(w)} minLHS={min(vals)} ratio={float(score):.12f} exact={score}',flush=True)
 return score
if __name__=="__main__":
 if Path('source/SparseRulers/Weights.lean').exists():
  src=Path("source/SparseRulers/Weights.lean").read_text()
  parse=lambda a,b:sum(ast.literal_eval(src.split(a)[1].split(b)[0].strip()),[])
  w=parse("def wChunks : List (List ℕ) :=","def pChunks")
  p=parse("def pChunks : List (List ℕ) :=","def get20")
  assert p==list(accumulate(w,initial=0))
  assert audit(120,150,10000,5451,w)==Fraction(3269916340681,1120000000000)
 if Path("candidate.json").exists():
  row=json.loads(Path("candidate.json").read_text())
  audit(*row)
