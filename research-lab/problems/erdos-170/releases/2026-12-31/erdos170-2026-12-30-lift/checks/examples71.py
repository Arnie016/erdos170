"""Case 71. Distinguish a finite cut from a scalar improvement."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lift import *
def moment(t,w):
    a,b=den(F(w),t)
    x,y=den(TH,t)
    assert 0<a<=b and 0<x<=y
    return (TH/w)**2*a/y,(TH/w)**2*b/x

def validate():
    assert __debug__
    constants()
    d=json.loads((I/'partial71.json').read_bytes())
    low,high=d['box']
    assert d['rect']==71 and [low,high]==[[531375000,29375000],[562750000,60750000]]
    a,b=F(78,1000),F(102,1000)
    assert cell(a)[0]!=cell(b)[0]
    r=F(5,10**6)
    # Quotient rule and 0 <= d_omega <= 2 bound both derivatives.
    for t in (a,b):
        mn=den(TH,t)[0]-TH*r
        assert mn>F(1,20)
        for w in (25,57):
            assert (TH**2/w+2*TH**3/w**2/mn)/mn<140
    assert eps/r<F(9,1000)
    edges=[(F(82,1000),F(22,100)),(F(186,1000),F(43,100))]
    for s,v in edges:
        z=1-s-v
        wt={a:v,b:z}
        scores=check(wt)
        print('two-center exclusion at s, a, b, H bound',s,v,z,float(scores[0]))
        for k,w in enumerate((25,57)):
            A,B=[sum(wt[t]*moment(t,w)[j] for t in wt) for j in range(2)]
            assert F(low[k],10**9)+140*r+F(20,10**9)<A<=B<F(high[k],10**9)-140*r-F(20,10**9)
            print(w,'mean in [floor/1e12,(floor+1)/1e12]',int(A*10**12))
            assert int(A*10**12)==int(B*10**12)
    # coordinatewise lower bound, also valid for every convex combination
    v=min(v for s,v in edges); z=min(1-s-v for s,v in edges)
    sc=check({a:v,b:z})
    print('uniform H bound (componentwise minima)',float(sc[0]))
    # A one-center law at s=.16 in the original and widened moment box.
    for k,w in enumerate((25,57)):
        A,B=moment(F(89,1000),w)
        assert F(low[k]+20,10**9)<F(84,100)*A<=F(84,100)*B<F(high[k]-20,10**9)
    # Collision. 20 nodes with spacing step, a common c=2*t0. Only one support has a triple.
    t0=F(89,1000);step=F(1,25000);c=2*t0
    nodes=[t0+k*step for k in range(20)]
    assert len({cell(t)[0] for t in nodes})==1 and cell(t0)[0]>0 and TH*step<1
    A=nodes[::2]+[c];B=nodes[1::2]+[c]
    assert [(x,y,z) for x,y,z in product(A,repeat=3) if x+y==z]==[(t0,t0,c)]
    assert not any(x+y==z for x,y,z in product(B,repeat=3))
    # Polynomial (z-1)^17 (z^2-2 C z+1), in the basis 1, C.
    base=[(-1)**(17-i)*comb(17,i) if 0<=i<=17 else 0 for i in range(-2,20)]
    co=[(base[k]+base[k+2],-2*base[k+1]) for k in range(20)]
    for n in range(17):
        for i in (0,1):assert sum(k**n*x[i] for k,x in enumerate(co))==0
    assert all(((-1)**k)*a<0 and ((-1)**k)*b<=0 for k,(a,b) in enumerate(co))
    # At c, 57*c exceeds 6. Use 1-cos(2x)=2(1-cos x)(1+cos x).
    for k,w in enumerate((25,57)):
        m=[moment(t,w) for t in nodes]
        z,y=den(F(w),t0);xx,yy=den(TH,c)
        ca,cb=(TH/w)**2*2*z*(2-y)/yy,(TH/w)**2*2*y*(2-z)/xx
        assert F(low[k]+20,10**9)<F(839,1000)*min(x for x,_ in m)+ca/1000
        assert F(high[k]-20,10**9)>F(839,1000)*max(x for _,x in m)+cb/1000
    print('PASS continuum by affine interpolation and derivative bound, collision polynomial and box, single lag')
if __name__=='__main__':validate()
