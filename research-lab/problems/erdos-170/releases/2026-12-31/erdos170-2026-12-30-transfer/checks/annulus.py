"""An annulus test on the common labels. Plus exact analytic controls for two perturbations."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from disks import *
from math import comb
assert __debug__
r=F(1,10**7);h=F(501,500*144);t0=F(6,1000)
tinycenter=F(1,10000);e=F(1,10**5);p=F(1,10**7)
assert r<tinycenter-e<tinycenter+e<t0-e<t0+e<h
upper=F(1,500);lower=F(198,10**5)
assert 9*h**2>F(4,10000)
def cost(t):
    return (t/r)**2*((2*(t-t0)/t0)**6+(2*r/t0)**2)
# Coefficients for P(hu), no constant or linear term.
coeff=[F(0),F(0)]+[(h/r)**2*64*comb(6,k)*(-h/t0)**k for k in range(7)]
coeff[2]+=4*(h/t0)**2
def bernstein(coeff,i):
    return sum(v*comb(i,k)/comb(16,k) for k,v in enumerate(coeff) if k<=i)
def check():
    maxerr=F(0);price=[]
    for i in range(17):
        c=bernstein(coeff,i)
        d=bernstein([F(0)]+[(-1)**(k//2+1)*(T*h)**k/factorial(k) if k%2==0 else F(0) for k in range(1,17)],i)
        if i<2:
            assert c==d==0
            price.append(F(0));continue
        err=(T*h)**17/factorial(17) if i==16 else F(0)
        assert d-err>F(1,10**6)
        maxerr=max(maxerr,abs(c)*err/(d*(d-err)))
        price.append(c/d)
    for j in range(17):
        u=F(j,16)
        assert cost(h*u)==sum(bernstein(coeff,i)*comb(16,i)*u**i*(1-u)**(16-i) for i in range(17))
    assert maxerr<F(1,10**17)
    # For the .006 band the price is low everywhere. Compare upper, including twice the error.
    cap=((t0+e)/r)**2*((2*e/t0)**6+(2*r/t0)**2)
    assert cap<5 and 9*(t0-e)**2>F(3,10000)
    bill=upper*(p*cap/F(3,10000)+2*maxerr)
    assert bill<F(1,300000)<F(1,4500)
    # Tiny band meets the actual annulus threshold and hence any valid majorant of this type.
    dt=9*(tinycenter-e)**2
    Hmin=lower*p/(T**2*(tinycenter+e)**2/2)
    Hmax=upper*p/dt
    assert F(1,4500)<F(1,1000)<Hmin<Hmax<F(3,1000)
    assert R-2-20*upper-Hmax>F(39,100)
    assert F(62,100)**2<F(39,100)
    assert F(22,7)/(2*T)<F(6,10)**2
    assert F(62,100)-F(6,10)==F(1,50)
    print('max price',float(max(map(abs,price))),'reciprocal error',float(maxerr))
    print('medium bill upper',float(bill),'tiny H',float(Hmin),float(Hmax))
    pfile=I/'annular-row.json'
    if pfile.exists():assert json.loads(pfile.read_text())==[str(q) for q in price]
    return price
def all_real():
    # 0<=omega<=6, use chord error <= 1/80000. Rational ordinates at 301 nodes.
    k=upper*F(918,1000)/(T**2*(1-(T*F(11,100))**2/12))
    assert F(2,3)+2*k<1 and R-2-9*k>0
    vals=[]
    for j in range(300,601):
        x=F(j,100)
        sine=sum((-1)**i*x**(2*i+1)/factorial(2*i+1) for i in range(22))
        vals.append(R-2+2*(sine-x**45/factorial(45))/x-k*x*x)
    floor=min(vals)-F(1,80000)
    assert floor>F(3,100000)
    assert R-2-F(2,6)-2*(20*upper+F(3,1000))>floor
    print('real-axis lower through interpolation',float(floor))
    # Entire first cell: sin zt = O(t), 1-cos zt=O(t^2).
    assert upper*180**2/9<20 and upper*2*180/9<F(8,100)+F(1,10000)
    assert upper*2*F(11,100)/F(1,20)+p*upper*2*180/9<F(9,1000)
    print('PASS simultaneous annulus and all-real scalar checks, tiny band fits disk budgets')
if __name__=='__main__':
    check();all_real()
