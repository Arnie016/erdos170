"""A stronger case-specific separation by coarse cells + two second moments."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lift import *
from examples71 import moment
if __name__=='__main__':
    assert __debug__
    constants()
    a,b=F(78,1000),F(102,1000)
    aperture=F(1,10**7)
    radius=F(5,10**12)
    threshold=F(52,10**12)
    requirement=F(12,100)
    D=array()
    assert err+10*radius<threshold and radius<F(4,10**9)
    for t,j,c,w in [(a,11,F(7,100),F(22,100)),(b,14,F(11,100),F(384,1000))]:
        k,u=cell(t)
        assert k==j and j*h<t-aperture and t+aperture<(j+1)*h
        coef=coeff([u,u])
        cap=max(abs(coef[i])/D[j,i] for i in range(17))
        assert cap<10 and TH**2*((j+1)*h)**2/2<c
        loss=radius+c*(threshold+err)*(h/aperture)**2
        assert loss<w/10
        print('cell',j,'center',u,'coefficient cap',float(cap),'mass loss at most',float(loss))
    assert min(F(22*698,100000),F(43*384,100000))*F(81,100)>requirement
    excess=2*low**2*requirement/(25*R*(TH**2*(a+aperture)**2/2)*(TH**2*(b+aperture)**2/2))-16*aperture
    floor=F(8,10**7)
    assert excess>floor
    assert b-a-2*aperture>2*F(11,1000)
    assert a-aperture>4*h+8*aperture
    assert F(11,1000)-4*aperture>F(1,100)
    assert F(1,100)**2/8*floor/F(1,500)>F(4,10**9)
    assert (aperture/F(5,10**6))**2<requirement
    print('excess exceeds',floor,'actual lower',float(excess),'L1 radius',radius)
    print('PASS, conditional on the written extraction argument')
