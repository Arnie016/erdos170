"""Exact audit of the cluster/separation criterion. No imported project arithmetic."""
from fractions import Fraction as Q
from math import factorial as fac,comb
from pathlib import Path
import json
assert __debug__
root=Path(__file__).resolve().parents[1]
theta=Q(2239,500);R=Q(6091,2500);L=Q(501,500);h=L/144
alpha=Q(198,100000)
eps=Q(1,10**56); r=Q(1,10**19);tau=Q(1,10**9);l=Q(1,10**7)
w=Q(65,10**7)
T=Q(53,10000)
a=Q(78,1000); b=Q(102,1000)
def trig(x,j=0):
    # degree 63, exact Horner via powers; j=1 gives sine
    t=sum((-1)**k*x**(2*k+j)/fac(2*k+j) for k in range(32))
    return t,abs(x)**64/fac(64)
def denom(x):
    c,e=trig(theta*x)
    return 1-c-e,1-c+e
def geometry():
    sin,e=trig(theta,1)
    assert alpha<R-2+2*(sin-e)/theta<R-2+2*(sin+e)/theta<Q(2,1000)
    assert theta*L/2<Q(9,4) and 1-Q(9,4)**2/6>Q(15,100) and Q(15,100)**2*theta**2/2>Q(1,8)
    leak=Q(16,1000)*eps/r**2
    assert 8*r+leak<tau**2 and R<Q(8,5)**2
    assert 11*h-2*r>Q(76,1000) and 15*h+2*r<Q(105,1000)<2*Q(76,1000)
    assert 6*r<a-w and 12*r+2*w<b-a
    assert R-2+36*r<Q(662,1000)**2
    N=1+(Q(8,5)*tau+leak)/l
    assert l<11*h and N<Q(102,100)
    norm=2*(2*l+16*w/15)
    assert Q(102,100)*norm<Q(383,100000)**2
    bound=2*Q(662,1000)*Q(383,100000)+4*(w+l)*Q(102,100)
    assert bound<Q(51,10000)<T
    print('pair charge / limit',8*r+leak,tau**2,'residual norm squared upper',N)
    print('Cauchy cap',bound,float(bound),'threshold',T)
def coeffs(j,t):
    # Quadratic Bernstein row. Dbar is the rational Taylor coefficient rounded
    # down at 10^-30. Only these two rows are used.
    c,ce=trig(theta*j*h)
    s,se=trig(theta*j*h,1)
    d=theta*h
    out=[]
    for i in range(17):
        mult=[comb(i,k)*d**k/(fac(k)*comb(16,k)) for k in range(i+1)]
        v=1-sum((c,-s,-c,s)[k%4]*x for k,x in enumerate(mult))
        den=Q(v*10**30//1,10**30)
        radius=max(ce,se)*sum(mult)+Q(1,10**30)+(d**17/fac(17) if i==16 else 0)
        assert radius<Q(2,10**30) and den-radius>Q(1,20)
        y=j*h-t
        # u^2 = sum i(i-1)/(16*15) P_i
        f=1-(y*y+2*y*h*i/16+h*h*i*(i-1)/240)/w**2
        assert abs(f)<2*10**6
        out.append((f,den,alpha*f/den))
    for k in range(17):
        u=Q(k,16)
        assert sum(c*comb(16,i)*u**i*(1-u)**(16-i) for i,(c,_,_) in enumerate(out))==1-((j+u)*h-t)**2/w**2
    assert max(abs(x) for c,d,x in out)<80000
    return out
def cases():
    # Includes the spread family and a wider negative control.
    price_error=alpha*2*10**6*Q(2,10**30)/Q(1,20)**2
    assert price_error<Q(1,10**22)
    costs={}
    for j,t,lo,hi in [(11,a,Q(22,100),Q(43,100)),(14,b,Q(384,1000),Q(698,1000))]:
        row=coeffs(j,t)
        costs[str(j)]=[str(x) for c,d,x in row]
        small=Q(5,10**6);big=Q(1,10**5)
        assert j*h<t-big<t-w<t+w<t+big<(j+1)*h
        dm,dp=denom(t)
        assert dm-theta*big>Q(1,20)
        gain=alpha*lo*(1-small**2/(3*w*w))/(dp+theta*small)
        # Average 1-y^2/w^2 on [-big,big]. For sign changes use an
        # absolute reciprocal bound before integrating.
        assert 1<big**2/w**2<3
        loss=alpha*hi*((1-big**2/(3*w*w))/dm+2*theta*big/(dm*(dm-theta*big)))
        assert gain-price_error-80000*eps>Q(55,10000)>T
        assert loss+price_error<Q(4,1000)<T
        print('cell',j,'finite norm <80000; lower at 5e-6',float(gain),'upper at 1e-5',float(loss))
    if __name__=='__main__':
        print('finite coefficient error',price_error)
        p=root/'inputs'/'test-coefficients.json'
        if p.exists():assert json.loads(p.read_text())==costs
    return costs
if __name__=='__main__':
    geometry()
    cases()
    print('PASS cluster constants, 34 columns, both uniform families')
