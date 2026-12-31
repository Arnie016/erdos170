"""Independent constant audit for the Fourier estimate at the trial mass."""
from fractions import Fraction as Q
from math import factorial
assert __debug__
T=Q(2239,500); R=Q(6091,2500); L=Q(501,500)
U=Q(1,500); M=Q(8,5); tau=Q(1,2000); r=Q(1,10**7)
ell=Q(7,100); eta=Q(1,10**14); c=11*L/144
sin=sum((-1)**j*T**(2*j+1)/factorial(2*j+1) for j in range(19))
err=T**39/factorial(39)
d0=R-2+2*(sin-err)/T
d1=R-2+2*(sin+err)/T
assert Q(198,10**5)<d0<d1<U
assert R<M**2 and ell<c and T*(L+c)<6 and T*(L+ell)<6
assert T**2/2-T**4*c**2/24>9
dmin=(T*c)**2/2-(T*c)**4/24
assert dmin>Q(58,1000) and U/dmin<Q(35,1000)
small=U*eta/(9*r*r)
assert small==Q(1,4500)
AA=R-2-Q(35,1000)-small-2*tau*M
assert R-2-Q(35,1000)-small>M/4 and AA>Q(399,1000)
N=1+(tau*M+small)/ell
assert N<=Q(1015,1000)
assert 1-(T*ell/2)**2/6>Q(995,1000)
assert Q(22,7)*Q(1015,1000)/(2*T)<(Q(995,1000)*Q(6,10))**2
D=U+12*r*M/tau
assert D==Q(584,10**5)
loss=lambda x:T*r*M+D/x
assert Q(45,1000)**2>U
assert Q(45,1000)+Q(6,10)+loss(Q(1,4))<Q(67,100)
assert Q(67,100)*Q(59,100)<Q(399,1000)
assert loss(Q(59,100))<Q(1,100)
maxgap=Q(399,1000)-Q(61,100)**2-(2*Q(61,100))**2*U/(4*(Q(35,1000)-U))
assert maxgap>Q(4,1000)
print('threshold first eleven positive cells',eta,'cutoff',c,'d lower',float(dmin))
print('annulus excess <=',small,'near AA intercept > .399, lower',AA)
print('smoothed residual L2 squared <=',N,'Fourier cap squared',Q(22,7)*N/(2*T))
print('phase loss at 1/4 and 59/100',loss(Q(1,4)),loss(Q(59,100)))
print('final quadratic separation',maxgap,float(maxgap))
print('PASS scalar comparisons only, using 3 < pi < 22/7 and the written measure argument')
