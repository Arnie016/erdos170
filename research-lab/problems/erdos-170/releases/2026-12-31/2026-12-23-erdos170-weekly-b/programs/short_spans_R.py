#!/usr/bin/env python3
"""Exact (Fractions) short-span lemma for a general squared threshold R, after the paper's Section 6 and
anc/integer/short.py:  |A|^2 > R N for 1 <= N <= 500, and the smoothing constants for N >= 501.
usage: short_spans_R.py num den ceil_num ceil_den     (default R = 6091/2500, ceiling 23/10000)"""
import sys
from fractions import Fraction as F
from math import factorial
a=sys.argv[1:]
R=F(int(a[0]),int(a[1])) if len(a)>=2 else F(6091,2500)
ceil=F(int(a[2]),int(a[3])) if len(a)>=4 else F(23,10000)
T=F('4.478')
sin=sum((-1)**k*T**(2*k+1)/factorial(2*k+1) for k in range(13))     # upper bounds: next terms negative
cos=sum((-1)**k*T**(2*k)/factorial(2*k) for k in range(13))
assert sin<-F('.972') and cos<-F('.23')
assert 2*(1-cos)>R, 'N=1: |A|^2 >= 2(1-cos theta) > R'
d=R-2-F('1.944')/T
assert 0<d<ceil, ('loss R-2-1.944/theta must be below the ceiling',d,ceil)
worst=None
for n in range(2,501):
    x=T/(2*n); assert x*x<2
    slack=F('1.23')-n*ceil-F('.972')*x/2          # |A|^2 - R N >= slack  (paper, Section 6)
    assert slack>0,(n,slack)
    worst=min(worst,(slack,n)) if worst else (slack,n)
assert 1+F(1,501)<F('1.002') and 24*501**2>6000000   # N>=501: lag support within L=1.002, tau(theta) >= kappa
print('PASS short spans 1..500 at R = %s: loss %s = %.9f < ceiling %s; least spare %s at N = %d'%(R,d,float(d),ceil,worst[0],worst[1]))
print('PASS smoothing constants for N >= 501 (unchanged)')
