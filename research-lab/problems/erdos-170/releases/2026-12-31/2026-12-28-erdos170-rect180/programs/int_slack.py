"""Measure the actual integer slack of the authors' exact separator test (their code, unmodified logic)
by bisection on the asserted margin mu0. Optionally at another R (HEX_R env) with supplied caps."""
from pathlib import Path
import sys,os,json,time
sys.path.insert(0,str(Path(__file__).resolve().parent/'hexmod'))
import control as c, rules as m
from balls import *
from dual import Box
def load(i):
    rows=json.load(open(str(Path(__file__).resolve().parent.parent/'data/original-data.json')))
    return rows[i]
def setup(row,caps=None,rhos=None):
    target,lo,hi,params,k,tree=row
    params=[list(p) for p in params]
    if caps:
        for p,cp in zip(params,caps):
            if cp: p[4],p[5],p[6]=cp
    if rhos:
        for p,rr in zip(params,rhos):
            if rr: p[7],p[8]=rr
    den,h,theta=COMMON
    box=Box(h,lo,hi); m.check_slope(box,k)
    roots=[]
    for p in params:
        try: roots.append(m.root(p,den,box))
        except ArithmeticError as e:
            roots.append(('FAIL',str(e)[:80])); 
    return box,roots,theta,k,tree,params
def slack(word,leaf,roots,theta,box,k,hi_bound=10**6):
    if any(r[0]=='FAIL' for r in roots[:len(word)]): return None
    lo,hi=0,hi_bound   # margin in units 1e-9
    cs,Y,adj,mu=leaf
    def ok(mu0):
        try:
            m.branch(word,[cs,Y,adj,mu0],roots,theta,box,k); return True
        except ArithmeticError: return False
    if not ok(1): return 0
    while ok(hi): hi*=4
    while hi-lo>max(1,lo//100):
        mid=(lo+hi)//2
        if ok(mid): lo=mid
        else: hi=mid
    return lo
COMMON=c.common()
