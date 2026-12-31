#!/usr/bin/env python3
"""Standalone high-precision check of a primal witness against the all-ones separator family (17) of
Castro Puertas v2 (Proposition 5), exact price |C| D sqrt(sigma).   Needs only mpmath.

Input JSON: R, features, k, windows [w,b,a,eta,h0,b2], and pairs (mark x, weight, law = atoms (lag t or '*', mass)).
Claim checked: (a) every law is a probability law whose two moments (E h25, E h57) lie in rectangle 53;
(b) for every coefficient block  |sum_j pi_j Gamma_block(x_j, law_j)| <= sum_j pi_j cost_block(x_j, law_j) + eps.
Consequence: for ANY coefficients C, c_j, u_lj, the weighted sum of (LHS - RHS) of (17) over the witness is
<= eps * (sum of coefficient norms); hence (17) fails by that margin at some witness pair: no separator of this
family (these windows, these error terms, these features, the all-ones prefix) has margin above eps."""
import sys, json, mpmath as mp
mp.mp.dps=50
d=json.load(open(sys.argv[1]))
num,den=d['R'].split('/'); R=mp.mpf(num)/mp.mpf(den)
TH=mp.mpf('4.478'); SH=mp.mpf('0.895')
delta=R-2+2*mp.sin(TH)/TH; D=mp.sqrt(delta/R)/(1-TH**2/6000000)
feats={'paper':[('slack',0),('m',6),('m',14)],'none':[]}.get(d['features'])
if feats is None:
    n_=d['n']; feats=[('slack',0)]+[('m',l) for l in range(1,n_+1)] if d['features']=='allm' else None
W=[dict(w=mp.mpc(*x['w']),b=mp.mpc(*x['b']),a=mp.mpf(x['a']),eta=mp.mpf(x['eta']),h0=mp.mpf(x['h0']),b2=mp.mpf(x['b2'])) for x in d['windows']]
n=len(W); k=d['k']
lo=(mp.mpf('0.468625'),mp.mpf('0.1235')); hi=(mp.mpf('0.4843125'),mp.mpf('0.1391875'))     # rectangle 53 of data.json
def Bz(z): return R-2+2*mp.sin(z)/z
def beta(j,t): return (-Bz(W[j]['w'])/W[j]['b']) if t=='*' else (delta*(1-mp.cos(W[j]['w']*t))/(1-mp.cos(TH*t))-Bz(W[j]['w']))/W[j]['b']
def hom(om,t): return (TH/om)**2*(1-mp.cos(om*t))/(1-mp.cos(TH*t))
blocks={}
def acc(name,G,c,w):
    a,b=blocks.get(name,(mp.mpc(0),mp.mpf(0))); blocks[name]=(a+w*G,b+w*c)
tot=mp.fsum(mp.mpf(p['weight']) for p in d['pairs']); worst_cell=mp.mpf('-inf'); marks=set()
for p in d['pairs']:
    pw=mp.mpf(p['weight'])/tot; x=mp.mpf(p['x']); marks.add(p['x'])
    atoms=[(a[0] if a[0]=='*' else mp.mpf(a[0]),mp.mpf(a[1])) for a in p['law']]
    s=mp.fsum(v for _,v in atoms); atoms=[(t,v/s) for t,v in atoms]
    assert all(v>=0 for _,v in atoms)
    sig=mp.fsum(v for t,v in atoms if t=='*')
    m1=mp.fsum(v*hom(25,t) for t,v in atoms if t!='*'); m2=mp.fsum(v*hom(57,t) for t,v in atoms if t!='*')
    worst_cell=max(worst_cell,lo[0]-m1,m1-hi[0],lo[1]-m2,m2-hi[1])
    mj=[mp.fsum(v*beta(j,t) for t,v in atoms) for j in range(n)]
    y=x-SH
    acc('C',mp.exp(1j*TH*x),D*mp.sqrt(sig),pw)
    for j in range(n):
        f=mp.exp(-1j*y*W[j]['w']); q=-1j*y*f; T2=y*(1-y)*f/2
        F=f-W[j]['h0']*T2; e=W[j]['eta']*abs(q)+W[j]['b2']*abs(T2); A=e+W[j]['a']*abs(q)
        acc(('c',j+1),F+q*mj[j],e,pw)
        for kind,l in feats:
            if kind=='slack': acc(('u','slack',0,j+1),F*(k*sig-1),A,pw)
            else: acc(('u','m',l,j+1),F*mj[l-1],W[l-1]['a']*A,pw)
eps=max(abs(a)-c for a,c in blocks.values()); arg=max(blocks,key=lambda nm:abs(blocks[nm][0])-blocks[nm][1])
print('witness: %d (mark, law) pairs on %d marks; R = %s; all-ones prefix with %d windows; features %s'%(len(d['pairs']),len(marks),d['R'],n,d['features']))
print('(a) laws inside rectangle 53: max violation %s (negative = strictly inside)'%mp.nstr(worst_cell,5))
print('(b) max over %d blocks of |sum pi Gamma| - sum pi cost = %s (block %s)'%(len(blocks),mp.nstr(eps,5),arg))
aC,cC=blocks['C']; print('    theta block: |sum pi e^{i theta x}| = %s <= sum pi D sqrt(sigma) = %s'%(mp.nstr(abs(aC),10),mp.nstr(cC,10)))
print('=> every separator of this family has margin <= %s x (sum of coefficient norms)'%mp.nstr(max(eps,0),5))
print('PASS' if worst_cell<0 and eps<mp.mpf('1e-9') else 'NOT A WITNESS at tolerance 1e-9')
