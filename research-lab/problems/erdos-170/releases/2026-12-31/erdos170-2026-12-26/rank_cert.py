"""Verify a law-dependent theta multiplier with the v2 Bernstein columns.
This extension pays a worst-case price per lag group in addition to the base
tangent. No input from an LP is trusted. The leaf here has no adjustment terms.
"""
from survey import *
from fractions import Fraction as F
PRICE=29_000_000
def sigtest(box,sig):
    assert type(sig)==int and 0<sig<=S
    return sig==S or box.pos((box.one.times(sig)-box.star.times(S)).times(S))
def charge(sig):
    return (c.COST*m.rat(sig,S).root_up()).ceil(S)
def best_sig(box):
    a=0;b=S
    for _ in range(18):
        mid=(a+b)//2
        if sigtest(box,mid):b=mid
        else:a=mid
    return b
def labels(bins):
    # Each control gets a fixed group. The class is a property of the CONTROL,
    # not a discontinuous function asserted constant on a physical interval.
    T=[F(q) for q in bins]
    assert T==sorted(set(T)) and T[-1]==F('1.002')
    groups=[next(j for j,b in enumerate(T) if b>=F(501*(r*c.DT+k),500*c.NT*c.DT))
            for r in range(c.NT) for k in range(c.DT+1)][2:]+[len(T)]
    assert len(groups)==2447 and set(groups)==set(range(len(T)+1))
    return groups
def rank_branch(word,proof,roots,box):
    """Independent scalar expansion of the unadjusted case of v2 (sep),
    with a group-wise term Re(C_g exp(i theta x)) - .029 |C_g|."""
    assert proof['word']==word and set(word)=={'1'} and 0<len(word)<=len(roots)
    assert proof['target']==RAT and proof['input']==SHA
    sig=proof.get('sigma',S); price=proof.get('price',PRICE)
    assert sigtest(box,sig) and type(price)==int and price>=charge(sig)
    n=len(word); groups=labels(proof['bins']); p=proof['leaf']
    cs,Y,adj,mu=p
    assert not adj and len(cs)==n+1 and type(Y)==int and Y>0 and type(mu)==int and mu>0
    vec=list(map(m.pair,cs)); extra=list(map(m.pair,proof['extra']))
    assert len(extra)==1+len(proof['bins'])
    more=[list(map(m.pair,row)) for row in proof.get('more',[[] for _ in extra])]
    assert len(more)==len(extra) and all(len(row)<=n for row in more)
    masks=[box.vector([int(t==g) for t in groups]) for g in range(len(extra))]
    u,v,w=vec[-1]; tangent=m.rat(Y,S)
    fixed=w*(c.COST*tangent.scale(1,2)).ceil(S*S)
    star=w*(c.COST/tangent.scale(2)).ceil(S*S)
    E=dual.E
    assert E==20 and S==10**9
    affine=0; minmu=mu*S*S
    for r,(tx,ty) in enumerate(common[2]):
        # Lower bound for the group's theta mode at this mark, in S^3 units.
        gains=[(a*tx-b*ty-norm*(E+price))*S for a,b,norm in extra]
        # |X_j - F_j| <= eta|q| + b2 |T2| + cap |q|. Coefficients
        # can depend on the lag control group, which is independent of x.
        for g,row in enumerate(more):
            for j,(a,b,norm) in enumerate(row):
                cap=roots[j][1]
                fx,fy,_,_,qnorm,err=roots[j][2][r]
                gains[g]+=(a*fx-b*fy-norm*E)*S-norm*(err+cap*qnorm)
        bound=(u*tx-v*ty-w*E)*S-minmu-fixed
        slope=[]; penalty=0
        for j,(a,b,norm) in enumerate(vec[:-1]):
            beta,cap,controls=roots[j]
            fx,fy,qx,qy,qnorm,err=controls[r]
            # Real part of c*F, with disk errors for F, q and lag predictor.
            # err = eta |q| + b2 |T2| in S^2 units, rounded outwards.
            bound+=(a*fx-b*fy-norm*E)*S-norm*(err+E*cap+qnorm*E)
            penalty+=norm*qnorm*cap
            slope.append((a*qx-b*qy,-a*qy-b*qx))
        # Safe skip from |E beta| <= cap+E in rounded columns.
        if bound+min(gains)>star+penalty+sum(vec[j][2]*roots[j][2][r][4]*E for j in range(n)):
            continue
        total=box.one.times(bound)-box.star.times(star)
        for j,(rx,ry) in enumerate(slope):
            bx,by=roots[j][0]
            total=total+bx.times(rx)+by.times(ry)
        for msk,h in zip(masks,gains,strict=True):
            if h:total=total+msk.times(h)
        affine+=1
        m.check(box.pos(total),'rank separation',word,r)
    return affine
def roots_for(d):
    i=d['rect']; box=dual.Box(common[1],d['lo'],d['hi'])
    assert (d['lo'],d['hi'],d['k'])==(rows[i][1],rows[i][2],rows[i][4])
    assert d['target']==RAT and d['input']==SHA
    m.check_slope(box,d['k'])
    return box,[m.root(z['p'],common[0],box) if z['status']=='pass' else None for z in d['wins']]
def replay(i,damage=False):
    proof=json.loads((HOME/'rank-leaves'/f'{i:03}.json').read_text())
    dpath=HOME/'fixed'/f'{i:03}.json';d=json.loads(dpath.read_text())
    assert d['rect']==proof['rect']==i and proof['baseline_hash']==hashlib.sha256(dpath.read_bytes()).hexdigest()
    assert proof['word'] in rows[i][5]
    box,roots=roots_for(d)
    n=rank_branch(proof['word'],proof,roots,box)
    print(i,'rank leaf pass',n,'affine tests',flush=True)
    if damage:
        import copy
        for name in ('remove','inflate','wrong_target'):
            bad=copy.deepcopy(proof)
            if name=='remove':bad['extra']=[[0,0] for a in bad['extra']]
            if name=='inflate':bad['leaf'][3]=S
            if name=='wrong_target':bad['target']='1949/800'
            try:rank_branch(proof['word'],bad,roots,box)
            except (AssertionError,ArithmeticError) as e:print('rejected',name,str(e),flush=True)
            else:raise RuntimeError('control not rejected: '+name)
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):replay(i,True)
