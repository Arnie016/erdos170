"""Regenerate all integer controls from the archived rows. No search cache is read.
A single perspective quadratic bound pays for the full theta coefficient in each group.
Every term in the affine test is in S^3 units, including the star cost and slope correction.
"""
from inputs import *
import ctypes as ct
from math import isqrt
from fractions import Fraction as F
from operator import mul
from copy import deepcopy
def up(n,d):assert d>0;return -(-n//d)
def pair(co):
    assert len(co)==2 and all(type(x)==int for x in co)
    a,b=co
    return a,b,isqrt(a*a+b*b)+1
def extra_rows(p):
    if 'real' not in p:
        assert p.get('mass',0)==0
        return [],[],[]
    from waves import wave,extra
    assert S%2==0
    vs=[];ks=[];terms=[]
    for t in p['real']:
        a,b,w=pair(t['coef'])
        den=t['t']
        assert type(den)==int and den>0
        lag,marks=wave(t['w'])
        vs.append(lag);ks.append(-den*(S//2))
        penalty=up((a*a+b*b)*S*S,2*den)
        terms.append((a,b,w,marks,penalty))
    mass=p.get('mass',0)
    assert type(mass)==int and mass>=0
    if mass:
        vs.append(extra('mass'));ks.append(mass*S)
    return vs,ks,terms
def lift(p,roots):
    T=[pair(v) for v in p['T']];U=[[pair(w) for w in v] for v in p['U']]
    coeff=[pair(v) for v in p['c']]
    z=p['z']
    assert type(z)==int and z>0
    assert len(T)==len(U)==len(p['bins'])+1 and len(coeff)==len(roots)
    assert all(len(row)<=len(roots) for row in U)
    d=c.COST.x+c.COST.e
    assert d>0
    # z means z/S = 1/s. T_g=(a+ib)/S. D <= d/Q.
    charges=[up(d*S*S*(a*a+b*b),2*m.Q*z) for a,b,_ in T]
    atom=up(d*S*S*z,2*m.Q)
    if p.get('sigma_bound') is True:
        # Settle the star cost on the right. This proves a necessary
        # lower bound on sigma, never an unconditional exclusion.
        atom=0
    if 'base_theta' in p:
        # Controlled comparison: keep the historical separate rounding charge.
        x,y,n=pair(p['base_theta'])
        W=[n+pair([a-x,b-y])[2] for a,b,_ in T]
        assert all(w>=v[2] for w,v in zip(W,T,strict=True))
        T=[(a,b,w) for (a,b,_),w in zip(T,W,strict=True)]
    vs,ks,terms=extra_rows(p)
    def row(r):
        tx,ty=common[2][r]
        gains=[(a*tx-b*ty-norm*E)*S-charges[g] for g,(a,b,norm) in enumerate(T)]
        for g,mode in enumerate(U):
            for j,(a,b,w) in enumerate(mode):
                _,cap,marks=roots[j]
                fx,fy,_,_,qn,err=marks[r]
                gains[g]+=(a*fx-b*fy-w*E)*S-w*(err+cap*qn)
        base=0;slope=[]
        for j,(a,b,w) in enumerate(coeff):
            _,cap,marks=roots[j]
            fx,fy,qx,qy,qn,err=marks[r]
            base+=(a*fx-b*fy-w*E)*S-w*(err+E*(cap+qn))
            slope.extend((a*qx-b*qy,-a*qy-b*qx))
        for x,y,w,marks,penalty in terms:
            rx,ry=marks[r]
            base+=(x*rx-y*ry-w*E)*S-penalty
        return [base,-atom]+slope+gains+ks
    return row

class Expanded:
    def __init__(self,d,box,roots,L,bins,p=None):
        self.d=d;self.box=box
        lab=labels(bins)
        mask=[[int(v==g) for v in lab] for g in range(len(bins)+1)]
        self.vectors=[box.one,box.star]+[z for a,_,_ in roots for z in a]+[box.vector(v) for v in mask]
        # Separate unpermuted, plain integer columns. Cross-check order using
        # a second definition of the labels that counts earlier boundaries.
        bounds=list(map(F,bins))
        lab2=[sum(t<F(501,500)*F(j//17*16+j%17,144*16) for t in bounds)
              for j in range(2,144*17)]+[len(bounds)]
        assert lab2==lab and len(lab2)==2447
        vectors=[[1]*2447,[0]*2446+[1]]+[v for lag in L for v in zip(*lag)]
        vectors+=[[int(g==k) for g in lab2] for k in range(len(bins)+1)]
        if p is not None:
            vs,_,_=extra_rows(p)
            vectors+=vs
            self.vectors.extend(box.vector(z) for z in vs)
        vectors+=list(common[1])
        self.data=list(zip(*vectors,strict=True))
        self.mx=[max(map(abs,v)) for v in vectors]
        self.native=(BASE/'literal.dylib').exists() and '--python' not in sys.argv
        if self.native:
            self.data64=np.ascontiguousarray(self.data,dtype=np.int64)
            assert self.data64.shape==(2447,len(self.mx)) and max(self.mx)<2**62
            self.call=ct.CDLL(str(BASE/'literal.dylib')).literal
            self.call.argtypes=[ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p]
            self.call.restype=ct.c_int
    def minimum(self,a):
        assert len(a)==len(self.mx)
        assert sum(abs(x)*y for x,y in zip(a,self.mx))<2**124
        if self.native:
            buf=b''.join(x.to_bytes(16,sys.byteorder,signed=True) for x in a)
            out=ct.create_string_buffer(16)
            col=self.call(2447,len(a),self.data64.ctypes.data,buf,out)
            assert 0<=col<2447
            small=int.from_bytes(out.raw,sys.byteorder,signed=True)
            assert small==sum(map(mul,a,self.data[col]))
            return small,col
        return min((sum(map(mul,a,v)),k) for k,v in enumerate(self.data))
    def test(self,arr,r,margin):
        box=self.box
        row=arr.copy()
        row[0]-=margin*S*S
        vec=box.one.times(row[0])
        for v,k in zip(self.vectors[1:],row[1:],strict=True):
            if k:vec=vec+v.times(k)
        if not box.pos(vec):return None
        x,y=box.guess
        raw=row+[-x,-y]
        raw[0]+=sum(q*((self.d['lo'][i]-E) if q>=0 else (self.d['hi'][i]+E)) for i,q in enumerate((x,y)))
        small,col=self.minimum(raw)
        assert small>0,('expanded',r,col,small)
        if r in (0,626,628,2401,2519):
            assert (small,col)==min((sum(map(mul,raw,v)),k) for k,v in enumerate(self.data))
        return small,col,x,y
def validate(i,p,d,h,roots):
    assert p['rect']==i and p['source']==h and d['input']==SHA and d['target']==RAT
    assert len(roots)==len(p['c'])==len(d['wins'])
    assert p['input']==SHA and p['target']==RAT and p['word']=='1'*len(roots)
    assert type(p['margin'])==int and p['margin']>0
    if 'envelope' in d:assert p['envelope']==d['envelope']
def branch(i,p,d,h,box,roots,L,shift=0):
    validate(i,p,d,h,roots)
    assert type(shift)==int and shift>=0 and not (shift and p.get('sigma_bound'))
    assert 'upper_charge' not in p
    row=lift(p,roots);ex=Expanded(d,box,roots,L,p['bins'],p)
    margin=p['margin']
    focus={};slopes=[];least=None
    for r in range(2520):
        a=row(r)
        # A positive shift is allowed only in a separate conditional test.
        # Its p-mean is at most shift/S times (1 - sigma).
        a[0]+=shift*S*S
        a[1]-=shift*S*S
        out=ex.test(a,r,margin)
        if out is None:raise ArithmeticError(('joint',i,r,margin))
        small,col,x,y=out
        slopes.append([x,y])
        key=(small,r,col)
        if least is None or key<least:least=key
        if r in (0,626,628,2401,2519):focus[str(r)]=[small,col]
    return dict(margin_units=margin,least_excess=list(least),focus=focus,affine=2520,
                literal=2520*2447,slopes=slopes)
def run(i,tag='main',check=False):
    name=stem(i);t0=time.monotonic()
    d,ch,h=raw(i)
    box,roots=roots_for(d)
    print(i,'roots checked',round(time.monotonic()-t0,2),flush=True)
    L=columns(d,box,roots)
    word='1'*len(roots)
    scope=tag=='sigma'
    pred=BASE/('partial' if scope else 'wide' if tag=='waves' and i==72 else 'certificates')/name
    if check:
        saved=json.loads(pred.read_text());p=saved['joint']
        assert p.get('sigma_bound',False) is scope and ('sigma_floor_e9' in saved)==scope
        assert 'slab' not in p and 'partition' not in p
        result=branch(i,p,d,h,box,roots,L)
        assert saved['inequalities']['margin_units']==p['margin']
    else:
        q=json.loads((BASE/'proposals'/f'{i:03d}-{tag}.json').read_text())
        assert q['proposal']>0 and 'partition' not in q and 'slab' not in q and 'upper_charge' not in q
        assert q.get('sigma_bound',False) is scope
        p={k:q[k] for k in ('rect','source','bins','c','T','U','z')}
        if scope:p['sigma_bound']=True
        if 'real' in q:p.update(real=q['real'],mass=q['mass'])
        p.update(input=SHA,target=RAT,word=word)
        if 'envelope' in d:p['envelope']=d['envelope']
        fractions=(.998,.95,.8) if scope else (.80,)
        for margin in dict.fromkeys([max(1,int(q['proposal']*S*f)) for f in fractions]+[1]):
            p['margin']=margin
            try:result=branch(i,p,d,h,box,roots,L);break
            except ArithmeticError as e:print('rejected',e,flush=True)
        else:raise RuntimeError('No integer pass')
    print(i,'conditional interval PASS' if scope else 'joint full interval PASS',p['margin'],'in billionths',result['literal'],'entries',round(time.monotonic()-t0,2),flush=True)
    ch[word]=('joint',p)
    assert set(ch)==set(rows[i][5])
    at=start=2**(len(roots)-1);tree=[]
    for w,(kind,proof) in sorted(ch.items()):
        assert 1<=len(w)<=len(roots) and w[0]=='1'
        size=2**(len(roots)-len(w));assert int(w,2)*size==at
        at+=size
        if kind=='joint':
            assert w==word
            count=2520;mu=p['margin']
        else:
            assert kind in ('base','refit') and proof[-1]>0
            count=m.branch(w,proof,roots,common[2],box,d['k']);mu=proof[-1]
        tree.append(dict(word=w,kind=kind,margin=mu,affine=count))
    assert at==2**len(roots)
    body=dict(rect=i,target=RAT,source_hash=h,box=[d['lo'],d['hi']],windows=[v['p'] for v in d['wins']],
          k=d['k'],joint=p,others={w:a for w,(t,a) in ch.items() if t!='joint'},tree=tree,words=at-start)
    if scope:
        atom=up((c.COST.x+c.COST.e)*S*S*p['z'],2*m.Q)
        lower=p['margin']*S**3//atom
        assert 0<lower<S and lower*atom<=p['margin']*S**3
        body.update(scope='necessary lower bound on sigma only',star_charge=atom,sigma_floor_e9=lower)
        print('NECESSARY',i,'sigma >',lower,'billionths',flush=True)
    if check:
        assert all(saved[k]==v for k,v in body.items())
        # Independently check every saved slope pair with the literal column expansion.
        ex=Expanded(d,box,roots,L,p['bins'],p);row=lift(p,roots)
        st=saved['inequalities'];least=None
        assert len(st['slopes'])==2520
        for r,(x,y) in enumerate(st['slopes']):
            arr=row(r)+[-x,-y]
            arr[0]-=p['margin']*S*S
            arr[0]+=sum(v*(d['lo'][k]-E if v>=0 else d['hi'][k]+E) for k,v in enumerate([x,y]))
            low,idx=ex.minimum(arr)
            assert low>0
            least=min(least or (low,r,idx),(low,r,idx))
        assert list(least)==st['least_excess']
    else:
        body.update(inequalities=result)
        put(pred,body)
    print('CONDITIONAL TREE PASS' if scope else 'FULL TREE PASS',i,len(tree),'prefixes',at-start,'words',sha(pred),round(time.monotonic()-t0,2),'seconds',flush=True)
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('ids',nargs='+',type=int);ap.add_argument('--tag',default='main')
    ap.add_argument('--verify',action='store_true');ap.add_argument('--python',action='store_true')
    a=ap.parse_args()
    for i in a.ids:run(i,a.tag,a.verify)
