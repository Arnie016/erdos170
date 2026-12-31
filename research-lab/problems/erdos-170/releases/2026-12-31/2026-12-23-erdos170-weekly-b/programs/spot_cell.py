"""Literal rational re-check of the all-ones leaf in a K-moment cell at sampled mark controls.
Adapted from the authors' anc/spot.py: every raw lag column of the affine test is recomputed with Fractions from
the primary enclosures (no packed formula), compared with the packed entry, and then the K accepted slopes are
applied literally; every one of the 2447 columns must be > 0.  R from HEX_R.
usage: HEX_R=num/den python3 spot_cell.py cert.exact.json [step]"""
import sys,os,json,time
from fractions import Fraction as F
sys.path.insert(0,'/home/claude/w23/programs/hexmod')
import control as c, rules as r, dual as d
from boxk import BoxK
S=10**9
e=F(d.E,S)
def num(x):return F(x,S)
def cmul(a,b):
    x,y=a;p,q=b
    return x*p-y*q,x*q+y*p
def dot(a,b):return cmul(a,b)[0]
def modulus(z):return num(r.norm(*z))
def pair(z):return tuple(num(a) for a in z)
def up(x):return F(-((-x*S*S)//1),S*S)
class Capture(BoxK):
    def begin(self):
        self.raw=[];self.accepted=[]
    def vector(self,a):
        self.raw.append(a)
        return super().vector(a)
    def pos(self,y):
        ok=super().pos(y)
        if ok:self.accepted.append((y,self.guess))
        return ok
def hcol(den,om):
    om_=c.rat(int(om)); ratio=(c.T/om_).sq()
    return [c.approx(ratio*u/dd)[0] for (u,_),dd in zip(c.lag(om_,0),den,strict=True)]+[0]
cert=json.load(open(sys.argv[1])); step=int(sys.argv[2]) if len(sys.argv)>2 else 25
lo,hi,params,k=cert['cell_lo'],cert['cell_hi'],cert['params'],cert['k']
word=cert['word']; cs,y,changes,margin=cert['leaf']; n=len(params)
assert word=='1'*n and all(lab>=0 for lab,_ in changes)
margin=max(1,int(cert['exact_slack']*0.8))
den,H2,angles=c.common()
H=list(H2)+[hcol(den,om) for om in cert['moments'][2:]]
b=Capture(H,lo,hi);b.begin()
r.check_slope(b,k)
t0=time.time()
full=[];beta=[]
for p in params:
    b.begin()
    rx,a,marks=r.root(p,den,b)
    full.append((rx,a,marks))
    beta.append(list(zip(b.raw[0],b.raw[1],strict=True)))
print('R=%s cell lo %s hi %s; %d windows re-verified (%.0fs); margin tested %d e-9'%(os.environ.get('HEX_R'),lo,hi,n,time.time()-t0,margin),flush=True)
C=pair(cs[-1]);M=modulus(cs[-1]);Y=num(y)
delta=F(c.COST.x+c.COST.e,r.Q)
checked=0;direct=0;worstlow=None
for ix in range(0,len(angles),step):
    roots=[(rx,a,[marks[ix]]) for rx,a,marks in full]
    b.begin()
    calls=r.branch(word,[cs,y,changes,margin],roots,[angles[ix]],b,k)
    if calls==0: direct+=1; continue          # this control passed the cheaper direct test
    assert calls==len(b.accepted)==1
    z,slopes=b.accepted[0]
    const=dot(C,pair(angles[ix]))-M*e-num(margin)-M*up(delta*Y/2)
    star=-M*up(delta/(2*Y))
    factors=[[] for _ in params]
    for j,(root,a,mark) in enumerate(roots):
        x,h,u,w,B,fee=mark[0]
        A=num(a);Q=num(B);err=F(fee,S*S)
        nominal=pair((x,h));q=pair((u,w))
        cj=pair(cs[j]);bound=modulus(cs[j])
        const+=dot(cj,nominal)-bound*(e+err+A*e+Q*e)
        factors[j].append(cmul(cj,q))
        for label,coeff in changes:
            if j>=len(coeff):continue
            d0=pair(coeff[j]);cost=modulus(coeff[j])
            signed=cmul(d0,nominal)
            if label:
                cap=num(params[label-1][4])
                factors[label-1].append(signed)
                amount=cost*cap*(err+Q*A)
                debit=F(-((-amount*S**3)//1),S**3)
                const-=debit+cost*e*(cap+modulus((x,h)))
            else:
                const-=signed[0]+cost*(e+err+Q*A)
                star+=k*signed[0]
    packed=(z.a+b.bias).to_bytes(b.n*18,'little')
    low=None
    for pos,j in enumerate(b.order):
        a=const+(star if j==b.n-1 else 0)
        for i,grp in enumerate(factors):
            pred=pair(beta[i][j])
            a+=sum(dot(f,pred) for f in grp)
        raw_entry=int.from_bytes(packed[18*pos:18*pos+18],'little')+1-d.HALF
        assert a==F(raw_entry,S**3),('literal column mismatch',ix,j)
        for slope,L,U,h in zip(slopes,lo,hi,H,strict=True):
            endpoint=num(L)-e if slope>=0 else num(U)+e
            a+=F(slope,S**2)*(endpoint-num(h[j]))
        assert a>0,('uncovered lag',ix,j)
        if low is None or a<low:low=a
    checked+=1
    if worstlow is None or low<worstlow[0]: worstlow=(low,ix)
print('PASS: %d mark controls re-checked literally at all %d lag columns with %d slopes each (packed entries equal the literal Fractions; all columns > 0 after slopes); %d sampled controls used the direct test; smallest corrected entry %.3e at control %d (%.0fs)'%(checked,b.n,len(lo),direct,float(worstlow[0]),worstlow[1],time.time()-t0),flush=True)
