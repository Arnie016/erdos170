"""Independent analytic enclosures. Python integers only, no project imports.
Round midpoint coordinates to nearest on a 10^-56 grid. Use a disk for the
analytic and Taylor errors. Each cell starts with a direct exponential.
"""
from math import isqrt,factorial,comb
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from collections import defaultdict
import json,hashlib,sys,time,os
if not __debug__:raise RuntimeError('assertions required')
S=10**9
P=10**56
E=20
B=Path(__file__).resolve().parents[1]
SOURCE=Path(os.environ.get('E170_BASE',B.parent/'erdos170-2026-12-26'))
SRC=Path(os.environ.get('ERDOS_RUNS',Path.home()/'Documents/ChatGPT/math breakthroughs/runs'))/'2026-12-23-erdos170-weekly/data/hexagon-2612.03517v2/anc/data.json'
INPUT='6b306a958003e399eb33fd11f933c1a1d476145b262b5e15ff76d4dd41f87257'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_bytes())
def write(f,d):
    f.parent.mkdir(exist_ok=True,parents=True)
    tmp=f.with_suffix('.new')
    tmp.write_text(json.dumps(d,separators=(',',':'),sort_keys=True)+'\n')
    tmp.replace(f)
def ceil(x,y):
    assert y>0
    return -(-x//y)
def near(x,y):return (x+(y//2))//y
def top(x,y):return isqrt(x*x+y*y)+1
class Ball:
    __slots__=('x','y','err')
    def __init__(self,x,y=0,e=0):self.x=x;self.y=y;self.err=e
    def __neg__(self):return Ball(-self.x,-self.y,self.err)
    def __add__(a,b):return Ball(a.x+b.x,a.y+b.y,a.err+b.err)
    def __sub__(a,b):return Ball(a.x-b.x,a.y-b.y,a.err+b.err)
    def __mul__(a,b):
        # Euclidean displacement at most sqrt(1/2) grid units.
        e=1+ceil(a.err*b.high()+b.err*top(a.x,a.y),P)
        return Ball(near(a.x*b.x-a.y*b.y,P),near(a.x*b.y+a.y*b.x,P),e)
    def __truediv__(a,b):
        # Enclose the reciprocal by a Lipschitz bound, then multiply.
        t=isqrt(b.x*b.x+b.y*b.y)
        assert t>b.err
        q=b.x*b.x+b.y*b.y
        r=1+ceil(P**2*b.err,t*(t-b.err))
        return a*Ball(near(b.x*P*P,q),near(-b.y*P*P,q),r)
    def times(a,k,n=1):
        if n==1:return Ball(a.x*k,a.y*k,a.err*abs(k))
        assert n>0
        return Ball(near(a.x*k,n),near(a.y*k,n),1+ceil(a.err*abs(k),n))
    def imul(a):return Ball(-a.y,a.x,a.err)
    def conj(a):return Ball(a.x,-a.y,a.err)
    def real(a):
        assert abs(a.y)<=a.err
        return Ball(a.x,0,a.err)
    def high(a):return top(a.x,a.y)+a.err
    def low(a):return top(a.x,a.y)-1-a.err
    def absball(a):return Ball(top(a.x,a.y)-1,0,a.err+1)
    def plus_error(a,e):return Ball(a.x,a.y,a.err+e)
    def exp(a):
        # Fixed reduction by 1024, ascending Taylor sum. 2*(1/4)^49/49!
        # is below 10^-56. Preserve the input disk throughout squaring.
        h=a.times(1,1024)
        assert 4*h.high()<=P and 2*P<4**49*factorial(49)
        y=unit;monomial=unit
        for n in range(1,49):
            monomial=(monomial*h).times(1,n)
            y=y+monomial
        y=y.plus_error(1)
        for j in range(10):y=y*y
        return y
    def cs(a):
        plus=a.imul().exp();minus=(-a.imul()).exp()
        return (plus+minus).times(1,2),(minus-plus).imul().times(1,2)
    def ch(a):return (a.exp()+(-a).exp()).times(1,2)
    def up(a,scale=S):
        assert a.y==0
        return ceil((a.x+a.err)*scale,P)
    def above(a):return a.x>a.err and a.y==0
def rat(x,y=1):
    assert type(x)==type(y)==int and y>0
    return Ball(near(x*P,y),0,int(x*P%y!=0))
unit=rat(1)
theta=rat(4478,1000);length=rat(501,500);origin=rat(-179,200)
mass=rat(6091,2500)
def Bfun(w):return mass-rat(2)+(w.cs()[1]/w).times(2)
delta=Bfun(theta).real()
assert delta.above()
q=delta/mass
sqrtq=Ball(isqrt((q.x-q.err)*P),0,1+isqrt((q.x+q.err)*P)-isqrt((q.x-q.err)*P))
cost=sqrtq/(unit-(theta*theta).times(1,6000000))
assert cost.above() and cost.up(1000)<=29
def controls(z,start,width,N,d,mmax):
    # Build the exponential Bernstein ordinates at degrees d-j for each
    # shifted power. Multiply the power series by (a+h*u)^m exactly
    # through binomial convolution. No across-cell phase recurrence.
    step=width.times(1,N)
    t=z*step
    p=[unit]
    for k in range(1,d+1):p.append((p[-1]*t).times(1,k))
    Y=max(start.high(),(start+width).high())
    M=max((z*start).exp().high(),(z*(start+width)).exp().high())
    tails=[];table=[]
    for m in range(mmax+1):
        K=d+1-m
        tails.append(ceil(M*Y**m*t.high()**K,P**(m+K)*factorial(K)))
        rows=[]
        for j in range(m+1):
            col=[]
            for i in range(d+1):
                num=Ball(0)
                for k in range(0,min(d-m,i-j)+1):
                    num=num+p[k].times(comb(i,j+k)*comb(m,j),comb(d,j+k))
                col.append(num)
            rows.append(col)
        table.append(rows)
    for cell in range(N):
        a=start+width.times(cell,N)
        phase=(z*a).exp()
        basis=[[phase]]
        for m in range(1,mmax+1):
            basis.append([basis[-1][0]*a]+[v*step for v in basis[-1]])
        for i in range(d+1):
            result=[]
            for m in range(mmax+1):
                v=Ball(0)
                for j in range(m+1):v=v+table[m][j][i]*basis[m][j]
                if m==2 or i==d:v=v.plus_error(tails[m])
                result.append(v)
            yield result
def lag(w,derivative=False):
    plus=controls(w.imul(),rat(0),length,144,16,int(derivative))
    minus=controls(-w.imul(),rat(0),length,144,16,int(derivative))
    for j,(a,b) in enumerate(zip(plus,minus,strict=True)):
        loss=unit-(a[0]+b[0]).times(1,2)
        grad=(b[1]-a[1]).imul().times(1,2) if derivative else None
        if j<2:
            # Constant and linear terms vanish identically here. Check the
            # enclosure contains the algebraic zero before dropping them.
            for x in (loss,grad):
                if x:assert x.x*x.x+x.y*x.y<=x.err*x.err
        else:yield loss,grad
def motion(par):
    wr,wi,br,bi,A,G,U,V,R=par
    assert all(type(k)==int for k in par) and wr>0 and wi>R>0 and 0<A<V<S and 0<G<S and 0<U<S and br*br+bi*bi>0
    w=rat(wr,S)+rat(wi,S).imul();b=rat(br,S)+rat(bi,S).imul()
    rho,r=rat(V,S),rat(R,S)
    # Evaluate the six analytical curvature bounds, main.tex 157-190.
    low=rat(wi-R,S);high=rat(wi+R,S)
    zz=w.absball()-r
    assert low.above() and zz.above() and b.low()>0
    mb=((-low).exp().times(2)+(rat(6)+rat(4)/zz)*high.ch()/zz)/zz
    grid=[rat(j,1000) for j in (168,350,550,750,875,1002)]
    def scale(t):
        loss=(unit-(theta*t).cs()[0]).real()
        assert loss.above()
        return delta*t*t/loss
    mu=[scale(grid[0])*(unit+w.absball()+r)*(high*grid[0]).ch()]
    for u,v in zip(grid,grid[1:]):
        maxnorm=Ball(max((unit-unit/u).high(),(unit-unit/v).high()))
        mu.append(scale(v)*((unit+unit/u)*(-low*u).exp()+maxnorm*(high*v).exp()).times(1,2))
    M=(mb+Ball(max(y.high() for y in mu)))/b.absball()
    er=r.exp()
    J=M/(unit-rho)
    eta=(rho.times(G,S)+M*(er-unit-r)).up()
    # Direct check of all three fixed-point inequalities, with strict
    # separation. The triangle condition uses an exact integer check.
    log=(unit-rho)*er-unit
    deriv=unit-rat(G,S)-J*rho
    eok=rat(eta,S)-rho.times(G,S)-(J*rho*rho).times(1,2)
    assert log.above() and deriv.above() and eok.above() and 0<eta<V-A,('contraction',par,eta)
    p=U+eta
    shift=(V*V+p*p) if 3*p*p<V*V else 0
    h=rat(shift,2*S*S)
    radius=Fraction(V**2+3*p**2,2*S**2) if shift else Fraction(V**2,S**2)
    # The binomial tail is rational, including the branch decision.
    tail=Fraction(193*V**3,200*S**2*(S-V))
    b2=ceil((radius+tail).numerator*S,(radius+tail).denominator)
    slacks=[(k.x-k.err)*10**18//P for k in (log,deriv,eok)]
    assert h.err==0 and b2>0
    return w,b,eta,h,b2,dict(log_e18=slacks[0],derivative_e18=slacks[1],motion_e18=slacks[2],
                           inclusion_e9=V-A-eta,curvature_upper_e12=M.up(10**12))
class Book:
    def __init__(self):self.err=defaultdict(int);self.count=defaultdict(int)
    def grid(self,v,key):
        # Independent choice of nearest grid point. Keep its exact
        # analytic disk as a witness for secondary rounding comparisons.
        x,y=near(v.x*S,P),near(v.y*S,P)
        upper=top(v.x-x*(P//S),v.y-y*(P//S))+v.err
        assert upper*S<=E*P,(key,x,y,upper*S/P)
        self.err[key]=max(self.err[key],ceil(upper*S*10**6,P))
        self.count[key]+=1
        return x,y
    def finish(self):return dict(max_error_e15=dict(self.err),pairs=dict(self.count))
def common(book):
    den=[u.real() for u,_ in lag(theta)]
    minimum=min(d.x-d.err for d in den)
    assert len(den)==2446 and minimum>0
    h=[]
    for n in (25,57):
        ratio=theta*theta/rat(n*n)
        h.append([book.grid((ratio*l/d).real(),'h')[0] for d,(l,_) in zip(den,lag(rat(n)),strict=True)]+[0])
    th=[book.grid(v[0],'theta') for v in controls(theta.imul(),rat(0),unit,168,14,0)]
    return den,h,th,minimum
def window(par,den,book):
    w,b,eta,h,b2,st=motion(par)
    co,si=w.cs()
    B0=mass-rat(2)+(si/w).times(2)
    Bprime=(co*w-si).times(2)/(w*w)
    beta=[];gamma=[]
    for (loss,grad),d in zip(lag(w,True),den,strict=True):
        beta.append(book.grid((delta*loss/d-B0)/b,'beta'))
        gamma.append(book.grid(unit+(delta*grad/d-Bprime)/b,'gamma'))
    beta.append(book.grid(-B0/b,'beta'));gamma.append(book.grid(unit-Bprime/b,'gamma'))
    marks=[]
    for f,g,j in controls(-w.imul(),origin,unit,168,14,2):
        second=(g-j).times(1,2)
        fhat=book.grid(f-second*h,'F')
        qhat=book.grid(-g.imul(),'q')
        n1=ceil(S*g.high(),P);n2=ceil(S*second.high(),P)
        assert top(*qhat)<=n1+E
        marks.append([*fhat,*qhat,n1+E,n1*eta+n2*b2])
    assert len(marks)==2520 and len(beta)==len(gamma)==2447
    return dict(params=par,beta=beta,gamma=gamma,mark=marks,eta=eta,h=h.x//(P//10**38),b2=b2,motion=st)
def extra(f,den,book):
    w=Fraction(str(f));assert 0<w<=300
    ww=rat(w.numerator,w.denominator)
    kappa=unit-(ww*ww).times(1,6000000)
    B0=Bfun(ww).real()
    div=mass*kappa*kappa
    assert div.above()
    upper=[((B0-delta*z.real()/d)/div).up() for d,(z,_) in zip(den,lag(ww),strict=True)]+[(B0/div).up()]
    mark=[book.grid(v[0],'other_real') for v in controls(ww.imul(),rat(0),unit,168,14,0)]
    return [upper,mark]
def cert(tag):
    prefix='wide' if tag=='wide072' else 'certificates'
    return SOURCE/'joint'/prefix/(tag[-3:]+'.json')
def compute(tag):
    t=time.monotonic()
    y=read(cert(tag));row=read(SRC)[int(tag[-3:])]
    assert sha(SRC)==INPUT and y['joint']['input']==INPUT and y['target']=='6091/2500'
    assert len(y['windows'])==len(row[3]) and y['rect']==int(tag[-3:])
    book=Book();den,h,th,dmin=common(book)
    result=dict(h=h,theta=th,w=[],extra={},D=[cost.up(10**38),10**38])
    print('fresh',tag,'common',dmin,flush=True)
    for j,params in enumerate(y['windows']):
        win=window(params,den,book)
        result['w'].append(win)
        print(tag,j,'eta',win['eta'],'b2',win['b2'],round(time.monotonic()-t,2),flush=True)
    for term in y['joint'].get('real',[]):
        f=term['w'];result['extra'][str(f)]=extra(f,den,book)
    result['summary']=dict(rounding=book.finish(),delta_grid=[delta.x-delta.err,delta.x+delta.err],
        D_grid=[cost.x-cost.err,cost.x+cost.err],grid=P,den_min_grid=dmin,zero_controls=2,
        controls=[[min(col)-E,max(col)+E] for col in h],target=y['target'],receipt=sha(cert(tag)))
    path=B/'.work'/'fresh'/(tag+'.json')
    write(path,result)
    print('enclosures',tag,'OK',sha(path),round(time.monotonic()-t,2),result['summary']['rounding'],flush=True)
if __name__=='__main__':
    for item in sys.argv[1:] or ['177','045','072','wide072']:compute(item)
