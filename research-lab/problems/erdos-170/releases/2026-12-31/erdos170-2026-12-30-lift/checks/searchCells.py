"""One local, floating-point search for candidate slopes. No proof depends on this search."""
from pathlib import Path
import sys,os,math,json
from fractions import Fraction as F
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'inputs'))
sys.path.insert(0,str(root/'checks'))
os.environ['HEX_R']='6091/2500'
import control as C
S=10**9
lo,hi=json.loads((root/'inputs/partial71.json').read_bytes())['box']
D=(C.COST.x+C.COST.e)/C.Q
_,(X,Y),_=C.common()
def full(d):
    bins=list(map(F,d['joint']['bins']))
    return [(x/S,y/S,sum(F(501*(16*(k//17)+k%17),500*16*144)>q for q in bins)) for k,(x,y) in enumerate(zip(X[:-1],Y[:-1]),start=2)]
def calc(d,t,anchor):
    s=t/S
    p=d['joint']
    z=p['z']/S
    T=[complex(x/S,y/S) for x,y in p['T']]
    due=(d['star_charge']/S**3*s if 'star_charge' in d else d['shift']/S*(1-s))-p['margin']/S
    r=anchor/S
    out=[]
    for v in T[:-1]:
        w=math.floor(S*abs((1-r)*v+r*T[-1])/math.sqrt(r))/S
        out.append(D/2*(((1-s)*abs(v)**2+s*abs(T[-1])**2)/z+z*s-abs((1-s)*v+s*T[-1])**2/w-w*s)-due)
    return out
from arith170 import array
den=array()
def points(d):
    A=full(d)
    out=[]
    for j in range(144):
        n = 256 if j in (2,8,11,12,14,17,18) else 16
        for i in range(n+1):
            tmp=[];total=0
            for k in range(2 if j==0 else 0,17):
                x,y,g=A[17*j+k-2]
                z=math.comb(16,k)*i**k*(n-i)**(16-k)*float(den[j,k])
                total+=z;tmp.append((x,y,g,z))
            if not total:out.append((*A[0],1,A[0][2]));continue
            out.append((sum(x*t for x,_,_,t in tmp)/total,sum(y*t for _,y,_,t in tmp)/total,
                  tmp[0][2],sum(t for x,y,g,t in tmp if g==tmp[0][2])/total,tmp[-1][2]))
    return out
def clip(V,a,b,c):
    ans=[]
    x,y=V[-1];d=a*x+b*y+c
    for u,v in V:
        e=a*u+b*v+c
        if (d>=0)!=(e>=0):
            t=d/(d-e)
            ans.append((x+(u-x)*t,y+(v-y)*t))
        if e>=0:ans.append((u,v))
        x,y,d=u,v,e
    return ans
def find(aa,bb,pts,values,pad=5e-14):
    def bound(k,z):
        return (lo[k]-20)/(S-min(aa,bb)) if z==1 else (hi[k]+20)/(S-max(aa,bb))
    for a,b in [(1,-1),(-1,-1),(1,1),(-1,1)]:
        X=bound(0,a);Y=bound(1,b)
        A=a*.0001;B=b*.0001
        V=[(0,0),(A,0),(A,B),(0,B)]
        for x,y,g,z,k in pts:
            V=clip(V,X-x,Y-y,(values[g]*z+values[k]*(1-z))-pad)
            if not V:break
        if V:
            u,v=(sum(row[k] for row in V)/len(V) for k in range(2))
            return [round(u*10**18),round(v*10**18)]
def propose(tag,start,stop):
    d=json.loads((root/'inputs'/(tag+'71.json')).read_bytes())
    pts=points(d)
    def tryband(x):
        # common slopes against the worse of the two endpoint values
        v=[min(pair) for pair in zip(calc(d,x,x),calc(d,start,x))]
        return find(start,x,pts,v)
    good=start;bad=stop
    while abs(bad-good)>1:
        mid=(bad+good)//2
        if tryband(mid):good=mid
        else:bad=mid
    print(tag,start,good,tryband(good),bad)
    print('per group (e-9)',[round(x*S,4) for x in calc(d,good,good)])
if __name__=='__main__':
    propose('restricted',82675782,100000000)
    propose('upper',185904534,165000000)
