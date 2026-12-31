"""Second implementation: integer lower rounding, archived denominator disks,
direct two-binomial restriction on a uniform mesh. No de Casteljau routine."""
from math import isqrt,comb
import os,sys,json
from pathlib import Path
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base/'inputs'))
os.environ['HEX_R']='6091/2500'
import control
assert __debug__
den,(X,Y),_=control.common()
Q=10**38
S=10**9
J=10**30
m=control.COST.x+control.COST.e
assert m==2853950952968340477122819290111903193 and Q==control.Q and control.S==S
assert len(den)==2446 and X[-1]==Y[-1]==0
assert list(zip(X,Y))==[tuple(map(int,row.split())) for row in (base/'results/H.txt').read_text().splitlines()]
def choose(n,i,t):
    return comb(n,i)*t**i*(32-t)**(n-i)
def blossom(v,g,i):
    return sum(choose(16-i,k,g)*choose(i,l,g+1)*v[k+l] for k in range(17-i) for l in range(i+1))
def replay(upper,A,B,P,N,canonical):
    d=json.loads((base/'inputs'/('upper71.json' if upper else 'restricted71.json')).read_text())
    data=d['joint']
    T=data['T'];c,e=T[10];Z=data['z'];M=data['margin']
    assert Z>0 and N>0 and P>0 and data['rect']==71
    def fee(a,b):
        def norm(t):return ((S-t)*a+t*c)**2+((S-t)*b+t*e)**2
        W=isqrt(norm(B)//(S*B))
        assert W>0
        def residual(t):
            H=(S-t)*(a*a+b*b)+t*(c*c+e*e)
            gap=S*W*(H+Z*t*(Z-W))-Z*norm(t)
            due=d['shift']*(S-t)*S*S if upper else d['star_charge']*t
            return (J*(m*S*gap-2*Q*Z*W*(due-M*S**3)))//(2*Q*Z*W*S**4)
        return min(residual(A),residual(B))
    values=[fee(a,b) for a,b in T[:-1]]
    intercept=(P*J*(531375000-20))//(S*S*(S-min(A,B)))+(-N*J*(60750000+20))//(S*S*(S-max(A,B)))
    assert J%(S**3)==0
    cells=[[0]*17 for _ in range(144)]
    rejected=0
    for i,disk in enumerate(den):
        j,k=divmod(i+2,17)
        idx=sum(1002*(16*j+k)>p*144*16 for p in (20,40,60,80,100,120,160,250,500,1002))
        assert idx<10 and disk.x>disk.e and disk.y==0
        slack=values[idx]+intercept+(-P*X[i]+N*Y[i])*(J//S**3)-J//10**14
        rejected+=int(slack<0)
        cells[j][k]=slack*disk.x-abs(slack)*disk.e
    target=[j for j,v in enumerate(cells) if min(v)<0]
    assert bool(target)==canonical
    for j in target:
        v=[10**18+(a*10**24)//(J*Q) for a in cells[j]]
        assert min(v)>0 and min(v)<10**18 and len(v)==17
        name=('u' if upper else 'l')+str(j)
        stmt='theorem '+name+' : cert 5 ['+','.join(map(str,v))+'] = true := by decide +kernel'
        assert (base/'lean/Critical.lean').read_text().count(stmt)==1
    tests=[]
    for j in target:
        for g in range(32):
            for i in range(17):
                num=blossom(cells[j],g,i)
                assert num>0,(upper,j,g,i,num)
                tests.append((num,j,g,i))
    print('upper' if upper else 'lower',A,B,'negative',rejected,'cells',target,
          'direct restrictions',len(tests),'min numerator',min(tests,default=None))
replay(False,82675782,82705580,61855465954,244338409358,False)
replay(True,185904534,185819720,227968087091,213052776832,False)
replay(False,82675782,82706361,53038510135,220729312587,True)
replay(True,185904534,185819248,210750527958,202770915701,True)
print('PASS integer replay, archived control module, six Lean inputs matched')
