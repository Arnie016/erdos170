"""Check the directional caps of 45, 72 on both boxes and 177.

The v2 routines supply integer disk arithmetic and suggest slope pairs. The final
directional and strip inequalities run over ordinary unpermuted integers.
Clipped rectangles require a separate geometry check.
"""
import json,sys,os,hashlib,time
from pathlib import Path
if not __debug__:raise RuntimeError('Assertions required')
OUT=Path(__file__).resolve().parent
BASE=OUT.parents[1]/'erdos170-2026-12-26'
J=BASE/'joint'
RUNS=Path(os.environ.get('ERDOS_RUNS',Path.home()/'Documents/ChatGPT/math breakthroughs/runs'))
MOD=RUNS/'2026-12-23-erdos170-weekly-b/programs/hexmod'
SRC=RUNS/'2026-12-23-erdos170-weekly/data/hexagon-2612.03517v2/anc/data.json'
assert hashlib.sha256(SRC.read_bytes()).hexdigest()=='6b306a958003e399eb33fd11f933c1a1d476145b262b5e15ff76d4dd41f87257'
os.environ['HEX_R']='6091/2500'
sys.path.insert(0,str(MOD))
import rules as v, dual
c=v.c
S=10**9
assert v.S==S and v.E==20 and c.R.e==0 and c.R.x*2500==6091*v.Q
denominator,h,theta=c.common()
data=json.loads(SRC.read_bytes())
def load(path):return json.loads(path.read_bytes())
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def check_tree(i,branch,directory):
    tic=time.monotonic()
    name=f'{i:03}.json'
    part=load(J/branch/name)
    lo,hi=part['box']
    assert part['k']==data[i][4]
    if directory=='clipped':
        assert digest(BASE/'envelope.json')==part['joint']['envelope']
        assert load(BASE/'envelope.json')['map']['rectangles'][i]['box']==lo+hi
    else:
        assert [lo,hi]==data[i][1:3]
    source=BASE/directory/name
    assert part['source_hash']==digest(source)
    assert part['windows']==[t['p'] for t in load(source)['wins']]
    params=part['windows']
    box=dual.Box(h,lo,hi)
    comparisons=tests=0
    def positive(W):
        nonlocal tests,comparisons
        assert len(W)==2447
        assert box.pos(box.vector(W))
        x,y=box.guess
        fixed=x*(lo[0]-20 if x>=0 else hi[0]+20)+y*(lo[1]-20 if y>=0 else hi[1]+20)
        # Independent explicit original-column expansion including the star.
        assert min(value-x*s-y*t+fixed
                   for value,s,t in zip(W,h[0],h[1],strict=True))>0
        tests+=1
        comparisons+=2447
    positive([2*S**2]*2446+[(2-part['k'])*S**2])
    for row in params:
        w,bb,eta,center,b2=v.calc(row)
        co,si=w.cs()
        B=c.R-v.ONE.scale(2)+si.scale(2)/w
        gamma0=v.ONE-(co-si/w).scale(2)/w/bb
        beta=[]
        gamma=[]
        for (l,t),d in zip(c.lag(w,1),denominator,strict=True):
            beta.append(c.approx((c.DELTA*l/d-B)/bb))
            gamma.append(c.approx(gamma0+(c.DELTA*t/d)/bb))
        beta.append(c.approx(-B/bb))
        gamma.append(c.approx(gamma0))
        for values,cap in ((beta,row[4]),(gamma,row[5])):
            for t in range(10):
                x,y,r=100-t*t,20*t,100+t*t
                for _ in range(4):
                    # (199/200) cap - 20 strictly dominates the mean projection.
                    offset=r*(199*cap-200*20)
                    positive([(offset-200*(x*j+y*k))*S for j,k in values])
                    x,y=-y,x
        for sign in (-1,1):
            positive([(row[6]-20+sign*x)*S*S for x,y in beta])
    assert tests==1+82*len(params)
    print(i,branch,directory,len(params),
          'windows',tests,'queries',comparisons,'literal comparisons',round(time.monotonic()-tic,2),'seconds',flush=True)
    return tests,comparisons

total=[check_tree(177,'certificates','clipped'),
       check_tree(45,'certificates','joint/tight'),
       check_tree(72,'certificates','clipped'),
       check_tree(72,'wide','fixed')]
print('PASS cap checks',sum(x for x,y in total),'queries',sum(y for x,y in total),'columns')
