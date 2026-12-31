import sys,numpy as np
sys.path.insert(0,'/home/claude/w23/programs')
import lawlp as LP, cert as CT
R=eval(sys.argv[1])
rows=LP.load('/home/claude/src/hexagon/v2src/anc/data.json'); r=rows[53]
t=LP.grid(500)
c=(r['lo']+r['hi'])/2; half=(r['hi']-r['lo'])/2
print('R=%.5f rect53 centre %s half-width %s ; caps a_j (LP sup|m| x1.02, re-centred) by sub-rectangle scale'%(R,c.round(5),half.round(5)))
res={}
for scale in (1.0,0.5,0.25,0.125,0.0):
    lo=c-half*scale; hi=c+half*scale
    orc=LP.Oracle(t,lo,hi,R)
    wins=CT.prepare_windows(orc,t,R,r['wins'],ndir=16)
    res[scale]=wins
    print('scale %.3f: a = '%scale+' '.join(('%.4f'%w['a'] if w else ' FAIL ') for w in wins),flush=True)
    print('            e-scale b2 = '+' '.join(('%.1e'%w['b2'] if w else ' FAIL ') for w in wins),flush=True)
    print('            eta        = '+' '.join(('%.1e'%w['eta'] if w else ' FAIL ') for w in wins),flush=True)
