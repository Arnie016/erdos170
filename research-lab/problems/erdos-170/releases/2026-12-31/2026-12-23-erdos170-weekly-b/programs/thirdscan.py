import sys,numpy as np
sys.path.insert(0,'/home/claude/w23/programs')
import lawlp as LP, cert as CT
R=eval(sys.argv[1]); nwin=int(sys.argv[2])
rows=LP.load('/home/claude/src/hexagon/v2src/anc/data.json'); r=rows[53]
t=LP.grid(450)
def add_row(orc,vec,lo,hi):
    orc.A=np.vstack([orc.A,vec,-vec]); orc.b=np.r_[orc.b,hi,-lo]
base=LP.Oracle(t,r['lo'],r['hi'],R)
w0=CT.prepare_windows(base,t,R,r['wins'][:nwin],ndir=12)
print('R=%.5f rect 53; caps a_j for windows 0..%d'%(R,nwin-1))
print('%-22s'%'two moments only',' '.join('%.4f'%w['a'] for w in w0),' | sum b2 (w3..w9) = %.2e'%sum(w['b2'] for w in w0[3:10]),flush=True)
cands=[('sigma',None)]+[('h',om) for om in (9,12,14.5,17,20,30,33,36,40,45,50,65,75,90,110,137)]
for kind,om in cands:
    vec=np.r_[np.zeros(len(t)),1.0] if kind=='sigma' else np.r_[LP.hom(om,t),0.0]
    hi,_=base.sup(vec); lo=-base.sup(-vec)[0]
    out=[]
    for frac in (0.25,0.5,0.75):
        c=lo+(hi-lo)*frac; dl=(hi-lo)*0.025
        orc=LP.Oracle(t,r['lo'],r['hi'],R); add_row(orc,vec,c-dl,c+dl)
        ws=CT.prepare_windows(orc,t,R,r['wins'][:nwin],ndir=12)
        out.append(ws)
    worst=[max((ws[j]['a'] if ws[j] else 9.99) for ws in out) for j in range(nwin)]
    sb=max(sum((w['b2'] if w else 9) for w in ws[3:10]) for ws in out)
    print('%-22s'%('+ %s%s in [%.3f,%.3f]'%(kind,'' if om is None else '%g'%om,lo,hi)),' '.join('%.4f'%a for a in worst),' | sum b2 (w3..w9) = %.2e'%sb,flush=True)
