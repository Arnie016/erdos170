"""All-ones leaf in a multi-moment cell of rectangle 53 (float LP, proposal only).
usage: cell4.py R n feats  om3:frac:relwidth [om4:frac:relwidth ...]"""
import sys,time,json,numpy as np
sys.path.insert(0,'/home/claude/w23/programs')
import lawlp as LP, cert as CT
from run_cert import featset
def build_cell(t,r,R,extras,verbose=True):
    orc=LP.Oracle(t,r['lo'],r['hi'],R); info=[]
    for (om,frac,rw) in extras:
        vec=np.r_[np.zeros(len(t)),1.0] if om=='sigma' else np.r_[LP.hom(float(om),t),0.0]
        hi,_=orc.sup(vec); lo=-orc.sup(-vec)[0]
        c=lo+(hi-lo)*frac; dl=(hi-lo)*rw/2
        orc.A=np.vstack([orc.A,vec,-vec]); orc.b=np.r_[orc.b,c+dl,-(c-dl)]
        info.append((om,lo,hi,c-dl,c+dl))
        if verbose: print('  extra moment %s: feasible range [%.5f,%.5f] -> slab [%.5f,%.5f]'%(om,lo,hi,c-dl,c+dl),flush=True)
    return orc,info
if __name__=='__main__':
    R=eval(sys.argv[1]); n=int(sys.argv[2]); spec=sys.argv[3]
    extras=[]
    for a in sys.argv[4:]:
        om,frac,rw=a.split(':'); extras.append((om,float(frac),float(rw)))
    rows=LP.load('/home/claude/src/hexagon/v2src/anc/data.json'); r=rows[53]
    t=LP.grid(450)
    print('R=%.6f rect53, n=%d, feats=%s'%(R,n,spec),flush=True)
    orc,info=build_cell(t,r,R,extras)
    t0=time.time()
    wins=CT.prepare_windows(orc,t,R,r['wins'][:n],ndir=16)
    nv=next((j for j,w in enumerate(wins) if w is None),len(wins))
    print('  windows valid: %d of %d ; caps a: %s'%(nv,n,' '.join('%.4f'%w['a'] for w in wins[:nv])),flush=True)
    print('  b2: %s (%.0fs)'%(' '.join('%.1e'%w['b2'] for w in wins[:nv]),time.time()-t0),flush=True)
    n=nv; word='1'*n
    S=CT.Sep(orc,t,R,wins[:n],word,r['k'],featset(spec,n),0.62,np.linspace(0,1,121))
    best,fin=CT.solve_refined(S,np.linspace(0,1,1001))
    if fin is None: print('RESULT no separator (%.0fs)'%(time.time()-t0)); sys.exit()
    C,c,u=fin['C'],fin['c'],fin['u']
    print('RESULT all-ones n=%d: coarse %.4e ; pool(1001 marks, exact norms) %.4e ; |C|=%.4f ; marks %d (%.0fs)'%(n,fin['coarse'],fin['pool_margin'],abs(C),len(S.x),time.time()-t0),flush=True)
    print('  |c_j|:',' '.join('%.3f'%abs(v) for v in c))
    tag='_'.join(a.replace(':','-') for a in sys.argv[4:])
    np.save('/home/claude/w23/data/cell4-%s-n%d-%s-%s.npy'%(sys.argv[1].replace('/','_'),n,spec,tag),dict(C=C,c=c,u=u,Y=0.62,x=S.x,wins=wins[:n],info=info,cellA=orc.A,cellb=orc.b),allow_pickle=True)
