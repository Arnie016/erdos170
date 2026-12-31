import sys,numpy as np
sys.path.insert(0,'/home/claude/w23/programs')
import lawlp as LP
R=6091/2500
rows=LP.load('/home/claude/src/hexagon/v2src/anc/data.json'); r=rows[53]
t=LP.grid(450); base=LP.Oracle(t,r['lo'],r['hi'],R)
v42=np.r_[LP.hom(42.,t),0.]; v65=np.r_[LP.hom(65.,t),0.]; v137=np.r_[LP.hom(137.,t),0.]
rng=lambda v:(-base.sup(-v)[0],base.sup(v)[0])
r42=rng(v42); r65=rng(v65); r137=rng(v137)
print('rect 53 at R=2.4364: ranges h42 [%.4f,%.4f], h65 [%.4f,%.4f], h137 [%.4f,%.4f]'%(*r42,*r65,*r137))
for nslab in (10,5):
    e42=np.linspace(*r42,nslab+1); e65=np.linspace(*r65,nslab+1); e137=np.linspace(*r137,nslab+1)
    feas=np.zeros((nslab,nslab),bool); cnt3=0
    for i in range(nslab):
        for j in range(nslab):
            o=LP.Oracle(t,r['lo'],r['hi'],R)
            o.A=np.vstack([o.A,v42,-v42,v65,-v65]); o.b=np.r_[o.b,e42[i+1],-e42[i],e65[j+1],-e65[j]]
            feas[i,j]=o.feasible()
            if feas[i,j]:
                lo3=-o.sup(-v137)[0]; hi3=o.sup(v137)[0]
                cnt3+=int(np.sum((e137[1:]>lo3)&(e137[:-1]<hi3)))
    print('slabs per extra moment: %d -> non-empty (h42,h65) cells: %d of %d ; with h137 slabs too: %d non-empty 3-D cells'%(nslab,feas.sum(),nslab*nslab,cnt3))
    for i in range(nslab): print('   '+''.join('#' if f else '.' for f in feas[i]))
