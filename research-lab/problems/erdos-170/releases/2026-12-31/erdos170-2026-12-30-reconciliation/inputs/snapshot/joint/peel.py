"""Rectangle 71. Remove 59/1000 of forced star mass before fitting the zero disks.
Pilot search only. The transformed conic search is not used to accept any pass.
"""
from inputs import *
import retune,solve,sigma
from pricing import Model,Price
import copy
from fractions import Fraction
i=71
class Residual(dual.Box):
    def __init__(self,h,l,u,a,b):
        super().__init__(h,l,u)
        assert 0<a<b and self.order[-1]==2446
        self.a=a;self.b=b
        self.D=[];self.P=[]
        for H,L,V in zip(h,l,u,strict=True):
            assert H[-1]==0
            # Scale the two slopes in the usual units. Round the lower
            # correction down, the upper correction up (negative multiplier).
            D=[[L-E-(-(-(b-a)*H[k]//b)) for k in self.order],
               [V+E-((b-a)*H[k]//b) for k in self.order]]
            assert max(abs(v) for v in D[0]+D[1])<10**10
            for t,k in enumerate(self.order):
                assert b*D[0][t]<=b*(L-E)-(b-a)*H[k]
                assert b*D[1][t]>=b*(V+E)-(b-a)*H[k]
            self.D.append(D);self.P.append([dual.pack(d) for d in D])
    def pos(self,Y):
        # Last signed digit is the coefficient of the star. Bound the sum of
        # preceding digits by Y.b/(BASE-1), strictly less than one half.
        assert 2*Y.b<dual.BASE-1
        bits=dual.BITS*(self.n-1)
        val=(Y.a+(1<<(bits-1)))>>bits
        assert abs(val)<=Y.b
        return super().pos(Y.times(self.b-self.a)+self.one.times(self.a*val))
class Peel:
    def __init__(self,a,b):
        self.a=a;self.b=b;self.part=a/b
    def domain(self,model,d):
        self.box=Residual(common[1],d['lo'],d['hi'],self.a,self.b)
        self.model=model
        tmp=copy.copy(model)
        tmp.H=model.H*(1-self.part)
        tmp.ineq=np.vstack([tmp.H,-tmp.H])
        self.p=Price(tmp)
        return self.price,self.box
    def price(self,W):
        v,s,w,sl=self.p(W)
        v=(1-self.part)*v+self.part*W[:,-1]
        return v,np.pad(s,((0,0),(0,1)),constant_values=2446),np.pad((1-self.part)*w,((0,0),(0,1)),constant_values=self.part),sl
def pilot():
    anchor=BASE/'lower/071.json'
    proof=json.loads(anchor.read_text())
    assert proof['companion_sha256']==sha(BASE/'partial/071.json')
    assert proof['sigma_floor_e9']>=59000000
    test=Peel(59,1000)
    d,h,roots,L,wins=retune.run(i,test)
    desc=dict(input=SHA,target=RAT,rect=i,prior=h,anchor=sha(anchor),wins=wins,extract=[59,1000])
    dest=BASE/'pilot/071.json'
    put(dest,desc)
    m=test.model
    M=np.array([j[2] for j in roots],dtype=float)/np.array([S,S,S,S,S,S*S])
    m.F=solve.pairs(M[:,:,:2]);m.q=solve.pairs(M[:,:,2:4]);m.cap=np.array([j[1] for j in roots])/S
    m.beta=solve.pairs(np.array(L)/S)
    C=M[:,:,4];err=M[:,:,5]
    m.e=err+solve.E*(1+C+m.cap[:,None]);m.A=err+solve.E+C*m.cap[:,None]
    m.source=sha(dest)
    class Split:
        def __init__(self,*args,**kw):
            super().__init__(*args,**kw)
            self.p=test.price;self.model=m
        def save(self,vals,score,seq,path):
            super().save(vals,score,seq,path)
            q=json.loads((BASE/path).read_text())
            q['slab']=[59000000,S]
            put(BASE/path,q)
    class Close(Split,solve.Search):pass
    class Advance(Split,sigma.ExcludeLow):ratio=.94
    print('conditional windows checked',len(wins),flush=True)
    if solve.run(i,3,24,80,'restricted',cls=Close)<=0:
        solve.run(i,3,26,95,'bootstrap',cls=Advance)
if __name__=='__main__':pilot()
