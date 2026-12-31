"""Discover a grouped multiplier and save only if integer replay succeeds."""
from rank_search import *
from rank_cert import rank_branch,roots_for,labels,best_sig,charge
def find(i,bins,control=False):
    from clipped import select
    digest=select(i)
    path=HOME/'clipped'/f'{i:03}.json';d=json.loads(path.read_text());_,lo,hi,params,k,tree=rows[i]
    assert d['envelope']==digest and d['lo']==lo and d['hi']==hi
    wins=windows(d);word='1'*len(wins)
    assert word in tree
    Y=tree[word][1]/S
    t=lp.grid(350);orc=lp.Oracle(t,np.array(lo)/S,np.array(hi)/S,R)
    sig=best_sig(dual.Box(common[1],lo,hi)) if i else S
    price=charge(sig) if i else 29000000
    s=Product(orc,t,R,wins,word,k,[],Y,np.linspace(0,1,121),split=[float(b) for b in bins],modes=(1,2,3),charge=price/S)
    sol=s.solve(verbose=False,iters=35)
    print('starting',i,'margin',None if sol is None else (sol['worst'],sol['tau']),flush=True)
    if sol is None or sol['worst']<=1e-11:return
    best=-1; proof=None
    for cycle in range(5):
        for _ in range(2):
            s.rotate(sol['z']);sol=s.solve(verbose=False,act=sol['act'],iters=40)
            if sol is None:break
        if sol is None:break
        C,co,u=s.coefficients(sol['z'])
        coeff=sol['z'][s.rankstart:].reshape(len(bins)+1,4,4)@np.array([1,-1,1j,-1j])
        xs=s.x.copy();pool=np.linspace(0,1,1201);s._marks(pool)
        vals,supp=s.worst(s.Wmat(sol['z']));floor=float(vals.min())
        print('gauge',cycle,'n',len(xs),'fine',floor,flush=True)
        if floor>best and floor>1e-9:
            best=floor
            leaf=compileleaf(dict(C=C,c=co,u=u),Y)
            proof=dict(rect=i,target=RAT,input=SHA,word=word,leaf=leaf,bins=bins,sigma=sig,price=price,
                       baseline_hash=hashlib.sha256(path.read_bytes()).hexdigest(),
                       extra=[[round(float(z.real)*S),round(float(z.imag)*S)] for z in coeff[:,0]],
                       more=[[[round(float(z.real)*S),round(float(z.imag)*S)] for z in rr[1:]] for rr in coeff],envelope=digest)
        if sol['worst']<=1e-11:break
        bad=[j for j,v in enumerate(vals) if v<.97*sol['worst'] and (j==0 or v<=vals[j-1]) and (j==len(vals)-1 or v<=vals[j+1])]
        if not bad:break
        active={float(x):set(a) for x,a in zip(xs,sol['act'])}
        for j in sorted(bad,key=lambda z:vals[z])[:40]:active.setdefault(float(pool[j]),set(supp[j].tolist())|{s.nt-1})
        s._marks(np.array(sorted(active)));sol=s.solve(verbose=False,act=[active[x] for x in s.x],iters=40)
        if sol is None:break
    if proof is None:return
    box,roots=roots_for(d)
    for margin in [int(best*S*.25),1]:
        proof['leaf'][-1]=max(margin,1)
        try:
            n=rank_branch(word,proof,roots,box)
            put(HOME/'rank-clipped'/f'{i:03d}.json',proof)
            print('EXACT PASS',i,n,margin,flush=True);return
        except ArithmeticError as e:print('exact rejected',i,e,flush=True)
    put(HOME/'rank-misses-clipped'/f'{i:03d}.json',proof)
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):find(i,['.02','.04','.06','.08','.10','.12','.16','.25','.50','1.002'])
