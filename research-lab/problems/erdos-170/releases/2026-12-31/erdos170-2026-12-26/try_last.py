"""Try the three whole sign trees after the last disks are certified by window.py."""
from window import *
def retry(i):
    run_one(i,True)
    path=HOME/'windows'/f'{i:03d}.json'
    proof=json.loads(path.read_text())
    f=HOME/'fixed'/f'{i:03d}.json'
    z=json.loads(f.read_text())
    _,lo,hi,P,k,tree=rows[i]
    assert z['lo']==lo and z['hi']==hi and z['input']==SHA and z['k']==k and z['target']==RAT and z['rect']==i
    assert z['wins'][-1]['p']==proof['original'] and len(z['wins'])==len(P)
    assert all(x['status']=='pass' for x in z['wins'][:-1])
    box=dual.Box(common[1],lo,hi)
    m.check_slope(box,k)
    roots=[m.root(x['p'],common[0],box) for x in z['wins'][:-1]]
    # Use m.root's mark formulas with displacement caps already verified by
    # every one of the 40 directional comparisons and both strip comparisons.
    p=proof['attempts'][1]['parameters']
    w,b,eta,h,curv=m.calc(p)
    beta=tuple(box.vector(j) for j in zip(*waves(p)[0]))
    mark=[]
    for u,v,t in m.curve(-m.I*w,-c.SHIFT,m.ONE,c.NX,c.DX,2):
        second=(v-t).scale(1,2)
        x,y=c.approx(u-h*second)
        a,d=c.approx(-m.I*v)
        cap=v.upper().ceil(S)
        mark.append((x,y,a,d,cap+E,cap*eta+second.upper().ceil(S)*curv))
    assert len(mark)==c.COUNT
    roots.append((beta,p[4],mark))
    a=checktree(roots,box,k,tree)
    failed=[w for w,x in a.items() if x['status']!='pass']
    print('RETRIED',i,'remaining',failed,flush=True)
    put(HOME/'last'/f'{i:03d}.json',dict(input=SHA,target=RAT,rect=i,proof=hashlib.sha256(path.read_bytes()).hexdigest(),
        base=hashlib.sha256(f.read_bytes()).hexdigest(),leaves=a,failed=failed))
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):retry(i)
