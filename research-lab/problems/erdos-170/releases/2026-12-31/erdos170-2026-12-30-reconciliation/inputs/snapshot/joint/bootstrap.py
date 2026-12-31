"""Replay the NEW zero windows and every sign prefix under sigma >= 0.059.
This is a second conditional lower bound. No shared orientation is assumed with
the first windows. The two rational box constraints are checked on both the
outward-rounded packed columns and the exact transformed literal columns.
"""
from check_joint import *
from peel import Residual
i=71
def replay_restricted(verify):
    tic=time.monotonic()
    prior=BASE/'lower/071.json'; source=BASE/'pilot/071.json'
    cond=json.loads(prior.read_text());window=json.loads(source.read_text())
    d,ch,h=raw(i)
    assert cond['companion_sha256']==sha(BASE/'partial/071.json')
    assert cond['joint']['source']==h and cond['joint']['sigma_bound']
    assert cond['sigma_floor_e9']==cond['joint']['margin']*S**3//cond['star_charge']>=59000000
    assert window['anchor']==sha(prior) and window['prior']==h and window['extract']==[59,1000]
    assert window['input']==SHA and window['target']==RAT and window['rect']==i
    a,b=window['extract']
    d['wins']=window['wins']
    box=Residual(common[1],d['lo'],d['hi'],a,b)
    m.check_slope(box,d['k'])
    roots=[m.root(v['p'],common[0],box) for v in d['wins']]
    L=columns(d,box,roots)
    print('71 conditioned roots',len(roots),round(time.monotonic()-tic,1),flush=True)
    word='1'*len(roots)
    assert len(roots)==27 and set(ch)|{word}==set(rows[i][5]) and word not in ch
    at=1<<(len(word)-1);tree=[]
    for w,(kind,old) in sorted(ch.items()):
        n=1<<(len(word)-len(w))
        assert int(w,2)*n==at and w[0]=='1' and kind in ('base','refit')
        at+=n
        count=m.branch(w,old,roots,common[2],box,d['k'])
        tree.append(dict(word=w,kind=kind,margin=old[-1],affine=count))
    assert at==int(word,2) and at+1==1<<len(word)
    print('71 conditioned companion prefixes passed',len(tree),round(time.monotonic()-tic,1),flush=True)
    dest=BASE/'restricted/071.json'
    if verify:
        oldbody=json.loads(dest.read_text()); p=oldbody['joint']
    else:
        q=json.loads((BASE/'proposals/071-bootstrap.json').read_text())
        assert q['slab']==[59000000,S] and q['sigma_bound'] is True and q['proposal']>0
        assert not set(q).intersection(('partition','upper_charge','mass','real'))
        p={k:q[k] for k in ('rect','source','bins','c','T','U','z','sigma_bound')}
        p.update(input=SHA,target=RAT,word=word,margin=int(q['proposal']*S*.998))
    validate(i,p,d,sha(source),roots)
    assert p['sigma_bound'] is True
    ex=Expanded(d,box,roots,L,p['bins'],p)
    row=lift(p,roots)
    def test(r):
        arr=row(r);arr[0]-=p['margin']*S*S
        vec=box.one.times(arr[0])
        for v,k in zip(ex.vectors[1:],arr[1:],strict=True):
            if k:vec=vec+v.times(k)
        assert box.pos(vec),('conditional',r)
        x,y=box.guess
        # Packed test scales Y by b. The literal test multiplies once more by b
        # to use exact moment slopes, without rounding the transformed H.
        star=sum(map(mul,arr,ex.data[-1][:-2]))
        raw=[b*(b-a)*v for v in arr]+[-(b-a)*x,-(b-a)*y]
        raw[0]+=b*a*star+b*sum(v*(d['lo'][k]-E if v>=0 else d['hi'][k]+E) for k,v in enumerate([x,y]))
        small,col=ex.minimum(raw)
        assert small>0
        if r in (0,626,628,2401,2519):
            assert (small,col)==min((sum(map(mul,raw,v)),k) for k,v in enumerate(ex.data))
        return (small,r,col),[x,y]
    result=[test(j) for j in range(2520)]
    tree.append(dict(word=word,kind='joint',margin=p['margin'],affine=len(result)))
    atom=up((c.COST.x+c.COST.e)*S*S*p['z'],2*m.Q)
    floor=p['margin']*S**3//atom
    assert floor>0
    body=dict(rect=i,target=RAT,scope='conditional lower bound after removing mandatory star mass',
       anchor=sha(prior),extract=[a,b],joint=p,star_charge=atom,sigma_floor_e9=floor,tree=tree,
       others={w:v for w,(_,v) in ch.items()},words=1<<(len(word)-1),
       inequalities=dict(affine=2520,literal=2520*2447,margin_units=p['margin'],
       least_excess=list(min(r for r,v in result)),slopes=[v for r,v in result],
       focus={str(r):[result[r][0][0],result[r][0][2]] for r in (0,626,628,2401,2519)}))
    if verify:assert oldbody==body
    else:put(dest,body)
    print('CONDITIONAL TREE PASS 71 sigma >',floor,'billionths',len(tree),'prefixes',sha(dest),round(time.monotonic()-tic,1),flush=True)
if __name__=='__main__':replay_restricted('--verify' in sys.argv)
