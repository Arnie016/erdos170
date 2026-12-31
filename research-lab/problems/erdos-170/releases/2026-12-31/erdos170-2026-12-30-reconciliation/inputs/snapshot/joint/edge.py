"""Tighten one end of a necessary sigma interval. Reuse the original companion
tree only when its input and every window agree with the first partial receipt.
"""
from check_joint import *
def edge(i,tag,verify=False):
    assert tag in ('upper','lower') and i in (15,70,71,74,75)
    tic=time.monotonic()
    f=BASE/'partial'/stem(i)
    previous=json.loads(f.read_text())
    d,ch,h=raw(i)
    assert previous['rect']==i and previous['target']==RAT and previous['source_hash']==h
    assert previous['joint']['sigma_bound'] is True and previous['joint']['input']==SHA
    assert [v['p'] for v in d['wins']]==previous['windows']
    assert [d['lo'],d['hi']]==previous['box'] and d['k']==previous['k']
    assert previous['others']=={w:v for w,(_,v) in ch.items()}
    box,roots=roots_for(d)
    L=columns(d,box,roots)
    print(i,tag,'columns checked',round(time.monotonic()-tic,2),flush=True)
    path=BASE/tag/stem(i)
    if verify:
        old=json.loads(path.read_text())
        p=old['joint'];shift=old['shift']
        assert p.get('sigma_bound',False) is (tag=='lower')
        assert (tag=='upper')==(shift>0)
        res=branch(i,p,d,h,box,roots,L,shift)
    else:
        q=json.loads((BASE/'proposals'/f'{i:03d}-{tag}.json').read_text())
        assert q['proposal']>0 and not set(q).intersection(('partition','slab','real','mass'))
        assert q.get('sigma_bound',False) is (tag=='lower')
        shift=q.get('upper_charge',0)
        assert (tag=='upper')==(shift>0)
        p={k:q[k] for k in ('rect','source','bins','c','T','U','z')}
        p.update(input=SHA,target=RAT,word='1'*len(roots))
        if tag=='lower':p['sigma_bound']=True
        for frac in (.9998,.998,.99,.97):
            p['margin']=max(1,int(q['proposal']*S*frac))
            try:res=branch(i,p,d,h,box,roots,L,shift);break
            except ArithmeticError as e:print('rejected',e,flush=True)
        else:raise ArithmeticError('No strict pass')
    assert p['word']==previous['joint']['word'] and p['word'] not in ch
    body=dict(rect=i,target=RAT,scope='necessary '+tag+' bound on sigma only',
              companion_sha256=sha(f),shift=shift,joint=p,inequalities=res)
    if tag=='upper':
        edgeval=S-(p['margin']*S//shift)
        assert (S-edgeval)*shift<=p['margin']*S
        body['sigma_ceiling_e9']=edgeval
    else:
        cost=up((c.COST.x+c.COST.e)*S*S*p['z'],2*m.Q)
        edgeval=p['margin']*S**3//cost
        body.update(star_charge=cost,sigma_floor_e9=edgeval)
    assert 0<edgeval<S
    if verify:
        assert old==body
    else:put(path,body)
    print('CONDITIONAL',tag,i,'billionths',edgeval,'comparisons',res['literal'],
          'seconds',round(time.monotonic()-tic,2),sha(path),flush=True)
if __name__=='__main__':
    for x in sys.argv[2:]:
        if x.isdigit():edge(int(x),sys.argv[1],'--verify' in sys.argv)
