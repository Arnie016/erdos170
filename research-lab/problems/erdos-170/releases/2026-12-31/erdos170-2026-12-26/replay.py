"""Rebuild whole passing rectangles from saved integer parameters. No window fitting."""
from rank_cert import *
from direct import test as direct_test
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def selections(i,mode='fixed'):
    f=HOME/mode/f'{i:03d}.json'
    d=json.loads(f.read_text()); tree=rows[i][5]
    assert d['rect']==i and set(tree)==set(d['leaves']) and len(d['wins'])==len(rows[i][3])
    choices={}
    for w,a in d['leaves'].items():
        if a['status']=='pass':
            assert a['margin']==1
            choices[w]=('base',tree[w][:3]+[1])
    for f2 in sorted((HOME/'repairs').glob(f'{mode}-{i:03}-*.json')):
        a=json.loads(f2.read_text())
        assert a['rect']==i and a['target']==RAT and a['source']==sha(f)
        for w,z in a['leaves'].items():
            assert w in tree
            if z['status']=='pass' and w not in choices:
                choices[w]=('refit',z['leaf'])
    f3=HOME/('rank-clipped' if mode=='clipped' else 'rank-leaves')/f'{i:03}.json'
    if f3.exists():
        q=json.loads(f3.read_text())
        if mode=='clipped':assert q['envelope']==d['envelope']
        assert q['baseline_hash']==sha(f) and q['word'] in tree and q['rect']==i
        assert q['word'] not in choices
        choices[q['word']]=('rank',q)
    return d,choices
def full(i,method='fixed'):
    d,chosen=selections(i,method)
    if method=='clipped':
        from clipped import select
        assert d['envelope']==select(i)
    assert len(chosen)==len(rows[i][5]) and all(z['status']=='pass' for z in d['wins'])
    tic=time.monotonic();box,roots=roots_for(d)
    proof=[]; coverage=0;end=1<<(len(roots)-1)
    # Lexicographic order of prefix-free binary words is their interval order.
    for w,(mode,a) in sorted(chosen.items()):
        assert w[0]=='1' and len(w)<=len(roots)
        size=2**(len(roots)-len(w))
        assert int(w,2)*size==end
        end+=size;coverage+=size
        if mode=='rank':
            n=rank_branch(w,a,roots,box)
            spare=a['leaf'][-1]
        else:
            n=m.branch(w,a,roots,common[2],box,d['k'])
            spare=a[-1]
        proof.append(dict(word=w,mode=mode,margin=spare,affine=n))
    assert end==1<<len(roots) and coverage==2**(len(roots)-1)
    info=dict(rect=i,method=method,target=RAT,input=SHA,window_count=len(roots),coverage=coverage,checked=proof,
              integer_proof_sha256=proofhash(d,chosen),seconds=round(time.monotonic()-tic,3))
    print('FULL PASS',i,len(roots),'windows',len(proof),'leaves',coverage,'words',info['seconds'],'s',flush=True)
    put(HOME/('replays' if method=='fixed' else 'replays-clipped')/f'{i:03d}.json',info)
def proofhash(d,chosen):
    body=[d['rect'],d['lo'],d['hi'],d['k'],[z['p'] for z in d['wins']],chosen]
    return hashlib.sha256(json.dumps(body,sort_keys=True,separators=(',',':')).encode()).hexdigest()
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('ids',nargs='*',type=int)
    a.add_argument('--new',action='store_true')
    a.add_argument('--clipped',action='store_true')
    args=a.parse_args()
    method='clipped' if args.clipped else 'fixed'
    if args.new:
        for f in sorted((HOME/method).glob('*.json')):
            i=int(f.stem)
            if (HOME/('replays-clipped' if args.clipped else 'replays')/f.name).exists():continue
            d,z=selections(i,method)
            if len(z)==len(rows[i][5]):full(i,method)
    else:
        for i in args.ids:full(i,method)
