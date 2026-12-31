import sys,time,json
sys.path.insert(0,'/home/claude/w22/programs')
import leafopt as LO, int_slack as I
d=json.load(open('/home/claude/w22/logs/recert-53-6091_2500.json'))
R=6091/2500
row=I.load(53); box,roots,theta,k,tree,params=I.setup(row,caps=d['caps'],rhos=d['rhos'])
for w,feats in [(sys.argv[1],[int(f) for f in sys.argv[2].split(',')] if sys.argv[2] else [])]:
    t0=time.time()
    out=LO.run(53,w,R,caps_int=d['caps'],rhos_int=d['rhos'],features=feats,Yover=0.62,nmark=121,nlag=350,fine=(801,900),verbose=True)
    print('float coarse %.3e fine %.3e (%.0fs)'%(out['coarse'],out['fine'],time.time()-t0),flush=True)
    s=I.slack(w,out['leaf'],roots,theta,box,k) if out['fine']>0 else 'skipped'
    print('RESULT R=2.4364 rect53 leaf %s feats %s: INTEGER slack %s (%.0fs)'%(w,feats,s,time.time()-t0),flush=True)
    json.dump(out['leaf'],open('/home/claude/w22/logs/leaf-53-%s-%s.json'%(w,'_'.join(map(str,feats))),'w'))
