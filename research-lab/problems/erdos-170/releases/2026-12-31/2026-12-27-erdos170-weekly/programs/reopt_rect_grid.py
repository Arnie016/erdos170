"""Re-optimise published leaves of rectangle RECT (argv[1]) that fail at R=6091/2500 with their stored coefficients,
then test with the authors' exact integer branch() (two-moment box, LP caps from logs/recert-53-6091_2500.json)."""
import sys,os,time,json
sys.path.insert(0,'/home/claude/w23/programs')
import leafopt as LO, int_slack as I
RI=int(sys.argv[1]); d=json.load(open('/home/claude/w23/logs/recert-%d-6091_2500.json'%RI))
R=6091/2500
row=I.load(RI); box,roots,theta,k,tree,params=I.setup(row,caps=d['caps'],rhos=d['rhos'])
print('root status per window:',[('ok' if r[0]!='FAIL' else 'FAIL') for r in roots],flush=True)
for w in sys.argv[2:]:
    t0=time.time()
    out=LO.run(RI,w,R,caps_int=d['caps'],rhos_int=d['rhos'],nmark=int(os.environ.get("NM","201")),nlag=int(os.environ.get("NL","450")),fine=(1001,1000))
    s=I.slack(w,out['leaf'],roots,theta,box,k) if out['fine']>0 else None
    print('RESULT R=6091/2500 rect%d leaf %s (n=%d): float coarse %.3e fine %.3e | exact integer slack %s (units 1e-9) | %.0fs'%(RI,w,len(w),out['coarse'],out['fine'],s,time.time()-t0),flush=True)
    json.dump(dict(word=w,leaf=out['leaf'],exact_slack=s,coarse=out['coarse'],fine=out['fine']),open('/home/claude/w23/data/leaf%d-R6091_2500-%s.json'%(RI,w),'w'))
