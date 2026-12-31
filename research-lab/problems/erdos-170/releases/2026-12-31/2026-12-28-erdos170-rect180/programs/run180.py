import sys,os,time,json
from pathlib import Path
import leafopt as LO, int_slack as I
D=Path(__file__).resolve().parent.parent
d=json.loads((D/'data/recert-180-6091_2500.json').read_text())
R=6091/2500; ri=180
row=I.load(ri); box,roots,theta,k,tree,params=I.setup(row,caps=d['caps'],rhos=d['rhos'])
assert not any(r[0]=='FAIL' for r in roots)
for w in sys.argv[1:]:
    t0=time.time(); out=LO.run(ri,w,R,caps_int=d['caps'],rhos_int=d['rhos'],nmark=int(os.getenv('NM','401')),nlag=int(os.getenv('NL','900')),fine=(1001,1000))
    s=I.slack(w,out['leaf'],roots,theta,box,k) if out['fine']>0 else None
    print(w,'coarse',out['coarse'],'fine',out['fine'],'exact slack',s,'elapsed',time.time()-t0,flush=True)
    (D/'data'/f'leaf{ri}-{w}.json').write_text(json.dumps(dict(word=w,leaf=out['leaf'],exact_slack=s,coarse=out['coarse'],fine=out['fine'])))
