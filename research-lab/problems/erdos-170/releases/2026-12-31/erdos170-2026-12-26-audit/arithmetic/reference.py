"""Optional reference path. Run the frozen verifier in a fresh interpreter.
Export its rounded values to compare against a separately implemented replay.
This module is never imported by the independent checkers.
"""
from pathlib import Path
import hashlib,json,os,sys,tempfile,zipfile,subprocess
HERE=Path(__file__).resolve().parents[1]
BASE=Path(os.environ.get('E170_BASE',HERE.parent/'erdos170-2026-12-26'))
BUNDLE=BASE/'joint'/'erdos170-joint-checks.zip'
BUNDLE_SHA='2c57ee9f51faa960ac957949e9b07949f9ea5c545c4fb38ba106e21872395195'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def child(directory,tag,out):
    for key in ('JOINT_TIGHT','JOINT_CLIP72','JOINT_HAT'):os.environ.pop(key,None)
    if tag=='045':os.environ['JOINT_TIGHT']='1'
    if tag=='072':os.environ['JOINT_CLIP72']='1'
    i=int(tag[-3:])
    sys.path.insert(0,str(directory/'erdos170'/'joint'))
    import check_joint as v
    assert not (v.BASE/'literal.dylib').exists()
    captured={}
    captured['h']=v.common[1];captured['theta']=v.common[2]
    captured['D']=[v.c.COST.x+v.c.COST.e,v.m.Q]
    captured['delta']=[v.c.DELTA.x,v.c.DELTA.e]
    captured['extra']={}
    captured['w']=[]
    fn=v.m.root
    def intercept(parameters,den,box):
        vals=[];old=v.c.approx
        def record(z):
            res=old(z)
            vals.append(res)
            return res
        v.c.approx=record
        try:z=fn(parameters,den,box)
        finally:v.c.approx=old
        assert len(vals)==2*2447+2*2520
        w,b,eta,h,b2=v.m.calc(parameters)
        captured['w'].append(dict(params=parameters,beta=vals[:4894:2],gamma=vals[1:4894:2],mark=z[2],eta=eta,h=h.x,b2=b2))
        return z
    v.m.root=intercept
    if tag=='wide072':
        import waves
        wf=waves.wave
        def export(f):
            a,b=wf(f)
            captured['extra'][str(f)]=[a,b]
            return a,b
        waves.wave=export
    v.run(i,'waves' if tag=='wide072' else 'main',True)
    assert len(captured['w'])=={177:10,45:16,72:27}[i]
    print('modules',[(x.__name__,sha(Path(x.__file__))) for x in [v,v.m,v.dual,v.c,sys.modules['balls']]],flush=True)
    dst=out/(tag+'.json')
    dst.write_text(json.dumps(captured,separators=(',',':'))+'\n')
    print('reference columns',tag,sha(dst),flush=True)
def run(items):
    assert sha(BUNDLE)==BUNDLE_SHA
    out=HERE/'.work'/'reference';out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as t:
        with zipfile.ZipFile(BUNDLE) as z:
            assert z.testzip() is None
            assert all(not s.startswith('/') and '..' not in Path(s).parts for s in z.namelist())
            z.extractall(t)
        for tag in items:
            assert tag in ('177','045','072','wide072')
            print('reference',tag,flush=True)
            subprocess.run([sys.executable,'-P','-B','-u',__file__,'--child',t,tag,str(out),'--python'],check=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('requires assertions')
    if sys.argv[1:2]==['--child']:child(Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))
    else:run(sys.argv[1:] or ['177','045','072','wide072'])
