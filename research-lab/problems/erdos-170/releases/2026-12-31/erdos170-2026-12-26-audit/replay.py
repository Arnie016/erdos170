"""Offline replay. The pinned inputs and receipts are read-only.
Use --quick (default), --full (Clang), --pure or --pure-recorded (Python
integers) or --original (NumPy, SciPy, highspy). All scratch is temporary.
"""
from pathlib import Path
import argparse,gzip,hashlib,json,os,shutil,subprocess,sys,tempfile,time
if not __debug__:raise RuntimeError('Remove -O')
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
# The two supporting reviewers use the fixed relative tree shipped in the kit.
for k in ('E170_BASE','ERDOS_RUNS','PYTHONPATH','PYTHONOPTIMIZE','HEX_R','JOINT_TIGHT','JOINT_HAT','JOINT_CLIP72'):
    os.environ.pop(k,None)
import guard
TAGS=('177','045','072','wide072')
R=HERE/'arithmetic'/'results'
def read(p):return json.loads(p.read_bytes())
def run(f,*args,local=False,lib=False):
    conf=['-B','-u']
    if lib:conf+=['-P']
    else:conf+=['-S']+([] if local else ['-I'])
    print('Checking',Path(f).name,*[a for a in args if isinstance(a,str)],flush=True)
    now=time.monotonic()
    p=subprocess.run([sys.executable,*conf,HERE/f,*args],cwd=HERE,capture_output=True,text=True)
    if p.returncode:
        sys.stderr.write(p.stdout+p.stderr)
        p.check_returncode()
    print('  returned cleanly in %.2fs'%(time.monotonic()-now),flush=True)
    return p.stdout
def receipt(folder,*args,local=False):
    actual=json.loads(run(folder+'/verify.py',*args,local=local))
    saved=read(HERE/folder/'receipt.json')
    for obj in [actual,saved]:
        for k in ('completed_utc','python'):obj.pop(k,None)
    assert actual==saved and actual['status']=='PASS',folder
    if folder=='integrity':
        assert guard.sha(HERE/folder/'leaf-provenance.csv')==actual['leaf_provenance']['sha256']
def protect():
    report=json.loads(run('guard.py','--audit-files'))
    assert report['status']=='PASS'
    print('  matched',report['files'],'pinned files',flush=True)
def prelim():
    protect()
    receipt('integrity','--project',guard.PROJECT,'--runs',guard.RUNS)
    receipt('geometry',local=True)
    result=run('logic/check_logic.py')
    if result!=(HERE/'logic/scoped.log').read_text():
        import difflib
        raise ValueError(''.join(difflib.unified_diff((HERE/'logic/scoped.log').read_text().splitlines(True),result.splitlines(True))))
    for tag in TAGS:
        recorded=read(R/('recorded-'+tag+'.json'))
        raw=gzip.decompress((HERE/'captured'/(tag+'.json.gz')).read_bytes())
        assert hashlib.sha256(raw).hexdigest()==recorded['reference_columns']
        for name in ('recorded-','fresh-'):
            f=R/(name+tag+'.json')
            assert guard.sha(f.with_suffix('.json.gz'))==read(f)['slopes_sha']
    assert json.loads(run('metrics.py'))==read(HERE/'summary.json')
    assert run('arithmetic/witness.py')==(HERE/'logs/witness.log').read_text()
    print('PASS integrity, tiling, Fourier cuts, scalar, structural and pivotal witness checks',flush=True)
def replay(d,mode):
    py=d/'arithmetic'
    shutil.copytree(HERE/'arithmetic',py,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    work=d/'.work';work.mkdir()
    ref=work/'reference';ref.mkdir()
    if mode=='original':
        log=run(py/'reference.py',lib=True)
        assert log.count('FULL TREE PASS')==4
        for tag in TAGS:assert guard.sha(ref/(tag+'.json'))==read(R/('recorded-'+tag+'.json'))['reference_columns']
        print('PASS 4 archived Python trees and recaptured columns')
        return
    for tag in TAGS:
        (ref/(tag+'.json')).write_bytes(gzip.decompress((HERE/'captured'/(tag+'.json.gz')).read_bytes()))
    s=run(py/'enclose.py')
    for tag in TAGS:assert guard.sha(work/'fresh'/(tag+'.json'))==read(R/('fresh-'+tag+'.json'))['generated']
    if mode in ('pure','pure-recorded'):
        args=['--reference'] if mode=='pure-recorded' else []
        p=run(py/'independent.py','--pure',*args)
        assert p.count('pure-integer full sweep')==4
        for line in p.splitlines():
            if 'full sweep' in line:print(line,flush=True)
        return
    assert mode=='full'
    print(run(py/'build.py').strip(),flush=True)
    # Validate frozen transcripts before producing new ones in the temporary copy.
    txt=run(py/'literal_recheck.py')
    assert txt.count('PASS original literal')==4 and txt.count('PASS minimum transcript')==5
    print(txt.strip(),flush=True)
    for prefix,args in [('fresh-',[]),('recorded-',['--reference'])]:
        txt=run(py/'independent.py',*args)
        assert txt.count('PASS '+prefix)==4
        for tag in TAGS:
            name=prefix+tag+'.json'
            old=read(R/name);new=read(py/'results'/name)
            # The proposed slopes for free rows can vary across chipsets.
            for k in ('tag','mode','source','certificate','prefix_count','covered','box','generated','enclosures',
                      'rounding_crosscheck','motion','direct','comparisons','reference_columns'):
                assert new.get(k)==old.get(k),(name,k)
            if args:
                for k in ('joint','frozen'):assert old[k]==new[k],(name,k)
            print('  PASS',prefix+tag,new['covered'],'words, margin',new['joint']['margin_e9'],'billionths',flush=True)
    p=run(py/'margins.py')
    assert p.count('PASS tight LP')==5
    print(p.strip(),flush=True)
    assert run('logic/check_caps.py').splitlines()[-1]==(HERE/'logic/caps.log').read_text().splitlines()[-1]
    print('PASS additional archived root-cap cross-check',flush=True)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group()
    for name in ('quick','full','pure','pure-recorded','original'):
        modes.add_argument('--'+name,action='store_const',dest='mode',const=name)
    parser.set_defaults(mode='quick')
    arg=parser.parse_args()
    os.environ.update(ERDOS_RUNS=str(guard.RUNS),E170_BASE=str(guard.PROJECT))
    start=time.monotonic()
    prelim()
    if arg.mode!='quick':
        with tempfile.TemporaryDirectory(prefix='erdos170-recheck-') as t:replay(Path(t),arg.mode)
    protect()
    print('PASS',arg.mode,'offline replay in %.2fs'%(time.monotonic()-start),flush=True)
if __name__=='__main__':main()
