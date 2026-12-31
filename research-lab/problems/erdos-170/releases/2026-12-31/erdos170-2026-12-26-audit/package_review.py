"""Make a deterministic local copy with a manifest. No uploads or source edits.
Used for release assembly only. Extracting and replaying do not need this file.
"""
from pathlib import Path
import os,sys,zipfile,hashlib,subprocess,argparse,tempfile
if not __debug__:raise RuntimeError("Remove -O")
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
for k in ('ERDOS_RUNS','E170_BASE'):os.environ.pop(k,None)
from guard import ROOTS,source,scan,sha,LOCK
TOP='Erdos170-review'
PROJECT='evidence/research/erdos170-2026-12-26'
AUDIT=PROJECT+'-audit'
LIB='math breakthroughs/runs'
ENTRANCE='''"""Offline review. Use --quick, --full, --pure, --pure-recorded or --original."""
from pathlib import Path
import os,sys,subprocess
root=Path(__file__).resolve().parent
folder=root/'evidence/research/erdos170-2026-12-26-audit'
watch=sys.argv[1:2]==['guard']
args=sys.argv[2:] if watch else sys.argv[1:]
for k in ('ERDOS_RUNS','E170_BASE','PYTHONPATH','PYTHONOPTIMIZE'):os.environ.pop(k,None)
script=folder/('guard.py' if watch else 'replay.py')
sys.exit(subprocess.run([sys.executable,'-I','-B','-S',script,*args],cwd=folder).returncode)
'''
INTRO='''# Local Erdős 170 review

[Read the report](evidence/research/erdos170-2026-12-26-audit/README.md) · [Recorded counts](evidence/research/erdos170-2026-12-26-audit/summary.json)

Extract the full folder, keep the relative paths and run these from its root. The default quick review and the two arbitrary-precision sweeps require only Python 3.11 or later. The full check also requires Clang++ with signed integer overflow trapping. Use one command at a time.

~~~sh
python3 run.py --quick
python3 run.py --full
python3 run.py --pure
python3 run.py --pure-recorded
python3 run.py guard --self-test --audit-files
python3 run.py guard --audit-files --watch 15 --for-seconds 210
~~~

The optional archived verifier uses NumPy, SciPy and highspy via python3 run.py --original. All reproduction commands operate offline. No service is installed. The original evidence is included unchanged. Historical links to the original machine in underlying reviews may refer to absolute paths. The review entry point uses the bundled files.

A clean local replay covers the three named rectangles under the stated assumptions. It does not certify the global trial threshold. Retain this private research bundle locally.
'''
def digest(data):return hashlib.sha256(data).hexdigest()
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--draft',action='store_true')
    a.add_argument('--test',choices=['quick','full'])
    args=a.parse_args()
    assert sha(LOCK)=='002513fdf21d1d9805ec9c7f37c785c76d7e3982eb0e428d565e9eeab21e7670'
    src=source()
    assert len(src)==522 and not scan(src,ROOTS)
    target=HERE/('.work/draft.zip' if args.draft else 'erdos170-audit.zip')
    content={'run.py':ENTRANCE.encode(),'START-HERE.md':INTRO.encode()}
    for path,sig in sorted(src.items()):
        group,name=path.split('/',1)
        data=(ROOTS[group]/name).read_bytes()
        assert digest(data)==sig
        content[(PROJECT if group=='project' else LIB)+'/'+name]=data
    allowed={'README.md','RUN.md','guard.py','metrics.py','package_review.py','publisher.py',
             'publisher.json','replay.py','source-lock.json','summary.json','test_watcher.py'}
    files={p.name:p for p in HERE.iterdir() if p.name in allowed}
    for folder in ('arithmetic','captured','integrity','geometry','logic','logs'):
        for p in sorted((HERE/folder).rglob('*')):
            if not p.is_file() or '__pycache__' in p.parts or p.name.startswith('.'):continue
            if args.draft and p.name=='python-recorded.log':continue
            assert not p.is_symlink() and p.suffix in {'.py','.gz','.json','.cpp','.log','.md','.csv'},p
            files[p.relative_to(HERE).as_posix()]=p
    if not args.draft:assert allowed<=files.keys() and 'logs/python-recorded.log' in files
    manifest=''
    for k,f in sorted(files.items()):
        data=f.read_bytes()
        content[AUDIT+'/'+k]=data
        manifest+=digest(data)+'  '+k+'\n'
    content[AUDIT+'/SHA256SUMS']=manifest.encode()
    if not args.draft:
        (HERE/'SHA256SUMS').write_text(manifest)
        subprocess.run([sys.executable,'-B','-I','-S',HERE/'guard.py','--audit-files'],check=True)
    content['KIT-SHA256SUMS']=''.join(digest(data)+'  '+name+'\n' for name,data in sorted(content.items())).encode()
    target.parent.mkdir(exist_ok=True)
    tmp=target.with_suffix('.building')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for name,data in sorted(content.items()):
            assert '..' not in Path(name).parts and not Path(name).is_absolute()
            info=zipfile.ZipInfo(TOP+'/'+name,(2026,12,26,0,0,0))
            info.external_attr=0o100644<<16
            archive.writestr(info,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
    with zipfile.ZipFile(tmp) as z:
        assert len(z.namelist())==len(content) and z.testzip() is None
        assert all(z.read(TOP+'/'+k)==data for k,data in content.items())
    tmp.replace(target)
    print(target.name,len(content),'entries',target.stat().st_size,'bytes',sha(target),flush=True)
    if not args.draft:(HERE/(target.name+'.sha256')).write_text(sha(target)+'  '+target.name+'\n')
    if args.test:
        with tempfile.TemporaryDirectory() as dest:
            with zipfile.ZipFile(target) as z:z.extractall(dest)
            top=Path(dest)/TOP
            for line in (top/'KIT-SHA256SUMS').read_text().splitlines():
                pin,name=line.split('  ',1)
                assert sha(top/name)==pin
            subprocess.run([sys.executable,'-B','-I','-S',top/'run.py','--'+args.test],cwd=top,check=True)
            subprocess.run([sys.executable,'-B','-I','-S',top/'run.py','guard','--audit-files','--self-test'],cwd=top,check=True)
if __name__=='__main__':main()
