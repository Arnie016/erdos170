"""Fail-closed read-only guard for the evidence used by the Erdős 170 audit.
Default = one pass. --watch SECONDS does repeated checks until interrupted.
No network, persistent service, source rewrites or automatic baseline updates.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,sys,os,time,json,hashlib,tempfile
HERE=Path(__file__).resolve().parent
RUNS=Path(os.environ.get('ERDOS_RUNS',HERE.parents[2]/'math breakthroughs/runs')).resolve()
PROJECT=Path(os.environ.get('E170_BASE',HERE.parent/'erdos170-2026-12-26')).resolve()
ROOTS={'project':PROJECT,'runs':RUNS}
LOCK=HERE/'source-lock.json'
def sha(f):
    d=hashlib.sha256()
    with f.open('rb') as fp:
        for part in iter(lambda:fp.read(1<<18),b''):d.update(part)
    return d.hexdigest()
def label(f):
    return str(f.relative_to(HERE))
def status(group,n,bad):
    return dict(time_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
                status='FAIL' if bad else 'PASS',scope=group,files=n,problems=bad)
def scan(entries,roots):
    issues=[]
    for k,v in sorted(entries.items()):
        group,rel=k.split('/',1)
        f=roots[group]/rel
        try:
            if '..' in Path(rel).parts or Path(rel).is_absolute() or f.is_symlink() or not f.resolve().is_relative_to(roots[group]):
                issues.append([k,'unsafe path']);continue
            if not f.is_file():issues.append([k,'file missing']);continue
            sig=sha(f)
            if sig!=v:issues.append([k,'modified',sig])
        except OSError as e:issues.append([k,'file error',e.errno])
    return issues
def source():
    lock=json.loads(LOCK.read_text())
    return lock['files']
def test():
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'dummy';p.write_text('a')
        roots={'sandbox':Path(d).resolve()};state={'sandbox/dummy':sha(p)}
        if scan(state,roots):raise RuntimeError('clean test failed')
        p.write_text('b')
        if scan(state,roots)[0][1]!='modified':raise RuntimeError('undetected change')
        p.unlink()
        if scan(state,roots)[0][1]!='file missing':raise RuntimeError('undetected deletion')
        p.symlink_to(Path(d)/'elsewhere')
        if scan(state,roots)[0][1]!='unsafe path':raise RuntimeError('undetected symlink')
        print('PASS isolated watcher controls for modified, missing and substituted files',flush=True)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--watch',type=float,metavar='INTERVAL')
    ap.add_argument('--for-seconds',type=float,metavar='DURATION')
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--audit-files',action='store_true')
    a=ap.parse_args()
    if a.self_test:test()
    if a.watch is not None and not (1<=a.watch<=86400):ap.error('poll interval must be 1 to 86400 seconds')
    if a.for_seconds is not None and (not a.watch or not 0<a.for_seconds<=604800):ap.error('set --watch and a positive duration up to one week')
    roots=ROOTS.copy();data=source();group='originals'
    data['audit/source-lock.json']=sha(LOCK)
    roots['audit']=HERE
    if a.audit_files:
        for line in (HERE/'SHA256SUMS').read_text().splitlines():
            sig,f=line.split('  ',1)
            data['audit/'+f]=sig
        group='originals and audit files'
    begin=time.monotonic()
    while True:
        bad=scan(data,roots)
        print(json.dumps(status(group,len(data),bad),separators=(',',':')),flush=True)
        if bad:raise SystemExit(1)
        if not a.watch:break
        delay=a.watch
        if a.for_seconds:
            left=a.for_seconds-(time.monotonic()-begin)
            if left<=0:break
            delay=min(left,delay)
        time.sleep(delay)
if __name__=='__main__':main()
