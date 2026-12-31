"""Private checkpoint. Hash all scoped inputs and outputs, verify the ZIP by reading it back."""
import os,sys,hashlib,zipfile,re
from pathlib import Path
root=Path(__file__).resolve().parents[1];os.chdir(root)
assert __debug__
def guard():
    z=os.statvfs(root)
    if z.f_bavail*z.f_frsize<16500000000:raise SystemExit('Hold for reserve')
def sha(raw):return hashlib.sha256(raw).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def provenance():
    for f in ['snapshot','pin71']:
        for row in Path('logs/'+f+'.log').read_text().splitlines():
            h,*names=row.split()
            q=Path('inputs')/names[1] if f=='snapshot' else Path(names[0])
            assert h==digest(q)
    for name in ['partial','lower','upper','restricted']:
        assert digest('inputs/'+name+'71.json')==digest('inputs/snapshot/joint/'+name+'/071.json')
    for name in ['balls','dual','control']:
        assert digest('inputs/'+name+'.py')==digest('inputs/snapshot/2026-12-23-erdos170-weekly-b/programs/hexmod/'+name+'.py')
    a=Path('inputs/trees.log').read_text().splitlines()
    b=Path('logs/trees71.log').read_text().splitlines()
    def norm(l):
        cols=l.split()[1:]
        return cols[:-1] if cols[0]=='complete' else cols
    assert len(b)==8 and list(map(norm,b))==list(map(norm,a[:8]))
    for name,count in [('prior',23),('geometry',3),('lift',10),('critical',6),('subdivision',2),('moment',4),('case71',5),('diffuse',1)]:
        lines=Path('logs/lean-'+name+'.log').read_text().splitlines()
        assert len(lines)==count+1 and '4.31.0' in lines[0]
        assert all(v.endswith(('does not depend on any axioms','[propext]','[propext, Classical.choice, Quot.sound]')) for v in lines[1:])
    for f in Path('lean').glob('*.lean'):
        assert not re.search(r'\b(sorry|admit|native_decide|axiom)\b',f.read_text())
    names=['extract','lift','examples71','separation71','bridge71','verify71','second-final','obstruction71','diffuse71']
    assert Path('logs/quick.log').read_text()==''.join(Path('logs/'+n+'.log').read_text() for n in names)
    for note in [Path('README.md'),Path('RUN.md'),*Path('notes').glob('*.md')]:
        for v in re.findall(r'\]\(([^)]+)\)',note.read_text()):
            if '://' not in v:assert (note.parent/v).is_file(),(note,v)
def items():
    parts=[Path('README.md'),Path('RUN.md')]
    for name in ['notes','lean','inputs','results','logs','checks']:
        for p in Path(name).rglob('*'):
            if p.name.startswith('.') or '__pycache__' in p.parts:continue
            assert not p.is_symlink()
            if p.is_file():parts.append(p)
    return sorted(parts)
def package():
    guard();provenance()
    paths=items()
    data=''.join(digest(p)+'  '+str(p)+'\n' for p in paths).encode()
    index=Path('SHA256SUMS')
    archive=Path('PRIVATE-170-lift.zip')
    if not index.exists():
        with index.open('xb') as out:out.write(data)
    assert index.read_bytes()==data
    if not archive.exists():
        guard()
        with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
            for p in [*paths,index]:
                guard()
                zi=zipfile.ZipInfo(str(p),date_time=(2026,12,30,0,0,0))
                zi.external_attr=0o600<<16
                z.writestr(zi,p.read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert z.namelist()==list(map(str,[*paths,index]))
        for p in [*paths,index]:assert sha(z.read(str(p)))==digest(p)
    print('payloads',len(paths),'ZIP entries',len(paths)+1,'bytes',archive.stat().st_size)
    print('SHA256SUMS',digest(index))
    print(archive,digest(archive))
    print('PASS pinned inputs, tree outcomes, 54 Lean axiom reports, replay logs, local note links and ZIP byte comparison')
if __name__=='__main__':package()
