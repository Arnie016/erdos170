"""Build and read back the internal review bundle. No network. Only explicit folders."""
from pathlib import Path
import hashlib,subprocess,sys,os,zipfile
if not __debug__:raise RuntimeError("Assertions required")
root=Path(__file__).resolve().parents[1]
os.chdir(root)
def guard():
 a=os.statvfs(".")
 if a.f_bavail*a.f_frsize<16_500_000_000:raise SystemExit('Reserve')
def h(raw):return hashlib.sha256(raw).hexdigest()
items=[Path('README.md'),Path('RUN.md')]
for prefix in ('checks','review','lean','inputs','logs'):
 for path in Path(prefix).rglob('*'):
  if path.name.startswith('.') or '__pycache__' in path.parts:continue
  assert not path.is_symlink()
  if path.is_file():items.append(path)
assert not any(p.name=='UNSENT.md' or '.work' in p.parts for p in items)
assert sum(p.stat().st_size for p in items)<10_000_000
guard()
manifest=Path('SHA256SUMS')
manifest.write_text(''.join(h(p.read_bytes())+'  '+p.as_posix()+'\n' for p in sorted(items)))
subprocess.run([sys.executable,'-IBS','checks/integrity.py'],check=True)
items.append(manifest)
guard()
out=Path('PRIVATE-170-review.zip')
with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED) as z:
 for p in sorted(items):z.write(p,p.as_posix())
with zipfile.ZipFile(out) as z:
 assert z.testzip() is None and set(z.namelist())=={p.as_posix() for p in items}
 for p in items:assert p.read_bytes()==z.read(p.as_posix())
guard()
key=h(out.read_bytes())
Path(str(out)+'.sha256').write_text(key+'  '+out.name+'\n')
print('Bundle read back',len(items),'files',out.stat().st_size,'bytes',key)
