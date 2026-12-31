"""Recount the disjoint atlas. Check relevant archived manifests and six prefix covers."""
import csv, json, hashlib, os
from pathlib import Path
from collections import Counter
if not __debug__:raise RuntimeError("Do not disable assertions")
base=Path(__file__).resolve().parents[1]
runs=Path(os.environ.get('ERDOS_RUNS',Path.home()/'Documents/ChatGPT/math breakthroughs/runs'))
j=base.parent/'erdos170-2026-12-26/joint'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for folder in [j]+[runs/r for r in ('2026-12-27-erdos170-recovered-certificate','2026-12-27-erdos170-weekly','2026-12-28-erdos170-rect180')]:
 manifest=folder/'SHA256SUMS'
 rows=manifest.read_text().splitlines()
 for row in rows:
  key,f=row.split(None,1)
  name=Path(f.strip())
  assert not name.is_absolute() and '..' not in name.parts
  path=folder/name
  assert path.resolve().is_relative_to(folder.resolve()) and sha(path)==key,(folder,name)
 print('hashes',folder.name,len(rows),sha(manifest))
cells=list(csv.DictReader(open(j/'map/rectangles.csv')))
assert sorted(int(c['id']) for c in cells)==list(range(182))
print('atlas',Counter(c['category'] for c in cells))
assert Counter(c['category'] for c in cells)=={'window':128,'leaf':32,'pass':15,'cut':6,'prior':1}
for tag in ['pass','cut','prior']:
 print(tag,[(int(c['id']),c['method']) for c in cells if c['category']==tag])
for i in (15,70,71,74,75):
 assert next(r for r in cells if int(r['id'])==i)['category']=='leaf'
 name='%03d.json'%i
 def p(f):return j/f/name
 def r(f):return json.loads(p(f).read_bytes())
 for f in ('lower','upper'):
  assert r(f)['companion_sha256']==sha(p('partial'))
  assert r(f)['joint']['source']==r('partial')['source_hash']
 for tag in (['partial','restricted'] if i==71 else ['partial']):
  d=r(tag)
  w=d['joint']['word'];n=len(w);start=1<<(n-1);pos=start
  assert len(d['tree'])==len(d['others'])+1==32
  assert w=='1'*27 and w not in d['others']
  for word in sorted(list(d['others'])+[w]):
   step=1<<(n-len(word))
   assert int(word,2)*step==pos and word.startswith('1')
   pos+=step
  assert pos==2**n and pos-start==d['words']
  if tag=='restricted':
   assert d['anchor']==sha(p('lower')) and d['extract']==[59,1000]
  print('prefix cover',i,tag,n,len(d['tree']),pos-start)
print('All counts are local. Prefix coverage alone gives no positivity conclusion.')
