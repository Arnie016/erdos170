import json,hashlib,pathlib,collections,os,sys
P=pathlib.Path.home()/'Documents/ChatGPT/math breakthroughs/runs'
A=P/'2026-12-23-erdos170-allones-cells'; C=P/'2026-12-23-erdos170-exact-cover'; D=P/'2026-12-23-erdos170-weekly/data/hexagon-2612.03517v2/anc/data.json'
def pairs(p):
 d={}
 for k,v in p:
  assert k not in d,k;d[k]=v
 return d
def read(p): return json.loads(p.read_text(),object_pairs_hook=pairs)
def manifest(p):
 found=set()
 for l in (p/'SHA256SUMS').read_text().splitlines():
  h,n=l.split('  ',1); assert n not in found;found.add(n);assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n
 return len(found),found
n,f=manifest(A);m,g=manifest(C)
d=read(C/'tailored.json');raw=read(D)[53]
assert hashlib.sha256(D.read_bytes()).hexdigest()==d['source_sha256']
assert d['rectangle']==53 and d['moments']==[25,57,42,65,137] and d['lo']==raw[1] and d['hi']==raw[2]
e=d['edges']
for a,r in zip(e,d['ranges']):
 assert len(a)==11 and a[0]==r['lo'] and a[-1]==r['hi'] and all(x<y for x,y in zip(a,a[1:]))
base={(c['i'],c['j']):c for c in d['cells']}
assert len(base)==len(d['cells'])==100 and set(base)=={(i,j) for i in range(10) for j in range(10)}
pieces=collections.defaultdict(list); cells={}
for path in (A/'cells').glob('*.json'):
 assert str(path.relative_to(A)) in f
 x=read(path); cells[path.name]=x;i,j=x['cell'];assert x['rect']==53 and x['R']=='6091/2500'
 assert x['slabs'][:2]==[[42,e[0][i],e[0][i+1]],[65,e[1][j],e[1][j+1]]]
 assert base[(i,j)]['m']<=0
 assert len(x['slabs']) in (2,3)
 if len(x['slabs'])==3: assert x['slabs'][2][0]==137 and x['slabs'][2][1]<x['slabs'][2][2]
 assert x['cell_lo']==raw[1]+[s[1] for s in x['slabs']] and x['cell_hi']==raw[2]+[s[2] for s in x['slabs']]
 assert x['moments']==[25,57]+[s[0] for s in x['slabs']] and x['k']==raw[4]
 assert x['windows']==len(x['params']) in (20,21) and all(len(p)==9 and all(type(z)==int for z in p) for p in x['params'])
 assert x['word']=='1'*x['windows']
 if x['status']=='PASS':
  assert x['certified_slack']==x['leaf'][3]>0
  pieces[(i,j)].append((path.name,x))
 else: assert x['status']=='LEAF_FAILS_EXACT' and not x['certified_slack']
trees={}; total=0; minslack=10**99
# independent interval arithmetic for exhaustive sign-word coverage, binary intervals rather than authors' sum of cardinalities
for path in (A/'trees').glob('*.json'):
 assert str(path.relative_to(A)) in f
 t=read(path);name=t['piece'];x=cells[name];assert name not in trees;trees[name]=t
 assert path.name==name.replace('cell-','tree-') and x['status']=='PASS' and t['status']=='WHOLE_TREE'
 nv=x['windows']; assert t['windows']==nv and t['words']==len(t['leaves']) and set(t['leaves'])==set(t['how'])
 assert x['word'] not in t['leaves']
 intervals=[]
 for w,l in list(t['leaves'].items())+[(x['word'],x['leaf'])]:
  assert 1<=len(w)<=nv and w.startswith('1') and set(w)<=set('01') and len(l)==4 and l[3]>0
  if w in t['how']: assert t['how'][w][1]==l[3]
  z=int(w,2)<<(nv-len(w)); intervals.append((z,z+(1<<(nv-len(w)))))
  minslack=min(minslack,l[3])
 at=1<<(nv-1)
 for a,b in sorted(intervals):assert a==at,(name,a,at);at=b
 assert at==1<<nv
 total+=len(t['leaves'])
empty=covered=split=0; used=set(); split_info=[]
for ij,c in base.items():
 pp=[(n,x) for n,x in pieces[ij] if n in trees]
 if c['m']>0: assert not pp;empty+=1;continue
 if any(len(x['slabs'])==2 for n,x in pp):assert len(pp)==1;covered+=1;used.add(pp[0][0]);continue
 a=c['range137']['lo']; b=c['range137']['hi']; end=a; assert len(pp)==2
 for n,x in sorted(pp,key=lambda p:p[1]['slabs'][2][1]):
  _,l,h=x['slabs'][2];assert l==end;end=h;used.add(n)
 assert end==b
 split+=1;split_info.append((ij,a,b))
assert used==set(trees)
print('Manifest entries:',n if False else len(f),m,'; grid cells',len(base),'empty',empty,'whole',covered,'split',split)
print('Split exact endpoints:',split_info)
print('Trees',len(trees),'other leaves',total,'min slack all leaves',minslack,'extra PASS files',set(cells)-used-{n for n,x in cells.items() if x['status']!='PASS'})
print('STRUCTURAL PASS only; positivity not checked.')
# Independently evaluate each saved Farkas vector as a direct control-column inequality.
# Uses authors' Bernstein enclosure functions, not tailored.py's cut/extrema routines.
os.environ['HEX_R']='6091/2500'
sys.path.insert(0,str(P/'2026-12-23-erdos170-weekly-b/programs/hexmod'))
import control as c
den,H,_=c.common()
for omega in (42,65,137):
 z=c.rat(omega)
 H.append([c.approx((c.T/z).sq()*u/v)[0] for (u,_),v in zip(c.lag(z,0),den,strict=True)]+[0])
assert hashlib.sha256(json.dumps(H,separators=(',',':')).encode()).hexdigest()==d['H_sha256']
cols=list(zip(*H));S=10**9;E=20
def weighted(col,lo,hi,w):
 k=len(lo);assert len(w)==2*k and all(type(x)==int and x>=0 for x in w)
 return sum(w[i]*(lo[i]-E-col[i])+w[k+i]*(col[i]-hi[i]-E) for i in range(k))
def bounds(z,lo,hi,j):
 for col in cols:
  assert (z['hi']-E)*S>=col[j]*S-weighted(col,lo,hi,z['wu'])
  assert (-z['lo']-E)*S>=-col[j]*S-weighted(col,lo,hi,z['wl'])
for j,z in enumerate(d['ranges'],2):bounds(z,d['lo'],d['hi'],j)
for (i,j),cell in base.items():
 lo=d['lo']+[e[0][i],e[1][j]];hi=d['hi']+[e[0][i+1],e[1][j+1]]
 if cell['m']>0:
  assert all(weighted(col,lo,hi,cell['w'])>=cell['m']>0 for col in cols)
 else:bounds(cell['range137'],lo,hi,4)
print('Independent exact column inequalities PASS: columns',len(cols),'3 outer ranges, 25 exclusions, 75 conditional h137 ranges; reuses Bernstein control generator, not independent enclosures.')
