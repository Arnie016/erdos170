import os,sys,time,json,hashlib,math,resource
from pathlib import Path
assert __debug__, 'Do not disable assertions'
if len(sys.argv)<4:raise SystemExit('Usage from joint/: python3 -IBS <script> <runs> <v2> 71 15 70 74 75')
if os.statvfs('.').f_bavail*os.statvfs('.').f_frsize<16000000000:raise SystemExit('Reserve')
from fractions import Fraction as F
now=time.monotonic()
def log(*a): print(round(time.monotonic()-now,1),*a,flush=True)
R=Path(sys.argv[1]); V=Path(sys.argv[2])/'anc'
os.environ['HEX_R']='6091/2500'
sys.path[:0]=[str(R/'2026-12-23-erdos170-weekly-b/programs/hexmod'),str(V)]
import verify as src, rules as m, control as c, dual
def h(x):return hashlib.sha256(x).hexdigest()
pins={s.split(None,1)[1].strip().removeprefix('./'):s.split()[0] for s in open('SHA256SUMS') if s.strip()}
def get(name):
 raw=Path(name).read_bytes(); assert h(raw)==pins[name];return src.decode(raw)
raw=(V/'data.json').read_bytes(); SHA=h(raw)
assert SHA=='6b306a958003e399eb33fd11f933c1a1d476145b262b5e15ff76d4dd41f87257'
data=src.decode(raw)
assert len(data)==182 and c.R.x*2500==6091*m.Q and c.R.e==0
for r in data:src.shape(r)
src.tile(data)
den,H,theta=c.common();N=len(den)+1;S=10**9;E=20
assert N==2447 and len(theta)==2520 and all(row[-1]==0 for row in H)
D=c.COST.x+c.COST.e
assert D*10**6>=28539*m.Q
log('common',D,m.Q,N)
class Capture(dual.Box):
 def __init__(self,lo,hi,a,b):
  self.a=a;self.b=b;self.cols=[]
  super().__init__(H,lo,hi)
  if a:
   self.D=[];self.P=[]
   for v,l,u in zip(H,lo,hi):
    r=[F((b-a)*v[t],b) for t in self.order]
    dirs=[[math.floor(l-E-x) for x in r],[math.ceil(u+E-x) for x in r]]
    self.D.append(dirs);self.P.append([dual.pack(q) for q in dirs])
 def pos(self,Y):
  if self.a:
   assert self.order[-1]==N-1 and 2*Y.b<dual.BASE-1
   star=(Y.a+(1<<(dual.BITS*(N-1)-1)))>>(dual.BITS*(N-1))
   assert abs(star)<=Y.b
   Y=Y.times(self.b-self.a)+self.one.times(star*self.a)
  return super().pos(Y)
 def vector(self,values):
  self.cols.append(tuple(values));return super().vector(values)
def replay(i,restricted):
 name='%03d.json'%i
 orig=get('partial/'+name); origH=pins['partial/'+name]
 _,lo,hi,params,k,words=data[i]
 assert orig['box']==[lo,hi] and orig['k']==k and len(params)==len(orig['windows'])==27
 if restricted:
  assert i==71
  pilot=get('pilot/'+name)
  anchor=get('lower/'+name)
  assert anchor['sigma_floor_e9']>=59000000
  p=get('restricted/'+name)
  assert p['anchor']==pilot['anchor']==pins['lower/'+name]
  assert p['extract']==pilot['extract']==[59,1000] and pilot['prior']==orig['source_hash']
  inputs=[p];a,b=p['extract'];W=[r['p'] for r in pilot['wins']]
  source=pins['pilot/'+name]
 else:
  p=orig; a=0;b=1;W=p['windows'];inputs=[get(t+'/'+name) for t in ['lower','upper']]
  source=p['source_hash']
  assert all(d['companion_sha256']==origH for d in inputs)
 assert len(W)==27 and set(words)==set(p['others'])|{'1'*27} and len(p['others'])==31
 box=Capture(lo,hi,a,b);m.check_slope(box,k)
 roots=[m.root(row,den,box) for row in W]
 assert len(box.cols)==108
 log(i,a,'windows',len(W),box.queries)
 for d in inputs:
  assert d['joint']['source']==source and d['joint']['word']=='1'*27 and d['joint']['input']==SHA
  allones(i,d,lo,hi,roots,box,a,b)
 ptr=1<<26;ct=0
 for word in sorted(p['others']):
  n=1<<(27-len(word)); assert int(word,2)*n==ptr;ptr+=n
  proof=p['others'][word]
  assert proof[-1]>0; ct+=m.branch(word,proof,roots,theta,box,k)
 assert ptr==(1<<27)-1
 log('complete tree',i,a,len(roots),ptr+1-(1<<26),ct,box.queries,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
def allones(i,d,lo,hi,roots,box,a,b):
 p=d['joint']; shift=d.get('shift',0); margin=p['margin']; z=p['z']; tag=p.get('sigma_bound',False)
 assert z>0 and p['target']=='6091/2500' and margin>0 and bool(shift)!=tag
 assert len(p['T'])==len(p['U'])==11 and len(p['c'])==27 and 'real' not in p and not p.get('mass')
 C=-((-D*S*S*z)//(2*m.Q))
 if tag:assert C==d['star_charge'] and margin*S**3//C==d['sigma_floor_e9']
 else:assert S-margin*S//shift==d['sigma_ceiling_e9']
 def fix(x):
  u,v=x;return (u,v,math.isqrt(u*u+v*v)+1)
 def dot(q,x,y):return q[0]*x-q[1]*y
 cp=list(map(fix,p['c']));T=list(map(fix,p['T']));U=[list(map(fix,r)) for r in p['U']]
 prices=[-((-D*S*S*(u*u+v*v))//(2*m.Q*z)) for u,v,r in T]
 bins=[F(j) for j in p['bins']];assert bins==sorted(bins) and bins[-1]==F(501,500)
 labels=[sum(F(501*(16*(j//17)+j%17),500*16*144)>q for q in bins) for j in range(2,17*144)]+[10]
 assert labels.count(10)==1
 vectors=[[1]*N,[0]*(N-1)+[1]]+[box.cols[4*j+k] for j in range(27) for k in [0,1]]+[[int(k==g) for k in labels] for g in range(11)]+list(H)
 bits=192; top=1<<(bits-1); unit=((1<<(N*bits))-1)//(2*top-1)
 def encode(v):
  assert len(v)==N and max(map(abs,v))<2**62
  return int.from_bytes(b''.join((x+2**62).to_bytes(24,'little') for x in v),'little')-(2**62)*unit
 packed=list(map(encode,vectors)); sizes=[max(map(abs,v)) for v in vectors]
 mask=top*unit
 st=d['inequalities']; value,mark,lag=st['least_excess']
 assert value>0 and st['margin_units']==margin and len(st['slopes'])==2520
 maxbits=0
 for r,(x,y) in enumerate(st['slopes']):
  base=(shift-margin)*S*S; mult=[]
  for j,(q,(_,cap,marks)) in enumerate(zip(cp,roots)):
   f1,f2,y1,y2,n,e=marks[r]
   base+=S*dot(q,f1,f2)-q[2]*(e+E*(S+cap+n))
   mult.extend([dot(q,y1,y2),-q[0]*y2-q[1]*y1])
  for g,q in enumerate(T):
   w=S*(dot(q,*theta[r])-E*q[2])-prices[g]
   for j,t in enumerate(U[g]):
    _,cap,marks=roots[j];f1,f2,_,_,n,err=marks[r]
    w+=S*(dot(t,f1,f2)-E*t[2])-t[2]*(err+cap*n)
   mult.append(w)
  v=[base,(-C-shift*S*S if not tag else 0)]+mult
  star=sum(q*col[-1] for q,col in zip(v,vectors[:-2],strict=True))
  v=[b*(b-a)*u for u in v]+[-(b-a)*x,-(b-a)*y]
  v[0]+=b*a*star+b*(x*(lo[0]-E if x>=0 else hi[0]+E)+y*(lo[1]-E if y>=0 else hi[1]+E))
  if r==mark:
   found=sum(q*col[lag] for q,col in zip(v,vectors,strict=True))
   assert found==value,(found,value,r,lag)
  v[0]-=value
  cap=sum(abs(q)*z for q,z in zip(v,sizes,strict=True)); assert cap<top
  maxbits=max(maxbits,cap.bit_length())
  comp=mask+sum(q*col for q,col in zip(v,packed,strict=True) if q)
  assert (mask & comp)==mask,(r,cap)
 log(i,'all ones',a,tag,value,mark,lag,2520*N,maxbits)
for i in map(int,sys.argv[3:]):
 replay(i,False)
 if i==71:replay(i,True)
