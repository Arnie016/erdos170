"""New proof checker for these four trees. No imports from the project.
Fresh mode does not read the old verifier, its control values or proposed slopes.
Reference mode checks each original rounded control against an independent
enclosure and tests all supplied joint slopes verbatim.
"""
import array,ctypes as ct,gzip,math,os,sys,time,json
from fractions import Fraction
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from enclose import B,S,SOURCE,INPUT,SRC,E,read,write,sha,ceil,cert,cost,delta,P,top
assert __debug__
N,M=2447,2520
ROWS=read(SRC);assert sha(SRC)==INPUT
TAGS=('177','045','072','wide072')
def integer(n):return type(n) is int
def validpair(v):return type(v) is list and len(v)==2 and all(map(integer,v))
def gridnorm(c):return math.isqrt(c[0]**2+c[1]**2)+1
def real(c,x,y):return c[0]*x-c[1]*y
def directions():
    for i in range(10):
        x=100-i*i;y=20*i;d=100+i*i
        assert x*x+y*y==d*d
        for j in range(4):
            yield x,y,d
            x,y=y,-x
def summary_check(tag,d):
    i=int(tag[-3:])
    raw=ROWS[i];p=d['joint'];n=len(d['windows'])
    assert raw[0]==243625000 and raw[4]==d['k'] and n==len(raw[3])
    assert d['target']==p['target']=='6091/2500' and p['input']==INPUT
    assert p['rect']==d['rect']==i and p['source']==d['source_hash']
    assert len(d['tree'])==len(raw[5]) and set(raw[5])=={v['word'] for v in d['tree']}
    assert len(d['others'])+1==len(d['tree']) and set(d['others'])==set(raw[5])-{p['word']}
    assert p['word']=='1'*n and d['words']==1<<(n-1)
    assert all(1<=len(w)<=n and w.startswith('1') and set(w)<=set('01') for w in raw[5])
    # A trie proof of complete coverage, without assuming any order.
    pending=['1'];visited=set()
    while pending:
        w=pending.pop()
        if w in raw[5]:visited.add(w)
        else:
            assert len(w)<n
            pending.extend([w+'0',w+'1'])
    assert visited==set(raw[5]) and sum(1<<(n-len(w)) for w in visited)==d['words']
    if tag in ('072','177'):
        assert p['envelope']==sha(SOURCE/'envelope.json')
        a=read(SOURCE/'envelope.json')['map']['rectangles'][i]['box']
        assert d['box']==[a[:2],a[2:]]
        route=SOURCE/'clipped'
    else:
        assert d['box']==raw[1:3] and 'envelope' not in p
        route=(SOURCE/'joint/tight') if tag=='045' else SOURCE/'fixed'
    f=route/('%03d.json'%i)
    assert p['source']==sha(f)
    original=read(f)
    assert d['windows']==[v['p'] for v in original['wins']]
    assert d['box']==[original['lo'],original['hi']]
    assert set(p)<=set('rect source bins c T U z input target word margin envelope real mass'.split())
    assert p.get('mass',0)==0
    assert len(p.get('real',[]))==(8 if tag=='wide072' else 0)
    for v in d['tree']:
        w=v['word']
        assert v['margin']==(p['margin'] if w==p['word'] else d['others'][w][3])>0
        assert (v['kind']=='joint')==(w==p['word'])
def compare_fresh(x,y):
    # Triangle inequality with the per-family analytic radii from enclose.py.
    fact=x['summary']['rounding']['max_error_e15'];worst=Counter();cnt=Counter();changed=Counter()
    def compare(k,a,b):
        assert validpair(a) and validpair(b)
        r=((a[0]-b[0])**2+(a[1]-b[1])**2)*10**12
        dist=(math.isqrt(r-1)+1) if r else 0
        worst[k]=max(worst[k],dist+fact[k])
        cnt[k]+=1;changed[k]+=int(dist>0)
    for a,b in zip(x['theta'],y['theta'],strict=True):compare('theta',a,b)
    for c,d in zip(x['h'],y['h'],strict=True):
        for a,b in zip(c,d,strict=True):compare('h',[a,0],[b,0])
    fee_equal=0
    for w,u in zip(x['w'],y['w'],strict=True):
        assert all(w[t]==u[t] for t in ('params','eta','h','b2'))
        for k in ('beta','gamma'):
            for a,b in zip(w[k],u[k],strict=True):compare(k,a,b)
        for a,b in zip(w['mark'],u['mark'],strict=True):
            compare('F',a[:2],b[:2]);compare('q',a[2:4],b[2:4])
            assert b[4]>=a[4] and b[5]>=a[5],('charge',a,b)
            assert gridnorm(b[2:4])<=b[4]
            fee_equal+=int(b[4:]==a[4:])
    assert set(x['extra'])==set(y['extra'])
    wave_gap=[]
    for f,(h,z) in x['extra'].items():
        hh,zz=y['extra'][f]
        for a,b in zip(z,zz,strict=True):compare('other_real',a,b)
        for a,b in zip(h,hh,strict=True):
            assert b>=a,('insufficient additional upper bound',a,b)
            wave_gap.append(b-a)
    assert max(worst.values())<=E*10**6
    assert y['D'][0]*P>=(cost.x+cost.err)*y['D'][1]
    center,rad=y['delta']
    assert (center-rad)*P<=(delta.x-delta.err)*10**38<=(delta.x+delta.err)*10**38<=(center+rad)*P
    return dict(max_distance_e15=dict(worst),rounded_pairs=dict(cnt),changed_pairs=dict(changed),
                fee_equal=fee_equal,extra_upper_spare_range=[min(wave_gap),max(wave_gap)] if wave_gap else [],
                cost_excess_units_1e38=y['D'][0]-x['D'][0])
def pack(x):return x.to_bytes(16,sys.byteorder,signed=True)
def unpack(buf,j):return int.from_bytes(buf[16*j:16*(j+1)],sys.byteorder,signed=True)
def vec(z):
    v=array.array('q',z)
    assert v.itemsize==8 and max(map(abs,v))<2**62
    return v
class Domain:
    def __init__(self,d,obj,proof=None,pure=False):
        self.data=obj;self.proof=proof;self.pure=pure
        self.h=obj['h'];lo,hi=d['box']
        assert len(lo)==len(hi)==len(self.h)==2
        assert all(len(z)==N and z[-1]==0 for z in self.h)
        self.limits=[lo[0]-E,lo[1]-E,hi[0]+E,hi[1]+E]
        self.hraw=vec(self.h[0]+self.h[1]);self.lraw=vec(self.limits)
        assert max(map(abs,self.hraw))<2**34 and max(map(abs,self.lraw))<2**34
        self.prev=[0,0]
        self.store=[];self.maxima=Counter();self.count=Counter()
        self.mins={}
        self.native=None
        if proof is None:
            lib=ct.CDLL(str(B/'.work'/'planes.so'));self.native=lib.plane
            self.native.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*5+[ct.c_int]
            self.native.restype=ct.c_int
    def matrix(self,cols):
        self.cols=cols;self.maxcol=[max(map(abs,v)) for v in cols]
        assert all(len(v)==N for v in cols) and len(cols)<=120
        self.buffer=vec(z for v in cols for z in v)
        self.prev=[0,0]
        if self.pure:self.rows=list(zip(*cols,strict=True))
    def exact(self,a,x,y,j):
        u,v=self.limits[2 if x<0 else 0],self.limits[3 if y<0 else 1]
        return sum(t*z[j] for t,z in zip(a,self.cols,strict=True))+x*(u-self.h[0][j])+y*(v-self.h[1][j])
    def test(self,a,kind,mark,fixed=None,record=True):
        assert all(map(integer,a)) and len(a)==len(self.maxcol)
        total=sum(abs(v)*t for v,t in zip(a,self.maxcol,strict=True))
        assert total<1<<122
        if self.proof is not None:
            x,y,value,j=self.proof[len(self.store)]
            assert fixed is None or fixed==[x,y]
        else:
            io=ct.create_string_buffer(b''.join(map(pack,fixed if fixed is not None else self.prev))+bytes(48))
            weights=ct.create_string_buffer(b''.join(map(pack,a)))
            ok=self.native(N,len(a),self.buffer.buffer_info()[0],weights,self.hraw.buffer_info()[0],
                     self.lraw.buffer_info()[0],io,int(fixed is None))
            x,y,value,j,ntries=[unpack(io.raw,k) for k in range(5)]
            if not record:
                assert ok in (0,1)
                return ok,value,j
            assert ok==1,(kind,mark,'no exact plane',ok,x,y,value,j,ntries)
            assert fixed is None or fixed==[x,y]
            self.maxima['proposal_iterations']=max(self.maxima['proposal_iterations'],ntries)
        assert abs(x)<2**83 and abs(y)<2**83 and 0<=j<N and value>0
        self.prev=[x,y]
        assert value==self.exact(a,x,y,j)
        # Optional independent Python scan of every entry, arbitrary precision.
        if self.pure:
            from operator import mul
            u,v=self.limits[2 if x<0 else 0],self.limits[3 if y<0 else 1]
            val,col=min((sum(map(mul,a,r))+x*(u-i)+y*(v-k),s)
                  for s,(r,i,k) in enumerate(zip(self.rows,*self.h)))
            assert (val,col)==(value,j)
        self.store.append([x,y,value,j])
        self.count[kind]+=1
        key=[value,str(mark),j]
        self.mins[kind]=min(key,self.mins.get(kind,key))
        # Recompute the unpermuted absolute-sum bound and the original
        # native implementation's bound (it folds the constants into a[0]).
        hx=self.limits[2 if x<0 else 0];hy=self.limits[3 if y<0 else 1]
        folded=total-abs(a[0])+abs(a[0]+x*hx+y*hy)+abs(x)*self.hmax[0]+abs(y)*self.hmax[1]
        assert folded<2**124 and self.maxcol[0]==1
        wide=total+abs(x)*(abs(hx)+self.hmax[0])+abs(y)*(abs(hy)+self.hmax[1])
        assert wide<2**126
        self.maxima['max_abs_sum']=max(self.maxima['max_abs_sum'],wide)
        self.maxima[kind+'_folded_bound']=max(self.maxima[kind+'_folded_bound'],folded)
        self.maxima['max_abs_multiplier']=max(self.maxima['max_abs_multiplier'],abs(x),abs(y))
        self.maxima['max_raw_column']=max(self.maxima['max_raw_column'],max(self.maxcol))
        return value,j
    def disks(self,d):
        self.hmax=[max(map(abs,r)) for r in self.h]
        self.matrix([[1]*N,[0]*(N-1)+[1]])
        self.test([2*S*S,-d['k']*S*S],'slack',0)
        capmin=[]
        for j,w in enumerate(self.data['w']):
            assert w['params']==d['windows'][j]
            _,_,_,_,a,g,p,_,_=w['params']
            bounds={}
            for key,limit in [('beta',a),('gamma',g)]:
                self.matrix([[1]*N,*zip(*w[key],strict=True)])
                spare=[]
                for x,y,r in directions():
                    val,k=self.test([S*r*(199*limit-200*E),-200*x*S,-200*y*S],key,j)
                    spare.append(val//(200*r))
                assert len(spare)==40
                bounds[key+'_projection_slack_e18']=min(spare)
                if key=='beta':
                    bounds['strip_slack_e18']=min(self.test([(p-E)*S*S,i*S*S,0],'strip',j)[0]//S for i in (-1,1))
            capmin.append(bounds)
        return capmin
def signs(d):
    a=[[1]*N,[0]*(N-1)+[1]]
    for w in d['w']:a.extend(zip(*w['beta'],strict=True))
    return a
def companion(domain,leaf,word):
    obj=domain.data
    D,Q=obj['D'];c,y,adjust,mu=leaf;n=len(word)
    assert not adjust and len(c)==n+1 and all(map(validpair,c)) and integer(mu) and mu>0 and integer(y) and y>0
    t=c[-1];m=gridnorm(t);modes=[(c[j],gridnorm(c[j]),obj['w'][j]['params'][4],obj['w'][j]['mark'],word[j]=='0') for j in range(n)]
    amp=m*ceil(D*S*S,Q)
    full=m*ceil(D*y*S,2*Q);atom=m*ceil(D*S**3,2*y*Q)
    used=0;simple_least=None;plane_least=None
    pad=[0]*(2*(len(obj['w'])-n))
    for r,(tx,ty) in enumerate(obj['theta']):
        base=S*(real(t,tx,ty)-m*E)-mu*S*S
        direct=base-amp;scalar=base-full;pair=[]
        for z,size,cap,table,flip in modes:
            f,h,g,k,nq,err=table[M-1-r if flip else r]
            credit=S*real(z,f,h)-size*(E*S+err+E*cap)
            direct+=credit-size*nq*cap
            scalar+=credit-size*nq*E
            pair.extend([real(z,g,k),real(z,-k,g)])
            # second component is -Re(c)*Im(q) - Im(c)*Re(q)
        if direct>0:
            simple_least=min(direct,simple_least or direct)
            continue
        used+=1
        val,_=domain.test([scalar,-atom]+pair+pad,'companion',word+':'+str(r))
        plane_least=min(val,plane_least or val)
    return dict(word=word,margin_e9=mu,direct=M-used,affine=used,
                direct_spare_e27=simple_least,affine_spare_e27=plane_least)
def groupcols(bins):
    v=[Fraction(s) for s in bins]
    assert v==sorted(set(v)) and v[-1]==Fraction(501,500)
    idx=[]
    for cell in range(144):
        for j in range(17):
            if cell==0 and j<2:continue
            l=Fraction((16*cell+j)*501,500*144*16)
            idx.append(sum(b<l for b in v))
    idx.append(len(v))
    assert len(idx)==N
    return [[int(i==k) for i in idx] for k in range(len(v)+1)]
def joint_matrix(obj,p):
    return signs(obj)+groupcols(p['bins'])+[obj['extra'][str(t['w'])][0] for t in p.get('real',[])]
def joint_row(obj,p,r):
    # Taylor modes, grouped corrections and real waves, in S^-3 units.
    D,Q=obj['D'];Z=p['z']
    tx,ty=obj['theta'][r]
    base=-p['margin']*S*S
    directions=[]
    for j,c in enumerate(p['c']):
        w=obj['w'][j];cap=w['params'][4]
        fx,fy,qx,qy,dq,fee=w['mark'][r]
        base+=S*real(c,fx,fy)-gridnorm(c)*(S*E+fee+E*(cap+dq))
        directions.extend([real(c,qx,qy),real(c,-qy,qx)])
    tariffs=[]
    for z,more in zip(p['T'],p['U'],strict=True):
        qn=gridnorm(z)
        if 'base_theta' in p:
            c=p['base_theta']
            qn=gridnorm(c)+gridnorm([z[0]-c[0],z[1]-c[1]])
            assert qn>=gridnorm(z)
        group=S*(real(z,tx,ty)-qn*E)-ceil(D*(z[0]**2+z[1]**2)*S*S,2*Q*Z)
        for j,u in enumerate(more):
            w=obj['w'][j];cap=w['params'][4]
            fx,fy,_,_,dq,fee=w['mark'][r]
            group+=S*real(u,fx,fy)-gridnorm(u)*(S*E+fee+cap*dq)
        tariffs.append(group)
    waves=[]
    for t in p.get('real',[]):
        a=t['coef'];u=t['t']
        assert integer(u) and u>0
        wx,wy=obj['extra'][str(t['w'])][1][r]
        base+=S*(real(a,wx,wy)-gridnorm(a)*E)-ceil((a[0]**2+a[1]**2)*S*S,2*u)
        waves.append(-(S*u//2))
    return [base,-ceil(D*Z*S*S,2*Q)]+directions+tariffs+waves
def check_joint(dom,p,saved,use_saved,negative=False):
    obj=dom.data
    assert len(p['c'])==len(obj['w']) and p['word']=='1'*len(obj['w'])
    assert integer(p['margin']) and p['margin']>0 and integer(p['z']) and p['z']>0
    assert len(p['T'])==len(p['bins'])+1==len(p['U'])
    assert all(len(u)<=len(obj['w']) for u in p['U'])
    assert all(map(validpair,p['T']+p['c']+sum(p['U'],[])))
    assert len(obj['theta'])==M and len(saved['slopes'])==M
    assert saved['margin_units']==p['margin'] and saved['affine']==M and saved['literal']==M*N
    dom.matrix(joint_matrix(obj,p))
    focus={};low=None
    for r in range(M):
        a=joint_row(obj,p,r)
        fixed=saved['slopes'][r] if use_saved else None
        val,j=dom.test(a,'joint',r,fixed)
        if str(r) in saved['focus']:focus[str(r)]=[val,j]
        k=[val,r,j];low=min(low or k,k)
    if use_saved:
        assert low==saved['least_excess'] and focus==saved['focus'],(low,saved['least_excess'])
    failures={}
    if negative:
        for label,change in [('inflated_margin',{'margin':10**7}),('distorted_scale',{'z':p['z']*25})]:
            bad=joint_row(obj,{**p,**change},626)
            status,val,j=dom.test(bad,'negative',626,saved['slopes'][626],False)
            assert status==0 and val<=0
            failures[label]=[val,j]
        wrong=[2**78,-2**78]
        status,val,j=dom.test(joint_row(obj,p,626),'negative',626,wrong,False)
        assert status==0 and val<=0
        failures['corrupt_slope']=[val,j]
    return dict(margin_e9=p['margin'],least_excess_e27=low,focus=focus,negative_tests=failures)
def run(tag,ref=False,pure=False):
    assert tag in TAGS
    t0=time.monotonic();d=read(cert(tag));summary_check(tag,d)
    fn=B/'.work'/'fresh'/(tag+'.json')
    fresh=read(fn);assert fresh['summary']['receipt']==sha(cert(tag))
    q=read(B/'.work'/'reference'/(tag+'.json')) if ref else fresh
    diff=compare_fresh(fresh,q) if ref else None
    assert len(q['w'])==len(d['windows']) and len(q['theta'])==M
    stem=('recorded-' if ref else 'fresh-')+tag
    store=B/'arithmetic'/'results'
    proofpath=store/(stem+'.json.gz')
    proof=json.loads(gzip.decompress(proofpath.read_bytes())) if pure else None
    print('start',stem,'python' if pure else 'native',flush=True)
    x=Domain(d,q,proof,pure)
    windows=x.disks(d)
    print('disks',stem,len(windows),len(x.store),round(time.monotonic()-t0,2),flush=True)
    x.matrix(signs(q))
    rest=[]
    oldcounts={v['word']:v['affine'] for v in d['tree']}
    assert oldcounts[d['joint']['word']]==M
    for w,v in sorted(d['others'].items()):
        a=companion(x,v,w)
        rest.append(a)
        if ref:assert a['affine']==oldcounts[w],(w,a,oldcounts[w])
    print('companions',stem,len(rest),sum(a['affine'] for a in rest),round(time.monotonic()-t0,2),flush=True)
    main=check_joint(x,d['joint'],d['inequalities'],ref,not pure and ref)
    frozen=None
    if tag=='177':
        f=read(SOURCE/'joint'/'comparison'/'frozen177.json')
        assert f['joint']['source']==d['joint']['source']
        frozen=check_joint(x,f['joint'],f['checks'],ref,False)
    assert sum(x.count.values())==len(x.store)
    assert x.count['joint']==M*(1+int(frozen is not None))
    assert x.count['beta']==x.count['gamma']==40*len(windows) and x.count['strip']==2*len(windows)
    if pure:
        assert x.store==proof
        print('pure-integer full sweep',stem,len(x.store)*N,round(time.monotonic()-t0,2),flush=True)
        return
    store.mkdir(exist_ok=True)
    proofpath.write_bytes(gzip.compress(json.dumps(x.store,separators=(',',':')).encode(),compresslevel=5,mtime=0))
    out=dict(tag=tag,mode='reference checked' if ref else 'independent',source=sha(SRC),certificate=sha(cert(tag)),
        prefix_count=len(d['tree']),covered=d['words'],box=d['box'],generated=sha(fn),
        enclosures=fresh['summary'],rounding_crosscheck=diff,disk_slacks=windows,
        motion=[z['motion'] for z in fresh['w']],direct=sum(a['direct'] for a in rest),
        comparisons={k:n*N for k,n in x.count.items()},slopes_sha=sha(proofpath),
        minima=x.mins,limits=x.maxima,companions=rest,joint=main,frozen=frozen)
    if ref:out['reference_columns']=sha(B/'.work'/'reference'/(tag+'.json'))
    path=store/(stem+'.json');write(path,out)
    print('PASS',stem,'prefixes',len(rest)+1,'joint',main['margin_e9'],'least',main['least_excess_e27'],
           'planes',len(x.store),'seconds',round(time.monotonic()-t0,2),sha(path),flush=True)
if __name__=='__main__':
    tags=[k for k in sys.argv[1:] if not k.startswith('--')] or TAGS
    for tag in tags:run(tag,'--reference' in sys.argv,'--pure' in sys.argv)
