"""Optional third check against the archived C++ dot product, compiled anew.
Use independent rows and verify every recorded minimum in its original order.
Also check every strict LP row from the new margin transcript.
"""
import subprocess, platform, sys, tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from margins import *
if not __debug__: raise RuntimeError("assertions required")
SRC_CPP=SOURCE/'joint'/'literal.cpp'
PIN='6e05c8c2d7c511d426d5f39957937192de2992c4cd1f2ab1d5092ddb18347946'
RESULTS=B/'arithmetic'/'results'
class Literal(Domain):
    def matrix(self,cols):
        super().matrix(cols)
        self.columns=cols+self.h
        self.width=len(self.columns)
        self.table=vec(s for row in zip(*self.columns,strict=True) for s in row)
        self.maxima_per_column=[max(map(abs,c)) for c in self.columns]
    def test(self,a,kind,mark,fixed=None,record=True):
        val,col=super().test(a,kind,mark,fixed,record)
        x,y,_,_=self.store[-1]
        b=a.copy()
        b[0]+=x*self.limits[2 if x<0 else 0]+y*self.limits[3 if y<0 else 1]
        b.extend([-x,-y])
        edge=sum(abs(p)*q for p,q in zip(b,self.maxima_per_column,strict=True))
        assert edge<1<<124 and max(map(abs,b))<1<<127
        self.maxima['max_folded']=max(edge,self.maxima['max_folded'])
        weights=ct.create_string_buffer(b''.join(map(pack,b)))
        out=ct.create_string_buffer(16)
        ix=literal(N,self.width,self.table.buffer_info()[0],weights,out)
        assert (ix,unpack(out.raw,0))==(col,val),(kind,mark)
        return val,col
def route(tag):
    d=read(cert(tag));summary_check(tag,d)
    obj=read(B/'.work'/'reference'/(tag+'.json'))
    f=RESULTS/('recorded-'+tag+'.json.gz')
    transcript=json.loads(gzip.decompress(f.read_bytes()))
    dom=Literal(d,obj,transcript)
    dom.disks(d)
    dom.matrix(signs(obj))
    for w,v in sorted(d['others'].items()):companion(dom,v,w)
    subjects=[(tag,d['joint'],d['inequalities'])]
    if tag=='177':
        f=read(SOURCE/'joint'/'comparison'/'frozen177.json')
        subjects.append(('frozen177',f['joint'],f['checks']))
    for _,p,check in subjects:check_joint(dom,p,check,True)
    assert dom.store==transcript
    print('PASS original literal',tag,len(dom.store),'rows',N*len(dom.store),
          'entries, folded bound',dom.maxima['max_folded'],'bits',dom.maxima['max_folded'].bit_length(),flush=True)
    for name,p,_ in subjects:
        g=RESULTS/('margin-'+name+'.json')
        cert_lp=read(g)
        exact=Fraction(*cert_lp['minimum'])*S**3
        assert exact>p['margin']*S*S
        slopes=json.loads(gzip.decompress(g.with_suffix('.gz').read_bytes()))
        assert len(slopes)==M
        dom=Literal(d,obj,[s for s in slopes if s is not None])
        dom.hmax=[max(map(abs,c)) for c in dom.h];dom.matrix(joint_matrix(obj,p))
        seen=set()
        for i,s in enumerate(slopes):
            row=joint_row(obj,{**p,'margin':0},i)
            if s is None:
                val,pt=primal_dual(dom,vector(dom,row),cert_lp['supports'][str(i)])
                assert val==exact and pt==cert_lp['equalities'][str(i)]
                seen.add(str(i))
            else:
                row[0]-=exact.numerator//exact.denominator
                assert s==dom.proof[len(dom.store)]
                dom.test(row,'margin',i)
        assert seen==set(cert_lp['equalities']) and str(cert_lp['mark']) in seen
        assert dom.store==dom.proof and len(dom.store)==cert_lp['strict_integer_rows']
        print('PASS minimum transcript',name,len(slopes),'rows incl',len(seen),'exact equality, folded bits',
              dom.maxima['max_folded'].bit_length(),flush=True)
if __name__=='__main__':
    assert sha(SRC_CPP)==PIN
    with tempfile.TemporaryDirectory() as t:
        target=Path(t)/'replay.so'
        flags=['-std=c++17','-O3','-fPIC','-fsanitize=signed-integer-overflow','-fsanitize-trap=signed-integer-overflow',
               '-dynamiclib' if platform.system()=='Darwin' else '-shared']
        print('literal.cpp',PIN,flags,flush=True)
        subprocess.run(['clang++',*flags,str(SRC_CPP),'-o',str(target)],check=True)
        literal=ct.CDLL(str(target)).literal
        literal.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*3
        literal.restype=ct.c_int
        for tag in TAGS:route(tag)
