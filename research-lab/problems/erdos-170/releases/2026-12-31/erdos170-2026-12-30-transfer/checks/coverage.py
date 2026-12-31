"""Atlas coverage by slicing, clipping and a binary trie. Input equality is exact."""
from pathlib import Path
import sys,csv,json
from fractions import Fraction as F
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from envelope import cuts,raw,I
assert __debug__
U=10**9
def unique(pairs):
    assert len(dict(pairs))==len(pairs)
    return dict(pairs)
def read(name):return json.loads((I/name).read_text(),object_pairs_hook=unique)
rows=read('data.json')
table=list(csv.DictReader((I/'rectangles.csv').read_text().splitlines()))
assert len(rows)==len(table)==182
B=[(p[1][0],p[1][1],p[2][0],p[2][1]) for p in rows]
def trie(words,n):
    words=list(words)
    assert len(set(words))==len(words)>0
    assert all(w[0]=='1' and len(w)<=n and set(w)<={'1','0'} for w in words)
    def rec(ws):
        if '' in ws:
            assert ws==['']
            return 'tip'
        x=[v[1:] for v in ws if v[0]=='0'];y=[v[1:] for v in ws if v[0]=='1']
        assert x and y
        return '(join '+rec(x)+' '+rec(y)+')'
    t=rec([w[1:] for w in words])
    assert sum(2**(n-len(w)) for w in words)==2**(n-1)
    return t
def grid(ids,X,Y,P,Q,boxes):
    assert X<P and Y<Q
    if len(ids)==1:
        i=ids[0]
        assert boxes[i]==(X,Y,P,Q)
        return '(leaf %d %d %d %d %d)'%(i,X+2000000,Y+2000000,P+2000000,Q+2000000)
    for k in [0,1]:
        for z in sorted({boxes[i][k+2] for i in ids},key=lambda a:abs(2*a-(X+P if k==0 else Y+Q))):
            a=[i for i in ids if boxes[i][k+2]<=z]
            b=[i for i in ids if boxes[i][k]>=z]
            if a and b and len(a)+len(b)==len(ids):
                if k==0:
                    l=grid(a,X,Y,z,Q,boxes);r=grid(b,z,Y,P,Q,boxes)
                else:
                    l=grid(a,X,Y,P,z,boxes);r=grid(b,X,z,P,Q,boxes)
                return '('+('ver' if k==0 else 'hor')+' '+str(z+2000000)+' '+l+' '+r+')'
    raise AssertionError('missing partition')
def clip(v,a,b,c):
    if not v:return []
    out=[]
    x,y=v[-1];e=c-a*x-b*y
    for t,u in v:
        f=c-a*t-b*u
        if (e<0)!=(f<0):
            out.append((x+(t-x)*e/(e-f),y+(u-y)*e/(e-f)))
        if f>=0:out.append((t,u))
        x,y,e=t,u,f
    return list(dict.fromkeys(out))
def ceil(t):return -((-t)//1)
def bound(i):
    l,b,r,t=map(F,B[i])
    v=[(l,b),(r,b),(r,t),(l,t)]
    for a,b,c in [(F(1),F(0),1),(-F(1),F(0),0),(F(0),F(1),1),(F(0),-F(1),0)]+[q[:3] for q in cuts]:
        v=clip(v,a,b,F(c*U))
    if not v:return None
    xs,ys=zip(*v)
    return [min(xs)//1,min(ys)//1,ceil(max(xs)),ceil(max(ys))]
def tree(boxes):return grid(list(range(len(boxes))),-2000000,-2000000,1002000000,1002000000,boxes)
def validate():
    assert len(raw['map']['rectangles'])==182
    partition=tree(B)
    ablated=[];changed=[];leaves=0;words=0
    for i,(row,q,b,u) in enumerate(zip(rows,table,B,raw['map']['rectangles'],strict=True)):
        assert i==int(q['id'])==u['id']
        assert tuple(F(q[s])*U for s in ['x0','y0','x1','y1'])==b
        assert row[0]==243625000
        v=bound(i)
        assert v==u['box']==(json.loads(q['box']) if q['box'] else None),(i,v,u['box'],q['box'])
        if not v:
            assert q['category']=='cut';ablated.append(i)
        elif v!=[max(b[0],0),max(b[1],0),min(U,b[2]),min(U,b[3])]:changed.append(i)
        n=len(row[3]);leaves+=len(row[5]);words+=1<<(n-1)
        trie(row[5],n)
    cats=Counter(r['category'] for r in table)
    assert cats=={'window':128,'leaf':32,'pass':15,'cut':6,'prior':1}
    print('padded boxes',len(B),'empty',ablated,'nontrivial clipping',changed)
    print('inherited labels',dict(cats))
    print('public prefixes',leaves,'first-sign-fixed words',words)
    codes=trie(rows[71][-1],27)
    for tag in ['partial','restricted']:
        p=read(tag+'71.json')
        ws=list(p['others'])+[p['joint']['word']]
        assert sorted(ws)==sorted(rows[71][5])==sorted(w['word'] for w in p['tree'])
        assert trie(ws,27)==codes and p['words']==1<<26
        print('private',tag,len(ws),p['words'])
    zz=list(B);zz[71]=(zz[71][0]+1,)+zz[71][1:]
    for case in [lambda:tree(zz),lambda:trie(ws[:-1],27),lambda:trie(ws+['1'],27),lambda:trie(ws+ws[-1:],27)]:
        try:case()
        except AssertionError:continue
        raise AssertionError('accepted a corrupted cover')
    print('rejected one-unit gap, missing word, overlapping ancestor, duplicate')
    return partition,codes
if __name__=='__main__':
    partition,codes=validate()
    source=(I.parent/'lean/Cover.lean').read_text()
    assert source.count('def atlas : Tree := '+partition+'\n')==1
    assert source.count('def signs71 : Code := '+codes+'\n')==1
    print('PASS source literals for 182 regions and case 71 signs; no branch positivity inferred')
