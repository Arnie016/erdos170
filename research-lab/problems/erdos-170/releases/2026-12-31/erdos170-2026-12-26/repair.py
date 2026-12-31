"""Try a new separator on the failed leaves of an already scored rectangle.
Save integer rows for replay. Reuse only the exactly same verified window rows."""
from survey import *
import cert as ct
def windows(d):
    wins=[]
    for v in d['wins']:
        if v['status']!='pass':break
        p=v['p']
        w=dict(w=complex(*p[:2])/S,b=complex(*p[2:4])/S,**dict(zip(('a','g','p0','rho','r'),[z/S for z in p[4:]])))
        w.update(lp.window_full(w,R))
        wins.append(w)
    return wins
def compileleaf(sol,Y):
    def pair(z):return [round(float(z.real)*S),round(float(z.imag)*S)]
    cs=[pair(z) for z in list(sol['c'])+[sol['C']]]
    adjust=[]
    for (kind,l),arr in sol['u'].items():
        assert kind in ('slack','m')
        co=[pair(z) for z in arr]
        while co and co[-1]==[0,0]:co.pop()
        if co:adjust.append([0 if kind=='slack' else l,co])
    return [cs,round(Y*S),adjust,1]
def exactroots(d):
    i=d['rect'];box=dual.Box(common[1],d['lo'],d['hi'])
    assert d['target']==RAT and d['input']==SHA and (d['lo'],d['hi'],d['k'])==(rows[i][1],rows[i][2],rows[i][4])
    m.check_slope(box,d['k'])
    return box,[m.root(z['p'],common[0],box) if z['status']=='pass' else None for z in d['wins']]
def trial(i,spec,case='fixed',only_all=False,first=121,rounds=4):
    srcfile=HOME/case/f'{i:03}.json'; d=json.loads(srcfile.read_text())
    _,lo,hi,params,k,tree=rows[i]
    wins=windows(d)
    print('rect',i,'windows',len(wins),'of',len(params),'features',spec,flush=True)
    t=lp.grid(450); orc=lp.Oracle(t,np.array(lo)/S,np.array(hi)/S,R)
    sols={}
    box=roots=None
    for word in sorted(d['leaves'],key=lambda w:('0' in w,len(w))):
        if d['leaves'][word]['status']!='rejected' or (only_all and '0' in word):continue
        Y=tree[word][1]/S
        feats=[] if spec=='none' else [('slack',0)]+[('m',l) for l in (6,14) if l<=len(word)]
        s=ct.Sep(orc,t,R,wins[:len(word)],word,k,feats,Y,np.linspace(0,1,first))
        print('word',word,'Y',Y,flush=True)
        best,sol=ct.solve_refined(s,np.linspace(0,1,1201),rounds=rounds,verbose=True)
        rec=dict(status='no_candidate',pool=None)
        if sol is not None: rec['pool']=float(sol['pool_margin'])
        if sol is not None and rec['pool']>0:
            if box is None: box,roots=exactroots(d)
            leaf=compileleaf(sol,Y)
            rec['status']='exact_reject'
            for p in [max(1,int(0.5*rec['pool']*S)),1]:
                leaf[-1]=p
                try:
                    n=m.branch(word,leaf,roots,common[2],box,k)
                    rec.update(leaf=leaf,status='pass',affine=n)
                    break
                except ArithmeticError as e:rec['last_reject']=str(e)
        print(time.strftime('%T'),word,rec['status'],rec['pool'],flush=True)
        sols[word]=rec
        put(HOME/'repairs'/f'{case}-{i:03}-{spec}.json',dict(rect=i,part=case,source=hashlib.sha256(srcfile.read_bytes()).hexdigest(),target=RAT,features=spec,leaves=sols))
    return sols
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('ids',nargs='+',type=int);ap.add_argument('--features',default='none',choices=['none','paper'])
    ap.add_argument('--only-all',action='store_true'); ap.add_argument('--case',default='fixed')
    args=ap.parse_args()
    for i in args.ids:trial(i,args.features,args.case,args.only_all)
