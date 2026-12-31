import sys,time,json,numpy as np
sys.path.insert(0,'/home/claude/w23/programs')
import lawlp as LP, cert as CT
def stored_windows(r,R,n):
    wins=[]
    for wd in r['wins'][:n]:
        d=dict(wd); d.update(LP.window_full(wd,R)); wins.append(d)
    return wins
def featset(spec,n):
    if spec=='none': return []
    if spec=='paper': return [('slack',0),('m',6),('m',14)]
    if spec=='allm': return [('slack',0)]+[('m',l) for l in range(1,n+1)]
    if spec=='all': return [('slack',0)]+[('m',l) for l in range(1,n+1)]+[('im',l) for l in range(1,n+1)]
    out=[('slack',0)]
    for tok in spec.split(','):
        l=int(tok); out.append(('m',abs(l)) if l>0 else ('im',abs(l)))
    return out
if __name__=='__main__':
    R=eval(sys.argv[1]); n=int(sys.argv[2]); spec=sys.argv[3]; nx=int(sys.argv[4]) if len(sys.argv)>4 else 161
    rows=LP.load('/home/claude/src/hexagon/v2src/anc/data.json'); r=rows[53]
    t=LP.grid(400); orc=LP.Oracle(t,r['lo'],r['hi'],R)
    wins=stored_windows(r,R,n)
    word='1'*n; Y=r['tree'].get(word,[None,620000000])[1]/1e9
    S=CT.Sep(orc,t,R,wins,word,r['k'],featset(spec,n),Y,np.linspace(0,1,nx))
    print('R=%.6f stored windows n=%d feats=%s (%d) vars=%d Y=%.3f'%(R,n,spec,len(S.feats),S.nv,Y),flush=True)
    t0=time.time(); best,fin=CT.solve_refined(S,np.linspace(0,1,1201))
    if fin is None: print('RESULT no separator (margin %s) (%.0fs)'%(None if best is None else '%.3e'%best['worst'],time.time()-t0)); sys.exit()
    C,c,u=fin['C'],fin['c'],fin['u']
    print('RESULT coarse %.4e ; pool(1201 marks, exact norms) %.4e ; |C|=%.4f sum|c|=%.3f sum|u|=%.3f ; marks %d (%.0fs)'%(fin['coarse'],fin['pool_margin'],abs(C),np.abs(c).sum(),sum(np.abs(a).sum() for a in u.values()),len(S.x),time.time()-t0),flush=True)
    print('  |c_j|:',' '.join('%.3f'%abs(v) for v in c))
    for (kind,l),arr in u.items():
        if np.abs(arr).sum()>1e-6: print('  feature',kind,l,'sum|u|=%.4f'%np.abs(arr).sum(),'max at window',int(np.argmax(np.abs(arr)))+1)
    np.save('/home/claude/w23/data/cert-%s-n%d-%s.npy'%(sys.argv[1].replace('/','_'),n,spec),dict(C=C,c=c,u=u,Y=Y,x=S.x),allow_pickle=True)
