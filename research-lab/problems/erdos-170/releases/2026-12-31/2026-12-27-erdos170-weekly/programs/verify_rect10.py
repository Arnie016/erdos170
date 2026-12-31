"""Standalone exact check that rectangle 10 of Castro Puertas v2 closes at R = 6091/2500 with the two published
moments. Uses the authors' integer modules (control/rules/balls/dual, R line from HEX_R) via int_slack.setup:
  1. every window's root(): caps beta/gamma/strip checked by box.disk/box.pos (exact), Rouche etc.;
  2. every leaf of the published prefix tree passes branch() at a positive integer margin, with the published
     separator except the all-ones leaf, which uses the re-optimised separator saved in leaf10-...json;
  3. the leaves are prefix-free and cover every sign word that begins with 1 (Kraft sum = 1/2);
  4. negative controls: each corruption must be rejected.
Run with HEX_R=6091/2500. Exit code 0 only if 1-4 all hold."""
import sys,os,json,copy
from fractions import Fraction
assert os.environ.get('HEX_R')=='6091/2500'
sys.path.insert(0,'/home/claude/w23/programs')
import int_slack as I
import rules as m
RI=10; ALL='1'*27
d=json.load(open(sys.argv[1]))          # recert-10-6091_2500.json: caps, rhos (integers)
lf=json.load(open(sys.argv[2]))         # re-optimised all-ones leaf
assert lf['word']==ALL
row=I.load(RI); box,roots,theta,k,tree,params=I.setup(row,caps=d['caps'],rhos=d['rhos'])
bad=[j for j,r in enumerate(roots) if r[0]=='FAIL']
print('windows',len(roots),'root failures',bad); assert not bad
leaves=dict(tree); leaves[ALL]=lf['leaf']
def passes(w,leaf,mu0):
    try: m.branch(w,[leaf[0],leaf[1],leaf[2],mu0],roots,theta,box,k); return True
    except ArithmeticError: return False
ok=True; worst=None
for w in sorted(leaves,key=lambda s:(len(s),s)):
    s=I.slack(w,leaves[w],roots,theta,box,k)
    p=bool(s) and passes(w,leaves[w],s)
    print('  leaf %-28s slack(1e-9) %s %s'%(w,s,'PASS' if p else 'FAIL')); ok&=p
    if p: worst=s if worst is None else min(worst,s)
W=list(leaves)
prefix_free=all(not (a!=b and b.startswith(a)) for a in W for b in W)
kraft=sum(Fraction(1,2**len(w)) for w in W); starts1=all(w[0]=='1' for w in W)
print('leaves',len(W),'prefix-free',prefix_free,'all start with 1',starts1,'Kraft sum',kraft)
ok&= prefix_free and starts1 and kraft==Fraction(1,2)
print('ALL LEAVES PASS' if ok else 'FAILED', 'min slack (1e-9):',worst)
# negative controls
rej=0; tot=0
def ctl(name,cond):
    global rej,tot; tot+=1; rej+=cond; print('  control %-46s %s'%(name,'REJECTED' if cond else 'ACCEPTED (bad)'))
s_all=I.slack(ALL,lf['leaf'],roots,theta,box,k)
ctl('all-ones leaf at 4x its slack',not passes(ALL,lf['leaf'],4*s_all))
L=copy.deepcopy(lf['leaf']); L[0][0]=[-L[0][0][0],-L[0][0][1]]; ctl('all-ones leaf, first coefficient negated',not passes(ALL,L,1))
L=copy.deepcopy(lf['leaf']); L[0]=[[0,0] for _ in L[0]]; ctl('all-ones leaf, all coefficients zeroed',not passes(ALL,L,1))
ctl('published (stored) all-ones separator',not passes(ALL,tree[ALL],1))
W2=[w for w in W if w!=ALL]; ctl('tree with all-ones leaf removed (Kraft)',sum(Fraction(1,2**len(w)) for w in W2)!=Fraction(1,2))
print('controls rejected %d/%d'%(rej,tot)); ok&= rej==tot
sys.exit(0 if ok else 1)
