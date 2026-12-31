import sys,subprocess,os
from concurrent.futures import ThreadPoolExecutor
P,mode=sys.argv[1],sys.argv[2]
def one(n):
    a=[sys.executable,'-B',P+'/programs/tree_piece.py',P+'/cells/cell-%s.json'%n]+(['--verify',P+'/trees/tree-%s.json'%n] if mode=='verify' else [])
    f=P+'/logs/%s-%s.log'%('tree' if mode=='run' else 'treecheck',n); r=subprocess.run(a,stdout=open(f,'w'),stderr=subprocess.STDOUT).returncode
    print(n,r,open(f).read().strip().splitlines()[-1],flush=True)
with ThreadPoolExecutor(4) as ex: list(ex.map(one,sys.argv[3:]))
print('END',flush=True)
