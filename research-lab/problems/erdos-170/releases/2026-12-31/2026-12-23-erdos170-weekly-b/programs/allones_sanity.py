import sys,time,json
sys.path.insert(0,'/home/claude/w23/programs')
import leafopt as LO, int_slack as I
R=1949/800
w='1'*21
for feats in ([0,6,14],[]):
    t0=time.time()
    out=LO.run(53,w,R,features=feats,nmark=161,nlag=400,fine=(801,900),verbose=True)
    print('RESULT R=1949/800 stored windows, all-ones n=21 feats %s: LP coarse %.3e fine %.3e (%.0fs)'%(feats,out['coarse'],out['fine'],time.time()-t0),flush=True)
