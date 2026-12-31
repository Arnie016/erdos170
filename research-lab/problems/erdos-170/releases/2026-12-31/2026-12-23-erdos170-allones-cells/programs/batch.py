"""Run every outstanding cell; split a failing cell on E h137 over its certified range until each piece passes,
is proved empty, or is narrower than MINW. Finished pieces are kept in cells/, so a restart resumes.
usage: python3 -B batch.py [workers] [reverse]"""
import json,os,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; CELLS=ROOT/'cells'; LOGS=ROOT/'logs'
COVER=ROOT.parent/'2026-12-23-erdos170-exact-cover/tailored.json'
MINW=2_500_000; GOOD=('PASS','EMPTY_EXACT'); LIMIT=1500
def tag(i,j,h): return '%d-%d'%(i,j)+('' if not h else '-h137-%d-%d'%h)
def load(i,j,h):
    p=CELLS/('cell-%s.json'%tag(i,j,h))
    if p.exists():
        try: return json.loads(p.read_text())
        except ValueError: return None
def children(i,j,h,rng):
    lo,hi=h or rng[i,j]; mid=(lo+hi)//2
    return [(i,j,(lo,mid)),(i,j,(mid,hi))] if hi-lo>=2*MINW else []
def main():
    n=int(sys.argv[1]) if len(sys.argv)>1 else 4
    cov=json.load(open(COVER)); rng={(c['i'],c['j']):(c['range137']['lo'],c['range137']['hi']) for c in cov['cells'] if c['m']<=0}
    queue=[(i,j,None) for i,j in rng if (i,j)!=(4,4)]
    if 'reverse' in sys.argv: queue.reverse()
    run={}; t0=time.time(); failed=[]
    def settle(task,rec):
        if rec and rec['status'] in GOOD: return
        kids=children(*task,rng)
        if kids: queue.extend(kids)
        else: failed.append(tag(*task))
    while queue or run:
        while queue and len(run)<n:
            task=queue.pop(0); rec=load(*task)
            if rec: settle(task,rec); continue
            a=[sys.executable,'-B',str(HERE/'allones_cell.py'),str(task[0]),str(task[1])]+(['--h137',str(task[2][0]),str(task[2][1])] if task[2] else [])
            f=open(LOGS/('cell-%s.log'%tag(*task)),'w'); run[task]=(subprocess.Popen(a,stdout=f,stderr=subprocess.STDOUT),time.time())
        time.sleep(1)
        for task,(p,s) in list(run.items()):
            if p.poll() is None and time.time()-s>LIMIT: p.kill(); p.wait()
            if p.poll() is None: continue
            del run[task]; rec=load(*task); settle(task,rec)
            print('%6.0fs %-34s %s slack %s | queued %d running %d'%(time.time()-t0,tag(*task),rec['status'] if rec else 'CRASH_OR_TIMEOUT',(rec or {}).get('certified_slack'),len(queue),len(run)),flush=True)
    print('FINISHED %.0fs; pieces at minimum width without a certificate: %s'%(time.time()-t0,failed),flush=True)
if __name__=='__main__': main()
