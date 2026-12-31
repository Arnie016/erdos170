"""Start the actual polling watcher on isolated copies and change one margin."""
import json,sys,os,subprocess,tempfile,shutil
from pathlib import Path
if not __debug__:raise RuntimeError("Remove -O")
sys.path.insert(0,str(Path(__file__).resolve().parent))
for k in ('ERDOS_RUNS','E170_BASE'):os.environ.pop(k,None)
import guard
def main():
    key='project/joint/certificates/177.json'
    with tempfile.TemporaryDirectory(prefix='e170-watch-test-') as tmp:
        root=Path(tmp).resolve()
        inputs=guard.source()
        assert len(inputs)==522 and not guard.scan(inputs,guard.ROOTS)
        for k in inputs:
            group,name=k.split('/',1)
            dest=root/k
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(guard.ROOTS[group]/name,dest)
        env=dict(os.environ,E170_BASE=str(root/'project'),ERDOS_RUNS=str(root/'runs'))
        child=subprocess.Popen([sys.executable,'-B','-I','-S',guard.HERE/'guard.py','--watch','1','--for-seconds','12'],
                        env=env,stdout=subprocess.PIPE,text=True)
        try:
            first=json.loads(child.stdout.readline())
            assert first['status']=='PASS' and first['files']==523
            print('First poll on isolated copies',json.dumps(first),flush=True)
            path=root/key
            old=path.read_bytes()
            assert old.count(b'"margin":15320')>=1
            # Alter only the joint margin. The same number can occur in the tree.
            tree=json.loads(old)
            pos=old.index(b'"margin":15320',old.index(b'"joint":'))
            new=old[:pos]+old[pos:].replace(b'"margin":15320',b'"margin":15321',1)
            assert len(new)==len(old) and sum(a!=b for a,b in zip(old,new))==1
            tree['joint']['margin']+=1
            assert json.loads(new)==tree
            path.write_bytes(new)
            output,_=child.communicate(timeout=18)
            result=json.loads(output.strip().splitlines()[-1])
            assert result['status']=='FAIL' and result['problems']==[[key,'modified',guard.sha(path)]]
            assert child.returncode==1
            print('Expected rejection of one-byte change',json.dumps(result))
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=10)
    assert not guard.scan(inputs,guard.ROOTS)
    print('PASS live poll caught changed 177 margin in temporary copy, all originals still match')
if __name__=='__main__':main()
