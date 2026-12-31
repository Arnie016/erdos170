#!/bin/bash
# Only the one command passed here belongs to this run. Stop and reap it on pressure.
set -eu
cd "$(dirname "$0")/.."
exec python3 -IBS - "$@" <<'PY'
import sys,subprocess as sp,time,os,signal,shutil,re
def safe():
    disk=shutil.disk_usage('.').free
    try:
        level=int(sp.check_output(['sysctl','-n','kern.memorystatus_vm_pressure_level'],text=True,timeout=3))
        pct=int(re.search(r'(\d+)%',sp.check_output(['memory_pressure','-Q'],text=True,timeout=6)).group(1))
    except Exception:return False
    return disk>16500000000 and pct>30 and level==1
if not safe():raise SystemExit('Hold for memory or reserve')
proc=sp.Popen(sys.argv[1:],start_new_session=True)
def stop():
    if proc.poll() is None:
        os.killpg(proc.pid,signal.SIGTERM)
        try:proc.wait(timeout=3)
        except sp.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL);proc.wait()
def handler(*args):
    stop();raise SystemExit(125)
signal.signal(signal.SIGTERM,handler)
try:
    start=time.monotonic()
    while proc.poll() is None:
        try:proc.wait(timeout=1)
        except sp.TimeoutExpired:
            if time.monotonic()-start>180 or not safe():
                stop();raise SystemExit('Resource hold or time limit. Only the current job stopped.')
    raise SystemExit(proc.returncode)
finally:stop()
PY
