"""Summarise the stage-A1 map: for each rectangle tested at R=6091/2500 with published two-moment
coefficients (recert.py, infl 1.02), list windows, Lemma-3 root failures, leaves, passing leaves and the
failing leaves' depth profile. Reads the recert-*.log files given on the command line and data.json."""
import sys,re,json
sys.path.insert(0,'/home/claude/w23/programs')
import lawlp as LP
rows=LP.load('/home/claude/src/hexagon/v2src/anc/data.json')
out=[]
for f in sys.argv[1:]:
    t=open(f).read()
    m=re.search(r'rect (\d+) windows (\d+), failing windows \(integer root check\): (.*)',t)
    s=re.search(r"SUMMARY rect (\d+) leaves (\d+) pass (\d+) fail (\[.*?\])",t)
    if not (m and s): continue
    ri=int(m.group(1)); nw=int(m.group(2)); fw=[int(x) for x in re.findall(r'\((\d+),',m.group(3))]
    fails=eval(s.group(4))
    slk=dict((w,(None if v=='None' else int(v))) for w,v in re.findall(r'leaf (\S+)\s+n=\s*\d+ stored mu0=\s*\d+\s+integer slack at new R: (\S+)',t))
    passing=[v for v in slk.values() if v]
    r=rows[ri]
    out.append(dict(rect=ri,lo=[float(x) for x in r['lo']],hi=[float(x) for x in r['hi']],windows=nw,root_fail_windows=fw,
        leaves=int(s.group(2)),pass_=int(s.group(3)),fail=fails,allones_fails=any(set(w)=={'1'} for w in fails),
        shallowest_fail_depth=min((len(w) for w in fails),default=None),min_pass_slack_e9=min(passing) if passing else None))
out.sort(key=lambda d:d['rect'])
print('%5s %-26s %3s %-10s %6s %5s %8s %s'%('rect','lo (two moments)','win','rootfail','leaves','pass','shallow','fails'))
for d in out:
    print('%5d %-26s %3d %-10s %6d %5d %8s %d%s'%(d['rect'],'(%.5f, %.5f)'%tuple(d['lo']),d['windows'],d['root_fail_windows'],d['leaves'],d['pass_'],
          '%d/%d'%(d['shallowest_fail_depth'],d['windows']) if d['fail'] else '-',len(d['fail']),' (all-ones)' if d['allones_fails'] else ''))
n=len(out); closed=[d['rect'] for d in out if not d['fail']]
print('TESTED %d rectangles; close with published coefficients: %d %s; all-ones leaf fails in %d'%(n,len(closed),closed,sum(d['allones_fails'] for d in out)))
json.dump(out,open(sys.argv[0].replace('programs/map_summary.py','map-A1-sample.json'),'w'),indent=1)
