"""Table of all pieces and the coverage statement for rectangle 53. Reads cells/, trees/ and the exact cover; computes no certificate.
usage: python3 -B summary.py"""
import json,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent; cov=json.load(open(ROOT.parent/'2026-12-23-erdos170-exact-cover/tailored.json'))
rows=[];ok={}
for f in sorted((ROOT/'cells').glob('cell-*.json')):
    d=json.loads(f.read_text()); name=f.stem[5:]; t=ROOT/'trees'/('tree-%s.json'%name); t=json.loads(t.read_text()) if t.exists() else None
    h=d['slabs'][2][1:] if len(d['slabs'])>2 else None
    rows.append(dict(piece=name,h42_lo=d['slabs'][0][1],h42_hi=d['slabs'][0][2],h65_lo=d['slabs'][1][1],h65_hi=d['slabs'][1][2],h137_lo=h[0] if h else '',h137_hi=h[1] if h else '',status=d['status'],windows=d.get('windows',''),window_retries=d.get('window_retries',''),float_margin=d.get('float_margin',''),allones_slack_e9=d.get('certified_slack',''),other_leaves=t['words'] if t else '',other_leaves_status=t['status'] if t else '',smallest_other_slack_e9=min(v[1] for v in t['how'].values()) if t else '',own_lp_leaves=sum(v[0]=='own LP' for v in t['how'].values()) if t else ''))
    if t and t['status']=='WHOLE_TREE' and d['status']=='PASS': ok.setdefault(tuple(d['cell']),[]).append(h)
with open(ROOT/'cells-table.csv','w',newline='') as g: w=csv.DictWriter(g,rows[0].keys()); w.writeheader(); w.writerows(rows)
whole=[];miss=[];empty=0
for c in cov['cells']:
    ij=(c['i'],c['j'])
    if c['m']>0: empty+=1; continue
    P=ok.get(ij,[]); end=c['range137']['lo']
    if None in P: whole.append(ij); continue
    for l,u in sorted(P):
        if l<=end: end=max(end,u)
    (whole if end>=c['range137']['hi'] else miss).append(ij)
print('cover cells %d; proved empty in the exact-cover run %d; whole tree certified %d; missing %d %s'%(len(cov['cells']),empty,len(whole),len(miss),miss))
