"""Validate the survey accounting and produce the standalone case explorer and CSV."""
from replay import *
import csv,math
from collections import Counter
raw=src.decode(DATA.read_bytes())
def get(i):
    _,lo,hi,params,k,tree=raw[i]
    q=env['map']['rectangles'][i]
    base=dict(id=i,x0=lo[0]/S,x1=hi[0]/S,y0=lo[1]/S,y1=hi[1]/S,keep=q['retained'],
              window_count=len(params),leaf_count=len(tree),k=k,box=q['box'])
    file=HOME/'fixed'/f'{i:03}.json'
    if not file.exists():
        assert preview
        return dict(base,category='pending',method='pending')
    d,choices=selections(i)
    assert d['input']==SHA and d['target']==RAT and d['lo']==lo and d['hi']==hi and d['k']==k and d['center']==False
    wbad=[j for j,w in enumerate(d['wins']) if w['status']!='pass']
    assert all(a['p'][:4]==b[:4] for a,b in zip(d['wins'],params,strict=True))
    missing=[]; reject=[]; checked=[];repair=[]
    for word,item in d['leaves'].items():
        blocked=[j for j in wbad if j<len(word)]
        if blocked:
            assert item['status']=='blocked' and item['windows']==blocked
            missing.append(word)
        else:
            assert item['status'] in ['pass','rejected']
            if item['status']=='pass':checked.append(word)
            else:
                reject.append(word)
                if word in choices:repair.append(word)
    assert len(choices)==len(checked)+len(repair)
    assert len(missing)+len(reject)+len(checked)==len(tree)
    allones='1'*len(params)
    cat='window' if missing else 'leaf'
    method='base'
    if not missing and len(reject)==len(repair):cat='pass'
    pending=[w for w in reject if w not in repair]+missing
    details=dict(windows_ok=len(params)-len(wbad),bad_windows=wbad,passed=len(checked),blocked=len(missing),
                 rejected=len(reject),changed=len(repair),repaired=repair,
                 pending_rejections=[w for w in reject if w not in repair],pending_blocked=missing,
                 allones=d['leaves'][allones]['status'],allones_after=choices[allones][0] if allones in choices else 'open',
                 wall=sum(d['wall']),cpu=d['cpu'])
    if i in env['map']['empty']:
        cat='cut';method='direct'
    elif i==53:
        cat='prior';method='subdivision'
    else:
        if (HOME/'clipped'/f'{i:03}.json').exists():
            clip,chosen=selections(i,'clipped')
            assert clip['envelope']==sha(HOME/'envelope.json')
            assert clip['lo']+clip['hi']==q['box']
            details.update(clip_count=len(chosen),clip_total=len(tree),clip_failed=[w for w in tree if w not in chosen],
                           clip_grouped=any(t[0]=='rank' for t in chosen.values()))
            if len(chosen)==len(tree):cat='pass';method='clipped';d,choices=clip,chosen
            elif not clip['counts'].get('blocked') and (cat=='window' or len(details['clip_failed'])<len(pending)):
                cat='leaf';method='clip_partial'
                pending=details['clip_failed']
        if (HOME/'last'/f'{i:03}.json').exists():
            a=json.loads((HOME/'last'/f'{i:03}.json').read_text())
            b=HOME/'windows'/f'{i:03}.json'
            assert a['rect']==i and a['input']==SHA and a['target']==RAT and a['base']==sha(file) and a['proof']==sha(b)
            assert set(a['leaves'])==set(tree) and a['failed']==[w for w,x in a['leaves'].items() if x['status']!='pass']
            assert method=='base' and cat=='window' and a['failed'] and all(x['status']!='blocked' for x in a['leaves'].values())
            trials=json.loads(b.read_text())['attempts']
            assert trials[1]['parameters']
            details.update(caps=[z['caps'][0] for z in trials],plain_radius=bool(trials[0]['parameters']))
            method='strong_window';cat='leaf';pending=a['failed']
        if cat=='pass':
            if method!='clipped':
                method='rank' if any(x[0]=='rank' for x in choices.values()) else ('refit' if repair else 'base')
            log=HOME/('replays-clipped' if method=='clipped' else 'replays')/f'{i:03d}.json'
            if not log.exists():assert preview,(i,method,'needs complete replay')
            else:
                obj=json.loads(log.read_text())
                assert obj['target']==RAT and obj['input']==SHA and obj['rect']==i and obj['integer_proof_sha256']==proofhash(d,choices)
                assert {z['word'] for z in obj['checked']}==set(tree) and obj['coverage']==2**(len(params)-1)
                details.update(replayed=True,words=obj['coverage'])
    return dict(base,category=cat,method=method,open_words=pending if cat in ('leaf','window') else [],**details)
def main():
    data=[get(i) for i in range(182)]
    cnt=Counter(r['category'] for r in data)
    done=[r for r in data if r['category']!='pending']
    summary=dict(count=cnt,n=len(done),by_method=Counter(r['method'] for r in done),
        checks={k:sum(r[k] for r in done) for k in ['window_count','windows_ok','leaf_count','passed','rejected','blocked','changed']},
        baseline_allones=Counter(r['allones'] for r in done),base_windows=sum(bool(r['bad_windows']) for r in done),
        no_radius=sum(w['status']=='no_radius' for r in done for w in json.loads((HOME/'fixed'/f"{r['id']:03}.json").read_text())['wins']),
        base_complete=sum(r['passed']==r['leaf_count'] for r in done),
        area=env['map']['area'],replays=[r['id'] for r in done if r.get('replayed')],partial=env['map']['partial'],
        nearest=[r['id'] for r in data if r['category']=='leaf' and len(r['open_words'])==1],
        from_end=Counter(r['window_count']-j for r in done for j in r['bad_windows']),
        one_all_ones=[r['id'] for r in done if r['category']=='leaf' and r['open_words']==['1'*r['window_count']]],
        open_all_ones=sum('1'*r['window_count'] in r['open_words'] for r in done),
        clipped_trials=sum('clip_failed' in r for r in done),
        grouped_after_clipping=[r['id'] for r in done if r.get('clip_grouped')],
        cpu_seconds=round(sum(r['cpu'] for r in done),2))
    if not preview:
        assert len(done)==182 and summary['checks']['window_count']==3737 and summary['checks']['leaf_count']==4684
    print(json.dumps(summary,indent=2),flush=True)
    dest=HOME/('preview' if preview else 'map')
    dest.mkdir(exist_ok=True)
    obj=dict(summary=summary,hull=env['map']['hull'],rows=data)
    put(dest/'survey.json',obj)
    fields=['id','category','method','x0','x1','y0','y1','keep','window_count','windows_ok','bad_windows','leaf_count','passed','rejected','blocked','changed','allones','allones_after','clip_count','replayed','open_words','pending_rejections','pending_blocked','repaired','clip_failed','box','caps','plain_radius']
    with (dest/'rectangles.csv').open('w',newline='') as f:
        fields.append('clip_grouped')
        wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader()
        for a in data:
            wr.writerow({k:(json.dumps(a[k]) if isinstance(a.get(k),list) else a.get(k,'')) for k in fields})
    if (HOME/'template.html').exists():
        html=(HOME/'template.html').read_text().replace('DATA_OBJECT',json.dumps(obj,separators=(',',':')))
        (dest/'index.html').write_text(html)
if __name__=='__main__':
    env=json.loads((HOME/'envelope.json').read_text())
    preview='--preview' in sys.argv
    main()
