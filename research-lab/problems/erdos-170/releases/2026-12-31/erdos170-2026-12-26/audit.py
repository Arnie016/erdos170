"""Check the exported map, tables, integer replay receipts and scope accounting.
The receipt check is separate from the full arithmetic replay in README.md."""
import csv,hashlib,json,re
from collections import Counter
from pathlib import Path
if not __debug__:raise RuntimeError("assertions disabled")
HOME=Path(__file__).resolve().parent
s=json.loads((HOME/'map/survey.json').read_text())
html=(HOME/'map/index.html').read_text()
assert json.loads(html.split('const data=',1)[1].split(';\nconst rows=',1)[0])==s
summary=s['summary']; rows=s['rows']
assert summary==json.loads((HOME/'logs/summary.json').read_text())
assert summary['count']==Counter(r['category'] for r in rows)
assert len(rows)==182 and [r['id'] for r in rows]==list(range(182))
with (HOME/'map/rectangles.csv').open() as f:
    for row,r in zip(csv.DictReader(f),rows,strict=True):
        assert int(row['id'])==r['id'] and row['category']==r['category'] and json.loads(row['open_words'])==r['open_words']
        assert r['passed']+r['blocked']+r['rejected']==r['leaf_count']
        assert r['bad_windows']==list(range(r['windows_ok'],r['window_count']))
        assert bool(r['open_words'])==(r['category'] in ['leaf','window'])
        if r['open_words']:assert '1'*r['window_count'] in r['open_words']
        if r['category']=='pass':assert r['replayed']
direct=json.loads((HOME/'direct-checked.json').read_text())
assert sorted({i for cut in direct['results'] for i in cut['excluded']})==[r['id'] for r in rows if r['category']=='cut']
assert [r['id'] for r in rows if r['category']=='prior']==[53]
assert 'STRUCTURE PASS 53' in (HOME/'logs/prior.log').read_text()
assert summary['nearest']==summary['one_all_ones']
assert summary['replays']==[r['id'] for r in rows if r['category']=='pass']
receipts=sorted((HOME/'replays').glob('*.json'))+sorted((HOME/'replays-clipped').glob('*.json'))
assert sorted(int(f.stem) for f in receipts)==summary['replays']
counts=Counter()
for f in receipts:
    obj=json.loads(f.read_text());i=obj['rect'];n=obj['window_count']
    assert len(obj['checked'])==rows[i]['leaf_count']
    start=1<<(n-1)
    for w in obj['checked']:
        size=1<<(n-len(w['word']))
        assert start==int(w['word'],2)*size and w['margin']>0
        start+=size;counts[w['mode']]+=1
        if w['mode']=='rank':
            name='literal'+(str(i) if i else '')+'.log'
            log=(HOME/'logs'/name).read_text().splitlines()[-1]
            assert log.startswith(f'LITERAL PASS {i} 6166440 positive entries') and int(log.split()[-1])==w['margin']
    assert start==1<<n and rows[i]['words']==obj['coverage']==start//2
print('PASS. HTML, JSON and CSV match for all 182 rectangles.')
print('Disjoint results',summary['count'])
print('New integer tree replays',len(receipts),'prefixes',sum(counts.values()),'methods',dict(counts))
print('Words summed within their respective rectangles',sum(r.get('words',0) for r in rows))
print('Grouped controls checked individually',counts['rank']*6166440)
print('Closest remaining rectangles',summary['nearest'])
