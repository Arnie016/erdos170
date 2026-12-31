#!/usr/bin/env python3
"""Independent audit of identity, sign coverage and reporting, without importing the subject.
Use python3 -I -B -S verify.py. The default output is a JSON receipt on stdout.
"""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import csv
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
from pathlib import Path, PurePosixPath
import re
import stat
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
S = 10**9
TARGET = '6091/2500'
DATA = '6b306a958003e399eb33fd11f933c1a1d476145b262b5e15ff76d4dd41f87257'
SOURCE_LIST = '46cebb15afb0480dcc98630d558e0c4d0084397e19056b47d79c6f6573e90b7b'
ANC_LIST = '6c94740478d436a4b75c99c3d2afe6d94f4f6cf889f2ae148b9078fc453efb8d'
PINS = {
    'SHA256SUMS':'ec59cd189aebd4b33e622d280b62dfd13aab6bf93cc31261b65052942db379fc',
    'joint/SHA256SUMS':'57c30e8636904905af5c2c49d7cf487b3ec36b31edd74abc828bab764b3c8795',
    'erdos170-map-and-checks.zip':'99a81088f01706d4f9d744898e529175a3962d8f58b9b8c906dbb9a09534e17a',
    'joint/erdos170-joint-checks.zip':'2c57ee9f51faa960ac957949e9b07949f9ea5c545c4fb38ba106e21872395195',
}
MODIFIED = '93ad9efbacc3943a7d048d414506816c208c6305a946964fa630e0ee34f32b6d'
ADDITION = 'de0f3865169ac94583ccc7b09484274ab5a6d0782bfa101924f64350b1d00574'
PENDING = (15,70,71,74,75)
NEW = (177,45,72)
BINS = ['.02','.04','.06','.08','.10','.12','.16','.25','.50','1.002']
NMARK, NLAG = 2520, 2447

class Invalid(ValueError):
    pass

def require(ok, message):
    if not ok:
        raise Invalid(message)

def digest(blob):
    return sha256(blob).hexdigest()

def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',',':'), allow_nan=False).encode('ascii')

def same(actual, expected, name):
    # Preserve numeric types, especially bool versus int.
    require(canonical(actual) == canonical(expected), name)

def unique(pairs):
    out = {}
    for k,v in pairs:
        require(k not in out, 'duplicate key ' + k)
        out[k] = v
    return out

def reject_constant(x):
    raise Invalid('non-finite JSON ' + x)

def decode(blob):
    return json.loads(blob, object_pairs_hook=unique, parse_constant=reject_constant)

def path_ok(name):
    p = PurePosixPath(name)
    require(name and p.parts and not p.is_absolute() and '..' not in p.parts and str(p)==name
            and '\\' not in name and '\0' not in name, 'unsafe member ' + name)

def manifest(blob, dotted=False):
    pairs = []
    for line in blob.decode('ascii').splitlines():
        found = re.fullmatch(r'([0-9a-f]{64})  (.+)',line)
        require(found, 'manifest syntax')
        h,name = found.groups()
        if dotted:
            require(name.startswith('./'), 'source manifest prefix')
            name = name[2:]
        path_ok(name)
        pairs.append((name,h))
    return unique(pairs)

def pinned(root, expected):
    output = {}
    for name,h in expected.items():
        path_ok(name)
        f = root / name
        require(not f.is_symlink() and root.resolve() in f.resolve().parents, 'local path ' + name)
        b = f.read_bytes()
        require(digest(b)==h, 'digest ' + name)
        output[name]=b
    return output

def compare_archive(actual, expected):
    require(actual.keys()==expected.keys(), 'archive member inventory')
    for name,b in actual.items():
        require(b==expected[name], 'archive bytes ' + name)

def check_zip(blob, expected):
    with ZipFile(io.BytesIO(blob)) as z:
        entries = z.infolist()
        require(len(entries)==len({e.filename.casefold() for e in entries}), 'ZIP duplicate')
        members={}
        for e in entries:
            name=e.filename
            path_ok(name)
            require(e.orig_filename==name and not e.is_dir()
                    and stat.S_IFMT(e.external_attr>>16) in (0,stat.S_IFREG), 'ZIP type '+name)
            require(name in expected and e.file_size==len(expected[name]), 'ZIP size '+name)
            members[name]=z.read(e)  # CRC checked on complete read, no extraction.
        compare_archive(members,expected)
    return len(entries)

def packages(root, receipt):
    saved = pinned(root,PINS)
    package = {}
    sizes = []
    start = b'Open erdos170/joint/map/index.html for the new result and erdos170/joint/README.md for replay instructions. The files one level above joint are the earlier snapshot.\n'
    for prefix,zname in [('', 'erdos170-map-and-checks.zip'), ('joint/', 'erdos170-joint-checks.zip')]:
        file = prefix+'SHA256SUMS'
        checks = manifest(saved[file])
        require('SHA256SUMS' not in checks, 'self-including manifest')
        part = pinned(root/prefix,checks)
        part['SHA256SUMS']=saved[file]
        require(not package.keys() & {prefix+k for k in part}, 'overlapping manifests')
        package.update({prefix+k:b for k,b in part.items()})
        expected = {'erdos170/'+k:b for k,b in package.items()}
        if prefix:
            expected['START-HERE.txt']=start
        n=check_zip(saved[prefix+zname],expected)
        sizes.append([len(checks),n])
    same(sizes, [[331,332],[151,485]], 'package counts')
    receipt['packages'] = dict(pins=PINS, base_manifest=331, joint_manifest=151,
        baseline_zip_members=332, combined_zip_members=485,
        shared_baseline_members=332, combined_only_instructions='START-HERE.txt')
    return package

def sources(runs, receipt):
    source = runs/'2026-12-23-erdos170-weekly/data/hexagon-2612.03517v2'
    mods = runs/'2026-12-23-erdos170-weekly-b/programs/hexmod'
    files = pinned(source,{'SOURCE-SHA256.txt':SOURCE_LIST,
                          'anc/manifest.json':ANC_LIST, 'anc/data.json':DATA})
    outer=manifest(files['SOURCE-SHA256.txt'],True)
    inner=decode(files['anc/manifest.json'])
    same({'anc/'+n:h for n,h in inner.items()},
         {n:h for n,h in outer.items() if n.startswith('anc/') and n!='anc/manifest.json'},
         'source manifest agreement')
    require(len(outer)==24 and len(inner)==20, 'source inventory')
    ss=pinned(source,outer)
    require(inner['data.json']==DATA==decode(ss['anc/guide.json'])['essential']['data_sha256']
            and DATA.encode() in ss['main.tex'], 'manuscript and guide')
    mh={n[8:]:h for n,h in inner.items() if n.startswith('integer/')}
    mh.update({'control.py':MODIFIED,'boxk.py':ADDITION})
    require(set(mh)=={p.name for p in mods.glob('*.py')}, 'local module inventory')
    local=pinned(mods,mh)
    edited=ss['anc/integer/control.py'].replace(b'R=rat(1949,800)',
        b"import os\n_num,_den=map(int,os.environ.get('HEX_R','1949/800').split('/'))\nR=rat(_num,_den)")
    require(local['control.py']==edited,'only target parameter changed')
    receipt['source']=dict(outer_pin=SOURCE_LIST, manifest_pin=ANC_LIST, data_pin=DATA,
        recorded_files=len(outer), ancillary_files=len(inner), hexmod=mh,
        source_identical=sorted(set(mh)-{'control.py','boxk.py'}),
        modified=['control.py'], additional=['boxk.py'], authentication='local files only')
    return decode(ss['anc/data.json'])

def vector(a,n):
    return isinstance(a,list) and len(a)==n and all(type(x) is int for x in a)

def pairs(a,n):
    return isinstance(a,list) and len(a)==n and all(vector(v,2) for v in a)

def leaf_shape(w,leaf):
    cs,t,mods,margin=leaf
    require(pairs(cs,len(w)+1) and type(t) is int and t>0 and type(margin) is int
            and margin>0 and type(mods) is list, 'leaf shape '+w)
    for j,co in mods:
        require(type(j) is int and 0<=j<=len(w) and 1<=len(co)<=len(w)
                and pairs(co,len(co)), 'leaf adjustment '+w)

def cover(words,n):
    """Sibling coalescence. No interpretation of the bits as integer intervals."""
    require(type(n) is int and 1<=n<=64,'window count')
    levels=[set() for _ in range(n+1)]
    count=0
    for w in words:
        require(type(w) is str and len(w)<=n and re.fullmatch('1[01]*',w),'prefix syntax')
        require(w not in levels[len(w)],'duplicate prefix')
        levels[len(w)].add(w)
        count += 1 << (n-len(w))
    for i in range(n,1,-1):
        parents=Counter(w[:-1] for w in levels[i])
        require(all(v==2 for v in parents.values()), 'missing sibling')
        require(not parents.keys() & levels[i-1], 'overlapping prefixes')
        levels[i-1].update(parents)
    require(levels[1]=={'1'} and count==1<<(n-1),'uncovered first-bit branch')
    return count

def tiling(boxes):
    """Two-dimensional difference table on the full Cartesian endpoint grid."""
    lo,hi=-2_000_000,1_002_000_000
    axes=[sorted({lo,hi}|{b[d] for box in boxes for b in box}) for d in range(2)]
    for a in axes:
        require(a[0]==lo and a[-1]==hi,'outside square')
    x,y=[{v:i for i,v in enumerate(a)} for a in axes]
    diff=[[0]*len(y) for _ in x]
    for (l,b),(r,t) in boxes:
        require(l<r and b<t,'degenerate rectangle')
        for u,v,sign in ((l,b,1),(r,t,1),(l,t,-1),(r,b,-1)):
            diff[x[u]][y[v]]+=sign
    for i in range(len(x)-1):
        for j in range(len(y)-1):
            diff[i][j]+=(diff[i-1][j] if i else 0)+(diff[i][j-1] if j else 0)
            if i and j:
                diff[i][j]-=diff[i-1][j-1]
            require(diff[i][j]==1, 'tile multiplicity')
    return (len(x)-1)*(len(y)-1)

def source_domain(rows,receipt):
    totals=[len(rows),0,0,0]
    for t,l,u,wins,k,tree in rows:
        require(type(t) is int and t==243625000 and vector(l,2) and vector(u,2)
            and type(k) is int and 0<=k<100 and all(vector(w,9) for w in wins), 'source shape')
        require('1'*len(wins) in tree, 'source all ones')
        for w,v in tree.items():
            leaf_shape(w,v)
        totals[1]+=len(wins)
        totals[2]+=len(tree)
        totals[3]+=cover(tree,len(wins))
    same(totals,[182,3737,4684,3285660672], 'v2 source totals')
    cells=tiling([(l,u) for _,l,u,*rest in rows])
    receipt['domain']=dict(rectangles=totals[0], windows=totals[1], prefixes=totals[2],
        reflected_words=totals[3], singly_covered_open_grid_cells=cells,
        source_mass='1949/800', trial_mass=TARGET)

def trial(obj,i):
    same([obj['rect'],obj['target'],obj['input']], [i,TARGET,DATA], 'trial identity '+str(i))

def match_box(q,box,k):
    same([q['lo'],q['hi'],q['k']], [*box,k], 'box/k identity')

def check_wins(wins,n,all_pass=True):
    require(len(wins)==n,'window count')
    for w in wins:
        if w['status']=='pass':
            require(vector(w['p'],9),'pass window shape')
        else:
            require(not all_pass and w['status']=='no_radius' and vector(w['p'],7),'failed window')

def tree_identity(records,n,chosen,joint=None):
    # Derive the complete word-to-(method, margin) table from evidence outside the tree.
    expected={w:[kind,(v['leaf'] if kind=='rank' else v)[-1]] for w,(kind,v) in chosen.items()}
    field='mode'
    if joint is not None:
        word='1'*n
        require(word not in expected and joint['word']==word,'wrong joint word')
        expected[word]=['joint',joint['margin']]
        field='kind'
    actual=unique((x['word'],[x[field],x['margin']]) for x in records)
    same(actual,expected,'tree leaf roles and margins')
    require(all(type(x['affine']) is int and 0<=x['affine']<=NMARK for x in records),'affine count')
    if joint is not None:
        require(next(x for x in records if x['kind']=='joint')['affine']==NMARK,'joint mark count')
    return cover(actual,n)

class Audit:
    def __init__(self,raw,rows):
        self.raw,self.rows=raw,rows
        self.docs={name:decode(b) for name,b in raw.items() if name.endswith('.json')}
        self.h={name:digest(b) for name,b in raw.items()}
        self.env=self.docs['envelope.json']
        self.selections={}
        self.log_index=defaultdict(list)
        for path,b in raw.items():
            if path.startswith('joint/logs/') and path.endswith('.log'):
                for h in re.findall(rb'\b[0-9a-f]{64}\b',b):
                    self.log_index[h.decode()].append(path)

    def base(self,i,part):
        name=f'{part}/{i:03}.json'
        a=self.docs[name]
        trial(a,i)
        _,lo,hi,wins,k,tree=self.rows[i]
        n=len(wins)
        check_wins(a['wins'],n,False)
        if part=='fixed':
            match_box(a,[lo,hi],k)
            same([w['p'][:4] for w in a['wins']],[w[:4] for w in wins],'fixed centers')
            require(a['center'] is False,'center flag')
        else:
            b=self.env['map']['rectangles'][i]['box']
            match_box(a,[b[:2],b[2:]],k)
            require(a['envelope']==self.h['envelope.json'] and a['center'] is True,'envelope')
            require(all(l<=x<y<=u for l,x,y,u in zip(lo,b[:2],b[2:],hi)),'clipped inclusion')
        leaves=a['leaves']
        require(leaves.keys()==tree.keys(),'source leaf identity')
        same(a['counts'],Counter(q['status'] for q in leaves.values()), 'base counts')
        bad=[j for j,v in enumerate(a['wins']) if v['status']!='pass']
        selected={}
        for w,q in leaves.items():
            blocked=[j for j in bad if j<len(w)]
            if blocked:
                same(q,dict(status='blocked', windows=blocked),'blocked dependencies')
            elif q['status']=='pass':
                require(type(q['margin']) is int and q['margin']==1,'base margin')
                selected[w]=['base',tree[w][:-1]+[1]]
            else:
                require(q['status']=='rejected','unexpected rejection status')
        for fn,d in self.docs.items():
            if not fn.startswith(f'repairs/{part}-{i:03}-'):
                continue
            require(fn==f"repairs/{part}-{i:03}-{d['features']}.json",'repair label')
            same([d['rect'],d['part'],d['target'],d['source']], [i,part,TARGET,self.h[name]],'repair source')
            for w,v in d['leaves'].items():
                require(leaves[w]['status']=='rejected' and w not in selected,'repair identity')
                if v['status']=='pass':
                    leaf_shape(w,v['leaf'])
                    selected[w]=['refit',v['leaf']]
        rank='rank-leaves' if part=='fixed' else 'rank-clipped'
        fname=f'{rank}/{i:03}.json'
        if fname in self.docs:
            r=self.docs[fname]
            trial(r,i)
            w=r['word']
            require(w=='1'*n and w not in selected and r['baseline_hash']==self.h[name]
                    and r.get('envelope')==a.get('envelope'),'rank binding')
            leaf_shape(w,r['leaf'])
            selected[w]=['rank',r]
        self.selections[name]=selected
        return selected

    def replay(self,i,part,chosen):
        folder='replays' if part=='fixed' else 'replays-clipped'
        a=self.docs[f'{part}/{i:03}.json']
        q=self.docs[f'{folder}/{i:03}.json']
        trial(q,i)
        n=len(a['wins'])
        require(q.get('method','fixed')==part and q['window_count']==n,'replay method and size')
        body=[i,a['lo'],a['hi'],a['k'],[w['p'] for w in a['wins']],chosen]
        require(q['integer_proof_sha256']==digest(canonical(body)), 'replay proof hash '+str(i))
        require(q['coverage']==tree_identity(q['checked'],n,chosen),'replay cover')
        return q['coverage']

    def old_row(self,i,cut):
        _,lo,hi,wins,k,tree=self.rows[i]
        n=len(wins)
        ones='1'*n
        row=self.env['map']['rectangles'][i]
        require(row['id']==i,'envelope id')
        fn=f'fixed/{i:03}.json'
        d=self.docs[fn]
        chosen=self.base(i,'fixed')
        leaves=d['leaves']
        missing=[w for w,v in leaves.items() if v['status']=='blocked']
        reject=[w for w,v in leaves.items() if v['status']=='rejected']
        repaired=[w for w in reject if w in chosen]
        unresolved=[w for w in reject if w not in chosen]
        bad=[j for j,v in enumerate(d['wins']) if v['status']!='pass']
        a=dict(id=i,x0=lo[0]/S,x1=hi[0]/S,y0=lo[1]/S,y1=hi[1]/S,keep=row['retained'],
            box=row['box'],window_count=n,leaf_count=len(tree),k=k,
            windows_ok=n-len(bad),bad_windows=bad,passed=len(tree)-len(reject)-len(missing),
            rejected=len(reject),blocked=len(missing),changed=len(repaired),
            repaired=repaired,pending_rejections=unresolved,pending_blocked=missing,
            allones=leaves[ones]['status'],allones_after=chosen.get(ones,['open'])[0],
            wall=sum(d['wall']),cpu=d['cpu'])
        open_words=unresolved+missing
        method='base'
        category='window' if missing else 'leaf'
        if not open_words:
            category='pass'
            method=chosen[ones][0]
            a.update(words=self.replay(i,'fixed',chosen),replayed=True)
        clip=f'clipped/{i:03}.json'
        if clip in self.docs:
            cc=self.base(i,'clipped')
            left=[w for w in tree if w not in cc]
            a.update(clip_failed=left,clip_count=len(cc),clip_total=len(tree),
                clip_grouped=any(q[0]=='rank' for q in cc.values()))
            if not left:
                method,category='clipped','pass'
                a.update(words=self.replay(i,'clipped',cc),replayed=True)
            elif all(v['status']=='pass' for v in self.docs[clip]['wins']) and (missing or len(left)<len(open_words)):
                method,category='clip_partial','leaf'
                open_words=left
        if i in (65,145,168):
            wname=f'windows/{i:03}.json'
            w=self.docs[wname]
            last=self.docs[f'last/{i:03}.json']
            trial(last,i)
            trial(w,i)
            require(last['base']==self.h[fn] and last['proof']==self.h[wname],'last-window binding')
            require(w['j']==n-1 and w['original']==d['wins'][-1]['p'],'original last window')
            require(last['leaves'].keys()==tree.keys() and w['attempts'][1]['parameters'],'last tree')
            open_words=[w for w,q in last['leaves'].items() if q['status']!='pass']
            same(last['failed'],open_words,'last failed')
            a.update(caps=[t['caps'][0] for t in w['attempts']],plain_radius=bool(w['attempts'][0]['parameters']))
            method,category='strong_window','leaf'
        if i==53:
            method,category='subdivision','prior'
        if i in cut:
            method,category='direct','cut'
        a.update(method=method,category=category,open_words=open_words if category in ('leaf','window') else [])
        return a

    def initial(self,receipt):
        require(self.env['input']==DATA and self.env['target']==TARGET,'envelope source')
        direct=self.docs['direct-checked.json']
        cut=sorted({i for c in direct['results'] for i in c['excluded']})
        require(direct['target']==TARGET and cut==self.env['map']['empty']==[63,172,178,179,180,181],'cut union')
        proposals=self.docs['direct-proposals.json']
        projection=self.docs['projection.json']
        for q in (proposals,projection):
            same([q['input'],q['target']], [DATA,TARGET], 'preliminary cut input')
        same(sorted(q['id'] for q in proposals['candidates']),cut,'direct candidate IDs')
        for q in proposals['candidates']:
            same([q['lo'],q['hi']],self.rows[q['id']][1:3],'direct candidate bounds')
        require({q['rect'] for q in projection['cuts']}<=set(cut),'projection IDs')
        pilot=self.docs['pilot177.json']
        missed=self.docs['rank-misses-clipped/177.json']
        for key in ('rect','word','envelope','sigma','price'):
            same(pilot[key],missed[key],'177 pilot link')
        receipt['external_pointers_only']={
            'rank-checked.json':self.docs['rank-checked.json']['sha256'],
            'logs/prior.log':self.raw['logs/prior.log'].decode().split()[-1]}
        require(b'25 recorded empty cells, 75 retained cells, 78 pieces, 1946 other branches' in
                self.raw['logs/prior.log'],'archived 53 record')
        rows=[self.old_row(i,cut) for i in range(len(self.rows))]
        for i,r in enumerate(rows):
            same(r,self.docs['map/survey.json']['rows'][i],'old map row '+str(i))
        passed=[r for r in rows if r['category']=='pass']
        totals=[len(passed),sum(r['leaf_count'] for r in passed),sum(r['words'] for r in passed)]
        same(totals,[12,260,201437696],'prior replay totals')
        receipt['baseline']=dict(complete_replay_receipts=totals[0],prefixes=totals[1],
            reflected_words=totals[2],cuts=cut,archived_only=[53],
            clipped_trials=sum('clip_count' in r for r in rows),
            repairs=sum(p.startswith('repairs/') for p in self.docs))
        return rows

    def window_sources(self):
        for i in (*PENDING,45):
            fixed=f'fixed/{i:03}.json'
            a=self.docs[f'joint/tight/{i:03}.json']
            trial(a,i)
            _,lo,hi,wins,k,_=self.rows[i]
            match_box(a,[lo,hi],k)
            require(a['prior']==self.h[fixed], 'tight prior')
            check_wins(a['wins'],len(wins))
        p=self.docs['joint/pilot/071.json']
        trial(p,71)
        check_wins(p['wins'], len(self.rows[71][3]))
        same([p['prior'],p['anchor'],p['extract']], [self.h['fixed/071.json'],
            self.h['joint/lower/071.json'],[59,1000]], 'pilot prior, extraction and anchor')

    def check_fields(self,p,checks,i,source):
        trial(p,i)
        n=len(self.rows[i][3])
        require(p['source']==self.h[source] and p['word']=='1'*n,'joint source and word')
        require(p['bins']==BINS and pairs(p['c'],n) and pairs(p['T'],11) and len(p['U'])==11
                and all(pairs(u,3) for u in p['U']), 'joint coefficient dimensions')
        require(type(p['z']) is int and p['z']>0 and type(p['margin']) is int and p['margin']>0,
                'joint margin and scale')
        require(checks['affine']==NMARK and checks['literal']==NMARK*NLAG
                and pairs(checks['slopes'],NMARK) and checks['margin_units']==p['margin'],'reported control counts')
        v,r,c=checks['least_excess']
        require(vector([v,r,c],3) and v>0 and 0<=r<NMARK and 0<=c<NLAG, 'reported minimum')
        require(set(checks['focus'])=={'0','626','628','2401','2519'}, 'focus keys')
        for row,entry in checks['focus'].items():
            require(vector(entry,2) and entry[0]>=v and 0<=entry[1]<NLAG, 'focus structure')
            if int(row)==r:
                same(entry,[v,c],'focus vs minimum')

    def frozen(self):
        name='joint/comparison/frozen177.json'
        f=self.docs[name]
        prior='rank-misses-clipped/177.json'
        original=self.docs[prior]
        src='clipped/177.json'
        trial(original,177)
        require(f['original']==self.h[prior] and original['baseline_hash']==self.h[src] and
                original['envelope']==self.h['envelope.json'],'frozen original')
        leaf_shape(original['word'],original['leaf'])
        p=f['joint']
        self.check_fields(p,f['checks'],177,src)
        C=original['leaf'][0][-1]
        expect=dict(source=self.h[src],input=DATA,target=TARGET,rect=177,word=original['word'],
            bins=original['bins'],c=original['leaf'][0][:-1],base_theta=C,U=original['more'],
            envelope=original['envelope'],z=175545000,margin=18,
            T=[[u+C[0],v+C[1]] for u,v in original['extra']])
        same(p,expect,'frozen coefficient identity')
        require(original['leaf'][2]==[], 'frozen legacy adjustments')
        log=self.raw['joint/logs/frozen.log']
        require(self.h[prior].encode() in log and b'FROZEN BRANCH PASS 18 6166440 comparisons' in log,
                'frozen log binding')
        return dict(sha256=self.h[name],original=prior,original_sha256=self.h[prior],
                    source=src,margin_e9=p['margin'],z_e9=p['z'],scope='one all-ones sign branch')

    def joint(self,i,kind):
        name=f'joint/{kind}/{i:03}.json'
        a=self.docs[name]
        p=a['joint']
        same([a['rect'],a['target']], [i,TARGET], 'joint receipt identity')
        sub=kind=='restricted'
        lower=kind in ('partial','lower','restricted')
        edge=kind in ('upper','lower')
        full=kind in ('certificates','wide')
        tag={'certificates':{177:'main',45:'tight',72:'narrow'}.get(i),'wide':'waves',
             'restricted':'bootstrap','partial':'sigma'}.get(kind,kind)
        mode={'main':'clipped','narrow':'clipped','tight':'joint/tight',
              'bootstrap':'joint/pilot'}.get(tag,'fixed')
        source=f'{mode}/{i:03}.json'
        base=f'{"clipped" if mode=="clipped" else "fixed"}/{i:03}.json'
        d=self.docs[source]
        trial(d,i)
        n=len(self.rows[i][3])
        check_wins(d['wins'],n)
        self.check_fields(p,a['inequalities'],i,source)
        require(bool('scope' in a)!=full and ('sigma_bound' in p)==lower
                and p.get('sigma_bound',False) is lower, 'scope binding')
        if not full:
            expected_scope=('conditional lower bound after removing mandatory star mass' if sub
                            else 'necessary '+('lower' if lower else 'upper')+' bound on sigma only')
            require(a['scope']==expected_scope,'endpoint scope')
        qname=f'joint/proposals/{i:03}-{tag}.json'
        q=self.docs[qname]
        require(q['proposal']>0 and q.get('upper_charge',0)==a.get('shift',0),'proposal role')
        expect={k:q[k] for k in ('rect','source','bins','c','T','U','z')}
        expect.update(input=DATA,target=TARGET,word='1'*n,margin=p['margin'])
        if lower:
            require(q['sigma_bound'] is True,'floor proposal flag')
            expect['sigma_bound']=True
        if mode=='clipped':
            expect['envelope']=self.h['envelope.json']
        if kind=='wide':
            expect.update(real=q['real'],mass=q['mass'])
            require(len(q['real'])==8 and q['mass']==0,'wide terms')
        same(p,expect,'proposal coefficient identity')
        fractions=(.9998,.998,.99,.97) if edge else ((.998,.95,.8) if lower else (.8,))
        require(p['margin'] in {int(q['proposal']*S*f) for f in fractions},'recorded margin choice')
        if edge:
            require(a['companion_sha256']==self.h[f'joint/partial/{i:03}.json'],'endpoint companion')
            require((a['shift']>0)==(kind=='upper'),'endpoint shift')
        if lower:
            require(a['star_charge']>0 and a['sigma_floor_e9']==p['margin']*S**3//a['star_charge'],
                    'floor rounding')
        if kind=='upper':
            require(a['sigma_ceiling_e9']==S-(p['margin']*S//a['shift']), 'ceiling rounding')
        if sub:
            require(i==71 and a['anchor']==self.h['joint/lower/071.json']==d['anchor']
                    and a['extract']==d['extract']==[59,1000] and q['slab']==[59000000,S]
                    and self.docs['joint/lower/071.json']['sigma_floor_e9']>=59000000,
                    'conditional anchor')
        if not (edge or sub):
            require(a['source_hash']==self.h[source],'tree source hash')
            same([a['box'],a['windows'],a['k']], [[d['lo'],d['hi']],[w['p'] for w in d['wins']],d['k']],
                 'tree window binding')
        links=self.log_index[self.h[name]]
        require(links,'no archived log link for '+name)
        record=dict(sha256=self.h[name],source=source,source_sha256=self.h[source],
                    proposal=qname,margin_e9=p['margin'],logs=sorted(links))
        if not edge:
            chosen=self.selections[base]
            require(set(chosen)==set(self.rows[i][5])-{'1'*n},'all companion prefixes')
            same(a['others'],{w:v for w,(_,v) in chosen.items()},'companion coefficients')
            count=tree_identity(a['tree'],n,chosen,p)
            require(count==a['words'], 'word count')
            for path in links:
                require(f"{len(a['tree'])} prefixes".encode() in self.raw[path]
                        and (sub or f"{count} words".encode() in self.raw[path]),'tree log counts')
            refs={w:('anc/data.json' if t=='base' else f'repairs/{base[:-5].replace("/", "-")}-none.json')
                  for w,(t,_) in chosen.items()}
            for w,file in refs.items():
                if file!='anc/data.json':
                    same(self.docs[file]['leaves'][w]['leaf'],a['others'][w],'explicit refit source')
            record.update(prefixes=len(a['tree']), reflected_words=count,
                companion_counts=dict(Counter(refs.values())),companion_digest=digest(canonical(a['others'])),
                companion_base=base, ones='1'*n)
        else:
            record['companion']='joint/partial/'+f'{i:03}.json'
        if kind=='wide':
            record['nonzero_frequency_coefficients']=[x['w'] for x in p['real'] if any(x['coef'])]
        if lower:
            record['floor_e9']=a['sigma_floor_e9']
        if kind=='upper':
            record['ceiling_e9']=a['sigma_ceiling_e9']
        return record

    def updated(self,old,receipt):
        self.window_sources()
        frozen=self.frozen()
        receipt['frozen177']=frozen
        records={}
        for folder,ids in [('certificates',NEW),('wide',(72,)),('partial',PENDING),
                           ('upper',PENDING),('lower',PENDING),('restricted',(71,))]:
            for i in ids:
                records[f'{folder}/{i:03}.json']=self.joint(i,folder)
        same(sorted(d['proposal'] for d in records.values()),
             sorted(k for k in self.docs if k.startswith('joint/proposals/')), 'proposal inventory')
        rows=deepcopy(old)
        plog=[]
        for i in NEW:
            path=f'certificates/{i:03}.json'
            rec=records[path]
            require(rows[i]['open_words']==[rec['ones']], 'one unresolved prefix before joint')
            rows[i].update(category='pass',method='joint',open_words=[],allones_after='joint',
                replayed=True,words=rec['reflected_words'],margin_e9=rec['margin_e9'],receipt=path)
            plog.append([rec['prefixes'],rec['reflected_words'],
                         self.docs['joint/'+path]['inequalities']['literal']])
        rows[177]['frozen_e9']=frozen['margin_e9']
        rows[72]['wide_margin_e9']=records['wide/072.json']['margin_e9']
        totals=list(map(sum,zip(*plog)))
        same(totals,[69,67142144,18499320], 'new tree totals')
        limits=self.docs['joint/limits.json']
        require(limits['input']==DATA and limits['target']==TARGET and limits['scale']==S**2 and
                set(limits['rows'])==set(map(str,PENDING)), 'limits input')
        for i in PENDING:
            path=f'{i:03}.json'
            refs=[f'{folder}/{path}' for folder in ('partial','upper','lower')]
            if i==71:
                refs.append('restricted/'+path)
                rows[i]['conditioned']=True
            require(rows[i]['open_words']==[records[refs[0]]['ones']], 'conditional opening')
            ceilings=limits['rows'][str(i)]
            geom=ceilings['geometry']['ceiling_e9']
            require(geom==ceilings['fourier']['ceiling_e9'] and
                    all(row['columns']==NLAG for row in ceilings.values()),'limit columns')
            floors=[records[rel]['floor_e9'] for rel in refs if 'floor_e9' in records[rel]]
            lo=max(floors)
            hi=records[refs[1]]['ceiling_e9']
            require(0<lo<hi<=geom<S and floors==sorted(set(floors)),'strict endpoint ordering')
            rows[i].update(sigma_lo_e9=lo,sigma_hi_e9=hi,geometry_hi_e9=geom,
                sigma_reduction=round(100*(geom-hi+lo)/geom,3),receipt=' + '.join(refs))
            merge=self.raw['joint/logs/merge.log'].decode()
            require(f'OPEN {i} {lo/S:.9f} < sigma < {hi/S:.9f}' in merge,'limits log')
        receipt['joint_records']=records
        receipt['primary_totals']=dict(prefixes=totals[0], reflected_words=totals[1],
                                       reported_literal_comparisons=totals[2])
        return rows,totals

    def reporting(self,rows,receipt,totals=None):
        joint=totals is not None
        prefix='joint/' if joint else ''
        file=prefix+'map/survey.json'
        key='merged' if joint else 'initial'
        for r in rows:
            words=r['open_words']
            require(bool(words)==(r['category'] in ('leaf','window')), 'closure state')
            require(not words or '1'*r['window_count'] in words,'open all-ones invariant')
        stats={k:sum(r[k] for r in rows) for k in
               ('window_count','windows_ok','leaf_count','passed','rejected','blocked','changed')}
        remaining=[a['id'] for a in rows if len(a['open_words'])==1]
        summary=dict(n=len(rows), count=Counter(r['category'] for r in rows),
            by_method=Counter(r['method'] for r in rows), checks=stats,
            baseline_allones=Counter(r['allones'] for r in rows),
            base_windows=sum(bool(r['bad_windows']) for r in rows),
            no_radius=sum(w['status']=='no_radius' for k,d in self.docs.items()
                          if k.startswith('fixed/') for w in d['wins']),
            base_complete=sum(r['passed']==r['leaf_count'] for r in rows),
            area=self.env['map']['area'],replays=[r['id'] for r in rows if r.get('replayed')],
            partial=[r['id'] for r in rows if 0<r['keep']<1],nearest=remaining,one_all_ones=remaining,
            open_all_ones=sum(bool(r['open_words']) for r in rows),
            from_end=Counter(str(r['window_count']-j) for r in rows for j in r['bad_windows']),
            clipped_trials=sum('clip_count' in r for r in rows),
            grouped_after_clipping=[r['id'] for r in rows if r.get('clip_grouped')],
            cpu_seconds=round(sum(r['cpu'] for r in rows),2))
        if joint:
            summary.update(joint=list(NEW),joint_totals=totals)
            same(remaining,list(PENDING),'conditional IDs')
            same(summary['count'],{'pass':15,'window':128,'leaf':32,'prior':1,'cut':6}, 'merged counts')
        else:
            same(self.docs['logs/summary.json'],summary,'initial summary log')
        same(summary['partial'],self.env['map']['partial'],'partial boxes')
        same(self.docs[file],dict(rows=rows,summary=summary,hull=self.env['map']['hull']),
             key+' JSON map and summary')
        html=self.raw[prefix+'map/index.html']
        require(html.count(b'const data=')==1 and b'const data='+self.raw[file].strip() in html,
                key+' HTML data')
        stream=io.StringIO(self.raw[prefix+'map/rectangles.csv'].decode('utf8'), newline='')
        table=csv.DictReader(stream,strict=True)
        columns=table.fieldnames
        require(len(columns)==len(set(columns)) and {'id','category','open_words','method'}<=set(columns),
                'CSV columns')
        for row,actual in zip(rows,table,strict=True):
            require(None not in actual and None not in actual.values(),'CSV row length')
            for field,text in actual.items():
                x=row.get(field)
                if isinstance(x,list):
                    same(decode(text),x,'CSV '+field)
                else:
                    require(text==('' if x is None else str(x)),'CSV '+field)
        receipt[key]=dict(counts=dict(summary['count']),accounted=len(rows)-summary['open_all_ones'],
            open=summary['open_all_ones'],one_prefix_left=remaining,
            csv_rows=len(rows),csv_columns=len(columns),html_dataset_identical=True,
            historical_allones_after_open_on_clipped_passes=[r['id'] for r in rows
                if r['category']=='pass' and r['allones_after']=='open'])

    def log_report(self,receipt):
        # Logs are records of past work, independent of whether those computations were correct.
        byhash={h:name for name,h in self.h.items()}
        require(all(h in byhash for h in self.log_index),'dangling joint log digest')
        receipt['joint_log_digests']=dict(distinct=len(self.log_index),
            references=sum(map(len,self.log_index.values())))
        raw=self.raw['joint/README.md'].decode()
        require('22 of 182' in raw and 'other 160' in raw and '128 missing' in raw
                and '32 needing' in raw and '69 prefixes' in raw and '67,142,144 strings' in raw
                and '18,499,320 explicit integer comparisons' in raw,'joint README totals')
        for i in NEW:
            p=f'certificates/{i:03}.json'
            r=receipt['joint_records'][p]
            line=next(line for line in raw.splitlines() if f']({p})' in line and line.startswith('|'))
            expected=[str(r['prefixes']),f"{r['reflected_words']:,}",f"{r['margin_e9']/S:.9f}"]
            same([v.strip() for v in line.split('|')[-4:-1]],expected,'README joint row')
        for i in PENDING:
            r=self.docs['joint/map/survey.json']['rows'][i]
            line=next(line for line in raw.splitlines() if line.startswith(f'| {i} |'))
            for key in ('sigma_lo_e9','sigma_hi_e9','geometry_hi_e9'):
                require(f'{r[key]/S:.9f}' in line, 'README endpoint')
            require(f"{r['sigma_reduction']:.1f}%" in line,'README percentage')
        require('19 of 182' in self.raw['README.md'].decode(),'baseline README count')

    def provenance(self):
        """One row per checked prefix per route, independent of which routes count as complete."""
        buf=io.StringIO()
        wr=csv.writer(buf,lineterminator='\n')
        wr.writerow(['receipt','id','mode','word','strings','margin_e9','parameter_source',
                     'parameter_source_sha256','parameters_sha256','window_source','window_source_sha256'])
        for name,a in sorted(self.docs.items()):
            if not (name.startswith(('replays/','replays-clipped/')) or
                    (name.startswith('joint/') and 'tree' in a and 'joint' in a)):
                continue
            i=a['rect']
            n=len(self.rows[i][3])
            if 'joint' in a:
                windows=next(k for k,h in self.h.items() if h==a['joint']['source'])
                base=windows if windows.startswith('clipped/') else f'fixed/{i:03}.json'
                tree=a['tree']
            else:
                base=windows=('clipped/' if name.startswith('replays-clipped/') else 'fixed/')+f'{i:03}.json'
                tree=a['checked']
            for x in tree:
                w=x['word']
                method=x.get('kind',x.get('mode'))
                if method=='joint':
                    src=name
                    params=a['joint']
                else:
                    _,params=self.selections[base][w]
                    if method=='base':
                        src='anc/data.json'
                    elif method=='rank':
                        src=('rank-clipped/' if base.startswith('clipped/') else 'rank-leaves/')+f'{i:03}.json'
                    elif method=='refit':
                        src=f'repairs/{base[:-5].replace("/", "-")}-none.json'
                        same(self.docs[src]['leaves'][w]['leaf'],params,'refit row origin')
                    else:
                        raise Invalid('unknown role '+method)
                if windows==base and method in ('base','refit'):
                    evidence=base if method=='base' else src
                    require(self.docs[evidence]['leaves'][w]['affine']==x['affine'],
                            'unchanged-window affine count')
                wr.writerow([name,i,method,w,1<<(n-len(w)),x['margin'],src,
                             DATA if src=='anc/data.json' else self.h[src],
                             digest(canonical(params)),windows,self.h[windows]])
        return buf.getvalue().encode('ascii')

def negative(a,merged,totals):
    """Each mutation is in memory, past byte authentication, to test the semantic checks."""
    refused={}
    def test(label,func,why):
        try:
            func()
        except Invalid as e:
            require(str(e).startswith(why),label+' wrong rejection '+str(e))
            refused[label]=str(e)
        else:
            raise Invalid('undetected damage '+label)
    def alter(label,file,keys,change,call,reason):
        before=a.docs[file]
        obj=a.docs[file]=deepcopy(before)
        try:
            for k in keys[:-1]:
                obj=obj[k]
            obj[keys[-1]]=change(obj[keys[-1]])
            test(label,call,reason)
        finally:
            a.docs[file]=before
    test('wrong_pinned_digest',lambda:pinned(HERE,{'verify.py':'0'*64}),'digest verify.py')
    test('duplicate_json_field',lambda:decode('{"n":1,"n":2}'),'duplicate key')
    test('manifest_traversal',lambda:manifest((DATA+'  ../x').encode()),'unsafe member')
    test('duplicate_manifest_name',lambda:manifest(((DATA+'  x\n')*2).encode()),'duplicate key')
    test('unexpected_archive_member',lambda:compare_archive({'x':b'','y':b''},{'x':b''}),'archive member')
    test('modified_archive_bytes',lambda:compare_archive({'x':b'a'},{'x':b'b'}),'archive bytes')
    test('duplicate_prefix',lambda:cover(['10','11','11'],2),'duplicate prefix')
    test('missing_prefix',lambda:cover(['10','110'],3),'missing sibling')
    test('overlap',lambda:cover(['10','100','101','11'],3),'overlapping prefixes')
    test('bad_first_bit',lambda:cover(['0'],1),'prefix syntax')
    test('nonbinary_prefix',lambda:cover(['1_0'],3),'prefix syntax')
    test('overlong_prefix',lambda:cover(['110'],2),'prefix syntax')
    test('rectangle_gap',lambda:tiling([(r[1],r[2]) for r in a.rows[1:]]),'tile multiplicity')
    p='joint/certificates/177.json'
    def primary():
        a.joint(177,'certificates')
    alter('wrong_source',p,['joint','source'],lambda _:a.h['fixed/177.json'],primary,'joint source')
    alter('boolean_coordinate',p,['windows',0,0],lambda _:True,primary,'tree window binding')
    alter('changed_k',p,['k'],lambda x:x+1,primary,'tree window binding')
    alter('changed_refit',p,['others','1111111110',0,0,0],lambda x:x+1,primary,'companion coefficients')
    alter('changed_base',p,['others','1000',0,0,0],lambda x:x+1,primary,'companion coefficients')
    alter('source_leaf_original_margin',p,['others','1000',3],
          lambda _:a.rows[177][5]['1000'][3],primary,'companion coefficients')
    alter('wrong_role',p,['tree',0,'kind'],lambda _:'joint',primary,'tree leaf roles')
    alter('changed_proposal_coeff',p,['joint','T',0,0],lambda x:x-1,primary,'proposal coefficient')
    alter('scope_confusion',p,['joint','word'],lambda _:'1'*9,primary,'joint source')
    alter('truncated_slopes',p,['inequalities','slopes'],lambda x:x[:-1],primary,'reported control')
    alter('wide_vs_narrow','joint/wide/072.json',['joint','source'],lambda _:a.h['clipped/072.json'],
          lambda:a.joint(72,'wide'),'joint source')
    alter('changed_frozen','joint/comparison/frozen177.json',['joint','T',2,0],
          lambda x:x+1,a.frozen,'frozen coefficient')
    alter('wrong_companion','joint/upper/071.json',['companion_sha256'],lambda _:a.h['joint/partial/070.json'],
          lambda:a.joint(71,'upper'),'endpoint companion')
    alter('wrong_anchor','joint/restricted/071.json',['anchor'],lambda _:a.h['joint/partial/071.json'],
          lambda:a.joint(71,'restricted'),'conditional anchor')
    alter('changed_pilot_prior','joint/pilot/071.json',['prior'],lambda _:a.h['fixed/070.json'],
          a.window_sources,'pilot prior')
    alter('changed_tight_prior','joint/tight/045.json',['prior'],lambda _:a.h['fixed/070.json'],
          a.window_sources,'tight prior')
    alter('false_exclusion','joint/map/survey.json',['rows',71,'category'],lambda _:'pass',
          lambda:a.reporting(merged,{},totals),'merged JSON map')
    return refused

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project',type=Path,default=HERE.parents[1]/'erdos170-2026-12-26')
    ap.add_argument('--runs',type=Path,default=Path.home()/'Documents/ChatGPT/math breakthroughs/runs')
    ap.add_argument('--write-leaves',action='store_true',help='write leaf-provenance.csv beside this script')
    args=ap.parse_args()
    result={'verifier_sha256':digest(Path(__file__).read_bytes()),'python':sys.version.split()[0]}
    rows=sources(args.runs,result)
    source_domain(rows,result)
    files=packages(args.project,result)
    a=Audit(files,rows)
    old=a.initial(result)
    a.reporting(old,result)
    new,totals=a.updated(old,result)
    a.reporting(new,result,totals)
    a.log_report(result)
    csv_data=a.provenance()
    refused=negative(a,new,totals)
    result['negative_controls']={'rejected':len(refused),'reasons':refused}
    result['leaf_provenance']={'rows':len(csv_data.splitlines())-1,'sha256':digest(csv_data)}
    if args.write_leaves:
        (HERE/'leaf-provenance.csv').write_bytes(csv_data)
    result.update(completed_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
                  status='PASS',scope='Byte identity, coverage, receipt provenance and map reconciliation only')
    print(json.dumps(result,indent=2,sort_keys=True))

if __name__=='__main__':
    main()
