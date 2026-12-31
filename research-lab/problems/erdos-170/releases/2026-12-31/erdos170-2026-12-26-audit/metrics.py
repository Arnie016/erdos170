"""Summarize primary and alternate routes separately. No proof search."""
import json
from fractions import Fraction
from pathlib import Path
from collections import Counter
A=Path(__file__).resolve().parent
P=A.parent/'erdos170-2026-12-26'
R=A/'arithmetic/results'
def read(p):return json.loads(p.read_bytes())
def load(label,tag):return read(R/(label+'-'+tag+'.json'))
def stats():
    groups={}
    counts=Counter()
    sums=Counter()
    windows=[]
    for tag in ('177','045','072','wide072'):
        a=load('recorded',tag);b=load('fresh',tag)
        assert all(a[k]==b[k] for k in ('comparisons','direct','prefix_count','covered','certificate','source','box'))
        s=a['rounding_crosscheck']
        L=len(a['motion'])
        assert s['fee_equal']==2520*L and a['covered']==1<<(L-1)
        assert a['direct']+a['comparisons']['companion']//2447==2520*(a['prefix_count']-1)
        assert all(v[0]<0 for v in a['joint']['negative_tests'].values())
        assert sum(a['comparisons'][k] for k in ['beta','gamma','strip','slack'])==(82*L+1)*2447
        assert all(min(z.values())>0 for z in a['disk_slacks'])
        counts.update(a['comparisons'])
        sums.update(dict(windows=L,direct=a['direct'],original_rounded_samples=sum(s['rounded_pairs'].values()),
           differing_samples=sum(s['changed_pairs'].values()),identical_fee_pairs=s['fee_equal'],
           negative_cases=len(a['joint']['negative_tests'])))
        if tag!='wide072':
            sums.update(dict(primary_prefixes=a['prefix_count'],primary_words=a['covered'],primary_joint_entries=2447*2520))
        windows.extend(a['motion'])
        group=groups[tag]=dict(source_certificate=a['certificate'],box_e9=a['box'],words=a['covered'],
           prefixes=a['prefix_count'],zero_windows=L,companions=len(a['companions']),
           min_companion_margin_e9=min(x['margin_e9'] for x in a['companions']),
           min_direct_excess_e27=min(x['direct_spare_e27'] for x in a['companions'] if x['direct_spare_e27'] is not None),
           min_affine_excess_e27=a['minima']['companion'][0],direct=a['direct'],comparisons=a['comparisons'],
           peak_sum_bits=max(o['limits']['max_abs_sum'] for o in (a,b)).bit_length(),
           peak_column_bits=max(o['limits']['max_raw_column'] for o in (a,b)).bit_length(),
           max_distance_e15=max(s['max_distance_e15'].values()),
           fresh_max_error_e15=max(b['enclosures']['rounding']['max_error_e15'].values()),
           cap_slacks_lower_e18={k:min(z[k] for z in a['disk_slacks']) for k in a['disk_slacks'][0]},
           min_motion_slacks={k:min(z[k] for z in a['motion']) for k in a['motion'][0] if k!='curvature_upper_e12'},
           rounded_corrections=s,all_ones={})
        for key,label in [('joint',tag),('frozen','frozen177')]:
            if not a[key]:continue
            v=load('margin',label);value=Fraction(*v['minimum'])
            assert v['requested_e9']==a[key]['margin_e9'] and value>Fraction(v['requested_e9'],10**9)
            assert v['tests']==2447*2520 and v['strict_integer_rows']==2519
            assert v['minimum_floor_e15']==(value*10**15)//1 and v['minimum_ceil_e15']==-((-value*10**15)//1)
            assert min(a[key]['least_excess_e27'][0],b[key]['least_excess_e27'][0])>0
            group['all_ones'][key]=dict(requested_e9=v['requested_e9'],minimum=v['minimum'],min_mark=v['mark'],
                support=v['supports'][str(v['mark'])],least_saved_excess_e27_mark_lag=a[key]['least_excess_e27'],
                least_fresh_excess_e27_mark_lag=b[key]['least_excess_e27'],margin_transcript='arithmetic/results/margin-'+label+'.json')
    return dict(scope='Local replay only. Alternate 72 and frozen 177 counted only in work totals.',
          columns_per_row=2447,marks=2520,primary_ids=[177,45,72],counts=sums,
          per_sweep=dict(counts,expanded=sum(counts.values()),rows=sum(counts.values())//2447),
          source_lock_count=len(read(A/'source-lock.json')['files']),routes=groups,
          geometry_cells=read(A/'geometry/receipt.json')['continuous']['leaf_total'])
if __name__=='__main__':
    if not __debug__:raise RuntimeError("Remove -O")
    print(json.dumps(stats(),indent=2,sort_keys=True))
