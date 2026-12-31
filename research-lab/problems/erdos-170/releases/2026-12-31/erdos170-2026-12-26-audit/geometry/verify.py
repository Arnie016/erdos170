"""Replay the independent geometry review. No network, writes or project imports."""
import json
import sys
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path

if not __debug__:
    raise SystemExit('Assertions are required. Remove -O or PYTHONOPTIMIZE.')

from continuous import check_all, coefficients, R
from planar import cover, domain_check, map_check

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1] / 'erdos170-2026-12-26'
SOURCE = (HERE.parents[3] / 'math breakthroughs/runs/2026-12-23-erdos170-weekly/'
          'data/hexagon-2612.03517v2/anc/data.json')
PIN = {
    'data.json': '6b306a958003e399eb33fd11f933c1a1d476145b262b5e15ff76d4dd41f87257',
    'PROOF.md': '97deb2f8754429d8aa1a74c11b3bbd066ae5a4bebc0d714c2e003073cb123027',
    'envelope.json': 'b2ef30a9c86ed176270da36e8d37dd0b135aabe55f1f594152a3aa916a57fb13',
    'joint/certificates/045.json': '78da94356f7509eb69d22c69df9a6f5c9b10ecc46194af91da5ded71ffd55447',
    'joint/certificates/072.json': 'e142fd8bcf8d39f07f1e7329f8cec0e469670ee1980a2be465c598bcea0da929',
    'joint/certificates/177.json': '396b10e763fdac357dbac5bfa486e9f4713a95f8aaf8cd3853dc437120b2cf9a',
    'joint/wide/072.json': '6fbf1d11ad77f33fb9699eb0259fd7f047f5badfab46289be75cbeab9ba91d28',
}


def load_inputs():
    parsed = {}
    for name, expected in PIN.items():
        payload = (SOURCE if name == 'data.json' else PROJECT / name).read_bytes()
        assert sha256(payload).hexdigest() == expected, ('changed input', name)
        if name.endswith('.json'):
            parsed[name] = json.loads(payload)
    env = parsed['envelope.json']
    assert env['input'] == PIN['data.json'] and F(env['target']) == R
    cuts = [(F(a), F(b), F(c), [(F(w), F(lam)) for w, lam in pairs])
            for a, b, c, pairs in env['cuts']]
    return parsed, cuts


def reject(call, *args):
    try:
        call(*args)
    except AssertionError:
        return
    raise AssertionError('negative control accepted')


def controls(data, boxes, cuts, result):
    """Only mutate in-memory copies. Each case starts from a passing input."""
    rejected = []
    for name, corner, axis, step in (
        ('joint/certificates/045.json', 0, 0, 1),
        ('joint/wide/072.json', 0, 1, 1),
        ('joint/certificates/072.json', 0, 1, 1),
        ('joint/certificates/177.json', 1, 0, -1),
        ('joint/certificates/177.json', 1, 1, -1),
    ):
        changed = [p.copy() for p in data[name]['box']]
        changed[corner][axis] += step
        replacement = {name: dict(data[name], box=changed)}
        reject(domain_check, boxes, cuts, result, data | replacement)
        rejected.append([name, corner, axis, step])
    raw = data['data.json'].copy()
    row = raw[45].copy()
    row[1] = [row[1][0] + 1, row[1][1]]
    raw[45] = row
    reject(cover, raw)
    a, b, c, pairs = cuts[44]
    w, lam = pairs[0]
    assert lam > 0
    reject(coefficients, (a, b, c, [(w, -lam)]))
    return dict(rejected_box_changes=rejected, rejected_one_unit_gap_in_45=True,
                rejected_negative_multiplier_in_44=True)


def main():
    data, cuts = load_inputs()
    boxes, tiling = cover(data['data.json'])
    proof = check_all(cuts)
    atlas = map_check(boxes, cuts, data['envelope.json']['map'])
    boxes_checked = domain_check(boxes, cuts, atlas, data)
    rejected = controls(data, boxes, cuts, atlas)
    scripts = {name: sha256((HERE / name).read_bytes()).hexdigest()
               for name in ('continuous.py', 'planar.py', 'verify.py')}
    report = dict(status='PASS', scope='geometry and supporting functions only',
                  inputs_sha256=PIN, scripts_sha256=scripts, python=sys.version.split()[0],
                  tiling=tiling, continuous=proof, geometry=atlas, domains=boxes_checked,
                  controls=rejected)
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
