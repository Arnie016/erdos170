"""Rational two-dimensional geometry, independent of the source clipping code."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, pairwise
from math import ceil, floor, lcm

S = 10**9
PAD = 2_000_000
SQUARE = (0, 0, S, S)


def unpack(box):
    assert len(box) == 2 and all(len(p) == 2 for p in box)
    flat = (*box[0], *box[1])
    assert all(type(v) is int for v in flat)
    assert flat[0] < flat[2] and flat[1] < flat[3]
    return flat


def cover(source):
    """Verify every closed grid cell has exactly one whole-cell owner."""
    assert len(source) == 182
    assert all(len(r) == 6 and r[0] == 243625000 for r in source)
    boxes = [unpack(row[1:3]) for row in source]
    axes = [sorted({b[i] for b in boxes for i in (j, j+2)}) for j in (0, 1)]
    assert all((a[0], a[-1]) == (-PAD, S+PAD) for a in axes)
    owners = Counter()
    for x0, x1 in pairwise(axes[0]):
        for y0, y1 in pairwise(axes[1]):
            here = [i for i, (l, b, r, t) in enumerate(boxes)
                    if l <= x0 < x1 <= r and b <= y0 < y1 <= t]
            assert len(here) == 1, (x0, x1, y0, y1, here)
            owners[here[0]] += 1
    assert len(owners) == len(boxes)
    area = sum((r-l)*(t-b) for l, b, r, t in boxes)
    assert area == (S + 2*PAD)**2
    return boxes, dict(scale=S, n_boxes=len(boxes), axes=axes,
                       cell_count=sum(owners.values()), owners_per_cell=1,
                       area=str(F(area, S*S)))


def integer_plane(cut):
    """Turn a*x+b*y<=c into A*X+B*Y<=C with X=S*x, Y=S*y."""
    a, b, c, _ = cut
    coeff = (a, b, c*S)
    den = lcm(*(v.denominator for v in coeff))
    return tuple((den // v.denominator) * v.numerator for v in coeff)


def sides(box):
    l, b, r, t = box
    return [(-1, 0, -l), (0, -1, -b), (1, 0, r), (0, 1, t)]


def vertices(planes):
    """Enumerate all feasible pairwise intersections in homogeneous integers."""
    points = set()
    for (a, b, c), (d, e, f) in combinations(planes, 2):
        det = a*e - b*d
        if not det:
            continue
        x, y = c*e - b*f, a*f - c*d
        if det < 0:
            x, y, det = -x, -y, -det
        if all(A*x + B*y <= C*det for A, B, C in planes):
            points.add((F(x, det), F(y, det)))
    if len(points) <= 2:
        return sorted(points)

    def chain(order):
        path = []
        for x, y in order:
            while len(path) >= 2:
                (a, b), (c, d) = path[-2:]
                if (c-a)*(y-b) - (d-b)*(x-a) > 0:
                    break
                path.pop()
            path.append((x, y))
        return path[:-1]

    ordered = sorted(points)
    result = chain(ordered) + chain(reversed(ordered))
    # Any intersection of independent active planes is extreme.
    assert set(result) == points
    return result


def bounding_box(poly):
    if not poly:
        return None
    xs, ys = zip(*poly)
    return [floor(min(xs)), floor(min(ys)), ceil(max(xs)), ceil(max(ys))]


def area(poly):
    twice = sum(x*v - y*u for (x, y), (u, v) in zip(poly, poly[1:] + poly[:1]))
    return F(twice, 2*S*S)


def polygon_text(poly):
    return [[str(x/S), str(y/S)] for x, y in poly]


def map_check(boxes, cuts, stored):
    planes = [integer_plane(c) for c in cuts]
    physical = sides(SQUARE) + planes
    hull = vertices(physical)
    total = area(hull)
    assert 0 < total < 1 and ceil(S*total) == stored['area_ceil_e9']
    # The following floats are compared only to the display values.
    assert float(total) == stored['area']
    assert [[float(x/S), float(y/S)] for x, y in hull] == stored['hull']
    empty, partial, rows = [], [], []
    sum_areas = F(0)
    assert len(stored['rectangles']) == len(boxes)
    for i, raw in enumerate(boxes):
        l, b, r, t = raw
        full_area = F((min(S,r)-max(0,l)) * (min(S,t)-max(0,b)), S*S)
        poly = vertices(sides(raw) + physical)
        clipped = bounding_box(poly)
        actual = area(poly)
        assert full_area > 0 and 0 <= actual <= full_area
        assert (not poly) == (actual == 0), ('point or edge only', i)
        if not poly:
            empty.append(i)
        elif actual < full_area:
            partial.append(i)
        sum_areas += actual
        cached = stored['rectangles'][i]
        assert i == cached['id'] and clipped == cached['box'], (i, clipped, cached)
        assert float(actual / full_area) == cached['retained'], (i, actual, full_area, cached)
        rows.append(dict(id=i, source=list(raw), retained_box=clipped,
                         accepted_area=str(actual), retained_share=str(actual/full_area),
                         vertex_count=len(poly)))
        if i in (45, 72, 177):
            rows[-1]['polygon'] = polygon_text(poly)
    assert sum_areas == total
    assert empty == stored['empty'] and partial == stored['partial']
    # Also verify the stated two direct tests on the raw (padded) rectangles.
    direct = {}
    for i in (48, 49):
        a, b, c = planes[i]
        direct[i] = [j for j, (l, d, r, t) in enumerate(boxes)
                     if min(a*l, a*r) + min(b*d, b*t) > c]
    assert direct == {48: [178, 179, 180, 181], 49: [63, 172, 178]}
    assert sorted(set(direct[48] + direct[49])) == empty
    return dict(hull=polygon_text(hull), exact_area=str(total),
                area_ceil_e9=ceil(total*S), sum_of_piece_areas=str(sum_areas),
                empty=empty, partial=partial, unchanged=len(boxes)-len(empty)-len(partial),
                direct_exclusions=direct, rectangles=rows)


def domain_check(boxes, cuts, map_result, certs):
    """Recheck a small sufficient subsystem on each RAW box, without the unit square."""
    assert cuts[0][:3] == (1, 0, F('0.92299419'))
    assert cuts[1][:3] == (0, 1, F('0.75060903'))
    assert cuts[44][:3] == (1, -3, F('0.53675113'))
    systems = {'joint/certificates/045.json': (45, []),
               'joint/certificates/072.json': (72, [44]),
               'joint/certificates/177.json': (177, [0, 1]),
               'joint/wide/072.json': (72, [])}
    results = {}
    for path, (i, needed) in systems.items():
        cert = certs[path]
        assert cert['rect'] == cert['joint']['rect'] == i
        assert F(cert['target']) == F(6091, 2500)
        actual = list(unpack(cert['box']))
        raw = boxes[i]
        limited = vertices(sides(raw) + [integer_plane(cuts[k]) for k in needed])
        expected = bounding_box(limited)
        assert actual == expected, (path, expected, actual)
        if needed:
            assert actual == map_result['rectangles'][i]['retained_box']
        else:
            assert actual == list(raw)
        results[path] = dict(id=i, original=list(raw), sufficient_cuts=needed,
                             certified_box=actual, whole_original=(actual == list(raw)))
    return results
