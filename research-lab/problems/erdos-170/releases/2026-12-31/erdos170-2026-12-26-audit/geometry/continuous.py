"""Independent interval proof for the support planes, using only stdlib.

Each pair (u,v) denotes the closed interval [u/Q, v/Q]. All numerical
decisions in this module use integers and rationals.
"""
from collections import Counter
from fractions import Fraction as F
from functools import cache
from hashlib import sha256
from math import factorial

Q = 10**34
R, THETA, LENGTH = F(6091, 2500), F(2239, 500), F(501, 500)
M = R - 2
DEGREE, HALVINGS = 31, 10


def ceildiv(x, y):
    assert y > 0
    return -((-x) // y)


def interval(x):
    p, q = x.numerator, x.denominator
    return (Q * p // q, ceildiv(Q * p, q))


def add(u, v):
    return (u[0] + v[0], u[1] + v[1])


def negative(u):
    return (-u[1], -u[0])


def mul(u, v):
    products = (u[0]*v[0], u[0]*v[1], u[1]*v[0], u[1]*v[1])
    return (min(products) // Q, ceildiv(max(products), Q))


def abscap(u):
    return max(-u[0], u[1])


def decimal(z):
    """Exact decimal for an INTEGER measured in units of Q^-1."""
    a, b = divmod(abs(z), Q)
    return ('-' if z < 0 else '') + str(a) + '.' + str(b).zfill(len(str(Q)) - 1)


@cache
def trig(x):
    """Fresh enclosure at each distinct argument. No oscillator stepping."""
    z = x / (1 << HALVINGS)
    assert isinstance(z, F) and 0 <= z <= F(1, 2)
    p, q = z.numerator, z.denominator
    # The same denominator works for every monomial up to DEGREE.
    den = factorial(DEGREE) * q**DEGREE
    term, cosine, sine = den, den, 0
    for k in range(1, DEGREE + 1):
        term, rem = divmod(term * p, q * k)
        assert rem == 0
        signed = -term if k % 4 >= 2 else term
        if k % 2:
            sine += signed
        else:
            cosine += signed
    # Lagrange remainder for BOTH scalar expansions is <= 1/Q.
    assert Q <= (2 ** (DEGREE + 1)) * factorial(DEGREE + 1)
    c = (cosine*Q // den - 1, ceildiv(cosine*Q, den) + 1)
    s = (sine*Q // den - 1, ceildiv(sine*Q, den) + 1)
    for _ in range(HALVINGS):
        cs = mul(c, s)
        c, s = add(mul(c, c), negative(mul(s, s))), add(cs, cs)
    return c, s


DELTA = add(interval(M), mul(interval(2 / THETA), trig(THETA)[1]))
assert 0 < DELTA[0] <= DELTA[1]
INV_DELTA = (Q*Q // DELTA[1], ceildiv(Q*Q, DELTA[0]))


def coefficients(cut):
    a, b, _, pairs = cut
    constant = (0, 0)
    terms = []
    for j, weight in ((25, a), (57, b)):
        if weight:
            value = mul(interval(weight * M * (THETA / j)**2), INV_DELTA)
            constant = add(constant, value)
            terms.append((F(j), negative(value)))
    for w, lam in pairs:
        assert w > 0 and lam >= 0
        constant = add(constant, mul(interval(2 * lam / w), trig(w)[1]))
        terms.append((w, interval(M * lam)))
    return constant, terms


def check_cut(idx, cut):
    """Prove F(t) < threshold throughout [0,L] using adaptive Taylor cells."""
    a, b, limit, _ = cut
    # Check the tighter rounded-up figures in the proof table as well.
    required = {48: F('0.750629035749'), 49: F('0.028609337869')}.get(idx, limit)
    assert required <= limit
    constant, terms = coefficients(cut)
    # Values below are scaled by Q. B is an exact rational upper bound.
    B = sum(abscap(c) * w*w for w, c in terms)
    terms = [(w, c, mul(c, interval(w))) for w, c in terms]
    work, counts = [(0, 0)], Counter()
    strongest_center, worst_upper = None, None
    digest = sha256()
    reached = F(0)
    while work:
        depth, index = work.pop()
        assert depth <= 30, ('unresolved cell', idx, depth, index)
        r = LENGTH / (1 << (depth + 1))
        m = (2 * index + 1) * r
        v, minus_derivative = constant, (0, 0)
        for w, c, cw in terms:
            cosine, sine = trig(w * m)
            v = add(v, mul(c, cosine))
            minus_derivative = add(minus_derivative, mul(cw, sine))
        # v/Q bounds F(m). Taylor's remainder uses |F''| <= B/Q.
        change = abscap(minus_derivative) * r + B * r * r / 2
        upper = v[1] + ceildiv(change.numerator, change.denominator)
        assert v[0] < required * Q, ('violated', idx, m, decimal(v[0]))
        if strongest_center is None or v[0] > strongest_center[0]:
            strongest_center = v[0], m
        if upper >= required * Q:
            work.extend(((depth+1, 2*index+1), (depth+1, 2*index)))
            continue
        assert reached == m - r
        reached = m + r
        counts[depth] += 1
        digest.update(f'{depth} {index} {upper}\n'.encode('ascii'))
        if worst_upper is None or upper > worst_upper[0]:
            worst_upper = upper, depth, index
    assert reached == LENGTH and sum(F(n, 1 << d) for d, n in counts.items()) == 1
    highest, depth, index = worst_upper
    result = dict(id=idx, a=str(a), b=str(b), limit=str(limit), tested=str(required),
                  upper=decimal(highest), slack_to_limit=str(limit - F(highest, Q)),
                  worst_cell=[depth, index], leaves=sum(counts.values()),
                  leaves_by_depth=dict(sorted(counts.items())), leaves_sha256=digest.hexdigest(),
                  center_t=str(strongest_center[1]), center_lower=decimal(strongest_center[0]))
    if idx in (48, 49):
        too_low = {48: F('0.75'), 49: F('0.028')}[idx]
        assert strongest_center[0] > too_low * Q
        result['failed_pointwise_threshold'] = str(too_low)
    return result


def check_all(cuts):
    assert len(cuts) == 50
    assert cuts[48] == (0, 1, F('0.7507'),
                        [(F('4.495'), F('289.8')), (F(105), F('0.4555'))])
    assert cuts[49] == (F('-0.88'), 1, F('0.029'),
                        [(F('4.5'), F('7.74')), (F(200), F('0.0315'))])
    records = [check_cut(i, c) for i, c in enumerate(cuts)]
    return dict(scale=Q, degree=DEGREE, halvings=HALVINGS, R=str(R), M=str(M),
                theta=str(THETA), L=str(LENGTH), delta=list(map(decimal, DELTA)),
                max_depth=max(max(r['leaves_by_depth']) for r in records),
                leaf_total=sum(r['leaves'] for r in records),
                distinct_trig_arguments=trig.cache_info().currsize, checks=records)
