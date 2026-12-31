#!/usr/bin/env python3
"""Independent exact checks of the finite mechanisms on the forward-transfer path of
ARR-2026-3Y19VD63TP8SHBP5 (Sections 2-4).  Own code, standard library only.

Every check below is EXACT (integers / Fractions / finite fields / big-int bitsets),
except where a line is explicitly labelled 'Monte Carlo'.

E1  Lemma 2.1 (window masses)          exact rationals, two test measures
E2  Lemma 2.2 (deletion -> matching)   exact identity  matching = Z - C ; MC failure rate
E3  Lemma 3.1 (simultaneous projection) exact brute force over F_q, q = 3, 5
E4  Lemma 4.1 / 4.2 (cyclic digits, common carry) exact
E5  Fold of one cyclic coordinate      exact
E6  Completion of exceptional bands    exact (bitset), gives genuine complete rulers
E7  Lemma 2.1 on the Chen-Gu atom+gap+polynomial profile, exact rationals
E8  Size of the parameters forced by the proof of Theorem 1.1
E9  Theorem 5.1 extension to every span N (digit product + tail repair), exact
"""
import itertools
import math
import random
import sys
from fractions import Fraction as Fr

random.seed(170)


def is_prime(u):
    return u > 1 and all(u % p for p in range(2, int(u ** 0.5) + 1))


# ---------------------------------------------------------------- E1
def window_weights_piecewise(k, t, atoms, pieces):
    """Exact window masses of Lemma 2.1 for nu = sum atoms + piecewise-constant density.
    atoms: list of (x, mass) with rational x in [0,1]; pieces: list of (l, r, density),
    with k*l, k*r integers.  A point x occupies sites floor(kx) .. floor(kx)+t-1."""
    n = k + t
    binmass = [Fr(0)] * (k + 1)
    for x, m in atoms:
        binmass[int(math.floor(Fr(k) * x))] += m
    for l, r, dens in pieces:
        lo, hi = Fr(k) * l, Fr(k) * r
        assert lo.denominator == 1 and hi.denominator == 1
        for b in range(int(lo), int(hi)):
            binmass[b] += Fr(dens) / k
    w = [Fr(0)] * n
    for b, m in enumerate(binmass):
        if m:
            for i in range(b, b + t):
                w[i] += m
    return w, sum(binmass)


def autocorr_floor_piecewise(atoms, pieces, grid):
    """Exact minimum over lags j/grid and midpoints of the a.c. autocorrelation density of
    (atoms + piecewise constant f).  For piecewise-constant f the density is piecewise
    linear in the lag with breakpoints at differences of breakpoints, so with a grid
    containing all such differences the minimum over (0,1) is attained at grid points
    (one-sided limits are handled by evaluating at midpoints of grid cells as well)."""
    def f(x):
        for l, r, dens in pieces:
            if l <= x < r:
                return Fr(dens)
        return Fr(0)

    def overlap(tlag):
        tot = Fr(0)
        for l1, r1, d1 in pieces:
            for l2, r2, d2 in pieces:
                lo, hi = max(l1, l2 - tlag), min(r1, r2 - tlag)
                if hi > lo:
                    tot += Fr(d1) * Fr(d2) * (hi - lo)
        return tot
    def dens(tlag):
        val = overlap(tlag)
        for x, m in atoms:
            if x + tlag < 1:
                val += m * f(x + tlag)
            if x - tlag > 0:
                val += m * f(x - tlag)
        return val
    # On each open cell (j/grid, (j+1)/grid) the density is affine (the grid contains every
    # difference of breakpoints), so two interior samples give both one-sided limits exactly.
    best = None
    for j in range(grid):
        v1 = dens(Fr(3 * j + 1, 3 * grid))
        v2 = dens(Fr(3 * j + 2, 3 * grid))
        for val in (2 * v1 - v2, v1, v2, 2 * v2 - v1):
            best = val if best is None else min(best, val)
    return best


def check_E1():
    print("E1  Lemma 2.1 (window masses), exact rationals")
    tests = {
        "delta_0 + Leb[0,1]  (M=2)": ([(Fr(0), Fr(1))], [(Fr(0), Fr(1), 1)]),
        # limit profile of the Wichmann family in units where atoms have mass 1
        "Wichmann limit x sqrt(12) (M=6, floor 12)": (
            [(Fr(0), Fr(1)), (Fr(1), Fr(1))],
            [(Fr(0), Fr(1, 6), 6), (Fr(1, 6), Fr(5, 6), 3), (Fr(5, 6), Fr(1), 6)]),
    }
    for name, (atoms, pieces) in tests.items():
        lam = autocorr_floor_piecewise(atoms, pieces, 60)
        worst = None
        for k, t in [(12, 3), (60, 6), (120, 12), (240, 30), (600, 24)]:
            w, mass = window_weights_piecewise(k, t, atoms, pieces)
            n = k + t
            assert all(0 <= x <= mass for x in w) and sum(w) == t * mass
            for d in range(0, k + 2 - t):
                lhs = sum(w[i] * w[i + d] for i in range(n - d))
                rhs = lam * t * (t - 1) / Fr(k)
                assert lhs >= rhs, (name, k, t, d, lhs, rhs)
                ratio = lhs / rhs
                worst = ratio if worst is None else min(worst, ratio)
        print("    %-45s floor lambda=%s  min LHS/RHS=%.6f  OK" % (name, lam, float(worst)))


# ---------------------------------------------------------------- E2
def greedy_rule_matching(sel, n, d):
    """Deletion rule of Lemma 2.2: drop pair (i,i+d) whenever i+d also starts a pair."""
    pairs = [i for i in range(n - d) if sel[i] and sel[i + d]]
    starts = set(pairs)
    kept = [i for i in pairs if (i + d) not in starts]
    triples = sum(1 for i in range(n - 2 * d) if sel[i] and sel[i + d] and sel[i + 2 * d])
    return pairs, kept, triples


def check_E2():
    print("E2  Lemma 2.2: deletion rule gives a matching of size exactly Z - C")
    for _ in range(2000):
        n = random.randint(5, 60)
        p = random.random()
        sel = [random.random() < p for _ in range(n)]
        d = random.randint(1, n - 1)
        pairs, kept, triples = greedy_rule_matching(sel, n, d)
        used = [x for i in kept for x in (i, i + d)]
        assert len(used) == len(set(used))            # vertex-disjoint
        assert len(kept) == len(pairs) - triples      # size Z - C
    print("    2000 random instances: disjointness and |matching| = Z - C  OK")
    # Monte Carlo: failure probability against the Chebyshev/Markov bound, one setting
    q, D, M = 13, 2, 2.0
    t = q ** 3
    k = (D * D - 1) * t
    n = k + t
    w, mass = window_weights_piecewise(k, t, [(Fr(0), Fr(1))], [(Fr(0), Fr(1), 1)])
    pr = [float(D * x / q) for x in w]
    P = D * M / q
    delta = q / (2 * D * D)
    bound = 12 * n * P * P / delta ** 2 + 2 * n * P ** 3 / delta
    rows = [1, 7, 100, 1000, k - t]
    fails = 0
    trials = 300
    for _ in range(trials):
        sel = [random.random() < x for x in pr]
        for d in rows:
            _, kept, _ = greedy_rule_matching(sel, n, d)
            if len(kept) < q + 1:
                fails += 1
    md = [sum(pr[i] * pr[i + d] for i in range(n - d)) for d in rows]
    print("    Monte Carlo q=%d D=%d n=%d: mean pairs per row %s (need >= q+delta=%.3f)"
          % (q, D, n, ["%.2f" % x for x in md], q + delta))
    print("    Monte Carlo row failure rate %.4f ; proof's bound R/q = %.1f (vacuous at this q, "
          "as expected: the proof takes q > K R / s0)" % (fails / (trials * len(rows)), bound))


# ---------------------------------------------------------------- E3
def rank_mod(rows, q):
    rows = [list(r) for r in rows]
    rank = 0
    ncol = len(rows[0]) if rows else 0
    for c in range(ncol):
        piv = next((i for i in range(rank, len(rows)) if rows[i][c] % q), None)
        if piv is None:
            continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        inv = pow(rows[rank][c], q - 2, q)
        rows[rank] = [(x * inv) % q for x in rows[rank]]
        for i in range(len(rows)):
            if i != rank and rows[i][c] % q:
                f = rows[i][c]
                rows[i] = [(a - f * b) % q for a, b in zip(rows[i], rows[rank])]
        rank += 1
    return rank, rows[:rank]


def nullspace_mod(rows, q, dim):
    """Basis of {g in F_q^dim : g . r = 0 for all r in rows}."""
    rank, red = rank_mod(rows, q) if rows else (0, [])
    pivots = []
    for r in red:
        pivots.append(next(i for i, x in enumerate(r) if x))
    free = [c for c in range(dim) if c not in pivots]
    basis = []
    for fcol in free:
        v = [0] * dim
        v[fcol] = 1
        for r, pc in zip(red, pivots):
            v[pc] = (-r[fcol]) % q
        basis.append(v)
    return basis


def span_elements(basis, q, dim):
    out = []
    for coeffs in itertools.product(range(q), repeat=len(basis)):
        v = [0] * dim
        for c, b in zip(coeffs, basis):
            if c:
                v = [(x + c * y) % q for x, y in zip(v, b)]
        out.append(tuple(v))
    return out


def encode(v, q):
    x = 0
    for a in v:
        x = x * q + a
    return x


def lemma31_instance(q, B, J, matchings, trials):
    """Exact test of Lemma 3.1.  matchings[d] = list of q+1 disjoint pairs (b, b+d)."""
    h = len(J) + 1
    dimV = 2 * h + 1
    # coordinates of W
    coord = {}

    def new(key):
        coord[key] = len(coord)
        return coord[key]
    lines = [(1, u) for u in range(q)] + [(0, 1)]
    basisU = {b: [] for b in B}          # sparse vectors: dict coord->value
    edge_line = {}
    for d in J:
        e1, e2 = new(("E", d, 1)), new(("E", d, 2))
        assert len(matchings[d]) == q + 1
        used = set()
        for (b, b2), (x, y) in zip(matchings[d], lines):
            assert b2 - b == d and b in B and b2 in B
            assert b not in used and b2 not in used
            used.update((b, b2))
            vec = {e1: x, e2: y}
            basisU[b].append(vec)
            basisU[b2].append(vec)
            edge_line[(d, b, b2)] = vec
        for b in B:
            if b not in used:
                basisU[b].append({new(("priv", d, b)): 1})
    for b in B:
        basisU[b].append({new(("p1", b)): 1})
        basisU[b].append({new(("p2", b)): 1})
    dimW = len(coord)
    assert all(len(v) == h + 1 for v in basisU.values())
    G = q ** dimV
    bound_rows = (q + 1) / (q * (q - 1)) + (q + 1) / q ** 3
    tot_missing = 0.0
    des_missing = 0.0
    allreg_trials = 0
    for _ in range(trials):
        T = [[random.randrange(q) for _ in range(dimW)] for _ in range(dimV)]

        def image(vec):
            return [sum(T[r][c] * val for c, val in vec.items()) % q for r in range(dimV)]
        fibre = {}
        img = {}
        for b in B:
            img[b] = [image(v) for v in basisU[b]]
            rk, _ = rank_mod(img[b], q)
            if rk == h + 1:
                ns = nullspace_mod(img[b], q, dimV)
                assert len(ns) == h                       # fibre has dimension h
                fibre[b] = span_elements(ns, q, dimV)
                assert len(set(fibre[b])) == q ** h       # ... and size q^h
        missing_rows = 0
        all_regular = True
        for d in J:
            covered = bytearray(G)
            for b in B:
                b2 = b + d
                if b in fibre and b2 in fibre:
                    for f in fibre[b]:
                        for f2 in fibre[b2]:
                            covered[encode([(y - x) % q for x, y in zip(f, f2)], q)] = 1
            for (b, b2) in matchings[d]:
                rk, _ = rank_mod(img[b] + img[b2], q)
                regular = (rk == 2 * h + 1)
                all_regular &= regular
                if regular:
                    # differences of the two fibres fill exactly the hyperplane T(L)^perp
                    tw = image(edge_line[(d, b, b2)])
                    diffs = set(tuple((y - x) % q for x, y in zip(f, f2))
                                for f in fibre[b] for f2 in fibre[b2])
                    hyper = set(g for g in itertools.product(range(q), repeat=dimV)
                                if sum(a * c for a, c in zip(g, tw)) % q == 0) if G <= 3000 else None
                    assert len(diffs) == q ** (2 * h)
                    assert all(sum(a * c for a, c in zip(g, tw)) % q == 0 for g in diffs)
                    if hyper is not None:
                        assert diffs == hyper
            miss = G - sum(covered)
            regs = [(b, b2) for (b, b2) in matchings[d]
                    if rank_mod(img[b] + img[b2], q)[0] == 2 * h + 1]
            if len(regs) == q + 1:
                assert miss == 0          # all q+1 edges regular => the whole row is covered
            # coverage by the DESIGNATED regular edges only (what Lemma 3.1 actually counts)
            des = bytearray(G)
            for (b, b2) in regs:
                for f in fibre[b]:
                    for f2 in fibre[b2]:
                        des[encode([(y - x) % q for x, y in zip(f, f2)], q)] = 1
            des_missing += (G - sum(des)) / G / len(J)
            missing_rows += miss / G
        allreg_trials += all_regular
        tot_missing += missing_rows / len(J)
    size = len(B) * q ** h
    s = size / math.sqrt((max(B) + 1) * G)
    print("    q=%d |B|=%d |J|=%d h=%d |G|=q^%d=%d fibre=q^h=%d  s<=|B|/sqrt(nq)=%.4f"
          % (q, len(B), len(J), h, dimV, G, q ** h, len(B) / math.sqrt((max(B) + 1) * q)))
    pirr = 1.0
    for i in range(1, dimV + 1):
        pirr *= 1 - q ** (-i)
    pirr = 1 - pirr
    print("      mean missing fraction in J-rows over %d random T: all pairs %.4f ; designated "
          "regular edges only %.4f  (exact P(edge irregular)=%.4f < 1/(q-1)=%.4f ; Lemma 3.1 bound "
          "%.4f); all-edges-regular in %d/%d trials" % (trials, tot_missing / trials,
                                                         des_missing / trials, pirr, 1 / (q - 1),
                                                         bound_rows, allreg_trials, trials))
    return des_missing / trials, bound_rows


def check_E3():
    print("E3  Lemma 3.1 (simultaneous projection), exact brute force")
    # q = 3: rows 1 and 2, four disjoint pairs each inside B = [0..11]
    B = list(range(12))
    m1 = [(0, 1), (2, 3), (4, 5), (6, 7)]
    m2 = [(0, 2), (1, 3), (4, 6), (5, 7)]
    a, bnd = lemma31_instance(3, B, [1, 2], {1: m1, 2: m2}, 200)
    assert a <= bnd
    # q = 5: rows 1, 3 with six disjoint pairs each
    B = list(range(14))
    m1 = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11)]
    m3 = [(0, 3), (1, 4), (2, 5), (6, 9), (7, 10), (8, 11)]
    a, bnd = lemma31_instance(5, B, [1, 3], {1: m1, 3: m3}, 12)
    assert a <= bnd


# ---------------------------------------------------------------- E4
def primitive_root(u):
    for g in range(2, u):
        if len({pow(g, i, u) for i in range(u - 1)}) == u - 1:
            return g
    raise ValueError


def crt(a, m, t, u):
    """x mod m*u with x = a (mod m), x = t (mod u); gcd(m,u)=1."""
    for x in range(a % m, m * u, m):
        if x % u == t % u:
            return x
    raise ValueError


def cyclic_digits(u):
    """Lemma 4.1: S mod b=u(u-1) with S - S = Z/b, |S| <= u + 4 sqrt(u) + 4."""
    b = u * (u - 1)
    g = primitive_root(u)
    S = {crt(i, u - 1, pow(g, i, u), u) for i in range(u - 1)}
    for (v, on_first) in ((u - 1, True), (u, False)):
        l = math.isqrt(v - 1) + 1 if v > 1 else 1           # ceil(sqrt(v))
        while (l - 1) ** 2 >= v:
            l -= 1
        while l * l < v:
            l += 1
        axis = set(range(l)) | {l * j for j in range(1, l + 1)}
        for x in axis:
            S.add(crt(x % v, u - 1, 0, u) if on_first else crt(0, u - 1, x % v, u))
    return sorted(S), b


def diffs_cover_cyclic(S, b):
    mask = 0
    for x in S:
        mask |= 1 << x
    full = (1 << b) - 1
    acc = 0
    for x in S:                      # rotate right by x
        acc |= ((mask >> x) | (mask << (b - x))) & full
    return acc == full


def ordinary_diffs(P):
    return {x - y for x in P for y in P}


def common_carry_digits(u, a0):
    """Lemma 4.2: returns (P, v, bad) where bad = residues r with no single carry c
    that works for both incoming bits."""
    S, b = cyclic_digits(u)
    assert b >= 8
    l = b // 4
    Sset = set(S)
    best = None
    for tau in (0, l, 2 * l):
        T = sorted((x + tau) % b for x in S)
        D = ordinary_diffs(T)
        good = [r for r in range(l) if r in D and (r + 1) in D]
        if best is None or len(good) > len(best[1]):
            best = (T, good)
    T, good = best
    assert 3 * len(good) >= l and 24 * len(good) >= b, (u, len(good), l)
    assert diffs_cover_cyclic(T, b)
    D1 = ordinary_diffs(T)
    goodset = set(good)

    def step(r, c):                   # outgoing carry for digit r, incoming carry c
        if r in goodset:
            return 0
        for cc in (0, 1):
            if r + c - b * cc in D1:
                return cc
        raise AssertionError("digit not covered")
    P = sorted(sum(x * b ** i for i, x in enumerate(word))
               for word in itertools.product(T, repeat=a0))
    v = b ** a0
    DP = ordinary_diffs(P) if len(P) <= 1500 else None
    bad = 0
    for r in range(v):
        digs = [(r // b ** i) % b for i in range(a0)]
        outs = []
        for a in (0, 1):
            c = a
            for dgt in digs:
                c = step(dgt, c)
            outs.append(c)
            if DP is not None:
                assert r + a - v * c in DP           # the telescoped difference is in P - P
        if outs[0] != outs[1]:
            bad += 1
    assert bad <= (Fr(23, 24) ** a0) * v
    return P, v, bad, len(T)


def check_E4():
    print("E4  Lemma 4.1 (cyclic digits) and Lemma 4.2 (common carry), exact")
    worst = 0
    for u in [p for p in range(3, 62) if is_prime(p)]:
        S, b = cyclic_digits(u)
        assert diffs_cover_cyclic(S, b), u
        assert len(S) <= u + 4 * math.sqrt(u) + 4
        worst = max(worst, len(S) / math.sqrt(b))
    print("    Lemma 4.1 verified for all primes 3..61 (S-S = Z/u(u-1), size bound); "
          "|S|/sqrt(b) at u=61: %.3f" % (len(S) / math.sqrt(b)))
    for u, a0 in [(5, 1), (5, 2), (7, 1), (7, 2), (11, 1), (13, 1), (23, 1), (47, 1)]:
        P, v, bad, t1 = common_carry_digits(u, a0)
        print("    Lemma 4.2  u=%2d a0=%d: v=%6d |P|=%5d |P|/sqrt(v)=%.3f  unsynchronised residues "
              "%d/%d = %.3f  (bound (23/24)^a0 = %.3f)"
              % (u, a0, v, len(P), len(P) / math.sqrt(v), bad, v, bad / v, (23 / 24) ** a0))


# ---------------------------------------------------------------- E5
def check_E5():
    print("E5  Folding one cyclic coordinate (exact)")
    P, v, _, _ = common_carry_digits(5, 1)           # v = 20
    DP = ordinary_diffs(P)
    carry = {}
    for r in range(v):
        cs = [c for c in (0, 1) if all(r + a - v * c in DP for a in (0, 1))]
        carry[r] = cs[0] if cs else None
    nbad = sum(1 for r in range(v) if carry[r] is None)
    for trial in range(30):
        n = random.randint(3, 9)
        h0 = random.choice([2, 3, 5])
        g2 = random.choice([1, 2])                   # G' = Z/g2
        marks = {(random.randrange(n), random.randrange(g2), random.randrange(h0))
                 for _ in range(random.randint(n, 4 * n * g2))}
        old_cov = {(x[0] - y[0], (x[1] - y[1]) % g2, (x[2] - y[2]) % h0)
                   for x in marks for y in marks if x[0] >= y[0]}
        old_exc = n * g2 * h0 - len([1 for d in range(n) for g in range(g2) for b in range(h0)
                                     if (d, g, b) in old_cov])
        new = {(h0 * (v * i + p) + t, g) for (i, g, t) in marks for p in P}
        n2 = n * v * h0
        assert all(0 <= x[0] < n2 for x in new) and len(new) <= len(marks) * len(P)
        cov = [0] * g2                                # bitset of covered heights per label
        bylab = {}
        for (x, g) in new:
            bylab.setdefault(g, []).append(x)
        masks = {g: sum(1 << x for x in xs) for g, xs in bylab.items()}
        for g1, xs in bylab.items():
            for x in xs:
                for g, m in masks.items():
                    cov[(g - g1) % g2] |= m >> x
        new_exc = 0
        for H in range(n2):
            j, r, b = H // (h0 * v), (H // h0) % v, H % h0
            for g in range(g2):
                covered = (cov[g] >> H) & 1
                new_exc += 1 - covered
                if j < n - 1 and carry[r] is not None and (j + carry[r], g, b) in old_cov:
                    assert covered, "fold prediction violated"
        e_old = old_exc / (n * g2 * h0)
        e_new = new_exc / (n2 * g2)
        assert e_new <= e_old + nbad / v + 1 / n + 1e-12
    print("    30 random cylinders in [n] x (Z/g x Z/h0): every predicted target is measured; "
          "new loss <= old loss + bad/v + 1/n  OK   (digits v=%d, |P|=%d, bad residues %d)"
          % (v, len(P), nbad))


# ---------------------------------------------------------------- E6
def complete_ruler(Sp, n1, u):
    """'Completing exceptional bands' with digits of period v = u(u-1) > n1."""
    P, v = cyclic_digits(u)
    assert v > n1
    diffs = 0
    mask = sum(1 << x for x in Sp)
    for x in Sp:
        diffs |= mask >> x
    exc = [j for j in range(n1) if not (diffs >> j) & 1]
    bad = sorted({n1 - 1} | set(exc) | {j - 1 for j in exc if j >= 1})
    H = len(bad)
    l = math.isqrt(H * v) + 1
    assert l <= v
    A = {v * s + p for s in Sp for p in P} | set(range(l))
    for j in bad:
        z = j * v + l - 1
        while z < (j + 1) * v - 1:
            A.add(z)
            z += l
        A.add((j + 1) * v - 1)
    N = n1 * v - 1
    return sorted(A), N, len(exc) / n1, len(P) / math.sqrt(v), H, l


def is_complete(A, N):
    assert A[0] >= 0 and A[-1] <= N
    mask = 0
    for a in A:
        mask |= 1 << a
    acc = 0
    for a in A:
        acc |= mask >> a
    full = (1 << (N + 1)) - 2            # bits 1..N
    return (acc & full) == full


def check_E6():
    print("E6  Completing exceptional bands (exact bitset): genuine complete restricted rulers")
    for trial in range(8):
        n1 = random.choice([40, 90, 150, 240])
        base = sorted(set([0, n1 - 1] + random.sample(range(n1), int(2.2 * math.sqrt(n1)))))
        u = next(p for p in range(3, 400) if is_prime(p) and p * (p - 1) > n1)
        A, N, e1, ratio, H, l = complete_ruler(base, n1, u)
        assert is_complete(A, N) and A[0] == 0 and A[-1] == N
        s1 = len(base) / math.sqrt(n1)
        bound = ratio * s1 + 6 * math.sqrt(2 * e1 + 1 / n1)
        assert len(A) / math.sqrt(N + 1) <= bound + 1e-9
        print("    n'=%3d |S'|=%2d e'=%.3f period v=%5d  ->  N=%7d |A|=%5d  complete, 0 and N marks; "
              "|A|/sqrt(N+1)=%.3f <= (4.1) bound %.3f" % (n1, len(base), e1, u * (u - 1), N, len(A),
                                                       len(A) / math.sqrt(N + 1), bound))


# ---------------------------------------------------------------- E7
def chen_gu_profile():
    """Exact rational Chen-Gu profile as restated in ARR-2026-3Y19VD63TP8SHBP5, Sec. 7.1:
    mu0 = a*delta_0 + (phi/a) dx, phi = P((x-b)/w) on [b,c0], 1 on (c0,1], 0 elsewhere."""
    a = Fr(626600210121, 10 ** 12)
    b = Fr(160189995012, 10 ** 12)
    c0 = 1 - b
    w = c0 - b
    q = [Fr(x, 10 ** 12) for x in (-423577846263, 290387575223, 11765259840, -5796017613,
                                   203543244, 666727048, 240602158, 112563884)]

    def padd(p, r):
        n = max(len(p), len(r))
        return [(p[i] if i < len(p) else 0) + (r[i] if i < len(r) else 0) for i in range(n)]

    def pmul(p, r):
        out = [Fr(0)] * (len(p) + len(r) - 1)
        for i, x in enumerate(p):
            for j, y in enumerate(r):
                out[i + j] += x * y
        return out
    z = [Fr(-1), Fr(2)]                      # 2s - 1
    T = [[Fr(1)], z]
    for j in range(2, 8):
        T.append(padd(pmul([Fr(0), Fr(2)], pmul(z, T[-1]))[0:0] or pmul([Fr(2)], pmul(z, T[-1])),
                      [-x for x in T[-2]]))
    S = [Fr(0)]
    for qj, Tj in zip(q, T):
        S = padd(S, [qj * x for x in Tj])
    s1ms2 = pmul([Fr(0), Fr(1)], pmul([Fr(1), Fr(-1)], [Fr(1), Fr(-1)]))    # s(1-s)^2
    P = padd([Fr(0), Fr(2), Fr(-1)], pmul(s1ms2, S))                        # 2s - s^2 + ...
    I = [Fr(0)] + [c / (i + 1) for i, c in enumerate(P)]                    # antiderivative

    def ev(poly, x):
        acc = Fr(0)
        for c in reversed(poly):
            acc = acc * x + c
        return acc
    assert ev(P, Fr(0)) == 0 and ev(P, Fr(1)) == 1
    I1 = ev(I, Fr(1))

    def Phi(x):                               # integral of phi over [0, x]
        if x <= b:
            return Fr(0)
        if x <= c0:
            return w * ev(I, (x - b) / w)
        return w * I1 + (x - c0)
    return a, b, c0, w, P, ev, Phi


def check_E7():
    print("E7  Lemma 2.1 on the Chen-Gu atom+gap+polynomial profile (exact rationals)")
    a, b, c0, w, P, ev, Phi = chen_gu_profile()
    mass = a + Phi(Fr(1)) / a
    lam = Fr(9999999984699, 10 ** 13)        # floor gamma' claimed in Sec. 7.1 of paper 1
    print("    raw mass M0 = %.15f ; M0^2/gamma' = %.12f (paper: 2.436777913345...)"
          % (float(mass), float(mass * mass / lam)))
    for k, t in [(200, 10), (600, 30), (1500, 50)]:
        n = k + t
        binmass = [(Phi(Fr(j + 1, k)) - Phi(Fr(j, k))) / a for j in range(k)] + [Fr(0)]
        binmass[0] += a
        den = 1
        for x in binmass:
            den = den * x.denominator // math.gcd(den, x.denominator)
        ib = [int(x * den) for x in binmass]
        W = [0] * n
        run = 0
        for i in range(n):                    # W_i = sum of bins i-t+1 .. i
            run += ib[i] if i <= k else 0
            if i - t >= 0:
                run -= ib[i - t]
            W[i] = run
        assert sum(W) == t * sum(ib) and sum(ib) == int(mass * den)
        worst = None
        for d in range(0, k + 2 - t):
            lhs = sum(W[i] * W[i + d] for i in range(n - d))
            # lhs/den^2 >= lam t (t-1)/k   <=>   lhs * k * lam.den >= lam.num t (t-1) den^2
            assert lhs * k * lam.denominator >= lam.numerator * t * (t - 1) * den * den, (k, t, d)
            ratio = Fr(lhs * k, t * (t - 1) * den * den) / lam
            if worst is None or ratio < worst[0]:
                worst = (ratio, d)
        print("    k=%4d t=%2d n=%4d: inequality holds for all %d rows d<=k+1-t ; min LHS/RHS=%.6f "
              "at d=%d (lag %.4f)" % (k, t, n, k + 2 - t, float(worst[0]), worst[1], worst[1] / k))


# ---------------------------------------------------------------- E8
def check_E8():
    print("E8  Parameters forced by the proof of Theorem 1.1 (log10 scale)")
    M2 = 2.4367766378
    M = math.sqrt(M2)
    for target, label in [(3.0, "beat Wichmann (cost < 3)"), (M2 + 1e-3, "cost < M^2 + 1e-3")]:
        eps = target - M2
        lo, hi = 0.0, 1.0
        for _ in range(200):
            mid = (lo + hi) / 2
            if (M + mid + 6 * math.sqrt(7 * mid)) ** 2 < M2 + eps:
                lo = mid
            else:
                hi = mid
        s0 = lo
        D = math.floor(max(2, 2 / s0)) + 1
        K = (M + s0) / s0
        R = 48 * D ** 8 * M2 + 4 * D ** 7 * M ** 3
        qmin = 2 + 2 * D * D + D * M + K * R / s0 + 5 / s0
        log_n = 2 * math.log10(D) + 3 * math.log10(qmin)
        # dimension of G is 2h+1 with h=|J|+1 ~ n(1-2s0); each coordinate multiplies the
        # span by at least 2q, so log10 N >= (2h+1) log10(2q)
        loglogN = log_n + math.log10(2 * (1 - 2 * s0)) + math.log10(math.log10(2 * qmin))
        print("    %-28s s0=%.3e D=%d q>%.2e n=D^2 q^3~1e%.0f  dim G~2n  => log10 log10 N >= %.0f"
              % (label, s0, D, qmin, log_n, loglogN))


# ---------------------------------------------------------------- E9
def all_spans_ruler(seed, N):
    """Theorem 5.1, 'Extension to every large span': from a complete seed of span s build a
    complete ruler of span exactly N (digit product v*seed + P, then tail repair)."""
    s = seed[-1]
    u = max(p for p in range(2, int(math.isqrt((N + 1) // (s + 1))) + 3)
            if is_prime(p) and (s + 1) * p * (p - 1) <= N + 1)
    P, v = cyclic_digits(u)
    A = {v * b + p for b in seed for p in P}
    J = N - s * v
    if J > 0:
        c = math.isqrt(J - 1) + 1                 # ceil(sqrt(J))
        A |= set(range(c))
        z = s * v + c
        while z < N:
            A.add(z)
            z += c
        A.add(N)
    return sorted(A), u, v, J, len(P)


def check_E9():
    print("E9  Theorem 5.1 (every span N): digit product of a seed plus tail repair, exact")
    wich = [0, 1, 2, 3, 7, 14, 21, 28, 43, 58, 73, 88, 96, 104, 112, 120, 121, 122, 123]
    assert is_complete(wich, 123)
    for seed in ([0, 1, 4, 6], wich):
        s, k = seed[-1], len(seed)
        for N in (10 ** 4 + 7, 123456, 10 ** 6 + 3):
            A, u, v, J, lp = all_spans_ruler(seed, N)
            assert is_complete(A, N) and A[0] == 0 and A[-1] == N
            assert len(A) <= k * lp + 2 * math.sqrt(J) + 2
            print("    seed span %3d (%2d marks), N=%8d: prime u=%4d, |A|=%5d complete; |A|^2/N=%.3f ; "
                  "limit bound (k+2)^2/(s+1)=%.3f" % (s, k, N, u, len(A), len(A) ** 2 / N,
                                                    (k + 2) ** 2 / (s + 1)))


if __name__ == "__main__":
    which = sys.argv[1:] or ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9"]
    for name in which:
        globals()["check_" + name]()
    print("ALL SELECTED CHECKS PASSED")
