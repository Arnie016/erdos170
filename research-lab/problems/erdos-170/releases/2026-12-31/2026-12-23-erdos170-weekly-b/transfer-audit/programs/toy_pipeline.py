#!/usr/bin/env python3
"""End-to-end run of the construction of ARR-2026-3Y19VD63TP8SHBP5 (Sections 2-4) at the
SMALLEST parameters at which every stage is non-empty, plus a Wichmann calibration of the
exact verifier.  Own code, standard library only.  Purpose: test the plumbing
(containment in [0,N], 0 and N marks, EVERY distance measured), not the asymptotic cost:
the cost guarantee of Theorem 1.1 needs parameters that cannot be instantiated
(see lemma_checks.py E8).

Stages: measure -> window masses (Lemma 2.1) -> sample (Lemma 2.2, here all positive-weight
sites) -> q+1 disjoint pairs in one row -> fibres over F_2 (Lemma 3.1) -> fold the 2h+1
cyclic coordinates (common-carry digits) -> scalar seed -> completing exceptional bands.
"""
import math
import random
import sys
import time
from fractions import Fraction as Fr

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import lemma_checks as lc   # my own module in the same directory

random.seed(1701)


def wichmann(r, s):
    gaps = [1] * r + [r + 1] + [2 * r + 1] * r + [4 * r + 3] * s + [2 * r + 2] * (r + 1) + [1] * r
    A = [0]
    for g in gaps:
        A.append(A[-1] + g)
    return A, A[-1]


def calibrate():
    print("Calibration of the exact bitset verifier on Wichmann rulers W(r, 2r+1):")
    for r in (29, 91, 289):
        A, N = wichmann(r, 2 * r + 1)
        ok = lc.is_complete(A, N)
        print("    r=%3d N=%8d |A|=%5d complete=%s |A|^2/N=%.4f" % (r, N, len(A), ok, len(A) ** 2 / N))
        assert ok


def pipeline():
    q = 2
    # --- measure: delta_0 + delta_1 + Lebesgue (feasible, M = 3); k = 4, t = 2, n = 6
    k, t = 4, 2
    n = k + t
    w, mass = lc.window_weights_piecewise(k, t, [(Fr(0), Fr(1)), (Fr(1), Fr(1))], [(Fr(0), Fr(1), 1)])
    B = [i for i in range(n) if w[i] > 0]              # p_i = 1 on the support (toy)
    J = [1]
    matching = {1: [(0, 1), (2, 3), (4, 5)]}            # q + 1 = 3 disjoint pairs at distance 1
    assert all(b in B and b2 in B for b, b2 in matching[1])
    h = len(J) + 1
    dimV = 2 * h + 1
    # --- Lemma 3.1: spaces U_b, random T, fibres
    coord = {}

    def new(key):
        coord[key] = len(coord)
        return coord[key]
    lines = [(1, u) for u in range(q)] + [(0, 1)]
    basisU = {b: [] for b in B}
    for d in J:
        e1, e2 = new(("E", d, 1)), new(("E", d, 2))
        used = set()
        for (b, b2), (x, y) in zip(matching[d], lines):
            vec = {e1: x, e2: y}
            basisU[b].append(vec)
            basisU[b2].append(vec)
            used.update((b, b2))
        for b in B:
            if b not in used:
                basisU[b].append({new(("priv", d, b)): 1})
    for b in B:
        basisU[b].append({new(("p1", b)): 1})
        basisU[b].append({new(("p2", b)): 1})
    best = None
    for _ in range(200):                                # pick the map with the smallest loss
        T = [[random.randrange(q) for _ in range(len(coord))] for _ in range(dimV)]
        fibre = {}
        for b in B:
            img = [[sum(T[r][c] * val for c, val in v.items()) % q for r in range(dimV)]
                   for v in basisU[b]]
            if lc.rank_mod(img, q)[0] == h + 1:
                fibre[b] = lc.span_elements(lc.nullspace_mod(img, q, dimV), q, dimV)
        marks = {(b, f) for b in fibre for f in fibre[b]}
        cov = {(x[0] - y[0], tuple((a - c) % q for a, c in zip(x[1], y[1])))
               for x in marks for y in marks if x[0] >= y[0]}
        loss = 1 - len(cov) / (n * q ** dimV)
        if best is None or loss < best[0]:
            best = (loss, marks, cov)
    loss, marks, cov = best
    G = q ** dimV
    print("Cylinder in [%d] x F_%d^%d: marks=%d  mass s=%.4f (|B|/sqrt(nq)=%.4f)  loss e=%.4f"
          % (n, q, dimV, len(marks), len(marks) / math.sqrt(n * G), len(B) / math.sqrt(n * q), loss))
    row1 = sum(1 for (d, g) in cov if d == 1) / G
    print("    row d=1 (the matched row): covered fraction %.4f of F_2^%d" % (row1, dimV))
    # --- fold the dimV coordinates one at a time with digits P = {0,1} at period v = 2
    # (for v=2, P={0,1}: r=0 has common carry 0, r=1 has common carry 1; no bad residues)
    v, P, carry = 2, (0, 1), {0: 0, 1: 1}
    for r in range(v):
        for a in (0, 1):
            assert r + a - v * carry[r] in {x - y for x in P for y in P}
    cur = {(i, g) for (i, g) in marks}                   # (height, tuple of remaining coords)
    cur_n = n
    predicted = set(cov)                                  # targets guaranteed measured
    for step in range(dimV):
        h0 = q
        newmarks = {(h0 * (v * i + p) + g[-1], g[:-1]) for (i, g) in cur for p in P}
        newpred = set()
        for (jc, g) in predicted:                         # old target (j + c, g', b)
            b = g[-1]
            for r in range(v):
                j = jc - carry[r]
                if 0 <= j < cur_n - 1:
                    newpred.add((h0 * (v * j + r) + b, g[:-1]))
        cur, predicted, cur_n = newmarks, newpred, cur_n * v * h0
    Sp = sorted(i for (i, g) in cur)
    assert len(Sp) == len(set(Sp)) and Sp[-1] < cur_n
    mask = sum(1 << x for x in Sp)
    diffs = 0
    for x in Sp:
        diffs |= mask >> x
    measured = {j for j in range(cur_n) if (diffs >> j) & 1}
    pred_heights = {H for (H, g) in predicted}
    assert pred_heights <= measured, "a target promised by the fold lemma is not measured"
    e1 = 1 - len(measured) / cur_n
    print("Scalar seed after %d folds: n'=%d |S'|=%d  s'=%.4f  e'=%.4f ; all %d heights promised "
          "by the fold bookkeeping are measured (exact)" % (dimV, cur_n, len(Sp),
                                                          len(Sp) / math.sqrt(cur_n), e1,
                                                          len(pred_heights)))
    # --- completing exceptional bands with a cyclic digit set of period v > n'
    u = next(p for p in range(3, 2000) if lc.is_prime(p) and p * (p - 1) > cur_n)
    A, N, e_chk, ratio, H, l = lc.complete_ruler(Sp, cur_n, u)
    bound = ratio * len(Sp) / math.sqrt(cur_n) + 6 * math.sqrt(2 * e_chk + 1 / cur_n)
    print("Final ruler: period v=%d  N=%d  |A|=%d  bad bands H=%d  block l=%d" % (u * (u - 1), N, len(A), H, l))
    print("    |A|/sqrt(N+1)=%.4f  (4.1) bound=%.4f   |A|^2/N=%.2f   (measure mass^2 = 9)"
          % (len(A) / math.sqrt(N + 1), bound, len(A) ** 2 / N))
    assert A[0] == 0 and A[-1] == N and len(A) / math.sqrt(N + 1) <= bound + 1e-9
    t0 = time.time()
    ok = lc.is_complete(A, N)
    print("    exact bitset verification of all distances 1..N: complete=%s  (%.0f s)" % (ok, time.time() - t0))
    assert ok


if __name__ == "__main__":
    calibrate()
    pipeline()
    print("TOY PIPELINE DONE")
