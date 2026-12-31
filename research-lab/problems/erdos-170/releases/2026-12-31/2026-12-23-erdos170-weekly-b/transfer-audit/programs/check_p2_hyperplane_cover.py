#!/usr/bin/env python3
"""Exact small-instance check of Lemma 3.4 (simultaneous hyperplane cover over F_q) of
Eriksson, ARR-2026-10K61V251K9NX9NG, following the construction in the paper's proof.
Own code, standard library only; nothing from the repository is executed.

For q in {2, 3}: B, Y with two pairwise edge-disjoint matchings M_d of size q+1 (with
unmatched vertices), E = F_{q^r}.  We build D_b = im(g_b) and D'_y = im(g'_y) inside
W = X x X (X = U^D, U = E x E^B) as F_q-subspaces and check:
  (i)   D_b + D_b' = W for b != b'           (so P_b + P_b' = V for the annihilators)
  (ii)  for every edge (b,y) in M_d:  D_b cap D'_y is exactly the line F*const_d(w_o, z_o)
  (iii) the q+1 vectors const_d(w_o, z_o) of a row span a plane and are pairwise
        non-proportional, i.e. they are the q+1 lines of that plane, so every functional
        on W kills one of them, i.e. the hyperplanes P_b + R_y = (D_b cap D'_y)^perp
        of the q+1 edges of the row cover all of V = W^*.
(The paper takes the extension degree r = max(2, |B|+q+3); the proof only uses that E has
more than |B|+q+2 elements and contains theta outside F, which holds for the fields used.)
"""
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lemma_checks import rank_mod   # my own Gaussian elimination mod q


class Field:
    """F_{q^r} = F_q[x]/(poly); elements are tuples of r coefficients (low degree first)."""

    def __init__(self, q, poly):
        self.q, self.poly, self.r = q, poly, len(poly) - 1     # poly monic, low degree first
        self.zero = tuple([0] * self.r)
        self.one = tuple([1] + [0] * (self.r - 1))
        self.elems = [tuple(reversed(c)) for c in itertools.product(range(q), repeat=self.r)]

    def add(self, a, b):
        return tuple((x + y) % self.q for x, y in zip(a, b))

    def sub(self, a, b):
        return tuple((x - y) % self.q for x, y in zip(a, b))

    def smul(self, c, a):
        return tuple((c * x) % self.q for x in a)

    def mul(self, a, b):
        q, r = self.q, self.r
        prod = [0] * (2 * r - 1)
        for i, x in enumerate(a):
            if x:
                for j, y in enumerate(b):
                    prod[i + j] = (prod[i + j] + x * y) % q
        for deg in range(2 * r - 2, r - 1, -1):
            c = prod[deg]
            if c:
                for k in range(r + 1):
                    prod[deg - r + k] = (prod[deg - r + k] - c * self.poly[k]) % q
        return tuple(prod[:r])

    def inv(self, a):
        for b in self.elems:
            if self.mul(a, b) == self.one:
                return b
        raise ZeroDivisionError


def run(q, poly, nB, matchings):
    E = Field(q, poly)
    r = E.r
    # irreducibility sanity: every nonzero element invertible
    assert all(any(E.mul(a, b) == E.one for b in E.elems) for a in E.elems if a != E.zero)
    B = list(range(nB))
    D = list(range(len(matchings)))
    theta = tuple([0, 1] + [0] * (r - 2))                      # x, not in F_q
    emb = lambda c: tuple([c % q] + [0] * (r - 1))
    labels = ["inf"] + list(range(q))
    wz = {"inf": (E.one, E.zero)}
    for t in range(q):
        wz[t] = (E.add(theta, emb(t)), E.one)
    slope = {o: E.mul(wz[o][1], E.inv(wz[o][0])) for o in labels}
    assert len(set(slope.values())) == q + 1
    spare = [x for x in E.elems if x not in slope.values()]
    lam_res = spare[0]
    spare = spare[1:]
    assert len(spare) > nB
    lam, edge_label, partner = {}, {}, {}
    for d in D:
        assert len(matchings[d]) == q + 1
        used_b, used_y = set(), set()
        for (b, y), o in zip(matchings[d], labels):
            assert b not in used_b and y not in used_y
            used_b.add(b)
            used_y.add(y)
            lam[(d, b)] = slope[o]
            edge_label[(d, b, y)] = o
            partner[(d, y)] = b
        free = iter(spare)
        for b in B:
            if b not in used_b:
                lam[(d, b)] = next(free)
        assert len({lam[(d, b)] for b in B}) == nB and lam_res not in {lam[(d, b)] for b in B}
    # edge-disjointness across rows
    alle = [e for d in D for e in matchings[d]]
    assert len(alle) == len(set(alle))
    slots = ["*"] + B
    nU = len(slots)
    dimX = len(D) * nU * r

    def zeroX():
        return {(d, s): E.zero for d in D for s in slots}

    def flat(x, z):                                           # element of W = X x X as a list
        out = []
        for part in (x, z):
            for d in D:
                for s in slots:
                    out.extend(part[(d, s)])
        return out

    basisX = []
    for d in D:
        for s in slots:
            for j in range(r):
                x = zeroX()
                x[(d, s)] = tuple(1 if i == j else 0 for i in range(r))
                basisX.append(x)

    def g(b, x):
        z = {(d, s): E.mul(lam[(d, b)], x[(d, s)]) for d in D for s in slots}
        return flat(x, z)

    def functional(w):                                        # F_q-linear f with f(w) = 1
        j = next(i for i, c in enumerate(w) if c)
        c = pow(w[j], q - 2, q)
        return lambda a: (c * a[j]) % q

    def Tblock(y, d, xd):
        """T_{y,d} applied to xd = dict slot -> E ; returns (image dict, u_{y,d} dict)."""
        u = {s: E.zero for s in slots}
        if (d, y) in partner:
            b = partner[(d, y)]
            w, _ = wz[edge_label[(d, b, y)]]
            f = functional(w)
            out = {}
            acc = E.mul(lam[(d, b)], xd["*"])
            for i in B:
                acc = E.add(acc, E.sub(xd[i], xd["*"]))
            out["*"] = acc
            for i in B:
                if i == b:
                    extra = E.sub(xd["*"], E.smul(f(xd["*"]), w))
                else:
                    extra = E.mul(E.sub(lam[(d, b)], lam[(d, i)]), xd["*"])
                out[i] = E.add(E.mul(lam[(d, i)], xd[i]), extra)
            u[b] = w
        else:
            out = {s: E.mul(lam_res, xd[s]) for s in slots}
            u["*"] = E.one
        return out, u

    def gprime_basis(y):
        vecs = []
        for x in basisX:
            z = {}
            for d in D:
                img, _ = Tblock(y, d, {s: x[(d, s)] for s in slots})
                for s in slots:
                    z[(d, s)] = img[s]
            vecs.append(flat(x, z))
        z = {}
        for d in D:
            _, u = Tblock(y, d, {s: E.zero for s in slots})
            for s in slots:
                z[(d, s)] = u[s]
        vecs.append(flat(zeroX(), z))
        return vecs

    def const(d, w, z0):
        x, z = zeroX(), zeroX()
        for s in slots:
            x[(d, s)] = w
            z[(d, s)] = z0
        return flat(x, z)

    Db = {b: [g(b, x) for x in basisX] for b in B}
    Ys = sorted({y for d in D for (_, y) in matchings[d]} | {max(y for d in D for (_, y) in matchings[d]) + 1})
    Dy = {y: gprime_basis(y) for y in Ys}
    rk = lambda rows: rank_mod(rows, q)[0]
    for b in B:
        assert rk(Db[b]) == dimX
    for y in Ys:
        assert rk(Dy[y]) == dimX + 1
    for b, b2 in itertools.combinations(B, 2):                 # (i)
        assert rk(Db[b] + Db[b2]) == 2 * dimX
    for d in D:
        consts = []
        for (b, y) in matchings[d]:
            w, z0 = wz[edge_label[(d, b, y)]]
            c = const(d, w, z0)
            inter = rk(Db[b]) + rk(Dy[y]) - rk(Db[b] + Dy[y])
            assert inter == 1, (d, b, y, inter)                # (ii) exactly a line ...
            assert rk(Db[b] + [c]) == dimX and rk(Dy[y] + [c]) == dimX + 1   # ... spanned by const
            consts.append(c)
        assert rk(consts) == 2                                  # (iii) a plane ...
        for c1, c2 in itertools.combinations(consts, 2):
            assert rk([c1, c2]) == 2                            # ... pairwise non-proportional
    print("    q=%d, E=F_%d, |B|=%d, |Y|=%d, rows=%d, dim_F W=%d: (i) D_b+D_b'=W ; (ii) D_b cap D'_y = "
          "F*const_d(w,z0) for all %d edges ; (iii) the q+1 normals of each row are the q+1 lines of a "
          "plane  => hyperplane cover holds" % (q, q ** r, nB, len(Ys), len(D), 2 * dimX,
                                                sum(len(m) for m in matchings)))


if __name__ == "__main__":
    print("P2 Lemma 3.4 (simultaneous hyperplane cover), exact small instances")
    # q = 2: F_16 = F_2[x]/(x^4+x+1); B = Y = {0..3}; one unmatched vertex on each side per row
    run(2, [1, 1, 0, 0, 1], 4, [[(0, 0), (1, 1), (2, 2)], [(1, 0), (2, 3), (3, 1)]])
    # q = 3: F_27 = F_3[x]/(x^3+2x+1); B = Y = {0..4}
    run(3, [1, 2, 0, 1], 5, [[(0, 0), (1, 1), (2, 2), (3, 3)], [(1, 0), (2, 1), (3, 4), (4, 2)]])
    print("P2 LEMMA 3.4 CHECK PASSED")
