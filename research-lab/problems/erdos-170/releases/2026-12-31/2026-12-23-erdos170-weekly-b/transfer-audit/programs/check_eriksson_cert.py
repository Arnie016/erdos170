#!/usr/bin/env python3
"""Independent exact check (my own code) of the nu=2000 integer certificate used in
Eriksson's Theorems 1.4/1.5.  Reads the JSON data file of the repository as DATA only.

Claim checked:  for all 0 <= i < nu and e in {0,1}
     nu * ( sum_a B_a * B_{a+i+e} + L * B_i ) >= Q^2          (C_+(b,b)(i,e) >= 1, b_R = 0)
and  (L + sum B)^2 / Q^2 = 24374156320573504 / 10^16 < 39/16.

usage: check_eriksson_cert.py <path to cert_autocorr_nu2000.json>
"""
import json
import sys
from fractions import Fraction as Fr

data = json.load(open(sys.argv[1], encoding="utf-8"))
print("top-level keys:", sorted(data.keys()))


def find(*names):
    for n in names:
        if n in data:
            return data[n]
    raise KeyError(names)


nu = int(find("nu", "NU"))
Q = int(find("Q", "Q_DEN", "q_den", "denominator"))
L = int(find("L_int", "L_INT", "bL_int", "L"))
B = [int(x) for x in find("B_int", "B", "bins", "B_all")]
if len(B) != nu:                       # some files store only the nonzero tail
    z0 = int(find("Z0", "z0", "leading_zeros"))
    B = [0] * z0 + B
assert len(B) == nu, (len(B), nu)
R = int(data.get("R_int", data.get("R_INT", 0)))
assert R == 0
worst = None
for i in range(nu):
    for e in (0, 1):
        s = i + e
        corr = sum(B[a] * B[a + s] for a in range(nu - s)) if s < nu else 0
        val = nu * (corr + L * B[i])
        assert val >= Q * Q, (i, e, val)
        ratio = Fr(val, Q * Q)
        if worst is None or ratio < worst[0]:
            worst = (ratio, i, e)
mass = L + sum(B)
print("nu=%d Q=%d L_int=%d sum(B)=%d leading zero bins=%d" % (nu, Q, L, sum(B), next(i for i, x in enumerate(B) if x)))
print("all %d inequalities C_+(b,b)(i,e) >= 1 hold exactly; minimum C_+ = %.12f at (i,e)=(%d,%d)"
      % (2 * nu, float(worst[0]), worst[1], worst[2]))
print("mass = %d/%d ; mass^2 = %s = %.16f ; < 39/16: %s"
      % (mass, Q, Fr(mass * mass, Q * Q), mass * mass / Q / Q, Fr(mass * mass, Q * Q) < Fr(39, 16)))
assert Fr(mass * mass, Q * Q) == Fr(24374156320573504, 10 ** 16)
