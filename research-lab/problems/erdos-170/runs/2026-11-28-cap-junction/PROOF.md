# A cap–junction edit that misses exactly r+6 distances

For every integer $r\ge5$, the canonical Wichmann ruler $W(r,2r)$ has a cap–junction edit that misses exactly $r+6$ distances in its original interval. Delete the last mark $r$ of the left cap and the first middle junction $L$. Insert $z=5r+3$. This construction misses one more distance than the known two-junction construction for every such radius. It gives a concrete upper bound for the best cap–junction edit. Whether some other cap–junction edit does better at a larger radius remains open.

## The missing distances

Set $a=2r+1$, $b=2r+2$, $q=4r+3$, $L=(r+1)a$, $T=2rq$, $R=L+T$, $H=(3r+1)q$ and $N=H+r$. The full list is

$$
\{L\}\ \cup\ \{T+kb: 0\le k\le r+1\}\ \cup\
\{T+rb+1,\ T+(r+1)b+1,\ H-r\}.
$$

The insertion is fresh because $2a<5r+3<3a$, consecutive marks in the left progression for $r\ge5$. Both deleted coordinates were present, and all remaining marks and the insertion lie in $[0,N]$. For $r=5$, deletion of 5 and 66 followed by insertion of 28 leaves precisely 66, 230, 242, 254, 266, 278, 290, 291, 302, 303 and 363 missing.

## Encoding all radii at once

Write a doubled coordinate as $2x=uq+v$. Allow the mark remainder $v$ to be negative. The edited set consists exactly of the following six blocks.

| Marks $x$ | Index range | $u$ | $v$ |
| --- | --- | --- | --- |
| Left cap $i$ | $0\le i<r$ | $0$ | $2i$ |
| Left outer progression $ia$ | $1\le i\le r$ | $i$ | $-i$ |
| Middle $L+jq$ | $1\le j\le 2r$ | $r+1+2j$ | $-r-1$ |
| Right outer progression $R+ib$ | $1\le i\le r$ | $5r+1+i$ | $i-r-1$ |
| Right cap $H+i$ | $0\le i\le r$ | $6r+2$ | $2i$ |
| New mark $5r+3$ | one mark | $2$ | $2r$ |

These are identities from $2a=q-1$ and $2b=q+1$. Every raw remainder lies in $[-r-1,2r]$. For two marks, their raw remainder difference therefore lies strictly between $-q$ and $q$. Canonicalize a distance $d$ as $2d=pq+s$ with $0\le s<q$. Subtract the two raw pairs directly when their remainder difference is nonnegative. Otherwise subtract one from the quotient difference and add $q$ to the remainder difference. This uses only linear constraints on the indices, $p,s,r$.

Since $q$ is odd, $p+s$ must be even. The range $1\le d\le N$ becomes $p\ge0$, $p+s>0$, and either $p<6r+2$ or $p=6r+2$ with $s\le2r$. These conditions and the canonical remainder bounds describe every distance to test exactly once.

## Checking equality of the two sets

For each of the 36 ordered pairs of mark blocks, form the relation above with existentially quantified indices. Take the union of the representable distances and subtract it from the domain. The exact integer-set verifier checks that the result and the following five rows have empty differences in **both** directions. The variable $r$ is free over all integers $r\ge5$ throughout the calculation. There is no upper cutoff. [Integer-set checker](cap_junction.cpp)

| Missing distance | Canonical pair $(p,s)$ |
| --- | --- |
| $L$ | $(r,3r+2)$ |
| $T+kb$ for $0\le k\le r+1$ | $(4r+k,k)$ |
| $T+rb+1$ | $(5r,r+2)$ |
| $T+(r+1)b+1$ | $(5r+1,r+3)$ |
| $H-r$ | $(6r+1,2r+3)$ |

These rows are disjoint. The progression uses different first coordinates for different $k$. The two adjoining singletons have remainder two larger than the progression at the same first coordinate. The first and last rows have first coordinates strictly outside its range. Their combined size is $1+(r+2)+1+1+1=r+6$.

Lean independently checks that no difference of the doubled mark coordinates equals a listed hole, including the normalization of a negative raw remainder. For the converse, that every other distance is represented, the universal checker uses exact integer projection and set difference in libisl. An independent Python checker builds marks from the gap sequence and compares actual missing-distance sets with the formula on finite instances. Literature priority is unassessed. [Integer Set Library](https://libisl.sourceforge.io/)

## Reproduce

On macOS with Homebrew's `isl` package installed, or Linux with its `libisl-dev` package, run these commands in this directory. The reference calculation used libisl 0.27.

```sh
out=$(mktemp -d)
c++ -std=c++17 -O2 cap_junction.cpp $(pkg-config --cflags --libs isl) -o "$out/check"
"$out/check"
python3 -B check_witness.py
```

The checker also deletes a genuine hole and adds the covered unit distance to the proposed answer. It requires both damaged sets to fail equality.

The [Lean source](../../../../lean/OpenMath/CapJunction.lean) uses the lab’s Lean 4.19.0 pin. From the repository root, run `cd research-lab/lean`, then `lake build --wfail` and `python3 -B audit_axioms.py` to reproduce its theorem-specific dependency checks.
