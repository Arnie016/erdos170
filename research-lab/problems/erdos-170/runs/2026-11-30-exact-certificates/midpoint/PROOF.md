# Exact midpoint–outer witness in W(r,2r)

**Statement.** For each integer r ≥ 2 set a=2r+1, b=a+1, q=a+b, L=(r+1)a, C_j=L+jq for 0≤j≤2r, R=C_(2r), H=R+(r+1)b and N=H+r. Use these definitions rather than the ambiguous R−q shorthand from the previous checkpoint. Delete M=C_r and P=R+b, insert z=M+a. The move is legal since M<z<C_(r+1), with no original mark in that gap. The missing positive distances in [1,N] are the disjoint union

- A = {rq+kb : 1≤k≤r},
- B = {P−ia : 0≤i≤r},
- C = {(2r−j)q+b : 0≤j<r}.

Their total is 3r+1. This is a construction, not a class-wide lower bound or a solution to Erdős #170.

## Proof

Use the five ordered blocks in [the pinned collision table](https://github.com/Arnie016/erdos170/blob/ebfac46e506202a266718b766335aab4013b630c/research-lab/problems/erdos-170/runs/2026-11-28-mixed-repair/PROOF.md#justification-of-the-collision-table), also available in the adjacent Nov 28 mixed-repair run. Completeness and table saturation imply that an injective pair type with no incident link at a length represents it uniquely.

Before insertion, there are four additional sets of missing distances:

- D1 = {M−x : 0≤x≤r},
- D2 = {M−ia : 1≤i≤r},
- D3 = {H+x−M : 0≤x≤r},
- D4 = {jq+b : 1≤j<r}.

Indeed, all M-to-exterior pairs are unique by the strict-middle lemma; these supply A and D1–D3. P to the left progression is isolated type 13; P to zero has type 03 at H−rb, in neither H−I nor H−T (I lies above rb and T below). These give B. P to C_j for j<2r has type 23 and length (2r−j)q+b; it cannot lie among the linked short multiples of b because gcd(q,b)=1 and 1≤2r−j≤2r<b. These pairs give C and D4, with j=r already in A (the shared edge). Thus the seven sets are disjoint, by global uniqueness of the underlying, distinct edges.

All other touched lengths survive. M-to-middle differences dq for d<r use C_0,C_d, and rq uses C_1,C_(r+1). P to the nonzero left cap survives by 03–24. P to R gives b via 34; P to R+kb for 2≤k≤r gives (k−1)b via 34, using H−(k−1)b and H; the former cannot be P=H−rb because k−1<r. P to H gives rb via 23, using R and the surviving R+rb. P to H+x for 1≤x≤r gives rb+x via 02. For b via 34, H−b is different from P since r≥2. This exhausts affected edges.

Now H−2M=r+1, so z to the left cap produces D3 and z to the right cap produces D1. To the left progression z produces M and M−ia for 1≤i<r; to C_0 it gives M−ra, finishing D2. To C_(r+t), 1≤t≤r, it gives (t−1)q+b, recovering D4 plus the already-present b. For 1≤j<r, the distance to C_j is (r−j)q+a<rq, below all of A, B, C. The remaining right-progression marks R+kb, 2≤k≤r, give rq+kb−a. These values are not in A (offset 1 modulo b), are below min B=2rq+q, and are not in C (equality modulo q would require q | kb, impossible as gcd(q,b)=1 and k<q). Thus A, B and C remain missing and nothing else does.

## Evidence and scope

The independent Dreamer literal gap-and-pair comparison matched the complete pre/post sets at each r=2 through 150. Parent audited the proof against the pinned table and did not repeat that sweep. No Lean verification or priority claim. The arbitrary deletion/insertion class lower bound of 3r+1 is still open in this work; the earlier r+6 lower bound for r≥5 and global two-junction r+5 construction retain their different meanings.
