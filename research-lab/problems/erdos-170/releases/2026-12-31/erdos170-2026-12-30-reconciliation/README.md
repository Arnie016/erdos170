# Erdős #170 · Private review package

**30 December 2026. The public comparison stands.** This investigation sharpened five local necessary conditions and found a physical obstruction for a historical relaxed witness. It did not close another rectangle or establish an exact value. The review target is the correctness and scope of these partial results.

[Proof obligations](review/OBLIGATIONS.md) · [Public sources and attribution](review/SOURCES.md) · [Local atlas](inputs/snapshot/joint/map/rectangles.csv) · [Run record](RUN.md)

## Three items to review

1. **[A conditional bound on the star probability](review/STAR.md).** Pairing each nonstar coefficient with a known share of the star recovers a loss from averaging. A real-variable Lean theorem proves the contradiction under the stated assumptions. Ten kernel arithmetic checks and a separate rational computation verify the proposed endpoint tests. All six source trees needed for these five intervals were replayed. The smallest positive numerical slack occurs at 75. No sign has been inferred from rounded decimals.
2. **[An obstruction from triangles](review/TRIANGLES.md).** Two populated distance bands force a third, under explicit separation and mass hypotheses. All 66 individually normalized candidate laws in an older 97-pair separator diagnostic fail the physical interpretation. Their role as adversaries in a relaxation remains legitimate. This does not exclude the entire rectangle, their average or any law on abstract control labels. The note includes a pair of complete span-11 rulers with identical difference counts and different triple counts.
3. **[A supported continuous comparison](review/PROFILE.md).** Two independent exact integrations agree. A tiny tightening of the December 13 floor saves about 9.57 × 10⁻³¹ in squared cost for that same measure. A rational example rules out the next tighter tested floor. An ordinary proof handles one-sided endpoints and identifies exactly which discrete transfer theorem and convergence are needed. This is not an optimality or record claim.

## Status at a glance

The restricted constant is the limit of the smallest number of marks in [0,N] covering every distance through N, divided by √N. The [Castro Puertas v2 comparison](https://hexagonmath.org/2612.03517v2) gives **2.43625 < c² < 2.436776637802093**, using an external transfer on the upper side. The [Erdős registry](https://www.erdosproblems.com/170) still lists the problem as open. Two public effective-series proposals deserve separate assessment.

For the private trial only, the latest disjoint counts are **15 passing trees + 6 cuts + 1 earlier subdivision = 22 of 182 accounted for**. Of the 160 IDs remaining, 128 need windows and 32 need branches. Those are workflow counts. They do not measure mathematical completion. The five intervals below are within the latter 32. Their coordinate is a normalized slack probability, never the ruler constant.

| ID | Old open interval | New open interval |
|---|---|---|
| 15 | (0.101254367, 0.321055000) | (0.101258849, 0.320791577) |
| 70 | (0.077716822, 0.257770000) | (0.077717807, 0.257564469) |
| 71 | (0.082642158, 0.186008334) | (0.082675782, 0.185904534) |
| 74 | (0.091112725, 0.284314167) | (0.091113868, 0.284276244) |
| 75 | (0.077327012, 0.239315000) | (0.077327050, 0.239124487) |

**Next check to prioritize.** In 71 the independent all-group criterion is blocked immediately beyond the new endpoints by groups 2 and 0. Test whether the two moment restrictions force a strictly better weighted average. Validate candidate affine minorants on every column, including the star, before changing the interval. Any change to the disks requires all companion branches again.

## Offline verification

All commands below run from the directory containing this README. Keep assertions enabled. The numerical checks use the Python standard library. No package download, credential, solver or network is required.

~~~sh
python3 -IBS checks/integrity.py
python3 -IBS checks/bands.py inputs/snapshot/joint
python3 -IBS checks/laws.py
python3 -IBS checks/earlier.py
python3 -IBS checks/pair_triple.py
python3 -IBS checks/finite.py
python3 -IBS checks/profiles.py
python3 -IBS checks/intersections.py
~~~

The long replay used the original read-only inputs. The copied subset supports the same invocation with the paths below. The whole-set manifest in the snapshot identifies the old source tree. Use the package-level SHA256SUMS file to validate this subset. One worker was used. The recorded six-tree pass took about 464 seconds.

~~~sh
root="$PWD"
r="$root/inputs/snapshot"
v="$r/2026-12-23-erdos170-weekly/data/hexagon-2612.03517v2"
(cd "$r/joint" && python3 -IBS "$root/checks/replay_trees.py" "$r" "$v" 71 15 70 74 75)
~~~

The [saved log](logs/trees.log) shows the time, ID, whether 59 thousandths were extracted, and then the branch information. Each all-ones line gives the lower flag, exact minimum excess, mark, lag, number of comparisons and bit bound. Each complete-tree line reports the number of windows, sign words covered, companion affine count, queries and peak process RSS. The short integrity check reads receipts. It does not rerun the mathematics.

### Lean

Use an already installed Lean 4.31.0 and matching Mathlib. The two literal files use only Lean's prelude. The real-variable files require Mathlib. The wrapper uses the preexisting local comparator and its already-built dependencies. It makes no network requests. Set COMPARATOR and LEAN431 if the local layout differs. The tagged and port imports additionally need their respective compiled libraries. Direct Lean in an already prepared equivalent environment also works.

~~~sh
bash checks/lean.sh source -M3072 lean/Verified.lean
bash checks/lean.sh source -M2350 lean/Distances.lean
bash checks/lean.sh source -M1400 lean/LawNumbers.lean
bash checks/lean.sh source -M1024 lean/Rulers11.lean
bash checks/lean.sh source lean/Tagged.lean
bash checks/lean.sh port lean/Port.lean
~~~

[Real and integer checks](logs/lean-verified.log) · [Geometry](logs/lean-distances.log) · [Law numbers](logs/lean-numbers.log) · [Example](logs/lean-rulers.log) · [Tagged theorem](logs/lean-tag.log) · [Arnav's port](logs/lean-port.log)

The broader provenance checks in checks/status.py and checks/history.py additionally need the original local sibling projects and historical logs. From the original v2 source root, the public checks are python3 -IBS anc/quick.py and python3 -IBS anc/verify.py --part 53 182. The Dec 26 audit used replay.py --quick. Links to those sibling projects are local references, outside this small package. No recipient list, outreach draft or email archive is included in the review ZIP.
