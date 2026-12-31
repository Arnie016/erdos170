#!/bin/bash
# Map stage A1 sample: recert.py (weekly-b, unmodified) at R=6091/2500, infl 1.02, published two-moment coefficients.
cd /home/claude/w23/programs
for r in "$@"; do HEX_R=6091/2500 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B recert.py $r 1.02 > /home/claude/w/out/logs/recert-$r.log 2>&1; echo "$r rc=$? $(grep SUMMARY /home/claude/w/out/logs/recert-$r.log)"; done; echo END
