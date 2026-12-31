#!/bin/bash
# Replays every saved tree of rectangle 53 with the 23 Dec verifier (integer acceptance, no LP).
P="$1"; OUT="$2"; cd "$P/programs"
ls "$P/trees" | sed 's/^tree-//; s/.json$//' | xargs -P 2 -I{} sh -c 'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B tree_piece.py "'"$P"'/cells/cell-{}.json" --verify "'"$P"'/trees/tree-{}.json" > "'"$OUT"'/treecheck-{}.log" 2>&1; echo "{} rc=$? $(tail -1 "'"$OUT"'/treecheck-{}.log")"' 
echo END
