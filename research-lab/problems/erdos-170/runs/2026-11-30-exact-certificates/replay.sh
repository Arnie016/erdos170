#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export LC_ALL=C
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
(cd lp
  python3 -B lp_audit.py
  lean +leanprover/lean4:v4.31.0 Lp480.lean > "$tmp/axioms.txt"
  diff -u lp-lean.log "$tmp/axioms.txt"
  cat "$tmp/axioms.txt"
)
c++ -std=c++17 -O2 midpoint/exact.cpp $(pkg-config --cflags --libs isl) -o "$tmp/midpoint"
"$tmp/midpoint" > "$tmp/midpoint.txt"
diff -u <(tail -n +2 midpoint/exact.log) "$tmp/midpoint.txt"
cat "$tmp/midpoint.txt"
