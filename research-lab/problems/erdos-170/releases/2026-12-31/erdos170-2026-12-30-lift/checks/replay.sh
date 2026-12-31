#!/bin/bash
# Read-only replay. Run one mode at a time in the extracted folder.
set -eu
cd "$(dirname "$0")/.."
guard() {
  test "$(df -Pk . | tail -n 1 | awk '{print $4}')" -gt 16000000 || { echo 'Hold for reserve'; exit 1; }
  if command -v memory_pressure >/dev/null 2>&1; then
    free=$(memory_pressure -Q | tail -n 1 | sed -E 's/[^0-9]//g')
    test "$free" -gt 20 || { echo 'Hold for available memory'; exit 1; }
  fi
}
guard
case "${1:-short}" in
 short)
   test -f results/H.txt
   for name in extract lift examples71 separation71 bridge71 verify71 second71 obstruction71 diffuse71; do
     guard
     python3 -IBS "checks/$name.py"
   done ;;
 trees)
   root="$PWD"
r="$root/inputs/snapshot"
v="$r/2026-12-23-erdos170-weekly/data/hexagon-2612.03517v2"
(cd "$r/joint" && python3 -IBS "$root/checks/replay_trees.py" "$r" "$v" 71) ;;
 lean)
   for file in inputs/Distances.lean inputs/Verified.lean lean/Lift.lean lean/Case71.lean lean/Subdivision.lean lean/Critical.lean lean/Moment.lean lean/Diffuse.lean; do
     guard
     bash inputs/lean.sh source -M2500 "$file"
   done ;;
 *) echo "Use short, trees or lean"; exit 2 ;;
esac
