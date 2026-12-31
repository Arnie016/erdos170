#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
for name in windows separate feasible feasibleB separateB free sides projection near-windows near-separate near-B cross bernstein stability aux pair row C weighted
do
  bash inputs/guard.sh node --max-old-space-size=80 checks/replay.cjs "$name"
done
