#!/bin/bash
# Run from the extracted directory. macOS preflight on each invocation.
set -euo pipefail
cd "$(dirname "$0")/.."
check_one() { bash checks/guard.sh "$@"; }
if [ -f SHA256SUMS ];then check_one shasum -a 256 -c SHA256SUMS;fi
for topic in shortlag cluster disks marks family envelope coverage profile;do
  check_one python3 -IBS "checks/$topic.py"
done
for topic in real-axis annulus2 escape comb;do
  check_one node "checks/$topic.js"
done
check_one node -e 'globalThis.suppliedRow=require("./TWO-GAPS-ROW.json"); require("./checks/twogaps.js")'
check_one node checks/homogeneous.js | cmp - TWO-GAPS-ROW.json
if [ "${1:-}" = "lean" ];then
  for topic in ShortLag Cover;do
    check_one bash inputs/lean.sh source -M2300 "lean/$topic.lean"
  done
fi
