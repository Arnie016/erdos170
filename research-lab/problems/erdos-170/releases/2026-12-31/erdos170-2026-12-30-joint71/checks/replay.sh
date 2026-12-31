#!/bin/bash
# For macOS, when the machine is back to normal. Run serially. No writes or installs.
set -eu
cd "$(dirname "$0")/.."
small() { bash inputs/guard.sh node --max-old-space-size=64 checks/replay.cjs "$@"; }
for id in 0 1 2 3
do
  small joint "$id"
  small mark "$id"
done
for id in 0 1
do
  for ((k=0;k<19;k++))
  do
    small band "$id" "$k"
    small bandMark "$id" "$k"
  done
done
for id in 0 1
do
  for ((k=0;k<10;k++))
  do
    bash inputs/guard.sh node --max-old-space-size=64 checks/bridge.cjs "$id" "$k"
  done
done
small X
for test in extras negative
do
  bash inputs/guard.sh node --max-old-space-size=64 "checks/$test.cjs"
done
for i in 0 1 2
do
  bash inputs/guard.sh node --max-old-space-size=64 checks/chord.cjs "$i"
done
bash inputs/guard.sh python3 -IBS checks/independent.py
