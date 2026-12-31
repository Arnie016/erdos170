#!/bin/bash
# Recreates the absolute paths the 23 Dec weekly-b programs hard-code, from inputs/sibling-bundle.tar.gz.
# Usage: bash programs/setup_paths.sh /path/to/sibling-bundle.tar.gz
set -e; B="$1"; mkdir -p /home/claude/w/runs /home/claude/w23/logs /home/claude/w23/data /home/claude/src/hexagon/v2src/anc
tar xzf "$B" -C /home/claude/w/runs
cp -r /home/claude/w/runs/2026-12-23-erdos170-weekly-b/programs /home/claude/w23/programs
cp /home/claude/w/runs/2026-12-23-erdos170-weekly/data/hexagon-2612.03517v2/anc/data.json /home/claude/src/hexagon/v2src/anc/data.json
cp "$(dirname "$0")"/reopt_rect*.py /home/claude/w23/programs/
cp "$(dirname "$0")"/../data/recert-*-6091_2500.json /home/claude/w23/logs/
cp "$(dirname "$0")"/../data/leaf*-R6091_2500-*.json /home/claude/w23/data/
sha256sum /home/claude/src/hexagon/v2src/anc/data.json   # expect 6b306a95...7257
