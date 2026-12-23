#!/bin/bash
# Quality tests on all recordings (any computer; the results do not depend on
# the device).   Usage: run_all.sh [VIDEO_DIR]
# Can be stopped with Ctrl+C; the next start continues where it stopped.
source "$(dirname "$0")/env.sh"
need_python
need_videos "${1:-}"

echo "== Self-test on one recording"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
"$PY" "$HERE/quality.py" "$VIDEOS" --only 201557 --frames 3 --out "$TMP/quality"
[ -s "$TMP/quality/201557.json" ] || { echo "Self-test failed."; exit 1; }

echo "== All recordings"
mkdir -p "$HERE/results"
"$PY" "$HERE/quality.py" "$VIDEOS" 2>&1 | tee -a "$HERE/results/quality.log"
pack
