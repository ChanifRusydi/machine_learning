#!/bin/bash
# Speed and power in the current power mode.   Usage: run_timing.sh [FRAMES_DIR]
# Run it once per power mode and close other programs first.
source "$(dirname "$0")/env.sh"
need_python
FRAMES="${1:-$HOME/dashcam_frames}"
if ! ls "$FRAMES"/*_left.jpg > /dev/null 2>&1; then
  echo "No frames in '$FRAMES'. Unpack dashcam_frames.tar.gz there first."; exit 1
fi
mkdir -p "$HERE/results"
# The Jetson Nano has only 4 GB of memory: use 40 frame pairs instead of 120.
PER_PAIR=6
[ "$(awk '/MemTotal/ {print int($2 / 1e6)}' /proc/meminfo 2>/dev/null || echo 8)" -ge 6 ] || PER_PAIR=2

echo "== Self-test"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
"$PY" "$HERE/speed.py" "$FRAMES" --per-pair "$PER_PAIR" --seconds 0.5 --out "$TMP" > "$TMP/log" 2>&1 || {
  tail -30 "$TMP/log"; echo "Self-test failed. Send me the lines above."; exit 1; }

echo "== Measuring"
"$PY" "$HERE/speed.py" "$FRAMES" --per-pair "$PER_PAIR" 2>&1 | tee -a "$HERE/results/speed.log"
pack
