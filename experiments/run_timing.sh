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

echo "== Self-test"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
"$PY" "$HERE/speed.py" "$FRAMES" --seconds 0.5 --out "$TMP" > "$TMP/log" 2>&1 || {
  tail -30 "$TMP/log"; echo "Self-test failed. Send me the lines above."; exit 1; }

echo "== Measuring"
"$PY" "$HERE/speed.py" "$FRAMES" 2>&1 | tee -a "$HERE/results/speed.log"
pack
