#!/bin/bash
# Speed with two real webcams in the current power mode.
# Usage: run_live.sh [CAMERA_1 CAMERA_2]     (numbers of /dev/videoN)
source "$(dirname "$0")/env.sh"
need_python
mkdir -p "$HERE/results"
"$PY" "$HERE/live.py" "${1:-0}" "${2:-1}" 2>&1 | tee -a "$HERE/results/live.log"
pack
