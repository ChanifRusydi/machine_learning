# Shared settings, sourced by the other scripts.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
ENV_NAME=dashcam-paper
VENV="$HOME/.venvs/$ENV_NAME"
export PYTHONNOUSERSITE=1      # ignore packages from ~/.local

# On the Jetson Nano, OpenBLAS picks the wrong CPU type and numpy crashes with
# "illegal instruction". Power readings need root there (see PowerMeter).
if tr -d '\0' 2>/dev/null < /proc/device-tree/model | grep -q "Jetson Nano"; then
  export OPENBLAS_CORETYPE=ARMV8
  [ ! -t 0 ] || sudo -v || true
fi

find_conda() {
  command -v conda 2>/dev/null && return
  for d in miniforge3 miniconda3 anaconda3 mambaforge; do
    [ -x "$HOME/$d/bin/conda" ] && echo "$HOME/$d/bin/conda" && return
  done
  return 0
}

find_python() {
  local conda base
  conda="$(find_conda | tail -1)"
  if [ -n "$conda" ]; then
    base="$("$conda" info --base 2>/dev/null)"
    [ -x "$base/envs/$ENV_NAME/bin/python" ] && echo "$base/envs/$ENV_NAME/bin/python" && return
  fi
  [ -x "$VENV/bin/python" ] && echo "$VENV/bin/python" && return
  return 0
}

need_python() {
  # DASHCAM_PYTHON selects an existing Python, e.g. the one on the Jetson Nano.
  PY="${DASHCAM_PYTHON:-$(find_python)}"
  [ -n "$PY" ] || { echo "Run ./experiments/setup_orin.sh first."; exit 1; }
}

need_videos() {
  VIDEOS="${1:-$HOME/traffic_videos}"
  local n
  n="$(find "$VIDEOS" -maxdepth 1 -name '2023-07-14*.mp4' 2>/dev/null | wc -l)"
  [ "$n" -eq 42 ] || { echo "Expected 42 videos in '$VIDEOS', found $n."; exit 1; }
}

pack() {
  "$PY" "$HERE/summarize.py" > /dev/null
  local out="$HOME/dashcam_results.tar.gz"
  tar -czf "$out" -C "$HERE" --exclude=results/matches results
  echo
  echo "Summary:      $HERE/results/summary.md"
  echo "Send this:    $out ($(du -h "$out" | cut -f1))"
}
