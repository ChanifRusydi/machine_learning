#!/usr/bin/env bash
# Download the model weights from the GitHub Release and verify their SHA-256.
# Usage (from anywhere):  ./scripts/get_models.sh [--force]
#   --force  re-download even if a file with the right checksum already exists
#
# Works on the Jetson (Linux, sha256sum) and macOS (shasum). Needs only curl.
set -euo pipefail

REPO="ChanifRusydi/machine_learning"
TAG="models-v2"
BASE="https://github.com/${REPO}/releases/download/${TAG}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FORCE="${1:-}"

# sha256  asset-name  destination(s) relative to repo root
MODELS=(
  "0d33efb66b9af136807aec12c78e9b9ecbac5e6369743a31c6ab313b1de20609 best_yolov8.pt best_yolov8.pt,streamlit_app/best_yolov8.pt"
  "776b27cbe7901f5600147bc3400fdf625e8dd11fb24674244b891c212e49f6f4 exp100.pt exp100.pt"
  "b67eb17939a65bccd964d3f44a719e3faf9954a8ddc4c1bf3a6c29ff639b825a updated-model_yolov8.pt updated-model_yolov8.pt"
  "31e20dde3def09e2cf938c7be6fe23d9150bbbe503982af13345706515f2ef95 yolov8n.pt yolov8n.pt"
  "d1ac3c74eb96a3eec77949c0f37a06bc272756606ff011d9353f7abff4e0c71d yolov7.pt yolov7.pt"
)

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
  else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

for entry in "${MODELS[@]}"; do
  read -r sum asset dests <<<"$entry"
  IFS=',' read -r -a targets <<<"$dests"
  first="${ROOT}/${targets[0]}"

  if [[ "$FORCE" != "--force" && -f "$first" && "$(sha256 "$first")" == "$sum" ]]; then
    echo "ok        ${targets[0]}"
  else
    echo "download  ${asset}"
    tmp="${first}.part"
    curl -fL --retry 3 --progress-bar -o "$tmp" "${BASE}/${asset}"
    got="$(sha256 "$tmp")"
    if [[ "$got" != "$sum" ]]; then
      rm -f "$tmp"
      echo "ERROR: checksum mismatch for ${asset} (got ${got})" >&2
      exit 1
    fi
    mv "$tmp" "$first"
  fi

  # extra copies (e.g. streamlit_app/best_yolov8.pt)
  for t in "${targets[@]:1}"; do
    if [[ ! -f "${ROOT}/${t}" || "$(sha256 "${ROOT}/${t}")" != "$sum" ]]; then
      cp "$first" "${ROOT}/${t}"; echo "copy      ${t}"
    else
      echo "ok        ${t}"
    fi
  done
done
echo "All models present and verified."
