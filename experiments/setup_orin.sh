#!/bin/bash
# One-time setup on the Jetson Orin Nano Super (JetPack 7.2). Uses its own
# conda environment, or a venv when conda is not installed.
source "$(dirname "$0")/env.sh"

echo "== Device"
tr -d '\0' < /proc/device-tree/model 2>/dev/null || true; echo
head -1 /etc/nv_tegra_release 2>/dev/null || echo "not a Jetson?"
grep "POWER_MODEL ID" /etc/nvpmodel.conf 2>/dev/null || true
df -h "$HOME" | tail -1

if [ -z "$(find_python)" ]; then
  conda="$(find_conda | tail -1)"
  if [ -n "$conda" ]; then
    echo "== Creating conda environment $ENV_NAME"
    "$conda" create -y -n "$ENV_NAME" python=3.12 pip
  else
    echo "== Creating virtual environment $VENV"
    python3 -m venv "$VENV" || {
      echo "Run: sudo apt install python3-venv   and then this script again."; exit 1; }
  fi
fi
need_python
echo "== Installing packages into $PY"
"$PY" -m pip install --upgrade pip
"$PY" -m pip install -r "$HERE/requirements.txt"

echo "== Model weights"
"$ROOT/scripts/get_models.sh"

echo "== Checking the GPU with a real computation"
"$PY" - <<'PYEOF'
import sys
import cv2, torch
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "| OpenCV", cv2.__version__)
if not torch.cuda.is_available():
    sys.exit("PROBLEM: PyTorch does not see the GPU. Send me this output.")
x = torch.rand(1, 3, 256, 256, device="cuda")
y = torch.nn.functional.conv2d(x, torch.ones(8, 3, 3, 3, device="cuda"))
if not torch.isfinite(y).all() or y.abs().sum() == 0:
    sys.exit("PROBLEM: the GPU returns wrong results. Send me this output.")
print("GPU OK:", torch.cuda.get_device_name(0))
PYEOF
echo "Setup finished."
