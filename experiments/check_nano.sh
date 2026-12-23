#!/bin/bash
# Shows what is installed on a borrowed Jetson Nano. Only reads; the one file
# it writes is ~/nano_check.txt.   Usage: bash check_nano.sh
{
  echo "== Device"
  tr -d '\0' < /proc/device-tree/model 2>/dev/null; echo
  head -1 /etc/nv_tegra_release 2>/dev/null
  grep PRETTY_NAME /etc/os-release
  free -m | head -3
  df -h / | tail -1

  echo "== Power modes"
  grep "POWER_MODEL ID" /etc/nvpmodel.conf 2>/dev/null
  cat /var/lib/nvpmodel/status 2>/dev/null

  echo "== Python versions and packages"
  for py in /usr/bin/python3 /usr/bin/python3.8 /usr/local/bin/python3 \
            "$HOME"/*/bin/python "$HOME"/.venvs/*/bin/python \
            "$HOME"/*/envs/*/bin/python; do
    [ -x "$py" ] || continue
    echo "-- $py"
    "$py" - <<'PYEOF'
import importlib
import sys
print("python", sys.version.split()[0])
for name in ("numpy", "cv2", "torch", "ultralytics", "streamlit"):
    try:
        print(name, getattr(importlib.import_module(name), "__version__", "?"))
    except Exception as e:
        print(name, "-", type(e).__name__)
try:
    import torch
    print("GPU usable:", torch.cuda.is_available())
except Exception:
    pass
PYEOF
  done

  echo "== Old project files"
  find / -xdev \( -name "image_stitching*.py" -o -name "best_yolov8.pt" \
       -o -name "logfile*.txt" -o -name "*stitch*.csv" -o -name "*stitch*.log" \
       -o -name "2023-0*.mp4" \) -printf "%TY-%Tm-%Td %s %p\n" 2>/dev/null | head -200

  echo "== Cameras"
  ls -l /dev/video* 2>/dev/null || echo "none connected"
} 2>&1 | tee "$HOME/nano_check.txt"
echo
echo "Saved as $HOME/nano_check.txt"
