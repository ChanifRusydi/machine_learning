# Dual-camera experiments

Offline tests on 20 road recordings from two webcams (Bandung, 14 July 2023).
There are no hand labels: detection numbers measure consistency between the
camera images and the panorama, not accuracy.

| File | Purpose |
|---|---|
| `../streamlit_app/stitcher.py` | The stitching method (also used by the app) |
| `pairs.json` | Matching videos, time offsets, camera alignment per recording |
| `calibrate.py` | Estimates the alignments (already stored in `pairs.json`) |
| `quality.py`, `run_all.sh` | Per-frame stitching vs fixed alignment; detections |
| `affine.py` | The per-frame comparison with a consistent affine pipeline |
| `speed.py`, `run_timing.sh` | Speed and power per configuration and power mode |
| `live.py`, `run_live.sh` | The same with two real webcams, including capture |
| `summarize.py` | Writes `results/summary.md` |

## Timing on a Jetson

```bash
mkdir -p ~/dashcam_frames && tar -xzf dashcam_frames.tar.gz -C ~/dashcam_frames
./experiments/setup_orin.sh       # once
./experiments/run_timing.sh       # once per power mode
```

On an old Jetson Nano run `bash experiments/check_nano.sh` first; it lists what
is installed. `setup_orin.sh` does not work there. Use the existing Python with
`DASHCAM_PYTHON=/usr/bin/python3.8 ./experiments/run_timing.sh`.

Each run prints a table and rewrites `~/dashcam_results.tar.gz`. Power is the
board input (`VDD_IN` or `POM_5V_IN` of `tegrastats`). Frames are read before the clock
starts, so camera capture is not included. Old results are kept: every run
adds one file.

`dashcam_frames.tar.gz` is made from the videos, which are not published
because they show licence plates:

```bash
python experiments/speed.py VIDEO_DIR --save-frames DIR
tar -czf dashcam_frames.tar.gz -C DIR .
```

## Quality tests

`./experiments/run_all.sh VIDEO_DIR`. It can be stopped and started again.
