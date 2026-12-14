# YOLOv8n Traffic Detection + Image Stitching (Jetson Nano)

Traffic object detection with YOLOv8n (and YOLOv7 for comparison) trained on a
traffic-filtered COCO subset, combined with two-camera image stitching, deployed
on a Jetson Nano behind a Streamlit UI.

## Layout

| Path | What |
|---|---|
| `streamlit_app/` | **Deployed app** (Jetson). `streamlit_app.py` + `pages/` (Image, Video, Webcam) |
| `script.sh`, `startscript` | Jetson boot scripts. They use absolute paths `/home/jetson/machine_learning/...` — don't move them or `streamlit_app/` |
| `simple_object_detection.py`, `test_*detection*.py` | Object detection experiments |
| `image_stitching.py`, `*stitching*.py`, `test_AKAZE.py` | Image stitching (AKAZE / ORB / BRISK) |
| `gui_app.py`, `opencv_pyside.py`, `test_gui_*.py` | GUI experiments (Streamlit / PySide6 / Kivy) |
| `train_custom*.py`, `filter_coco.py`, `wandb_utils.py`, `*.yaml` | Training + COCO filtering |
| `*.ipynb` | Notebooks (YOLOv7 / YOLOv8 detection, stitching) |
| `exp*.csv` | Training results (read by `YOLOv8Detection.ipynb`) |
| `images/` | Sample / test images |
| `results/` | Charts and class-count stats |
| `paper/` | IEEE conference paper (`ieee-conference/`), MDPI drafts, templates |
| `archive/` | Patches of old stashes kept for reference |
| `package.json` | stlite/Electron desktop packaging of the Streamlit app |

Scripts and notebooks reference files by relative path from the repo root, so run them from here.

## Model weights

`*.pt` files are **intentionally tracked** in git so the Jetson can `git pull` them.

| File | Notes |
|---|---|
| `best_yolov8.pt` (= `streamlit_app/best_yolov8.pt`) | Model used by the app |
| `exp100.pt` | Also published in [release v1](https://github.com/ChanifRusydi/machine_learning/releases/tag/v1) |
| `updated-model_yolov8.pt`, `yolov8n.pt`, `yolov7.pt` | Other / pretrained weights |

Also on GCS: `https://storage.googleapis.com/coco-traffic/YOLOv8%20model/exp8_COCO_Original.pt`

## Branches

- `main` — integrated, up-to-date code (protected; changes via PR)
- `jetson_deployment` — Jetson deployment work
- `jetson_development`, `model_development` — older lines of work, kept for history

## Running on the Jetson

```bash
streamlit run streamlit_app/streamlit_app.py --server.headless true
```
