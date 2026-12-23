"""Speed of the complete pipeline with two real webcams.

    python live.py 0 1 [--seconds 40]

Unlike speed.py this includes camera capture and drawing the boxes. Fix both
cameras on one board, 30-40 degrees apart, facing a scene that is several
metres away. While it says "calibrating", turn the whole board slowly.
A video file, optionally with a start time (left.mp4@12.5), also works as a
source; it is only meant for testing this script.
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import stitching as st
from alignment import FixedStitcher
from speed import HERE, OUT, PowerMeter, power_mode, reference_cameras, shell
from stitcher import Calibrator, as_working_size


class Source:
    def __init__(self, name):
        self.name, self.start = name, 0
        if name.isdigit():
            api = cv2.CAP_V4L2 if sys.platform == "linux" else cv2.CAP_ANY
            self.cap = cv2.VideoCapture(int(name), api)
            # Two uncompressed 720p streams do not fit on one USB 2.0 bus.
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            path, _, start = name.partition("@")
            self.cap = cv2.VideoCapture(path)
            self.start = float(start or 0) * 1000
            self.cap.set(cv2.CAP_PROP_POS_MSEC, self.start)

    def grab(self):
        if self.cap.grab():
            return True
        if not self.name.isdigit():          # start a test video again
            self.cap.set(cv2.CAP_PROP_POS_MSEC, self.start)
            return self.cap.grab()
        return False


def read(sources):
    """One frame of each camera: grab all first, then decode."""
    if not all([s.grab() for s in sources]):
        raise SystemExit("A camera stopped sending images. Use two different "
                         "USB ports, or check the numbers with: ls /dev/video*")
    return [as_working_size(s.cap.retrieve()[1]) for s in sources]


def calibrate(sources, limit):
    calibrator, begin = Calibrator(), time.time()
    while time.time() - begin < limit:
        for _ in range(5):
            frames = read(sources)
        calibrator.add(*frames)
        alignment = calibrator.solve()
        print("calibrating:", calibrator.status, flush=True)
        if alignment:
            return alignment
    raise SystemExit("No reliable alignment found. Point both cameras at a "
                     "scene with more detail, further away, with more overlap.")


def draw(image, results):
    """The boxes of one or more results, as shown to the driver."""
    for r in results:
        for (x0, y0, x1, y1), c in zip(r.boxes.xyxy.cpu().numpy(),
                                       r.boxes.cls.cpu().numpy()):
            cv2.rectangle(image, (int(x0), int(y0)), (int(x1), int(y1)), (0, 200, 0), 2)
            cv2.putText(image, r.names[int(c)], (int(x0), int(y0) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)
    return image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cameras", nargs=2)
    ap.add_argument("--seconds", type=float, default=40)
    ap.add_argument("--calibration-limit", type=float, default=600)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    import torch
    import ultralytics
    from ultralytics import YOLO
    device = ("cuda" if torch.cuda.is_available() else
              "mps" if torch.backends.mps.is_available() else "cpu")
    model = YOLO(str(HERE.parent / "best_yolov8.pt"))

    def detect(image, size=640):
        r = model.predict(image, imgsz=size, device=device, verbose=False)[0]
        r.boxes.xyxy.cpu()                   # wait for the GPU
        return r

    sources = [Source(c) for c in args.cameras]
    alignment = calibrate(sources, args.calibration_limit)
    if alignment["swapped"]:
        sources.reverse()                    # now left, right
    r = np.array(alignment["R"])
    fixed = FixedStitcher(r, alignment["f"])
    cams = reference_cameras(r, alignment["f"])
    own = {"tried": 0, "aligned": 0}

    def one(frames, lap):
        result = detect(frames[0])
        lap("detect")
        return draw(frames[0], [result])

    def two(frames, lap):
        results = [detect(f) for f in frames]
        lap("detect")
        return [draw(f, [res]) for f, res in zip(frames, results)]

    def akaze(frames, lap):
        """Aligned from this pair if possible, else with the calibration."""
        state, features, matches = st.match(*frames, "AKAZE")
        own["tried"] += 1
        try:
            image = st.compose(*frames, st.estimate(
                state, features, matches, "homography"), "mean").image
            own["aligned"] += 1
        except st.StitchError:
            image = st.compose(*frames, cams, "mean").image
        lap("stitch")
        result = detect(image)
        lap("detect")
        return draw(image, [result])

    def stitched(size):
        def step(frames, lap):
            image = fixed(*frames)
            lap("stitch")
            result = detect(image, size)
            lap("detect")
            return draw(image, [result])
        return step

    configs = {"one_camera": one, "two_cameras_no_stitching": two,
               "akaze_every_pair": akaze, "new_stitching_640": stitched(640),
               "new_stitching_1280": stitched(1280)}
    meter = PowerMeter()
    t0 = time.perf_counter()
    time.sleep(5)
    out = {"device": shell("tr -d '\\0' < /proc/device-tree/model") or platform.platform(),
           "source": "live cameras" if args.cameras[0].isdigit() else "video test",
           "l4t": shell("head -1 /etc/nv_tegra_release"),
           "power_mode": power_mode(), "inference_device": device,
           "opencv": cv2.__version__, "torch": torch.__version__,
           "ultralytics": ultralytics.__version__,
           "cpu_max_khz": shell("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq"),
           "date": time.strftime("%Y-%m-%d %H:%M:%S"), "alignment": alignment,
           "idle": meter.between(t0, time.perf_counter()), "configs": {}}
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for name, step in configs.items():
        use = sources[:1] if name == "one_camera" else sources
        for _ in range(3):                   # warm-up
            step(read(use), lambda stage: None)
        own.update(tried=0, aligned=0)
        total, stages, begin = [], [], time.perf_counter()
        least = 20 if args.seconds >= 5 else 2
        while time.perf_counter() - begin < args.seconds or len(total) < least:
            marks = [time.perf_counter()]
            spent = {}

            def lap(stage):
                marks.append(time.perf_counter())
                spent[stage] = marks[-1] - marks[-2]
            frames = read(use)
            lap("capture")
            image = step(frames, lap)
            lap("draw")
            total.append(marks[-1] - marks[0])
            stages.append(spent)
        end = time.perf_counter()
        ms = np.array(total) * 1000
        fps = float(1000 / ms.mean())
        power = meter.between(begin + 1, end)
        out["configs"][name] = {
            "frames": len(ms), "fps": round(fps, 3), "mean_ms": round(float(ms.mean()), 1),
            **{f"p{p}_ms": round(float(np.percentile(ms, p)), 1) for p in (5, 50, 95, 99)},
            "stage_ms": {s: round(1000 * float(np.mean([x[s] for x in stages])), 1)
                         for s in stages[0]},
            **power, "energy_j_per_frame": round(power["power_w"] / fps, 3)
            if power["power_w"] else None}
        if name == "akaze_every_pair":
            out["configs"][name]["aligned_from_own_pair"] = dict(own)
        print(name, out["configs"][name], flush=True)
        if isinstance(image, np.ndarray):
            cv2.imwrite(str(args.out / f"live_{stamp}_{name}.jpg"), image)
    meter.close()
    path = args.out / f"live_{out['power_mode']}_{stamp}.json"
    path.write_text(json.dumps(out, indent=1))
    print("saved", path)


if __name__ == "__main__":
    main()
