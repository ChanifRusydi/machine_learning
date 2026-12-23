"""End-to-end speed and power of every configuration, on recorded frames.

    python speed.py VIDEO_DIR --save-frames DIR     # once, where the videos are
    python speed.py DIR [--seconds 40]              # on the Jetson

Run once per power mode; the active mode is stored with the result. Frames are
decoded before the clock starts, so camera capture is not part of the numbers.
"""
import argparse
import json
import platform
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

import alignment as al
import stitching as st
from alignment import FixedStitcher
from videos import PAIRS_FILE, Reader

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "speed"
WARMUP = 10


def shell(command):
    try:
        return subprocess.run(command, shell=True, capture_output=True,
                              text=True, timeout=10).stdout.strip()
    except subprocess.TimeoutExpired:
        return ""


def power_mode():
    text = shell("nvpmodel -q 2>/dev/null")
    m = re.search(r"NV Power Mode:\s*(\S+)", text)
    if m:
        return m.group(1)
    # Reading the mode may need root; the status file does not.
    status = re.search(r"pmode:(\d+)", shell("cat /var/lib/nvpmodel/status 2>/dev/null"))
    if status:
        number = int(status.group(1))
        for i, name in re.findall(r"POWER_MODEL ID=(\d+) NAME=(\S+?)\s*>",
                                  shell("cat /etc/nvpmodel.conf")):
            if int(i) == number:
                return name
        return f"mode{number}"
    return "unknown"


class PowerMeter:
    """Board input power from tegrastats, sampled every 200 ms."""

    def __init__(self):
        self.samples, self.process = [], None
        if shutil.which("tegrastats"):
            command = ["tegrastats", "--interval", "200"]
            if "Jetson Nano" in shell("tr -d '\\0' < /proc/device-tree/model") \
                    and shell("sudo -n true && echo yes") == "yes":
                command = ["sudo", "-n"] + command    # power needs root there
            self.process = subprocess.Popen(
                command, text=True, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.process.stdout:
            # Orin: "VDD_IN 5079mW/5079mW", Jetson Nano: "POM_5V_IN 2532/2532"
            power = re.search(r"(?:VDD_IN|POM_5V_IN) (\d+)", line)
            heat = re.findall(r"\b(?:CPU|GPU|tj)@([\d.]+)C", line, re.I)
            if power:
                self.samples.append((time.perf_counter(), int(power.group(1)) / 1000,
                                     max(map(float, heat)) if heat else None))

    def between(self, t0, t1):
        rows = [s for s in self.samples if t0 <= s[0] <= t1]
        if not rows:
            return {"power_w": None, "max_temp_c": None}
        return {"power_w": round(float(np.mean([r[1] for r in rows])), 2),
                "max_temp_c": max((r[2] for r in rows if r[2]), default=None)}

    def close(self):
        if self.process:
            try:
                self.process.terminate()
            except PermissionError:      # run by sudo: stops when we exit
                pass


def load_frames(folder, data, per_pair=6):
    """Frame pairs from the folder made by save_frames, or from the videos."""
    items, packed = [], any(folder.glob("*_left.jpg"))
    for pair in data["pairs"]:
        r = np.array(pair["alignment"]["R"])
        fixed = FixedStitcher(r, data["focal_px_1280"])
        cams = reference_cameras(r, data["focal_px_1280"])
        if packed:
            names = sorted(folder.glob(f"{pair['id']}_*_left.jpg"))
            keep = np.linspace(0, len(names) - 1, min(per_pair, len(names)))
            names = [names[int(round(k))] for k in keep]
            images = [(cv2.imread(str(n)), cv2.imread(
                str(n).replace("_left.jpg", "_right.jpg"))) for n in names]
        else:
            left = Reader(folder / pair["left"])
            right = Reader(folder / pair["right"])
            times = np.linspace(pair["overlap_start_s"] + 0.5,
                                pair["overlap_end_s"] - 0.5, per_pair)
            images = [(left.at(t), right.at(t - pair["offset_s"])) for t in times]
        for k, (a, b) in enumerate(images):
            if a is not None and b is not None:
                items.append((a, b, fixed, cams, f"{pair['id']}_{k}"))
    return items


def save_frames(items, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for a, b, _, _, name in items:
        for image, side in ((a, "left"), (b, "right")):
            cv2.imwrite(str(folder / f"{name}_{side}.jpg"), image,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
    print("saved", len(items), "frame pairs in", folder)


def reference_cameras(r, f):
    """The fixed alignment in the form that the app's composer expects."""
    scale = min(1.0, float(np.sqrt(st.WORK_MEGAPIX * 1e6 / (al.W * al.H))))
    half = cv2.Rodrigues(cv2.Rodrigues(r)[0] / 2)[0]
    cams = []
    for rot in (half, half.T):       # camera -> panorama
        c = cv2.detail.CameraParams()
        c.focal, c.aspect = f * scale, 1.0
        c.ppx, c.ppy = al.W * scale / 2, al.H * scale / 2
        c.R = rot.astype(np.float32)
        c.t = np.zeros((3, 1), np.float32)
        cams.append(c)
    return st.Alignment(cams, scale)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", type=Path)
    ap.add_argument("--seconds", type=float, default=40)
    ap.add_argument("--per-pair", type=int, default=6)
    ap.add_argument("--count", type=int, help="time exactly this many frame pairs")
    ap.add_argument("--skip", nargs="*", default=[], help="configurations to leave out")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--save-frames", type=Path)
    args = ap.parse_args()
    data = json.loads(PAIRS_FILE.read_text())
    frames = load_frames(args.videos, data, args.per_pair)
    if args.save_frames:
        return save_frames(frames, args.save_frames)
    if not frames:
        raise SystemExit(f"no frames found in {args.videos}")
    import torch
    import ultralytics
    from ultralytics import YOLO
    device = ("cuda" if torch.cuda.is_available() else
              "mps" if torch.backends.mps.is_available() else "cpu")
    model = YOLO(str(HERE.parent / "best_yolov8.pt"))

    def detect(image, size=640):     # returns after the boxes are on the CPU
        return model.predict(image, imgsz=size, device=device,
                             verbose=False)[0].boxes.xyxy.cpu().numpy()

    def full_stitch(a, b, cams, mode):
        """All work of the old per-frame stitching for one frame pair.

        Keypoints and matches come from this frame. The composition uses the
        reference cameras, because its own estimate fails on most frames and
        would then skip the expensive part.
        """
        t = time.perf_counter()
        st.match(a, b, "AKAZE")
        t1 = time.perf_counter()
        image = st.compose(a, b, cams, mode).image
        return image, {"match": t1 - t, "compose": time.perf_counter() - t1}

    def timed(stage, image, size=640):
        t = time.perf_counter()
        detect(image, size)
        stage["detect"] = time.perf_counter() - t
        return stage

    def app(mode):
        def step(a, b, fixed, cams):
            image, stage = full_stitch(a, b, cams, mode)
            return timed(stage, image)
        return step

    def new(size):
        def step(a, b, fixed, cams):
            t = time.perf_counter()
            image = fixed(a, b)
            return timed({"stitch": time.perf_counter() - t}, image, size)
        return step

    def two(a, b, fixed, cams):
        t = time.perf_counter()
        detect(a)
        detect(b)
        return {"detect": time.perf_counter() - t}

    configs = {
        "one_camera": lambda a, b, fixed, cams: timed({}, a),
        "two_cameras_no_stitching": two,
        "old_stitching": app("sum"),
        "old_stitching_size_fixed": app("mean"),
        "new_stitching_640": new(640),
        "new_stitching_1280": new(1280),
    }

    order = np.random.default_rng(0).permutation(len(frames))
    meter = PowerMeter()
    t0 = time.perf_counter()
    time.sleep(10)
    result = {
        "device": shell("tr -d '\\0' < /proc/device-tree/model") or platform.platform(),
        "l4t": shell("head -1 /etc/nv_tegra_release"),
        "power_mode": power_mode(), "inference_device": device,
        "opencv": cv2.__version__, "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "cpu_max_khz": shell("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq"),
        "cpu_cores": shell("nproc") or None,
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "idle": meter.between(t0, time.perf_counter()), "configs": {}}
    print("power mode:", result["power_mode"], "| inference on:", device, flush=True)
    for name, step in configs.items():
        if name in args.skip:
            continue
        for k in range(WARMUP if "old" not in name else 2):
            step(*frames[order[k % len(order)]][:4])
        total, stages, begin, k = [], [], time.perf_counter(), 0
        least = 20 if args.seconds >= 5 else 2       # 2 for the self-test
        while (k < args.count if args.count else
               time.perf_counter() - begin < args.seconds or len(total) < least):
            t = time.perf_counter()
            stages.append(step(*frames[order[k % len(order)]][:4]))
            total.append(time.perf_counter() - t)
            k += 1
        end = time.perf_counter()
        ms = np.array(total) * 1000
        power = meter.between(begin + 1, end)
        fps = float(len(ms) / (ms.sum() / 1000))
        result["configs"][name] = {
            "frames": len(ms), "fps": round(fps, 3),
            "mean_ms": round(float(ms.mean()), 1),
            **{f"p{p}_ms": round(float(np.percentile(ms, p)), 1)
               for p in (5, 50, 95, 99)},
            "stage_ms": {s: round(1000 * float(np.mean([x[s] for x in stages])), 1)
                         for s in stages[0]},
            **power,
            "energy_j_per_frame": round(power["power_w"] / fps, 3)
            if power["power_w"] else None,
            "all_ms": [round(float(v), 1) for v in ms],
            "all_stage_ms": [{s: round(1000 * v, 1) for s, v in x.items()}
                             for x in stages],
            "all_pairs": [frames[order[i % len(order)]][4] for i in range(len(ms))]}
        shown = {k: v for k, v in result["configs"][name].items() if not k.startswith("all_")}
        print(name, shown, flush=True)
    meter.close()
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"{result['power_mode']}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    (args.out / name).write_text(json.dumps(result, indent=1))
    print("saved", args.out / name)


if __name__ == "__main__":
    main()
