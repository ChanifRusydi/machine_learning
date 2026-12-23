"""Pair the dashcam videos and find the time offset between the two cameras.

Files are named after their start time, and the two files of a pair start a
few seconds apart. The exact offset comes from the camera motion: both webcams
sit on the same dashboard, so bumps and turns shift both pictures at the same
moment. The offset is where those two motion signals correlate best.

    python videos.py VIDEO_DIR            writes pairs.json next to this file
"""
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
PAIRS_FILE = HERE / "pairs.json"
FRAME_SIZE = (1280, 720)   # capture size of the app and of the paper
MAX_GAP = 8.0              # seconds between the start times of one pair
RATE = 30.0                # samples per second of the motion signal


def start_time(path):
    m = re.search(r"(\d{4}-\d\d-\d\d \d\d-\d\d-\d\d)", Path(path).stem)
    return datetime.strptime(m.group(1), "%Y-%m-%d %H-%M-%S") if m else None


def find_pairs(folder):
    files = sorted(p for p in Path(folder).glob("*.mp4") if start_time(p))
    pairs, singles, i = [], [], 0
    while i < len(files):
        if i + 1 < len(files):
            gap = (start_time(files[i + 1]) - start_time(files[i])).total_seconds()
            if gap <= MAX_GAP:
                pairs.append((files[i], files[i + 1], gap))
                i += 2
                continue
        singles.append(files[i])
        i += 1
    return pairs, singles


def motion_signal(path):
    """Shift (x, y) and roll between frames, tracked on corners, at RATE."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    times, moves, prev, index = [], [], None, -1
    while cap.grab():
        index += 1
        if index % 2:       # the webcams deliver at most 30 new frames/s
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        # The lowest quarter holds the dashboard; leave it out.
        gray = cv2.cvtColor(cv2.resize(frame, (640, 360)), cv2.COLOR_BGR2GRAY)[:270]
        if prev is not None:
            move = (0.0, 0.0, 0.0)
            pts = cv2.goodFeaturesToTrack(prev, 200, 0.01, 10)
            if pts is not None:
                new, status, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None)
                good = status.ravel() == 1
                if good.sum() > 8:
                    m, _ = cv2.estimateAffinePartial2D(pts[good], new[good])
                    if m is not None:
                        x, y = m @ np.array([320, 150, 1.0])
                        move = (x - 320, y - 150,
                                300 * np.arctan2(m[1, 0], m[0, 0]))
            times.append(index / fps)
            moves.append(move)
        prev = gray
    cap.release()
    grid = np.arange(0, times[-1], 1 / RATE)
    moves = np.clip(np.array(moves), -20, 20)
    return np.stack([np.interp(grid, times, moves[:, k]) for k in range(3)], 1)


def estimate_offset(sig_l, sig_r, expected, search=2.0):
    """Seconds to add to the right video's time to get the left video's time.

    Score = mean correlation of the three motions, both unfiltered (sharp
    peak from bumps) and below 1.5 Hz (robust peak from turns and braking).
    """
    from scipy.signal import butter, sosfiltfilt
    slow = butter(2, (0.05, 1.5), "band", fs=RATE, output="sos")
    a = np.hstack([sig_l, sosfiltfilt(slow, sig_l, axis=0)])
    b = np.hstack([sig_r, sosfiltfilt(slow, sig_r, axis=0)])
    lags = np.arange(round((expected - search) * RATE),
                     round((expected + search) * RATE) + 1)
    score = np.array([correlate(a, b, int(k)) for k in lags])
    best = int(np.argmax(score))
    far = np.abs(lags - lags[best]) > 0.5 * RATE
    return float(lags[best] / RATE), float(score[best]), float(score[far].max())


def correlate(a, b, lag):
    """Mean over the channels of the correlation of a[t + lag] with b[t]."""
    a, b = (a[lag:], b) if lag >= 0 else (a, b[-lag:])
    n = min(len(a), len(b))
    if n < 3 * RATE:
        return -1.0
    a, b = a[:n] - a[:n].mean(0), b[:n] - b[:n].mean(0)
    norm = np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0)) + 1e-9
    return float(np.mean((a * b).sum(0) / norm))


class Reader:
    """Read frames by time, resized to the paper's 1280x720."""

    def __init__(self, path):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise FileNotFoundError(path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.duration = self.cap.get(cv2.CAP_PROP_FRAME_COUNT) / self.fps

    def at(self, seconds):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, round(seconds * self.fps))
        ok, frame = self.cap.read()
        if not ok:
            return None
        return cv2.resize(frame, FRAME_SIZE, interpolation=cv2.INTER_AREA)


def main(folder):
    from concurrent.futures import ThreadPoolExecutor
    pairs, singles = find_pairs(folder)
    out = []
    pool = ThreadPoolExecutor(2)
    for left, right, gap in pairs:
        offset, score, second = estimate_offset(
            *pool.map(motion_signal, (left, right)), gap)
        l, r = Reader(left), Reader(right)
        start = max(0.0, offset)
        end = min(l.duration, r.duration + offset)
        out.append({
            "id": start_time(left).strftime("%H%M%S"),
            "left": left.name, "right": right.name,
            "name_gap_s": gap, "offset_s": round(offset, 3),
            "sync_score": round(score, 3), "sync_second_best": round(second, 3),
            "overlap_start_s": round(float(start), 2), "overlap_end_s": round(float(end), 2),
        })
        print(out[-1], flush=True)
    PAIRS_FILE.write_text(json.dumps(
        {"pairs": out, "unpaired": [s.name for s in singles]}, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
