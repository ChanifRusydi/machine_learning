"""Estimate the fixed camera alignment of every recording (offline, once).

    python calibrate.py VIDEO_DIR         adds "alignment" to pairs.json

One focal length is shared by all recordings, because the same two webcams
were used. The rotation is estimated per recording, because the cameras may
have been touched in between. Even frames are used for the fit; odd frames are
kept apart to measure the error on data the fit has not seen.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")   # one process per recording
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import cv2
import numpy as np

import alignment as al
from videos import HERE, PAIRS_FILE, Reader

FRAMES = 80
FOCALS = np.arange(750, 1251, 25.0)


def collect(args):
    cv2.setNumThreads(1)
    folder, pair, cache = args
    if cache.exists():
        z = np.load(cache)
        sets = [(z["p0"], z["q0"]), (z["p1"], z["q1"])]
        # The cache may stem from before left and right were swapped.
        return sets if str(z["left"]) == pair["left"] else [s[::-1] for s in sets]
    left, right = Reader(folder / pair["left"]), Reader(folder / pair["right"])
    times = np.linspace(pair["overlap_start_s"] + 0.3,
                        pair["overlap_end_s"] - 0.5, FRAMES)
    sets = ([], [])
    for i, t in enumerate(times):
        a, b = left.at(t), right.at(t - pair["offset_s"])
        if a is not None and b is not None:
            sets[i % 2].append(al.match_points(a, b))
    out = [tuple(np.vstack([m[k] for m in s]) for k in (0, 1)) for s in sets]
    np.savez(cache, p0=out[0][0], q0=out[0][1], p1=out[1][0], q1=out[1][1],
             left=pair["left"])
    print(pair["id"], "matched", [len(s) for s in sets], "frames", flush=True)
    return out


def swap_cameras(pair):
    pair["left"], pair["right"] = pair["right"], pair["left"]
    for key in ("overlap_start_s", "overlap_end_s"):
        pair[key] = round(pair[key] - pair["offset_s"], 2)
    pair["offset_s"] = -pair["offset_s"]


def focal_costs(fit):
    return [al.fit_alignment(*fit, f, iterations=800)[1] for f in FOCALS]


def main(folder):
    data = json.loads(PAIRS_FILE.read_text())
    cache = HERE / "results" / "matches"
    cache.mkdir(parents=True, exist_ok=True)
    pairs = data["pairs"]
    with ProcessPoolExecutor(6) as pool:
        points = list(pool.map(collect, [
            (Path(folder), p, cache / f"{p['id']}.npz") for p in pairs]))
        points = [[al.distinct(*s) for s in sets] for sets in points]
        # Cost over the focal length.
        costs = np.array(list(pool.map(focal_costs, [s[0] for s in points])))
    each = FOCALS[costs.argmin(1)]
    inside = (each > FOCALS[0]) & (each < FOCALS[-1])
    # Recordings whose best value lies on the edge of the range say nothing.
    f = float(np.median(each[inside]))
    print("best focal length per recording:",
          dict(zip([p["id"] for p in pairs], each.tolist())))
    print("shared focal length:", f)
    data["focal_px_1280"] = f
    data["focal_per_recording"] = {
        "values": each.tolist(), "used": inside.tolist(),
        "iqr": [float(v) for v in np.percentile(each[inside], [25, 75])]}
    for pair, (fit, held) in zip(pairs, points):
        r, _ = al.fit_alignment(*fit, f)
        if r[0, 2] > 0:        # the first file is the right camera
            swap_cameras(pair)
            fit, held, r = fit[::-1], held[::-1], r.T
        r_held, _ = al.fit_alignment(*held, f)
        err = al.ray_errors(*held, f, r)
        near = err < 10
        h = al.homography(f, r)
        pair["alignment"] = {
            "R": [[round(float(v), 7) for v in row] for row in r],
            "total": round(al.total_angle(r), 2),
            "heldout_matches": len(err),
            "heldout_within_10px": int(near.sum()),
            "heldout_rmse_px": round(float(np.sqrt((err[near] ** 2).mean())), 2)
            if near.any() else None,
            # Same fit repeated on the other half of the frames.
            "repeatability_px": round(
                al.misalignment(al.homography(f, r_held), h), 1),
        }
        print(pair["id"], pair["alignment"], flush=True)
    PAIRS_FILE.write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
