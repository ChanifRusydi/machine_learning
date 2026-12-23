"""Stitching and detection quality on every recording.

    python quality.py VIDEO_DIR [--only ID] [--frames N]

Writes results/quality/<recording>.json; finished recordings are skipped, so
the run can be stopped and started again.
"""
import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import structural_similarity

import alignment as al
import stitching as st
from alignment import FixedStitcher
from videos import PAIRS_FILE, Reader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "results" / "quality"
STEP = 2.0          # seconds between tested frames
DUPLICATE_IOU = 0.3
MATCH_IOU = 0.4
# Network input widths for the panorama: the usual one, the one that shows
# vehicles as large as in a single camera image, and the one used by the app.
SIZES = (640, 832, 1280)
# (finder, matching confidence); the first of each finder is the app's value.
MATCHERS = [("AKAZE", 0.65), ("AKAZE", 0.3), ("ORB", 0.3),
            ("BRISK", 0.65), ("BRISK", 0.3)]


def light(pair_id):
    """Sunset in Bandung on 14 July is about 17:48."""
    t = int(pair_id[:4])
    return "day" if t < 1730 else "dusk" if t < 1815 else "night"


def overlap_similarity(left, right, h):
    """SSIM and PSNR of the two views where they overlap, gain corrected."""
    warped = cv2.warpPerspective(right, np.linalg.inv(h), (al.W, al.H))
    mask = cv2.warpPerspective(np.full((al.H, al.W), 255, np.uint8),
                               np.linalg.inv(h), (al.W, al.H)) == 255
    mask = cv2.erode(mask.astype(np.uint8), np.ones((9, 9))) == 1
    if mask.sum() < 5000:
        return None, None
    a = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY).astype(np.float32)
    b = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY).astype(np.float32)
    b = np.clip(b * (a[mask].mean() + 1) / (b[mask].mean() + 1), 0, 255)
    _, full = structural_similarity(a, b, data_range=255, full=True)
    mse = float(((a[mask] - b[mask]) ** 2).mean())
    return float(full[mask].mean()), float(10 * np.log10(255 ** 2 / (mse + 1e-9)))


def camera_motion(prev, now):
    """Median picture movement in pixels per second (static car: about 0)."""
    if prev is None:
        return None
    g0, g1 = (cv2.cvtColor(cv2.resize(i, (640, 360)), cv2.COLOR_BGR2GRAY)[:270]
              for i in (prev, now))
    pts = cv2.goodFeaturesToTrack(g0, 300, 0.01, 8)
    if pts is None:
        return None
    new, ok, _ = cv2.calcOpticalFlowPyrLK(g0, g1, pts, None)
    d = np.linalg.norm((new - pts).reshape(-1, 2), axis=1)[ok.ravel() == 1]
    return float(np.median(d) * 2 / 0.2) if len(d) > 10 else None


def iou(a, b):
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(hi - lo, 0, None), -1)
    area = lambda x: np.prod(np.clip(x[:, 2:] - x[:, :2], 0, None), -1)
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def greedy(score, threshold):
    """One-to-one matching, best score first; returns index pairs."""
    score, out = score.copy(), []
    while score.size and score.max() >= threshold:
        i, j = np.unravel_index(score.argmax(), score.shape)
        out.append((int(i), int(j)))
        score[i, :] = score[:, j] = -1
    return out


def detect(model, image, size=640):
    r = model.predict(image, imgsz=size, verbose=False)[0].boxes
    return r.xyxy.cpu().numpy().astype(float), r.cls.cpu().numpy().astype(int)


def same_object(pl, pr, cl, cr, loose):
    """Score > 0 where a left and a right box may show the same object.

    strict: same class and IoU >= DUPLICATE_IOU in the panorama.
    loose:  also boxes of similar height and position that are shifted
            sideways by at most one box width, which is what parallax does to
            nearby vehicles. It may merge two neighbouring vehicles.
    """
    if not len(pl) or not len(pr):
        return np.zeros((len(pl), len(pr)))
    score = iou(pl, pr)
    score[score < DUPLICATE_IOU] = 0
    if loose:
        w, h = pl[:, 2] - pl[:, 0], pl[:, 3] - pl[:, 1]
        w2, h2 = pr[:, 2] - pr[:, 0], pr[:, 3] - pr[:, 1]
        cx, cy = (pl[:, :2] + pl[:, 2:]).T / 2
        cx2, cy2 = (pr[:, :2] + pr[:, 2:]).T / 2
        width = np.maximum(w[:, None], w2[None])
        dx = np.abs(cx[:, None] - cx2[None]) / width
        dy = np.abs(cy[:, None] - cy2[None]) / np.maximum(h[:, None], h2[None])
        ratio = h[:, None] / h2[None]
        near = (dx < 1) & (dy < 0.2) & (ratio > 0.7) & (ratio < 1.43)
        score = np.maximum(score, near * 0.25 * (1 - dx) + near * 1e-3)
    return score * (cl[:, None] == cr[None, :])


def compare_detections(model, left, right, pano, fixed):
    (bl, cl), (br, cr) = detect(model, left), detect(model, right)
    pl = fixed.boxes_to_panorama(bl, 0)
    pr = fixed.boxes_to_panorama(br, 1)
    in_pano = {size: detect(model, pano, size)[0] for size in SIZES}
    out = {"left": len(bl), "right": len(br), "two_cameras_raw": len(bl) + len(br)}
    out |= {f"panorama_{s}": len(b) for s, b in in_pano.items()}
    lo, hi = fixed.overlap
    limit = np.array([*fixed.size, *fixed.size], float)
    for rule in ("strict", "loose"):
        pairs = greedy(same_object(pl, pr, cl, cr, rule == "loose"), 1e-9)
        partner = {j for _, j in pairs}
        # Every object is the list of its views (one or two boxes).
        objects = [[pl[i]] for i in range(len(pl))]
        for i, j in pairs:
            objects[i].append(pr[j])
        objects += [[pr[j]] for j in range(len(pr)) if j not in partner]
        centre = np.array([(v[0][:2] + v[0][2:]) / 2 for v in objects]).reshape(-1, 2)
        visible = ((centre >= 0) & (centre < fixed.size)).all(1)
        shared = visible & (centre[:, 0] >= lo) & (centre[:, 0] < hi)
        res = {"duplicates": len(pairs), "unique": len(objects),
               "unique_overlap": int(shared.sum()),
               "unique_outside": int((visible & ~shared).sum())}
        for size, found_boxes in in_pano.items():
            score = np.zeros((len(objects), len(found_boxes)))
            for k, views in enumerate(objects):
                if len(found_boxes):
                    v = np.clip(np.array(views), 0, limit)
                    score[k] = iou(v, found_boxes).max(0)
            hit = np.isin(np.arange(len(objects)),
                          [i for i, _ in greedy(score, MATCH_IOU)])
            res[f"found_overlap_{size}"] = int((hit & shared).sum())
            res[f"found_outside_{size}"] = int((hit & visible & ~shared).sum())
        out[rule] = res
    return out


def test_stitching(left, right, h_ref):
    rows = []
    for finder, conf in MATCHERS:
        cv2.setRNGSeed(0)
        state, features, matches = st.match(left, right, finder, conf)
        base = {"finder": finder, "match_conf": conf,
                "features": state.n_features, "matches": state.n_matches,
                "inliers": state.n_inliers,
                "confidence": round(state.confidence, 3)}
        for estimator in ("affine", "homography"):
            row = {**base, "estimator": estimator, "error": None}
            try:
                a = st.estimate(state, features, matches, estimator)
                h = al.homography_of(a)
                row["misalignment_px"] = al.misalignment(h, h_ref)
                pano = st.compose(left, right, a, "mean")
                row["size"] = [pano.image.shape[1], pano.image.shape[0]]
                row["ssim"], row["psnr"] = overlap_similarity(left, right, h)
            except (st.StitchError, np.linalg.LinAlgError) as e:
                row["error"] = str(e)
            rows.append(row)
    return rows


def run(pair, folder, model, focal, limit, samples):
    left_v, right_v = Reader(folder / pair["left"]), Reader(folder / pair["right"])
    r = np.array(pair["alignment"]["R"])
    h_ref = al.homography(focal, r)
    fixed = FixedStitcher(r, focal)
    start, end = pair["overlap_start_s"] + 0.5, pair["overlap_end_s"] - 0.5
    count = int(np.clip((end - start) / STEP, 3, limit))
    frames = []
    for t in np.linspace(start, end, count):
        before = left_v.at(t - 0.2)
        left, right = left_v.at(t), right_v.at(t - pair["offset_s"])
        if left is None or right is None:
            continue
        pano = fixed(left, right)
        ssim, psnr = overlap_similarity(left, right, h_ref)
        frames.append({"t": round(float(t), 2),
                       "motion_px_s": camera_motion(before, left),
                       "fixed": {"ssim": ssim, "psnr": psnr},
                       "stitching": test_stitching(left, right, h_ref),
                       "detections": compare_detections(model, left, right,
                                                        pano, fixed)})
        if len(frames) == count // 2 + 1:
            samples.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(samples / f"{pair['id']}_panorama.jpg"), pano)
            cv2.imwrite(str(samples / f"{pair['id']}_side_by_side.jpg"),
                        cv2.resize(cv2.hconcat([left, right]), None, fx=.5, fy=.5))
    return {"id": pair["id"], "light": light(pair["id"]),
            "panorama_size": fixed.size, "panorama_fov_deg": fixed.fov,
            "area_kept_after_crop": fixed.kept, "frames": frames}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", type=Path)
    ap.add_argument("--only")
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(str(ROOT / "best_yolov8.pt"))
    data = json.loads(PAIRS_FILE.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    for pair in data["pairs"]:
        target = args.out / f"{pair['id']}.json"
        if (args.only and pair["id"] != args.only) or target.exists():
            continue
        t = time.time()
        result = run(pair, args.videos, model, data["focal_px_1280"],
                     args.frames, args.out.parent / "samples")
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(result))
        os.replace(tmp, target)
        print(f"{pair['id']}: {len(result['frames'])} frames, "
              f"{time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
