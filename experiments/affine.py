"""Affine alignment done consistently, on the frames used by quality.py.

    python affine.py VIDEO_DIR

The original app starts from an affine estimator but matches with a homography
model and refines with a ray model; that mix never converges. Here matching,
estimation and refinement all use the affine model (as OpenCV's SCANS mode).
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

import alignment as al
import stitching as st
from quality import MATCHERS, overlap_similarity
from videos import HERE, PAIRS_FILE, Reader


def affine_homography(left, right, finder, conf, full):
    """Left -> right pixel mapping; raises StitchError like stitching.py."""
    s = min(1.0, float(np.sqrt(st.WORK_MEGAPIX * 1e6 / (al.W * al.H))))
    detector = st.make_finder(finder)
    feats = [cv2.detail.computeImageFeatures2(detector, cv2.resize(
        i, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR_EXACT))
        for i in (left, right)]
    if min(len(f.getKeypoints()) for f in feats) < 6:
        raise st.StitchError("too_few_features")
    matcher = cv2.detail_AffineBestOf2NearestMatcher(full, False, conf, 6)
    try:
        matches = matcher.apply2(feats)
        if matches[1].confidence < st.CONF_THRESH:
            raise st.StitchError("low_confidence")
        ok, cams = cv2.detail_AffineBasedEstimator().apply(feats, matches, None)
        if not ok:
            raise st.StitchError("estimator_failed")
        for c in cams:
            c.R = c.R.astype(np.float32)
        adjuster = (cv2.detail_BundleAdjusterAffine() if full
                    else cv2.detail_BundleAdjusterAffinePartial())
        adjuster.setConfThresh(st.CONF_THRESH)
        ok, cams = adjuster.apply(feats, matches, cams)
        if not ok:
            raise st.StitchError("bundle_adjustment_failed")
    except cv2.error:
        raise st.StitchError("opencv_error")
    # For the affine model R maps panorama -> image, in work-scale pixels.
    r1, r2 = (c.R.astype(np.float64) for c in cams)
    d = np.diag([s, s, 1.0])
    return np.linalg.inv(d) @ r2 @ np.linalg.inv(r1) @ d


def main():
    folder = Path(sys.argv[1])
    data = json.loads(PAIRS_FILE.read_text())
    out = {}
    for pair in data["pairs"]:
        source = HERE / "results" / "quality" / f"{pair['id']}.json"
        if not source.exists():
            continue
        left_v, right_v = (Reader(folder / pair[k]) for k in ("left", "right"))
        h_ref = al.homography(data["focal_px_1280"], np.array(pair["alignment"]["R"]))
        rows = []
        for t in [f["t"] for f in json.loads(source.read_text())["frames"]]:
            left, right = left_v.at(t), right_v.at(t - pair["offset_s"])
            if left is None or right is None:
                continue
            for finder, conf in MATCHERS:
                for full in (False, True):
                    cv2.setRNGSeed(0)
                    row = {"t": t, "finder": finder, "match_conf": conf,
                           "model": "affine" if full else "similarity", "error": None}
                    try:
                        h = affine_homography(left, right, finder, conf, full)
                        row["misalignment_px"] = al.misalignment(h, h_ref)
                        row["ssim"], _ = overlap_similarity(left, right, h)
                    except (st.StitchError, np.linalg.LinAlgError) as e:
                        row["error"] = str(e)
                    rows.append(row)
        out[pair["id"]] = rows
        print(pair["id"], len(rows), flush=True)
    (HERE / "results" / "affine.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
