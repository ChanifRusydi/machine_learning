"""Stitching pipeline of the original app (2023), made measurable.

Same OpenCV steps and settings as the original app, but without windows or
prints, with a time per step, and with the geometry returned so that it can be
evaluated. Two behaviours of the app are kept as they are and can be switched:

* estimator="affine"  the app starts bundle adjustment from AffineBasedEstimator
* scale_mode="sum"    the app adds the two focal lengths instead of averaging
                      them, which doubles the width and height of the panorama
"""
from dataclasses import dataclass, field, replace
from time import perf_counter

import cv2
import numpy as np

WORK_MEGAPIX = 0.6
SEAM_MEGAPIX = 0.2
CONF_THRESH = 1.0
BLEND_STRENGTH = 10
MATCH_CONF = {"AKAZE": 0.65, "ORB": 0.3, "BRISK": 0.65}
# A panorama larger than this is a failed alignment, not a wide view.
MAX_PANORAMA_PIXELS = 60_000_000


class StitchError(Exception):
    """Stitching failed; str(error) is the reason."""


@dataclass
class Alignment:
    cameras: list
    work_scale: float
    n_features: tuple = (0, 0)
    n_matches: int = 0
    n_inliers: int = 0
    confidence: float = 0.0


@dataclass
class Panorama:
    image: np.ndarray
    alignment: Alignment
    corners: list      # top-left corner of each warped image
    sizes: list        # (width, height) of each warped image
    masks: list        # full warped mask of each image (before the seam cut)
    seam_masks: list   # part of each image that is used in the panorama
    scale: float
    times: dict = field(default_factory=dict)


def make_finder(name, n_features=None):
    if name == "AKAZE":
        return cv2.AKAZE_create()
    if name == "ORB":
        return cv2.ORB_create(n_features) if n_features else cv2.ORB_create()
    if name == "BRISK":
        return cv2.BRISK_create()
    raise ValueError(name)


def _scaled_k(cam, ratio):
    k = cam.K().astype(np.float32)
    k[0, 0] *= ratio
    k[0, 2] *= ratio
    k[1, 1] *= ratio
    k[1, 2] *= ratio
    return k


def match(img1, img2, finder="AKAZE", match_conf=None, times=None):
    """Keypoints and matches of one frame pair; returns the state for align."""
    times = {} if times is None else times
    h, w = img1.shape[:2]
    work_scale = min(1.0, float(np.sqrt(WORK_MEGAPIX * 1e6 / (h * w))))

    t = perf_counter()
    detector = make_finder(finder)
    features = []
    for img in (img1, img2):
        small = cv2.resize(img, None, fx=work_scale, fy=work_scale,
                           interpolation=cv2.INTER_LINEAR_EXACT)
        features.append(cv2.detail.computeImageFeatures2(detector, small))
    times["features"] = perf_counter() - t
    state = Alignment(None, work_scale,
                      tuple(len(f.getKeypoints()) for f in features))
    if min(state.n_features) < 6:
        return state, None, None

    t = perf_counter()
    conf = MATCH_CONF[finder] if match_conf is None else match_conf
    matcher = cv2.detail.BestOf2NearestMatcher(
        False, match_conf=conf, num_matches_thresh1=6, num_matches_thresh2=6)
    try:
        matches = matcher.apply2(features)
    except cv2.error:
        return state, None, None
    finally:
        matcher.collectGarbage()
        times["matching"] = perf_counter() - t
    pair = matches[1]  # image 1 -> image 2
    state.n_matches = len(pair.getMatches())
    state.n_inliers = int(pair.num_inliers)
    state.confidence = float(pair.confidence)
    return state, features, matches


def estimate(state, features, matches, estimator="affine", times=None):
    """Estimate both cameras from the matches, or raise StitchError."""
    times = {} if times is None else times
    if features is None:
        raise StitchError("too_few_features")
    # The app does not check this and crashes on it further down.
    if state.confidence < CONF_THRESH:
        raise StitchError("low_confidence")
    t = perf_counter()
    try:
        est = (cv2.detail_AffineBasedEstimator() if estimator == "affine"
               else cv2.detail_HomographyBasedEstimator())
        ok, cameras = est.apply(features, matches, None)
        if not ok:
            raise StitchError("estimator_failed")
        for cam in cameras:
            cam.R = cam.R.astype(np.float32)
        adjuster = cv2.detail_BundleAdjusterRay()
        adjuster.setConfThresh(CONF_THRESH)
        refine = np.zeros((3, 3), np.uint8)
        refine[0, 0] = refine[0, 2] = refine[1, 1] = refine[1, 2] = 1
        adjuster.setRefinementMask(refine)
        ok, cameras = adjuster.apply(features, matches, cameras)
        if not ok:
            raise StitchError("bundle_adjustment_failed")
        rmats = cv2.detail.waveCorrect([np.copy(c.R) for c in cameras],
                                       cv2.detail.WAVE_CORRECT_HORIZ)
        for cam, r in zip(cameras, rmats):
            cam.R = r
    except cv2.error:
        raise StitchError("bundle_adjustment_failed")
    finally:
        times["cameras"] = perf_counter() - t
    if not all(np.isfinite(c.focal) and c.focal > 0 and np.isfinite(c.R).all()
               for c in cameras):
        raise StitchError("invalid_cameras")
    return replace(state, cameras=cameras)


def align(img1, img2, finder="AKAZE", estimator="affine", match_conf=None,
          times=None):
    return estimate(*match(img1, img2, finder, match_conf, times),
                    estimator, times)


def compose(img1, img2, alignment, scale_mode="sum", times=None):
    """Warp, compensate exposure, cut the seam and blend."""
    times = {} if times is None else times
    images = [img1, img2]
    h, w = img1.shape[:2]
    seam_scale = min(1.0, float(np.sqrt(SEAM_MEGAPIX * 1e6 / (h * w))))
    cams = alignment.cameras
    base = cams[0].focal + cams[1].focal
    if scale_mode == "mean":
        base /= 2
    full_ratio = 1.0 / alignment.work_scale
    scale = base * full_ratio

    try:
        t = perf_counter()
        warper = cv2.PyRotationWarper("plane", scale)
        full_k = [_scaled_k(c, full_ratio) for c in cams]
        rois = [warper.warpRoi((w, h), k, c.R) for k, c in zip(full_k, cams)]
        x0 = min(r[0] for r in rois)
        y0 = min(r[1] for r in rois)
        x1 = max(r[0] + r[2] for r in rois)
        y1 = max(r[1] + r[3] for r in rois)
        if (x1 - x0) * (y1 - y0) > MAX_PANORAMA_PIXELS:
            raise StitchError("degenerate_geometry")

        ratio = seam_scale / alignment.work_scale
        seam_warper = cv2.PyRotationWarper("plane", base * ratio)
        corners, warped, masks = [], [], []
        for img, cam in zip(images, cams):
            small = cv2.resize(img, None, fx=seam_scale, fy=seam_scale,
                               interpolation=cv2.INTER_LINEAR_EXACT)
            k = _scaled_k(cam, ratio)
            corner, out = seam_warper.warp(small, k, cam.R, cv2.INTER_LINEAR,
                                           cv2.BORDER_REFLECT)
            _, mask = seam_warper.warp(
                np.full(small.shape[:2], 255, np.uint8), k, cam.R,
                cv2.INTER_NEAREST, cv2.BORDER_CONSTANT)
            corners.append(corner)
            warped.append(out)
            masks.append(mask)
        compensator = cv2.detail.ExposureCompensator_createDefault(
            cv2.detail.ExposureCompensator_GAIN_BLOCKS)
        compensator.feed(corners=corners, images=warped, masks=masks)
        finder = cv2.detail_GraphCutSeamFinder("COST_COLOR")
        found = finder.find([i.astype(np.float32) for i in warped], corners,
                            masks)
        # Older bindings change the masks in place, newer ones return them.
        masks = list(found) if found is not None else masks
        times["seam"] = perf_counter() - t

        t = perf_counter()
        corners = [tuple(r[0:2]) for r in rois]
        sizes = [tuple(r[2:4]) for r in rois]
        dst = cv2.detail.resultRoi(corners=corners, sizes=sizes)
        width = np.sqrt(dst[2] * dst[3]) * BLEND_STRENGTH / 100
        blender = cv2.detail_MultiBandBlender()
        blender.setNumBands(int(np.log2(width) - 1.0))
        blender.prepare(dst)
        full_masks, seam_masks = [], []
        for i, (img, cam, k) in enumerate(zip(images, cams, full_k)):
            _, out = warper.warp(img, k, cam.R, cv2.INTER_LINEAR,
                                 cv2.BORDER_REFLECT)
            _, mask = warper.warp(np.full((h, w), 255, np.uint8), k, cam.R,
                                  cv2.INTER_NEAREST, cv2.BORDER_CONSTANT)
            out = compensator.apply(i, corners[i], out, mask)
            seam = masks[i].get() if isinstance(masks[i], cv2.UMat) else masks[i]
            seam = cv2.resize(cv2.dilate(seam, None),
                              (mask.shape[1], mask.shape[0]), 0, 0,
                              cv2.INTER_LINEAR_EXACT)
            seam = cv2.bitwise_and(seam, mask)
            full_masks.append(mask)
            seam_masks.append(seam)
            blender.feed(out.astype(np.int16), seam, corners[i])
        image, _ = blender.blend(None, None)
        image = np.clip(image, 0, 255).astype(np.uint8)
        times["compose"] = perf_counter() - t
    except cv2.error:
        raise StitchError("compose_error")
    return Panorama(image, alignment, corners, sizes, full_masks, seam_masks,
                    scale, times)


def stitch(img1, img2, finder="AKAZE", estimator="affine", scale_mode="sum"):
    times = {}
    alignment = align(img1, img2, finder, estimator, times=times)
    return compose(img1, img2, alignment, scale_mode, times)
