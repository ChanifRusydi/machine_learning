"""Dual-camera stitching for the dashcam.

The two webcams are mounted on the same dashboard and do not move relative to
each other. Their alignment is therefore estimated once, from matches pooled
over many frames, and then reused for every frame:

    calibrator = Calibrator()
    calibrator.add(left, right)          # repeat on different frames
    alignment = calibrator.solve()       # None until the result is reliable
    stitcher = FixedStitcher(alignment["R"], alignment["f"])
    panorama = stitcher(left, right)

Single frames rarely contain enough reliable matches (glare, motion blur,
nearby vehicles with parallax), which is why aligning every frame on its own
failed most of the time.
"""
import json
from pathlib import Path

import cv2
import numpy as np

W, H = 1280, 720      # working size; other frame sizes are resized to it
FOCAL = 912.5         # focal length in pixels at 1280x720 (LifeCam Studio)
FEATHER = 32          # width of the blended seam in pixels
SMALL = 8             # sampling step for the brightness correction


def match_points(img1, img2, ratio=0.75):
    """Mutual matches as two (n, 2) arrays of pixel positions.

    Contrast-equalised SIFT finds far more correct matches on this footage
    than AKAZE, ORB or BRISK. It is slower, but only used to calibrate.
    """
    clahe = cv2.createCLAHE(3, (8, 8))
    det = cv2.SIFT_create(6000, contrastThreshold=0.01)
    keys, descs = [], []
    for img in (img1, img2):
        gray = clahe.apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        k, d = det.detectAndCompute(gray, None)
        if d is None or len(d) < 2:
            return np.zeros((0, 2)), np.zeros((0, 2))
        keys.append(k)
        descs.append(np.sqrt(d / (d.sum(1, keepdims=True) + 1e-9)))
    # Unit vectors: the largest dot product is the smallest distance.
    similarity = descs[0] @ descs[1].T

    def best(sim):
        rows = np.arange(len(sim))
        first = sim.argmax(1)
        top = sim[rows, first]
        second = np.partition(sim, -2, axis=1)[:, -2]
        ok = np.sqrt(np.maximum(2 - 2 * top, 0)) < ratio * np.sqrt(
            np.maximum(2 - 2 * second, 1e-12))
        return first, ok
    fwd, ok_fwd = best(similarity)
    back, ok_back = best(similarity.T)
    i = np.arange(len(fwd))
    i = i[ok_fwd & ok_back[fwd] & (back[fwd] == i)]
    return (np.array([keys[0][n].pt for n in i]).reshape(-1, 2),
            np.array([keys[1][n].pt for n in fwd[i]]).reshape(-1, 2))


def distinct(p, q, cell=8):
    """Drop repeats of the same match, which pile up while the car stands."""
    key = np.round(np.hstack([p, q]) / cell).astype(int)
    keep = np.unique(key, axis=0, return_index=True)[1]
    return p[keep], q[keep]


def rays(points, f):
    v = np.column_stack([(points[:, 0] - W / 2) / f,
                         (points[:, 1] - H / 2) / f, np.ones(len(points))])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def ray_errors(p1, p2, f, r):
    """Angular error of each match, expressed in pixels."""
    return np.linalg.norm(rays(p1, f) @ r.T - rays(p2, f), axis=1) * f


def fit_alignment(p1, p2, f, threshold=6.0, iterations=2000, seed=0):
    """Rotation between the cameras for a given focal length.

    RANSAC on pairs of matches, then re-weighted least squares with a Cauchy
    loss, so that wrong matches and nearby objects have little influence.
    Returns (R, robust cost).
    """
    rng = np.random.default_rng(seed)
    a, b = rays(p1, f), rays(p2, f)
    pick = rng.integers(0, len(a), (iterations, 2))
    pick = pick[pick[:, 0] != pick[:, 1]]
    best, r = -1.0, np.eye(3)
    for candidate in _rotations(np.einsum("nki,nkj->nij", b[pick], a[pick])):
        err2 = ((a @ candidate.T - b) ** 2).sum(1) * (f / threshold) ** 2
        score = np.maximum(0, 1 - err2).sum()
        if score > best:
            best, r = score, candidate
    for _ in range(100):
        weight = 1 / (1 + (ray_errors(p1, p2, f, r) / 2.0) ** 2)
        new = _rotations(((b * weight[:, None]).T @ a)[None])[0]
        done = np.abs(new - r).max() < 1e-9
        r = new
        if done:
            break
    cost = 2 * np.log1p((ray_errors(p1, p2, f, r) / 2.0) ** 2).sum()
    return r, float(cost)


def _rotations(m):
    """Closest rotation to each 3x3 correlation matrix."""
    u, _, vt = np.linalg.svd(m)
    u[:, :, 2] *= np.sign(np.linalg.det(u @ vt))[:, None]
    return u @ vt


def intrinsics(f, cx=W / 2, cy=H / 2):
    return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])


def homography(f, r):
    """Left pixel -> right pixel for a pure rotation."""
    k = intrinsics(f)
    return k @ r @ np.linalg.inv(k)


def project(h, points):
    q = np.column_stack([points, np.ones(len(points))]) @ h.T
    return q[:, :2] / q[:, 2:3]


def overlap_grid(h, step=40):
    """Left-image points that the reference mapping puts inside the right."""
    g = np.stack(np.meshgrid(np.arange(step / 2, W, step),
                             np.arange(step / 2, H, step)), -1).reshape(-1, 2)
    z = np.column_stack([g, np.ones(len(g))]) @ h[2]
    q = project(h, g)
    ok = (z > 0) & (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
    return g[ok]


def misalignment(h, h_ref):
    """Median distance in pixels between two mappings over the overlap."""
    g = overlap_grid(h_ref)
    if not len(g) or not np.isfinite(h).all():
        return float("inf")
    d = np.linalg.norm(project(h, g) - project(h_ref, g), axis=1)
    return float(np.median(d))


def angles(r):
    """Total angle, and yaw/pitch/roll in degrees."""
    total = np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1)))
    yaw = np.degrees(np.arctan2(r[0, 2], r[2, 2]))
    pitch = np.degrees(np.arcsin(np.clip(-r[1, 2], -1, 1)))
    roll = np.degrees(np.arctan2(r[1, 0], r[1, 1]))
    return dict(total=total, yaw=yaw, pitch=pitch, roll=roll)


def largest_rectangle(mask):
    """Largest axis-aligned rectangle of True values: (x0, y0, x1, y1)."""
    best, area = (0, 0, 0, 0), 0
    heights = np.zeros(mask.shape[1], int)
    for y, row in enumerate(mask):
        heights = np.where(row, heights + 1, 0)
        stack = []
        for x, h in enumerate(np.append(heights, 0)):
            start = x
            while stack and stack[-1][1] >= h:
                start, top = stack.pop()
                if top * (x - start) > area:
                    area = top * (x - start)
                    best = (start, y - top + 1, x, y + 1)
            stack.append((start, h))
    return best


class FixedStitcher:
    def __init__(self, r, f):
        r = np.asarray(r, float)
        half = cv2.Rodrigues(cv2.Rodrigues(r)[0] / 2)[0]
        self.f = f
        self.rot = (half.T, half)       # panorama ray -> left / right ray
        reach = np.arctan(W / 2 / f) + np.arccos(
            np.clip((np.trace(r) - 1) / 2, -1, 1)) / 2
        cw, ch = int(2 * f * reach) + 40, int(1.6 * H)
        self.origin = np.array([cw / 2, ch / 2])
        u, v = np.meshgrid(np.arange(cw), np.arange(ch))
        maps, valid = [], []
        for rot in self.rot:
            x, y, ok = self._to_camera(u, v, rot)
            maps.append((x.astype(np.float32), y.astype(np.float32)))
            valid.append(ok)
        union = valid[0] | valid[1]
        # Search the crop on a coarse grid; only fully covered cells count.
        s = 8
        coarse = union[:ch // s * s, :cw // s * s].reshape(ch // s, s, cw // s, s)
        x0, y0, x1, y1 = (int(c) * s for c in largest_rectangle(coarse.all((1, 3))))
        self.origin -= (x0, y0)
        crop = np.s_[y0:y1, x0:x1]
        self.valid = [m[crop] for m in valid]
        self.size = (x1 - x0, y1 - y0)
        self.kept = float((y1 - y0) * (x1 - x0) / union.sum())
        both = self.valid[0] & self.valid[1]
        cols = np.where(both.any(0))[0]
        self.overlap = (int(cols[0]), int(cols[-1]) + 1)
        # The seam may only run where both images cover the full height.
        cols = np.where(both.all(0))[0]
        if len(cols) < 4 * FEATHER:
            raise ValueError("the two views do not overlap enough")
        self.band = lo, hi = int(cols[0]), int(cols[-1]) + 1
        self.fov = float(np.degrees(self.size[0] / f))
        self.maps = [cv2.convertMaps(m[0][crop][p].copy(), m[1][crop][p].copy(),
                                     cv2.CV_16SC2)
                     for m, p in zip(maps, (np.s_[:, :hi], np.s_[:, lo:]))]
        self.ramp = np.linspace(1, 0, FEATHER, dtype=np.float32)[None, :, None]

    def _to_camera(self, u, v, rot):
        t = (u - self.origin[0]) / self.f
        ray = np.stack([np.sin(t), (v - self.origin[1]) / self.f, np.cos(t)], -1)
        ray = ray @ rot.T
        z = np.maximum(ray[..., 2], 1e-6)
        x = self.f * ray[..., 0] / z + W / 2
        y = self.f * ray[..., 1] / z + H / 2
        ok = ((ray[..., 2] > 0.05) & (x >= 0) & (x <= W - 1)
              & (y >= 0) & (y <= H - 1))
        return x, y, ok

    def to_panorama(self, points, side):
        """Pixels of the left (0) or right (1) image -> panorama pixels."""
        p = np.asarray(points, float)
        ray = np.column_stack([(p[:, 0] - W / 2) / self.f,
                               (p[:, 1] - H / 2) / self.f, np.ones(len(p))])
        ray = ray @ self.rot[side]
        t = np.arctan2(ray[:, 0], ray[:, 2])
        h = ray[:, 1] / np.hypot(ray[:, 0], ray[:, 2])
        return np.column_stack([t * self.f, h * self.f]) + self.origin

    def boxes_to_panorama(self, boxes, side):
        out = []
        for x0, y0, x1, y1 in boxes:
            xs, ys = np.linspace(x0, x1, 5), np.linspace(y0, y1, 5)
            edge = [(x, y) for x in xs for y in (y0, y1)]
            edge += [(x, y) for y in ys for x in (x0, x1)]
            q = self.to_panorama(edge, side)
            out.append([*q.min(0), *q.max(0)])
        return np.array(out).reshape(-1, 4)

    def __call__(self, left, right):
        parts = [cv2.remap(img, *m, cv2.INTER_LINEAR)
                 for img, m in zip((left, right), self.maps)]
        lo, hi = self.band
        shared = (parts[0][::SMALL, lo:hi:SMALL], parts[1][::SMALL, :hi - lo:SMALL])
        a, b = (p.reshape(-1, 3).mean(0) + 1 for p in shared)
        gain = np.clip(np.sqrt(b / a), 0.6, 1.6)
        parts = [cv2.multiply(p, (*map(float, g), 0))
                 for p, g in zip(parts, (gain, 1 / gain))]
        x0 = int(np.clip(self.origin[0] - FEATHER // 2, lo, hi - FEATHER))
        x1 = x0 + FEATHER
        out = np.empty((self.size[1], self.size[0], 3), np.uint8)
        out[:, :x0] = parts[0][:, :x0]
        out[:, x1:] = parts[1][:, x1 - lo:]
        out[:, x0:x1] = (parts[0][:, x0:x1] * self.ramp
                         + parts[1][:, x0 - lo:x1 - lo] * (1 - self.ramp))
        return out


class Calibrator:
    """Collects matches from several frames until the alignment is reliable."""

    MIN_FRAMES = 8        # frames that contributed matches
    MAX_FRAMES = 60       # older frames are dropped
    MIN_INLIERS = 60      # matches within 6 px of the solution
    MAX_SPREAD = 15.0     # px between the solutions of two halves of the data

    def __init__(self, focal=FOCAL):
        self.focal = focal
        self.frames = []
        self.status = "waiting for frames"

    def add(self, left, right):
        p, q = match_points(as_working_size(left), as_working_size(right))
        if len(p) >= 4:
            self.frames = (self.frames + [(p, q)])[-self.MAX_FRAMES:]
        return len(p)

    def solve(self):
        if len(self.frames) < self.MIN_FRAMES:
            self.status = f"collecting frames {len(self.frames)}/{self.MIN_FRAMES}"
            return None
        stack = lambda frames: distinct(
            *(np.vstack([m[k] for m in frames]) for k in (0, 1)))
        p, q = stack(self.frames)
        r, _ = fit_alignment(p, q, self.focal)
        inliers = int((ray_errors(p, q, self.focal, r) < 6).sum())
        half = [fit_alignment(*stack(self.frames[i::2]), self.focal)[0]
                for i in (0, 1)]
        spread = misalignment(*(homography(self.focal, x) for x in half))
        self.status = f"{inliers} matches agree, spread {spread:.0f} px"
        if inliers < self.MIN_INLIERS or spread > self.MAX_SPREAD:
            return None
        # A left camera sees the shared scene on its right side (R[0, 2] < 0).
        swapped = bool(r[0, 2] > 0)
        return {"R": (r.T if swapped else r).tolist(), "f": self.focal,
                "swapped": swapped, "inliers": inliers,
                "spread_px": round(spread, 1)}


def as_working_size(image):
    if image.shape[1::-1] == (W, H):
        return image
    return cv2.resize(image, (W, H), interpolation=cv2.INTER_AREA)


def save_alignment(alignment, path):
    Path(path).write_text(json.dumps(alignment, indent=1) + "\n")


def load_alignment(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
