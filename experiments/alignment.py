"""Geometry used by the tests. The method itself lives in the app."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "streamlit_app"))
from stitcher import (H, W, FixedStitcher, distinct, fit_alignment, homography,  # noqa: E402,F401
                      intrinsics, match_points, misalignment, overlap_grid,
                      project, ray_errors)


def homography_of(alignment):
    """Left pixel -> right pixel for an Alignment estimated by OpenCV."""
    s = np.diag([alignment.work_scale, alignment.work_scale, 1.0])
    k1, k2 = (c.K().astype(np.float64) for c in alignment.cameras)
    r1, r2 = (c.R.astype(np.float64) for c in alignment.cameras)
    return (np.linalg.inv(s) @ k2 @ np.linalg.inv(r2) @ r1
            @ np.linalg.inv(k1) @ s)


def total_angle(r):
    return float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))))
