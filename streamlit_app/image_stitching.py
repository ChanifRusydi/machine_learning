"""Stitching used by the app pages. The method is described in stitcher.py."""
from pathlib import Path

import cv2

from stitcher import (Calibrator, FixedStitcher, as_working_size,
                      load_alignment, save_alignment)

ALIGNMENT_FILE = Path(__file__).resolve().parent / "camera_alignment.json"


def _make(alignment):
    stitcher = FixedStitcher(alignment["R"], alignment["f"])
    if alignment.get("swapped"):        # the first camera is the right one
        return lambda first, second: stitcher(second, first)
    return stitcher


class DualCamera:
    """Joins the two cameras; calibrates itself on the first usable frames.

    Which camera is left and which is right is found automatically. Until the
    alignment is known the frames are shown side by side. Moving a
    camera makes the stored alignment wrong: call reset() to calibrate again.
    """

    def __init__(self, alignment_file=ALIGNMENT_FILE, calibrate_every=15):
        self.file = alignment_file
        self.every = calibrate_every
        self.calibrator = Calibrator()
        self.stitcher = None
        self.count = 0
        alignment = load_alignment(self.file) if self.file else None
        if alignment:
            self.stitcher = _make(alignment)

    def reset(self):
        if self.file:
            Path(self.file).unlink(missing_ok=True)
        self.calibrator = Calibrator()
        self.stitcher = None
        self.count = 0

    @property
    def status(self):
        return "stitched" if self.stitcher else (
            f"side by side, calibrating: {self.calibrator.status}")

    def process(self, first, second):
        """Returns (0, panorama), or (-1, side-by-side image)."""
        first, second = as_working_size(first), as_working_size(second)
        if self.stitcher is None:
            if self.count % self.every == 0 and self.calibrator.add(first, second):
                alignment = self.calibrator.solve()
                if alignment:
                    self.stitcher = _make(alignment)
                    if self.file:
                        save_alignment(alignment, self.file)
            self.count += 1
        if self.stitcher is None:
            return -1, cv2.hconcat([first, second])
        return 0, self.stitcher(first, second)


def image_stitching(image1, image2):
    """Stitch one pair with the stored alignment: (0, image) or (-1, None)."""
    if image1 is None or image2 is None:
        return -1, None
    alignment = load_alignment(ALIGNMENT_FILE)
    if alignment is None:
        return -1, None
    return 0, _make(alignment)(
        as_working_size(image1), as_working_size(image2))
