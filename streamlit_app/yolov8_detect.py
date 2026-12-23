from functools import lru_cache
from pathlib import Path
from time import perf_counter

import cv2

MODEL_FILE = Path(__file__).resolve().parent / "best_yolov8.pt"
COLORS = [(56, 56, 255), (31, 112, 255), (29, 178, 255), (49, 210, 207),
          (10, 249, 72), (134, 219, 61), (187, 212, 0), (255, 194, 0),
          (255, 115, 100), (236, 24, 0), (255, 56, 132), (199, 55, 255)]


@lru_cache(maxsize=1)
def load_model():
    """Loaded once; loading it for every frame was slower than detecting."""
    from ultralytics import YOLO
    return YOLO(str(MODEL_FILE))


def detect(image):
    """Draw the detected objects. Status is 1 if there are any, else -1."""
    model = load_model()
    # A panorama is wider than one camera image; at the usual 640 px its
    # vehicles would become too small to be found.
    size = 1280 if image.shape[1] > 1400 else 640
    start = perf_counter()
    result = model.predict(image, imgsz=size, verbose=False)[0]
    elapsed = perf_counter() - start
    image = image.copy()
    for box in result.boxes:
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
        cls = int(box.cls.item())
        color = COLORS[cls % len(COLORS)]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, f"{result.names[cls]} {box.conf.item():.2f}",
                    (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.putText(image, f"{elapsed * 1000:.0f} ms", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    return (1 if len(result.boxes) else -1), image
