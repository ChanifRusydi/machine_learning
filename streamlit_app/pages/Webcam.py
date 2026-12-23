import cv2
import streamlit as st

from image_stitching import DualCamera
from yolov8_detect import detect

st.title("Webcam Page")
if st.button("Back to Home Page"):
    st.switch_page("streamlit_app.py")

stop = st.button("Stop")
mode = st.selectbox("Camera Mode", ("Single", "Double"))
if "dual" not in st.session_state:
    st.session_state.dual = DualCamera()
dual = st.session_state.dual
if mode == "Double" and st.button("Recalibrate (after moving a camera)"):
    dual.reset()

text, view = st.empty(), st.empty()


def open_camera(index):
    camera = cv2.VideoCapture(index)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # newest frame, not a queued one
    return camera


if not stop:
    cameras = [open_camera(i) for i in ((0,) if mode == "Single" else (0, 1))]
    try:
        while True:
            # Grab from all cameras first, decode afterwards: this keeps the
            # time between the two frames of a pair as short as possible.
            grabbed = [c.grab() for c in cameras]
            frames = [c.retrieve()[1] if ok else None
                      for c, ok in zip(cameras, grabbed)]
            missing = [str(i + 1) for i, f in enumerate(frames) if f is None]
            if missing:
                text.error(f"Camera {', '.join(missing)} is not available")
                if len(missing) == len(cameras):
                    break
                image = next(f for f in frames if f is not None)
            elif mode == "Double":
                _, image = dual.process(*frames)
                text.write(dual.status)
            else:
                image = frames[0]
            _, image = detect(image)
            view.image(image, channels="BGR")
    finally:
        for c in cameras:
            c.release()
