import tempfile

import cv2
import streamlit as st

from image_stitching import DualCamera
from yolov8_detect import detect

st.title("Video Page")
mode = st.selectbox("Select Mode", ["One Video", "Two Video"])


def open_upload(upload):
    f = tempfile.NamedTemporaryFile(suffix=".mp4")
    f.write(upload.getbuffer())
    f.flush()
    return f, cv2.VideoCapture(f.name)


if mode == "One Video":
    upload = st.file_uploader("Upload Video", type=["mp4"])
    if upload is not None:
        file, video = open_upload(upload)
        view = st.empty()
        while True:
            ok, frame = video.read()
            if not ok:
                break
            view.image(detect(frame)[1], channels="BGR")
        video.release()
        file.close()

else:
    columns = st.columns(2)
    uploads = [columns[0].file_uploader("First video", type=["mp4"]),
               columns[1].file_uploader("Second video", type=["mp4"])]
    delay = st.number_input("Second video started later by (seconds)",
                            value=0.0, step=0.1)
    if all(uploads) and st.button("Start"):
        opened = [open_upload(u) for u in uploads]
        videos = [v for _, v in opened]
        skip = (max(delay, 0), max(-delay, 0))
        fps = [v.get(cv2.CAP_PROP_FPS) for v in videos]
        # An uploaded recording gets its own alignment, not the live one.
        dual = DualCamera(alignment_file=None)
        text, view, t = st.empty(), st.empty(), 0.0
        while True:
            frames = []
            for video, s, rate in zip(videos, skip, fps):
                video.set(cv2.CAP_PROP_POS_FRAMES, round((t + s) * rate))
                ok, frame = video.read()
                frames.append(frame if ok else None)
            if any(f is None for f in frames):
                break
            _, image = dual.process(*frames)
            text.write(dual.status)
            view.image(detect(image)[1], channels="BGR")
            t += 0.1
        for file, video in opened:
            video.release()
            file.close()
