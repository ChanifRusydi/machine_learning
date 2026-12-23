import cv2
import numpy as np
import streamlit as st

from image_stitching import image_stitching
from yolov8_detect import detect

st.title("Image Page")
columns = st.columns(2)
images = []
for column, name in zip(columns, ("Left Image", "Right Image")):
    upload = column.file_uploader(name, type=["jpg", "png"])
    image = None
    if upload is not None:
        image = cv2.imdecode(np.frombuffer(upload.read(), np.uint8), 1)
        column.image(image, channels="BGR")
    images.append(image)

st.header("Result")
if any(i is None for i in images):
    st.subheader("Please upload both images")
elif images[0].shape != images[1].shape:
    st.subheader("Please upload images with same shape")
else:
    status, image = image_stitching(*images)
    if status == -1:
        st.info("The cameras are not calibrated yet (see the Webcam page), "
                "so the images are shown side by side.")
        image = cv2.hconcat(images)
    st.image(detect(image)[1], channels="BGR")
