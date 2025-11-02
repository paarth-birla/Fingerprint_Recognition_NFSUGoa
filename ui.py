import streamlit as st
from PIL import Image
import time
import os
import cv2
import numpy as np

st.set_page_config(layout="wide", page_title="Fingerprint Classification")

st.write("## Fingerprint Classification")
st.write(
    ""
)
st.sidebar.write("## Upload Image :gear:")

col1, col2 = st.columns(2)
my_upload = st.sidebar.file_uploader("Upload an image")

# with st.sidebar.expander("ℹ️ Image Guidelines"):
#     st.write("""
#     - Maximum file size: 10MB
#     - Large images will be automatically resized
#     - Supported formats: PNG, JPG, JPEG
#     - Processing time depends on image size
#     """)

if my_upload is not None:
    image = Image.open(my_upload)
    image_arr = np.array(image)

    image_arr = cv2.cvtColor(image_arr, cv2.COLOR_BGR2GRAY)
    image_arr = cv2.resize(image_arr, (100, 100), interpolation=cv2.INTER_CUBIC)
    image_arr = image_arr/255
    image_arr = image_arr.reshape(image_arr.shape[0], image_arr.shape[1], 1)
    # print(image_arr.shape)

    testing = [image_arr]
    testing = np.array(testing)
    # print(testing.shape)

    classify = st.sidebar.button("Classify")

    if classify:
        st.write("Classifying")
    else:
        st.write("Click to start classification")