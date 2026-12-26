"""Local Streamlit app for educational facial-expression classification."""
from __future__ import annotations

from io import BytesIO
from typing import Any

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from emotion_utils import (
    HSEmotionRecognizer,
    detect_faces,
    predict_faces,
    draw_face_boxes,
)

st.set_page_config(page_title="Facial Expression Recognition", page_icon="🙂", layout="wide")
st.title("🙂 Real-Time Facial Emotion Recognition")
st.write(
    "Upload a photo or take a webcam snapshot. The app detects faces and estimates "
    "one of eight expression labels using a pretrained ONNX model."
)
st.info(
    "Educational demonstration only: facial-expression predictions are imperfect and "
    "must not be treated as a person's true feelings, personality, or mental-health state. "
    "Images are processed by this app and are not saved by the project."
)


@st.cache_resource(show_spinner="Loading the pretrained model (first run only)...")
def load_recognizer() -> Any:
    return HSEmotionRecognizer()


source = st.radio(
    "Choose an image source",
    ["Upload image", "Take webcam snapshot"],
    horizontal=True,
)
image_file = None
if source == "Upload image":
    image_file = st.file_uploader(
        "Choose a JPG or PNG image", type=["jpg", "jpeg", "png"]
    )
else:
    image_file = st.camera_input("Take a snapshot")

if image_file is not None:
    try:
        pil_image = Image.open(BytesIO(image_file.getvalue())).convert("RGB")
        rgb_image = np.array(pil_image)
        bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        faces = detect_faces(bgr_image)

        left, right = st.columns([1.2, 1])
        with left:
            st.image(pil_image, caption="Input image", use_container_width=True)
        with right:
            if not faces:
                st.warning(
                    "No face was detected. Try a clear, front-facing image with good lighting."
                )
            else:
                recognizer = load_recognizer()
                results = predict_faces(recognizer, bgr_image, faces)
                annotated = draw_face_boxes(bgr_image, results)
                st.image(
                    cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                    caption="Detected faces and estimated labels",
                    use_container_width=True,
                )
                st.subheader("Predictions")
                for index, result in enumerate(results, start=1):
                    st.markdown(f"**Face {index}: {result['emotion']}**")
                    st.progress(float(result["confidence"]))
                    st.caption(
                        f"Model confidence: {result['confidence']:.1%} — not a measure "
                        "of how accurately a person's inner emotion is known."
                    )
    except Exception as exc:
        st.error(f"Could not process this image: {exc}")
        st.caption(
            "Check the internet connection for the first model download, "
            "then try a smaller JPG or PNG image."
        )

with st.expander("About this project"):
    st.write(
        "The application uses OpenCV's Haar cascade to locate faces and a pretrained "
        "HSEmotion ONNX model to estimate expression categories: Anger, Contempt, "
        "Disgust, Fear, Happiness, Neutral, Sadness, and Surprise. Results can be "
        "affected by lighting, pose, image quality, and the model's training data."
    )
