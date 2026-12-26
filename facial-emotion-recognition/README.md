# Real-Time Facial Emotion Recognition

**Student name:** S Hari Srinivasan  
**Registration number:** 26BIT0138  
**Domain:** Technical — Machine Learning

## Project description (under 60 words)
A computer-vision application that detects faces in an uploaded image or webcam snapshot and estimates facial-expression categories with a pretrained ONNX model. It includes a Streamlit interface. Images are processed by the app; predictions are educational estimates, not reliable measurements of a person's actual feelings.

## Features
- Upload a JPG/PNG image or take a webcam snapshot in the browser.
- Detect faces using OpenCV's Haar cascade.
- Estimate one of eight expression labels using a pretrained HSEmotion ONNX model.
- Display face boxes, labels, and model confidence values.
- Uses headless OpenCV for compatibility with Streamlit Cloud.
- No image-saving feature is included.

## Tools and technologies
Python, OpenCV (headless), NumPy, Streamlit, ONNX Runtime, HSEmotion ONNX model.

## Run locally
Python 3.11 or 3.14 is recommended.

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the pretrained ONNX model file, so an internet connection is needed once. Inference then runs locally. The browser camera requires permission to access your camera.

## Project structure
```text
facial-emotion-recognition/
├── app.py
├── emotion_utils.py
├── webcam_demo.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Model and references
- HSEmotion ONNX implementation: https://github.com/av-savchenko/hsemotion-onnx
- OpenCV documentation: https://docs.opencv.org/
- Streamlit documentation: https://docs.streamlit.io/

The app uses ONNX Runtime directly so it can install `opencv-python-headless` without pulling in the GUI-enabled `opencv-python` package. The pretrained model is downloaded on first run and is not committed to this repository.

## Responsible-use note
An expression label does not establish what someone is feeling, thinking, or intending. Predictions may vary with lighting, pose, occlusion, image quality, and training-data coverage. Do not use this project for hiring, grading, diagnosis, surveillance, or other consequential decisions. Use only images of people who have agreed to participate.
