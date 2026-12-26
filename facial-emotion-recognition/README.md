# Real-Time Facial Emotion Recognition

**Student name:** S Hari Srinivasan  
**Registration number:** 26BIT0138  
**Domain:** Technical — Machine Learning

## Project description (under 60 words)
A computer-vision application that detects faces in an uploaded image or webcam snapshot and estimates facial-expression categories with a pretrained ONNX model. It includes a Streamlit interface and an optional live webcam demo. Images are processed locally; predictions are educational estimates, not reliable measurements of a person's actual feelings.

## Features
- Upload a JPG/PNG image or take a webcam snapshot in the browser.
- Detect faces using OpenCV's Haar cascade.
- Estimate one of eight expression labels using HSEmotion-ONNX.
- Display face boxes, labels, and model confidence values.
- Optional live webcam window (`webcam_demo.py`).
- No image-saving feature is included.

## Tools and technologies
Python, OpenCV, NumPy, Streamlit, HSEmotion-ONNX, ONNX Runtime.

## Run locally
Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the pretrained model file, so an internet connection is needed once. Inference then runs locally. The browser camera requires permission to access your camera.

### Optional live webcam demo
```bash
python webcam_demo.py
```
Press `q` in the webcam window to close it.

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
- HSEmotion-ONNX: https://github.com/av-savchenko/hsemotion-onnx
- OpenCV documentation: https://docs.opencv.org/
- Streamlit documentation: https://docs.streamlit.io/

HSEmotion-ONNX is published under the Apache-2.0 license. Check third-party dependency and model licenses before redistributing model files.

## Responsible-use note
An expression label does not establish what someone is feeling, thinking, or intending. Predictions may vary with lighting, pose, occlusion, image quality, and training-data coverage. Do not use this project for hiring, grading, diagnosis, surveillance, or other consequential decisions. Use only images of people who have agreed to participate.

The pretrained model is downloaded automatically at first launch and is not committed to this repository.
