"""Face detection and HSEmotion ONNX inference without GUI OpenCV dependencies."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import urllib.request

import cv2
import numpy as np
import onnxruntime as ort


MODEL_NAME = "enet_b0_8_best_afew"
MODEL_URL = (
    "https://github.com/HSE-asavchenko/face-emotion-recognition/blob/main/"
    "models/affectnet_emotions/onnx/" + MODEL_NAME + ".onnx?raw=true"
)
EMOTION_LABELS = [
    "Anger", "Contempt", "Disgust", "Fear",
    "Happiness", "Neutral", "Sadness", "Surprise",
]


def _download_model() -> Path:
    """Download the pretrained ONNX file once and reuse the local cache."""
    cache_dir = Path.home() / ".cache" / "hsemotion"
    cache_dir.mkdir(parents=True, exist_ok=True)
    model_path = cache_dir / f"{MODEL_NAME}.onnx"

    if model_path.exists() and model_path.stat().st_size > 1_000_000:
        return model_path

    temp_path = model_path.with_suffix(".onnx.download")
    try:
        request = urllib.request.Request(
            MODEL_URL,
            headers={"User-Agent": "facial-emotion-recognition-demo"},
        )
        with urllib.request.urlopen(request, timeout=90) as response:
            with temp_path.open("wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
        if temp_path.stat().st_size < 1_000_000:
            raise RuntimeError(
                "The downloaded model file is unexpectedly small. "
                "Check the model URL or internet connection."
            )
        temp_path.replace(model_path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
    return model_path


class HSEmotionRecognizer:
    """Small wrapper matching the HSEmotion ONNX preprocessing and outputs."""

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        if model_name != MODEL_NAME:
            raise ValueError(f"This demo supports only {MODEL_NAME}.")
        self.idx_to_class = dict(enumerate(EMOTION_LABELS))
        model_path = _download_model()
        self.session = ort.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
        self.img_size = 224

    def preprocess(self, image_rgb: np.ndarray) -> np.ndarray:
        """Resize and normalize an RGB face crop into NCHW float32 input."""
        resized = cv2.resize(image_rgb, (self.img_size, self.img_size))
        values = resized.astype(np.float32) / 255.0
        values = (values - self.mean) / self.std
        return values.transpose(2, 0, 1)[np.newaxis, ...].astype(np.float32)

    def predict_emotions(
        self, face_img: np.ndarray, logits: bool = True
    ) -> tuple[str, np.ndarray]:
        raw = self.session.run(
            None, {self.input_name: self.preprocess(face_img)}
        )[0][0]
        predicted_index = int(np.argmax(raw))
        scores = np.asarray(raw, dtype=np.float32)
        if not logits:
            shifted = scores - np.max(scores)
            exp_scores = np.exp(shifted)
            scores = exp_scores / np.sum(exp_scores)
        return self.idx_to_class[predicted_index], scores


def detect_faces(image_bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Detect faces with OpenCV's bundled Haar cascade; return x, y, w, h boxes."""
    if image_bgr is None or image_bgr.size == 0:
        return []
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError("OpenCV face-detection cascade could not be loaded.")
    boxes = detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48)
    )
    return [(int(x), int(y), int(w), int(h)) for x, y, w, h in boxes]


def _crop_with_padding(
    image_bgr: np.ndarray, box: tuple[int, int, int, int]
) -> np.ndarray:
    x, y, w, h = box
    pad_x, pad_y = int(w * 0.12), int(h * 0.12)
    height, width = image_bgr.shape[:2]
    x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
    x2, y2 = min(width, x + w + pad_x), min(height, y + h + pad_y)
    face = image_bgr[y1:y2, x1:x2]
    if face.size == 0:
        raise ValueError("A detected face crop was empty.")
    return face


def predict_faces(
    recognizer: Any,
    image_bgr: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
) -> list[dict[str, Any]]:
    """Run HSEmotion on each detected crop and return display-ready results."""
    predictions: list[dict[str, Any]] = []
    for box in boxes:
        face_bgr = _crop_with_padding(image_bgr, box)
        face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        emotion, probabilities = recognizer.predict_emotions(face_rgb, logits=False)
        values = np.asarray(probabilities, dtype=float).reshape(-1)
        confidence = float(np.max(values)) if values.size else 0.0
        predictions.append(
            {"box": box, "emotion": str(emotion), "confidence": confidence}
        )
    return predictions


def draw_face_boxes(
    image_bgr: np.ndarray, results: list[dict[str, Any]]
) -> np.ndarray:
    """Return an annotated copy of the input image."""
    annotated = image_bgr.copy()
    for result in results:
        x, y, w, h = result["box"]
        label = f"{result['emotion']} ({result['confidence']:.0%})"
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (46, 160, 67), 2)
        cv2.putText(
            annotated,
            label,
            (x, max(22, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (46, 160, 67),
            2,
            cv2.LINE_AA,
        )
    return annotated
