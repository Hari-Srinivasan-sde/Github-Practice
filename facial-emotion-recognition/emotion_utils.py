"""Reusable face detection, expression inference, and annotation helpers."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np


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


def _crop_with_padding(image_bgr: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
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
        # HSEmotion's preprocessing reads the channel array in RGB order.
        face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        emotion, probabilities = recognizer.predict_emotions(face_rgb, logits=False)
        values = np.asarray(probabilities, dtype=float).reshape(-1)
        confidence = float(np.max(values)) if values.size else 0.0
        predictions.append({"box": box, "emotion": str(emotion), "confidence": confidence})
    return predictions


def draw_face_boxes(image_bgr: np.ndarray, results: list[dict[str, Any]]) -> np.ndarray:
    """Return an annotated copy of the input image."""
    annotated = image_bgr.copy()
    for result in results:
        x, y, w, h = result["box"]
        label = f"{result['emotion']} ({result['confidence']:.0%})"
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (46, 160, 67), 2)
        cv2.putText(
            annotated, label, (x, max(22, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.58, (46, 160, 67), 2, cv2.LINE_AA
        )
    return annotated
