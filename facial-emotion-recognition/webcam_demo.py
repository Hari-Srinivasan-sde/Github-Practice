"""Optional live webcam demo. Press q to quit."""
from __future__ import annotations

import cv2

from emotion_utils import detect_faces, predict_faces, draw_face_boxes


def main() -> None:
    print("Loading facial-expression model. The first run may download model files...")
    from hsemotion_onnx.facial_emotions import HSEmotionRecognizer
    recognizer = HSEmotionRecognizer(model_name="enet_b0_8_best_afew")
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Could not open webcam. Check camera permission and try again.")

    print("Live demo started. Press q in the camera window to quit.")
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Could not read a frame from the webcam.")
                break
            boxes = detect_faces(frame)
            results = predict_faces(recognizer, frame, boxes) if boxes else []
            output = draw_face_boxes(frame, results)
            cv2.putText(
                output, "Educational demo - predictions may be wrong", (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2, cv2.LINE_AA
            )
            cv2.imshow("Facial Expression Recognition - press q to quit", output)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
